#include "models/balbal/balbal_internal.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iterator>
#include <limits>

namespace assistvoxflow::balbal::detail {

namespace {

void append_piece(std::string & text, const std::string & piece) {
    size_t start = 0;
    for (size_t split = piece.find("\xe2\x96\x81"); split != std::string::npos;
         split = piece.find("\xe2\x96\x81", start)) {
        text.append(piece, start, split - start);
        if (!text.empty() && text.back() != ' ') text.push_back(' ');
        start = split + 3;
    }
    text.append(piece, start, std::string::npos);
}

} // namespace

std::string decode_ctc_greedy(
    const avf_balbal & b,
    const float * log_probs,
    int64_t frames,
    bool * high_margin) {
    const int32_t blank = b.hp.vocab_size;
    const float temperature = std::max(0.05f, b.temperature);
    const float raw_blank_bias = b.blank_bias * temperature;
    int32_t previous = -1;
    bool confident = true;
    std::string text;

    for (int64_t t = 0; t < frames; ++t) {
        const float * row = log_probs + t * (blank + 1);
        int32_t best_id = blank;
        const float blank_score = row[blank] + raw_blank_bias;
        float best = -std::numeric_limits<float>::infinity();
        float second = best;
        for (int32_t id = 0; id < blank; ++id) {
            const float score = row[id];
            if (score > best) {
                second = best;
                best = score;
                best_id = id;
            } else if (high_margin && score > second) {
                second = score;
            }
        }
        if (blank_score > best) best_id = blank;
        if (best_id != blank && best_id != previous && static_cast<size_t>(best_id) < b.tokens.size()) {
            if (high_margin && !(best - std::max(second, blank_score) >= 1.25f * temperature)) confident = false;
            append_piece(text, b.tokens[best_id]);
        }
        previous = best_id;
    }
    if (!text.empty() && text.back() == ' ') text.pop_back();
    if (high_margin) *high_margin = confident && !text.empty();
    return text;
}

std::string decode_ctc_prefix(
    const avf_balbal & b,
    const float * log_probs,
    int64_t frames) {
    constexpr size_t beam_width = 6;
    constexpr size_t token_limit = 5;
    constexpr float score_cutoff = 8.0f;
    const float impossible = -std::numeric_limits<float>::infinity();
    const int32_t blank = b.hp.vocab_size;
    const float temperature = std::max(0.05f, b.temperature);
    const float blank_bias = b.blank_bias * temperature;
    const auto log_sum = [impossible](float a, float b) {
        const float best = std::max(a, b);
        const float gap = std::min(a, b) - best;
        return best == impossible || gap < -14.0f ? best : best + std::log1p(std::exp(gap));
    };

    struct Prefix { size_t parent; int32_t token; };
    struct Hypothesis {
        size_t prefix;
        float blank_score;
        float other_score;
    };
    struct Candidate {
        Prefix path;
        size_t prefix;
        float blank_score;
        float other_score;
        float score;
    };
    const size_t no_prefix = std::numeric_limits<size_t>::max();
    struct Path {
        Prefix prefix;
        size_t first_child;
        size_t next_sibling;
    };
    std::vector<Path> paths{{{no_prefix, -1}, no_prefix, no_prefix}};
    paths.reserve(static_cast<size_t>(std::min<int64_t>(frames, 128)) + 1);
    const auto intern = [&](const Prefix & prefix) {
        for (size_t child = paths[prefix.parent].first_child; child != no_prefix; child = paths[child].next_sibling) {
            if (paths[child].prefix.token == prefix.token) return child;
        }
        const size_t id = paths.size();
        paths.push_back({prefix, no_prefix, paths[prefix.parent].first_child});
        paths[prefix.parent].first_child = id;
        return id;
    };
    std::vector<Hypothesis> beam{{0, 0.0f, impossible}};
    beam.reserve(beam_width);
    std::vector<Candidate> candidates;
    candidates.reserve(beam_width * (token_limit + 1));

    for (int64_t t = 0; t < frames; ++t) {
        const float * row = log_probs + t * (blank + 1);
        const float blank_raw = row[blank] + blank_bias;
        std::array<int32_t, token_limit> top{};
        size_t n_top = 0;
        for (int32_t id = 0; id < blank; ++id) {
            const float score = row[id];
            if (!(score >= blank_raw - score_cutoff * temperature)) continue;
            if (n_top == top.size() && score <= row[top.back()]) continue;
            if (n_top < top.size()) ++n_top;
            size_t j = n_top - 1;
            while (j > 0 && score > row[top[j - 1]]) {
                top[j] = top[j - 1];
                --j;
            }
            top[j] = id;
        }

        const float norm = n_top > 0 ? std::max(blank_raw, row[top[0]]) : blank_raw;
        if (!std::isfinite(norm)) continue;
        const float blank_score = (blank_raw - norm) / temperature;
        candidates.clear();
        const auto get_candidate = [&](const Prefix & path) -> Candidate & {
            for (auto & c : candidates) {
                if (c.path.parent == path.parent && c.path.token == path.token) return c;
            }
            candidates.push_back({path, no_prefix, impossible, impossible, impossible});
            return candidates.back();
        };

        for (const auto & h : beam) {
            const auto & path = paths[h.prefix].prefix;
            const float total = log_sum(h.blank_score, h.other_score);
            auto & same = get_candidate(path);
            same.prefix = h.prefix;
            same.blank_score = total + blank_score;
            if (path.token >= 0 && h.other_score != impossible) {
                same.other_score = log_sum(same.other_score,
                    h.other_score + (row[path.token] - norm) / temperature);
            }
            for (size_t j = 0; j < n_top; ++j) {
                const int32_t token = top[j];
                const float source = token == path.token ? h.blank_score : total;
                if (source == impossible) continue;
                auto & next = get_candidate({h.prefix, token});
                next.other_score = log_sum(next.other_score, source + (row[token] - norm) / temperature);
            }
        }
        const size_t keep = std::min(beam_width, candidates.size());
        for (auto & c : candidates) c.score = log_sum(c.blank_score, c.other_score);
        std::partial_sort(candidates.begin(), candidates.begin() + keep, candidates.end(),
            [](const auto & a, const auto & b) { return a.score > b.score; });
        beam.clear();
        for (size_t i = 0; i < keep; ++i) {
            auto & c = candidates[i];
            if (c.prefix == no_prefix) {
                c.prefix = intern(c.path);
            }
            beam.push_back({c.prefix, c.blank_score, c.other_score});
        }
    }

    std::vector<int32_t> tokens;
    for (size_t prefix = beam.front().prefix; prefix != 0; prefix = paths[prefix].prefix.parent) {
        tokens.push_back(paths[prefix].prefix.token);
    }
    std::string text;
    for (auto it = tokens.rbegin(); it != tokens.rend(); ++it) {
        if (static_cast<size_t>(*it) < b.tokens.size()) append_piece(text, b.tokens[*it]);
    }
    if (!text.empty() && text.back() == ' ') text.pop_back();
    return text;
}

const char * balbal_output_language(std::string_view requested, std::string_view text) {
    if (requested.size() >= 2 && (requested.size() == 2 || requested[2] == '-' || requested[2] == '_')) {
        const int a = std::tolower(static_cast<unsigned char>(requested[0]));
        const int b = std::tolower(static_cast<unsigned char>(requested[1]));
        if (a == 'e' && b == 'n') return "en";
        if (a == 't' && b == 'r') return "tr";
    }
    constexpr std::string_view english[] = {
        "the", "this", "that", "you", "your", "is", "are", "was", "we", "our",
        "would", "will", "should", "what", "where", "when", "with", "for", "and", "please",
        "hello", "yes", "thank", "thanks", "tomorrow", "how", "who", "it's", "don't",
    };
    constexpr std::string_view turkish[] = {
        "ve", "veya", "bir", "bu", "ben", "sen", "var", "ama", "ile",
        "yok", "kadar", "sonra", "neden", "merhaba", "tamam", "evet", "hayır", "bugün", "lütfen",
        "ederim", "için", "miyim", "mısın", "değil", "çok", "yarın", "nasıl",
        "yüzde", "yüz", "iki", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "yirmi", "otuz",
    };
    const auto is_word_byte = [](unsigned char c) { return c >= 0x80 || std::isalpha(c) || c == '\''; };
    int tr = 0, en = 0;
    for (size_t pos = 0; pos < text.size();) {
        if (!is_word_byte(text[pos])) {
            ++pos;
            continue;
        }
        const size_t start = pos++;
        while (pos < text.size() && is_word_byte(text[pos])) ++pos;
        const auto word = text.substr(start, pos - start);
        if (word.find("ı") != std::string_view::npos || word.find("ğ") != std::string_view::npos ||
            word.find("ş") != std::string_view::npos) {
            tr += 2;
        } else if (word.find("ç") != std::string_view::npos || word.find("ö") != std::string_view::npos ||
                   word.find("ü") != std::string_view::npos) {
            ++tr;
        }
        if (word.size() > 12) continue;
        char lower[12];
        for (size_t i = 0; i < word.size(); ++i) {
            lower[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(word[i])));
        }
        const auto folded = std::string_view(lower, word.size());
        if (std::find(std::begin(english), std::end(english), folded) != std::end(english)) {
            en += folded == "hello" || folded == "please" || folded == "thanks" ? 2 : 1;
        }
        if (std::find(std::begin(turkish), std::end(turkish), folded) != std::end(turkish)) {
            tr += folded == "merhaba" || folded == "tamam" ? 2 : 1;
        }
    }
    if (en > tr && en >= 2) return "en";
    if (tr > en && tr >= 2) return "tr";
    return "und";
}

std::string apply_turkish_itn(const std::string & input) {
    if (input.empty()) return input;
    static const std::unordered_map<std::string, int64_t> ones = {
        {"sıfır", 0}, {"bir", 1}, {"iki", 2}, {"üç", 3}, {"dört", 4},
        {"beş", 5}, {"altı", 6}, {"yedi", 7}, {"sekiz", 8}, {"dokuz", 9}
    };
    static const std::unordered_map<std::string, int64_t> tens = {
        {"on", 10}, {"yirmi", 20}, {"otuz", 30}, {"kırk", 40}, {"elli", 50},
        {"altmış", 60}, {"yetmiş", 70}, {"seksen", 80}, {"doksan", 90}
    };
    static const std::unordered_map<std::string, int64_t> scales = {
        {"bin", 1000}, {"milyon", 1000000}, {"milyar", 1000000000}
    };

    const auto tr_lower = [](std::string_view s) {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80) {
                out.push_back(static_cast<char>(std::tolower(c)));
            } else if (i + 1 < s.size() && c == 0xC4 && static_cast<unsigned char>(s[i + 1]) == 0xB0) {
                out.push_back('i'); ++i; // İ -> i
            } else if (i + 1 < s.size() && c == 0xC3 && static_cast<unsigned char>(s[i + 1]) == 0x87) {
                out.append("\xC3\xA7"); ++i; // Ç -> ç
            } else if (i + 1 < s.size() && c == 0xC4 && static_cast<unsigned char>(s[i + 1]) == 0x9E) {
                out.append("\xC4\x9F"); ++i; // Ğ -> ğ
            } else if (i + 1 < s.size() && c == 0xC3 && static_cast<unsigned char>(s[i + 1]) == 0x96) {
                out.append("\xC3\xB6"); ++i; // Ö -> ö
            } else if (i + 1 < s.size() && c == 0xC5 && static_cast<unsigned char>(s[i + 1]) == 0x9E) {
                out.append("\xC5\x9F"); ++i; // Ş -> ş
            } else if (i + 1 < s.size() && c == 0xC3 && static_cast<unsigned char>(s[i + 1]) == 0x9C) {
                out.append("\xC3\xBC"); ++i; // Ü -> ü
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return out;
    };

    const std::string_view source(input);
    std::vector<std::string_view> words;
    size_t pos = 0;
    while (pos < input.size()) {
        while (pos < input.size() && input[pos] == ' ') ++pos;
        if (pos >= input.size()) break;
        size_t end = pos;
        while (end < input.size() && input[end] != ' ') ++end;
        words.push_back(source.substr(pos, end - pos));
        pos = end;
    }

    const auto trim_punctuation = [](std::string_view word) {
        while (!word.empty() && std::string_view(".,!?:;").find(word.back()) != std::string_view::npos) {
            word.remove_suffix(1);
        }
        return word;
    };
    std::string joined;
    joined.reserve(input.size());
    for (size_t i = 0; i < words.size();) {
        // A number only spans words that form a valid Turkish number group.
        bool is_pct = (tr_lower(words[i]) == "yüzde" && i + 1 < words.size());
        size_t start = is_pct ? i + 1 : i;
        size_t j = start;
        int64_t total = 0;
        int64_t cur = 0;
        int64_t last_scale = std::numeric_limits<int64_t>::max();
        bool has_group = false;
        std::string_view trail;
        while (j < words.size()) {
            const auto word = trim_punctuation(words[j]);
            const std::string lw = tr_lower(word);
            if (auto it = ones.find(lw); it != ones.end()) {
                if ((has_group && cur == 0) || cur % 10 != 0 || (has_group && it->second == 0)) break;
                cur += it->second;
                has_group = true;
            } else if (auto it = tens.find(lw); it != tens.end()) {
                if ((has_group && cur == 0) || cur % 100 != 0) break;
                cur += it->second;
                has_group = true;
            } else if (lw == "yüz") {
                if ((has_group && cur == 0) || cur > 9) break;
                cur = (cur == 0 ? 1 : cur) * 100;
                has_group = true;
            } else if (auto it = scales.find(lw); it != scales.end()) {
                if (it->second >= last_scale || (has_group && cur == 0)) break;
                last_scale = it->second;
                total += (cur == 0 ? 1 : cur) * last_scale;
                cur = 0;
                has_group = false;
            } else {
                break;
            }
            trail = words[j].substr(word.size());
            ++j;
            if (!trail.empty()) break;
        }
        const int64_t val = total + cur;
        const size_t n_words = j - start;
        bool numeric_context = false;
        if (n_words == 1 && trail.empty() && (val == 100 || val == 1000) && j < words.size()) {
            const auto next = tr_lower(trim_punctuation(words[j]));
            constexpr std::string_view units[] = {
                "adet", "dolar", "euro", "gün", "kişi", "kilo", "kilogram", "lira",
                "metre", "saat", "tane", "tl", "yıl",
            };
            numeric_context = std::find(std::begin(units), std::end(units), next) != std::end(units);
        }
        const bool unambiguous_scale = val > 1000 || numeric_context;
        if (!joined.empty()) joined.push_back(' ');
        if (n_words > 0 && (is_pct || n_words >= 2 || unambiguous_scale)) {
            if (is_pct) joined.push_back('%');
            joined += std::to_string(val);
            joined.append(trail);
            i = j;
        } else {
            joined.append(words[i++]);
        }
    }
    return joined;
}

} // namespace assistvoxflow::balbal::detail
