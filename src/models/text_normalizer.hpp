#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace assistvoxflow::text {

namespace detail {

inline uint32_t take_agreement_letter(std::string_view & word, bool turkish) {
    const auto first = static_cast<unsigned char>(word.front());
    word.remove_prefix(1);
    uint32_t letter = first;
    if (first >= 0xc2 && first <= 0xdf && !word.empty()) {
        const auto next = static_cast<unsigned char>(word.front());
        if ((next & 0xc0) == 0x80) {
            letter = ((first & 0x1f) << 6) | (next & 0x3f);
            word.remove_prefix(1);
        }
    }
    struct LatinForm { char base; uint32_t mark, upper, lower; };
    static constexpr LatinForm forms[] = {
        {'a', 0x0302, 0x00c2, 0x00e2}, {'c', 0x0327, 0x00c7, 0x00e7},
        {'g', 0x0306, 0x011e, 0x011f}, {'i', 0x0307, 0x0130, 'i'},
        {'i', 0x0302, 0x00ce, 0x00ee}, {'o', 0x0308, 0x00d6, 0x00f6},
        {'s', 0x0327, 0x015e, 0x015f}, {'u', 0x0302, 0x00db, 0x00fb},
        {'u', 0x0308, 0x00dc, 0x00fc},
    };
    const bool upper_ascii = letter >= 'A' && letter <= 'Z';
    const uint32_t ascii_lower = upper_ascii ? letter + ('a' - 'A') : letter;
    if (word.size() >= 2) {
        const auto high = static_cast<unsigned char>(word[0]);
        const auto low = static_cast<unsigned char>(word[1]);
        if (high == 0xcc && (low & 0xc0) == 0x80) {
            const uint32_t mark = 0x0300 + (low & 0x3f);
            for (const auto & form : forms) {
                if (ascii_lower == static_cast<uint32_t>(form.base) && mark == form.mark) {
                    word.remove_prefix(2);
                    return form.lower;
                }
            }
        }
    }
    if (letter < 0x80) return turkish && letter == 'I' ? 0x0131 : ascii_lower;
    for (const auto & form : forms) {
        if (letter == form.upper) return form.lower;
    }
    return letter;
}

inline bool same_agreement_word(std::string_view a, std::string_view b, bool turkish) {
    const auto trim = [](std::string_view word) {
        while (!word.empty() && std::string_view(".,!?;:").find(word.back()) != std::string_view::npos) {
            word.remove_suffix(1);
        }
        return word;
    };
    a = trim(a);
    b = trim(b);
    if (a == b) return true;
    while (!a.empty() && !b.empty()) {
        if (take_agreement_letter(a, turkish) != take_agreement_letter(b, turkish)) return false;
    }
    return a.empty() && b.empty();
}

inline void replace_all(std::string & s, const std::string & from, const std::string & to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

inline bool is_ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

inline bool is_ascii_alpha(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

inline std::string ascii_lower(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline std::string collapse_spaces(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    bool in_ws = true;
    for (unsigned char c : in) {
        if (std::isspace(c)) {
            if (!in_ws) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            out.push_back(static_cast<char>(c));
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

inline bool starts_with_ci(const std::string & s, size_t pos, const char * lit, size_t lit_len) {
    if (pos + lit_len > s.size()) return false;
    for (size_t i = 0; i < lit_len; ++i) {
        if (std::tolower(static_cast<unsigned char>(s[pos + i])) !=
            std::tolower(static_cast<unsigned char>(lit[i]))) {
            return false;
        }
    }
    return true;
}

} // namespace detail

// Detects common Whisper silence/repetition hallucinations using acoustic segment stats + patterns.
inline bool is_whisper_hallucination_segment(const std::string & raw_text,
                                             float no_speech_prob,
                                             float avg_logprob) {
    const std::string trimmed = detail::collapse_spaces(raw_text);
    if (trimmed.empty()) return true;
    if (no_speech_prob > 0.78f && avg_logprob < -1.0f) return true;

    const std::string low = detail::ascii_lower(trimmed);
    if (low == "[blank_audio]" || low == "[silence]" || low == "(silence)" ||
        low == "[music]" || low == "(music)" || low == "(m\xc3\xbczik)" ||
        low == "[m\xc3\xbczik]" || low == "\xe2\x99\xaa" || low == "\xe2\x99\xaa\xe2\x99\xaa") {
        return true;
    }
    if (no_speech_prob > 0.58f) {
        if (low.find("altyaz\xc4\xb1") != std::string::npos ||
            low.find("abone ol") != std::string::npos ||
            low.find("izledi\xc4\x9finiz i\xc3\xa7in te\xc5\x9f" "ekk\xc3\xbcr") != std::string::npos ||
            low.find("thanks for watching") != std::string::npos ||
            low.find("subtitles by") != std::string::npos) {
            return true;
        }
    }
    return false;
}

// Preserve spoken repetition after the acoustic hallucination filter.
inline std::string clean_stt_text(const std::string & raw) {
    return detail::collapse_spaces(raw);
}

// Normalizes raw user/LLM text into cleaner spoken form before TTS tokenization (TR & EN).
inline std::string normalize_for_tts(const std::string & raw, const std::string & lang) {
    if (raw.empty()) return raw;
    const bool is_tr = (lang.rfind("tr", 0) == 0);

    std::string s = raw;
    // Normalize typographic punctuation and dashes cleanly
    detail::replace_all(s, "\xe2\x80\x9c", "\"");
    detail::replace_all(s, "\xe2\x80\x9d", "\"");
    detail::replace_all(s, "\xe2\x80\x98", "'");
    detail::replace_all(s, "\xe2\x80\x99", "'");
    detail::replace_all(s, "\xe2\x80\x94", ", "); // em-dash
    detail::replace_all(s, "\xe2\x80\x93", ", "); // en-dash
    detail::replace_all(s, "\xe2\x80\xa6", "..."); // ellipsis
    // Currency symbols
    detail::replace_all(s, "\xe2\x82\xba", is_tr ? " T\xc3\xbcrk liras\xc4\xb1 " : " TL "); // ₺
    detail::replace_all(s, "\xe2\x82\xac", is_tr ? " avro " : " euro ");                  // €

    // Pass 1: expand abbreviations & % / $ / HH:MM
    std::string out;
    out.reserve(s.size() + 32);

    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        // %30 -> "yüzde 30" (TR) or "30 percent"
        if (s[i] == '%' && i + 1 < n && detail::is_ascii_digit(s[i + 1])) {
            size_t j = i + 1;
            while (j < n && (detail::is_ascii_digit(s[j]) || s[j] == '.' || s[j] == ',')) ++j;
            const std::string num = s.substr(i + 1, j - (i + 1));
            if (is_tr) {
                out += "y\xc3\xbczde " + num;
            } else {
                out += num + " percent";
            }
            i = j;
            continue;
        }
        // 30% -> "yüzde 30" (TR) or "30 percent"
        if (detail::is_ascii_digit(s[i])) {
            size_t j = i;
            while (j < n && (detail::is_ascii_digit(s[j]) || s[j] == '.' || s[j] == ',')) ++j;
            if (j < n && s[j] == '%') {
                const std::string num = s.substr(i, j - i);
                out += is_tr ? ("y\xc3\xbczde " + num) : (num + " percent");
                i = j + 1;
                continue;
            }
            // HH:MM -> "HH MM" (prevents Supertonic swallowing the colon)
            if (j - i <= 2 && j < n && s[j] == ':' && j + 1 < n && detail::is_ascii_digit(s[j + 1])) {
                size_t k = j + 1;
                while (k < n && detail::is_ascii_digit(s[k])) ++k;
                if (k - (j + 1) == 2 && (k == n || !detail::is_ascii_digit(s[k]))) {
                    out += s.substr(i, j - i) + " " + s.substr(j + 1, 2);
                    i = k;
                    continue;
                }
            }
        }
        // $50 -> "50 dolar" / "50 dollars"
        if (s[i] == '$' && i + 1 < n && detail::is_ascii_digit(s[i + 1])) {
            size_t j = i + 1;
            while (j < n && (detail::is_ascii_digit(s[j]) || s[j] == '.' || s[j] == ',')) ++j;
            const std::string num = s.substr(i + 1, j - (i + 1));
            out += num + (is_tr ? " dolar" : " dollars");
            i = j;
            continue;
        }

        // Token-boundary abbreviation expansion
        const bool at_boundary = (i == 0 || !detail::is_ascii_alpha(s[i - 1]));
        if (at_boundary) {
            if (detail::starts_with_ci(s, i, "Dr.", 3) && (i + 3 == n || !detail::is_ascii_alpha(s[i + 3]))) {
                out += is_tr ? "Doktor" : "Doctor";
                i += 3;
                continue;
            }
            if (detail::starts_with_ci(s, i, "Prof.", 5) && (i + 5 == n || !detail::is_ascii_alpha(s[i + 5]))) {
                out += is_tr ? "Profes\xc3\xb6r" : "Professor";
                i += 5;
                continue;
            }
            if (is_tr && detail::starts_with_ci(s, i, "vb.", 3) && (i + 3 == n || !detail::is_ascii_alpha(s[i + 3]))) {
                out += "ve benzeri";
                i += 3;
                continue;
            }
            if (is_tr && detail::starts_with_ci(s, i, "vs.", 3) && (i + 3 == n || !detail::is_ascii_alpha(s[i + 3]))) {
                out += "vesaire";
                i += 3;
                continue;
            }
            if (is_tr && detail::starts_with_ci(s, i, "\xc3\xb6rn.", 5) && (i + 5 == n || !detail::is_ascii_alpha(s[i + 5]))) {
                out += "\xc3\xb6rne\xc4\x9fin";
                i += 5;
                continue;
            }
            if (!is_tr && detail::starts_with_ci(s, i, "e.g.", 4) && (i + 4 == n || !detail::is_ascii_alpha(s[i + 4]))) {
                out += "for example";
                i += 4;
                continue;
            }
            if (is_tr && detail::starts_with_ci(s, i, "TL", 2) &&
                (i + 2 == n || std::isspace(static_cast<unsigned char>(s[i + 2])) || s[i + 2] == '.' || s[i + 2] == ',')) {
                out += "T\xc3\xbcrk liras\xc4\xb1";
                i += 2;
                continue;
            }
        }

        out.push_back(s[i]);
        ++i;
    }

    return detail::collapse_spaces(out);
}

} // namespace assistvoxflow::text
