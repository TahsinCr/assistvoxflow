// Supertonic 3 Engine, Preprocessing, Streaming & AssistVoxFlow Adapter

#include "core/mini_json.hpp"
#include "models/supertonic/supertonic_internal.hpp"
#include "models/text_normalizer.hpp"

// === Source: voice_controls.cpp (minimal Supertonic subset) ===
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace tts_cpp::controls {

static std::string to_lower_ascii(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string canon_pace(EngineId /*engine*/, const std::string & value) {
    const std::string k = to_lower_ascii(value);
    if (k == "slow" || k == "moderate" || k == "fast") return k;
    throw std::invalid_argument("supertonic: unsupported pace " + value +
                                " (supported: slow, moderate, fast)");
}

float pace_rate_factor(const std::string & canonical_pace) {
    if (canonical_pace == "slow") return 0.85f;
    if (canonical_pace == "moderate") return 1.0f;
    if (canonical_pace == "fast") return 1.15f;
    throw std::invalid_argument("unknown canonical pace " + canonical_pace);
}

} // namespace tts_cpp::controls

// Modified Bessel function I0(x), series summation sufficient for |x| < 50.
static double bessel_i0(double x) {
    double sum = 1.0;
    double term = 1.0;
    double half = 0.5 * x;
    for (int k = 1; k < 30; ++k) {
        term *= (half / (double)k) * (half / (double)k);
        sum += term;
        if (term < 1e-12 * sum) break;
    }
    return sum;
}

static size_t sinc_output_size(size_t input_size, int sr_in, int sr_out) {
    const double rate = (double)sr_out / (double)sr_in;
    return (size_t)std::floor((double)input_size * rate);
}

static std::vector<float> resample_sinc_range(const std::vector<float> & in,
                                               int sr_in, int sr_out, int taps_half,
                                               size_t begin, size_t end)
{
    if (begin == end) return {};

    // Straight sinc interpolation: for each output sample at fractional input
    // position t, accumulate h((t - k)) * x[k] over a window of 2*taps_half+1
    // surrounding input indices.  Cutoff at min(sr_in, sr_out)/2 prevents
    // aliasing when downsampling and keeps upsampling bandlimited.
    const double fc  = 0.5 * std::min(sr_in, sr_out) / (double)sr_in; // fraction of input rate
    const double beta = 8.6;   // Kaiser, ~ -90 dB sidelobe
    const double inv_i0_beta = 1.0 / bessel_i0(beta);

    const double rate  = (double)sr_out / (double)sr_in;
    const size_t L_in  = in.size();
    std::vector<float> out(end - begin);

    for (size_t n = begin; n < end; ++n) {
        const double t_in  = (double)n / rate;                    // fractional input index
        const long long center = (long long)std::floor(t_in);
        const double frac  = t_in - (double)center;

        float acc = 0.0f;
        for (int k = -taps_half; k <= taps_half; ++k) {
            const long long idx = center + k;
            if (idx < 0 || idx >= (long long)L_in) continue;

            const double offset = frac - (double)k;               // distance in input-sample units
            const double sinc_arg = 2.0 * M_PI * fc * offset;
            const double sinc = (std::fabs(offset) < 1e-12)
                ? 1.0
                : std::sin(sinc_arg) / sinc_arg;
            const double wrel = offset / (double)taps_half;
            const double win  = (std::fabs(wrel) <= 1.0)
                ? bessel_i0(beta * std::sqrt(1.0 - wrel * wrel)) * inv_i0_beta
                : 0.0;
            acc += (float)(2.0 * fc * sinc * win) * in[(size_t)idx];
        }
        out[n - begin] = acc;
    }
    return out;
}

std::vector<float> resample_sinc(const std::vector<float> & in,
                                 int sr_in, int sr_out,
                                 int taps_half) {
    if (sr_in == sr_out) return in;
    return resample_sinc_range(in, sr_in, sr_out, taps_half, 0,
                               sinc_output_size(in.size(), sr_in, sr_out));
}

// ============================================================================
// Output-frequency selection
// ============================================================================

void validate_output_sample_rate(int sr, const char * who) {
    if (sr == 0) return;  // keep native rate
    if (sr < kOutputSampleRateMin || sr > kOutputSampleRateMax) {
        throw std::runtime_error(
            std::string(who ? who : "tts-cpp") +
            ": output_sample_rate must be 0 (native) or in [" +
            std::to_string(kOutputSampleRateMin) + ", " +
            std::to_string(kOutputSampleRateMax) + "] Hz, got " +
            std::to_string(sr));
    }
}

std::vector<float> resample_for_output(std::vector<float> pcm,
                                       int native_sr, int target_sr) {
    if (target_sr <= 0 || target_sr == native_sr) {
        return pcm;  // keep native rate (moved out — no copy)
    }
    return resample_sinc(pcm, native_sr, target_sr);
}

// --- Stateful streaming resampler -------------------------------------------

// taps_half must equal resample_sinc's default so the stability window below
// matches the actual filter support (and the batch-equality property holds).
static constexpr int kOutputResamplerTapsHalf = 16;

OutputResampler::OutputResampler(int native_sr, int target_sr)
    : native_sr_(native_sr),
      target_sr_(target_sr <= 0 ? native_sr : target_sr),
      passthrough_(target_sr <= 0 || target_sr == native_sr),
      taps_half_(kOutputResamplerTapsHalf) {}

std::vector<float> OutputResampler::process(std::vector<float> native_chunk) {
    if (passthrough_) {
        return native_chunk;  // identical bytes to the input (zero behaviour change)
    }
    native_.insert(native_.end(), native_chunk.begin(), native_chunk.end());

    // An output sample n reads native indices [center - taps_half, center +
    // taps_half] with center = floor(n / rate).  Its value is final ("stable")
    // once center + taps_half is in range, i.e. center <= size - 1 - taps_half;
    // appending more native audio then cannot change it (same in-range taps, in
    // the same accumulation order) — that is what makes the streamed output
    // bit-identical to the batch resample.  We emit only that stable prefix.
    if (native_.size() < (std::size_t) taps_half_ + 1) {
        return {};
    }
    const double rate = (double) target_sr_ / (double) native_sr_;
    const long long max_center = (long long) native_.size() - 1 - taps_half_;
    if (max_center < 0) {
        return {};
    }
    // Conservative count of stable outputs: every n < stable has n < (max_center
    // + 1) * rate, hence floor(n / rate) <= max_center.
    std::size_t stable = (std::size_t) std::floor((double) (max_center + 1) * rate);
    if (stable <= emitted_) {
        return {};
    }

    auto out = resample_sinc_range(native_, native_sr_, target_sr_, taps_half_, emitted_, stable);
    emitted_ = stable;
    return out;
}

std::vector<float> OutputResampler::finish() {
    if (passthrough_) {
        return {};
    }
    const size_t end = sinc_output_size(native_.size(), native_sr_, target_sr_);
    auto out = resample_sinc_range(native_, native_sr_, target_sr_, taps_half_, emitted_, end);
    emitted_ = end;
    return out;
}

// ============================================================================
// Mel extraction at 24 kHz, 80 channels (matches s3gen mel_spectrogram)
// ============================================================================

// Reflect-pad along the time axis.  For p_left / p_right > 0, a length-L signal
// becomes length (L + p_left + p_right) via PyTorch's "reflect" semantics, i.e.
// mirror without repeating the boundary sample.
void reflect_pad_1d(const std::vector<float> & in, int p_left, int p_right,
                    std::vector<float> & out)
{
    const int L = (int)in.size();
    out.resize((size_t)(L + p_left + p_right));
    // Left reflection: x[p_left], x[p_left-1], ..., x[1]
    for (int i = 0; i < p_left; ++i) {
        int src = p_left - i;
        out[i] = (src >= 0 && src < L) ? in[src] : 0.0f;
    }
    std::memcpy(out.data() + p_left, in.data(), L * sizeof(float));
    // Right reflection: x[L-2], x[L-3], ..., x[L-1-p_right]
    for (int i = 0; i < p_right; ++i) {
        int src = L - 2 - i;
        out[(size_t)(L + p_left + i)] = (src >= 0 && src < L) ? in[src] : 0.0f;
    }
}

// Shared mel-spectrogram core. Handles:
//   - center mode: 0 = center=False (reflect-pad by (n_fft-hop)/2), 1 = center=True
//                  (reflect-pad by n_fft/2 each side, produces 1 + L/hop frames).
//   - power_exponent: 1.0 = magnitude, 2.0 = power spectrogram.
//   - log_floor > 0 means log-compress with clamp(x, log_floor); <= 0 means no log.

// === Source: text_preprocess.cpp ===

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>

#ifdef TTS_CPP_HAS_MECAB
#include <mecab.h>
#endif

namespace tts_cpp::chatterbox::text_preprocess {

std::vector<std::string> split_text_for_tts(const std::string & text, int max_chars) {
    std::vector<std::string> out;
    if (text.empty() || max_chars <= 0) { out.push_back(text); return out; }

    auto is_ws = [](unsigned char c) { return std::isspace(c) != 0; };

    // Pass 1: sentence split.
    std::vector<std::string> sentences;
    {
        std::string cur;
        size_t i = 0;
        while (i < text.size()) {
            cur += text[i];
            const char c = text[i];
            const bool at_end = (i + 1 == text.size());
            const bool nx_ws  = !at_end && is_ws((unsigned char)text[i + 1]);
            if ((c == '.' || c == '?' || c == '!') && (at_end || nx_ws)) {
                size_t j = i + 1;
                while (j < text.size() && is_ws((unsigned char)text[j])) { cur += text[j]; ++j; }
                sentences.push_back(cur);
                cur.clear();
                i = j;
            } else {
                ++i;
            }
        }
        if (!cur.empty()) sentences.push_back(cur);
    }

    // Pass 2: refine any sentence longer than max_chars.
    std::vector<std::string> refined;
    refined.reserve(sentences.size());
    for (auto & s : sentences) {
        if ((int)s.size() <= max_chars) { refined.push_back(std::move(s)); continue; }
        std::string acc;
        size_t k = 0;
        while (k < s.size()) {
            acc += s[k];
            const char c = s[k];
            const bool nx_ws = (k + 1 < s.size()) && is_ws((unsigned char)s[k + 1]);
            const bool soft_break = (c == ',' || c == ':' || c == ';') && nx_ws &&
                                    (int)acc.size() > max_chars / 2;
            if (soft_break) {
                size_t j = k + 1;
                while (j < s.size() && is_ws((unsigned char)s[j])) { acc += s[j]; ++j; }
                refined.push_back(acc);
                acc.clear();
                k = j;
                continue;
            }
            if ((int)acc.size() >= max_chars) {
                // Last-resort hard break at a space if we can find one in the
                // tail quarter; otherwise just cut.
                size_t back = acc.size();
                while (back > (size_t)(max_chars * 3 / 4) && !is_ws((unsigned char)acc[back - 1])) --back;
                if (back <= (size_t)(max_chars / 2)) back = acc.size();
                refined.push_back(acc.substr(0, back));
                acc.erase(0, back);
            }
            ++k;
        }
        if (!acc.empty()) refined.push_back(acc);
    }

    // Pass 3: greedy forward merge of short fragments.
    for (auto & s : refined) {
        if (!out.empty() && (int)(out.back().size() + s.size()) <= max_chars) {
            out.back() += s;
        } else {
            out.push_back(std::move(s));
        }
    }

    // Strip trailing whitespace per segment.
    for (auto & s : out) {
        while (!s.empty() && is_ws((unsigned char)s.back())) s.pop_back();
    }
    // Drop empty segments (paranoia).
    out.erase(std::remove_if(out.begin(), out.end(),
                             [](const std::string & s) { return s.empty(); }),
              out.end());
    if (out.empty()) out.push_back(text);
    return out;
}

void append_pcm_crossfade(std::vector<float> & dst, const std::vector<float> & src,
                          int sr, int fade_ms) {
    if (src.empty()) return;
    if (dst.empty() || fade_ms <= 0) {
        dst.insert(dst.end(), src.begin(), src.end());
        return;
    }
    int fade_n = sr * fade_ms / 1000;
    fade_n = (std::min)(fade_n, (int)dst.size());
    fade_n = (std::min)(fade_n, (int)src.size());
    if (fade_n <= 0) { dst.insert(dst.end(), src.begin(), src.end()); return; }

    const size_t ofs = dst.size() - fade_n;
    for (int i = 0; i < fade_n; ++i) {
        const float t = (float)(i + 1) / (float)(fade_n + 1);
        const float w = 0.5f * (1.0f - std::cos((float)M_PI * t));  // 0 → 1 cosine ramp
        dst[ofs + i] = dst[ofs + i] * (1.0f - w) + src[i] * w;
    }
    dst.insert(dst.end(), src.begin() + fade_n, src.end());
}

namespace {

constexpr uint32_t kHangulSyllableBase = 0xAC00;
constexpr uint32_t kHangulSyllableEnd  = 0xD7A3;
constexpr int      kJamoMedialCount    = 21;
constexpr int      kJamoFinalCount     = 28;
constexpr uint32_t kJamoInitialBase    = 0x1100;
constexpr uint32_t kJamoMedialBase     = 0x1161;
constexpr uint32_t kJamoFinalBase      = 0x11A8;

constexpr uint32_t kKatakanaStart      = 0x30A1;
constexpr uint32_t kKatakanaEnd        = 0x30F6;
constexpr uint32_t kKatakanaToHiragana = 0x60;

constexpr int kIpadicReadingFieldIndex = 7;

bool is_hangul_syllable(uint32_t cp) {
    return cp >= kHangulSyllableBase && cp <= kHangulSyllableEnd;
}

bool is_katakana(uint32_t cp) {
    return cp >= kKatakanaStart && cp <= kKatakanaEnd;
}

bool is_cjk_ideograph(uint32_t cp) {
    return (cp >= 0x4E00  && cp <= 0x9FFF)  ||
           (cp >= 0x3400  && cp <= 0x4DBF)  ||
           (cp >= 0xF900  && cp <= 0xFAFF)  ||
           (cp >= 0x20000 && cp <= 0x2A6DF) ||
           (cp >= 0x2A700 && cp <= 0x2B73F) ||
           (cp >= 0x2B740 && cp <= 0x2B81F) ||
           (cp >= 0x2B820 && cp <= 0x2CEAF) ||
           (cp >= 0x2CEB0 && cp <= 0x2EBEF) ||
           (cp >= 0x30000 && cp <= 0x3134F);
}

int detect_utf8_seq_len(unsigned char b) {
    if (b < 0x80)               return 1;
    if ((b & 0xE0) == 0xC0)     return 2;
    if ((b & 0xF0) == 0xE0)     return 3;
    if ((b & 0xF8) == 0xF0)     return 4;
    return 0;
}

uint32_t extract_leading_bits(unsigned char b, int seq_len) {
    switch (seq_len) {
        case 1: return b;
        case 2: return b & 0x1Fu;
        case 3: return b & 0x0Fu;
        case 4: return b & 0x07u;
        default: return 0;
    }
}

uint32_t decode_single_codepoint(const unsigned char * bytes, size_t total, size_t & pos) {
    const int len = detect_utf8_seq_len(bytes[pos]);
    if (len == 0) { ++pos; return 0xFFFD; }

    uint32_t cp = extract_leading_bits(bytes[pos], len);
    for (int k = 1; k < len && (pos + k) < total; ++k) {
        cp = (cp << 6) | (bytes[pos + k] & 0x3Fu);
    }
    pos += len;
    return cp;
}

void append_hangul_jamo(uint32_t cp, std::string & out) {
    const int idx     = static_cast<int>(cp - kHangulSyllableBase);
    const int initial = idx / (kJamoMedialCount * kJamoFinalCount);
    const int medial  = (idx % (kJamoMedialCount * kJamoFinalCount)) / kJamoFinalCount;
    const int final_  = idx %  kJamoFinalCount;

    out += encode_codepoint(kJamoInitialBase + initial);
    out += encode_codepoint(kJamoMedialBase  + medial);
    if (final_ > 0) {
        out += encode_codepoint(kJamoFinalBase + final_ - 1);
    }
}

void decompose_or_passthrough(uint32_t cp, std::string & out) {
    if (is_hangul_syllable(cp)) {
        append_hangul_jamo(cp, out);
    } else {
        out += encode_codepoint(cp);
    }
}

uint32_t katakana_to_hiragana_cp(uint32_t cp) {
    if (is_katakana(cp)) return cp - kKatakanaToHiragana;
    return cp;
}

std::string strip_trailing_tsv_columns(const std::string & line, size_t first_tab) {
    const auto second_tab = line.find('\t', first_tab + 1);
    if (second_tab == std::string::npos) return line.substr(first_tab + 1);
    return line.substr(first_tab + 1, second_tab - first_tab - 1);
}

struct TsvRow {
    uint32_t    codepoint;
    std::string code;
};

bool parse_tsv_line(const std::string & line, TsvRow & row) {
    if (line.empty()) return false;

    const auto tab = line.find('\t');
    if (tab == std::string::npos) return false;

    auto cps = decode_utf8(line.substr(0, tab));
    if (cps.size() != 1) return false;

    row.codepoint = cps[0];
    row.code = strip_trailing_tsv_columns(line, tab);
    return true;
}

#ifdef TTS_CPP_HAS_MECAB
std::string extract_csv_field(const char * feature, int field_idx) {
    int idx = 0;
    const char * p = feature;
    while (*p) {
        if (idx == field_idx) {
            const char * q = p;
            while (*q && *q != ',') ++q;
            return std::string(p, q);
        }
        if (*p == ',') ++idx;
        ++p;
    }
    return {};
}

bool has_valid_reading(const std::string & reading) {
    return !reading.empty() && reading != "*";
}

void append_node_reading(const mecab_node_t * node, std::string & out) {
    const std::string reading = extract_csv_field(node->feature, kIpadicReadingFieldIndex);
    if (has_valid_reading(reading)) {
        out += convert_katakana_to_hiragana(reading);
    } else {
        out.append(node->surface, node->length);
    }
}

std::string collect_readings_from_nodes(const mecab_node_t * node) {
    std::string out;
    for (; node; node = node->next) {
        if (node->stat == MECAB_BOS_NODE || node->stat == MECAB_EOS_NODE) continue;
        append_node_reading(node, out);
    }
    return out;
}

mecab_t * create_mecab_tagger(const std::string & dic_str) {
    std::string a0 = "mecab";
    std::string a1 = "-d";
    std::string a2 = dic_str;
    std::string a3 = "-r";
    std::string a4 = (std::filesystem::path(dic_str) / "mecabrc").string();
    char * argv[] = { a0.data(), a1.data(), a2.data(), a3.data(), a4.data() };
    return mecab_new(5, argv);
}
#endif

}  // namespace


std::vector<uint32_t> decode_utf8(const std::string & text) {
    std::vector<uint32_t> out;
    out.reserve(text.size());
    const auto * bytes = reinterpret_cast<const unsigned char *>(text.data());
    size_t pos = 0;
    while (pos < text.size()) {
        out.push_back(decode_single_codepoint(bytes, text.size(), pos));
    }
    return out;
}

std::string encode_codepoint(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0u | (cp >> 6));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0u | (cp >> 12));
        out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    } else {
        out += static_cast<char>(0xF0u | (cp >> 18));
        out += static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
        out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    }
    return out;
}

std::string decompose_korean_to_jamo(const std::string & text) {
    auto cps = decode_utf8(text);
    std::string out;
    out.reserve(text.size() * 2);
    for (uint32_t cp : cps) {
        decompose_or_passthrough(cp, out);
    }
    return out;
}

std::string convert_katakana_to_hiragana(const std::string & text) {
    auto cps = decode_utf8(text);
    std::string out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) {
        out += encode_codepoint(katakana_to_hiragana_cp(cp));
    }
    return out;
}


void CangjieTable::emit_cangjie_tokens(const Entry & entry, std::string & out) {
    for (size_t i = 0; i < entry.code.size(); ++i) {
        out += "[cj_";
        out += entry.code[i];
        out += "]";
    }
    if (!entry.suffix.empty()) {
        out += "[cj_";
        out += entry.suffix;
        out += "]";
    }
    out += "[cj_.]";
}

void CangjieTable::read_tsv_entries(std::istream & f,
                                    std::unordered_map<std::string, std::vector<uint32_t>> & code_to_cps) {
    std::string line;
    while (std::getline(f, line)) {
        TsvRow row;
        if (!parse_tsv_line(line, row)) continue;
        if (m_table.count(row.codepoint)) continue;

        code_to_cps[row.code].push_back(row.codepoint);
        m_table[row.codepoint] = Entry{row.code, ""};
    }
}

void CangjieTable::assign_disambiguation_suffixes(
        const std::unordered_map<std::string, std::vector<uint32_t>> & code_to_cps) {
    for (auto & [cp, entry] : m_table) {
        const auto & siblings = code_to_cps.at(entry.code);
        for (size_t i = 0; i < siblings.size(); ++i) {
            if (siblings[i] == cp && i > 0) {
                entry.suffix = std::to_string(i);
                break;
            }
        }
    }
}

void CangjieTable::load(const std::filesystem::path & tsv_path) {
    m_table.clear();
    std::ifstream f(tsv_path);
    if (!f) {
        throw std::runtime_error("CangjieTable::load: cannot open " + tsv_path.string());
    }

    std::unordered_map<std::string, std::vector<uint32_t>> code_to_cps;
    read_tsv_entries(f, code_to_cps);
    assign_disambiguation_suffixes(code_to_cps);
}

std::string CangjieTable::convert(const std::string & text) const {
    auto cps = decode_utf8(text);
    std::string out;
    out.reserve(text.size() * 8);
    for (uint32_t cp : cps) {
        if (is_cjk_ideograph(cp)) {
            auto it = m_table.find(cp);
            if (it != m_table.end()) {
                emit_cangjie_tokens(it->second, out);
                continue;
            }
        }
        out += encode_codepoint(cp);
    }
    return out;
}


#ifdef TTS_CPP_HAS_MECAB

struct MeCabTagger::Impl {
    mecab_t * tagger = nullptr;
    // MeCab's C API mutates the tagger's internal lattice on every
    // mecab_sparse_tonode() call, and the returned node list points into that
    // lattice until the next call. mecab_tagger() in mtl_tokenizer.cpp hands
    // out a single process-wide tagger, so convert() must serialize the
    // tonode + node walk to stay safe when two threads synthesize `ja` at once.
    std::mutex decode_mutex;
    ~Impl() {
        if (tagger) {
            mecab_destroy(tagger);
            tagger = nullptr;
        }
    }
};

MeCabTagger::MeCabTagger()  : m_impl(std::make_unique<Impl>()) {}
MeCabTagger::~MeCabTagger() = default;
MeCabTagger::MeCabTagger(MeCabTagger &&) noexcept = default;
MeCabTagger & MeCabTagger::operator=(MeCabTagger &&) noexcept = default;

bool MeCabTagger::loaded() const { return m_impl && m_impl->tagger != nullptr; }

void MeCabTagger::load(const std::filesystem::path & dic_dir) {
    const std::string dic_str = dic_dir.string();
    mecab_t * t = create_mecab_tagger(dic_str);
    if (!t) {
        const char * err = mecab_strerror(nullptr);
        throw std::runtime_error(std::string("MeCabTagger::load failed: ") +
                                 (err ? err : "unknown") + " (dic=" + dic_str + ")");
    }
    if (m_impl->tagger) mecab_destroy(m_impl->tagger);
    m_impl->tagger = t;
}

std::string MeCabTagger::convert(const std::string & text) const {
    if (!loaded()) return convert_katakana_to_hiragana(text);

    // Hold the lock across both the tonode call and the node traversal: the
    // node pointers alias the tagger's lattice, which the next tonode call
    // (from another thread) would clobber. See Impl::decode_mutex.
    std::lock_guard<std::mutex> lk(m_impl->decode_mutex);
    const mecab_node_t * node = mecab_sparse_tonode(m_impl->tagger, text.c_str());
    if (!node) return convert_katakana_to_hiragana(text);

    return collect_readings_from_nodes(node);
}

#endif

}  // namespace tts_cpp::chatterbox::text_preprocess

// === Source: supertonic_chunker.cpp ===

#include <algorithm>
#include <cstdint>

namespace tts_cpp::supertonic::detail {
namespace {

// Minimal UTF-8 decoder — same shape as the anon-namespace helpers in
// supertonic_preprocess.cpp.  Kept local so the chunker has no cross-file
// dependency beyond its own header.  Replaces malformed sequences with
// U+FFFD and a 1-byte advance (matches preprocess behaviour for parity).
bool utf8_decode_s12(const char * s, size_t len, size_t & pos, uint32_t & cp) {
    if (pos >= len) return false;
    uint8_t b0 = (uint8_t) s[pos];
    if (b0 < 0x80) { cp = b0; pos += 1; return true; }
    int extra = 0;
    if      ((b0 & 0xE0) == 0xC0) { cp = b0 & 0x1F; extra = 1; }
    else if ((b0 & 0xF0) == 0xE0) { cp = b0 & 0x0F; extra = 2; }
    else if ((b0 & 0xF8) == 0xF0) { cp = b0 & 0x07; extra = 3; }
    else                          { cp = 0xFFFD; pos += 1; return true; }
    if (pos + 1 + extra > len)    { cp = 0xFFFD; pos += 1; return true; }
    for (int i = 0; i < extra; ++i) {
        uint8_t b = (uint8_t) s[pos + 1 + i];
        if ((b & 0xC0) != 0x80) { cp = 0xFFFD; pos += 1; return true; }
        cp = (cp << 6) | (b & 0x3F);
    }
    pos += 1 + extra;
    return true;
}

struct cp_at {
    uint32_t cp;        // code point
    size_t   byte_pos;  // byte offset of this code point in the source string
};

std::vector<cp_at> decode_with_byte_offsets(const std::string & s) {
    std::vector<cp_at> out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        size_t   start = pos;
        uint32_t cp    = 0;
        if (!utf8_decode_s12(s.data(), s.size(), pos, cp)) break;
        out.push_back({cp, start});
    }
    return out;
}

bool is_space_cp_s12(uint32_t cp) {
    return cp == 0x09 || cp == 0x0A || cp == 0x0B || cp == 0x0C || cp == 0x0D ||
           cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// Clause-end punctuation (lower priority than sentence-end).  Includes
// CJK and Arabic equivalents.  Closing brackets count — a clause that
// just ended a parenthetical is a reasonable break point too.
bool is_clause_end_cp(uint32_t cp) {
    switch (cp) {
        case 0x002C: // ,
        case 0x003B: // ;
        case 0x003A: // :
        case 0xFF0C: // ， fullwidth comma
        case 0x3001: // 、 ideographic comma
        case 0xFF1B: // ； fullwidth semicolon
        case 0xFF1A: // ： fullwidth colon
        case 0x060C: // ،  Arabic comma
        case 0x061B: // ؛  Arabic semicolon
        case 0x0029: // )
        case 0x005D: // ]
        case 0x007D: // }
        case 0xFF09: // ）
            return true;
        default:
            return false;
    }
}

// Scan for the first index in (lo, hi] where pred(cps[idx-1].cp) is true.
// Right-first sweep from `target`, then leftward — chunks that end ON
// the punctuation/space read more naturally than chunks that end one
// character before it.  Returns SIZE_MAX if no match.
size_t scan_for(const std::vector<cp_at> & cps,
                size_t target,
                size_t lo,
                size_t hi,
                bool (*pred)(uint32_t),
                bool nearest)
{
    if (hi <= lo + 1) return SIZE_MAX;
    const size_t t = std::clamp(target, lo + 1, hi);
    const auto matches = [&](size_t boundary) {
        const auto cp = cps[boundary - 1].cp;
        if (!pred(cp)) return false;
        if ((cp == '.' || cp == ',') && boundary >= 2 && boundary < cps.size()) {
            const auto digit = [](uint32_t c) { return c >= '0' && c <= '9'; };
            if (digit(cps[boundary - 2].cp) && digit(cps[boundary].cp)) return false;
        }
        return true;
    };
    size_t after = SIZE_MAX;
    for (size_t r = t; r <= hi; ++r) {
        if (matches(r)) { after = r; break; }
    }
    if (!nearest && after != SIZE_MAX) return after;
    for (size_t r = t; r > lo + 1; --r) {
        if (matches(r - 1)) {
            return after == SIZE_MAX || t - (r - 1) <= after - t ? r - 1 : after;
        }
    }
    return after;
}

// Find the best boundary index for splitting.  Two windows:
//
//   `sent_lo..sent_hi`  — wide window for sentence-end punctuation.
//                          Sentence prosody dominates audio quality on
//                          this model (the duration predictor and
//                          attention run per-chunk, so chunk-aligned
//                          sentence breaks let the model phrase
//                          naturally), so sentence search reaches
//                          much further than clause/whitespace.
//
//   `norm_lo..norm_hi`  — tight user-controlled window for clause and
//                          whitespace fallbacks when no sentence is in
//                          reach.  Hard-cut at `norm_hi` as last
//                          resort.  Continuation flag in the engine
//                          makes the resulting mid-clause chunk audio
//                          tolerable; the bigger seam artifacts (small
//                          pauses, rate shifts) are inherent to
//                          per-chunk synthesis on a non-streaming-
//                          trained model and can't be removed at this
//                          layer.
//
// Returns the index AFTER the break (chunk = cps[start..break)).
size_t scan_for_conjunction(const std::vector<cp_at> & cps,
                            size_t target,
                            size_t lo,
                            size_t hi,
                            bool nearest) {
    if (hi <= lo + 1) return SIZE_MAX;
    const size_t t = std::clamp(target, lo + 1, hi);
    auto is_conj_at = [&](size_t boundary) -> bool {
        if (boundary == 0 || boundary >= cps.size()) return false;
        if (!is_space_cp_s12(cps[boundary - 1].cp)) return false;
        // Read the next lowercase ASCII/UTF-8 word starting at boundary
        std::string word;
        for (size_t i = boundary; i < cps.size() && word.size() < 12; ++i) {
            const uint32_t c = cps[i].cp;
            if (is_space_cp_s12(c) || c == ',' || c == ';' || c == ':' || c == '.') break;
            if (c >= 'A' && c <= 'Z') word.push_back(static_cast<char>(c + 32));
            else if (c < 0x80) word.push_back(static_cast<char>(c));
            else if (c == 0x00E7 || c == 0x00C7) word += "\xc3\xa7"; // ç
            else if (c == 0x00FC || c == 0x00DC) word += "\xc3\xbc"; // ü
            else return false;
        }
        return word == "ve" || word == "ama" || word == "fakat" || word == "ancak" ||
               word == "veya" || word == "\xc3\xa7\xc3\xbcnk\xc3\xbc" || word == "i\xc3\xa7in" ||
               word == "and" || word == "but" || word == "because" || word == "or" ||
               word == "so" || word == "while" || word == "when" || word == "with";
    };
    size_t after = SIZE_MAX;
    for (size_t r = t; r <= hi; ++r) {
        if (is_conj_at(r)) { after = r; break; }
    }
    if (!nearest && after != SIZE_MAX) return after;
    for (size_t r = t; r > lo + 1; --r) {
        if (is_conj_at(r - 1)) {
            return after == SIZE_MAX || t - (r - 1) <= after - t ? r - 1 : after;
        }
    }
    return after;
}

size_t pick_break(const std::vector<cp_at> & cps,
                  size_t target,
                  size_t sent_lo, size_t sent_hi,
                  size_t norm_lo, size_t norm_hi, bool nearest)
{
    if (size_t b = scan_for(cps, target, sent_lo, sent_hi, is_sentence_end_cp, nearest);
        b != SIZE_MAX) return b;
    if (size_t b = scan_for(cps, target, norm_lo, norm_hi, is_clause_end_cp, nearest);
        b != SIZE_MAX) return b;
    if (size_t b = scan_for_conjunction(cps, target, norm_lo, norm_hi, nearest);
        b != SIZE_MAX) return b;
    if (size_t b = scan_for(cps, target, norm_lo, norm_hi, is_space_cp_s12, nearest);
        b != SIZE_MAX) return b;
    return norm_hi;  // hard cut
}

std::string slice_to_string(const std::vector<cp_at> & cps,
                            size_t start_idx,
                            size_t end_idx,
                            const std::string & source) {
    if (start_idx >= end_idx) return {};
    const size_t byte_start = cps[start_idx].byte_pos;
    const size_t byte_end   = (end_idx < cps.size())
                                ? cps[end_idx].byte_pos
                                : source.size();
    std::string out = source.substr(byte_start, byte_end - byte_start);

    // Trim leading + trailing whitespace at the code-point level.  Done
    // by scanning the slice — cheaper than re-decoding given the slice
    // is typically tens of bytes.
    size_t l = 0;
    while (l < out.size() && (out[l] == ' ' || out[l] == '\t' ||
                              out[l] == '\n' || out[l] == '\r')) ++l;
    size_t r = out.size();
    while (r > l && (out[r - 1] == ' ' || out[r - 1] == '\t' ||
                     out[r - 1] == '\n' || out[r - 1] == '\r')) --r;
    return out.substr(l, r - l);
}

size_t pick_next_chunk_break(const std::vector<cp_at> & cps,
                             size_t start,
                             int target_this,
                             int min_chunk,
                             int tol_pct,
                             int ceiling,
                             bool is_first_chunk) {
    const size_t total = cps.size();
    if (start >= total) return total;

    const int64_t target = target_this;
    const int64_t allowance = target * tol_pct / 100;
    int64_t norm_lo_rel = std::max<int64_t>(min_chunk, target - allowance);
    int64_t norm_hi_rel = target + allowance;
    if (!is_first_chunk) norm_hi_rel = std::min<int64_t>(norm_hi_rel, ceiling);
    norm_hi_rel     = std::max(norm_hi_rel, norm_lo_rel);

    int64_t sent_lo_rel = std::max<int64_t>(1, target / 2);
    // Keep the very first chunk tightly bounded (~1.4x target) for low TTFA instead of
    // stretching across 2x-length sentences; later chunks keep the wider sentence window.
    int64_t sent_hi_rel = is_first_chunk
        ? std::max(norm_hi_rel, target + target * 40 / 100)
        : std::min<int64_t>(target * 2, ceiling);
    sent_lo_rel     = std::max<int64_t>(sent_lo_rel, min_chunk);
    sent_hi_rel     = std::max(sent_hi_rel, sent_lo_rel);

    const size_t norm_lo = std::min(start + static_cast<size_t>(norm_lo_rel), total);
    const size_t norm_hi = std::min(start + static_cast<size_t>(norm_hi_rel), total);
    const size_t sent_lo = std::min(start + static_cast<size_t>(sent_lo_rel), total);
    const size_t sent_hi = std::min(start + static_cast<size_t>(sent_hi_rel), total);

    const size_t stop_cap = is_first_chunk ? static_cast<size_t>(sent_hi_rel) : static_cast<size_t>(norm_hi_rel);
    if (norm_hi <= start + 1 || total - start <= stop_cap) {
        return total;
    }
    const size_t target_abs = std::min(start + static_cast<size_t>(target_this), total);
    return pick_break(cps, target_abs, sent_lo, sent_hi, norm_lo, norm_hi, true);
}

std::filesystem::path hw_profile_cache_path() {
#ifdef _WIN32
    const char * base = std::getenv("LOCALAPPDATA");
    if (!base || !base[0]) base = std::getenv("USERPROFILE");
    if (!base || !base[0]) return {};
    return std::filesystem::path(base) / "assistvoxflow" / "hw_profile.json";
#else
    const char * xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0]) {
        return std::filesystem::path(xdg) / "assistvoxflow" / "hw_profile.json";
    }
    const char * home = std::getenv("HOME");
    if (!home || !home[0]) return {};
    return std::filesystem::path(home) / ".cache" / "assistvoxflow" / "hw_profile.json";
#endif
}

double load_hw_rtf_ema(const std::string & profile_key) {
    try {
        const auto p = hw_profile_cache_path();
        if (p.empty() || !std::filesystem::exists(p)) return 0.0;
        std::ifstream ifs(p);
        if (!ifs) return 0.0;
        const auto j = assistvoxflow::core::JsonValue::parse(ifs);
        if (const auto * entry = j.find(profile_key); entry && entry->is_object()) {
            return entry->value_double("rtf_ema", 0.0);
        }
    } catch (...) {
    }
    return 0.0;
}

void save_hw_rtf_ema(const std::string & profile_key, double rtf_ema) {
    if (rtf_ema <= 0.0) return;
    try {
        const auto p = hw_profile_cache_path();
        if (p.empty()) return;
        std::filesystem::create_directories(p.parent_path());
        auto j = assistvoxflow::core::JsonValue::make_object();
        if (std::filesystem::exists(p)) {
            std::ifstream ifs(p);
            if (ifs) {
                try {
                    auto parsed = assistvoxflow::core::JsonValue::parse(ifs);
                    if (parsed.is_object()) j = std::move(parsed);
                } catch (...) {}
            }
        }
        int prev_samples = 0;
        if (const auto * entry = j.find(profile_key); entry && entry->is_object()) {
            prev_samples = entry->value_int("samples", 0);
        }
        auto rec = assistvoxflow::core::JsonValue::make_object();
        rec["rtf_ema"] = rtf_ema;
        rec["samples"] = prev_samples + 1;
        j[profile_key] = std::move(rec);
        const auto tmp = p.string() + ".tmp";
        {
            std::ofstream ofs(tmp, std::ios::trunc);
            if (!ofs) return;
            ofs << j.dump(2) << '\n';
        }
        std::filesystem::rename(tmp, p);
    } catch (...) {
    }
}

struct BiquadState {
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    void set_low_shelf(double sr, double freq_hz, double gain_db, double q = 0.707) {
        const double A = std::pow(10.0, gain_db / 40.0);
        const double w0 = 2.0 * M_PI * freq_hz / sr;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double two_sqrt_a_alpha = 2.0 * std::sqrt(A) * alpha;
        const double a0 = (A + 1.0) + (A - 1.0) * cw + two_sqrt_a_alpha;
        b0 = (A * ((A + 1.0) - (A - 1.0) * cw + two_sqrt_a_alpha)) / a0;
        b1 = (2.0 * A * ((A - 1.0) - (A + 1.0) * cw)) / a0;
        b2 = (A * ((A + 1.0) - (A - 1.0) * cw - two_sqrt_a_alpha)) / a0;
        a1 = (-2.0 * ((A - 1.0) + (A + 1.0) * cw)) / a0;
        a2 = ((A + 1.0) + (A - 1.0) * cw - two_sqrt_a_alpha) / a0;
    }

    void set_high_shelf(double sr, double freq_hz, double gain_db, double q = 0.707) {
        const double A = std::pow(10.0, gain_db / 40.0);
        const double w0 = 2.0 * M_PI * freq_hz / sr;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double two_sqrt_a_alpha = 2.0 * std::sqrt(A) * alpha;
        const double a0 = (A + 1.0) - (A - 1.0) * cw + two_sqrt_a_alpha;
        b0 = (A * ((A + 1.0) + (A - 1.0) * cw + two_sqrt_a_alpha)) / a0;
        b1 = (-2.0 * A * ((A - 1.0) + (A + 1.0) * cw)) / a0;
        b2 = (A * ((A + 1.0) + (A - 1.0) * cw - two_sqrt_a_alpha)) / a0;
        a1 = (2.0 * ((A - 1.0) - (A + 1.0) * cw)) / a0;
        a2 = ((A + 1.0) - (A - 1.0) * cw - two_sqrt_a_alpha) / a0;
    }

    void set_peaking(double sr, double freq_hz, double gain_db, double q = 0.9) {
        const double A = std::pow(10.0, gain_db / 40.0);
        const double w0 = 2.0 * M_PI * freq_hz / sr;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double a0 = 1.0 + alpha / A;
        b0 = (1.0 + alpha * A) / a0;
        b1 = (-2.0 * cw) / a0;
        b2 = (1.0 - alpha * A) / a0;
        a1 = (-2.0 * cw) / a0;
        a2 = (1.0 - alpha / A) / a0;
    }

    float step(float x) {
        const double dx = static_cast<double>(x);
        const double y = b0 * dx + z1;
        z1 = b1 * dx - a1 * y + z2;
        z2 = b2 * dx - a2 * y;
        return static_cast<float>(y);
    }
};

struct ChunkAudioMaster {
    float dc_prev_x = 0.0f;
    float dc_prev_y = 0.0f;
    int configured_sr = 0;
    BiquadState warmth_shelf;
    BiquadState presence_peak;
    BiquadState deess_shelf;

    void process(std::vector<float> & pcm, bool level_rms = true, int sr = 44100) {
        if (pcm.empty()) return;
        if (sr > 0 && configured_sr != sr) {
            configured_sr = sr;
            // Balanced studio presence: subtle low warmth (+0.9 dB @ 220 Hz),
            // vocal presence/clarity (+1.4 dB @ 3.2 kHz), gentle top-end taming (-0.8 dB @ 6.8 kHz).
            warmth_shelf.set_low_shelf(static_cast<double>(sr), 220.0, 0.9);
            presence_peak.set_peaking(static_cast<double>(sr), 3200.0, 1.4, 0.9);
            deess_shelf.set_high_shelf(static_cast<double>(sr), 6800.0, -0.8);
        }
        // 1. 1-pole DC blocker + stateful tonal shaping (zero inter-chunk clicks)
        for (float & s : pcm) {
            const float x = s;
            const float y = x - dc_prev_x + 0.995f * dc_prev_y;
            dc_prev_x = x;
            dc_prev_y = y;
            s = configured_sr > 0
                ? deess_shelf.step(presence_peak.step(warmth_shelf.step(y)))
                : y;
        }
        // 2. Gentle active-speech RMS leveling across chunks (~ -18 dBFS target = 0.125)
        if (level_rms) {
            double sq_sum = 0.0;
            size_t active = 0;
            for (float s : pcm) {
                if (std::abs(s) > 0.01f) {
                    sq_sum += static_cast<double>(s) * static_cast<double>(s);
                    ++active;
                }
            }
            if (active >= 512) {
                const float cur_rms = static_cast<float>(std::sqrt(sq_sum / static_cast<double>(active)));
                if (cur_rms > 0.02f) {
                    const float gain = std::clamp(0.125f / cur_rms, 0.75f, 1.35f);
                    for (float & s : pcm) s *= gain;
                }
            }
        }
        // 3. Smooth -1 dBFS soft limiter eliminates hard clipping
        constexpr float kThr = 0.85f;
        constexpr float kKnee = 0.13f;
        for (float & s : pcm) {
            const float ax = std::abs(s);
            if (ax > kThr) {
                const float sign = (s >= 0.0f) ? 1.0f : -1.0f;
                s = sign * (kThr + kKnee * std::tanh((ax - kThr) / kKnee));
            }
        }
    }
};

} // namespace

// Sentence-end punctuation across ASCII, CJK, Devanagari, and the
// extended Unicode punctuation range.  Conservative — symbols that
// can be sentence-terminating but ambiguous (e.g. ellipsis "…") are
// intentionally excluded since they often continue a thought.
//
// Public (declared in supertonic_chunker.h) so the engine's per-chunk
// "does this end on a natural sentence terminator?" helper shares the
// same table — additions (e.g. Ethiopic ።, Tibetan ། later) land in
// one place instead of needing to be synced across compilation units.
bool is_sentence_end_cp(uint32_t cp) {
    switch (cp) {
        case 0x002E: // .
        case 0x003F: // ?
        case 0x0021: // !
        case 0x3002: // 。  CJK ideographic full stop
        case 0xFF1F: // ？ fullwidth question mark
        case 0xFF01: // ！ fullwidth exclamation mark
        case 0x203C: // ‼ double exclamation
        case 0x2047: // ⁇ double question
        case 0x2048: // ⁈ question exclamation
        case 0x2049: // ⁉ exclamation question
        case 0x0964: // ।  Devanagari danda
        case 0x0965: // ॥  Devanagari double danda
        case 0x06D4: // ۔  Urdu full stop
            return true;
        default:
            return false;
    }
}

} // namespace tts_cpp::supertonic::detail

// === Source: supertonic_pace.cpp ===


#include <stdexcept>

namespace tts_cpp::supertonic::detail {

namespace {

namespace ctl = ::tts_cpp::controls;

constexpr ctl::EngineId k_engine = ctl::EngineId::Supertonic;
constexpr float         k_no_pace_factor = 1.0f;

}  // namespace

float resolve_pace_factor(float speed, const std::string & pace) {
    if (pace.empty()) return k_no_pace_factor;
    if (speed > 0.0f) {
        throw std::invalid_argument(
            "Supertonic Engine: set either speed (exact multiplier) or pace "
            "(slow|moderate|fast), not both");
    }
    return ctl::pace_rate_factor(ctl::canon_pace(k_engine, pace));
}

float apply_pace_factor(float speed, float pace_factor, float default_speed) {
    return speed > 0.0f ? speed : default_speed * pace_factor;
}

}  // namespace tts_cpp::supertonic::detail

// === Source: supertonic_voice_json.cpp ===

#include <fstream>
#include <sstream>

namespace tts_cpp::supertonic::detail {

using json = assistvoxflow::core::JsonValue;

namespace {

// A voice field is either the canonical `{ "data": [...] }` object or a
// bare `[...]` array. Returns the data array, or nullptr when neither.
const json * find_data_array(const json & field) {
    if (field.is_object()) {
        return field.find("data");
    }
    if (field.is_array()) {
        return &field;
    }
    return nullptr;
}

bool to_f32_vector(const json & arr, std::vector<float> & out) {
    out.clear();
    out.reserve(arr.size());
    for (const auto & v : arr.as_array()) {
        if (!v.is_number()) {
            return false;
        }
        out.push_back(v.as_float());
    }
    return true;
}

// Product of a shape array.  Sets ok=false if any dimension is not a
// positive integer — a zero / negative / non-integer dim is an invalid
// shape, not a tensor we should silently accept.
long long shape_product(const json & shape, bool & ok) {
    long long prod = 1;
    ok = true;
    for (const auto & dim : shape.as_array()) {
        if (!dim.is_integer() || !dim.is_unsigned() || dim.as_i64() <= 0) {
            ok = false;
            return 0;
        }
        const long long d = dim.as_i64();
        if (prod > std::numeric_limits<long long>::max() / d) {
            ok = false;
            return 0;
        }
        prod *= d;
    }
    return prod;
}

// `shape` is optional; when present it must be a non-empty array of
// positive integers whose product equals the flattened data length.
bool shape_matches_data(const json & field, size_t data_len, std::string * mismatch) {
    if (!field.is_object()) {
        return true;
    }
    const auto * sit = field.find("shape");
    if (!sit) {
        return true;
    }
    if (!sit->is_array() || sit->empty()) {
        if (mismatch) {
            *mismatch = "shape must be a non-empty array of positive integers";
        }
        return false;
    }
    bool ok = false;
    const long long prod = shape_product(*sit, ok);
    if (!ok) {
        if (mismatch) {
            *mismatch = "shape must contain only positive integer dimensions";
        }
        return false;
    }
    if (static_cast<size_t>(prod) != data_len) {
        if (mismatch) {
            *mismatch = "shape product " + std::to_string(prod) +
                        " != data length " + std::to_string(data_len);
        }
        return false;
    }
    return true;
}

bool read_f32_field(const json & node, const char * key,
                    std::vector<float> & out, std::string * err) {
    const auto * field = node.find(key);
    if (!field) {
        if (err) *err = std::string("voice json: missing '") + key + "'";
        return false;
    }

    const json * data = find_data_array(*field);
    if (!data || !data->is_array()) {
        if (err) *err = std::string("voice json: '") + key +
                        "' must be an object with a 'data' array or a bare array";
        return false;
    }

    if (!to_f32_vector(*data, out)) {
        if (err) *err = std::string("voice json: '") + key +
                        "'.data contains a non-numeric element";
        return false;
    }

    std::string mismatch;
    if (!shape_matches_data(*field, out.size(), &mismatch)) {
        if (err) *err = std::string("voice json: '") + key + "' " + mismatch;
        return false;
    }

    return true;
}

void read_optional_name(const json & j, external_voice & out) {
    if (const auto * nit = j.find("name"); nit && nit->is_string()) {
        out.name = nit->as_string();
        return;
    }
    if (const auto * mit = j.find("metadata"); mit && mit->is_object()) {
        if (const auto * mnit = mit->find("name"); mnit && mnit->is_string()) {
            out.name = mnit->as_string();
        }
    }
}

}  // namespace

bool parse_supertonic_voice_json(const std::string & json_text,
                                 external_voice & out,
                                 std::string * err) {
    json j;
    try {
        j = json::parse(json_text);
    } catch (const std::exception & e) {
        if (err) *err = std::string("voice json: parse error: ") + e.what();
        return false;
    }

    if (!j.is_object()) {
        if (err) *err = "voice json: top-level value must be an object";
        return false;
    }

    if (!read_f32_field(j, "style_ttl", out.ttl, err)) return false;
    if (!read_f32_field(j, "style_dp", out.dp, err)) return false;

    if (out.ttl.empty() || out.dp.empty()) {
        if (err) *err = "voice json: style_ttl and style_dp must be non-empty";
        return false;
    }

    read_optional_name(j, out);
    return true;
}

bool load_supertonic_voice_json_file(const std::string & path,
                                     external_voice & out,
                                     std::string * err) {
    // Generous upper bound on a voice JSON.  A full voice is ~13k floats
    // (style_ttl [1,50,256] + style_dp [1,8,16]); even at full text
    // precision that's well under a megabyte.  16 MiB leaves headroom for
    // metadata while rejecting a pathological / malicious file before we
    // read it whole and build a DOM.
    constexpr std::streamoff MAX_VOICE_JSON_BYTES = 16 * 1024 * 1024;

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "voice json: cannot open file: " + path;
        return false;
    }
    const std::streamoff size = f.tellg();
    if (size > MAX_VOICE_JSON_BYTES) {
        if (err) {
            *err = "voice json: file too large (" + std::to_string(size) +
                   " bytes > " + std::to_string(MAX_VOICE_JSON_BYTES) + " byte limit)";
        }
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_supertonic_voice_json(ss.str(), out, err);
}

}  // namespace tts_cpp::supertonic::detail

// === Source: supertonic_preprocess.cpp ===

#include <algorithm>
#include <cctype>
#include <stdexcept>

#include "models/supertonic/supertonic_unicode_tables.inc"

namespace tts_cpp::supertonic::detail {
namespace {

bool utf8_decode_s15(const char * s, size_t len, size_t & pos, uint32_t & cp) {
    if (pos >= len) return false;
    uint8_t b0 = (uint8_t) s[pos];
    if (b0 < 0x80) {
        cp = b0;
        pos += 1;
        return true;
    }
    int extra = 0;
    if ((b0 & 0xE0) == 0xC0) { cp = b0 & 0x1F; extra = 1; }
    else if ((b0 & 0xF0) == 0xE0) { cp = b0 & 0x0F; extra = 2; }
    else if ((b0 & 0xF8) == 0xF0) { cp = b0 & 0x07; extra = 3; }
    else { cp = 0xFFFD; pos += 1; return true; }
    if (pos + 1 + extra > len) { cp = 0xFFFD; pos += 1; return true; }
    for (int i = 0; i < extra; ++i) {
        uint8_t b = (uint8_t) s[pos + 1 + i];
        if ((b & 0xC0) != 0x80) { cp = 0xFFFD; pos += 1; return true; }
        cp = (cp << 6) | (b & 0x3F);
    }
    pos += 1 + extra;
    return true;
}

void utf8_append(uint32_t cp, std::string & out) {
    if (cp < 0x80) {
        out.push_back((char) cp);
    } else if (cp < 0x800) {
        out.push_back((char) (0xC0 | (cp >> 6)));
        out.push_back((char) (0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char) (0xE0 | (cp >> 12)));
        out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char) (0xF0 | (cp >> 18)));
        out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (cp & 0x3F)));
    }
}

std::vector<uint32_t> utf8_to_cps(const std::string & s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t pos = 0;
    uint32_t cp = 0;
    while (utf8_decode_s15(s.data(), s.size(), pos, cp)) out.push_back(cp);
    return out;
}

std::string cps_to_utf8(const std::vector<uint32_t> & cps) {
    std::string out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) utf8_append(cp, out);
    return out;
}

const mtl_unicode_entry * find_entry(const mtl_unicode_entry * table, size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) >> 1;
        uint32_t c = table[mid].cp;
        if (c == cp) return &table[mid];
        if (c < cp) lo = mid + 1;
        else hi = mid;
    }
    return nullptr;
}

void append_nfkd_cp(uint32_t cp, std::vector<uint32_t> & out) {
    if (cp >= 0xAC00 && cp <= 0xD7A3) {
        uint32_t base = cp - 0xAC00;
        uint32_t l = 0x1100 + base / (21 * 28);
        uint32_t v = 0x1161 + (base % (21 * 28)) / 28;
        uint32_t t = base % 28;
        out.push_back(l);
        out.push_back(v);
        if (t != 0) out.push_back(0x11A7 + t);
        return;
    }
    const auto * e = find_entry(k_mtl_nfkd_table, k_mtl_nfkd_table_len, cp);
    if (e) {
        for (uint32_t i = 0; i < e->length; ++i) out.push_back(k_mtl_nfkd_data[e->offset + i]);
    } else {
        out.push_back(cp);
    }
}

bool is_emoji_or_symbol(uint32_t cp) {
    return (cp >= 0x1F600 && cp <= 0x1F64F) ||
           (cp >= 0x1F300 && cp <= 0x1F5FF) ||
           (cp >= 0x1F680 && cp <= 0x1F6FF) ||
           (cp >= 0x1F700 && cp <= 0x1F77F) ||
           (cp >= 0x1F780 && cp <= 0x1F7FF) ||
           (cp >= 0x1F800 && cp <= 0x1F8FF) ||
           (cp >= 0x1F900 && cp <= 0x1F9FF) ||
           (cp >= 0x1FA00 && cp <= 0x1FA6F) ||
           (cp >= 0x1FA70 && cp <= 0x1FAFF) ||
           (cp >= 0x2600 && cp <= 0x26FF) ||
           (cp >= 0x2700 && cp <= 0x27BF) ||
           (cp >= 0x1F1E6 && cp <= 0x1F1FF);
}

bool is_space_cp_s15(uint32_t cp) {
    return cp == 0x09 || cp == 0x0A || cp == 0x0B || cp == 0x0C || cp == 0x0D ||
           cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

void replace_all(std::string & s, const std::string & from, const std::string & to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

std::string collapse_spaces(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    bool prev_space = true;
    for (unsigned char ch : s) {
        bool sp = std::isspace(ch) != 0;
        if (sp) {
            if (!prev_space) out.push_back(' ');
            prev_space = true;
        } else {
            out.push_back((char) ch);
            prev_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

bool has_terminal_punct(const std::string & s) {
    if (s.empty()) return false;
    std::vector<uint32_t> cps = utf8_to_cps(s);
    if (cps.empty()) return false;
    uint32_t cp = cps.back();
    switch (cp) {
        case '.': case '!': case '?': case ';': case ':': case ',': case '\'':
        case '"': case ')': case ']': case '}': case 0x2026: case 0x3002:
        case 0x300D: case 0x300F: case 0x3011: case 0x3009: case 0x300B:
        case 0x203A: case 0x00BB:
            return true;
        default:
            return false;
    }
}

// Legacy built-in allowlist (Supertonic v1/v2).  Used only as the fallback
// when the caller does not supply the model's `supertonic.languages` array.
bool is_supported_language(const std::string & language) {
    return language == "en" || language == "ko" || language == "es" ||
           language == "pt" || language == "fr";
}

bool is_language_allowed(const std::string & language,
                         const std::vector<std::string> * supported) {
    if (supported == nullptr || supported->empty()) {
        return is_supported_language(language);
    }
    return std::find(supported->begin(), supported->end(), language) != supported->end();
}

} // namespace

std::string supertonic_preprocess_text(const std::string & text,
                                       const std::string & language,
                                       const std::string & language_wrap_mode,
                                       bool is_continuation,
                                       const std::vector<std::string> * supported_languages) {
    if (!is_language_allowed(language, supported_languages)) {
        throw std::runtime_error("invalid Supertonic language: " + language);
    }

    std::vector<uint32_t> nfkd;
    for (uint32_t cp : utf8_to_cps(text)) append_nfkd_cp(cp, nfkd);

    std::vector<uint32_t> filtered;
    filtered.reserve(nfkd.size());
    for (uint32_t cp : nfkd) {
        if (is_emoji_or_symbol(cp)) continue;
        if (cp == 0x2013 || cp == 0x2011 || cp == 0x2014) cp = '-';
        else if (cp == '_' || cp == '[' || cp == ']' || cp == '|' || cp == '/' ||
                 cp == '#' || cp == 0x2192 || cp == 0x2190) cp = ' ';
        else if (cp == 0x201C || cp == 0x201D) cp = '"';
        else if (cp == 0x2018 || cp == 0x2019 || cp == 0x00B4 || cp == '`') cp = '\'';
        if (cp == 0x2665 || cp == 0x2606 || cp == 0x2661 || cp == 0x00A9 || cp == '\\') continue;
        if (is_space_cp_s15(cp)) cp = ' ';
        filtered.push_back(cp);
    }

    std::string s = cps_to_utf8(filtered);
    replace_all(s, "@", " at ");
    replace_all(s, "e.g.,", "for example, ");
    replace_all(s, "i.e.,", "that is, ");

    replace_all(s, " ,", ",");
    replace_all(s, " .", ".");
    replace_all(s, " !", "!");
    replace_all(s, " ?", "?");
    replace_all(s, " ;", ";");
    replace_all(s, " :", ":");
    replace_all(s, " '", "'");

    while (s.find("\"\"") != std::string::npos) replace_all(s, "\"\"", "\"");
    while (s.find("''") != std::string::npos) replace_all(s, "''", "'");
    while (s.find("``") != std::string::npos) replace_all(s, "``", "`");

    s = collapse_spaces(s);
    // Skip the auto-period for continuation chunks (streaming).  The
    // model was trained on sentence-terminated input; on chunked mid-
    // utterance text a fake period makes it speak the stub as a
    // complete sentence with falling intonation + trailing artifacts.
    // Continuation chunks pass through with their natural ending (word,
    // comma, etc.) so the model isn't lied to about sentence end.
    if (!is_continuation && !has_terminal_punct(s)) s += ".";
    if (language_wrap_mode == "none") return s;
    if (language_wrap_mode == "prefix") return "<" + language + ">" + s + " ";
    if (language_wrap_mode == "open_close") return "<" + language + ">" + s + "</" + language + ">";
    throw std::runtime_error("invalid Supertonic language_wrap_mode: " + language_wrap_mode);
}

bool supertonic_text_to_ids(const supertonic_model & model,
                            const std::string & text,
                            const std::string & language,
                            std::vector<int32_t> & ids,
                            std::string * normalized_text,
                            std::string * error,
                            bool is_continuation) {
    try {
        std::string normalized = supertonic_preprocess_text(
            text, language, model.hparams.language_wrap_mode, is_continuation,
            &model.languages);
        std::vector<uint32_t> cps = utf8_to_cps(normalized);
        ids.clear();
        ids.reserve(cps.size());
        for (uint32_t cp : cps) {
            if (cp >= model.unicode_indexer.size()) {
                throw std::runtime_error("unsupported character outside Unicode indexer");
            }
            int32_t id = model.unicode_indexer[cp];
            if (id < 0) {
                throw std::runtime_error("unsupported character U+" + std::to_string(cp));
            }
            ids.push_back(id);
        }
        if (normalized_text) *normalized_text = normalized;
        if (error) error->clear();
        return true;
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return false;
    }
}

} // namespace tts_cpp::supertonic::detail

// === Source: supertonic_engine.cpp ===
#define TTS_CPP_BUILD

// Vulkan adapter description in `backend_name()` is now resolved
// through the registry API (`ggml_backend_get_device` +
// `ggml_backend_dev_description`) so no per-backend header include
// is needed.  Same change other call sites went through to drop the
// hard dep on `ggml-vulkan.h` under `GGML_BACKEND_DL=ON`.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace tts_cpp::supertonic {

using namespace detail;

namespace {

std::string supertonic_setup_hint(const std::string & path) {
    return "Supertonic GGUF not found: " + path + "\n"
           "Create the local model first, for example:\n"
           "  bash scripts/setup-supertonic2.sh\n"
           "or for the English-only bundle:\n"
           "  bash scripts/setup-supertonic2.sh --arch supertonic\n"
           "Model GGUFs live under models/ and are intentionally ignored by git.";
}

std::vector<float> read_tensor_f32(ggml_tensor * t) {
    std::vector<float> out((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    return out;
}

// NumPy RandomState-compatible MT19937 + standard_normal().  This matches the
// legacy np.random.seed(seed); np.random.randn(...) sequence used by the ONNX
// reference dumper.  std::normal_distribution is intentionally not used here:
// its transform is implementation-defined and produced audibly different
// Supertonic samples for the same seed.
class numpy_random_state {
public:
    explicit numpy_random_state(uint32_t seed) {
        mt_[0] = seed;
        for (int i = 1; i < N; ++i) {
            mt_[i] = 1812433253U * (mt_[i - 1] ^ (mt_[i - 1] >> 30)) + (uint32_t)i;
        }
        index_ = N;
    }

    float standard_normal() {
        if (has_gauss_) {
            has_gauss_ = false;
            return (float) gauss_;
        }
        double x1 = 0.0, x2 = 0.0, r2 = 0.0;
        do {
            x1 = 2.0 * uniform_double() - 1.0;
            x2 = 2.0 * uniform_double() - 1.0;
            r2 = x1 * x1 + x2 * x2;
        } while (r2 >= 1.0 || r2 == 0.0);
        const double f = std::sqrt(-2.0 * std::log(r2) / r2);
        gauss_ = x1 * f;
        has_gauss_ = true;
        return (float)(x2 * f);
    }

private:
    static constexpr int N = 624;
    static constexpr int M = 397;
    static constexpr uint32_t MATRIX_A = 0x9908b0dfU;
    static constexpr uint32_t UPPER_MASK = 0x80000000U;
    static constexpr uint32_t LOWER_MASK = 0x7fffffffU;

    uint32_t mt_[N]{};
    int index_ = N + 1;
    bool has_gauss_ = false;
    double gauss_ = 0.0;

    uint32_t uint32() {
        static const uint32_t mag01[2] = {0x0U, MATRIX_A};
        if (index_ >= N) {
            int kk = 0;
            for (; kk < N - M; ++kk) {
                uint32_t y = (mt_[kk] & UPPER_MASK) | (mt_[kk + 1] & LOWER_MASK);
                mt_[kk] = mt_[kk + M] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            for (; kk < N - 1; ++kk) {
                uint32_t y = (mt_[kk] & UPPER_MASK) | (mt_[kk + 1] & LOWER_MASK);
                mt_[kk] = mt_[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            uint32_t y = (mt_[N - 1] & UPPER_MASK) | (mt_[0] & LOWER_MASK);
            mt_[N - 1] = mt_[M - 1] ^ (y >> 1) ^ mag01[y & 0x1U];
            index_ = 0;
        }
        uint32_t y = mt_[index_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= (y >> 18);
        return y;
    }

    double uniform_double() {
        const uint32_t a = uint32() >> 5;
        const uint32_t b = uint32() >> 6;
        return (a * 67108864.0 + b) / 9007199254740992.0;
    }
};

// Heuristic: does this chunk end at a natural sentence terminator?
// Used by streaming to decide whether to skip the auto-appended period
// (continuation chunks) or keep it (complete-sentence chunks).  Commas
// and other clause punctuation are NOT counted here — chunks ending in
// a comma still want is_continuation=true so the model hears them as
// a continuation, not a mini-sentence.
//
// Trims trailing whitespace, then decodes the final UTF-8 code point
// and delegates to the chunker's `is_sentence_end_cp` so the
// terminator table is defined in exactly one place (see
// supertonic_chunker.cpp).
bool chunk_ends_with_sentence_term(const std::string & s) {
    size_t i = s.size();
    while (i > 0 && (s[i - 1] == ' ' || s[i - 1] == '\t' ||
                     s[i - 1] == '\n' || s[i - 1] == '\r')) --i;
    if (i == 0) return false;
    // Walk back to the leading byte of the final UTF-8 sequence.
    size_t pos = i - 1;
    while (pos > 0 && ((uint8_t) s[pos] & 0xC0) == 0x80) --pos;
    const size_t bytes = i - pos;
    uint32_t cp = 0;
    if      (bytes == 1) cp = (uint8_t) s[pos];
    else if (bytes == 2) cp = ((s[pos] & 0x1F) << 6) | (s[pos + 1] & 0x3F);
    else if (bytes == 3) cp = ((s[pos] & 0x0F) << 12) |
                              ((s[pos + 1] & 0x3F) << 6) |
                              (s[pos + 2] & 0x3F);
    else if (bytes == 4) cp = ((s[pos] & 0x07) << 18) |
                              ((s[pos + 1] & 0x3F) << 12) |
                              ((s[pos + 2] & 0x3F) << 6) |
                              (s[pos + 3] & 0x3F);
    return detail::is_sentence_end_cp(cp);
}

} // namespace

struct Engine::Impl {
    EngineOptions    opts;
    supertonic_model model;
    std::atomic<bool> cancel_flag{false};
    // round 7 — voice ttl/dp host cache. Populated
    // lazily on first `synthesize()` call per voice; subsequent
    // calls hit the cache and skip the GPU→host download (2 sync
    // points per call eliminated on Vulkan / OpenCL).  See the
    // contract on `voice_host_cache` in supertonic_internal.h.
    voice_host_cache voices_host;

    // resolved external (cloned) voice. When
    // `use_external_voice` is set, synthesis feeds these host vectors
    // directly instead of looking the voice up by name in `model.voices`
    // (and so bypasses `voices_host`, which only caches baked tensors).
    // Parsed + dimension-validated once in the ctor.
    bool               use_external_voice = false;
    std::vector<float> ext_style_ttl;
    std::vector<float> ext_style_dp;

    float pace_factor = 1.0f;

    explicit Impl(const EngineOptions & o)
        : opts(o) {
        if (opts.model_gguf_path.empty()) {
            throw std::runtime_error("Supertonic Engine: model_gguf_path is required");
        }
        if (!std::filesystem::exists(opts.model_gguf_path)) {
            throw std::runtime_error(supertonic_setup_hint(opts.model_gguf_path));
        }
        // fail fast on an unsupported output frequency.
        validate_output_sample_rate(opts.output_sample_rate, "supertonic::Engine");
        pace_factor = detail::resolve_pace_factor(opts.speed, opts.pace);
        // Wire backends_dir + opencl_cache_dir BEFORE any backend
        // init. First-Engine-wins across the whole process; second
        // and later Engines reuse the already-loaded registry. See
        // backend_selection.cpp.
        if (!opts.backends_dir.empty()) {
            ::tts_cpp::detail::set_backends_directory(opts.backends_dir);
        }
        if (!opts.opencl_cache_dir.empty()) {
            ::tts_cpp::detail::set_opencl_cache_dir(opts.opencl_cache_dir);
        }

        // Map the public Precision enum onto the internal one (separate
        // declaration so the engine header doesn't pull in internal.h).
        supertonic_precision internal_precision = supertonic_precision::Auto;
        switch (opts.precision) {
            case Precision::F32:  internal_precision = supertonic_precision::F32;  break;
            case Precision::F16:  internal_precision = supertonic_precision::F16;  break;
            case Precision::Q8_0: internal_precision = supertonic_precision::Q8_0; break;
            case Precision::Auto: internal_precision = supertonic_precision::Auto; break;
        }
        // round 7 — apply Vulkan env-var overrides
        // BEFORE `load_supertonic_gguf` (which calls
        // `init_supertonic_backend`).  ggml-vulkan reads its
        // GGML_VK_* env vars at backend init, so the overrides
        // need to land in the environment before that point.
        // Throws on any key without `GGML_VK_` prefix (operator-
        // config typo guard); the throw propagates up to the
        // caller (no model loaded yet, no cleanup needed).
        apply_vulkan_env_overrides(opts.vulkan_env_overrides);
        if (!load_supertonic_gguf(opts.model_gguf_path, model,
                                  opts.n_gpu_layers, /*verbose=*/false,
                                  opts.f16_weights, internal_precision,
                                  opts.vulkan_device,
                                  opts.f16_weights_deny_list,
                                  opts.backend)) {
            throw std::runtime_error("Supertonic Engine: failed to load GGUF: " +
                                     opts.model_gguf_path);
        }
        try {
            supertonic_set_n_threads(model, opts.n_threads);

            // F16 K/V attention dispatch: auto-enable on GPU backends,
            // disable on CPU; user can override either way.  Captured
            // into the model so supertonic_op_dispatch_scope picks it
            // up on every synthesize() call.  See model.use_f16_attn
            // in supertonic_internal.h.
            //
            // auto-policy is now backend-capability-gated.
            // Probes `ggml_backend_supports_op` for a Supertonic-
            // shaped F16-K/V flash_attn graph node before flipping
            // the flag.  A backend that compiles `flash_attn_ext`
            // but rejects the F16 K/V variant for our shape (head_dim
            // = 64, n_heads = 4) keeps the F32 path — slower but
            // guaranteed to not crash at first synth call.  Manual
            // override via `--f16-attn 1` still forces dispatch
            // (useful for debug-shim backends).
            if (opts.f16_attn < 0) {
                // ggml-opencl lacks an F32×F16 mat-vec kernel: F16 at mul_mat aborts
                // (GGML_ASSERT src1t==F32). Stay F32-only on OpenCL; perf cost negligible.
                model.use_f16_attn = !model.backend_is_cpu &&
                                     !::tts_cpp::detail::backend_is_opencl(model.backend) &&
                                     supertonic_backend_supports_f16_kv_flash_attn(model.backend);
            } else {
                model.use_f16_attn = opts.f16_attn != 0;
            }

            // round 4 — multi-dtype K/V dispatch resolution.
            //
            // Layered ON TOP of the round-1 `use_f16_attn` boolean:
            // when `opts.kv_attn_type == -1` (the default), the
            // resolver falls back to the boolean's value, so every
            // existing operator config sees zero behaviour change.
            //
            // When the operator opts in to a non-default dtype, the
            // resolved enum drives the vector-estimator dispatch
            // and the boolean is updated to mirror the F16 case
            // (so any external code still keying on the boolean
            // — currently none in tree but kept for forward-compat
            // — stays consistent).  Out-of-range opts.kv_attn_type
            // throws inside the resolver; we let the throw
            // propagate up to the Engine ctor (which already wraps
            // the body in try/catch and frees the model).
            //
            // Probes are advisory: an explicit BF16 / Q8_0 request
            // on an adapter that doesn't support it falls back to
            // F32 — same advisory-probe pattern as the round-1
            // F16 auto-policy fallback above.
            //
            // PR #18 reviewer (Omar) follow-up: the silent
            // fallback was masking operator surprise — someone
            // pinning `--kv-attn-type bf16` in their production
            // config on a mixed fleet (some adapters support
            // BF16 K/V, some don't) would silently see F32 on
            // the unsupported subset.  The resolver's
            // `out_was_downgraded` out-param surfaces the
            // explicit-request + missing-probe case so we can
            // emit a one-line stderr warning (auto path stays
            // silent — the operator didn't ask for a specific
            // dtype, so there's nothing to surprise them with).
            bool kv_dtype_downgraded = false;
            model.kv_attn_type = resolve_kv_attn_type(
                opts.kv_attn_type,
                model.use_f16_attn,
                supertonic_backend_supports_f16_kv_flash_attn(model.backend),
                supertonic_backend_supports_bf16_kv_flash_attn(model.backend),
                supertonic_backend_supports_q8_0_kv_flash_attn(model.backend),
                &kv_dtype_downgraded);
            if (kv_dtype_downgraded) {
                static const char * const kv_label[] = {
                    "f32", "f16", "bf16", "q8_0"
                };
                std::fprintf(stderr,
                    "supertonic: warning: requested --kv-attn-type %s but the "
                    "resolved backend's flash-attn probe rejected it; falling "
                    "back to f32 (set --kv-attn-type auto to silence)\n",
                    (opts.kv_attn_type >= 0 && opts.kv_attn_type <= 3)
                        ? kv_label[opts.kv_attn_type] : "?");
            }
            // Keep the boolean consistent with the resolved enum.
            // No-op for the default `kv_attn_type == -1` path (the
            // resolver already mirrors the boolean).  Becomes a
            // no-op for explicit `--kv-attn-type 1` too.
            model.use_f16_attn = (model.kv_attn_type == kv_attn_dtype::f16);

            // resolve + validate the voice source up front so
            // construction throws instead of synthesize().
            resolve_voice_source();

            // follow-up — opt-in first-synth pre-warm.
            // Skipped on empty `prewarm_text` (the caller didn't ask)
            // and on CPU without a Core ML sidecar (nothing
            // to amortise).  On Vulkan / OpenCL this runs one
            // throwaway synth to force every per-stage graph cache
            // to populate and every shader pipeline to compile, so
            // the first operator-visible `synthesize()` call hits
            // steady-state latency instead of paying the
            // ~hundreds-of-ms cold-start hit chatterbox PROGRESS.md
            // measured on Adreno + RADV.  With a sidecar attached
            // the same throwaway synth also absorbs Core ML's
            // first-prediction device specialization, so a CPU
            // backend warms too.
            if (!opts.prewarm_text.empty() && wants_warm_up()) {
                synthesize(opts.prewarm_text);  // discard result
            }
        } catch (...) {
            free_supertonic_model(model);
            throw;
        }
    }

    ~Impl() {
        free_supertonic_model(model);
    }

    // pick the voice source (in-memory tensors > voice JSON
    // file > baked-in preset name) and validate it.
    void resolve_voice_source() {
        // A voice is the *pair* (style_ttl, style_dp).  Supplying only one
        // tensor is a caller bug: fail loudly instead of silently falling
        // through to voice_json_path / the baked preset (which would
        // synthesize a different voice than intended).
        const bool has_ttl = !opts.voice_style_ttl.empty();
        const bool has_dp  = !opts.voice_style_dp.empty();
        if (has_ttl != has_dp) {
            throw std::runtime_error(
                "Supertonic Engine: voice_style_ttl and voice_style_dp must "
                "both be set or both be empty (got only " +
                std::string(has_ttl ? "voice_style_ttl" : "voice_style_dp") + ")");
        }

        if (has_ttl && has_dp) {
            ext_style_ttl      = opts.voice_style_ttl;
            ext_style_dp       = opts.voice_style_dp;
            use_external_voice = true;
        } else if (!opts.voice_json_path.empty()) {
            load_external_voice_from_json(opts.voice_json_path);
            use_external_voice = true;
        }

        if (use_external_voice) {
            validate_external_voice_dims();
        } else {
            validate_baked_voice_name();
        }
    }

    void load_external_voice_from_json(const std::string & path) {
        external_voice ev;
        std::string    err;
        if (!load_supertonic_voice_json_file(path, ev, &err)) {
            throw std::runtime_error("Supertonic Engine: " + err);
        }
        ext_style_ttl = std::move(ev.ttl);
        ext_style_dp  = std::move(ev.dp);
    }

    // The presets all share the same voice tensor shapes, so any baked
    // voice serves as the reference for cross-checking an external one.
    std::string reference_voice_name() const {
        if (model.voices.count(model.hparams.default_voice)) {
            return model.hparams.default_voice;
        }
        if (!model.voices.empty()) {
            return model.voices.begin()->first;
        }
        return std::string();
    }

    static void check_style_size(const char * which, size_t got, size_t expected) {
        if (got != expected) {
            throw std::runtime_error(
                std::string("Supertonic Engine: external voice ") + which + " has " +
                std::to_string(got) + " values, expected " + std::to_string(expected));
        }
    }

    void validate_external_voice_dims() const {
        const std::string ref_voice = reference_voice_name();
        if (ref_voice.empty()) {
            // No baked preset to cross-check the external voice against.
            // Every shipped Supertonic GGUF bundles its presets, so an
            // empty voice table means a malformed / unexpected model; fail
            // loudly rather than injecting an unvalidated voice.
            throw std::runtime_error(
                "Supertonic Engine: model has no baked voices to validate the "
                "external voice dimensions against");
        }
        const auto & rv = model.voices.at(ref_voice);
        check_style_size("style_ttl", ext_style_ttl.size(), (size_t) ggml_nelements(rv.ttl));
        check_style_size("style_dp", ext_style_dp.size(), (size_t) ggml_nelements(rv.dp));
    }

    void validate_baked_voice_name() const {
        const std::string voice = opts.voice.empty()
            ? model.hparams.default_voice
            : opts.voice;
        if (model.voices.find(voice) == model.voices.end()) {
            throw std::runtime_error("Supertonic Engine: unknown voice: " + voice);
        }
    }

    Impl(const Impl &)             = delete;
    Impl & operator=(const Impl &) = delete;

    // Single-chunk synthesis worker.  Runs the full Supertonic pipeline
    // (preprocess → duration → noise → text encoder → vector estimator
    // CFM loop → vocoder) on `text` with the given seed.  When
    // `is_continuation` is true the preprocess skips the auto-appended
    // terminal period — used by streaming for mid-utterance chunks so
    // the model isn't told "this is a complete sentence" when it isn't.
    struct ChunkTimingFeatures {
        size_t n_letters = 0;
        size_t n_int_sent = 0;
        size_t n_int_clause = 0;
    };

    static ChunkTimingFeatures analyze_chunk_timing(const std::string & text) {
        ChunkTimingFeatures f{};
        // Trim trailing whitespace/punctuation to distinguish internal vs terminal punctuation.
        size_t end = text.size();
        while (end > 0 && (text[end - 1] == ' ' || text[end - 1] == '\t' ||
                           text[end - 1] == '\n' || text[end - 1] == '\r')) {
            --end;
        }
        size_t punct_end = end;
        while (punct_end > 0) {
            const char c = text[punct_end - 1];
            if (c == '.' || c == '!' || c == '?' || c == ',' || c == ';' || c == ':' ||
                c == '"' || c == '\'' || c == ')' || c == ']') {
                --punct_end;
            } else {
                break;
            }
        }
        const auto cps = detail::decode_with_byte_offsets(text);
        for (size_t i = 0; i < cps.size(); ++i) {
            const uint32_t cp = cps[i].cp;
            const bool is_ascii_alnum =
                (cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
            const bool is_non_ascii_letter = (cp >= 0x00C0 && cp != 0x00D7 && cp != 0x00F7 &&
                                              !(cp >= 0x2000 && cp <= 0x206F) &&
                                              !(cp >= 0x3000 && cp <= 0x303F));
            if (is_ascii_alnum || is_non_ascii_letter) {
                ++f.n_letters;
                continue;
            }
            if (cps[i].byte_pos < punct_end) {
                if (detail::is_sentence_end_cp(cp)) {
                    // Ignore decimal dots between digits (e.g. 3.14)
                    const bool prev_d = (i > 0 && cps[i - 1].cp >= '0' && cps[i - 1].cp <= '9');
                    const bool next_d = (i + 1 < cps.size() && cps[i + 1].cp >= '0' && cps[i + 1].cp <= '9');
                    if (!(prev_d && next_d)) ++f.n_int_sent;
                } else if (cp == ',' || cp == ';' || cp == ':') {
                    const bool prev_d = (i > 0 && cps[i - 1].cp >= '0' && cps[i - 1].cp <= '9');
                    const bool next_d = (i + 1 < cps.size() && cps[i + 1].cp >= '0' && cps[i + 1].cp <= '9');
                    if (!(prev_d && next_d)) ++f.n_int_clause;
                }
            }
        }
        return f;
    }

    float predict_chunk_pure_spl(const std::string & text,
                                 const float * style_dp,
                                 bool is_continuation,
                                 float & dur_raw) const {
        const auto f = analyze_chunk_timing(text);
        if (f.n_letters < 10u || !style_dp) return 0.0f;
        std::vector<int32_t> ids_i32;
        std::string norm, err;
        if (!supertonic_text_to_ids(model, text, opts.language, ids_i32, &norm, &err, is_continuation)) {
            return 0.0f;
        }
        std::vector<int64_t> ids(ids_i32.begin(), ids_i32.end());
        detail::SupertonicSynthSlotLock synth_slot_lock;
        if (!supertonic_duration_forward_ggml(model, ids.data(), static_cast<int>(ids.size()),
                                              style_dp, dur_raw, &err)) {
            return 0.0f;
        }
        const float fixed_sil_s = 1.05f + 0.36f * static_cast<float>(f.n_int_sent) +
                                  0.15f * static_cast<float>(f.n_int_clause);
        const float speech_s = std::max(0.25f, dur_raw - fixed_sil_s);
        return std::clamp(speech_s / static_cast<float>(f.n_letters), 0.030f, 0.120f);
    }

    SynthesisResult run_single_chunk(const std::string & text, int seed,
                                     bool is_continuation = false,
                                     float ref_spl = 0.0f,
                                     float preview_duration = 0.0f) {
        detail::SupertonicSynthSlotLock synth_slot_lock;
        const int   steps = opts.steps > 0 ? opts.steps : model.hparams.default_steps;
        const float speed =
            detail::apply_pace_factor(opts.speed, pace_factor, model.hparams.default_speed);
        if (steps <= 0) throw std::runtime_error("Supertonic Engine: steps must be positive");
        if (speed <= 0.0f) throw std::runtime_error("Supertonic Engine: speed must be positive");

        const float * style_ttl = nullptr;
        const float * style_dp  = nullptr;
        if (use_external_voice) {
            // externally supplied (cloned) voice. The host
            // vectors were parsed + dimension-validated in the ctor and
            // live for the Engine's lifetime, so they're valid for the
            // duration of this call.  No GPU→host download / cache needed:
            // these never came from a device tensor.
            style_ttl = ext_style_ttl.data();
            style_dp  = ext_style_dp.data();
        } else {
            const std::string voice = opts.voice.empty()
                ? model.hparams.default_voice
                : opts.voice;
            auto vit = model.voices.find(voice);
            if (vit == model.voices.end()) {
                // Re-validated here in case opts.voice was hot-swapped after
                // construction (not currently supported but guard anyway).
                throw std::runtime_error("Supertonic Engine: unknown voice: " + voice);
            }
            // round 7 — `voices_host.get_or_load` returns
            // a stable reference into the per-engine cache.  First
            // call per voice does the 2 GPU→host downloads + caches;
            // subsequent calls return the cached entry without
            // touching the backend.  Pointers + size below are valid
            // for the duration of this `synthesize()` call (cache is
            // never `clear()`ed during synthesis).
            const auto & voice_entry = voices_host.get_or_load(voice, vit->second.ttl, vit->second.dp);
            style_ttl = voice_entry.ttl.data();
            style_dp  = voice_entry.dp.data();
        }

        std::vector<int32_t> text_ids_i32;
        std::string normalized;
        std::string error;
        if (!supertonic_text_to_ids(model, text, opts.language, text_ids_i32,
                                    &normalized, &error, is_continuation)) {
            throw std::runtime_error("Supertonic Engine: text preprocessing failed: " + error);
        }
        std::vector<int64_t> text_ids(text_ids_i32.begin(), text_ids_i32.end());

        if (cancel_flag.load(std::memory_order_acquire)) {
            throw std::runtime_error("Supertonic Engine: cancelled before duration");
        }

        float duration_raw = preview_duration;
        if (!(duration_raw > 0.0f) &&
            !supertonic_duration_forward_ggml(model, text_ids.data(), (int) text_ids.size(),
                                              style_dp, duration_raw, &error)) {
            throw std::runtime_error("Supertonic Engine: duration failed: " + error);
        }
        // Stabilize pure speaking rate across all chunks using the utterance's precomputed
        // median seconds-per-letter (`ref_spl`). Subtracting vocoder silence + internal
        // punctuation pauses prevents punctuation density from distorting speech speed.
        if (ref_spl > 0.0f) {
            const auto f = analyze_chunk_timing(text);
            if (f.n_letters >= 6u) {
                const float fixed_sil_s = 1.05f + 0.36f * static_cast<float>(f.n_int_sent) +
                                          0.15f * static_cast<float>(f.n_int_clause);
                const float pred_speech_s = std::max(0.25f, duration_raw - fixed_sil_s);
                const float pred_spl = pred_speech_s / static_cast<float>(f.n_letters);
                // Pull 85% toward utterance median rate, keeping 15% natural micro-variation
                const float target_spl = 0.15f * pred_spl + 0.85f * ref_spl;
                const float ratio = std::clamp(target_spl / std::max(0.02f, pred_spl), 0.78f, 1.28f);
                duration_raw = fixed_sil_s + pred_speech_s * ratio;
            }
        }
        const float duration_s  = duration_raw / speed;
        const int   sample_rate = model.hparams.sample_rate;
        const int   chunk = model.hparams.base_chunk_size *
                            model.hparams.ttl_chunk_compress_factor;
        int wav_len = (int) (duration_s * sample_rate);
        int latent_len = std::max(1, (wav_len + chunk - 1) / chunk);

        std::vector<float> latent;
        if (!opts.noise_npy_path.empty()) {
            npy_array noise = npy_load(opts.noise_npy_path);
            if (noise.dtype != "<f4" || noise.shape.size() != 3 || noise.shape[0] != 1 ||
                noise.shape[1] != model.hparams.latent_channels) {
                throw std::runtime_error("Supertonic Engine: noise npy must be float32 [1, latent_channels, L]");
            }
            latent_len = (int) noise.shape[2];
            wav_len = latent_len * chunk;
            latent.resize(noise.n_elements());
            std::memcpy(latent.data(), npy_as_f32(noise), latent.size() * sizeof(float));
        } else {
            numpy_random_state rng((uint32_t) seed);
            latent.assign((size_t) model.hparams.latent_channels * latent_len, 0.0f);
            for (float & v : latent) v = rng.standard_normal();
        }

        if (cancel_flag.load(std::memory_order_acquire)) {
            throw std::runtime_error("Supertonic Engine: cancelled before text encoder");
        }

        std::vector<float> text_emb;
        std::string encoder_backend;
        if (!supertonic_text_encoder_forward_ggml(model, text_ids.data(), (int) text_ids.size(),
                                                  style_ttl, text_emb, &error, &encoder_backend)) {
            throw std::runtime_error("Supertonic Engine: text encoder failed: " + error);
        }

        std::vector<float> latent_mask((size_t) latent_len, 1.0f);

        // The estimator receives no cancellation flag, including its CPU
        // fallback. Cancellation is checked around the entire call.
        if (cancel_flag.load(std::memory_order_acquire)) {
            throw std::runtime_error("Supertonic Engine: cancelled before vector estimator");
        }
        // Non-CPU backends run all CFM steps in one graph; CPU uses per-step
        // graphs. SUPERTONIC_DISABLE_LOOP_GRAPH=1 also selects per-step graphs,
        // without adding cancellation checks between them.
        std::vector<float> final_latent;
        std::string vector_backend;
        if (!supertonic_vector_loop_ggml(model, latent.data(), latent_len,
                                          text_emb.data(), (int) text_ids.size(),
                                          style_ttl, latent_mask.data(),
                                          steps, final_latent, &error, &vector_backend)) {
            throw std::runtime_error("Supertonic Engine: vector estimator failed: " + error);
        }
        latent = std::move(final_latent);

        if (cancel_flag.load(std::memory_order_acquire)) {
            throw std::runtime_error("Supertonic Engine: cancelled before vocoder");
        }

        std::vector<float> wav_full;
        std::string vocoder_backend;
        if (!supertonic_vocoder_forward_ggml(model, latent.data(), latent_len, wav_full, &error,
                                             &vocoder_backend)) {
            throw std::runtime_error("Supertonic Engine: vocoder failed: " + error);
        }

        SynthesisResult result;
        result.duration_s  = duration_s;
        result.vocoder_synthesis_backend = std::move(vocoder_backend);
        result.text_encoder_synthesis_backend = std::move(encoder_backend);
        result.vector_estimator_synthesis_backend = std::move(vector_backend);
        result.pcm.assign(wav_full.begin(),
                          wav_full.begin() + std::min((size_t) wav_len, wav_full.size()));

        // run_single_chunk always returns audio at the model's
        // NATIVE rate.  Output-frequency conversion is the callers' job:
        // synthesize() resamples the whole utterance once (batch); and
        // synthesize_streaming() flows every chunk through a single
        // utterance-spanning OutputResampler so the streamed output equals the
        // batch resample with no per-chunk seams (mirrors chatterbox::Engine).
        // Resampling per-chunk here would restart the output grid at every chunk
        // edge and inject a seam + length drift at non-native output rates.
        result.sample_rate = sample_rate;
        return result;
    }

    SynthesisResult synthesize(const std::string & text) {
        if (text.empty()) {
            throw std::runtime_error("Supertonic Engine: text is empty");
        }
        std::string norm_text = assistvoxflow::text::normalize_for_tts(text, opts.language);
        if (norm_text.empty()) norm_text = text;

        SynthesisResult result = run_single_chunk(norm_text, opts.seed);
        detail::ChunkAudioMaster master;
        master.process(result.pcm, /*level_rms=*/false, result.sample_rate);
        // batch path resamples the whole utterance once at the end
        // (run_single_chunk returns native PCM).  0 / native == passthrough.
        const int native_sr = result.sample_rate;
        const int out_sr    = opts.output_sample_rate > 0
                                ? opts.output_sample_rate : native_sr;
        result.pcm         = resample_for_output(std::move(result.pcm), native_sr, out_sr);
        result.sample_rate = out_sr;
        return result;
    }

    SynthesisResult synthesize_streaming(const std::string & text,
                                         const StreamCallback & on_chunk,
                                         bool preserve_segment = false) {
        if (text.empty()) {
            throw std::runtime_error("Supertonic Engine: text is empty");
        }

        std::string proc_text = preserve_segment
            ? text
            : assistvoxflow::text::normalize_for_tts(text, opts.language);
        if (proc_text.empty()) proc_text = text;

        const std::vector<detail::cp_at> cps = preserve_segment
            ? std::vector<detail::cp_at>{}
            : detail::decode_with_byte_offsets(proc_text);

        const int native_sr = model.hparams.sample_rate;
        const int out_sr    = opts.output_sample_rate > 0
                                ? opts.output_sample_rate : native_sr;
        OutputResampler out_resampler(native_sr, opts.output_sample_rate);
        detail::ChunkAudioMaster master;

        const std::string profile_key = backend_name() + "|" + model.hparams.ftype;
        double rtf_ema = detail::load_hw_rtf_ema(profile_key);

        const int min_chunk = std::max(1, opts.stream_min_chunk_tokens > 0 ? opts.stream_min_chunk_tokens : 30);
        const int base_target = std::max(min_chunk, opts.stream_chunk_tokens);
        const int first_eff = opts.stream_first_chunk_tokens > 0
            ? std::max(min_chunk, opts.stream_first_chunk_tokens)
            : 0;
        const int tol_pct = std::clamp(opts.stream_chunk_tolerance_pct, 0, 100);
        const int configured_max = opts.stream_max_chunk_tokens > 0
            ? opts.stream_max_chunk_tokens
            : 240;
        // Never clamp a user-configured base_target down below itself.
        const int effective_ceiling = std::max(configured_max, base_target);
        const int weak_floor = std::max(min_chunk, std::min(base_target, 65));

        SynthesisResult full;
        full.duration_s  = 0.0f;
        full.sample_rate = out_sr;
        const bool collect_pcm = !on_chunk || preserve_segment;
        auto deliver = [&](std::vector<float> & pcm, int index, bool is_last) {
            if (on_chunk) on_chunk(pcm.data(), pcm.size(), out_sr, index, is_last);
            if (collect_pcm) {
                if (full.pcm.empty()) full.pcm = std::move(pcm);
                else full.pcm.insert(full.pcm.end(), pcm.begin(), pcm.end());
            }
        };

        std::vector<float> pending_overlap;
        const size_t total_cps = cps.size();
        size_t cp_pos = 0;
        int k = 0;

        auto trim_chunk_silence = [](std::vector<float> & pcm, int sr,
                                     size_t keep_head_ms, size_t keep_tail_ms) {
            if (pcm.empty() || sr <= 0) return;
            constexpr float kThr = 0.004f; // ~ -48 dBFS: preserves soft consonants & breaths
            size_t first = 0;
            while (first < pcm.size() && std::abs(pcm[first]) < kThr) ++first;
            if (first >= pcm.size()) return;
            size_t last = pcm.size() - 1;
            while (last > first && std::abs(pcm[last]) < kThr) --last;

            const size_t keep_head = static_cast<size_t>(sr) * keep_head_ms / 1000u;
            const size_t keep_tail = static_cast<size_t>(sr) * keep_tail_ms / 1000u;
            const size_t start_idx = (first > keep_head) ? (first - keep_head) : 0u;
            const size_t end_idx = std::min(pcm.size(), last + 1 + keep_tail);
            if (start_idx == 0 && end_idx == pcm.size()) return;

            const size_t fade_n = std::min<size_t>(static_cast<size_t>(sr * 8 / 1000),
                                                   (end_idx - start_idx) / 4);
            if (start_idx > 0 && fade_n > 0) {
                for (size_t i = 0; i < fade_n; ++i) {
                    const float t = static_cast<float>(i + 1) / static_cast<float>(fade_n + 1);
                    pcm[start_idx + i] *= 0.5f * (1.0f - std::cos(static_cast<float>(M_PI) * t));
                }
            }
            if (end_idx < pcm.size() && fade_n > 0) {
                for (size_t i = 0; i < fade_n; ++i) {
                    const float t = static_cast<float>(i + 1) / static_cast<float>(fade_n + 1);
                    pcm[end_idx - 1 - i] *= 0.5f * (1.0f - std::cos(static_cast<float>(M_PI) * t));
                }
            }
            if (start_idx > 0) {
                pcm.erase(pcm.begin(), pcm.begin() + static_cast<ptrdiff_t>(start_idx));
            }
            pcm.resize(end_idx - start_idx);
        };

        auto next_adaptive_target = [&](int chunk_idx) -> int {
            if (chunk_idx == 0 && first_eff > 0) return first_eff;
            if (!opts.stream_adaptive) return base_target;
            // Keep adaptive chunks within Supertonic's optimal single-sentence alignment
            // window (<= 160 chars) so intra-chunk speaking speed stays uniform.
            const int adaptive_cap = std::min(effective_ceiling, std::max(min_chunk, 160));
            if (rtf_ema <= 0.0) return std::min(base_target, adaptive_cap);
            if (rtf_ema < 0.25) {
                const double scale = std::clamp(0.25 / std::max(0.08, rtf_ema), 1.0, 2.0);
                return static_cast<int>(std::min(base_target * scale, static_cast<double>(adaptive_cap)));
            }
            if (rtf_ema > 0.65) {
                const double scale = std::clamp(0.65 / rtf_ema, 0.55, 1.0);
                return std::clamp(static_cast<int>(base_target * scale), weak_floor, adaptive_cap);
            }
            return std::min(base_target, adaptive_cap);
        };

        const int chunk_ceiling = opts.stream_adaptive
            ? std::min(effective_ceiling, std::max(min_chunk, 170))
            : effective_ceiling;

        // Reuse the preview duration when its text range matches the synthesized chunk.
        struct Preview { size_t begin = 0; size_t end = 0; float duration = 0.0f; };
        std::array<Preview, 5> previews{};
        const std::string preview_voice = opts.voice;
        const std::string preview_language = opts.language;
        const size_t first_break = !preserve_segment && total_cps > 0
            ? detail::pick_next_chunk_break(cps, 0, next_adaptive_target(0), min_chunk, tol_pct, chunk_ceiling, true)
            : total_cps;
        float utterance_ref_spl = 0.0f;
        if (first_break < total_cps) {
            const float * dp_ptr = nullptr;
            if (use_external_voice) {
                dp_ptr = ext_style_dp.data();
            } else {
                const std::string v = opts.voice.empty() ? model.hparams.default_voice : opts.voice;
                auto vit = model.voices.find(v);
                if (vit != model.voices.end()) {
                    dp_ptr = voices_host.get_or_load(v, vit->second.ttl, vit->second.dp).dp.data();
                }
            }
            if (dp_ptr) {
                std::array<float, 5> sample_spls{};
                size_t count = 0;
                size_t p_pos = 0;
                for (size_t pk = 0; pk < previews.size() && p_pos < total_cps; ++pk) {
                    if (cancel_flag.load(std::memory_order_acquire)) break;
                    const size_t begin = p_pos;
                    const int tgt = next_adaptive_target(static_cast<int>(pk));
                    const size_t brk = pk == 0 ? first_break : detail::pick_next_chunk_break(
                        cps, p_pos, tgt, min_chunk, tol_pct, chunk_ceiling, false);
                    const std::string slice = detail::slice_to_string(cps, p_pos, brk, proc_text);
                    p_pos = brk;
                    if (slice.empty()) continue;
                    float raw = 0.0f;
                    const float spl = predict_chunk_pure_spl(
                        slice, dp_ptr, !chunk_ends_with_sentence_term(slice), raw);
                    if (spl > 0.0f && std::isfinite(spl)) {
                        sample_spls[count++] = spl;
                        if (raw > 0.0f && std::isfinite(raw)) previews[pk] = {begin, brk, raw};
                    }
                }
                if (count >= 2) {
                    const size_t begin = count >= 3 ? 1 : 0;
                    std::sort(sample_spls.begin() + begin, sample_spls.begin() + count);
                    utterance_ref_spl = sample_spls[begin + (count - begin) / 2];
                }
            }
        }

        for (;;) {
            if (cancel_flag.load(std::memory_order_acquire)) {
                throw std::runtime_error(
                    "Supertonic Engine: cancelled during streaming chunk " + std::to_string(k));
            }

            std::string chunk_text;
            size_t chunk_begin = cp_pos;
            bool is_last = false;
            if (preserve_segment) {
                if (k > 0) break;
                chunk_text = proc_text;
                is_last = true;
            } else {
                while (cp_pos < total_cps) {
                    chunk_begin = cp_pos;
                    const int target_this = next_adaptive_target(k);
                    const size_t brk = detail::pick_next_chunk_break(
                        cps, cp_pos, target_this, min_chunk, tol_pct, chunk_ceiling, k == 0);
                    chunk_text = detail::slice_to_string(cps, cp_pos, brk, proc_text);
                    cp_pos = brk;
                    if (!chunk_text.empty()) break;
                }
                if (chunk_text.empty()) {
                    // Flush any held overlap if trailing whitespace produced empty slice
                    if (!pending_overlap.empty()) {
                        std::vector<float> emit = out_resampler.process(std::move(pending_overlap));
                        pending_overlap.clear();
                        std::vector<float> tail = out_resampler.finish();
                        emit.insert(emit.end(), tail.begin(), tail.end());
                        deliver(emit, k, true);
                    }
                    break;
                }
                // Check if only whitespace remains after cp_pos
                size_t probe = cp_pos;
                while (probe < total_cps &&
                       (cps[probe].cp == ' ' || cps[probe].cp == '\t' ||
                        cps[probe].cp == '\n' || cps[probe].cp == '\r')) {
                    ++probe;
                }
                is_last = (probe >= total_cps);
            }

            const bool ends_sent = chunk_ends_with_sentence_term(chunk_text);
            size_t trimmed_end = chunk_text.size();
            while (trimmed_end > 0 &&
                   (chunk_text[trimmed_end - 1] == ' ' || chunk_text[trimmed_end - 1] == '\t' ||
                    chunk_text[trimmed_end - 1] == '\n' || chunk_text[trimmed_end - 1] == '\r')) {
                --trimmed_end;
            }
            const uint32_t last_cp = trimmed_end > 0
                ? static_cast<unsigned char>(chunk_text[trimmed_end - 1])
                : 0u;
            const bool ends_clause = !ends_sent &&
                (last_cp == ',' || last_cp == ';' || last_cp == ':');
            const bool is_continuation = !ends_sent;
            float duration = 0.0f;
            if (opts.voice == preview_voice && opts.language == preview_language) {
                for (const auto & p : previews) {
                    if (p.begin == chunk_begin && p.end == cp_pos) {
                        duration = p.duration;
                        break;
                    }
                }
            }

            const auto t0 = std::chrono::steady_clock::now();
            SynthesisResult chunk_res = run_single_chunk(
                chunk_text, opts.seed, is_continuation,
                utterance_ref_spl, duration);
            const double wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            const double audio_ms = std::max(1.0, static_cast<double>(chunk_res.duration_s) * 1000.0);
            const double inst_rtf = wall_ms / audio_ms;
            rtf_ema = (rtf_ema <= 0.0) ? inst_rtf : (0.65 * rtf_ema + 0.35 * inst_rtf);

            const int sr = chunk_res.sample_rate;
            master.process(chunk_res.pcm, /*level_rms=*/true, sr);
            if (!preserve_segment) {
                const size_t keep_head_ms = (k == 0) ? 40u : 20u;
                const size_t keep_tail_ms = is_last
                    ? 80u
                    : (ends_sent ? 280u : (ends_clause ? 140u : 20u));
                trim_chunk_silence(chunk_res.pcm, sr, keep_head_ms, keep_tail_ms);
                // If the vocoder ended abruptly right at a punctuation mark with less
                // trailing silence than requested, pad up to keep_tail_ms so sentence
                // and comma pauses remain consistent.
                if (!is_last && (ends_sent || ends_clause)) {
                    constexpr float kThr = 0.004f;
                    size_t trail = 0;
                    while (trail < chunk_res.pcm.size() &&
                           std::abs(chunk_res.pcm[chunk_res.pcm.size() - 1 - trail]) < kThr) {
                        ++trail;
                    }
                    const size_t target_trail = static_cast<size_t>(sr) * keep_tail_ms / 1000u;
                    if (trail < target_trail) {
                        chunk_res.pcm.resize(chunk_res.pcm.size() + (target_trail - trail), 0.0f);
                    }
                }
            }
            if (!pending_overlap.empty()) {
                const size_t ov = std::min(pending_overlap.size(), chunk_res.pcm.size());
                for (size_t i = 0; i < ov; ++i) {
                    const float t = static_cast<float>(i + 1) / static_cast<float>(ov + 1);
                    const float w_in = 0.5f * (1.0f - std::cos(static_cast<float>(M_PI) * t));
                    const float w_out = 1.0f - w_in;
                    chunk_res.pcm[i] = pending_overlap[i] * w_out + chunk_res.pcm[i] * w_in;
                }
                if (pending_overlap.size() > ov) {
                    chunk_res.pcm.insert(chunk_res.pcm.begin(),
                                         pending_overlap.begin() + static_cast<ptrdiff_t>(ov),
                                         pending_overlap.end());
                }
                pending_overlap.clear();
            }

            if (!is_last && !ends_sent && !ends_clause) {
                const size_t ov_n = std::min<size_t>(static_cast<size_t>(sr * 12 / 1000),
                                                     chunk_res.pcm.size() / 3);
                if (ov_n > 0) {
                    pending_overlap.assign(
                        chunk_res.pcm.end() - static_cast<ptrdiff_t>(ov_n),
                        chunk_res.pcm.end());
                    chunk_res.pcm.resize(chunk_res.pcm.size() - ov_n);
                }
            }

            std::vector<float> emit = out_resampler.process(std::move(chunk_res.pcm));
            if (is_last) {
                std::vector<float> tail = out_resampler.finish();
                emit.insert(emit.end(), tail.begin(), tail.end());
            }
            deliver(emit, k, is_last);
            full.duration_s += chunk_res.duration_s;
            if (k == 0) full.vector_estimator_synthesis_backend = std::move(chunk_res.vector_estimator_synthesis_backend);
            else if (full.vector_estimator_synthesis_backend != chunk_res.vector_estimator_synthesis_backend)
                full.vector_estimator_synthesis_backend = "mixed";
            if (k == 0) full.text_encoder_synthesis_backend = std::move(chunk_res.text_encoder_synthesis_backend);
            else if (full.text_encoder_synthesis_backend != chunk_res.text_encoder_synthesis_backend)
                full.text_encoder_synthesis_backend = "mixed";
            if (k == 0) {
                full.vocoder_synthesis_backend = std::move(chunk_res.vocoder_synthesis_backend);
            } else if (full.vocoder_synthesis_backend != chunk_res.vocoder_synthesis_backend) {
                full.vocoder_synthesis_backend = "mixed";
            }

            ++k;
            if (is_last) break;
        }

        if (!preserve_segment && k > 0 && rtf_ema > 0.0) {
            detail::save_hw_rtf_ema(profile_key, rtf_ema);
        }

        return full;
    }

    bool vocoder_on_coreml() const {
        return false;
    }

    bool wants_warm_up() const {
        return !model.backend_is_cpu;
    }

    std::string backend_name() const {
        if (!model.backend) return "(unknown)";
        const char * name = ggml_backend_name(model.backend);
        std::string out = name ? std::string(name) : "(unknown)";
        // append device description when Vulkan is the
        // resolved backend.  Mirrors chatterbox's bench output so a
        // log line like "backend: Vulkan (device 0: NVIDIA RTX 5090)"
        // is unambiguous when triaging multi-GPU machines.  Pulled
        // through `ggml_backend_dev_description(ggml_backend_get_device(b))`
        // so the lookup links under `GGML_BACKEND_DL=ON` without a
        // static dep on `ggml_backend_vk_get_device_description`.
        if (model.backend_is_vk) {
            ggml_backend_dev_t dev = ggml_backend_get_device(model.backend);
            const char * desc = dev ? ggml_backend_dev_description(dev) : nullptr;
            if (desc && *desc) {
                const int idx = opts.vulkan_device < 0 ? 0 : opts.vulkan_device;
                out += " (device " + std::to_string(idx) + ": " + desc + ")";
            }
        }
        return out;
    }
};

Engine::Engine(const EngineOptions & opts)
    : pimpl_(std::make_unique<Impl>(opts)) {}

Engine::~Engine() = default;

Engine::Engine(Engine &&) noexcept            = default;
Engine & Engine::operator=(Engine &&) noexcept = default;

SynthesisResult Engine::synthesize(const std::string & text,
                                   const StreamCallback & on_chunk) {
    pimpl_->cancel_flag.store(false, std::memory_order_release);
    if (pimpl_->opts.stream_chunk_tokens <= 0) {
        auto res = pimpl_->synthesize(text);
        if (on_chunk) on_chunk(res.pcm.data(), res.pcm.size(), res.sample_rate, 0, true);
        return res;
    }
    return pimpl_->synthesize_streaming(text, on_chunk);
}

SynthesisResult Engine::synthesize_segment(const std::string & text,
                                          const StreamCallback & on_chunk) {
    pimpl_->cancel_flag.store(false, std::memory_order_release);
    return pimpl_->synthesize_streaming(text, on_chunk, true);
}

void Engine::cancel() {
    pimpl_->cancel_flag.store(true, std::memory_order_release);
}

void Engine::release_thread_resources() noexcept {
    detail::release_all_supertonic_thread_local_caches();
}

// follow-up — explicit first-synth pre-warm.
// Forwards to the in-place `synthesize` and discards the PCM,
// gated on the same `wants_warm_up()` short-circuit the auto-
// invoked path at the end of `Impl::Impl` uses.  See the
// declaration in `tts-cpp/supertonic/engine.h` for the full
// rationale; the implementation here intentionally keeps the
// no-op fast path (CPU with no Core ML vocoder sidecar) so
// callers don't have to branch on `backend_device()` themselves.
void Engine::warm_up(const std::string & text) {
    if (text.empty()) return;
    if (!pimpl_->wants_warm_up()) return;
    const int saved_steps = pimpl_->opts.steps;
    pimpl_->opts.steps = 1;
    try {
        (void)pimpl_->run_single_chunk(text, pimpl_->opts.seed, /*is_continuation=*/false);
    } catch (...) {
        pimpl_->opts.steps = saved_steps;
        throw;
    }
    pimpl_->opts.steps = saved_steps;
}

const EngineOptions & Engine::options() const {
    return pimpl_->opts;
}

void Engine::set_runtime_options(const std::string * voice,
                                 const std::string * language,
                                 int steps,
                                 float speed,
                                 int seed,
                                 int stream_chunk_tokens,
                                 int stream_first_chunk_tokens,
                                 int stream_min_chunk_tokens,
                                 int stream_chunk_tolerance_pct,
                                 int stream_max_chunk_tokens,
                                 int stream_adaptive) {
    if (voice != nullptr) {
        const std::string prev_voice = pimpl_->opts.voice;
        pimpl_->opts.voice = *voice;
        if (!pimpl_->use_external_voice) {
            try {
                pimpl_->validate_baked_voice_name();
            } catch (...) {
                pimpl_->opts.voice = prev_voice;
                throw;
            }
        }
    }
    if (language != nullptr) {
        pimpl_->opts.language = language->empty() ? "en" : *language;
    }
    if (steps >= 0) {
        pimpl_->opts.steps = steps;
    }
    if (speed >= 0.0f) {
        pimpl_->opts.speed = speed;
    }
    if (seed != std::numeric_limits<int32_t>::min()) {
        pimpl_->opts.seed = (seed != 0) ? seed : 42;
    }
    if (stream_chunk_tokens >= 0) {
        pimpl_->opts.stream_chunk_tokens = stream_chunk_tokens;
    }
    if (stream_first_chunk_tokens >= 0) {
        pimpl_->opts.stream_first_chunk_tokens = stream_first_chunk_tokens;
    }
    if (stream_min_chunk_tokens >= 0) {
        pimpl_->opts.stream_min_chunk_tokens = (stream_min_chunk_tokens > 0) ? stream_min_chunk_tokens : 30;
    }
    if (stream_chunk_tolerance_pct >= 0) {
        pimpl_->opts.stream_chunk_tolerance_pct = std::clamp(stream_chunk_tolerance_pct, 0, 100);
    }
    if (stream_max_chunk_tokens >= 0) {
        pimpl_->opts.stream_max_chunk_tokens = (stream_max_chunk_tokens > 0) ? stream_max_chunk_tokens : 240;
    }
    if (stream_adaptive >= 0) {
        pimpl_->opts.stream_adaptive = (stream_adaptive != 0);
    }
}

std::string Engine::backend_name() const {
    return pimpl_->backend_name();
}

BackendDevice Engine::backend_device() const {
    ggml_backend_t b = pimpl_ ? pimpl_->model.backend : nullptr;
    if (!b) return BackendDevice::CPU;
    ggml_backend_dev_t dev = ggml_backend_get_device(b);
    if (!dev) return BackendDevice::CPU;
    return ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU
               ? BackendDevice::CPU
               : BackendDevice::GPU;
}

bool Engine::gpu_unsupported() const {
    return pimpl_ && pimpl_->model.gpu_unsupported;
}

bool Engine::vocoder_on_coreml() const {
    return pimpl_ && pimpl_->vocoder_on_coreml();
}

bool Engine::encoder_on_coreml() const {
    return false;
}

bool Engine::vector_estimator_on_coreml() const {
    return false;
}

// Convenience one-shot wrapper.  Pays the full GGUF load + free per
// call; use Engine directly for repeated synthesis.
SynthesisResult synthesize(const EngineOptions & opts, const std::string & text) {
    Engine engine(opts);
    return engine.synthesize(text);
}

} // namespace tts_cpp::supertonic


// ============================================================================
// AssistVoxFlow TtsEngine Adapter
// ============================================================================

#include "models/tts_internal.hpp"
#include "backend/device_policy.hpp"

namespace assistvoxflow::tts {

namespace {

class SupertonicTtsEngine final : public TtsEngine {
public:
    SupertonicTtsEngine(const avf_tts_config_t & config,
                        const assistvoxflow::backend::ResolvedDevice & dev) {
        tts_cpp::supertonic::EngineOptions opts;
        opts.model_gguf_path = config.model_path ? config.model_path : "";
        if (config.voice && config.voice[0] != '\0') {
            opts.voice = config.voice;
        }
        opts.language = (config.language && config.language[0] != '\0')
                            ? config.language
                            : "en";
        opts.steps = config.steps > 0 ? config.steps : 0;
        opts.speed = config.speed > 0.0f ? config.speed : 0.0f;
        opts.seed = config.seed != 0 ? config.seed : 42;
        opts.n_threads = config.threads > 0 ? config.threads : 0;
        opts.n_gpu_layers = dev.use_gpu ? 99 : 0;
        if (!dev.qvac_backend.empty()) {
            opts.backend = dev.qvac_backend;
        } else if (!dev.use_gpu) {
            opts.backend = "cpu";
        }
        if (dev.use_gpu && dev.vulkan_index >= 0) {
            opts.vulkan_device = dev.vulkan_index;
        }
        opts.precision = tts_cpp::supertonic::Precision::Auto;
        opts.stream_chunk_tokens =
            config.stream_chunk_tokens > 0 ? config.stream_chunk_tokens : 0;
        opts.stream_first_chunk_tokens =
            config.stream_first_chunk_tokens > 0 ? config.stream_first_chunk_tokens : 0;
        opts.stream_min_chunk_tokens =
            config.stream_min_chunk_tokens > 0 ? config.stream_min_chunk_tokens : 30;
        opts.stream_chunk_tolerance_pct =
            config.stream_chunk_tolerance_pct >= 0 ? std::clamp(config.stream_chunk_tolerance_pct, 0, 100) : 30;
        opts.stream_max_chunk_tokens =
            config.stream_max_chunk_tokens > 0 ? config.stream_max_chunk_tokens : 240;
        opts.stream_adaptive = config.stream_adaptive;
        // CPU has no GPU shader pipelines to compile; running dummy synthesis during
        // CPU load would only inflate load time and transient RSS. On GPU, run a
        // concise 1-step warm-up to compile all 4 stage pipelines quickly without affecting quality.
        const std::string warm_text = (opts.language == "tr") ? "Merhaba dünya." : "Hello world.";
        if (config.prewarm && dev.use_gpu && opts.stream_chunk_tokens == 0) {
            opts.prewarm_text = warm_text;
        }

        engine_ = std::make_unique<tts_cpp::supertonic::Engine>(opts);
        if (config.prewarm && opts.stream_chunk_tokens > 0 &&
            engine_->backend_device() != tts_cpp::BackendDevice::CPU) {
            engine_->warm_up(warm_text);
        }
    }

    ~SupertonicTtsEngine() override {
        if (engine_) {
            engine_->release_thread_resources();
        }
        engine_.reset();
    }

    TtsSynthesis synthesize(const std::string & text) override {
        auto res = engine_->synthesize(text);
        return { std::move(res.pcm), res.sample_rate };
    }

    void synthesize_stream(const std::string & text, const TtsChunkFn & on_chunk) override {
        (void)engine_->synthesize(text, on_chunk);
    }

    void set_options(const avf_tts_runtime_options_t & opts) override {
        if (!engine_) return;
        std::string voice_str;
        std::string lang_str;
        const std::string * voice_ptr = nullptr;
        const std::string * lang_ptr = nullptr;
        if (opts.voice != nullptr) {
            voice_str = opts.voice;
            voice_ptr = &voice_str;
        }
        if (opts.language != nullptr) {
            lang_str = opts.language;
            lang_ptr = &lang_str;
        }
        engine_->set_runtime_options(
            voice_ptr,
            lang_ptr,
            opts.steps,
            opts.speed,
            opts.seed,
            opts.stream_chunk_tokens,
            opts.stream_first_chunk_tokens,
            opts.stream_min_chunk_tokens,
            opts.stream_chunk_tolerance_pct,
            opts.stream_max_chunk_tokens,
            opts.stream_adaptive);
    }

    void cancel() override {
        if (engine_) {
            engine_->cancel();
        }
    }

private:
    std::unique_ptr<tts_cpp::supertonic::Engine> engine_;
};

} // namespace

std::unique_ptr<TtsEngine> create_supertonic_engine(
    const avf_tts_config_t & config,
    const assistvoxflow::backend::ResolvedDevice & dev) {
    return std::make_unique<SupertonicTtsEngine>(config, dev);
}

} // namespace assistvoxflow::tts
