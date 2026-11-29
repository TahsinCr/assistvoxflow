// Supertonic 3 Engine, Preprocessing, Streaming & AssistVoxFlow Adapter

#include "models/supertonic_internal.hpp"
#include "nlohmann/json.hpp"

// === Header: voice_controls_internal.h ===

// Value canonicalization shared by the engines' own field validators, so
// there is one case-folding and one error format across the library.

#include <initializer_list>
#include <string>
#include <vector>

namespace tts_cpp {
namespace controls {
namespace detail {

// ASCII-only on purpose: locale-independent (std::tolower would misbehave
// under e.g. a Turkish LC_CTYPE), and all valid field values are ASCII.
std::string to_lower(const std::string & value);

// Returns the canonical lowercase form, or throws std::invalid_argument
// formatted as: <context>: invalid <field> "<value>" (valid: a, b, c)
std::string canon_in(const char * context, const char * field,
                     const std::string & value,
                     std::initializer_list<const char *> valid);

std::string canon_in(const char * context, const char * field,
                     const std::string & value,
                     const std::vector<std::string> & valid);

} // namespace detail
} // namespace controls
} // namespace tts_cpp

// === Source: voice_controls.cpp ===


#include <cstddef>
#include <stdexcept>

namespace tts_cpp {
namespace controls {

namespace {

enum engine_bit : unsigned {
    bit_parler     = 1u << 0,
    bit_cosyvoice  = 1u << 1,
    bit_supertonic = 1u << 2,
    bit_chatterbox = 1u << 3,
    bit_audio8     = 1u << 4,
};

struct control_entry {
    const char * name;
    unsigned     engines;  // bitwise OR of the engine_bit values that accept it
};

// Membership and order are load-bearing: parler::emotions() forwards to the
// Parler subset, and the canonical name is rendered into Parler's caption.
const control_entry k_emotions[] = {
    { "command",      bit_parler                 },
    { "anger",        bit_parler | bit_cosyvoice },
    { "narration",    bit_parler                 },
    { "conversation", bit_parler                 },
    { "disgust",      bit_parler                 },
    { "fear",         bit_parler                 },
    { "happy",        bit_parler | bit_cosyvoice },
    { "neutral",      bit_parler | bit_cosyvoice },
    { "proper noun",  bit_parler                 },
    { "news",         bit_parler                 },
    { "sad",          bit_parler | bit_cosyvoice },
    { "surprise",     bit_parler                 },
};

// Chatterbox's only rate control is its continuous time-stretch multiplier,
// which stays a separate exact knob; Audio8 has no rate control at all.
const control_entry k_paces[] = {
    { "slow",     bit_parler | bit_cosyvoice | bit_supertonic },
    { "moderate", bit_parler | bit_cosyvoice | bit_supertonic },
    { "fast",     bit_parler | bit_cosyvoice | bit_supertonic },
};

constexpr float k_pace_factor_slow     = 0.80f;
constexpr float k_pace_factor_moderate = 1.00f;
constexpr float k_pace_factor_fast     = 1.25f;

constexpr const char * k_control_context = "voice controls";

unsigned bit_of(EngineId engine) {
    switch (engine) {
        case EngineId::Parler:     return bit_parler;
        case EngineId::CosyVoice:  return bit_cosyvoice;
        case EngineId::Supertonic: return bit_supertonic;
        case EngineId::Chatterbox: return bit_chatterbox;
        case EngineId::Audio8:     return bit_audio8;
    }
    throw std::invalid_argument("voice controls: unknown engine id");
}

template <std::size_t N>
std::vector<std::string> collect_all(const control_entry (&table)[N]) {
    std::vector<std::string> names;
    names.reserve(N);
    for (const control_entry & entry : table) {
        names.push_back(entry.name);
    }
    return names;
}

template <std::size_t N>
std::vector<std::string> collect_supported(const control_entry (&table)[N], unsigned mask) {
    std::vector<std::string> names;
    for (const control_entry & entry : table) {
        if (entry.engines & mask) names.push_back(entry.name);
    }
    return names;
}

template <std::size_t N>
std::vector<std::vector<std::string>> collect_subsets(const control_entry (&table)[N]) {
    std::vector<std::vector<std::string>> subsets;
    for (EngineId engine : all_engines()) {
        subsets.push_back(collect_supported(table, bit_of(engine)));
    }
    return subsets;
}

bool contains(const std::vector<std::string> & values, const std::string & value) {
    for (const std::string & candidate : values) {
        if (candidate == value) return true;
    }
    return false;
}

// Valid because EngineId is contiguous from 0 and all_engines() lists it in
// declaration order, which is what collect_subsets() indexes by.
std::size_t index_of(EngineId engine) {
    return static_cast<std::size_t>(engine);
}

const std::vector<std::string> & engine_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> out;
        for (EngineId engine : all_engines()) out.push_back(engine_name(engine));
        return out;
    }();
    return names;
}

const std::vector<std::string> & emotion_subset(EngineId engine) {
    static const std::vector<std::vector<std::string>> subsets = collect_subsets(k_emotions);
    return subsets.at(index_of(engine));
}

const std::vector<std::string> & pace_subset(EngineId engine) {
    static const std::vector<std::vector<std::string>> subsets = collect_subsets(k_paces);
    return subsets.at(index_of(engine));
}

// Keeps the "engine has no such control" case out of canon_in(), whose
// "(valid: )" rendering would be empty and unhelpful.
std::string canon_against(EngineId engine, const char * field,
                          const std::string & value,
                          const std::vector<std::string> & supported) {
    if (supported.empty()) {
        throw std::invalid_argument(std::string(engine_name(engine)) + ": " + field +
                                    " control is not supported by this engine");
    }
    return detail::canon_in(engine_name(engine), field, value, supported);
}

} // namespace

const char * engine_name(EngineId engine) {
    switch (engine) {
        case EngineId::Parler:     return "parler";
        case EngineId::CosyVoice:  return "cosyvoice";
        case EngineId::Supertonic: return "supertonic";
        case EngineId::Chatterbox: return "chatterbox";
        case EngineId::Audio8:     return "audio8";
    }
    throw std::invalid_argument("voice controls: unknown engine id");
}

const std::vector<EngineId> & all_engines() {
    static const std::vector<EngineId> engines = {
        EngineId::Parler,     EngineId::CosyVoice, EngineId::Supertonic,
        EngineId::Chatterbox, EngineId::Audio8,
    };
    return engines;
}

EngineId engine_from_name(const std::string & name) {
    // canon_in throws for an unknown name, so the lookup below always hits.
    const std::string canonical =
        detail::canon_in(k_control_context, "engine", name, engine_names());
    for (EngineId engine : all_engines()) {
        if (canonical == engine_name(engine)) return engine;
    }
    throw std::invalid_argument("voice controls: unknown engine id");
}

const std::vector<std::string> & all_emotions() {
    static const std::vector<std::string> names = collect_all(k_emotions);
    return names;
}

const std::vector<std::string> & supported_emotions(EngineId engine) {
    return emotion_subset(engine);
}

std::string canon_emotion(EngineId engine, const std::string & value) {
    return canon_against(engine, "emotion", value, supported_emotions(engine));
}

bool is_supported_emotion(EngineId engine, const std::string & value) {
    return contains(supported_emotions(engine), detail::to_lower(value));
}

const std::vector<std::string> & all_paces() {
    static const std::vector<std::string> names = collect_all(k_paces);
    return names;
}

const std::vector<std::string> & supported_paces(EngineId engine) {
    return pace_subset(engine);
}

std::string canon_pace(EngineId engine, const std::string & value) {
    return canon_against(engine, "pace", value, supported_paces(engine));
}

bool is_supported_pace(EngineId engine, const std::string & value) {
    return contains(supported_paces(engine), detail::to_lower(value));
}

float pace_rate_factor(const std::string & canonical_pace) {
    // canon_in throws for a non-canonical step, so the chain below always hits.
    const std::string canonical =
        detail::canon_in(k_control_context, "pace", canonical_pace, all_paces());
    if (canonical == "slow") return k_pace_factor_slow;
    if (canonical == "fast") return k_pace_factor_fast;
    return k_pace_factor_moderate;
}

namespace detail {

std::string to_lower(const std::string & value) {
    std::string out = value;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    }
    return out;
}

namespace {

template <typename Range>
std::string format_valid(const Range & valid) {
    std::string list;
    bool first = true;
    for (const auto & candidate : valid) {
        list += first ? " " : ", ";
        list += candidate;
        first = false;
    }
    return list;
}

template <typename Range>
std::string canon_impl(const char * context, const char * field,
                       const std::string & value, const Range & valid) {
    const std::string low = to_lower(value);
    for (const auto & candidate : valid) {
        if (low == candidate) return low;
    }
    throw std::invalid_argument(std::string(context) + ": invalid " + field + " \"" + value +
                                "\" (valid:" + format_valid(valid) + ")");
}

} // namespace

std::string canon_in(const char * context, const char * field,
                     const std::string & value,
                     std::initializer_list<const char *> valid) {
    return canon_impl(context, field, value, valid);
}

std::string canon_in(const char * context, const char * field,
                     const std::string & value,
                     const std::vector<std::string> & valid) {
    return canon_impl(context, field, value, valid);
}

} // namespace detail

} // namespace controls
} // namespace tts_cpp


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

// Greatest common divisor.
static int gcd_int(int a, int b) {
    while (b) { int t = a % b; a = b; b = t; }
    return a;
}

std::vector<float> resample_sinc(const std::vector<float> & in,
                                 int sr_in, int sr_out,
                                 int taps_half)
{
    if (sr_in == sr_out) return in;
    if (in.empty()) return {};
    (void)gcd_int;  // historical helper, no longer needed

    // Straight sinc interpolation: for each output sample at fractional input
    // position t, accumulate h((t - k)) * x[k] over a window of 2*taps_half+1
    // surrounding input indices.  Cutoff at min(sr_in, sr_out)/2 prevents
    // aliasing when downsampling and keeps upsampling bandlimited.
    const double fc  = 0.5 * std::min(sr_in, sr_out) / (double)sr_in; // fraction of input rate
    const double beta = 8.6;   // Kaiser, ~ -90 dB sidelobe
    const double inv_i0_beta = 1.0 / bessel_i0(beta);

    const double rate  = (double)sr_out / (double)sr_in;
    const size_t L_in  = in.size();
    const size_t L_out = (size_t)std::floor((double)L_in * rate);
    std::vector<float> out(L_out, 0.0f);

    for (size_t n = 0; n < L_out; ++n) {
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
        out[n] = acc;
    }
    return out;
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

std::vector<float> OutputResampler::process(const std::vector<float> & native_chunk) {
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

    std::vector<float> full_out = resample_sinc(native_, native_sr_, target_sr_, taps_half_);
    if (stable > full_out.size()) {
        stable = full_out.size();
    }
    std::vector<float> out(full_out.begin() + emitted_, full_out.begin() + stable);
    emitted_ = stable;
    return out;
}

std::vector<float> OutputResampler::finish() {
    if (passthrough_) {
        return {};
    }
    std::vector<float> full_out = resample_sinc(native_, native_sr_, target_sr_, taps_half_);
    if (emitted_ >= full_out.size()) {
        emitted_ = full_out.size();
        return {};
    }
    std::vector<float> out(full_out.begin() + emitted_, full_out.end());
    emitted_ = full_out.size();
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
                bool (*pred)(uint32_t))
{
    if (hi <= lo + 1) return SIZE_MAX;
    const size_t t = std::clamp(target, lo + 1, hi);
    for (size_t r = t; r <= hi; ++r) {
        if (pred(cps[r - 1].cp)) return r;
    }
    for (size_t r = t; r > lo + 1; --r) {
        if (pred(cps[r - 2].cp)) return r - 1;
    }
    return SIZE_MAX;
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
size_t pick_break(const std::vector<cp_at> & cps,
                  size_t target,
                  size_t sent_lo, size_t sent_hi,
                  size_t norm_lo, size_t norm_hi)
{
    if (size_t b = scan_for(cps, target, sent_lo, sent_hi, is_sentence_end_cp);
        b != SIZE_MAX) return b;
    if (size_t b = scan_for(cps, target, norm_lo, norm_hi, is_clause_end_cp);
        b != SIZE_MAX) return b;
    if (size_t b = scan_for(cps, target, norm_lo, norm_hi, is_space_cp_s12);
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

std::vector<std::string> split_for_streaming(
    const std::string & text,
    int target_tokens,
    int first_chunk_tokens,
    int tolerance_pct,
    int min_chunk_tokens)
{
    std::vector<std::string> out;
    if (target_tokens <= 0 || text.empty()) {
        // Caller is responsible for falling back to the batch path when
        // target_tokens <= 0; returning a single-element vector here so
        // the chunker remains usable as a defensive no-op splitter.
        if (!text.empty()) out.push_back(text);
        return out;
    }

    const std::vector<cp_at> cps = decode_with_byte_offsets(text);
    if (cps.empty()) return out;

    const int tol_pct        = std::clamp(tolerance_pct, 0, 100);
    const int min_chunk      = std::max(1, min_chunk_tokens);
    // Effective targets clamp up to min_chunk so the chunker never aims
    // for a sub-minimum chunk (the model glitches on stub input below
    // ~30 tokens — verified empirically on multiple seeds and texts).
    const int target_eff     = std::max(target_tokens, min_chunk);
    const int first_eff      = first_chunk_tokens > 0
                                   ? std::max(first_chunk_tokens, min_chunk)
                                   : 0;

    const size_t total = cps.size();
    size_t       start = 0;
    int          chunk_idx = 0;

    while (start < total) {
        const int target_this = (chunk_idx == 0 && first_eff > 0)
                                    ? first_eff
                                    : target_eff;

        // Tight window — for clause/whitespace boundaries and the
        // hard-cut fallback.  Driven by the user-supplied tolerance.
        // Lower bound is bumped to start + min_chunk so a break can't
        // produce a sub-minimum chunk on this iteration.
        int norm_lo_rel = std::max(1, target_this - target_this * tol_pct / 100);
        int norm_hi_rel = target_this + target_this * tol_pct / 100;
        norm_lo_rel     = std::max(norm_lo_rel, min_chunk);
        norm_hi_rel     = std::max(norm_hi_rel, norm_lo_rel);

        // Wide window — sentence-end search.  Reaches back to half the
        // effective target (so a sentence break that yields a too-small
        // chunk is rejected by the min_chunk floor) and forward to 2×
        // the target.  2× is empirical: catches a long-but-reasonable
        // first sentence in multi-sentence text (~75-90 chars at
        // target=50), but narrow enough that for a genuinely runaway
        // sentence (>2× target with no internal periods), the chunker
        // falls through to whitespace and produces multiple sub-
        // sentence chunks instead of slurping the whole tail as one
        // huge "sentence-aligned" chunk.
        int sent_lo_rel = std::max(1, target_this / 2);
        int sent_hi_rel = target_this * 2;
        sent_lo_rel     = std::max(sent_lo_rel, min_chunk);
        sent_hi_rel     = std::max(sent_hi_rel, sent_lo_rel);

        const size_t norm_lo = std::min(start + (size_t) norm_lo_rel, total);
        const size_t norm_hi = std::min(start + (size_t) norm_hi_rel, total);
        const size_t sent_lo = std::min(start + (size_t) sent_lo_rel, total);
        const size_t sent_hi = std::min(start + (size_t) sent_hi_rel, total);

        size_t brk;
        if (norm_hi <= start + 1 || total - start <= (size_t) norm_hi_rel) {
            // Entire remainder fits inside this chunk's upper tolerance —
            // take it all.  Avoids leaving a tiny sub-tolerance tail.
            brk = total;
        } else {
            const size_t target_abs = std::min(start + (size_t) target_this, total);
            brk = pick_break(cps, target_abs,
                             sent_lo, sent_hi,
                             norm_lo, norm_hi);
        }

        std::string chunk = slice_to_string(cps, start, brk, text);
        if (!chunk.empty()) out.push_back(std::move(chunk));
        start = brk;
        ++chunk_idx;
    }

    // Tail-merge heuristic: if the last chunk is genuinely tiny, fold
    // it into the previous chunk to avoid paying full pipeline cost for
    // a handful of trailing tokens.  Mirrors chatterbox_engine.cpp:608.
    //
    // Threshold is intentionally `max(6, target_tokens/3)`, NOT
    // `min_chunk_tokens` — using min_chunk here would merge any
    // last-chunk shorter than the floor, which can swallow a complete
    // final sentence (e.g. Korean "공원에서 산책하기 좋은 날이다."
    // is 18 code points, below a min_chunk=30 floor, but is itself a
    // valid sentence-aligned chunk that the model handles fine because
    // CJK information density per code point is much higher than ASCII).
    // The min_chunk floor governs what the chunker proactively *aims
    // for*, not what it does with whatever's left after the last natural
    // boundary.
    if (out.size() >= 2) {
        const std::vector<cp_at> tail_cps = decode_with_byte_offsets(out.back());
        const int                tail_thresh = std::max(6, target_tokens / 3);
        if ((int) tail_cps.size() < tail_thresh) {
            std::string merged = out[out.size() - 2];
            if (!merged.empty() && !out.back().empty()) merged.push_back(' ');
            merged += out.back();
            out.pop_back();
            out.back() = std::move(merged);
        }
    }

    return out;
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

// nlohmann/json is vendored as a single header (src/json.hpp) rather than
// pulled via vcpkg: tts-cpp builds standalone (its CMake only
// find_package()s ggml / OpenMP / BLAS — there is no vcpkg manifest in
// this tree), and the parser must stay robust against untrusted input, so
// a battle-tested parser beats a hand-rolled one.  Mirrors the existing
// single-header vendoring convention in this tree (e.g. npy.h).
#include "nlohmann/json.hpp"

#include <fstream>
#include <sstream>

namespace tts_cpp::supertonic::detail {

using nlohmann::json;

namespace {

// A voice field is either the canonical `{ "data": [...] }` object or a
// bare `[...]` array. Returns the data array, or nullptr when neither.
const json * find_data_array(const json & field) {
    if (field.is_object()) {
        const auto dit = field.find("data");
        return dit != field.end() ? &(*dit) : nullptr;
    }
    if (field.is_array()) {
        return &field;
    }
    return nullptr;
}

bool to_f32_vector(const json & arr, std::vector<float> & out) {
    out.clear();
    out.reserve(arr.size());
    for (const auto & v : arr) {
        if (!v.is_number()) {
            return false;
        }
        out.push_back(v.get<float>());
    }
    return true;
}

// Product of a shape array.  Sets ok=false if any dimension is not a
// positive integer — a zero / negative / non-integer dim is an invalid
// shape, not a tensor we should silently accept.
long long shape_product(const json & shape, bool & ok) {
    long long prod = 1;
    ok = true;
    for (const auto & dim : shape) {
        if (!dim.is_number_integer() || dim.get<long long>() <= 0) {
            ok = false;
            return 0;
        }
        prod *= dim.get<long long>();
    }
    return prod;
}

// `shape` is optional; when present it must be a non-empty array of
// positive integers whose product equals the flattened data length.
bool shape_matches_data(const json & field, size_t data_len, std::string * mismatch) {
    if (!field.is_object()) {
        return true;
    }
    const auto sit = field.find("shape");
    if (sit == field.end()) {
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
    const auto it = node.find(key);
    if (it == node.end()) {
        if (err) *err = std::string("voice json: missing '") + key + "'";
        return false;
    }

    const json & field = *it;
    const json * data  = find_data_array(field);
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
    if (!shape_matches_data(field, out.size(), &mismatch)) {
        if (err) *err = std::string("voice json: '") + key + "' " + mismatch;
        return false;
    }

    return true;
}

void read_optional_name(const json & j, external_voice & out) {
    const auto nit = j.find("name");
    if (nit != j.end() && nit->is_string()) {
        out.name = nit->get<std::string>();
        return;
    }
    const auto mit = j.find("metadata");
    if (mit != j.end() && mit->is_object()) {
        const auto mnit = mit->find("name");
        if (mnit != mit->end() && mnit->is_string()) {
            out.name = mnit->get<std::string>();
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

#include "models/supertonic_unicode_tables.inc"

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
    SynthesisResult run_single_chunk(const std::string & text, int seed,
                                     bool is_continuation = false) {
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

        float duration_raw = 0.0f;
        if (!supertonic_duration_forward_ggml(model, text_ids.data(), (int) text_ids.size(),
                                              style_dp, duration_raw, &error)) {
            throw std::runtime_error("Supertonic Engine: duration failed: " + error);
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
        SynthesisResult result = run_single_chunk(text, opts.seed);
        // batch path resamples the whole utterance once at the end
        // (run_single_chunk returns native PCM).  0 / native == passthrough.
        const int native_sr = result.sample_rate;
        const int out_sr    = opts.output_sample_rate > 0
                                ? opts.output_sample_rate : native_sr;
        result.pcm         = resample_for_output(std::move(result.pcm), native_sr, out_sr);
        result.sample_rate = out_sr;
        return result;
    }

    // Streaming path: chunk text via the multilingual splitter, run the
    // full per-chunk pipeline, apply an anti-click raised-cosine fade
    // across inter-chunk seams, invoke `on_chunk` synchronously, and
    // accumulate the full PCM in the returned result (callback is an
    // *addition*, not a replacement — matches Chatterbox semantics).
    SynthesisResult synthesize_streaming(const std::string & text,
                                         const StreamCallback & on_chunk,
                                         bool preserve_segment = false) {
        if (text.empty()) {
            throw std::runtime_error("Supertonic Engine: text is empty");
        }

        std::vector<std::string> chunks = preserve_segment ? std::vector<std::string>{text} : detail::split_for_streaming(
            text,
            opts.stream_chunk_tokens,
            opts.stream_first_chunk_tokens,
            opts.stream_chunk_tolerance_pct,
            opts.stream_min_chunk_tokens);

        if (chunks.empty()) {
            throw std::runtime_error("Supertonic Engine: chunker produced no chunks");
        }

        // Optional chunk-boundary trace for debugging the multilingual
        // splitter.  Off by default; opt-in via env var so production
        // synthesis isn't slowed by stderr writes.
        if (const char * env = std::getenv("SUPERTONIC_LOG_CHUNKS"); env && env[0] == '1') {
            for (size_t i = 0; i < chunks.size(); ++i) {
                std::fprintf(stderr, "chunk[%zu] (%zu bytes): %s\n",
                             i, chunks[i].size(), chunks[i].c_str());
            }
        }

        // one utterance-spanning output resampler for the whole
        // stream.  run_single_chunk now returns NATIVE PCM; feeding every chunk
        // through a single OutputResampler makes the streamed (resampled) output
        // bit-identical to resampling the assembled native utterance once, with
        // no per-chunk seam or length drift (mirrors chatterbox::Engine).  0 /
        // native == passthrough.
        const int native_sr = model.hparams.sample_rate;
        const int out_sr    = opts.output_sample_rate > 0
                                ? opts.output_sample_rate : native_sr;
        OutputResampler out_resampler(native_sr, opts.output_sample_rate);

        SynthesisResult full;
        full.duration_s  = 0.0f;
        full.sample_rate = out_sr;

        const int n_chunks = (int) chunks.size();
        for (int k = 0; k < n_chunks; ++k) {
            if (cancel_flag.load(std::memory_order_acquire)) {
                throw std::runtime_error(
                    "Supertonic Engine: cancelled during streaming chunk "
                    + std::to_string(k));
            }

            // Use opts.seed for every chunk.  Each chunk has a different
            // predicted latent_len (driven by its own text and duration
            // model), so the RNG produces different-length noise tensors
            // for each chunk even with the same seed — there's no risk
            // of identical starting noise across chunks.  An earlier
            // version perturbed the seed per chunk (opts.seed + k) as
            // a defensive measure, but that landed some chunks on
            // nearby seeds where the model produces phantom phoneme
            // artifacts ("park.K" tail).  Keeping the user's chosen
            // seed across chunks gives consistent, controllable output.
            //
            // is_continuation: chunks that DON'T end on a natural
            // sentence terminator (.?! and the CJK / Devanagari / Urdu
            // equivalents) need preprocess to skip the auto-appended
            // period.  Otherwise the model hears the stub as a complete
            // sentence with falling intonation + trailing artifacts —
            // the failure mode that originally restricted us to
            // sentence-only chunking.  With the flag, mid-clause /
            // mid-word chunk endings flow through with their natural
            // (un-punctuated) tail so the model treats them as a
            // continuation.
            const bool is_continuation = !chunk_ends_with_sentence_term(chunks[k]);
            if (const char * env = std::getenv("SUPERTONIC_LOG_CHUNKS");
                env && env[0] == '1') {
                std::fprintf(stderr, "chunk[%d] is_continuation=%d\n",
                             k, (int) is_continuation);
            }
            SynthesisResult chunk_res = run_single_chunk(chunks[k], opts.seed,
                                                         is_continuation);

            // Anti-click raised-cosine fade across inter-chunk seams.
            // Without HiFT cache continuity (Supertonic runs each chunk
            // as a fresh independent pipeline), plain concatenation can
            // produce a faint click at the boundary.  ~10 ms is enough
            // to hide the click without audibly attenuating speech.
            // Applied to the start of every non-first chunk and the end
            // of every non-last chunk.  The very-first chunk start and
            // very-last chunk end are left untouched so the streamed
            // output is acoustically equivalent to the batch output at
            // those endpoints.
            const int    sr      = chunk_res.sample_rate;
            const size_t fade_n  = std::min<size_t>(
                                       (size_t)(sr * 10 / 1000),
                                       chunk_res.pcm.size() / 2);
            const bool   is_first = (k == 0);
            const bool   is_last  = (k == n_chunks - 1);

            if (!is_first && fade_n > 0) {
                for (size_t i = 0; i < fade_n; ++i) {
                    const float t = (float) i / (float) fade_n;
                    const float w = 0.5f * (1.0f - std::cos((float) M_PI * t));
                    chunk_res.pcm[i] *= w;
                }
            }
            if (!is_last && fade_n > 0) {
                const size_t n = chunk_res.pcm.size();
                for (size_t i = 0; i < fade_n; ++i) {
                    const float t = (float) i / (float) fade_n;
                    const float w = 0.5f * (1.0f - std::cos((float) M_PI * t));
                    chunk_res.pcm[n - 1 - i] *= w;
                }
            }

            // feed the faded NATIVE chunk through the utterance-
            // spanning resampler.  process() returns only the now-stable output
            // samples; finish() flushes the right-edge tail on the final chunk.
            // Concatenated they equal resampling the whole native utterance once
            // (passthrough when the output rate is 0 / native).  Fire the
            // callback with the emitted buffer so result.pcm == concat(chunks).
            std::vector<float> emit = out_resampler.process(chunk_res.pcm);
            if (is_last) {
                std::vector<float> tail = out_resampler.finish();
                emit.insert(emit.end(), tail.begin(), tail.end());
            }
            if (on_chunk) on_chunk(emit.data(), emit.size(), k, is_last);

            if (k == 0 && n_chunks > 1 && !emit.empty()) {
                full.pcm.reserve(emit.size() * n_chunks);
            }
            full.pcm.insert(full.pcm.end(), emit.begin(), emit.end());
            full.duration_s += chunk_res.duration_s;
            if (k == 0) full.vector_estimator_synthesis_backend = std::move(chunk_res.vector_estimator_synthesis_backend);
            else if (full.vector_estimator_synthesis_backend != chunk_res.vector_estimator_synthesis_backend)
                full.vector_estimator_synthesis_backend = "mixed";
            if (k == 0) full.text_encoder_synthesis_backend = std::move(chunk_res.text_encoder_synthesis_backend);
            else if (full.text_encoder_synthesis_backend != chunk_res.text_encoder_synthesis_backend)
                full.text_encoder_synthesis_backend = "mixed";
            if (k == 0) {
                full.vocoder_synthesis_backend =
                    std::move(chunk_res.vocoder_synthesis_backend);
            } else if (full.vocoder_synthesis_backend != chunk_res.vocoder_synthesis_backend) {
                full.vocoder_synthesis_backend = "mixed";
            }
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

SynthesisResult Engine::synthesize(const std::string & text) {
    pimpl_->cancel_flag.store(false, std::memory_order_release);
    return pimpl_->synthesize(text);
}

SynthesisResult Engine::synthesize(const std::string & text,
                                   const StreamCallback & on_chunk) {
    pimpl_->cancel_flag.store(false, std::memory_order_release);
    // Fall through to the batch path when streaming is disabled or no
    // callback is wired up.  Both conditions match the Chatterbox
    // semantics — callers can pass a no-op callback safely.
    if (!on_chunk || pimpl_->opts.stream_chunk_tokens <= 0) {
        return pimpl_->synthesize(text);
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
    detail::release_vector_estimator_thread_local_caches();
    detail::release_text_encoder_thread_local_caches();
    detail::release_vocoder_thread_local_caches();
    detail::release_duration_thread_local_caches();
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
    pimpl_->synthesize(text);  // discard result
}

const EngineOptions & Engine::options() const {
    return pimpl_->opts;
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
            config.stream_chunk_tolerance_pct > 0 ? config.stream_chunk_tolerance_pct : 20;
        if (config.prewarm) {
            opts.prewarm_text = (opts.language == "tr") ? "Merhaba." : "Hello.";
        }

        engine_ = std::make_unique<tts_cpp::supertonic::Engine>(opts);
        // Probe native sample rate via a lightweight metadata check or default 44100;
        // Supertonic GGUF stores 44100 Hz (updated on first synthesis if different).
    }

    int32_t native_sample_rate() const override {
        return native_sr_;
    }

    TtsSynthesis synthesize(const std::string & text) override {
        auto res = engine_->synthesize(text);
        native_sr_ = res.sample_rate;
        return { std::move(res.pcm), res.sample_rate, res.duration_s };
    }

    TtsSynthesis synthesize_stream(const std::string & text,
                                   const TtsChunkFn & on_chunk) override {
        auto cb = [&](const float * pcm, std::size_t samples, int chunk_index, bool is_last) {
            if (on_chunk) {
                on_chunk(pcm, samples, native_sr_, static_cast<int32_t>(chunk_index), is_last);
            }
        };
        auto res = engine_->synthesize(text, cb);
        native_sr_ = res.sample_rate;
        return { std::move(res.pcm), res.sample_rate, res.duration_s };
    }

    void cancel() override {
        if (engine_) {
            engine_->cancel();
        }
    }

private:
    std::unique_ptr<tts_cpp::supertonic::Engine> engine_;
    int32_t native_sr_ = 44100;
};

} // namespace

std::unique_ptr<TtsEngine> create_supertonic_engine(
    const avf_tts_config_t & config,
    const assistvoxflow::backend::ResolvedDevice & dev) {
    return std::make_unique<SupertonicTtsEngine>(config, dev);
}

} // namespace assistvoxflow::tts
