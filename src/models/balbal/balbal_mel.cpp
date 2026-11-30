#include "models/balbal/balbal_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace assistvoxflow::balbal::detail {

void build_sin_pos_emb(int64_t T, int32_t d_model, std::vector<float> & out) {
    // Ordered [T-1, T-2, ..., 0, -1, ..., -(T-1)] -> length 2*T - 1, width d_model
    const int64_t L = 2 * T - 1;
    out.resize(static_cast<size_t>(L * d_model));
    const double scale = -std::log(10000.0) / static_cast<double>(d_model);
    for (int64_t i = 0; i < L; ++i) {
        const double pos = static_cast<double>((T - 1) - i);
        float * row = out.data() + i * d_model;
        for (int32_t k = 0; k < d_model; k += 2) {
            const double div = std::exp(static_cast<double>(k) * scale);
            row[k] = static_cast<float>(std::sin(pos * div));
            if (k + 1 < d_model) {
                row[k + 1] = static_cast<float>(std::cos(pos * div));
            }
        }
    }
}

void build_refiner_pos_emb(int64_t T, int32_t width, std::vector<float> & out) {
    out.resize(static_cast<size_t>(T * width));
    const double scale = -std::log(10000.0) / static_cast<double>(width);
    for (int64_t i = 0; i < T; ++i) {
        const double pos = static_cast<double>(i);
        float * row = out.data() + i * width;
        for (int32_t k = 0; k < width; k += 2) {
            const double div = std::exp(static_cast<double>(k) * scale);
            row[k] = static_cast<float>(std::sin(pos * div));
            if (k + 1 < width) {
                row[k + 1] = static_cast<float>(std::cos(pos * div));
            }
        }
    }
}

void compute_balbal_mel(
    const avf_balbal & b,
    const float * pcm,
    size_t n_samples,
    std::vector<float> & out_mel,
    int64_t & out_frames) {
    // frontend.basis is [514, 1, 512] -> 514 rows (257 cos + 257 sin) of length 512
    // Center pad with 256 zeros on each side, hop = 160, win = 512
    const int64_t pad = kFrontendFftSize / 2;
    const int64_t win = kFrontendFftSize;
    const int64_t hop = 160;
    const int64_t padded_len = static_cast<int64_t>(n_samples) + 2 * pad;
    out_frames = (padded_len >= win) ? (1 + (padded_len - win) / hop) : 0;
    if (out_frames <= 0) {
        out_mel.clear();
        return;
    }

    // Apply 0.97 preemphasis matching NeMo AudioToMelSpectrogramPreprocessor
    std::vector<float> padded(static_cast<size_t>(padded_len), 0.0f);
    float * preemph = padded.data() + pad;
    preemph[0] = pcm[0];
    for (size_t i = 1; i < n_samples; ++i) {
        preemph[i] = pcm[i] - 0.97f * pcm[i - 1];
    }

    constexpr int32_t n_fft_bins = kFrontendBins;
    const int32_t n_mels = b.hp.n_mels; // 80
    // Store in [n_mels, out_frames] (ne[0]=n_mels, ne[1]=out_frames) matching PyTorch [B, 1, T, 80]
    out_mel.assign(static_cast<size_t>(n_mels * out_frames), 0.0f);

    std::array<float, n_fft_bins> pow_spec;
    const float log_guard = std::ldexp(1.0f, -24);

    // 512-point portable Radix-2 Cooley-Tukey FFT using Hann window from frontend.basis[0..511]
    constexpr int32_t N = kFrontendFftSize;
    static const struct FftTables {
        std::array<uint16_t, N> bitrev{};
        std::array<float, N / 2> tw_re{};
        std::array<float, N / 2> tw_im{};
        FftTables() {
            for (int32_t i = 0; i < N; ++i) {
                uint32_t r = 0, x = static_cast<uint32_t>(i);
                for (int32_t b = 0; b < 9; ++b) {
                    r = (r << 1) | (x & 1u);
                    x >>= 1;
                }
                bitrev[i] = static_cast<uint16_t>(r);
            }
            const double two_pi_n = -2.0 * 3.14159265358979323846 / static_cast<double>(N);
            for (int32_t k = 0; k < N / 2; ++k) {
                tw_re[k] = static_cast<float>(std::cos(two_pi_n * k));
                tw_im[k] = static_cast<float>(std::sin(two_pi_n * k));
            }
        }
    } fft_tbl;

    const float * hann_win = b.hann_window.data(); // k=0 cosine row == Hann window
    std::array<float, N> re_buf{};
    std::array<float, N> im_buf{};

    for (int64_t t = 0; t < out_frames; ++t) {
        const float * frame = padded.data() + t * hop;
        for (int32_t i = 0; i < N; ++i) {
            const uint16_t j = fft_tbl.bitrev[i];
            re_buf[i] = frame[j] * hann_win[j];
            im_buf[i] = 0.0f;
        }
        for (int32_t len = 2; len <= N; len <<= 1) {
            const int32_t half = len >> 1;
            const int32_t step = N / len;
            for (int32_t i = 0; i < N; i += len) {
                for (int32_t j = 0; j < half; ++j) {
                    const float wr = fft_tbl.tw_re[j * step];
                    const float wi = fft_tbl.tw_im[j * step];
                    const int32_t i1 = i + j;
                    const int32_t i2 = i1 + half;
                    const float tr = wr * re_buf[i2] - wi * im_buf[i2];
                    const float ti = wr * im_buf[i2] + wi * re_buf[i2];
                    re_buf[i2] = re_buf[i1] - tr;
                    im_buf[i2] = im_buf[i1] - ti;
                    re_buf[i1] += tr;
                    im_buf[i1] += ti;
                }
            }
        }
        bool finite_power = true;
        for (int32_t k = 0; k < n_fft_bins; ++k) {
            pow_spec[k] = re_buf[k] * re_buf[k] + im_buf[k] * im_buf[k];
            finite_power &= std::isfinite(pow_spec[k]);
        }
        for (int32_t m = 0; m < n_mels; ++m) {
            const float * fb_row = b.fb_host.data() + static_cast<size_t>(m) * n_fft_bins;
            // Keep dense arithmetic for nonfinite power, where zero weights still affect the result.
            const auto band = finite_power ? b.mel_bands[m] : avf_balbal::MelBand{0, n_fft_bins};
            float s = 0.0f;
            for (int32_t k = band.begin; k < band.end; ++k) {
                s += pow_spec[k] * fb_row[k];
            }
            out_mel[static_cast<size_t>(t) * n_mels + m] = std::log(s + log_guard);
        }
    }

    // Utterance-level per-mel normalization
    for (int32_t m = 0; m < n_mels; ++m) {
        double sum = 0.0;
        for (int64_t t = 0; t < out_frames; ++t) sum += out_mel[static_cast<size_t>(t) * n_mels + m];
        const double mean = sum / static_cast<double>(out_frames);
        double var = 0.0;
        for (int64_t t = 0; t < out_frames; ++t) {
            const double d = out_mel[static_cast<size_t>(t) * n_mels + m] - mean;
            var += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / std::max<int64_t>(1, out_frames - 1)) + 1e-5f);
        for (int64_t t = 0; t < out_frames; ++t) {
            float & v = out_mel[static_cast<size_t>(t) * n_mels + m];
            v = (v - static_cast<float>(mean)) * inv_std;
        }
    }
    if (out_frames > 1) {
        out_frames -= 1;
        out_mel.resize(static_cast<size_t>(out_frames * n_mels));
    }
}

std::string decode_ctc_greedy(
    const avf_balbal & b,
    const float * log_probs, // [V+1, T]
    int64_t T,
    bool * high_margin) {
    const int32_t V = b.hp.vocab_size;
    const int32_t stride = V + 1;
    int32_t prev = -1;
    bool confident = true;
    std::string text;
    for (int64_t t = 0; t < T; ++t) {
        const float * row = log_probs + t * stride;
        int32_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        float runner_up = best_val;
        for (int32_t c = 0; c < stride; ++c) {
            float v = row[c] / std::max(0.05f, b.temperature);
            if (c == V) v += b.blank_bias;
            if (v > best_val) {
                if (high_margin) runner_up = best_val;
                best_val = v;
                best_id = c;
            } else if (high_margin && v > runner_up) {
                runner_up = v;
            }
        }
        if (best_id != V && best_id != prev && best_id >= 0 && static_cast<size_t>(best_id) < b.tokens.size()) {
            if (high_margin && !(best_val - runner_up >= 1.25f)) confident = false;
            const std::string & p = b.tokens[best_id];
            // SentencePiece U+2581 (\xe2\x96\x81) -> space
            size_t pos = 0;
            while (pos < p.size()) {
                if (pos + 2 < p.size() &&
                    static_cast<unsigned char>(p[pos]) == 0xE2 &&
                    static_cast<unsigned char>(p[pos + 1]) == 0x96 &&
                    static_cast<unsigned char>(p[pos + 2]) == 0x81) {
                    if (!text.empty()) text.push_back(' ');
                    pos += 3;
                } else {
                    text.push_back(p[pos]);
                    ++pos;
                }
            }
        }
        prev = best_id;
    }
    if (high_margin) *high_margin = confident && !text.empty();
    return text;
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

    auto tr_lower = [](const std::string & s) {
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

    std::vector<std::string> words;
    size_t pos = 0;
    while (pos < input.size()) {
        while (pos < input.size() && input[pos] == ' ') ++pos;
        if (pos >= input.size()) break;
        size_t end = pos;
        while (end < input.size() && input[end] != ' ') ++end;
        words.push_back(input.substr(pos, end - pos));
        pos = end;
    }

    std::vector<std::string> out;
    for (size_t i = 0; i < words.size();) {
        // Parse maximal sequence of Turkish number words (only convert if >= 2 words or >= 100 or preceded by yüzde)
        bool is_pct = (tr_lower(words[i]) == "yüzde" && i + 1 < words.size());
        size_t start = is_pct ? i + 1 : i;
        size_t j = start;
        int64_t total = 0;
        int64_t cur = 0;
        bool has_num = false;
        std::string trail;
        while (j < words.size()) {
            std::string w = words[j];
            std::string p;
            while (!w.empty() && (w.back() == '.' || w.back() == ',' || w.back() == '!' || w.back() == '?' || w.back() == ':' || w.back() == ';')) {
                p.insert(p.begin(), w.back());
                w.pop_back();
            }
            std::string lw = tr_lower(w);
            if (auto it = ones.find(lw); it != ones.end()) {
                cur += it->second;
                has_num = true;
            } else if (auto it2 = tens.find(lw); it2 != tens.end()) {
                cur += it2->second;
                has_num = true;
            } else if (lw == "yüz") {
                cur = (cur == 0 ? 1 : cur) * 100;
                has_num = true;
            } else if (auto it3 = scales.find(lw); it3 != scales.end()) {
                total += (cur == 0 ? 1 : cur) * it3->second;
                cur = 0;
                has_num = true;
            } else {
                break;
            }
            ++j;
            if (!p.empty()) {
                trail = p;
                break;
            }
        }
        const int64_t val = total + cur;
        const size_t n_words = j - start;
        if (has_num && (is_pct || n_words >= 2 || val >= 100)) {
            out.push_back((is_pct ? "%" : "") + std::to_string(val) + trail);
            i = j;
        } else {
            out.push_back(words[i]);
            ++i;
        }
    }

    std::string joined;
    for (size_t i = 0; i < out.size(); ++i) {
        if (i > 0) joined.push_back(' ');
        joined += out[i];
    }
    return joined;
}

} // namespace assistvoxflow::balbal::detail
