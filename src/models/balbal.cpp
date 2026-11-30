#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/error.hpp"
#include "core/mapped_file.hpp"
#include "models/stt_internal.hpp"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <gguf.h>
#ifdef GGML_USE_VULKAN
#include <ggml-vulkan.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr int32_t kFrontendFftSize = 512;
constexpr int32_t kFrontendBins = kFrontendFftSize / 2 + 1;

char * dup_cstr(const std::string & s) {
    char * p = static_cast<char *>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

struct BalbalHparams {
    std::string family = "balbal-v2-manas";
    int32_t d_model = 512;
    int32_t n_layers = 18;
    int32_t n_heads = 8;
    int32_t vocab_size = 2048;
    int32_t n_mels = 80;
    int32_t refiner_width = 256;
    int32_t refiner_layers = 2;
    int32_t refiner_heads = 4;
    int32_t refiner_loops = 3;
    int32_t pkm_heads = 8;
    int32_t pkm_subkeys = 1000;
    int32_t pkm_key_dim = 64;
    int32_t pkm_value_dim = 192;
    int32_t pkm_top_k = 32;
    int32_t pkm_context_frames = 3;
};

struct ggml_tensor * linear_layer(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * w,
    struct ggml_tensor * b = nullptr) {
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

struct ggml_tensor * layer_norm_layer(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * w,
    struct ggml_tensor * b = nullptr,
    float eps = 1e-5f) {
    struct ggml_tensor * y = ggml_norm(ctx, x, eps);
    if (w) y = ggml_mul(ctx, y, w);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

// RelPositionMultiHeadAttention relative shift on [T, 2*T - 1, H, 1] -> [T, T, H, 1]
struct ggml_tensor * rel_shift_ggml(struct ggml_context * ctx, struct ggml_tensor * x, int64_t T) {
    // x has shape [2*T - 1, T, H, 1] (ne[0] = 2*T - 1, ne[1] = T, ne[2] = H)
    // Pad ne[0] on left by 1 -> [2*T, T, H, 1]
    struct ggml_tensor * padded = ggml_pad_ext(ctx, x, 1, 0, 0, 0, 0, 0, 0, 0);
    // View as [T, 2*T, H, 1], drop first column -> [T, 2*T - 1, H, 1], then reshape back to [2*T - 1, T, H, 1]
    struct ggml_tensor * r1 = ggml_reshape_3d(ctx, padded, T, 2 * T, x->ne[2]);
    struct ggml_tensor * sliced = ggml_view_3d(ctx, r1, T, 2 * T - 1, x->ne[2], r1->nb[1], r1->nb[2], r1->nb[1]);
    struct ggml_tensor * r2 = ggml_reshape_3d(ctx, ggml_cont(ctx, sliced), 2 * T - 1, T, x->ne[2]);
    // Keep first T elements along ne[0]: [T, T, H]
    // Note: NeMo's pos_emb is ordered [T-1 ... -(T-1)], so indices [T-1 .. 2*T-2] or [0 .. T-1] match;
    // ggml_view_3d takes [T, T, H] from offset 0 (matching NeMo's slice [..., :T]).
    return ggml_cont(ctx, ggml_view_3d(ctx, r2, T, T, x->ne[2], r2->nb[1], r2->nb[2], 0));
}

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

} // namespace

struct avf_balbal {
    BalbalHparams hp;
    std::vector<std::string> tokens;
    std::string active_backend;

    struct gguf_context * gguf_ctx = nullptr;
    struct ggml_context * weight_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_t cpu_backend = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    ggml_backend_sched_t sched = nullptr;

    std::unordered_map<std::string, struct ggml_tensor *> tensors;
    assistvoxflow::core::MappedFile pkm_mmap;
    const uint8_t * pkm_values_ptr = nullptr;
    ggml_type pkm_values_type = GGML_TYPE_F32;
    int64_t pkm_values_ne0 = 0;
    int64_t pkm_values_ne1 = 0;
    size_t pkm_values_row_bytes = 0;
    std::vector<float> basis_host; // [514, 512]
    std::vector<float> fb_host;    // [80, 257]
    struct MelBand { int32_t begin; int32_t end; };
    std::vector<MelBand> mel_bands;
    std::vector<float> inv_temp_host; // [pkm_heads]
    static constexpr int64_t kMaxPosCache = 1024;
    std::vector<float> sin_pos_cache; // [(2*kMaxPosCache - 1) * d_model]
    std::vector<float> ref_pos_cache; // [kMaxPosCache * refiner_width]

    float temperature = 1.0f;
    float blank_bias = 0.0f;
    bool itn = true;
    bool low_memory_idle = false;
    size_t pkm_mmap_off = 0;
    size_t pkm_mmap_len = 0;
    int32_t threads = 4;

    struct ggml_tensor * get(const std::string & name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : it->second;
    }

    ~avf_balbal() {
        pkm_values_ptr = nullptr;
        pkm_mmap.close();
        if (sched) ggml_backend_sched_free(sched);
        if (weight_buf) ggml_backend_buffer_free(weight_buf);
        if (weight_ctx) ggml_free(weight_ctx);
        if (gguf_ctx) gguf_free(gguf_ctx);
        if (backend && backend != cpu_backend) ggml_backend_free(backend);
        if (cpu_backend) ggml_backend_free(cpu_backend);
    }
};

namespace {

bool load_balbal_gguf(avf_balbal & b, const char * path, const assistvoxflow::backend::ResolvedDevice & dev) {
    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gparams{};
    gparams.no_alloc = true;
    gparams.ctx = &meta_ctx;
    b.gguf_ctx = gguf_init_from_file(path, gparams);
    if (!b.gguf_ctx || !meta_ctx) return false;

    auto get_u32 = [&](const char * k, int32_t def) -> int32_t {
        const int64_t idx = gguf_find_key(b.gguf_ctx, k);
        return idx >= 0 ? static_cast<int32_t>(gguf_get_val_u32(b.gguf_ctx, idx)) : def;
    };
    const int64_t fam_idx = gguf_find_key(b.gguf_ctx, "balbal.family");
    if (fam_idx >= 0) b.hp.family = gguf_get_val_str(b.gguf_ctx, fam_idx);
    b.hp.d_model = get_u32("balbal.d_model", 512);
    b.hp.n_layers = get_u32("balbal.n_layers", 18);
    b.hp.n_heads = get_u32("balbal.n_heads", 8);
    b.hp.vocab_size = get_u32("balbal.vocab_size", 2048);
    b.hp.n_mels = get_u32("balbal.n_mels", 80);
    b.hp.refiner_width = get_u32("balbal.refiner_width", 256);
    b.hp.refiner_layers = get_u32("balbal.refiner_layers", 2);
    b.hp.refiner_heads = get_u32("balbal.refiner_heads", 4);
    b.hp.refiner_loops = get_u32("balbal.refiner_loops", 3);
    b.hp.pkm_heads = get_u32("balbal.pkm_heads", 8);
    b.hp.pkm_subkeys = get_u32("balbal.pkm_subkeys", 1000);
    b.hp.pkm_key_dim = get_u32("balbal.pkm_key_dim", 64);
    b.hp.pkm_value_dim = get_u32("balbal.pkm_value_dim", 192);
    b.hp.pkm_top_k = get_u32("balbal.pkm_top_k", 32);
    b.hp.pkm_context_frames = get_u32("balbal.pkm_context_frames", 3);

    const auto * basis = ggml_get_tensor(meta_ctx, "frontend.basis");
    const auto * fb = ggml_get_tensor(meta_ctx, "frontend.fb");
    if (b.hp.n_mels <= 0 || !basis || !fb ||
        basis->type != GGML_TYPE_F32 || basis->ne[0] != kFrontendFftSize ||
        ggml_nelements(basis) < kFrontendFftSize ||
        fb->type != GGML_TYPE_F32 || fb->ne[0] != kFrontendBins ||
        ggml_nelements(fb) != static_cast<int64_t>(b.hp.n_mels) * kFrontendBins) {
        ggml_free(meta_ctx);
        return false;
    }

    const int64_t tok_idx = gguf_find_key(b.gguf_ctx, "balbal.tokens");
    if (tok_idx >= 0) {
        const size_t n = gguf_get_arr_n(b.gguf_ctx, tok_idx);
        b.tokens.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            b.tokens.emplace_back(gguf_get_arr_str(b.gguf_ctx, tok_idx, i));
        }
    }

    b.cpu_backend = ggml_backend_cpu_init();
    if (!b.cpu_backend) return false;
    ggml_backend_cpu_set_n_threads(b.cpu_backend, b.threads);

#ifdef GGML_USE_VULKAN
    if (dev.use_gpu) {
        const int vk_idx = dev.vulkan_index >= 0 ? dev.vulkan_index : 0;
        b.backend = ggml_backend_vk_init(static_cast<size_t>(vk_idx));
        if (b.backend) {
            b.active_backend = std::string("Vulkan") + std::to_string(vk_idx) + " (GGML)";
        }
    }
#else
    (void)dev;
#endif
    if (!b.backend) {
        b.backend = b.cpu_backend;
        b.active_backend = "CPU (" + std::to_string(b.threads) + "T GGML)";
    }

    const size_t data_off = gguf_get_data_offset(b.gguf_ctx);
    const int64_t n_tensors = gguf_get_n_tensors(b.gguf_ctx);

    const bool has_mmap = b.pkm_mmap.open(path);
    if (has_mmap) b.pkm_mmap.advise_sequential();
    size_t pkm_off = 0, pkm_nb = 0;
    const size_t wmem = ggml_tensor_overhead() * static_cast<size_t>(n_tensors + 2);
    struct ggml_init_params wparams{wmem, nullptr, true};
    b.weight_ctx = ggml_init(wparams);
    if (!b.weight_ctx) {
        ggml_free(meta_ctx);
        return false;
    }

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(b.gguf_ctx, i);
        struct ggml_tensor * mt = ggml_get_tensor(meta_ctx, name);
        if (!mt) continue;
        const size_t nb = ggml_nbytes(mt);
        const size_t off = data_off + gguf_get_tensor_offset(b.gguf_ctx, i);
        if (has_mmap &&
            std::strcmp(name, "ctc_extra.acoustic_memory.values.weight") == 0 &&
            off + nb <= b.pkm_mmap.size()) {
            b.pkm_values_ptr = b.pkm_mmap.data() + off;
            b.pkm_values_type = mt->type;
            b.pkm_values_ne0 = mt->ne[0];
            b.pkm_values_ne1 = mt->ne[1];
            b.pkm_values_row_bytes = ggml_row_size(mt->type, mt->ne[0]);
            pkm_off = off;
            pkm_nb = nb;
            continue;
        }
        struct ggml_tensor * dt = ggml_dup_tensor(b.weight_ctx, mt);
        if (!dt) {
            ggml_free(meta_ctx);
            return false;
        }
        ggml_set_name(dt, name);
    }
    ggml_free(meta_ctx);
    meta_ctx = nullptr;

    b.weight_buf = ggml_backend_alloc_ctx_tensors(b.weight_ctx, b.backend);
    if (!b.weight_buf) return false;

    std::ifstream fin;
    if (!has_mmap) {
        fin.open(path, std::ios::binary);
        if (!fin) return false;
    }
    constexpr size_t kChunkBytes = 8 * 1024 * 1024;
    std::vector<uint8_t> tmp_buf;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(b.gguf_ctx, i);
        struct ggml_tensor * t = ggml_get_tensor(b.weight_ctx, name);
        if (!t) continue;
        const size_t nb = ggml_nbytes(t);
        const size_t off = data_off + gguf_get_tensor_offset(b.gguf_ctx, i);
        b.tensors[name] = t;

        if (has_mmap && off + nb <= b.pkm_mmap.size()) {
            const uint8_t * src_ptr = b.pkm_mmap.data() + off;
            if (std::strcmp(name, "ctc_extra.acoustic_memory.keys") == 0 && t->type == GGML_TYPE_F32) {
                tmp_buf.resize(nb);
                std::memcpy(tmp_buf.data(), src_ptr, nb);
                float * kp = reinterpret_cast<float *>(tmp_buf.data());
                const int64_t kd_len = t->ne[0];
                const int64_t n_vecs = ggml_nelements(t) / std::max<int64_t>(1, kd_len);
                for (int64_t v = 0; v < n_vecs; ++v) {
                    float * vec = kp + v * kd_len;
                    double ss = 0.0;
                    for (int64_t d = 0; d < kd_len; ++d) ss += static_cast<double>(vec[d]) * vec[d];
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss) + 1e-6f);
                    for (int64_t d = 0; d < kd_len; ++d) vec[d] *= inv;
                }
                ggml_backend_tensor_set(t, tmp_buf.data(), 0, nb);
            } else {
                ggml_backend_tensor_set(t, src_ptr, 0, nb);
                if (std::strcmp(name, "frontend.basis") == 0) {
                    b.basis_host.resize(nb / sizeof(float));
                    std::memcpy(b.basis_host.data(), src_ptr, nb);
                } else if (std::strcmp(name, "frontend.fb") == 0) {
                    b.fb_host.resize(nb / sizeof(float));
                    std::memcpy(b.fb_host.data(), src_ptr, nb);
                } else if (std::strcmp(name, "ctc_extra.acoustic_memory.inv_temp") == 0) {
                    b.inv_temp_host.resize(nb / sizeof(float));
                    std::memcpy(b.inv_temp_host.data(), src_ptr, nb);
                }
            }
            continue;
        }

        if (!fin.is_open()) {
            fin.open(path, std::ios::binary);
            if (!fin) return false;
        }
        if (nb > kChunkBytes &&
            std::strcmp(name, "frontend.basis") != 0 &&
            std::strcmp(name, "frontend.fb") != 0 &&
            std::strcmp(name, "ctc_extra.acoustic_memory.inv_temp") != 0 &&
            std::strcmp(name, "ctc_extra.acoustic_memory.keys") != 0) {
            tmp_buf.resize(kChunkBytes);
            fin.seekg(static_cast<std::streamoff>(off));
            size_t done = 0;
            while (done < nb) {
                const size_t take = std::min(kChunkBytes, nb - done);
                fin.read(reinterpret_cast<char *>(tmp_buf.data()), static_cast<std::streamsize>(take));
                if (!fin) return false;
                ggml_backend_tensor_set(t, tmp_buf.data(), done, take);
                done += take;
            }
            continue;
        }

        tmp_buf.resize(nb);
        fin.seekg(static_cast<std::streamoff>(off));
        fin.read(reinterpret_cast<char *>(tmp_buf.data()), static_cast<std::streamsize>(nb));
        if (!fin) return false;

        if (std::strcmp(name, "ctc_extra.acoustic_memory.keys") == 0 && t->type == GGML_TYPE_F32) {
            // Pre-normalize PKM keys once at load time (saves 3 GPU L2_NORM dispatches per utterance)
            float * kp = reinterpret_cast<float *>(tmp_buf.data());
            const int64_t kd_len = t->ne[0];
            const int64_t n_vecs = ggml_nelements(t) / std::max<int64_t>(1, kd_len);
            for (int64_t v = 0; v < n_vecs; ++v) {
                float * vec = kp + v * kd_len;
                double ss = 0.0;
                for (int64_t d = 0; d < kd_len; ++d) ss += static_cast<double>(vec[d]) * vec[d];
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss) + 1e-6f);
                for (int64_t d = 0; d < kd_len; ++d) vec[d] *= inv;
            }
        }
        ggml_backend_tensor_set(t, tmp_buf.data(), 0, nb);

        if (std::strcmp(name, "frontend.basis") == 0) {
            b.basis_host.resize(nb / sizeof(float));
            std::memcpy(b.basis_host.data(), tmp_buf.data(), nb);
        } else if (std::strcmp(name, "frontend.fb") == 0) {
            b.fb_host.resize(nb / sizeof(float));
            std::memcpy(b.fb_host.data(), tmp_buf.data(), nb);
        } else if (std::strcmp(name, "ctc_extra.acoustic_memory.inv_temp") == 0) {
            b.inv_temp_host.resize(nb / sizeof(float));
            std::memcpy(b.inv_temp_host.data(), tmp_buf.data(), nb);
        }
    }

    b.mel_bands.reserve(static_cast<size_t>(b.hp.n_mels));
    for (int32_t m = 0; m < b.hp.n_mels; ++m) {
        const float * row = b.fb_host.data() + static_cast<size_t>(m) * kFrontendBins;
        int32_t begin = 0;
        int32_t end = kFrontendBins;
        while (begin < end && row[begin] == 0.0f) ++begin;
        while (end > begin && row[end - 1] == 0.0f) --end;
        b.mel_bands.push_back({begin, end});
    }

    if (has_mmap) {
        if (b.pkm_values_ptr != nullptr && pkm_nb > 0) {
            b.pkm_mmap_off = pkm_off;
            b.pkm_mmap_len = pkm_nb;
            b.pkm_mmap.release_range(0, pkm_off);
            if (pkm_off + pkm_nb < b.pkm_mmap.size()) {
                b.pkm_mmap.release_range(pkm_off + pkm_nb, b.pkm_mmap.size() - (pkm_off + pkm_nb));
            }
            if (b.low_memory_idle) {
                b.pkm_mmap.release_range(pkm_off, pkm_nb);
            } else {
                b.pkm_mmap.advise_random(pkm_off, pkm_nb);
            }
        } else {
            b.pkm_mmap.close();
        }
    }

    std::vector<ggml_backend_t> backends;
    if (b.backend != b.cpu_backend) backends.push_back(b.backend);
    backends.push_back(b.cpu_backend);
    b.sched = ggml_backend_sched_new(backends.data(), nullptr, static_cast<int>(backends.size()), 8192, false, false);
    if (!b.sched) return false;

    build_sin_pos_emb(avf_balbal::kMaxPosCache, b.hp.d_model, b.sin_pos_cache);
    build_refiner_pos_emb(avf_balbal::kMaxPosCache, b.hp.refiner_width, b.ref_pos_cache);
    return true;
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

    const float * hann_win = b.basis_host.data(); // k=0 cosine row == Hann window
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
    bool * high_margin = nullptr) {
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

} // namespace

extern "C" {

avf_balbal_config_t avf_balbal_config_default(void) {
    avf_balbal_config_t cfg{};
    cfg.struct_size = sizeof(avf_balbal_config_t);
    cfg.model_path = nullptr;
    cfg.backend = AVF_BACKEND_AUTO;
    cfg.device_index = -1;
    cfg.threads = 0;
    cfg.temperature = 1.0f;
    cfg.blank_bias = 0.0f;
    cfg.itn = true;
    cfg.low_memory_idle = false;
    return cfg;
}

avf_status_t avf_balbal_create(const avf_balbal_config_t * config, avf_balbal_t ** out_balbal) {
    if (!config || !out_balbal || config->struct_size < sizeof(avf_balbal_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_balbal_config_t or out_balbal");
    }
    *out_balbal = nullptr;
    if (!config->model_path || !config->model_path[0]) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "model_path must not be empty");
    }
    if (!std::filesystem::exists(config->model_path)) {
        return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, std::string("Balbal GGUF not found: ") + config->model_path);
    }

    assistvoxflow::backend::ResolvedDevice dev;
    const avf_status_t st = assistvoxflow::backend::resolve_device(config->backend, config->device_index, dev);
    if (st != AVF_OK) return st;

    auto handle = std::make_unique<avf_balbal>();
    handle->temperature = config->temperature > 0.0f ? config->temperature : 1.0f;
    handle->blank_bias = config->blank_bias;
    handle->itn = config->itn;
    handle->low_memory_idle = config->low_memory_idle;
    const int32_t hw = static_cast<int32_t>(std::thread::hardware_concurrency());
    handle->threads = config->threads > 0 ? config->threads : std::min(8, std::max(1, hw));

    if (!load_balbal_gguf(*handle, config->model_path, dev)) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, std::string("Failed to load Balbal GGUF: ") + config->model_path);
    }

    *out_balbal = handle.release();
    return AVF_OK;
}

void avf_balbal_free(avf_balbal_t * balbal) {
    delete balbal;
}

const char * avf_balbal_active_backend(const avf_balbal_t * balbal) {
    return balbal ? balbal->active_backend.c_str() : "";
}

void avf_balbal_set_runtime_options(
    avf_balbal_t * balbal,
    float temperature,
    float blank_bias,
    int8_t itn,
    int8_t low_memory_idle) {
    if (!balbal) return;
    if (temperature >= 0.0f) {
        balbal->temperature = (temperature > 0.0f) ? temperature : 1.0f;
    }
    if (!std::isnan(blank_bias)) {
        balbal->blank_bias = blank_bias;
    }
    if (itn >= 0) {
        balbal->itn = (itn != 0);
    }
    if (low_memory_idle >= 0) {
        balbal->low_memory_idle = (low_memory_idle != 0);
        if (balbal->low_memory_idle && balbal->pkm_mmap.is_open() && balbal->pkm_mmap_len > 0) {
            balbal->pkm_mmap.release_range(balbal->pkm_mmap_off, balbal->pkm_mmap_len);
        }
    }
}

avf_status_t avf_balbal_transcribe_ex(
    avf_balbal_t * balbal,
    const float * samples_16k_f32,
    size_t n_samples,
    int32_t max_refiner_loops,
    avf_stt_result_t * out_result,
    bool adaptive_final) {
    if (!balbal || !out_result || (!samples_16k_f32 && n_samples > 0)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid Balbal handle, output or PCM");
    }
    std::memset(out_result, 0, sizeof(*out_result));
    if (!samples_16k_f32 || n_samples == 0) {
        out_result->text = dup_cstr("");
        std::snprintf(out_result->language, sizeof(out_result->language), "tr");
        return AVF_OK;
    }

    // Pad short clips to at least 4000 samples (0.25s)
    std::vector<float> padded_pcm;
    const float * pcm_ptr = samples_16k_f32;
    size_t pcm_len = n_samples;
    if (pcm_len < 4000) {
        padded_pcm.assign(4000, 0.0f);
        std::memcpy(padded_pcm.data(), samples_16k_f32, pcm_len * sizeof(float));
        pcm_ptr = padded_pcm.data();
        pcm_len = 4000;
    }

    std::vector<float> mel_data;
    int64_t mel_frames = 0;
    compute_balbal_mel(*balbal, pcm_ptr, pcm_len, mel_data, mel_frames);
    if (mel_frames <= 0) {
        out_result->text = dup_cstr("");
        std::snprintf(out_result->language, sizeof(out_result->language), "tr");
        return AVF_OK;
    }

    // Build GGML graph for pre_encode -> Conformer layers -> CTC head -> 3-pass Refiner + PKM
    const size_t meta_mem = 4 * 1024 * 1024;
    struct ggml_init_params cparams{meta_mem, nullptr, true};
    struct ggml_context * ctx = ggml_init(cparams);
    if (!ctx) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to allocate GGML graph context");
    }

    // Input mel: [n_mels, mel_frames, 1, 1] for conv_2d (W=n_mels, H=mel_frames, C=1, N=1)
    struct ggml_tensor * mel_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, balbal->hp.n_mels, mel_frames, 1, 1);
    ggml_set_name(mel_in, "mel_in");
    ggml_set_input(mel_in);

    // Subsampling stem (4x): conv.0 (3x3 s2 p1) -> ReLU -> conv.2 (dw 3x3 s2 p1) -> conv.3 (1x1) -> ReLU -> conv.5 (dw 3x3 s(2,1) p1) -> conv.6 (1x1) -> ReLU
    auto relu = [&](struct ggml_tensor * t) { return ggml_relu(ctx, t); };
    auto conv2d_bias = [&](struct ggml_tensor * inp, const std::string & pfx, int s0, int s1, int p0, int p1, bool dw) {
        struct ggml_tensor * w = balbal->get(pfx + ".weight");
        struct ggml_tensor * b = balbal->get(pfx + ".bias");
        struct ggml_tensor * y = dw
            ? ggml_conv_2d_dw_direct(ctx, w, inp, s0, s1, p0, p1, 1, 1)
            : ggml_conv_2d(ctx, w, inp, s0, s1, p0, p1, 1, 1);
        if (b) {
            struct ggml_tensor * br = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
            y = ggml_add(ctx, y, br);
        }
        return y;
    };

    struct ggml_tensor * h = relu(conv2d_bias(mel_in, "encoder.pre_encode.conv.0", 2, 2, 1, 1, false));
    if (balbal->get("encoder.pre_encode.conv.3.weight")) {
        // FastConformer dw_striding: conv.5 has stride (freq=2, time=1)
        h = conv2d_bias(h, "encoder.pre_encode.conv.2", 2, 2, 1, 1, true);
        h = relu(conv2d_bias(h, "encoder.pre_encode.conv.3", 1, 1, 0, 0, false));
        h = conv2d_bias(h, "encoder.pre_encode.conv.5", 2, 1, 1, 1, true);
        h = relu(conv2d_bias(h, "encoder.pre_encode.conv.6", 1, 1, 0, 0, false));
    } else {
        h = relu(conv2d_bias(h, "encoder.pre_encode.conv.2", 2, 2, 1, 1, false));
    }

    // h is [F_enc, T_enc, C_enc, 1]. Permute to [F_enc, C_enc, T_enc, 1] and reshape to [F_enc*C_enc, T_enc]
    const int64_t T_enc = h->ne[1];
    const int64_t feat_dim = h->ne[0] * h->ne[2];
    struct ggml_tensor * h_perm = ggml_cont(ctx, ggml_permute(ctx, h, 0, 2, 1, 3)); // [F_enc, C_enc, T_enc, 1]
    struct ggml_tensor * x = ggml_reshape_2d(ctx, h_perm, feat_dim, T_enc);
    x = linear_layer(ctx, x, balbal->get("encoder.pre_encode.out.weight"), balbal->get("encoder.pre_encode.out.bias"));
    // NeMo RelPositionalEncoding scales encoder input by sqrt(d_model)
    x = ggml_scale(ctx, x, std::sqrt(static_cast<float>(balbal->hp.d_model)));

    // Positional embedding input [d_model, 2*T_enc - 1]
    struct ggml_tensor * pos_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, balbal->hp.d_model, 2 * T_enc - 1);
    ggml_set_name(pos_in, "pos_in");
    ggml_set_input(pos_in);

    const int32_t d_model = balbal->hp.d_model;
    const int32_t n_heads = balbal->hp.n_heads;
    const int32_t d_head = d_model / n_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(d_head));

    for (int32_t l = 0; l < balbal->hp.n_layers; ++l) {
        const std::string pfx = "encoder.layers." + std::to_string(l) + ".";
        // 1. FFN1 (Macaron 0.5x)
        struct ggml_tensor * ff1 = layer_norm_layer(ctx, x, balbal->get(pfx + "norm_feed_forward1.weight"), balbal->get(pfx + "norm_feed_forward1.bias"));
        ff1 = ggml_silu(ctx, linear_layer(ctx, ff1, balbal->get(pfx + "feed_forward1.linear1.weight"), balbal->get(pfx + "feed_forward1.linear1.bias")));
        ff1 = linear_layer(ctx, ff1, balbal->get(pfx + "feed_forward1.linear2.weight"), balbal->get(pfx + "feed_forward1.linear2.bias"));
        x = ggml_add(ctx, x, ggml_scale(ctx, ff1, 0.5f));

        // 2. RelPosition Multi-Head Self-Attention
        struct ggml_tensor * xn = layer_norm_layer(ctx, x, balbal->get(pfx + "norm_self_att.weight"), balbal->get(pfx + "norm_self_att.bias"));
        struct ggml_tensor * q = linear_layer(ctx, xn, balbal->get(pfx + "self_attn.linear_q.weight"), balbal->get(pfx + "self_attn.linear_q.bias"));
        struct ggml_tensor * k = linear_layer(ctx, xn, balbal->get(pfx + "self_attn.linear_k.weight"), balbal->get(pfx + "self_attn.linear_k.bias"));
        struct ggml_tensor * v = linear_layer(ctx, xn, balbal->get(pfx + "self_attn.linear_v.weight"), balbal->get(pfx + "self_attn.linear_v.bias"));
        struct ggml_tensor * p = linear_layer(ctx, pos_in, balbal->get(pfx + "self_attn.linear_pos.weight"));

        struct ggml_tensor * q4 = ggml_reshape_3d(ctx, q, d_head, n_heads, T_enc);
        struct ggml_tensor * k4 = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, k, d_head, n_heads, T_enc), 0, 2, 1, 3)); // [d_head, T, H]
        struct ggml_tensor * v4 = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, v, d_head, n_heads, T_enc), 1, 2, 0, 3)); // [T, d_head, H]
        struct ggml_tensor * p4 = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, p, d_head, n_heads, 2 * T_enc - 1), 0, 2, 1, 3)); // [d_head, 2T-1, H]

        struct ggml_tensor * u_bias = ggml_reshape_3d(ctx, balbal->get(pfx + "self_attn.pos_bias_u"), d_head, n_heads, 1);
        struct ggml_tensor * v_bias = ggml_reshape_3d(ctx, balbal->get(pfx + "self_attn.pos_bias_v"), d_head, n_heads, 1);
        struct ggml_tensor * q_u = ggml_cont(ctx, ggml_permute(ctx, ggml_add(ctx, q4, u_bias), 0, 2, 1, 3)); // [d_head, T, H]
        struct ggml_tensor * q_v = ggml_cont(ctx, ggml_permute(ctx, ggml_add(ctx, q4, v_bias), 0, 2, 1, 3));

        struct ggml_tensor * ac = ggml_mul_mat(ctx, k4, q_u); // [T_k, T_q, H]
        struct ggml_tensor * bd = rel_shift_ggml(ctx, ggml_mul_mat(ctx, p4, q_v), T_enc);
        struct ggml_tensor * scores = ggml_soft_max(ctx, ggml_scale(ctx, ggml_add(ctx, ac, bd), attn_scale));
        struct ggml_tensor * ctx_v = ggml_mul_mat(ctx, v4, scores); // [d_head, T, H]
        struct ggml_tensor * attn_out = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, ctx_v, 0, 2, 1, 3)), d_model, T_enc);
        x = ggml_add(ctx, x, linear_layer(ctx, attn_out, balbal->get(pfx + "self_attn.linear_out.weight"), balbal->get(pfx + "self_attn.linear_out.bias")));

        // 3. Conformer Convolution Module: norm -> pw1 -> GLU -> dw_conv1d -> SiLU -> pw2
        struct ggml_tensor * xc = layer_norm_layer(ctx, x, balbal->get(pfx + "norm_conv.weight"), balbal->get(pfx + "norm_conv.bias"));
        struct ggml_tensor * pw1 = linear_layer(ctx, xc, balbal->get(pfx + "conv.pointwise_conv1.weight"), balbal->get(pfx + "conv.pointwise_conv1.bias"));
        struct ggml_tensor * glu_a = ggml_view_2d(ctx, pw1, d_model, T_enc, pw1->nb[1], 0);
        struct ggml_tensor * glu_b = ggml_view_2d(ctx, pw1, d_model, T_enc, pw1->nb[1], static_cast<size_t>(d_model) * sizeof(float));
        struct ggml_tensor * gated = ggml_mul(ctx, ggml_cont(ctx, glu_a), ggml_sigmoid(ctx, ggml_cont(ctx, glu_b)));
        // conv_1d_dw expects [L, C] (ne[0]=T_enc, ne[1]=d_model)
        struct ggml_tensor * gated_lt = ggml_cont(ctx, ggml_transpose(ctx, gated));
        struct ggml_tensor * dw_w = balbal->get(pfx + "conv.depthwise_conv.weight"); // [K, 1, C]
        const int32_t k_sz = static_cast<int32_t>(dw_w->ne[0]);
        struct ggml_tensor * dw_out = ggml_conv_1d_dw(ctx, dw_w, gated_lt, 1, k_sz / 2, 1);
        struct ggml_tensor * dw_b = balbal->get(pfx + "conv.depthwise_conv.bias");
        if (dw_b) dw_out = ggml_add(ctx, dw_out, ggml_reshape_2d(ctx, dw_b, 1, d_model));
        struct ggml_tensor * conv_act = ggml_silu(ctx, ggml_cont(ctx, ggml_transpose(ctx, dw_out)));
        x = ggml_add(ctx, x, linear_layer(ctx, conv_act, balbal->get(pfx + "conv.pointwise_conv2.weight"), balbal->get(pfx + "conv.pointwise_conv2.bias")));

        // 4. FFN2 (Macaron 0.5x) + norm_out
        struct ggml_tensor * ff2 = layer_norm_layer(ctx, x, balbal->get(pfx + "norm_feed_forward2.weight"), balbal->get(pfx + "norm_feed_forward2.bias"));
        ff2 = ggml_silu(ctx, linear_layer(ctx, ff2, balbal->get(pfx + "feed_forward2.linear1.weight"), balbal->get(pfx + "feed_forward2.linear1.bias")));
        ff2 = linear_layer(ctx, ff2, balbal->get(pfx + "feed_forward2.linear2.weight"), balbal->get(pfx + "feed_forward2.linear2.bias"));
        x = ggml_add(ctx, x, ggml_scale(ctx, ff2, 0.5f));
        x = layer_norm_layer(ctx, x, balbal->get(pfx + "norm_out.weight"), balbal->get(pfx + "norm_out.bias"));
    }

    // CTC Base Head -> [V+1, T_enc]
    struct ggml_tensor * base_logits = linear_layer(ctx, x, balbal->get("decoder.decoder_layers.0.weight"), balbal->get("decoder.decoder_layers.0.bias"));
    struct ggml_tensor * base_lp = ggml_log(ctx, ggml_soft_max(ctx, base_logits));

    // Refiner + 3-pass Loop + PKM (ctc_extra)
    const int32_t rw = balbal->hp.refiner_width;
    const int32_t rh = balbal->hp.refiner_heads;
    const int32_t rdh = rw / rh;
    const float r_scale = 1.0f / std::sqrt(static_cast<float>(rdh));

    struct ggml_tensor * ref_pos_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rw, T_enc);
    ggml_set_name(ref_pos_in, "ref_pos_in");
    ggml_set_input(ref_pos_in);

    // Graph 0: pre_encode -> Conformer layers -> base_lp & refiner memory
    struct ggml_tensor * mem_proj = layer_norm_layer(ctx, x, balbal->get("ctc_extra.memory.0.weight"), balbal->get("ctc_extra.memory.0.bias"));
    mem_proj = linear_layer(ctx, mem_proj, balbal->get("ctc_extra.memory.memory.1.weight"), balbal->get("ctc_extra.memory.1.bias"));
    mem_proj = layer_norm_layer(ctx, mem_proj, balbal->get("ctc_extra.memory.2.weight"), balbal->get("ctc_extra.memory.2.bias"));
    struct ggml_tensor * memory = ggml_add(ctx, mem_proj, ref_pos_in);

    ggml_set_name(base_lp, "base_lp");
    ggml_set_output(base_lp);
    ggml_set_name(memory, "ref_memory");
    ggml_set_output(memory);

    struct ggml_cgraph * gf0 = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(gf0, base_lp);
    ggml_build_forward_expand(gf0, memory);

    if (!ggml_backend_sched_alloc_graph(balbal->sched, gf0)) {
        ggml_free(ctx);
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to allocate Balbal encoder GGML graph");
    }

    ggml_backend_tensor_set(mel_in, mel_data.data(), 0, mel_data.size() * sizeof(float));
    if (pos_in->buffer) {
        if (T_enc <= avf_balbal::kMaxPosCache && !balbal->sin_pos_cache.empty()) {
            const size_t start_row = static_cast<size_t>(avf_balbal::kMaxPosCache - T_enc);
            const size_t n_floats = static_cast<size_t>((2 * T_enc - 1) * d_model);
            ggml_backend_tensor_set(pos_in, balbal->sin_pos_cache.data() + start_row * static_cast<size_t>(d_model), 0, n_floats * sizeof(float));
        } else {
            std::vector<float> pos_data;
            build_sin_pos_emb(T_enc, d_model, pos_data);
            ggml_backend_tensor_set(pos_in, pos_data.data(), 0, pos_data.size() * sizeof(float));
        }
    }
    if (ref_pos_in->buffer) {
        if (T_enc <= avf_balbal::kMaxPosCache && !balbal->ref_pos_cache.empty()) {
            const size_t n_floats = static_cast<size_t>(T_enc * rw);
            ggml_backend_tensor_set(ref_pos_in, balbal->ref_pos_cache.data(), 0, n_floats * sizeof(float));
        } else {
            std::vector<float> ref_pos_data;
            build_refiner_pos_emb(T_enc, rw, ref_pos_data);
            ggml_backend_tensor_set(ref_pos_in, ref_pos_data.data(), 0, ref_pos_data.size() * sizeof(float));
        }
    }

    if (ggml_backend_sched_graph_compute(balbal->sched, gf0) != GGML_STATUS_SUCCESS) {
        ggml_backend_sched_reset(balbal->sched);
        ggml_free(ctx);
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Balbal encoder GGML graph compute failed");
    }

    const int64_t V1 = balbal->hp.vocab_size + 1;
    std::vector<float> base_lp_host(static_cast<size_t>(V1 * T_enc));
    std::vector<float> memory_host(static_cast<size_t>(rw * T_enc));
    ggml_backend_tensor_get(base_lp, base_lp_host.data(), 0, base_lp_host.size() * sizeof(float));
    ggml_backend_tensor_get(memory, memory_host.data(), 0, memory_host.size() * sizeof(float));
    ggml_backend_sched_reset(balbal->sched);
    ggml_free(ctx);

    const int32_t effective_loops = (max_refiner_loops < 0)
        ? balbal->hp.refiner_loops
        : std::min(max_refiner_loops, balbal->hp.refiner_loops);

    std::vector<float> probs_host = base_lp_host;
    std::vector<float> state_host;
    if (effective_loops > 0) {
        state_host = memory_host;
    }

    const bool has_pkm = balbal->get("ctc_extra.acoustic_memory.query.weight") != nullptr;
    const bool use_mmap_pkm = has_pkm && balbal->pkm_values_ptr != nullptr &&
                              balbal->pkm_values_ne0 == balbal->hp.pkm_value_dim;
    const int32_t kh = balbal->hp.pkm_heads;
    const int32_t kd = balbal->hp.pkm_key_dim;
    const int32_t ks = balbal->hp.pkm_subkeys;
    const int32_t kk = balbal->hp.pkm_top_k;
    const int32_t vd = balbal->hp.pkm_value_dim;

    // Reusable scratch buffers across all refiner passes
    std::vector<float> recalled_host(effective_loops > 0 ? static_cast<size_t>(rw * T_enc) : 0);
    std::vector<float> sl_host((effective_loops > 0 && has_pkm) ? static_cast<size_t>(ks * T_enc * kh) : 0);
    std::vector<float> sr_host((effective_loops > 0 && has_pkm) ? static_cast<size_t>(ks * T_enc * kh) : 0);
    std::vector<int32_t> pkm_indices_host((effective_loops > 0 && has_pkm && !use_mmap_pkm) ? static_cast<size_t>(kk * T_enc * kh) : 0);
    std::vector<float> pkm_weights_host((effective_loops > 0 && has_pkm && !use_mmap_pkm) ? static_cast<size_t>(kk * T_enc * kh) : 0);
    std::vector<float> pkm_mem_host((effective_loops > 0 && use_mmap_pkm) ? static_cast<size_t>(vd * T_enc) : 0);
    std::string previous_text;
    std::string stable_text;

    for (int32_t pass = 0; pass < effective_loops; ++pass) {

        // Subgraph A: recalled + PKM query & top-k candidate selection
        {
            struct ggml_init_params pparams{1 * 1024 * 1024, nullptr, true};
            struct ggml_context * pctx = ggml_init(pparams);
            struct ggml_tensor * st_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, rw, T_enc);
            struct ggml_tensor * mem_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, rw, T_enc);
            struct ggml_tensor * pr_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, V1, T_enc);
            ggml_set_input(st_in);
            ggml_set_input(mem_in);
            ggml_set_input(pr_in);

            struct ggml_tensor * pred_ids = ggml_argmax(pctx, pr_in);
            struct ggml_tensor * predicted = ggml_get_rows(pctx, balbal->get("ctc_extra.embedding.weight"), pred_ids);
            struct ggml_tensor * recalled = layer_norm_layer(
                pctx,
                ggml_add(pctx, ggml_add(pctx, st_in, mem_in), predicted),
                balbal->get("ctc_extra.input_norm.weight"),
                balbal->get("ctc_extra.input_norm.bias"));
            ggml_set_output(recalled);

            struct ggml_tensor * s_l = nullptr, * s_r = nullptr;
            if (has_pkm) {
                struct ggml_tensor * d2 = ggml_pad_ext(pctx, recalled, 0, 0, 2, 0, 0, 0, 0, 0);
                d2 = ggml_cont(pctx, ggml_view_2d(pctx, d2, rw, T_enc, d2->nb[1], 0));
                struct ggml_tensor * d1 = ggml_pad_ext(pctx, recalled, 0, 0, 1, 0, 0, 0, 0, 0);
                d1 = ggml_cont(pctx, ggml_view_2d(pctx, d1, rw, T_enc, d1->nb[1], 0));
                struct ggml_tensor * ctx_cat = ggml_concat(pctx, ggml_concat(pctx, d2, d1, 0), recalled, 0);
                struct ggml_tensor * q_raw = linear_layer(pctx, ctx_cat, balbal->get("ctc_extra.acoustic_memory.query.weight"));
                const std::string qn = "ctc_extra.acoustic_memory.query_norm." + std::to_string(pass);
                struct ggml_tensor * q_norm = ggml_mul(
                    pctx,
                    ggml_sub(pctx, q_raw, balbal->get(qn + ".running_mean")),
                    balbal->get(qn + ".inv_std"));
                struct ggml_tensor * q_5d = ggml_l2_norm(pctx, ggml_reshape_4d(pctx, q_norm, kd, 2, kh, T_enc), 1e-6f);
                struct ggml_tensor * keys_n = balbal->get("ctc_extra.acoustic_memory.keys"); // pre-normalized at load

                struct ggml_tensor * q_l = ggml_cont(pctx, ggml_permute(pctx, ggml_view_3d(pctx, q_5d, kd, kh, T_enc, q_5d->nb[2], q_5d->nb[3], 0), 0, 2, 1, 3));
                struct ggml_tensor * q_r = ggml_cont(pctx, ggml_permute(pctx, ggml_view_3d(pctx, q_5d, kd, kh, T_enc, q_5d->nb[2], q_5d->nb[3], q_5d->nb[1]), 0, 2, 1, 3));
                struct ggml_tensor * k_l = ggml_cont(pctx, ggml_view_3d(pctx, keys_n, kd, ks, kh, keys_n->nb[1], keys_n->nb[3], 0));
                struct ggml_tensor * k_r = ggml_cont(pctx, ggml_view_3d(pctx, keys_n, kd, ks, kh, keys_n->nb[1], keys_n->nb[3], keys_n->nb[2]));

                s_l = ggml_mul_mat(pctx, k_l, q_l); // [ks, T_enc, kh]
                s_r = ggml_mul_mat(pctx, k_r, q_r); // [ks, T_enc, kh]
                ggml_set_output(s_l);
                ggml_set_output(s_r);
            }

            struct ggml_cgraph * gfa = ggml_new_graph_custom(pctx, 2048, false);
            ggml_build_forward_expand(gfa, recalled);
            if (has_pkm) {
                ggml_build_forward_expand(gfa, s_l);
                ggml_build_forward_expand(gfa, s_r);
            }

            if (!ggml_backend_sched_alloc_graph(balbal->sched, gfa)) {
                ggml_free(pctx);
                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to alloc Balbal refiner subgraph A");
            }
            ggml_backend_tensor_set(st_in, state_host.data(), 0, state_host.size() * sizeof(float));
            ggml_backend_tensor_set(mem_in, memory_host.data(), 0, memory_host.size() * sizeof(float));
            ggml_backend_tensor_set(pr_in, probs_host.data(), 0, probs_host.size() * sizeof(float));
            if (ggml_backend_sched_graph_compute(balbal->sched, gfa) != GGML_STATUS_SUCCESS) {
                ggml_backend_sched_reset(balbal->sched);
                ggml_free(pctx);
                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Balbal refiner subgraph A compute failed");
            }
            ggml_backend_tensor_get(recalled, recalled_host.data(), 0, recalled_host.size() * sizeof(float));
            if (has_pkm) {
                const size_t n_scores = sl_host.size();
                ggml_backend_tensor_get(s_l, sl_host.data(), 0, n_scores * sizeof(float));
                ggml_backend_tensor_get(s_r, sr_host.data(), 0, n_scores * sizeof(float));

                if (use_mmap_pkm) {
                    std::fill(pkm_mem_host.begin(), pkm_mem_host.end(), 0.0f);
                }

                struct HeapNode {
                    float sum;
                    int32_t il;
                    int32_t ir;
                    bool operator<(const HeapNode & o) const { return sum < o.sum; }
                };
                const struct ggml_type_traits * pkm_tt = use_mmap_pkm
                    ? ggml_get_type_traits(balbal->pkm_values_type)
                    : nullptr;
                const int32_t k_lim = std::min(kk, ks);

                auto process_frames = [&](int64_t t_begin, int64_t t_end) {
                    std::vector<std::pair<float, int32_t>> l_top(ks), r_top(ks);
                    std::vector<HeapNode> heap;
                    heap.reserve(static_cast<size_t>(k_lim * 2));
                    std::vector<int32_t> top_idx(k_lim);
                    std::vector<float> top_w(k_lim);
                    std::vector<float> row_f32(use_mmap_pkm ? static_cast<size_t>(vd) : 0);

                    for (int64_t t = t_begin; t < t_end; ++t) {
                        float * mem_dst = use_mmap_pkm ? (pkm_mem_host.data() + static_cast<size_t>(t * vd)) : nullptr;
                        for (int32_t h = 0; h < kh; ++h) {
                            const float inv_t = h < static_cast<int32_t>(balbal->inv_temp_host.size())
                                ? balbal->inv_temp_host[h]
                                : 10.0f;
                            const float * sl_row = sl_host.data() + static_cast<size_t>((h * T_enc + t) * ks);
                            const float * sr_row = sr_host.data() + static_cast<size_t>((h * T_enc + t) * ks);
                            for (int32_t i = 0; i < ks; ++i) {
                                l_top[i] = {sl_row[i], i};
                                r_top[i] = {sr_row[i], i};
                            }
                            std::partial_sort(l_top.begin(), l_top.begin() + k_lim, l_top.end(),
                                [](const auto & a, const auto & b) { return a.first > b.first; });
                            std::partial_sort(r_top.begin(), r_top.begin() + k_lim, r_top.end(),
                                [](const auto & a, const auto & b) { return a.first > b.first; });

                            heap.clear();
                            for (int32_t il = 0; il < k_lim; ++il) {
                                heap.push_back({l_top[il].first + r_top[0].first, il, 0});
                            }
                            std::make_heap(heap.begin(), heap.end());

                            float max_s = -std::numeric_limits<float>::infinity();
                            for (int32_t k = 0; k < k_lim && !heap.empty(); ++k) {
                                std::pop_heap(heap.begin(), heap.end());
                                const HeapNode best = heap.back();
                                heap.pop_back();
                                top_idx[k] = l_top[best.il].second * ks + r_top[best.ir].second;
                                const float sc = best.sum * inv_t;
                                top_w[k] = sc;
                                if (sc > max_s) max_s = sc;
                                if (best.ir + 1 < k_lim) {
                                    heap.push_back({l_top[best.il].first + r_top[best.ir + 1].first, best.il, best.ir + 1});
                                    std::push_heap(heap.begin(), heap.end());
                                }
                            }

                            float sum_e = 0.0f;
                            for (int32_t k = 0; k < k_lim; ++k) {
                                top_w[k] = std::exp(top_w[k] - max_s);
                                sum_e += top_w[k];
                            }
                            const float inv_sum = sum_e > 0.0f ? 1.0f / sum_e : 0.0f;
                            for (int32_t k = 0; k < k_lim; ++k) {
                                top_w[k] *= inv_sum;
                            }

                            if (use_mmap_pkm) {
                                for (int32_t k = 0; k < k_lim; ++k) {
                                    const int32_t row_id = top_idx[k];
                                    const float w_k = top_w[k];
                                    if (row_id < 0 || row_id >= balbal->pkm_values_ne1 || w_k == 0.0f) continue;
                                    const uint8_t * row_ptr = balbal->pkm_values_ptr +
                                        static_cast<size_t>(row_id) * balbal->pkm_values_row_bytes;
                                    if (balbal->pkm_values_type == GGML_TYPE_F32) {
                                        const float * fptr = reinterpret_cast<const float *>(row_ptr);
                                        for (int32_t d = 0; d < vd; ++d) mem_dst[d] += w_k * fptr[d];
                                    } else if (pkm_tt && pkm_tt->to_float) {
                                        pkm_tt->to_float(row_ptr, row_f32.data(), vd);
                                        for (int32_t d = 0; d < vd; ++d) mem_dst[d] += w_k * row_f32[d];
                                    }
                                }
                            } else {
                                const size_t base = static_cast<size_t>((t * kh + h) * kk);
                                for (int32_t k = 0; k < k_lim; ++k) {
                                    pkm_indices_host[base + k] = top_idx[k];
                                    pkm_weights_host[base + k] = top_w[k];
                                }
                            }
                        }
                    }
                };

                const int32_t n_workers = (T_enc >= 16 && balbal->threads > 1)
                    ? std::min<int32_t>(balbal->threads, static_cast<int32_t>(T_enc))
                    : 1;
                if (n_workers <= 1) {
                    process_frames(0, T_enc);
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve(n_workers);
                    for (int32_t w = 0; w < n_workers; ++w) {
                        const int64_t t0 = (static_cast<int64_t>(w) * T_enc) / n_workers;
                        const int64_t t1 = (static_cast<int64_t>(w + 1) * T_enc) / n_workers;
                        if (t0 < t1) pool.emplace_back(process_frames, t0, t1);
                    }
                    for (auto & th : pool) th.join();
                }
            }
            ggml_backend_sched_reset(balbal->sched);
            ggml_free(pctx);
        }

        // Subgraph B: PKM value gather + 2-layer Transformer Decoder + state/probs update
        {
            struct ggml_init_params pparams{1 * 1024 * 1024, nullptr, true};
            struct ggml_context * pctx = ggml_init(pparams);
            struct ggml_tensor * rec_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, rw, T_enc);
            struct ggml_tensor * mem_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, rw, T_enc);
            struct ggml_tensor * st_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, rw, T_enc);
            struct ggml_tensor * blp_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, V1, T_enc);
            ggml_set_input(rec_in);
            ggml_set_input(mem_in);
            ggml_set_input(st_in);
            ggml_set_input(blp_in);

            struct ggml_tensor * dec = rec_in;
            struct ggml_tensor * pkm_idx_in = nullptr;
            struct ggml_tensor * pkm_w_in = nullptr;
            struct ggml_tensor * pkm_mem_in = nullptr;
            if (has_pkm) {
                struct ggml_tensor * pkm_mem = nullptr;
                if (use_mmap_pkm) {
                    pkm_mem_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, vd, T_enc);
                    ggml_set_input(pkm_mem_in);
                    pkm_mem = pkm_mem_in;
                } else {
                    pkm_idx_in = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, static_cast<int64_t>(kk * kh) * T_enc);
                    pkm_w_in = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, kk * kh, 1, T_enc);
                    ggml_set_input(pkm_idx_in);
                    ggml_set_input(pkm_w_in);

                    struct ggml_tensor * fetched = ggml_get_rows(pctx, balbal->get("ctc_extra.acoustic_memory.values.weight"), pkm_idx_in);
                    struct ggml_tensor * fetched_3d = ggml_reshape_3d(pctx, fetched, vd, kk * kh, T_enc);
                    struct ggml_tensor * fetched_t = ggml_cont(pctx, ggml_transpose(pctx, fetched_3d)); // [kk*kh, vd, T_enc]
                    pkm_mem = ggml_reshape_2d(pctx, ggml_mul_mat(pctx, fetched_t, pkm_w_in), vd, T_enc);
                }

                struct ggml_tensor * pkm_key = ggml_norm(pctx, linear_layer(pctx, pkm_mem, balbal->get("ctc_extra.acoustic_memory.key.weight")), 1e-5f);
                struct ggml_tensor * hid_n = ggml_norm(pctx, rec_in, 1e-5f);
                struct ggml_tensor * dot = ggml_sum_rows(pctx, ggml_mul(pctx, hid_n, pkm_key)); // [1, T_enc]
                struct ggml_tensor * gate = ggml_sigmoid(pctx, ggml_add(pctx, ggml_scale(pctx, dot, 1.0f / std::sqrt(static_cast<float>(rw))), balbal->get("ctc_extra.acoustic_memory.gate_bias")));
                struct ggml_tensor * pkm_val = ggml_mul(pctx, linear_layer(pctx, pkm_mem, balbal->get("ctc_extra.acoustic_memory.value.weight")), gate);
                struct ggml_tensor * ms = balbal->get("ctc_extra.memory_strength");
                if (ms) pkm_val = ggml_mul(pctx, pkm_val, ms);
                dec = ggml_add(pctx, rec_in, pkm_val);
            }

            for (int32_t bl = 0; bl < balbal->hp.refiner_layers; ++bl) {
                const std::string bp = "ctc_extra.block.layers." + std::to_string(bl) + ".";
                auto run_mha = [&](struct ggml_tensor * q_in, struct ggml_tensor * kv_in, const std::string & mp) {
                    struct ggml_tensor * mq = linear_layer(pctx, q_in, balbal->get(mp + "q_proj.weight"), balbal->get(mp + "q_proj.bias"));
                    struct ggml_tensor * mk = linear_layer(pctx, kv_in, balbal->get(mp + "k_proj.weight"), balbal->get(mp + "k_proj.bias"));
                    struct ggml_tensor * mv = linear_layer(pctx, kv_in, balbal->get(mp + "v_proj.weight"), balbal->get(mp + "v_proj.bias"));
                    struct ggml_tensor * qh = ggml_cont(pctx, ggml_permute(pctx, ggml_reshape_3d(pctx, mq, rdh, rh, T_enc), 0, 2, 1, 3));
                    struct ggml_tensor * kh_t = ggml_cont(pctx, ggml_permute(pctx, ggml_reshape_3d(pctx, mk, rdh, rh, T_enc), 0, 2, 1, 3));
                    struct ggml_tensor * vh = ggml_cont(pctx, ggml_permute(pctx, ggml_reshape_3d(pctx, mv, rdh, rh, T_enc), 1, 2, 0, 3));
                    struct ggml_tensor * att = ggml_soft_max(pctx, ggml_scale(pctx, ggml_mul_mat(pctx, kh_t, qh), r_scale));
                    struct ggml_tensor * cv = ggml_mul_mat(pctx, vh, att);
                    struct ggml_tensor * flat = ggml_reshape_2d(pctx, ggml_cont(pctx, ggml_permute(pctx, cv, 0, 2, 1, 3)), rw, T_enc);
                    return linear_layer(pctx, flat, balbal->get(mp + "out_proj.weight"), balbal->get(mp + "mha.out_proj.bias"));
                };
                // Pre-norm (PyTorch TransformerDecoderLayer norm_first=True)
                struct ggml_tensor * n1 = layer_norm_layer(pctx, dec, balbal->get(bp + "norm1.weight"), balbal->get(bp + "norm1.bias"));
                dec = ggml_add(pctx, dec, run_mha(n1, n1, bp + "self_attn."));
                struct ggml_tensor * n2 = layer_norm_layer(pctx, dec, balbal->get(bp + "norm2.weight"), balbal->get(bp + "norm2.bias"));
                dec = ggml_add(pctx, dec, run_mha(n2, mem_in, bp + "multihead_attn."));
                struct ggml_tensor * n3 = layer_norm_layer(pctx, dec, balbal->get(bp + "norm3.weight"), balbal->get(bp + "norm3.bias"));
                struct ggml_tensor * ff = ggml_gelu(pctx, linear_layer(pctx, n3, balbal->get(bp + "linear1.weight"), balbal->get(bp + "linear1.bias")));
                ff = linear_layer(pctx, ff, balbal->get(bp + "linear2.weight"), balbal->get(bp + "linear2.bias"));
                dec = ggml_add(pctx, dec, ff);
            }
            struct ggml_tensor * proposal = layer_norm_layer(pctx, dec, balbal->get("ctc_extra.block.norm.weight"), balbal->get("ctc_extra.block.norm.bias"));
            struct ggml_tensor * mix = ggml_sigmoid(pctx, balbal->get("ctc_extra.mix_logit"));
            struct ggml_tensor * delta_state = ggml_mul(pctx, ggml_sub(pctx, proposal, st_in), mix);
            struct ggml_tensor * new_state = layer_norm_layer(pctx, ggml_add(pctx, st_in, delta_state), balbal->get("ctc_extra.state_norm.weight"), balbal->get("ctc_extra.state_norm.bias"));
            struct ggml_tensor * delta_lp = linear_layer(pctx, new_state, balbal->get("ctc_extra.output.weight"), balbal->get("ctc_extra.output.bias"));
            struct ggml_tensor * new_probs = ggml_log(pctx, ggml_soft_max(pctx, ggml_add(pctx, blp_in, delta_lp)));
            ggml_set_output(new_state);
            ggml_set_output(new_probs);

            struct ggml_cgraph * gfb = ggml_new_graph_custom(pctx, 2048, false);
            ggml_build_forward_expand(gfb, new_state);
            ggml_build_forward_expand(gfb, new_probs);
            if (!ggml_backend_sched_alloc_graph(balbal->sched, gfb)) {
                ggml_free(pctx);
                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to alloc Balbal refiner subgraph B");
            }
            ggml_backend_tensor_set(rec_in, recalled_host.data(), 0, recalled_host.size() * sizeof(float));
            ggml_backend_tensor_set(mem_in, memory_host.data(), 0, memory_host.size() * sizeof(float));
            ggml_backend_tensor_set(st_in, state_host.data(), 0, state_host.size() * sizeof(float));
            ggml_backend_tensor_set(blp_in, base_lp_host.data(), 0, base_lp_host.size() * sizeof(float));
            if (has_pkm) {
                if (use_mmap_pkm) {
                    ggml_backend_tensor_set(pkm_mem_in, pkm_mem_host.data(), 0, pkm_mem_host.size() * sizeof(float));
                } else {
                    ggml_backend_tensor_set(pkm_idx_in, pkm_indices_host.data(), 0, pkm_indices_host.size() * sizeof(int32_t));
                    ggml_backend_tensor_set(pkm_w_in, pkm_weights_host.data(), 0, pkm_weights_host.size() * sizeof(float));
                }
            }
            if (ggml_backend_sched_graph_compute(balbal->sched, gfb) != GGML_STATUS_SUCCESS) {
                ggml_backend_sched_reset(balbal->sched);
                ggml_free(pctx);
                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Balbal refiner subgraph B compute failed");
            }
            ggml_backend_tensor_get(new_state, state_host.data(), 0, state_host.size() * sizeof(float));
            ggml_backend_tensor_get(new_probs, probs_host.data(), 0, probs_host.size() * sizeof(float));
            ggml_backend_sched_reset(balbal->sched);
            ggml_free(pctx);
        }
        if (adaptive_final && effective_loops >= 3 &&
            (pass == effective_loops - 3 || pass == effective_loops - 2)) {
            bool high_margin = false;
            auto candidate = decode_ctc_greedy(*balbal, probs_host.data(), T_enc, &high_margin);
            if (high_margin && candidate == previous_text) {
                stable_text = std::move(candidate);
                break;
            }
            if (high_margin) previous_text = std::move(candidate);
        }
    }

    std::string text = stable_text.empty() ? decode_ctc_greedy(*balbal, probs_host.data(), T_enc)
                                           : std::move(stable_text);
    if (balbal->itn) {
        text = apply_turkish_itn(text);
    }
    out_result->text = dup_cstr(text);
    std::snprintf(out_result->language, sizeof(out_result->language), "tr");
    if (balbal->low_memory_idle && balbal->pkm_mmap.is_open() && balbal->pkm_mmap_len > 0) {
        balbal->pkm_mmap.release_range(balbal->pkm_mmap_off, balbal->pkm_mmap_len);
    }
    return AVF_OK;
}

avf_status_t avf_balbal_transcribe(
    avf_balbal_t * balbal,
    const float * samples_16k_f32,
    size_t n_samples,
    avf_stt_result_t * out_result) {
    return avf_balbal_transcribe_ex(balbal, samples_16k_f32, n_samples, -1, out_result);
}

} // extern "C"
