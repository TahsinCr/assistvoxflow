#include "models/balbal/balbal_internal.hpp"
#include "core/error.hpp"
#include "core/pcm_validation.hpp"
#include "models/balbal/mel_stream_cache.hpp"
#include "models/stt_window.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <exception>
#include <mutex>
#include <limits>
#include <string>
#include <thread>
#include <vector>

using namespace assistvoxflow::balbal::detail;

namespace {

class GraphRun {
public:
    GraphRun(ggml_backend_sched_t scheduler, ggml_init_params params)
        : ctx(ggml_init(params), ggml_free), scheduler_(scheduler) {}

    ~GraphRun() { reset(); }

    void reset() {
        if (!ctx) return;
        ggml_backend_sched_reset(scheduler_);
        ctx.reset();
    }

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx;
private:
    ggml_backend_sched_t scheduler_;
};

char * dup_cstr(const std::string & s) {
    char * p = static_cast<char *>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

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

} // namespace

extern "C" {

avf_status_t avf_balbal_create(const avf_balbal_config_t * config, avf_balbal_t ** out_balbal) {
    if (!config || !out_balbal || config->struct_size < sizeof(avf_balbal_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_balbal_config_t or out_balbal");
    }
    *out_balbal = nullptr;
    if (!std::isfinite(config->temperature) || !std::isfinite(config->blank_bias)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Balbal temperature and blank bias must be finite");
    }
    if (!config->model_path || !config->model_path[0]) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "model_path must not be empty");
    }
    try {
        if (!std::filesystem::exists(config->model_path)) {
            return assistvoxflow::core::fail(AVF_ERR_NOT_FOUND, std::string("Balbal GGUF not found: ") + config->model_path);
        }

        assistvoxflow::backend::ResolvedDevice dev;
        avf_status_t st = assistvoxflow::backend::resolve_device(config->backend, config->device_index, dev, /*cpu_or_vulkan_only=*/true);
        if (st != AVF_OK) return st;
        st = assistvoxflow::backend::enforce_vram_budget(
            config->backend, config->device_index, config->model_path, config->max_vram_mb, dev, /*cpu_or_vulkan_only=*/true);
        if (st != AVF_OK) return st;
        const bool explicit_device = config->backend != AVF_BACKEND_AUTO || config->device_index >= 0;

        auto handle = std::make_unique<avf_balbal>();
        handle->temperature = config->temperature > 0.0f ? config->temperature : 1.0f;
        handle->blank_bias = config->blank_bias;
        handle->itn = config->itn;
        handle->low_memory_idle = config->low_memory_idle;
        handle->turkish_prefix_search = config->turkish_prefix_search;
        const int32_t hw = static_cast<int32_t>(std::thread::hardware_concurrency());
        handle->threads = assistvoxflow::backend::clamp_threads(
            config->threads, config->max_threads, std::min(8, std::max(1, hw)));

        const auto load_mode = explicit_device && dev.use_gpu ? AVF_BACKEND_GPU : config->backend;
        if (!load_balbal_gguf(*handle, config->model_path, dev, load_mode)) {
            const char * reason = assistvoxflow::core::get_last_error();
            return assistvoxflow::core::fail(
                AVF_ERR_LOAD_FAILED,
                (reason && reason[0])
                    ? std::string(reason)
                    : (std::string("Failed to load Balbal GGUF: ") + config->model_path));
        }

        *out_balbal = handle.release();
        assistvoxflow::core::clear_last_error();
        return AVF_OK;
    } catch (const std::bad_alloc &) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Out of memory initializing Balbal");
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, e.what());
    } catch (...) {
        return assistvoxflow::core::fail(AVF_ERR_LOAD_FAILED, "Unknown exception initializing Balbal");
    }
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
    if (std::isfinite(temperature) && temperature >= 0.0f) {
        balbal->temperature = (temperature > 0.0f) ? temperature : 1.0f;
    }
    if (std::isfinite(blank_bias)) {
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
    bool adaptive_final,
    const char * language,
    assistvoxflow::balbal::MelStreamCache * mel_cache) {
    if (!balbal || !out_result || (!samples_16k_f32 && n_samples > 0)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid Balbal handle, output or PCM");
    }
    // The stream validates blocks before appending them to its PCM window.
    if (!mel_cache && !assistvoxflow::core::valid_speech_pcm(samples_16k_f32, n_samples)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Balbal PCM input must be finite and within [-16, 16]");
    }
    try {
    if (n_samples > assistvoxflow::stt::balbal_max_single_pass_samples) {
        // Automatically split long audio on lowest-RMS silence boundaries inside [45s..55s].
        std::memset(out_result, 0, sizeof(*out_result));
        constexpr size_t kTargetSamples = 16000u * 55u;
        constexpr size_t kSearchBack = 16000u * 10u;
        constexpr size_t kFrame = 640u; // 40 ms at 16 kHz
        constexpr float kSilenceRmsSq = 0.0004f;
        std::string combined;
        std::string detected_lang;
        size_t pos = 0;
        while (pos < n_samples) {
            const size_t rem = n_samples - pos;
            size_t end = n_samples;
            if (rem > assistvoxflow::stt::balbal_max_single_pass_samples) {
                const size_t hi = pos + kTargetSamples;
                const size_t lo = (hi > pos + kSearchBack) ? (hi - kSearchBack) : pos;
                size_t best_split = hi;
                float best_energy = std::numeric_limits<float>::infinity();
                for (size_t off = hi; off >= lo + kFrame; off -= kFrame) {
                    float sum_sq = 0.0f;
                    const size_t base = off - kFrame;
                    for (size_t j = 0; j < kFrame; ++j) {
                        const float s = samples_16k_f32[base + j];
                        sum_sq += s * s;
                    }
                    const float rms_sq = sum_sq / static_cast<float>(kFrame);
                    if (rms_sq < best_energy) {
                        best_energy = rms_sq;
                        best_split = base + kFrame / 2;
                        if (rms_sq <= kSilenceRmsSq) {
                            break;
                        }
                    }
                }
                end = (best_split > pos) ? best_split : hi;
            }
            avf_stt_result_t part{};
            const avf_status_t st = avf_balbal_transcribe_ex(
                balbal,
                samples_16k_f32 + pos,
                end - pos,
                max_refiner_loops,
                &part,
                adaptive_final,
                language,
                nullptr);
            if (st != AVF_OK) {
                avf_stt_result_free(&part);
                return st;
            }
            bool had_text = false;
            if (part.text && part.text[0] != '\0') {
                std::string_view piece(part.text);
                while (!piece.empty() && std::isspace(static_cast<unsigned char>(piece.front()))) piece.remove_prefix(1);
                while (!piece.empty() && std::isspace(static_cast<unsigned char>(piece.back()))) piece.remove_suffix(1);
                if (!piece.empty()) {
                    if (!combined.empty()) combined.push_back(' ');
                    combined.append(piece.data(), piece.size());
                    had_text = true;
                }
            }
            if (had_text && detected_lang.empty() && part.language[0] != '\0') {
                detected_lang = part.language;
            }
            avf_stt_result_free(&part);
            pos = end;
        }
        out_result->text = dup_cstr(combined);
        if (!out_result->text) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Out of memory allocating transcript string");
        }
        std::snprintf(out_result->language, sizeof(out_result->language), "%s",
                      detected_lang.empty() ? balbal_output_language(language ? language : "", combined) : detected_lang.c_str());
        return AVF_OK;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    const std::string_view requested_language = language ? language : "";
    auto set_empty_ok = [&]() -> avf_status_t {
        out_result->text = dup_cstr("");
        if (!out_result->text) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Out of memory allocating transcript string");
        }
        std::snprintf(out_result->language, sizeof(out_result->language), "%s",
                      balbal_output_language(requested_language, {}));
        return AVF_OK;
    };
    if (!samples_16k_f32 || n_samples == 0) {
        return set_empty_ok();
    }

    // Digital silence is safe to shorten; keep context around the speech edges.
    static constexpr float silence_floor = 1.0e-7f;
    constexpr size_t silence_context = 2560; // 160 ms at 16 kHz
    constexpr size_t min_trim = 1600;
    const auto is_silent = [](float sample) { return std::abs(sample) <= silence_floor; };
    size_t first = 0;
    while (first < n_samples && is_silent(samples_16k_f32[first])) ++first;
    if (first == n_samples) {
        return set_empty_ok();
    }
    size_t end = n_samples;
    while (end > first + 1 && is_silent(samples_16k_f32[end - 1])) --end;
    const size_t trim_left = first > silence_context + min_trim ? first - silence_context : 0;
    const size_t trailing = n_samples - end;
    const size_t trim_right = trailing > silence_context + min_trim ? trailing - silence_context : 0;
    samples_16k_f32 += trim_left;
    n_samples -= trim_left + trim_right;

    // Pad short clips to at least 4000 samples (0.25s)
    std::vector<float> padded_pcm;
    const float * pcm_ptr = samples_16k_f32;
    size_t pcm_len = n_samples;
    if (pcm_len < 4000) {
        padded_pcm.assign(4000, 0.0f);
        std::memcpy(padded_pcm.data(), samples_16k_f32, pcm_len * sizeof(float));
        pcm_ptr = padded_pcm.data();
        pcm_len = 4000;
        mel_cache = nullptr;
    }
    if (mel_cache && mel_cache->input_offset != trim_left) {
        mel_cache->reset();
        mel_cache->input_offset = trim_left;
    }

    std::vector<float> mel_data;
    int64_t mel_frames = 0;
    compute_balbal_mel(*balbal, pcm_ptr, pcm_len, mel_data, mel_frames, mel_cache);
    if (mel_frames <= 0) {
        return set_empty_ok();
    }

    // Build GGML graph for pre_encode -> Conformer layers -> CTC head -> 3-pass Refiner + PKM
    const size_t meta_mem = 4 * 1024 * 1024;
    struct ggml_init_params cparams{meta_mem, nullptr, true};
    GraphRun encoder(balbal->sched, cparams);
    struct ggml_context * ctx = encoder.ctx.get();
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

    const int32_t effective_loops = max_refiner_loops < 0
        ? balbal->hp.refiner_loops
        : std::min(max_refiner_loops, balbal->hp.refiner_loops);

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
    struct ggml_tensor * base_ids = nullptr;
    if (effective_loops > 0) {
        base_ids = ggml_argmax(ctx, base_lp);
        ggml_set_output(base_ids);
        ggml_build_forward_expand(gf0, base_ids);
        ggml_build_forward_expand(gf0, memory);
    }

    if (!ggml_backend_sched_alloc_graph(balbal->sched, gf0)) {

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
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Balbal encoder GGML graph compute failed");
    }

    const int64_t V1 = balbal->hp.vocab_size + 1;
    std::vector<float> base_lp_host(static_cast<size_t>(V1 * T_enc));
    ggml_backend_tensor_get(base_lp, base_lp_host.data(), 0, base_lp_host.size() * sizeof(float));
    std::vector<float> memory_host;
    std::vector<int32_t> prediction_ids;
    if (effective_loops > 0) {
        memory_host.resize(static_cast<size_t>(rw * T_enc));
        ggml_backend_tensor_get(memory, memory_host.data(), 0, memory_host.size() * sizeof(float));
        prediction_ids.resize(static_cast<size_t>(T_enc));
        ggml_backend_tensor_get(base_ids, prediction_ids.data(), 0, prediction_ids.size() * sizeof(int32_t));
    }
    encoder.reset();

    std::vector<float> probs_host;
    std::vector<float> state_host(memory_host.size());

    const bool has_pkm = balbal->get("ctc_extra.acoustic_memory.query.weight") != nullptr;
    const bool use_mmap_pkm = has_pkm && balbal->pkm_values_ptr != nullptr &&
                              balbal->pkm_values_ne0 == balbal->hp.pkm_value_dim;
    const int32_t kh = balbal->hp.pkm_heads;
    const int32_t kd = balbal->hp.pkm_key_dim;
    const int32_t ks = balbal->hp.pkm_subkeys;
    const int32_t kk = balbal->hp.pkm_top_k;
    const int32_t vd = balbal->hp.pkm_value_dim;
    const int64_t pkm_slots = static_cast<int64_t>(kk) * kh;
    const bool need_pkm_inputs = effective_loops > 0 && has_pkm && !use_mmap_pkm;
    constexpr size_t max_pkm_entries = std::numeric_limits<size_t>::max() / sizeof(float);
    if (need_pkm_inputs && (kk <= 0 || kh <= 0 || T_enc <= 0 ||
        static_cast<uint64_t>(pkm_slots) > max_pkm_entries / static_cast<uint64_t>(T_enc))) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Balbal acoustic-memory dimensions are invalid");
    }

    // Reusable scratch buffers across all refiner passes
    std::vector<float> recalled_host(effective_loops > 0 ? static_cast<size_t>(rw * T_enc) : 0);
    std::vector<float> sl_host;
    std::vector<float> sr_host;
    const int64_t pkm_entries = need_pkm_inputs ? pkm_slots * T_enc : 0;
    std::vector<int32_t> pkm_indices_host(pkm_entries);
    std::vector<float> pkm_weights_host(pkm_entries);
    std::vector<float> pkm_mem_host((effective_loops > 0 && use_mmap_pkm) ? static_cast<size_t>(vd * T_enc) : 0);
    std::string previous_text;
    std::string stable_text;

    for (int32_t pass = 0; pass < effective_loops; ++pass) {
        const auto & input_state = pass == 0 ? memory_host : state_host;
        const bool last_pass = pass + 1 == effective_loops;
        const bool check_stability = adaptive_final && effective_loops >= 3 &&
            (pass == effective_loops - 3 || pass == effective_loops - 2);

        // Subgraph A: recalled + PKM query & top-k candidate selection
        {
            struct ggml_init_params pparams{1 * 1024 * 1024, nullptr, true};
            GraphRun refiner(balbal->sched, pparams);
            struct ggml_context * pctx = refiner.ctx.get();
            if (!pctx) return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to allocate Balbal refiner context");
            struct ggml_tensor * st_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, rw, T_enc);
            struct ggml_tensor * mem_in = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, rw, T_enc);
            struct ggml_tensor * pred_ids = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, T_enc);
            ggml_set_input(st_in);
            ggml_set_input(mem_in);
            ggml_set_input(pred_ids);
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

                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to alloc Balbal refiner subgraph A");
            }
            ggml_backend_tensor_set(st_in, input_state.data(), 0, input_state.size() * sizeof(float));
            ggml_backend_tensor_set(mem_in, memory_host.data(), 0, memory_host.size() * sizeof(float));
            ggml_backend_tensor_set(pred_ids, prediction_ids.data(), 0, prediction_ids.size() * sizeof(int32_t));
            if (ggml_backend_sched_graph_compute(balbal->sched, gfa) != GGML_STATUS_SUCCESS) {

                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Balbal refiner subgraph A compute failed");
            }
            ggml_backend_tensor_get(recalled, recalled_host.data(), 0, recalled_host.size() * sizeof(float));
            if (has_pkm) {
                // Graph compute has synchronized. Host score buffers remain valid
                // until all frame workers join and the scheduler is reset.
                const auto scores = [](const ggml_tensor * tensor, std::vector<float> & scratch) {
                    if (ggml_backend_buffer_is_host(tensor->buffer)) {
                        return static_cast<const float *>(tensor->data);
                    }
                    scratch.resize(static_cast<size_t>(ggml_nelements(tensor)));
                    ggml_backend_tensor_get(tensor, scratch.data(), 0, scratch.size() * sizeof(float));
                    return static_cast<const float *>(scratch.data());
                };
                const float * sl_scores = scores(s_l, sl_host);
                const float * sr_scores = scores(s_r, sr_host);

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
                            const size_t score_offset = static_cast<size_t>((h * T_enc + t) * ks);
                            const float * sl_row = sl_scores + score_offset;
                            const float * sr_row = sr_scores + score_offset;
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

                const int32_t n_workers = static_cast<int32_t>(
                    std::clamp<int64_t>(T_enc / 12, 1, balbal->threads));
                if (n_workers <= 1) {
                    process_frames(0, T_enc);
                } else {
                    std::vector<std::thread> pool;
                    std::exception_ptr error;
                    std::mutex error_mutex;
                    const auto guarded = [&](int64_t begin, int64_t end) {
                        try {
                            process_frames(begin, end);
                        } catch (...) {
                            std::lock_guard<std::mutex> lock(error_mutex);
                            if (!error) error = std::current_exception();
                        }
                    };
                    try {
                        pool.reserve(n_workers - 1);
                        for (int32_t w = 1; w < n_workers; ++w) {
                            const int64_t t0 = (static_cast<int64_t>(w) * T_enc) / n_workers;
                            const int64_t t1 = (static_cast<int64_t>(w + 1) * T_enc) / n_workers;
                            if (t0 < t1) pool.emplace_back(guarded, t0, t1);
                        }
                        guarded(0, T_enc / n_workers);
                    } catch (...) {
                        for (auto & th : pool) th.join();
                        throw;
                    }
                    for (auto & th : pool) th.join();
                    if (error) std::rethrow_exception(error);
                }
            }

        }

        // Subgraph B: PKM value gather + 2-layer Transformer Decoder + state/probs update
        {
            struct ggml_init_params pparams{1 * 1024 * 1024, nullptr, true};
            GraphRun refiner(balbal->sched, pparams);
            struct ggml_context * pctx = refiner.ctx.get();
            if (!pctx) return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to allocate Balbal refiner context");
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
                    pkm_idx_in = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, pkm_entries);
                    pkm_w_in = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, pkm_slots, 1, T_enc);
                    ggml_set_input(pkm_idx_in);
                    ggml_set_input(pkm_w_in);

                    struct ggml_tensor * fetched = ggml_get_rows(pctx, balbal->get("ctc_extra.acoustic_memory.values.weight"), pkm_idx_in);
                    struct ggml_tensor * fetched_3d = ggml_reshape_3d(pctx, fetched, vd, pkm_slots, T_enc);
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
            struct ggml_cgraph * gfb = ggml_new_graph_custom(pctx, 2048, false);
            if (last_pass || check_stability) {
                ggml_set_output(new_probs);
                ggml_build_forward_expand(gfb, new_probs);
            }
            struct ggml_tensor * next_ids = nullptr;
            if (!last_pass) {
                next_ids = ggml_argmax(pctx, new_probs);
                ggml_set_output(new_state);
                ggml_set_output(next_ids);
                ggml_build_forward_expand(gfb, new_state);
                ggml_build_forward_expand(gfb, next_ids);
            }
            if (!ggml_backend_sched_alloc_graph(balbal->sched, gfb)) {

                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Failed to alloc Balbal refiner subgraph B");
            }
            ggml_backend_tensor_set(rec_in, recalled_host.data(), 0, recalled_host.size() * sizeof(float));
            ggml_backend_tensor_set(mem_in, memory_host.data(), 0, memory_host.size() * sizeof(float));
            ggml_backend_tensor_set(st_in, input_state.data(), 0, input_state.size() * sizeof(float));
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

                return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Balbal refiner subgraph B compute failed");
            }
            if (next_ids) {
                ggml_backend_tensor_get(new_state, state_host.data(), 0, state_host.size() * sizeof(float));
                ggml_backend_tensor_get(next_ids, prediction_ids.data(), 0, prediction_ids.size() * sizeof(int32_t));
            }
            if (last_pass || check_stability) {
                probs_host.resize(base_lp_host.size());
                ggml_backend_tensor_get(new_probs, probs_host.data(), 0, probs_host.size() * sizeof(float));
            }

        }
        if (check_stability) {
            bool high_margin = false;
            auto candidate = decode_ctc_greedy(*balbal, probs_host.data(), T_enc, &high_margin);
            if (high_margin && !candidate.empty() && candidate == previous_text) {
                stable_text = std::move(candidate);
                break;
            }
            if (high_margin) previous_text = std::move(candidate);
            else previous_text.clear();
        }
    }

    const auto & output_probs = effective_loops == 0 ? base_lp_host : probs_host;
    // The bounded CTC search is for uncertain final results. Partial hypotheses
    // and high-margin final results stay on the deterministic greedy path.
    const bool try_alternative = max_refiner_loops < 0 && stable_text.empty() && T_enc <= 4000;
    bool high_margin = false;
    std::string text = stable_text.empty()
        ? decode_ctc_greedy(*balbal, output_probs.data(), T_enc, try_alternative ? &high_margin : nullptr)
        : std::move(stable_text);
    const char * output_language = balbal_output_language(requested_language, text);
    const bool is_turkish = std::strcmp(output_language, "tr") == 0;
    if (try_alternative && !high_margin && !text.empty() && (!is_turkish || balbal->turkish_prefix_search)) {
        std::string alternative = decode_ctc_prefix(*balbal, output_probs.data(), T_enc);
        const auto letters = [](const std::string & value) {
            size_t count = 0;
            for (unsigned char c : value) {
                if ((c & 0xC0u) == 0x80u) continue; // skip UTF-8 continuation bytes
                if (std::isalnum(c) || c >= 0xC0u) ++count;
            }
            return count;
        };
        const auto before = letters(text);
        const auto after = letters(alternative);
        // Prefer alternate spellings and boundaries while guarding against dropping spoken words.
        const bool same_word_count = !is_turkish ||
            std::count(text.begin(), text.end(), ' ') == std::count(alternative.begin(), alternative.end(), ' ');
        if (same_word_count && after > 0 && after + 1 >= before && after <= before + (before >= 16 ? before / 8 : 2)) {
            text = std::move(alternative);
        }
    }
    if (balbal->itn && is_turkish) {
        text = apply_turkish_itn(text);
    }
    out_result->text = dup_cstr(text);
    if (!out_result->text) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Out of memory allocating transcript string");
    }
    std::snprintf(out_result->language, sizeof(out_result->language), "%s", output_language);
    if (balbal->low_memory_idle && balbal->pkm_mmap.is_open() && balbal->pkm_mmap_len > 0) {
        balbal->pkm_mmap.release_range(balbal->pkm_mmap_off, balbal->pkm_mmap_len);
    }
    return AVF_OK;
    } catch (const std::bad_alloc &) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Out of memory during Balbal transcription");
    } catch (const std::exception & e) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, e.what());
    } catch (...) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Unknown exception during Balbal transcription");
    }
}

avf_status_t avf_balbal_transcribe(
    avf_balbal_t * balbal,
    const float * samples_16k_f32,
    size_t n_samples,
    avf_stt_result_t * out_result) {
    return avf_balbal_transcribe_ex(balbal, samples_16k_f32, n_samples, -1, out_result);
}

} // extern "C"
