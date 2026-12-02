#include "models/balbal/balbal_internal.hpp"
#include "core/error.hpp"

#ifdef GGML_USE_VULKAN
#include <ggml-vulkan.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace assistvoxflow::balbal::detail {

bool load_balbal_gguf(avf_balbal & b,
                      const char * path,
                      const assistvoxflow::backend::ResolvedDevice & dev,
                      avf_backend_mode_t requested_mode) {
    auto load_fail = [](const std::string & msg) -> bool {
        assistvoxflow::core::set_last_error(msg);
        return false;
    };
    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gparams{};
    gparams.no_alloc = true;
    gparams.ctx = &meta_ctx;
    b.gguf_ctx = gguf_init_from_file(path, gparams);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(meta_ctx, ggml_free);
    if (!b.gguf_ctx || !meta_ctx) return load_fail("Invalid or unreadable Balbal GGUF file");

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

    if (b.hp.d_model <= 0 || b.hp.n_heads <= 0 || (b.hp.d_model % b.hp.n_heads) != 0 ||
        b.hp.n_layers <= 0 || b.hp.n_layers > 64 || b.hp.vocab_size <= 0 || b.hp.n_mels <= 0 ||
        b.hp.refiner_width <= 0 || b.hp.refiner_heads <= 0 ||
        (b.hp.refiner_width % b.hp.refiner_heads) != 0 ||
        b.hp.refiner_layers < 0 || b.hp.refiner_loops < 0) {
        return load_fail("Invalid Balbal architecture hyperparameters in GGUF metadata");
    }
    if (b.hp.pkm_heads > 0 &&
        (b.hp.pkm_subkeys <= 0 || b.hp.pkm_key_dim <= 0 || b.hp.pkm_value_dim <= 0 ||
         b.hp.pkm_top_k <= 0 ||
         static_cast<int64_t>(b.hp.pkm_top_k) >
             static_cast<int64_t>(b.hp.pkm_subkeys) * static_cast<int64_t>(b.hp.pkm_subkeys))) {
        return load_fail("Invalid Balbal PKM hyperparameters in GGUF metadata");
    }

    const auto * basis = ggml_get_tensor(meta_ctx, "frontend.basis");
    const auto * fb = ggml_get_tensor(meta_ctx, "frontend.fb");
    if (!basis || !fb ||
        basis->type != GGML_TYPE_F32 || basis->ne[0] != kFrontendFftSize ||
        ggml_nelements(basis) < kFrontendFftSize ||
        fb->type != GGML_TYPE_F32 || fb->ne[0] != kFrontendBins ||
        ggml_nelements(fb) != static_cast<int64_t>(b.hp.n_mels) * kFrontendBins) {
        return load_fail("Invalid or missing Balbal frontend tensors");
    }

    const int64_t tok_idx = gguf_find_key(b.gguf_ctx, "balbal.tokens");
    if (tok_idx >= 0) {
        const size_t n = gguf_get_arr_n(b.gguf_ctx, tok_idx);
        b.tokens.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            b.tokens.emplace_back(gguf_get_arr_str(b.gguf_ctx, tok_idx, i));
        }
    }
    if (b.tokens.size() < static_cast<size_t>(b.hp.vocab_size)) {
        return load_fail("Balbal token table is smaller than vocab_size");
    }

    b.cpu_backend = ggml_backend_cpu_init();
    if (!b.cpu_backend) return load_fail("Failed to initialize GGML CPU backend for Balbal");
    ggml_backend_cpu_set_n_threads(b.cpu_backend, b.threads);

    if (dev.use_gpu) {
        const bool vk_compatible = dev.qvac_backend.empty() || dev.qvac_backend == "vulkan";
        if (vk_compatible) {
#ifdef GGML_USE_VULKAN
            const int vk_idx = dev.vulkan_index >= 0 ? dev.vulkan_index : 0;
            b.backend = ggml_backend_vk_init(static_cast<size_t>(vk_idx));
            if (b.backend) {
                b.active_backend = std::string("Vulkan") + std::to_string(vk_idx) + " (GGML)";
            }
#endif
        }
        if (!b.backend && requested_mode != AVF_BACKEND_AUTO && requested_mode != AVF_BACKEND_CPU) {
            return load_fail("Balbal engine does not support or failed to initialize requested backend: " +
                             dev.backend_label);
        }
    }
    if (!b.backend) {
        b.backend = b.cpu_backend;
        b.active_backend = "CPU (" + std::to_string(b.threads) + "T GGML)";
    }

    const size_t data_off = gguf_get_data_offset(b.gguf_ctx);
    const int64_t n_tensors = gguf_get_n_tensors(b.gguf_ctx);

    const bool has_mmap = b.pkm_mmap.open(path);
    if (has_mmap) b.pkm_mmap.advise_sequential();
    std::ifstream fin;
    if (!has_mmap) {
        fin.open(path, std::ios::binary);
        if (!fin) return false;
    }
    const auto read_at = [&](size_t off, void * dest, size_t nb) -> bool {
        if (has_mmap) {
            std::memcpy(dest, b.pkm_mmap.data() + off, nb);
            return true;
        }
        fin.seekg(static_cast<std::streamoff>(off));
        fin.read(static_cast<char *>(dest), static_cast<std::streamsize>(nb));
        return static_cast<bool>(fin);
    };

    size_t pkm_off = 0, pkm_nb = 0;
    const size_t wmem = ggml_tensor_overhead() * static_cast<size_t>(n_tensors + 2);
    struct ggml_init_params wparams{wmem, nullptr, true};
    b.weight_ctx = ggml_init(wparams);
    if (!b.weight_ctx) return false;

    struct WeightUpload {
        ggml_tensor * tensor;
        size_t offset;
    };
    std::vector<WeightUpload> uploads;
    uploads.reserve(static_cast<size_t>(n_tensors));
    b.tensors.reserve(static_cast<size_t>(n_tensors));
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(b.gguf_ctx, i);
        struct ggml_tensor * mt = ggml_get_tensor(meta_ctx, name);
        if (!mt) return false;
        const size_t nb = ggml_nbytes(mt);
        const size_t offset = gguf_get_tensor_offset(b.gguf_ctx, i);
        if (has_mmap) {
            const size_t len = b.pkm_mmap.size();
            if (data_off > len || offset > len - data_off || nb > len - data_off - offset) return false;
        }
        const size_t off = data_off + offset;
        if (mt == basis || mt == fb) {
            // The first basis row is the Hann window. The remaining rows are unused by the CPU FFT.
            auto & host = mt == basis ? b.hann_window : b.fb_host;
            host.resize(mt == basis ? kFrontendFftSize : nb / sizeof(float));
            if (!read_at(off, host.data(), host.size() * sizeof(float))) return false;
            continue;
        }
        if (has_mmap && std::strcmp(name, "ctc_extra.acoustic_memory.values.weight") == 0) {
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
        if (!dt) return false;
        ggml_set_name(dt, name);
        uploads.push_back({dt, off});
        b.tensors.emplace(name, dt);
    }
    metadata.reset();

    auto require_tensor = [&](const std::string & tname) -> bool {
        if (!b.get(tname)) {
            return load_fail("Missing required Balbal GGUF tensor: " + tname);
        }
        return true;
    };
    if (!require_tensor("encoder.pre_encode.conv.0.weight") ||
        !require_tensor("encoder.pre_encode.out.weight") ||
        !require_tensor("decoder.decoder_layers.0.weight")) {
        return false;
    }
    for (int32_t l = 0; l < b.hp.n_layers; ++l) {
        const std::string pfx = "encoder.layers." + std::to_string(l) + ".";
        if (!require_tensor(pfx + "norm_feed_forward1.weight") ||
            !require_tensor(pfx + "feed_forward1.linear1.weight") ||
            !require_tensor(pfx + "feed_forward1.linear2.weight") ||
            !require_tensor(pfx + "norm_self_att.weight") ||
            !require_tensor(pfx + "self_attn.linear_q.weight") ||
            !require_tensor(pfx + "self_attn.linear_k.weight") ||
            !require_tensor(pfx + "self_attn.linear_v.weight") ||
            !require_tensor(pfx + "self_attn.linear_pos.weight") ||
            !require_tensor(pfx + "self_attn.pos_bias_u") ||
            !require_tensor(pfx + "self_attn.pos_bias_v") ||
            !require_tensor(pfx + "self_attn.linear_out.weight") ||
            !require_tensor(pfx + "norm_conv.weight") ||
            !require_tensor(pfx + "conv.pointwise_conv1.weight") ||
            !require_tensor(pfx + "conv.depthwise_conv.weight") ||
            !require_tensor(pfx + "conv.pointwise_conv2.weight") ||
            !require_tensor(pfx + "norm_feed_forward2.weight") ||
            !require_tensor(pfx + "feed_forward2.linear1.weight") ||
            !require_tensor(pfx + "feed_forward2.linear2.weight") ||
            !require_tensor(pfx + "norm_out.weight")) {
            return false;
        }
    }

    b.weight_buf = ggml_backend_alloc_ctx_tensors(b.weight_ctx, b.backend);
    if (!b.weight_buf) return false;

    constexpr size_t kChunkBytes = 8 * 1024 * 1024;
    std::vector<uint8_t> tmp_buf;
    for (const auto & upload : uploads) {
        auto * t = upload.tensor;
        const size_t off = upload.offset;
        const size_t nb = ggml_nbytes(t);
        const char * name = ggml_get_name(t);
        const bool normalize_keys = t->type == GGML_TYPE_F32 &&
                                    std::strcmp(name, "ctc_extra.acoustic_memory.keys") == 0;
        const bool keep_host = std::strcmp(name, "ctc_extra.acoustic_memory.inv_temp") == 0;

        if (has_mmap && !normalize_keys) {
            const uint8_t * src_ptr = b.pkm_mmap.data() + off;
            ggml_backend_tensor_set(t, src_ptr, 0, nb);
            if (keep_host) {
                if (nb % sizeof(float) != 0) return false;
                b.inv_temp_host.resize(nb / sizeof(float));
                std::memcpy(b.inv_temp_host.data(), src_ptr, nb);
            }
            continue;
        }

        if (nb > kChunkBytes && !keep_host && !normalize_keys) {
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
        if (!read_at(off, tmp_buf.data(), nb)) return false;

        if (normalize_keys) {
            // Pre-normalize PKM keys once at load time to avoid repeated L2 norms.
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

        if (keep_host) {
            if (nb % sizeof(float) != 0) return false;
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

} // namespace assistvoxflow::balbal::detail
