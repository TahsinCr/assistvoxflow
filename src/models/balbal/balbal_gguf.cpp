#include "models/balbal/balbal_internal.hpp"
#include "backend/device_policy.hpp"
#include "core/error.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <limits>
#include <stdexcept>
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
        if (idx < 0) return def;
        if (gguf_get_kv_type(b.gguf_ctx, idx) != GGUF_TYPE_UINT32 ||
            gguf_get_val_u32(b.gguf_ctx, idx) > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error(std::string("Invalid Balbal GGUF metadata type or value: ") + k);
        }
        return static_cast<int32_t>(gguf_get_val_u32(b.gguf_ctx, idx));
    };
    const int64_t fam_idx = gguf_find_key(b.gguf_ctx, "balbal.family");
    if (fam_idx >= 0) {
        if (gguf_get_kv_type(b.gguf_ctx, fam_idx) != GGUF_TYPE_STRING) return load_fail("Invalid balbal.family");
        b.hp.family = gguf_get_val_str(b.gguf_ctx, fam_idx);
    }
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
        b.hp.refiner_layers < 0 || b.hp.refiner_layers > 8 ||
        b.hp.refiner_loops < 0 || b.hp.refiner_loops > 8 ||
        b.hp.d_model > 4096 || b.hp.refiner_width > 4096 || b.hp.n_mels > 512 ||
        b.hp.vocab_size > 65536 || b.hp.n_heads > 16 || b.hp.refiner_heads > 16) {
        return load_fail("Invalid Balbal architecture hyperparameters in GGUF metadata");
    }
    if (b.hp.pkm_heads > 0 &&
        (b.hp.pkm_subkeys <= 0 || b.hp.pkm_key_dim <= 0 || b.hp.pkm_value_dim <= 0 ||
         b.hp.pkm_top_k <= 0 ||
         b.hp.pkm_top_k > b.hp.pkm_subkeys || b.hp.pkm_subkeys > 46340)) {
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
        if (gguf_get_kv_type(b.gguf_ctx, tok_idx) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(b.gguf_ctx, tok_idx) != GGUF_TYPE_STRING) {
            return load_fail("Invalid balbal.tokens table");
        }
        const size_t n = gguf_get_arr_n(b.gguf_ctx, tok_idx);
        if (n > 65537) return load_fail("Balbal token table exceeds supported size");
        b.tokens.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            b.tokens.emplace_back(gguf_get_arr_str(b.gguf_ctx, tok_idx, i));
        }
    }
    if (b.tokens.size() < static_cast<size_t>(b.hp.vocab_size)) {
        return load_fail("Balbal token table is smaller than vocab_size");
    }

    assistvoxflow::backend::ensure_ggml_loaded();
    b.cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!b.cpu_backend) return load_fail("Failed to initialize GGML CPU backend for Balbal");
    if (ggml_backend_dev_t cpu_dev = ggml_backend_get_device(b.cpu_backend)) {
        if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu_dev)) {
            auto fn = reinterpret_cast<ggml_backend_set_n_threads_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
            if (fn) fn(b.cpu_backend, b.threads);
        }
    }

    if (dev.use_gpu) {
        const bool vk_compatible = dev.vulkan_index >= 0;
        if (vk_compatible && dev.ggml_index >= 0 &&
            static_cast<size_t>(dev.ggml_index) < ggml_backend_dev_count()) {
            ggml_backend_dev_t vk_dev = ggml_backend_dev_get(static_cast<size_t>(dev.ggml_index));
            if (vk_dev) {
                b.backend = ggml_backend_dev_init(vk_dev, nullptr);
                if (b.backend) {
                    b.active_backend = std::string("Vulkan") + std::to_string(dev.vulkan_index) + " (GGML)";
                }
            }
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
        if (data_off > std::numeric_limits<size_t>::max() - offset) return load_fail("Balbal tensor offset overflow");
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
    // Validate the tensors used by each graph before allocating device weights.
    auto tensor = [&](const std::string & name) {
        if (name == "ctc_extra.acoustic_memory.values.weight" && b.pkm_values_ptr) {
            return ggml_get_tensor(meta_ctx, name.c_str());
        }
        return b.get(name);
    };
    auto shape = [&](const std::string & name, int64_t n0, int64_t n1 = 1,
                     int64_t n2 = 1, int64_t n3 = 1, bool f32 = false, bool optional = false) {
        const auto *t = tensor(name);
        if (!t && optional) return true;
        if (!t || (n0 > 0 && t->ne[0] != n0) || (n1 > 0 && t->ne[1] != n1) ||
            (n2 > 0 && t->ne[2] != n2) || (n3 > 0 && t->ne[3] != n3) ||
            (f32 && t->type != GGML_TYPE_F32)) {
            return load_fail("Missing or incompatible Balbal GGUF tensor: " + name);
        }
        return true;
    };
    auto matrix_weight = [&](const std::string & key, int64_t in, int64_t out) {
        if (!shape(key, in, out)) return false;
        const auto type = tensor(key)->type;
        if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16 && type != GGML_TYPE_Q8_0)
            return load_fail("Unsupported Balbal weight type: " + key);
        return true;
    };
    auto linear = [&](const std::string & name, int64_t in, int64_t out) {
        const auto key = name + ".weight";
        return matrix_weight(key, in, out) &&
               shape(name + ".bias", tensor(key)->ne[1], 1, 1, 1, true, true);
    };
    auto norm = [&](const std::string & name, int64_t width) {
        return shape(name + ".weight", width, 1, 1, 1, true) &&
               shape(name + ".bias", width, 1, 1, 1, true, true);
    };
    auto conv = [&](const std::string & name, int64_t kernel, int64_t in, int64_t out) {
        return shape(name + ".weight", kernel, kernel, in, out, true) &&
               shape(name + ".bias", tensor(name + ".weight")->ne[3], 1, 1, 1, true, true);
    };
    const int64_t dm = b.hp.d_model, rw = b.hp.refiner_width, vocab = b.hp.vocab_size + 1;
    const std::string stem = "encoder.pre_encode.conv.";
    if (!conv(stem + "0", 3, 1, 0)) return false;
    const int64_t channels = tensor(stem + "0.weight")->ne[3];
    int64_t stem_width = (b.hp.n_mels + 3) / 4;
    int64_t stem_channels = channels;
    if (tensor(stem + "3.weight")) {
        if (!conv(stem + "2", 3, 1, channels) || !conv(stem + "3", 1, channels, channels) ||
            !conv(stem + "5", 3, 1, channels) || !conv(stem + "6", 1, channels, channels)) return false;
        stem_width = (stem_width + 1) / 2;
    } else {
        if (!conv(stem + "2", 3, channels, 0)) return false;
        stem_channels = tensor(stem + "2.weight")->ne[3];
    }
    if (!linear("encoder.pre_encode.out", stem_width * stem_channels, dm) ||
        !linear("decoder.decoder_layers.0", dm, vocab)) return false;
    for (int32_t l = 0; l < b.hp.n_layers; ++l) {
        const std::string pfx = "encoder.layers." + std::to_string(l) + ".";
        for (const char *name : {"norm_feed_forward1", "norm_feed_forward2", "norm_self_att", "norm_conv", "norm_out"}) {
            if (!norm(pfx + name, dm)) return false;
        }
        for (const char *name : {"linear_q", "linear_k", "linear_v", "linear_pos", "linear_out"}) {
            if (!linear(pfx + "self_attn." + name, dm, dm)) return false;
        }
        for (const char *name : {"pos_bias_u", "pos_bias_v"}) {
            const auto key = pfx + "self_attn." + name;
            const auto * t = tensor(key);
            if (!t || ggml_nelements(t) != dm || t->type != GGML_TYPE_F32)
                return load_fail("Invalid Balbal position bias: " + key);
        }
        for (const char *name : {"feed_forward1.", "feed_forward2."}) {
            const std::string ff = pfx + name;
            if (!linear(ff + "linear1", dm, 0) ||
                !linear(ff + "linear2", tensor(ff + "linear1.weight")->ne[1], dm)) return false;
        }
        const auto dw = pfx + "conv.depthwise_conv.weight";
        if (!linear(pfx + "conv.pointwise_conv1", dm, 2 * dm) ||
            !linear(pfx + "conv.pointwise_conv2", dm, dm) ||
            !shape(dw, 0, 1, dm, 1, true) || tensor(dw)->ne[0] % 2 == 0 ||
            !shape(pfx + "conv.depthwise_conv.bias", dm, 1, 1, 1, true, true)) return false;
    }
    if (!norm("ctc_extra.memory.0", dm) ||
        !matrix_weight("ctc_extra.memory.memory.1.weight", dm, rw) ||
        !shape("ctc_extra.memory.1.bias", rw, 1, 1, 1, true, true) ||
        !norm("ctc_extra.memory.2", rw)) return false;
    if (b.hp.refiner_loops > 0) {
        if (!matrix_weight("ctc_extra.embedding.weight", rw, vocab) ||
            !norm("ctc_extra.input_norm", rw) || !norm("ctc_extra.block.norm", rw) ||
            !norm("ctc_extra.state_norm", rw) || !shape("ctc_extra.mix_logit", rw, 1, 1, 1, true) ||
            !linear("ctc_extra.output", rw, vocab)) return false;
        for (int32_t l = 0; l < b.hp.refiner_layers; ++l) {
            const auto block = "ctc_extra.block.layers." + std::to_string(l) + ".";
            for (const char *name : {"norm1", "norm2", "norm3"}) {
                if (!norm(block + name, rw)) return false;
            }
            for (const char *attn : {"self_attn.", "multihead_attn."}) {
                const auto prefix = block + attn;
                for (const char *name : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
                    if (!linear(prefix + name, rw, rw)) return false;
                }
                if (!shape(prefix + "mha.out_proj.bias", rw, 1, 1, 1, true, true)) return false;
            }
            if (!linear(block + "linear1", rw, 0) ||
                !linear(block + "linear2", tensor(block + "linear1.weight")->ne[1], rw)) return false;
        }
    }
    const std::string pkm = "ctc_extra.acoustic_memory.";
    if (tensor(pkm + "query.weight")) {
        const int64_t kd = b.hp.pkm_key_dim, kh = b.hp.pkm_heads;
        const int64_t ks = b.hp.pkm_subkeys, vd = b.hp.pkm_value_dim;
        const int64_t query_width = 2 * kd * kh;
        const auto *values = tensor(pkm + "values.weight");
        if (kh <= 0 || kh > 32 || b.hp.pkm_context_frames != 3 ||
            !matrix_weight(pkm + "query.weight", rw * 3, query_width) ||
            !shape(pkm + "keys", kd, ks, 2, kh, true) ||
            !shape(pkm + "values.weight", vd, ks * ks) ||
            (values->type != GGML_TYPE_F32 && !ggml_get_type_traits(values->type)->to_float) ||
            !matrix_weight(pkm + "value.weight", vd, rw) || !matrix_weight(pkm + "key.weight", vd, rw) ||
            !shape(pkm + "gate_bias", 1, 1, 1, 1, true) ||
            !shape(pkm + "inv_temp", kh, 1, 1, 1, true, true)) return false;
        for (int32_t pass = 0; pass < b.hp.refiner_loops; ++pass) {
            const auto qn = pkm + "query_norm." + std::to_string(pass);
            if (!shape(qn + ".running_mean", query_width, 1, 1, 1, true) ||
                !shape(qn + ".inv_std", query_width, 1, 1, 1, true)) return false;
        }
    }
    metadata.reset();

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
