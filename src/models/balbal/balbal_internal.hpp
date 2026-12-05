#pragma once

#include "assistvoxflow/assistvoxflow.h"
#include "backend/device_policy.hpp"
#include "core/mapped_file.hpp"
#include "models/stt_internal.hpp"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <gguf.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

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
    std::vector<float> hann_window; // [512]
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
    bool turkish_prefix_search = false;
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

namespace assistvoxflow::balbal::detail {

constexpr int32_t kFrontendFftSize = 512;
constexpr int32_t kFrontendBins = kFrontendFftSize / 2 + 1;

void build_sin_pos_emb(int64_t T, int32_t d_model, std::vector<float> & out);
void build_refiner_pos_emb(int64_t T, int32_t width, std::vector<float> & out);
bool load_balbal_gguf(avf_balbal & b,
                      const char * path,
                      const assistvoxflow::backend::ResolvedDevice & dev,
                      avf_backend_mode_t requested_mode = AVF_BACKEND_AUTO);
void compute_balbal_mel(
    const avf_balbal & b,
    const float * pcm,
    size_t n_samples,
    std::vector<float> & out_mel,
    int64_t & out_frames,
    MelStreamCache * cache);
std::string decode_ctc_greedy(
    const avf_balbal & b,
    const float * log_probs,
    int64_t T,
    bool * high_margin = nullptr);
std::string decode_ctc_prefix(const avf_balbal & b, const float * log_probs, int64_t frames);
const char * balbal_output_language(std::string_view requested, std::string_view text);
std::string apply_turkish_itn(const std::string & input);

} // namespace assistvoxflow::balbal::detail
