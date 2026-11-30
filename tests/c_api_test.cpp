#include "assistvoxflow/assistvoxflow.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define assert(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at line %d: %s\n", __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

int main() {
    assert(avf_abi_version() == AVF_ABI_VERSION);

    avf_capabilities_t caps{};
    caps.struct_size = sizeof(caps);
    assert(avf_get_capabilities(&caps) == AVF_OK);
    assert(caps.stt_enabled);
    assert(caps.tts_enabled);
    assert(caps.vad_enabled);
    assert(caps.gtcrn_enabled);
    assert(caps.aec3_enabled);
    assert(caps.agc2_enabled);
    assert(caps.audio_io_enabled);
    assert(caps.device_count >= 1);

    std::vector<avf_device_info_t> devs(caps.device_count);
    size_t count = 0;
    assert(avf_list_devices(devs.data(), devs.size(), &count) == AVF_OK);
    assert(count == caps.device_count);
    size_t count_only = 0;
    assert(avf_list_devices(nullptr, 0, &count_only) == AVF_OK);
    assert(count_only == count);
    for (const auto & d : devs) {
        std::printf("Device [%d] type=%d vk=%d name=%s desc=%s\n",
                    d.index, (int)d.type, d.vulkan_index, d.name, d.description);
    }

    avf_hardware_profile_t prof{};
    prof.struct_size = sizeof(prof);
    assert(avf_get_hardware_profile(&prof) == AVF_OK);
    assert(prof.ram_mb > 0 && prof.cpu_cores >= 1);
    avf_model_spec_t rec{};
    rec.struct_size = sizeof(rec);
    assert(avf_recommend_model(AVF_MODEL_STT, "auto", "auto", &rec) == AVF_OK);
    assert(std::strlen(rec.filename) > 0);

    assert(avf_recommend_model(AVF_MODEL_STT, "auto", "f16", &rec) == AVF_OK);
    assert(std::strcmp(rec.quant, "f16") == 0);
    assert(avf_recommend_model(AVF_MODEL_STT, "BALBAL-V2", "F32", &rec) == AVF_OK);
    assert(std::strcmp(rec.filename, "balbal-v2-f32.gguf") == 0);
    assert(avf_recommend_model(AVF_MODEL_STT, "tiny.en", "q8_0", &rec) == AVF_OK);
    assert(std::strcmp(rec.filename, "ggml-tiny.en-q8_0.bin") == 0);
    assert(avf_recommend_model(AVF_MODEL_STT, "large-v3", "q8_0", &rec) == AVF_ERR_NOT_FOUND);
    assert(avf_recommend_model(AVF_MODEL_TTS, "supertonic-3", "f32", &rec) == AVF_OK);
    assert(std::strcmp(rec.filename, "supertonic-3-f32.gguf") == 0);
    assert(avf_recommend_model(AVF_MODEL_VAD, nullptr, "f16", &rec) == AVF_ERR_NOT_FOUND);
    assert(avf_recommend_model(AVF_MODEL_DENOISER, "gtcrn-dns3", "auto", &rec) == AVF_OK);
    assert(std::strcmp(rec.filename, "gtcrn_dns3.safetensors") == 0);

    // 1. Missing model -> AVF_ERR_NOT_FOUND
    avf_stt_config_t stt_cfg = avf_stt_config_default();
    stt_cfg.model_path = "/nonexistent/whisper.bin";
    avf_stt_t * stt = nullptr;
    assert(avf_stt_create(&stt_cfg, &stt) == AVF_ERR_NOT_FOUND);
    assert(stt == nullptr);
    assert(std::strlen(avf_last_error()) > 0);

    // 2. Zero silent fallback: CUDA is disabled in this build -> AVF_ERR_UNSUPPORTED_BACKEND
    avf_tts_config_t tts_cfg = avf_tts_config_default();
    tts_cfg.model_path = AVF_SILERO_TEST_MODEL; // existing file to reach backend check
    tts_cfg.backend = AVF_BACKEND_CUDA;
    avf_tts_t * tts = nullptr;
    assert(avf_tts_create(&tts_cfg, &tts) == AVF_ERR_UNSUPPORTED_BACKEND);
    assert(tts == nullptr);

    // 3. Live Silero VAD via C99 ABI
    avf_vad_config_t vad_cfg = avf_vad_config_default();
    vad_cfg.model_path = AVF_SILERO_TEST_MODEL;
    avf_vad_t * vad = nullptr;
    assert(avf_vad_create(&vad_cfg, &vad) == AVF_OK);
    assert(vad != nullptr);

    std::vector<float> buf(1600, 0.0f);
    bool is_speech = false;
    assert(avf_vad_detect(vad, buf.data(), buf.size(), &is_speech) == AVF_OK);
    avf_vad_reset(vad);
    avf_vad_free(vad);

    // 4. GTCRN missing model check
    avf_denoiser_config_t den_cfg = avf_denoiser_config_default();
    den_cfg.model_path = "/nonexistent/gtcrn_streaming.safetensors";
    avf_denoiser_t * den = nullptr;
    assert(avf_denoiser_create(&den_cfg, &den) == AVF_ERR_NOT_FOUND);
    assert(den == nullptr);

    std::printf("Phase 2 C99 ABI tests PASSED.\n");
    return 0;
}
