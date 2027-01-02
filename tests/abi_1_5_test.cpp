#include "assistvoxflow/assistvoxflow.h"
#include "audio/audio_internal.hpp"
#include "core/mini_json.hpp"
#include "core/model_manager.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Equal sizeof alone missed the 1.5.0 -> 1.5.1 loopback insertion.
static_assert(AVF_ABI_VERSION == 0x020000);
static_assert(sizeof(bool) == 1 && sizeof(avf_device_type_t) == 4 && sizeof(avf_status_t) == 4);
static_assert(alignof(avf_audio_device_info_t) == 4 && sizeof(avf_audio_device_info_t) == 264);
static_assert(offsetof(avf_audio_device_info_t, is_capture) == 4);
static_assert(offsetof(avf_audio_device_info_t, is_playback) == 5);
static_assert(offsetof(avf_audio_device_info_t, is_default) == 6);
static_assert(offsetof(avf_audio_device_info_t, is_loopback) == 7);
static_assert(offsetof(avf_audio_device_info_t, name) == 8);
static_assert(offsetof(avf_device_info_t, name) == 12 && offsetof(avf_device_info_t, description) == 140);
static_assert(offsetof(avf_stt_segment_t, text) == 16);
static_assert(sizeof(avf_capabilities_t) == 24 && offsetof(avf_capabilities_t, device_count) == 20);
#if UINTPTR_MAX == UINT64_MAX
static_assert(sizeof(avf_device_info_t) == 416 && offsetof(avf_device_info_t, free_memory_bytes) == 400);
static_assert(sizeof(avf_stt_segment_t) == 24 && sizeof(avf_audio_buffer_t) == 32);
static_assert(sizeof(avf_stt_config_t) == 80 && sizeof(avf_tts_config_t) == 96);
static_assert(alignof(avf_session_config_t) == 8 && sizeof(avf_session_config_t) == 536);
static_assert(offsetof(avf_session_config_t, on_utterance) == 440);
static_assert(offsetof(avf_session_config_t, on_stream_event) == 528);
#endif

namespace {

void check(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "FAIL [abi_1_5_test]: " << msg << "\n";
        std::exit(1);
    }
}

} // namespace

int main() {
    // 1. Version & ABI
    check(std::strcmp(avf_version(), "1.5.1") == 0, "expected version 1.5.1");
    check(avf_abi_version() == AVF_ABI_VERSION, "ABI version mismatch");

    avf_capabilities_t caps{};
    caps.struct_size = sizeof(caps) - 1;
    check(avf_get_capabilities(&caps) == AVF_ERR_INVALID_ARG, "accepted short capabilities");
    auto short_cfg = avf_session_config_default();
    short_cfg.struct_size--;
    avf_session_t * session = nullptr;
    check(avf_session_create(&short_cfg, &session) == AVF_ERR_INVALID_ARG && !session, "accepted short session config");
    using assistvoxflow::audio::is_loopback_name;
    check(is_loopback_name("Monitor of Built-in Audio") && is_loopback_name("PCM.MONITOR") &&
          is_loopback_name("USB Stereo Mix") && !is_loopback_name("Studio Microphone"), "loopback name detection");

    avf_device_info_t devices[2]{};
    devices[0].index = devices[1].index = -99;
    size_t count = 0;
    check(avf_list_devices(devices, 0, &count) == AVF_OK && devices[0].index == -99, "zero capacity write");
    check(avf_list_devices(devices, 1, &count) == AVF_OK && devices[1].index == -99, "device capacity exceeded");
    check(count == 0 || (devices[0].index == 0 && devices[0].name[0]), "first device missing");

    // 2. Embedded catalog v2
    char * json_ptr = nullptr;
    size_t json_len = 0;
    check(avf_catalog_get_json(&json_ptr, &json_len) == AVF_OK, "avf_catalog_get_json failed");
    check(json_ptr != nullptr && json_len > 100, "catalog JSON empty");
    auto cat = assistvoxflow::core::JsonValue::parse(std::string_view(json_ptr, json_len));
    avf_string_free(json_ptr);
    check(cat.is_object() && cat.at("schema_version").as_u64() == 2, "expected schema_version == 2");
    check(cat.at("models").is_array() && cat.at("models").size() >= 40, "expected >= 40 models");

    bool saw_supertonic = false, saw_balbal = false, saw_large_v3 = false;
    for (const auto & m : cat.at("models").as_array()) {
        check(m.contains("languages") && m.contains("capabilities") &&
              m.contains("estimated_vram_mb") && m.contains("estimated_ram_mb"),
              "catalog v2 fields missing");
        const auto name = m.at("name").as_string();
        if (name == "supertonic-3") {
            check(m.at("language_count").as_u64() == 31, "supertonic-3 should have 31 langs");
            saw_supertonic = true;
        } else if (name == "balbal-v2") {
            check(m.at("language_count").as_u64() == 2, "balbal-v2 should have 2 langs (tr, en)");
            check(m.at("auto_language_detection").as_bool() == true, "balbal auto_lang should be true");
            saw_balbal = true;
        } else if (name == "large-v3-turbo") {
            check(m.at("language_count").as_u64() == 100, "large-v3-turbo should have 100 langs");
            check(m.at("auto_language_detection").as_bool() == true, "large-v3-turbo auto_lang should be true");
            saw_large_v3 = true;
        }
    }
    check(saw_supertonic && saw_balbal && saw_large_v3, "missing expected voice model entries");

    // 3. Memory estimation & resource usage
    uint32_t vram_mb = 0, ram_mb = 0;
    check(avf_estimate_model_memory(AVF_MODEL_STT, "small", "q5_1", &vram_mb, &ram_mb) == AVF_OK,
          "avf_estimate_model_memory failed");
    check(vram_mb > 0 && ram_mb > 0, "estimated memory must be > 0");
    avf_resource_usage_t usage{};
    usage.struct_size = sizeof(usage);
    check(avf_get_resource_usage(&usage) == AVF_OK, "avf_get_resource_usage failed");
    check(usage.vram_budget_is_advisory, "vram budget must be marked advisory");
    check(usage.active_threads >= 1, "active_threads must be >= 1");

    // 4. Default cache root / models dir, SHA-256 NIST vector, sidecar verify, cancel token
    char root_buf[512]{};
    char cache_buf[512]{};
    check(avf_model_default_cache_root(root_buf, sizeof(root_buf)) == AVF_OK && root_buf[0] != '\0',
          "avf_model_default_cache_root failed");
    check(avf_model_default_cache_dir(cache_buf, sizeof(cache_buf)) == AVF_OK && cache_buf[0] != '\0',
          "avf_model_default_cache_dir failed");
    check(std::filesystem::path(cache_buf).filename() == "models",
          "avf_model_default_cache_dir should end in models");
    auto tmp = std::filesystem::temp_directory_path() / "avf_abi_1_5_test_abc.bin";
    {
        std::ofstream ofs(tmp, std::ios::binary);
        ofs << "abc";
    }
    check(avf_model_verify_sha256(
              tmp.string().c_str(),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == AVF_OK,
          "NIST SHA-256 failed");
    check(avf_model_verify_sha256(
              tmp.string().c_str(),
              "0000000000000000000000000000000000000000000000000000000000000000") == AVF_ERR_CHECKSUM,
          "bad SHA-256 must return AVF_ERR_CHECKSUM");
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    avf_cancel_token_t * tok = avf_cancel_token_create();
    avf_cancel_token_cancel(tok);
    check(avf_cancel_token_is_cancelled(tok) == 1, "cancel token flag not set");
    char out_p[512]{};
    const auto expected = AVF_TEST_MODEL_DOWNLOAD ? AVF_ERR_CANCELLED : AVF_ERR_DISABLED_FEATURE;
    check(avf_model_download("stt", "tiny", "f16", nullptr, tok, nullptr, nullptr, out_p, sizeof(out_p)) == expected,
          "unexpected status for cancelled download");
    avf_cancel_token_free(tok);

    // 5. Standalone audio pipeline (NO STT model loaded!) -> processed PCM + VAD events + telemetry
    struct Ctx {
        std::atomic<uint64_t> pcm_samples{0};
        std::atomic<uint64_t> vad_events{0};
    } ctx;

    avf_session_config_t cfg = avf_session_config_default();
    cfg.enable_stt = false;
    cfg.enable_tts = false;
    cfg.enable_audio_io = false;
    cfg.enable_denoiser = false;
    cfg.enable_audio_proc = AVF_TEST_AUDIO_PROC;
    cfg.audio_proc.enable_aec3 = false;
    cfg.audio_proc.enable_agc2 = false;
    cfg.audio_proc.enable_high_pass_filter = true;
#ifdef AVF_SILERO_TEST_MODEL
    if (std::filesystem::is_regular_file(AVF_SILERO_TEST_MODEL)) {
        cfg.enable_vad = true;
        cfg.vad.model_path = AVF_SILERO_TEST_MODEL;
    } else {
        cfg.enable_vad = false;
    }
#else
    cfg.enable_vad = false;
#endif
    cfg.user_data = &ctx;
    cfg.on_processed_pcm = [](const float *, size_t n, int64_t, void * ud) {
        static_cast<Ctx *>(ud)->pcm_samples.fetch_add(n, std::memory_order_relaxed);
    };
    cfg.on_vad_event = [](const avf_vad_event_t * ev, void * ud) {
        if (ev && ev->struct_size >= sizeof(avf_vad_event_t)) {
            static_cast<Ctx *>(ud)->vad_events.fetch_add(1, std::memory_order_relaxed);
        }
    };

    avf_session_t * sess = nullptr;
    check(avf_session_create(&cfg, &sess) == AVF_OK && sess != nullptr, avf_last_error());
    check(avf_session_start(sess) == AVF_OK, avf_last_error());

    std::vector<float> pcm(1600, 0.05f); // 100 ms sine-ish / constant energy
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.05f * std::sin(static_cast<float>(i) * 0.1f);
    }
    check(avf_session_push_capture_pcm(sess, pcm.data(), pcm.size()) == AVF_OK, avf_last_error());
    check(avf_session_flush(sess) == AVF_OK, avf_last_error());
    check(ctx.pcm_samples.load() >= pcm.size(), "on_processed_pcm did not emit expected samples");
    if (cfg.enable_vad) {
        check(ctx.vad_events.load() > 0, "on_vad_event did not fire");
    }

    avf_session_telemetry_t tel{};
    tel.struct_size = sizeof(tel);
    check(avf_session_get_telemetry(sess, &tel), "avf_session_get_telemetry failed");
    check(tel.processed_pcm_samples >= pcm.size(), "telemetry processed_pcm_samples mismatch");
    check(avf_session_reset(sess) == AVF_OK, avf_last_error());
    check(avf_session_stop(sess) == AVF_OK, avf_last_error());
    check(avf_session_destroy(&sess) == AVF_OK && sess == nullptr, "avf_session_destroy failed");

    std::cout << "[PASS] abi_1_5_test (catalog v2, SHA-256, standalone PCM/VAD, telemetry)\n";
    return 0;
}
