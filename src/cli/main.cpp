#include "assistvoxflow/assistvoxflow.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_stop_requested{false};

void handle_sigint(int) {
    g_stop_requested.store(true, std::memory_order_release);
}

avf_backend_mode_t parse_backend(const std::string & s) {
    if (s == "auto")   return AVF_BACKEND_AUTO;
    if (s == "cpu")    return AVF_BACKEND_CPU;
    if (s == "gpu")    return AVF_BACKEND_GPU;
    if (s == "vulkan") return AVF_BACKEND_VULKAN;
    if (s == "metal")  return AVF_BACKEND_METAL;
    if (s == "cuda")   return AVF_BACKEND_CUDA;
    if (s == "opencl") return AVF_BACKEND_OPENCL;
    if (s == "npu")    return AVF_BACKEND_NPU;
    throw std::runtime_error("Unknown backend: " + s);
}

const char * device_type_str(avf_device_type_t t) {
    switch (t) {
        case AVF_DEVICE_NPU:  return "NPU";
        case AVF_DEVICE_GPU:  return "GPU";
        case AVF_DEVICE_IGPU: return "iGPU";
        case AVF_DEVICE_CPU:  return "CPU";
    }
    return "UNKNOWN";
}

void print_usage() {
    std::printf(
        "AssistVoxFlow CLI %s\n"
        "Usage: assistvoxflow <command> [options]\n\n"
        "Commands:\n"
        "  info                                      Show capabilities, compute & audio devices\n"
        "  stt     -m <model> -i <audio> [opts]      Transcribe audio file (--lang, --backend, --vad, --denoise, --json)\n"
        "  tts     -m <model> -t <text> [opts]       Synthesize speech (-o out.wav, --play, --voice, --steps, --speed, --backend)\n"
        "  denoise -m <model> -i <in.wav> -o <out>   Denoise 16 kHz audio with GTCRN\n"
        "  vad     -m <model> -i <in.wav> [opts]     Detect speech (--threshold)\n"
        "  live    --stt <model> [opts]              Live Mic -> AEC3/AGC2 -> GTCRN -> VAD -> Whisper (--vad, --denoise, --tts, --no-aec3, --no-agc2)\n",
        avf::version());
}

int cmd_info() {
    const auto caps = avf::capabilities();
    std::printf("AssistVoxFlow Capabilities:\n");
    std::printf("  STT=%d TTS=%d VAD=%d GTCRN=%d AEC3=%d AGC2=%d AudioIO=%d Vulkan=%d CUDA=%d Metal=%d\n",
                caps.stt_enabled, caps.tts_enabled, caps.vad_enabled, caps.gtcrn_enabled,
                caps.aec3_enabled, caps.agc2_enabled, caps.audio_io_enabled,
                caps.vulkan_enabled, caps.cuda_enabled, caps.metal_enabled);

    std::printf("\nCompute Devices (NPU > GPU > iGPU > CPU):\n");
    for (const auto & d : avf::list_devices()) {
        std::printf("  [%d] %-4s %-10s %s\n", d.index, device_type_str(d.type), d.name, d.description);
    }

    if (caps.audio_io_enabled) {
        std::printf("\nAudio Capture Devices:\n");
        for (const auto & a : avf::list_audio_devices(true)) {
            std::printf("  [%d]%s %s\n", a.index, a.is_default ? " *" : "  ", a.name);
        }
        std::printf("\nAudio Playback Devices:\n");
        for (const auto & a : avf::list_audio_devices(false)) {
            std::printf("  [%d]%s %s\n", a.index, a.is_default ? " *" : "  ", a.name);
        }
    }
    return 0;
}

std::string json_escape(const std::string & value) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string escaped;
    escaped.reserve(value.size());
    for (const char raw : value) {
        const auto ch = static_cast<unsigned char>(raw);
        switch (ch) {
        case '"': escaped += "\\\""; break;
        case '\\': escaped += "\\\\"; break;
        case '\b': escaped += "\\b"; break;
        case '\f': escaped += "\\f"; break;
        case '\n': escaped += "\\n"; break;
        case '\r': escaped += "\\r"; break;
        case '\t': escaped += "\\t"; break;
        default:
            if (ch < 0x20) {
                escaped += "\\u00";
                escaped.push_back(hex[ch >> 4]);
                escaped.push_back(hex[ch & 0x0f]);
            } else {
                escaped.push_back(raw);
            }
            break;
        }
    }
    return escaped;
}

int cmd_stt(int argc, char ** argv) {
    avf_stt_config_t cfg = avf_stt_config_default();
    std::string input_path, vad_path, denoise_path;
    bool json_out = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) cfg.model_path = argv[++i];
        else if ((a == "-i" || a == "--input") && i + 1 < argc) input_path = argv[++i];
        else if ((a == "-l" || a == "--lang") && i + 1 < argc) cfg.language = argv[++i];
        else if (a == "--backend" && i + 1 < argc) cfg.backend = parse_backend(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) cfg.threads = std::atoi(argv[++i]);
        else if (a == "--beam" && i + 1 < argc) cfg.whisper.beam_size = std::atoi(argv[++i]);
        else if (a == "--vad" && i + 1 < argc) vad_path = argv[++i];
        else if (a == "--denoise" && i + 1 < argc) denoise_path = argv[++i];
        else if (a == "--translate") cfg.whisper.translate = true;
        else if (a == "--json") json_out = true;
    }
    if (!cfg.model_path || input_path.empty()) {
        std::fprintf(stderr, "Usage: assistvoxflow stt -m <model.bin> -i <audio.wav>\n");
        return 1;
    }

    avf::STT stt(cfg);
    std::unique_ptr<avf::Denoiser> denoiser =
        denoise_path.empty() ? nullptr : std::make_unique<avf::Denoiser>(denoise_path);
    std::unique_ptr<avf::VAD> vad =
        vad_path.empty() ? nullptr : std::make_unique<avf::VAD>(vad_path);

    const auto res = stt.transcribe_file(input_path, denoiser.get(), vad.get());
    if (json_out) {
        const std::string backend = json_escape(stt.active_backend());
        const std::string language = json_escape(res.language);
        const std::string text = json_escape(res.text);
        std::printf("{\"backend\":\"%s\",\"language\":\"%s\",\"text\":\"%s\"}\n",
                    backend.c_str(), language.c_str(), text.c_str());
    } else {
        std::printf("[%s | %s] %s\n", stt.active_backend().c_str(), res.language.c_str(), res.text.c_str());
    }
    return 0;
}

int cmd_tts(int argc, char ** argv) {
    avf_tts_config_t cfg = avf_tts_config_default();
    std::string text, out_path;
    bool play = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) cfg.model_path = argv[++i];
        else if ((a == "-t" || a == "--text") && i + 1 < argc) text = argv[++i];
        else if ((a == "-o" || a == "--output") && i + 1 < argc) out_path = argv[++i];
        else if (a == "--voice" && i + 1 < argc) cfg.voice = argv[++i];
        else if ((a == "-l" || a == "--lang") && i + 1 < argc) cfg.language = argv[++i];
        else if (a == "--steps" && i + 1 < argc) cfg.steps = std::atoi(argv[++i]);
        else if (a == "--speed" && i + 1 < argc) cfg.speed = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--backend" && i + 1 < argc) cfg.backend = parse_backend(argv[++i]);
        else if (a == "--play") play = true;
    }
    if (!cfg.model_path || text.empty()) {
        std::fprintf(stderr, "Usage: assistvoxflow tts -m <model.gguf> -t \"text\" [-o out.wav] [--play]\n");
        return 1;
    }

    avf::TTS tts(cfg);
    const auto audio = tts.synthesize(text);
    std::printf("[%s] Synthesized %.2fs (%zu samples @ %d Hz)\n",
                tts.active_backend().c_str(), audio.duration_s, audio.samples.size(), audio.sample_rate);
    if (!out_path.empty()) {
        avf::save_wav(out_path, audio.samples.data(), audio.samples.size(), audio.sample_rate, audio.channels);
        std::printf("Saved: %s\n", out_path.c_str());
    }
    if (play) {
        avf_audio_stream_config_t scfg = avf_audio_stream_config_default();
        scfg.mode = AVF_AUDIO_PLAYBACK;
        scfg.playback_sample_rate = audio.sample_rate;
        scfg.playback_channels = audio.channels;
        avf_audio_stream_t * stream = nullptr;
        avf::check(avf_audio_stream_create(&scfg, &stream));
        std::unique_ptr<avf_audio_stream_t, decltype(&avf_audio_stream_free)> playback(
            stream, avf_audio_stream_free);
        const size_t capacity = avf_audio_stream_playback_available(stream);
        avf::check(avf_audio_stream_start(stream));
        const size_t channels = static_cast<size_t>(audio.channels);
        const size_t frames = audio.samples.size() / channels;
        size_t queued = 0;
        const auto stall_timeout = std::chrono::milliseconds(scfg.ring_buffer_ms + 1000);
        auto deadline = std::chrono::steady_clock::now() + stall_timeout;
        while (queued < frames) {
            size_t written = 0;
            avf::check(avf_audio_stream_write_playback(
                stream, audio.samples.data() + queued * channels, frames - queued, &written));
            queued += written;
            if (written > 0) deadline = std::chrono::steady_clock::now() + stall_timeout;
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("Audio playback stopped consuming frames");
            }
            if (queued < frames) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        while (avf_audio_stream_playback_available(stream) < capacity) {
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("Audio playback did not drain");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        // The endpoint can still have frames after the software ring is empty.
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        avf::check(avf_audio_stream_stop(stream));
    }
    return 0;
}

int cmd_denoise(int argc, char ** argv) {
    std::string model_path, in_path, out_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-i" || a == "--input") && i + 1 < argc) in_path = argv[++i];
        else if ((a == "-o" || a == "--output") && i + 1 < argc) out_path = argv[++i];
    }
    if (model_path.empty() || in_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "Usage: assistvoxflow denoise -m <gtcrn.safetensors> -i <in.wav> -o <out.wav>\n");
        return 1;
    }
    avf::Denoiser denoiser(model_path);
    const auto raw = avf::load_audio(in_path, 16000, 1);
    const auto clean = denoiser.denoise_offline(raw.samples.data(), raw.samples.size());
    avf::save_wav(out_path, clean.samples.data(), clean.samples.size(), clean.sample_rate, 1);
    std::printf("Denoised %.2fs -> %s\n", clean.duration_s, out_path.c_str());
    return 0;
}

int cmd_vad(int argc, char ** argv) {
    avf_vad_config_t cfg = avf_vad_config_default();
    std::string in_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) cfg.model_path = argv[++i];
        else if ((a == "-i" || a == "--input") && i + 1 < argc) in_path = argv[++i];
        else if (a == "--threshold" && i + 1 < argc) cfg.threshold = static_cast<float>(std::atof(argv[++i]));
    }
    if (!cfg.model_path || in_path.empty()) {
        std::fprintf(stderr, "Usage: assistvoxflow vad -m <silero.bin> -i <in.wav> [--threshold 0.5]\n");
        return 1;
    }
    avf::VAD vad(cfg);
    const auto raw = avf::load_audio(in_path, 16000, 1);
    const bool speech = vad.detect(raw.samples.data(), raw.samples.size());
    std::printf("speech=%s (samples=%zu, duration=%.2fs)\n",
                speech ? "true" : "false", raw.samples.size(), raw.duration_s);
    return 0;
}

int cmd_live(int argc, char ** argv) {
    avf_session_config_t cfg = avf_session_config_default();
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--stt" && i + 1 < argc) cfg.stt.model_path = argv[++i];
        else if (a == "--tts" && i + 1 < argc) cfg.tts.model_path = argv[++i];
        else if (a == "--vad" && i + 1 < argc) cfg.vad.model_path = argv[++i];
        else if (a == "--denoise" && i + 1 < argc) cfg.denoiser.model_path = argv[++i];
        else if (a == "--lang" && i + 1 < argc) cfg.stt.language = argv[++i];
        else if (a == "--backend" && i + 1 < argc) cfg.stt.backend = parse_backend(argv[++i]);
        else if (a == "--no-aec3") cfg.audio_proc.enable_aec3 = false;
        else if (a == "--no-agc2") cfg.audio_proc.enable_agc2 = false;
    }
    if (!cfg.stt.model_path) {
        std::fprintf(stderr, "Usage: assistvoxflow live --stt <whisper.bin> [--vad <silero.bin>] [--denoise <gtcrn>]\n");
        return 1;
    }

    cfg.on_speech_state = [](bool speaking, void *) {
        std::printf(speaking ? "[VAD] Speech start...\n" : "[VAD] Speech end.\n");
        std::fflush(stdout);
    };
    cfg.on_utterance = [](const avf_stt_result_t * res, const float *, size_t n, void *) {
        std::printf("[STT %.2fs] %s\n", static_cast<float>(n) / 16000.0f, res->text ? res->text : "");
        std::fflush(stdout);
    };
    cfg.on_error = [](avf_status_t st, const char * msg, void *) {
        std::fprintf(stderr, "[ERROR %s] %s\n", avf_status_string(st), msg ? msg : "");
    };

    avf::Session session(cfg);
    std::signal(SIGINT, handle_sigint);
    session.start();
    std::printf("Listening (Ctrl+C to stop)...\n");
    while (!g_stop_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    session.stop();
    std::printf("\nStopped.\n");
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    const std::string cmd = argv[1];
    try {
        if (cmd == "--version") { std::puts(avf::version()); return 0; }
        if (cmd == "info") return cmd_info();
        if (cmd == "stt") return cmd_stt(argc, argv);
        if (cmd == "tts") return cmd_tts(argc, argv);
        if (cmd == "denoise") return cmd_denoise(argc, argv);
        if (cmd == "vad") return cmd_vad(argc, argv);
        if (cmd == "live") return cmd_live(argc, argv);
        if (cmd == "-h" || cmd == "--help") { print_usage(); return 0; }
        std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
        print_usage();
        return 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 2;
    }
}
