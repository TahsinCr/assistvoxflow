#include "assistvoxflow/assistvoxflow.h"
#include "models/supertonic/chunk_audio_master.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <thread>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

bool all_finite(const float * data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

double rms_dbfs(const float * data, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += static_cast<double>(data[i]) * static_cast<double>(data[i]);
    }
    const double rms = std::sqrt(sum / static_cast<double>(n > 0 ? n : 1));
    return 20.0 * std::log10(rms > 1e-9 ? rms : 1e-9);
}

} // namespace

int main() {
    // Filter state survives split PCM blocks. RMS leveling has its own
    // chunk policy, so disable it when checking filter equivalence.
    {
        using tts_cpp::supertonic::detail::ChunkAudioMaster;
        std::vector<float> input(2048);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = 1.1f * std::sin(static_cast<float>(i) * 0.042f) + 0.04f;
        }
        auto whole = input;
        ChunkAudioMaster{}.process(whole, false, 44100);
        ChunkAudioMaster split;
        std::vector<float> left(input.begin(), input.begin() + 511);
        std::vector<float> right(input.begin() + 511, input.end());
        split.process(left, false, 44100);
        split.process(right, false, 44100);
        left.insert(left.end(), right.begin(), right.end());
        CHECK(whole == left);
        CHECK(all_finite(whole.data(), whole.size()));
        for (const float sample : whole) CHECK(std::abs(sample) <= 0.98f);
    }

    avf_tts_config_t cfg = avf_tts_config_default();
    CHECK(cfg.struct_size == sizeof(avf_tts_config_t));
    CHECK(cfg.stream_chunk_tokens > 0);
    CHECK(cfg.stream_first_chunk_tokens > 0);
    CHECK(cfg.stream_min_chunk_tokens > 0);

    avf_tts_t * tts = nullptr;
    CHECK(avf_tts_create(nullptr, &tts) == AVF_ERR_INVALID_ARG);
    CHECK(avf_tts_create(&cfg, nullptr) == AVF_ERR_INVALID_ARG);
    CHECK(avf_tts_create(&cfg, &tts) == AVF_ERR_INVALID_ARG);

    cfg.model_path = "/tmp/nonexistent_supertonic_model.gguf";
    CHECK(avf_tts_create(&cfg, &tts) == AVF_ERR_NOT_FOUND);
    CHECK(tts == nullptr);

#ifdef AVF_SUPERTONIC_TEST_MODEL
    if (std::filesystem::exists(AVF_SUPERTONIC_TEST_MODEL)) {
        cfg = avf_tts_config_default();
        cfg.model_path = AVF_SUPERTONIC_TEST_MODEL;
        cfg.language = "tr";
        cfg.voice = "F4";
        cfg.steps = 5;
        cfg.speed = 1.05f;
        cfg.backend = AVF_BACKEND_CPU;
        cfg.threads = 4;
        cfg.stream_first_chunk_tokens = 36;
        cfg.stream_chunk_tokens = 80;
        cfg.stream_min_chunk_tokens = 25;
        cfg.stream_chunk_tolerance_pct = 0;
        cfg.stream_adaptive = true;
        cfg.prewarm = true;

        CHECK(avf_tts_create(&cfg, &tts) == AVF_OK);
        CHECK(tts != nullptr);
        const char * be = avf_tts_active_backend(tts);
        CHECK(be != nullptr && std::strlen(be) > 0);

        // A rejected duration must leave the handle reusable.
        auto safety_options = avf_tts_runtime_options_default();
        safety_options.speed = std::numeric_limits<float>::infinity();
        CHECK(avf_tts_set_options(tts, &safety_options) == AVF_ERR_INVALID_ARG);
        safety_options = avf_tts_runtime_options_default();
        safety_options.voice = "missing-test-voice";
        CHECK(avf_tts_set_options(tts, &safety_options) == AVF_ERR_INVALID_ARG);
        safety_options.voice = nullptr;
        safety_options.speed = 1.0e-6f;
        CHECK(avf_tts_set_options(tts, &safety_options) == AVF_OK);
        avf_audio_buffer_t batch{};
        CHECK(avf_tts_synthesize(tts, "Merhaba dünya.", &batch) == AVF_ERR_RUNTIME);
        CHECK(batch.samples == nullptr);
        safety_options.speed = cfg.speed;
        CHECK(avf_tts_set_options(tts, &safety_options) == AVF_OK);

        // 1. Batch synthesis
        CHECK(avf_tts_synthesize(tts, "Merhaba dünya, yerel ses testi.", &batch) == AVF_OK);
        CHECK(batch.sample_rate > 0);
        CHECK(batch.n_samples > 0);
        CHECK(batch.duration_s > 0.3f);
        CHECK(all_finite(batch.samples, batch.n_samples));
        const double batch_db = rms_dbfs(batch.samples, batch.n_samples);
        std::printf("SupertonicTTS batch [%s]: %.2fs @ %d Hz | RMS=%.1f dBFS\n",
                    be, batch.duration_s, batch.sample_rate, batch_db);
        CHECK(batch_db > -45.0);
        avf_audio_buffer_free(&batch);

        // 2. Multi-chunk streaming synthesis
        struct StreamCtx {
            int chunks = 0;
            int expected_idx = 0;
            bool saw_last = false;
            size_t total_samples = 0;
            avf_tts_t * handle = nullptr;
            bool cancel_on_first = false;
        } sctx;
        sctx.handle = tts;

        const char * multi_text =
            "Dr. Kaya, “Hazır mısınız?” diye sordu. Bugün hava çok güzel görünüyor, "
            "bu yüzden dışarı çıkacağız. Ardından akış performansını kontrol edeceğiz.";
        auto cb = [](const float * samples, size_t n_samples, int32_t sr,
                     int32_t chunk_index, bool is_last, void * ud) {
            auto * ctx = static_cast<StreamCtx *>(ud);
            CHECK(sr > 0);
            CHECK(samples != nullptr && n_samples > 0);
            CHECK(all_finite(samples, n_samples));
            CHECK(chunk_index == ctx->expected_idx);
            CHECK(!ctx->saw_last);
            ctx->expected_idx += 1;
            ctx->chunks += 1;
            ctx->total_samples += n_samples;
            if (is_last) ctx->saw_last = true;
            if (chunk_index == 0 && ctx->handle) {
                const auto options = avf_tts_runtime_options_default();
                CHECK(avf_tts_set_options(ctx->handle, &options) == AVF_ERR_RUNTIME);
            }
            if (ctx->cancel_on_first && chunk_index == 0 && ctx->handle) {
                avf_tts_cancel(ctx->handle);
            }
        };

        CHECK(avf_tts_synthesize_stream(tts, multi_text, cb, &sctx) == AVF_OK);
        std::printf("SupertonicTTS stream: chunks=%d samples=%zu\n", sctx.chunks, sctx.total_samples);
        CHECK(sctx.chunks >= 2);
        CHECK(sctx.saw_last);
        CHECK(sctx.total_samples > 20000);

        // 3. Runtime options mutation (zero reload)
        avf_tts_runtime_options_t ropts = avf_tts_runtime_options_default();
        ropts.speed = 1.15f;
        ropts.steps = 4;
        CHECK(avf_tts_set_options(tts, &ropts) == AVF_OK);
        avf_audio_buffer_t fast{};
        CHECK(avf_tts_synthesize(tts, "Hızlı mod testi.", &fast) == AVF_OK);
        CHECK(fast.n_samples > 0 && all_finite(fast.samples, fast.n_samples));
        avf_audio_buffer_free(&fast);

        // 4. Mid-stream cancellation should stop after chunk 0 without crashing
        StreamCtx cctx;
        cctx.handle = tts;
        cctx.cancel_on_first = true;
        const avf_status_t cst = avf_tts_synthesize_stream(tts, multi_text, cb, &cctx);
        CHECK(cst == AVF_ERR_CANCELLED);
        CHECK(cctx.chunks == 1);

        struct PollState { int polls = 0; int chunks = 0; } polled;
        auto count_pcm = [](const float *, size_t, int32_t, int32_t, bool, void * data) {
            ++static_cast<PollState *>(data)->chunks;
        };
        auto cancel_before_chunk = [](void * data) {
            return ++static_cast<PollState *>(data)->polls == 6;
        };
        CHECK(avf_tts_synthesize_stream_polled(tts, multi_text, count_pcm, cancel_before_chunk,
                                              &polled) == AVF_ERR_CANCELLED);
        CHECK(polled.polls == 6 && polled.chunks == 0);

        ropts.stream_chunk_tokens = 80;
        ropts.stream_first_chunk_tokens = 75;
        ropts.stream_min_chunk_tokens = 30;
        ropts.stream_max_chunk_tokens = 16;
        ropts.stream_adaptive = 0;
        CHECK(avf_tts_set_options(tts, &ropts) == AVF_OK);
        StreamCtx capped;
        CHECK(avf_tts_synthesize_stream(tts, "Bugün yeni bir ses testi yapıyoruz.", cb, &capped) == AVF_OK);
        CHECK(capped.chunks >= 3 && capped.saw_last);

        const auto synthesize_on_worker = [tts] {
            avf_audio_buffer_t result{};
            CHECK(avf_tts_synthesize(tts, "Merhaba dünya.", &result) == AVF_OK);
            CHECK(result.n_samples > 0 && all_finite(result.samples, result.n_samples));
            std::vector<float> pcm(result.samples, result.samples + result.n_samples);
            avf_audio_buffer_free(&result);
            return pcm;
        };
        // Exercise both lifetimes: a worker exits before the backend is
        // freed, and another worker keeps its TLS slot alive across teardown.
        auto first_worker = std::async(std::launch::async, synthesize_on_worker);
        const auto expected_pcm = first_worker.get();
        std::promise<std::vector<float>> completed;
        auto worker_pcm = completed.get_future();
        std::promise<void> backend_freed;
        auto wait_for_free = backend_freed.get_future();
        std::thread persistent_worker([&] {
            completed.set_value(synthesize_on_worker());
            wait_for_free.wait();
        });
        CHECK(worker_pcm.get() == expected_pcm);
        avf_tts_free(tts);
        backend_freed.set_value();
        persistent_worker.join();
    }
#endif

    std::printf("Supertonic TTS C99 tests PASSED.\n");
    return 0;
}
