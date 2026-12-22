#include "assistvoxflow/assistvoxflow.h"
#include "audio/audio_internal.hpp"
#include "core/error.hpp"
#include "core/model_manager.hpp"
#include "core/pcm_validation.hpp"
#include "models/denoiser_internal.hpp"
#include "models/stt_window.hpp"
#include "models/tts_internal.hpp"
#include "pipeline/stt_work_queue.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
struct SessionCall {
    enum class Path { stt, capture, synthesis };
    static thread_local const SessionCall * current;
    const avf_session_t * session;
    const Path path;
    const SessionCall * previous;
    explicit SessionCall(const avf_session_t * owner, Path active_path)
        : session(owner), path(active_path), previous(current) { current = this; }
    ~SessionCall() { current = previous; }

    static bool contains(const avf_session_t * session, bool include_stt = true) {
        for (auto * call = current; call; call = call->previous) {
            if (call->session == session && (include_stt || call->path != Path::stt)) return true;
        }
        return false;
    }
};
thread_local const SessionCall * SessionCall::current = nullptr;
} // namespace

struct avf_session {
    static constexpr int32_t max_utterance_limit_ms = 30000;
    static constexpr int32_t max_pre_roll_ms = 2000;
    static constexpr size_t kFrame10ms = 160;
    static constexpr size_t kVadWindow = 512;
    // Allow the last analysis window and the capture/denoiser tail at stop.
    static constexpr size_t max_final_samples = max_utterance_limit_ms * 16u + 2 * kVadWindow;
    static_assert(max_final_samples <= assistvoxflow::stt::balbal_max_single_pass_samples,
                  "Every queued utterance must fit a Balbal replay");

    avf_session_config_t cfg{};

    avf_stt_t * stt = nullptr;
    avf_stt_stream_t * stt_stream = nullptr;
    avf_tts_t * tts = nullptr;
    avf_vad_t * vad = nullptr;
    avf_denoiser_t * denoiser = nullptr;
    avf_audio_proc_t * audio_proc = nullptr;
    avf_audio_proc_t * post_agc_proc = nullptr;
    avf_audio_stream_t * audio_stream = nullptr;
    avf_resampler_t * tts_resampler = nullptr;
    int32_t tts_resampler_in_sr = 0;
    int32_t playback_sample_rate = 0;
    avf_resampler_t * aec_ref_resampler = nullptr;
    int32_t aec_ref_resampler_in_sr = 0;
    std::vector<float> aec_ref_scratch;

    enum class SessionState { Created, Starting, Running, Stopping, Stopped, Faulted };
    std::atomic<SessionState> state{SessionState::Created};
    std::atomic<bool> tts_synthesizing{false};
    std::atomic<bool> tts_interrupting{false};
    std::thread worker;
    std::mutex lifecycle_mutex;
    std::mutex proc_mutex;
    std::mutex tts_mutex;
    std::mutex playback_control_mutex;
    std::atomic<uint64_t> playback_generation{0};
    assistvoxflow::pipeline::SttWorkQueue::Context capture_context{};
    assistvoxflow::pipeline::SttWorkQueue::Context inference_context{};

    // Async live STT worker
    std::thread stt_worker;
    std::mutex stt_mu;
    std::condition_variable stt_cv;
    bool stt_worker_active = false;
    bool stt_worker_failed = false;
    size_t submitted_utterance_samples = 0;
    size_t trailing_silence_samples = 0;
    bool stt_worker_stop = false;
    assistvoxflow::pipeline::SttWorkQueue stt_work{max_final_samples};

    bool is_assistant_output_active() const {
        if (tts_interrupting.load(std::memory_order_acquire)) return false;
        if (tts_synthesizing.load(std::memory_order_acquire)) return true;
        return audio_stream && (assistvoxflow::audio::stream_playback_queued_frames(audio_stream) > 0 ||
                                assistvoxflow::audio::stream_playback_tail_active(audio_stream));
    }

    void interrupt_playback_locked() {
        tts_interrupting.store(true, std::memory_order_release);
        tts_synthesizing.store(false, std::memory_order_release);
        avf_audio_stream_set_playback_expected(audio_stream, false);
        if (tts) avf_tts_cancel(tts);
        if (audio_stream) avf_audio_stream_clear_playback(audio_stream);
        tts_interrupting.store(false, std::memory_order_release);
    }

    void interrupt_for_confirmed_text(const char * text) {
        if (!text || !text[0] || !cfg.enable_barge_in ||
            cfg.barge_in_strategy != AVF_BARGE_IN_STT_CONFIRMED || inference_context.playback == 0) return;
        const std::lock_guard<std::mutex> lock(playback_control_mutex);
        if (playback_generation.load(std::memory_order_relaxed) == inference_context.playback &&
            is_assistant_output_active()) {
            interrupt_playback_locked();
        }
    }

    std::mutex hint_mutex;
    uint64_t last_hint_utterance = 0;
    std::string last_partial_hint;

    // 10 ms frame / VAD segmentation state (16 kHz)
    struct PreRollRing {
        std::vector<float> buf;
        size_t head = 0;
        size_t count = 0;

        void push(const float * samples, size_t n, size_t max_cap) {
            if (max_cap == 0 || n == 0) return;
            if (buf.size() != max_cap) {
                buf.assign(max_cap, 0.0f);
                head = 0;
                count = 0;
            }
            if (n >= max_cap) {
                std::copy_n(samples + (n - max_cap), max_cap, buf.begin());
                head = 0;
                count = max_cap;
                return;
            }
            const size_t tail = (head + count) % max_cap;
            const size_t first = std::min(n, max_cap - tail);
            std::copy_n(samples, first, buf.data() + tail);
            std::copy_n(samples + first, n - first, buf.data());
            const size_t retained = std::min(count + n, max_cap);
            const size_t overwritten = count + n - retained;
            if (overwritten > 0) head = (head + overwritten) % max_cap;
            count = retained;
        }

        void copy_to(std::vector<float> & dst) const {
            dst.resize(count);
            if (count == 0) return;
            const size_t first = std::min(count, buf.size() - head);
            std::memcpy(dst.data(), buf.data() + head, first * sizeof(float));
            if (count > first) {
                std::memcpy(dst.data() + first, buf.data(), (count - first) * sizeof(float));
            }
        }

        void clear() {
            head = 0;
            count = 0;
        }
    };

    struct PcmFifo {
        std::vector<float> buf;
        size_t head = 0;

        void push(const float * src, size_t n) {
            if (n > 0) buf.insert(buf.end(), src, src + n);
        }

        size_t size() const { return buf.size() - head; }
        const float * data() const { return buf.data() + head; }

        void consume(size_t n) {
            head += n;
            if (head >= buf.size()) {
                buf.clear();
                head = 0;
            } else if (head >= 8192) {
                const size_t rem = buf.size() - head;
                std::memmove(buf.data(), buf.data() + head, rem * sizeof(float));
                buf.resize(rem);
                head = 0;
            }
        }
    };

    std::array<float, kFrame10ms> capture_tail{};
    size_t capture_tail_size = 0;
    PcmFifo vad_fifo;
    PcmFifo stt_fifo;
    PcmFifo post_agc_in_fifo;
    PcmFifo aec_ref_fifo;
    PreRollRing pre_roll_ring;
    std::vector<float> utterance_buf;
    std::array<float, kFrame10ms + 256> denoise_scratch{};
    std::vector<float> pending_speech_buf;
    bool in_speech = false;
    int32_t silence_ms = 0;
    int32_t speech_ms = 0;
    int32_t pending_speech_ms = 0;
    int32_t pending_silence_frames = 0;
    int32_t silent_frames = 0;
    int32_t barge_in_speech_ms = 0;
    float base_vad_threshold = 0.5f;
    float noise_rms_ema = 0.0f;
    float noise_prob_ema = 0.0f;
    bool noise_floor_init = false;
    std::atomic<float> last_vad_prob{0.0f};

    static bool ends_with_continuation_hint(const std::string & raw) {
        size_t end = raw.size();
        while (end > 0 && std::isspace(static_cast<unsigned char>(raw[end - 1]))) --end;
        if (end == 0) return false;
        const char last_ch = raw[end - 1];
        if (last_ch == ',' || last_ch == ';' || last_ch == ':') return true;
        size_t start = end;
        while (start > 0 && !std::isspace(static_cast<unsigned char>(raw[start - 1]))) --start;
        std::string w;
        w.reserve(end - start);
        for (size_t i = start; i < end; ++i) {
            w.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
        }
        return w == "ve" || w == "ama" || w == "fakat" || w == "ancak" || w == "ya" ||
               w == "and" || w == "but" || w == "because" || w == "or" || w == "so" ||
               w == "\xc3\xa7\xc3\xbcnk\xc3\xbc"; // "çünkü"
    }

    void run_stt_final_sync(const std::vector<float> & utt_pcm, bool replay = false) {
        avf_stt_result_t res{};
        const std::unique_ptr<avf_stt_result_t, decltype(&avf_stt_result_free)> result(
            &res, avf_stt_result_free);
        auto status = AVF_OK;
        if (stt_stream && !replay) {
            status = avf_stt_stream_flush(stt_stream, &res);
            if (status != AVF_OK && stt && !utt_pcm.empty()) {
                report_error(status);
                avf_stt_result_free(&res);
                res = {};
                replay = true;
            }
        }
        if ((!stt_stream || replay) && stt && !utt_pcm.empty()) {
            if (stt_stream) avf_stt_stream_reset(stt_stream);
            status = avf_stt_transcribe_pcm(stt, utt_pcm.data(), utt_pcm.size(), &res);
            if (status == AVF_OK) {
                interrupt_for_confirmed_text(res.text);
                if (replay && stt_stream) {
                    const char * text = res.text ? res.text : "";
                    if (cfg.on_partial_transcript) cfg.on_partial_transcript(text, "", true, cfg.user_data);
                    else if (cfg.stt_stream.on_transcript) {
                        cfg.stt_stream.on_transcript(text, "", true, cfg.stt_stream.user_data);
                    }
                }
            }
        }
        if (status == AVF_OK && cfg.on_utterance) {
            cfg.on_utterance(&res, utt_pcm.data(), utt_pcm.size(), cfg.user_data);
        }
        report_error(status);
        std::lock_guard<std::mutex> hlk(hint_mutex);
        last_partial_hint.clear();
    }

    void enqueue_stt_pcm(const float * pcm, size_t n) {
        if (!stt_stream || !pcm || n == 0) return;
        {
            std::lock_guard<std::mutex> lk(stt_mu);
            if (stt_worker_failed) return;
            if (stt_worker_active) {
                if (stt_work.push_partial(pcm, n, capture_context)) stt_cv.notify_one();
                return;
            }
        }
        inference_context = capture_context;
        report_error(avf_stt_stream_push_pcm(stt_stream, pcm, n));
    }

    void enqueue_stt_remainder() {
        if (utterance_buf.size() == submitted_utterance_samples) return;
        enqueue_stt_pcm(utterance_buf.data() + submitted_utterance_samples,
                        utterance_buf.size() - submitted_utterance_samples);
        submitted_utterance_samples = utterance_buf.size();
    }

    void enqueue_stt_final(std::vector<float> utt_pcm) {
        submitted_utterance_samples = 0;
        trailing_silence_samples = 0;
        if (!stt && !stt_stream) return;
        bool async = false;
        {
            std::lock_guard<std::mutex> lk(stt_mu);
            if (stt_worker_failed) return;
            if (stt_worker_active) {
                stt_work.push_final(std::move(utt_pcm), capture_context);
                async = true;
            }
        }
        if (async) {
            stt_cv.notify_one();
        } else {
            inference_context = capture_context;
            run_stt_final_sync(utt_pcm);
        }
    }

    template<class Worker>
    void run_worker(SessionCall::Path path, Worker && run) noexcept {
        const SessionCall call(this, path);
        try {
            run();
            return;
        } catch (const std::exception & error) {
            worker_failed(path, error.what());
        } catch (...) {
            worker_failed(path, "Unknown exception in session worker");
        }
    }

    void worker_failed(SessionCall::Path path, const char * detail) noexcept {
        if (path == SessionCall::Path::stt) {
            const std::lock_guard<std::mutex> lock(stt_mu);
            stt_worker_active = false;
            stt_worker_stop = true;
            stt_worker_failed = true;
            stt_work.clear();
        }
        auto expected = SessionState::Running;
        state.compare_exchange_strong(expected, SessionState::Faulted, std::memory_order_acq_rel);
        try {
            if (cfg.on_error) cfg.on_error(AVF_ERR_RUNTIME, detail, cfg.user_data);
        } catch (...) {
        }
    }

    void stt_worker_loop() {
        using Kind = assistvoxflow::pipeline::SttWorkQueue::Kind;
        uint64_t replay_utterance = 0;
        for (;;) {
            assistvoxflow::pipeline::SttWorkQueue::Work work{};
            {
                std::unique_lock<std::mutex> lk(stt_mu);
                stt_cv.wait(lk, [&]() { return stt_worker_stop || !stt_work.empty(); });
                if (stt_work.empty()) break;
                work = stt_work.pop();
            }
            inference_context = work.context;
            if (work.kind == Kind::Reset) {
                replay_utterance = 0;
                if (stt_stream) avf_stt_stream_reset(stt_stream);
                report_error(assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Live STT queue full; utterance discarded"));
                std::lock_guard<std::mutex> lk(hint_mutex);
                last_partial_hint.clear();
            } else if (work.kind == Kind::Partial) {
                if (replay_utterance == work.context.utterance) continue;
                const auto status = avf_stt_stream_push_pcm(stt_stream, work.pcm.data(), work.pcm.size());
                if (status != AVF_OK) {
                    replay_utterance = work.context.utterance;
                    report_error(status);
                    avf_stt_stream_reset(stt_stream);
                }
            } else {
                run_stt_final_sync(work.pcm, work.replay || replay_utterance == work.context.utterance);
                replay_utterance = 0;
            }
        }
    }

    void push_capture(const float * samples_16k_f32, size_t n_samples) {
        constexpr size_t frame_size = kFrame10ms;
        if (capture_tail_size > 0) {
            const size_t take = std::min(n_samples, frame_size - capture_tail_size);
            std::copy_n(samples_16k_f32, take, capture_tail.data() + capture_tail_size);
            capture_tail_size += take;
            samples_16k_f32 += take;
            n_samples -= take;
            if (capture_tail_size < frame_size) return;
            capture_tail_size = 0;
            process_10ms_frame(capture_tail.data());
        }
        while (n_samples >= frame_size) {
            process_10ms_frame(samples_16k_f32);
            samples_16k_f32 += frame_size;
            n_samples -= frame_size;
        }
        std::copy_n(samples_16k_f32, n_samples, capture_tail.data());
        capture_tail_size = n_samples;
    }

    avf_status_t finish_capture() {
        if (capture_tail_size != 0) {
            std::fill(capture_tail.begin() + capture_tail_size, capture_tail.end(), 0.0f);
            process_10ms_frame(capture_tail.data(), capture_tail_size);
            capture_tail_size = 0;
        }
#ifdef AVF_HAS_GTCRN
        if (denoiser) {
            assistvoxflow::audio::DenoiserTail tail;
            size_t count = 0;
            const auto status = avf_denoiser_flush_pcm(denoiser, tail.data(), tail.size(), &count);
            if (status != AVF_OK) {
                // The active utterance cannot be finalized with missing PCM.
                char detail[2048];
                std::snprintf(detail, sizeof(detail), "%s", avf_last_error());
                const bool was_speaking = in_speech;
                (void)reset_capture();
                if (was_speaking && cfg.on_speech_state) cfg.on_speech_state(false, cfg.user_data);
                return assistvoxflow::core::fail(status, detail);
            }
            queue_denoised_pcm(tail.data(), count, true);
            process_ready_windows();
        }
#endif
        if (in_speech) {
            if (stt_fifo.size() != 0) {
                utterance_buf.insert(utterance_buf.end(), stt_fifo.data(), stt_fifo.data() + stt_fifo.size());
            }
            enqueue_stt_remainder();
            in_speech = false;
            if (cfg.on_speech_state) cfg.on_speech_state(false, cfg.user_data);
            enqueue_stt_final(std::move(utterance_buf));
        }
        return reset_capture(denoiser != nullptr);
    }

    avf_status_t reset_capture(bool denoiser_already_reset = false) {
        in_speech = false;
        submitted_utterance_samples = 0;
        trailing_silence_samples = 0;
        capture_tail_size = 0;
        utterance_buf.clear();
        pending_speech_buf.clear();
        pre_roll_ring.clear();
        vad_fifo = {};
        stt_fifo = {};
        post_agc_in_fifo = {};
        aec_ref_fifo = {};
        silence_ms = speech_ms = pending_speech_ms = pending_silence_frames = silent_frames = barge_in_speech_ms = 0;
        noise_rms_ema = noise_prob_ema = 0;
        noise_floor_init = false;
        last_vad_prob.store(0, std::memory_order_relaxed);
        if (aec_ref_resampler) avf_resampler_reset(aec_ref_resampler);
        avf_status_t status = AVF_OK;
        if (vad && (status = avf_vad_reset(vad)) != AVF_OK) return status;
        if (denoiser && !denoiser_already_reset &&
            (status = avf_denoiser_reset(denoiser)) != AVF_OK) return status;
        if (audio_proc && (status = avf_audio_proc_reset(audio_proc)) != AVF_OK) return status;
        if (post_agc_proc) return avf_audio_proc_reset(post_agc_proc);
        return AVF_OK;
    }

    void report_error(avf_status_t status) const {
        if (status != AVF_OK && cfg.on_error) cfg.on_error(status, avf_last_error(), cfg.user_data);
    }

    void pump_post_agc(bool finish = false) {
        while (post_agc_in_fifo.size() >= kFrame10ms || (finish && post_agc_in_fifo.size() != 0)) {
            const size_t count = std::min(kFrame10ms, post_agc_in_fifo.size());
            std::array<float, kFrame10ms> input;
            std::array<float, kFrame10ms> output{};
            const float * frame = post_agc_in_fifo.data();
            if (count < kFrame10ms) {
                std::copy_n(frame, count, input.data());
                std::fill(input.begin() + count, input.end(), 0.0f);
                frame = input.data();
            }
            const auto post_st = avf_audio_proc_process_capture(post_agc_proc, frame, kFrame10ms, output.data());
            if (post_st == AVF_OK) {
                frame = output.data();
            } else {
                report_error(post_st);
            }
            vad_fifo.push(frame, count);
            stt_fifo.push(frame, count);
            post_agc_in_fifo.consume(count);
        }
    }

    void queue_denoised_pcm(const float * pcm, size_t count, bool finish = false) {
        if (!assistvoxflow::core::valid_speech_pcm(pcm, count)) {
            throw std::runtime_error("Denoiser output exceeded the session PCM range");
        }
        if (post_agc_proc) {
            post_agc_in_fifo.push(pcm, count);
            pump_post_agc(finish);
            return;
        }
        if (cfg.denoise_mode != AVF_DENOISE_STT_ONLY) vad_fifo.push(pcm, count);
        if (cfg.denoise_mode != AVF_DENOISE_VAD_ONLY) stt_fifo.push(pcm, count);
    }

    void drain_render_tap() {
        if (!audio_proc || !audio_stream) return;
        std::array<float, 2048> tap;
        const auto channels = static_cast<size_t>(cfg.audio_stream.playback_channels);
        if (channels == 0 || channels > tap.size()) return;
        const size_t capacity = tap.size() / channels;
        for (;;) {
            const size_t frames = assistvoxflow::audio::read_stream_render_tap(audio_stream, tap.data(), capacity);
            if (frames == 0) break;
            if (channels > 1) {
                for (size_t frame = 0; frame < frames; ++frame) {
                    float sum = 0.0f;
                    for (size_t channel = 0; channel < channels; ++channel) {
                        sum += tap[frame * channels + channel];
                    }
                    tap[frame] = sum / static_cast<float>(channels);
                }
            }
            analyze_render_pcm(tap.data(), frames, playback_sample_rate);
            if (frames < capacity) break;
        }
    }

    void analyze_render_pcm(const float * samples, size_t n_frames, int32_t sample_rate) {
        if (!audio_proc || !samples || n_frames == 0 || sample_rate <= 0) return;
        const SessionCall call(this, SessionCall::Path::capture);
        std::lock_guard<std::mutex> lk(proc_mutex);
        if (sample_rate == 16000) {
            aec_ref_fifo.push(samples, n_frames);
        } else {
            if (!aec_ref_resampler || aec_ref_resampler_in_sr != sample_rate) {
                avf_resampler_config_t rcfg = avf_resampler_config_default();
                rcfg.in_sample_rate = sample_rate;
                rcfg.out_sample_rate = 16000;
                rcfg.in_channels = 1;
                rcfg.out_channels = 1;
                rcfg.quality = AVF_RESAMPLE_SINC;
                avf_resampler_t * next_r = nullptr;
                const auto r_st = avf_resampler_create(&rcfg, &next_r);
                if (r_st == AVF_OK) {
                    avf_resampler_free(aec_ref_resampler);
                    aec_ref_resampler = next_r;
                    aec_ref_resampler_in_sr = sample_rate;
                } else {
                    report_error(r_st);
                }
            }
            if (aec_ref_resampler && aec_ref_resampler_in_sr == sample_rate) {
                const size_t cap = (n_frames * 16000) / static_cast<size_t>(sample_rate) + 64;
                if (aec_ref_scratch.size() < cap) aec_ref_scratch.resize(cap);
                size_t written = 0;
                const auto proc_st = avf_resampler_process(aec_ref_resampler, samples, n_frames,
                                                           aec_ref_scratch.data(), cap, &written);
                if (proc_st == AVF_OK && written > 0) {
                    aec_ref_fifo.push(aec_ref_scratch.data(), written);
                } else if (proc_st != AVF_OK) {
                    report_error(proc_st);
                }
            }
        }
        while (aec_ref_fifo.size() >= kFrame10ms) {
            const auto aec_st = avf_audio_proc_analyze_render(audio_proc, aec_ref_fifo.data(), kFrame10ms);
            if (aec_st != AVF_OK) report_error(aec_st);
            aec_ref_fifo.consume(kFrame10ms);
        }
    }

    std::atomic<uint64_t> processed_pcm_samples{0};
    std::atomic<uint64_t> utterances_completed{0};
    std::atomic<double> last_vad_ms{0.0};
    std::atomic<double> last_denoise_ms{0.0};
    std::atomic<double> last_stt_ms{0.0};
    std::atomic<double> last_end_to_end_ms{0.0};
    std::atomic<int64_t> stream_samples_seen{0};

    void emit_vad_event(avf_vad_event_type_t type, float prob, bool speaking, int32_t sil_ms, int32_t sp_ms) {
        if (!cfg.on_vad_event) return;
        avf_vad_event_t ev{};
        ev.struct_size = sizeof(ev);
        ev.type = type;
        ev.speech_prob = prob;
        ev.is_speaking = speaking;
        ev.silence_duration_ms = sil_ms;
        ev.speech_duration_ms = sp_ms;
        ev.timestamp_ms = (stream_samples_seen.load(std::memory_order_relaxed) * 1000) / 16000;
        cfg.on_vad_event(&ev, cfg.user_data);
    }

    void process_10ms_frame(const float * frame_16k, size_t valid_samples = kFrame10ms) {
        std::array<float, kFrame10ms> clean_frame{};
        const float * cur = frame_16k;

        if (audio_proc) {
            const auto ap_st = avf_audio_proc_process_capture(audio_proc, cur, kFrame10ms, clean_frame.data());
            if (ap_st == AVF_OK) {
                cur = clean_frame.data();
            } else {
                report_error(ap_st);
            }
        }

        const int64_t frame_ts_ms = (stream_samples_seen.load(std::memory_order_relaxed) * 1000) / 16000;
        stream_samples_seen.fetch_add(static_cast<int64_t>(valid_samples), std::memory_order_relaxed);

        if (denoiser) {
            const auto dn_t0 = std::chrono::steady_clock::now();
            size_t written = 0;
            const auto status = avf_denoiser_process_pcm(denoiser, cur, valid_samples,
                                         denoise_scratch.data(), denoise_scratch.size(), &written);
            last_denoise_ms.store(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - dn_t0).count(), std::memory_order_relaxed);
            if (status != AVF_OK) {
                report_error(status);
                return;
            }
            if (cfg.on_processed_pcm && written > 0) {
                cfg.on_processed_pcm(denoise_scratch.data(), written, frame_ts_ms, cfg.user_data);
            }
            processed_pcm_samples.fetch_add(written, std::memory_order_relaxed);
            queue_denoised_pcm(denoise_scratch.data(), written);
            if (cfg.denoise_mode == AVF_DENOISE_STT_ONLY) vad_fifo.push(cur, valid_samples);
            if (cfg.denoise_mode == AVF_DENOISE_VAD_ONLY) stt_fifo.push(cur, valid_samples);
        } else {
            if (cfg.on_processed_pcm && valid_samples > 0) {
                cfg.on_processed_pcm(cur, valid_samples, frame_ts_ms, cfg.user_data);
            }
            processed_pcm_samples.fetch_add(valid_samples, std::memory_order_relaxed);
            vad_fifo.push(cur, valid_samples);
            stt_fifo.push(cur, valid_samples);
        }
        process_ready_windows();
    }

    void process_ready_windows() {
        // GTCRN emits samples in input order with one hop of lookahead.
        // Consume equal ranges so raw VAD and delayed STT cannot drift apart.
        while (vad_fifo.size() >= kVadWindow && stt_fifo.size() >= kVadWindow) {
            const size_t eval_n = kVadWindow;
            const float * vad_in = vad_fifo.data();
            const size_t stt_take = eval_n;
            const float * stt_in = stt_fifo.data();

            bool is_speech = true;
            const bool speaking_now = is_assistant_output_active();
            if (vad) {
                double sum_sq = 0.0;
                for (size_t i = 0; i < eval_n; ++i) {
                    sum_sq += static_cast<double>(vad_in[i]) * static_cast<double>(vad_in[i]);
                }
                const float frame_rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(eval_n)));
                float eff_enter = std::clamp(
                    base_vad_threshold + 0.35f * noise_prob_ema,
                    base_vad_threshold,
                    std::max(base_vad_threshold, 0.78f));
                if (speaking_now && cfg.enable_barge_in &&
                    cfg.barge_in_strategy == AVF_BARGE_IN_HIGH_THRESHOLD) {
                    eff_enter = (cfg.barge_in_vad_threshold > 0.0f) ? cfg.barge_in_vad_threshold : 0.75f;
                }
                const float eff_exit = std::max(0.15f, eff_enter - 0.15f);
                avf_vad_set_threshold(vad, in_speech ? eff_exit : eff_enter);

                const auto vad_t0 = std::chrono::steady_clock::now();
                const auto vad_st = avf_vad_detect(vad, vad_in, eval_n, &is_speech);
                last_vad_ms.store(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - vad_t0).count(), std::memory_order_relaxed);
                if (vad_st != AVF_OK) {
                    is_speech = false;
                    report_error(vad_st);
                }
                const float vp = avf_vad_last_prob(vad);
                if (!in_speech && is_speech && noise_floor_init && noise_rms_ema > 0.015f) {
                    // Reject steady fan/ambient noise unless energy rises meaningfully above floor
                    if (frame_rms < noise_rms_ema * 1.40f && vp < eff_enter + 0.12f) {
                        is_speech = false;
                    }
                }
                if (!in_speech && !is_speech && !speaking_now &&
                    pending_speech_ms == 0 && silent_frames >= 5 &&
                    vp < std::min(0.15f, base_vad_threshold * 0.5f)) {
                    if (!noise_floor_init) {
                        noise_rms_ema = frame_rms;
                        noise_prob_ema = vp;
                        noise_floor_init = true;
                    } else {
                        const float alpha_rms = (frame_rms < noise_rms_ema) ? 0.25f : 0.015f;
                        noise_rms_ema = (1.0f - alpha_rms) * noise_rms_ema + alpha_rms * frame_rms;
                        const float alpha_p = (vp < noise_prob_ema) ? 0.20f : 0.02f;
                        noise_prob_ema = (1.0f - alpha_p) * noise_prob_ema + alpha_p * vp;
                    }
                }
                last_vad_prob.store(vp, std::memory_order_relaxed);
                if (cfg.on_vad_prob) {
                    cfg.on_vad_prob(vp, is_speech, cfg.user_data);
                }
                emit_vad_event(AVF_VAD_EVENT_FRAME, vp, is_speech || in_speech, silence_ms, speech_ms);
            }

            const int32_t step_ms = static_cast<int32_t>((eval_n * 1000) / 16000);
            if (cfg.enable_barge_in && speaking_now) {
                if (is_speech) {
                    barge_in_speech_ms += step_ms;
                    if (cfg.barge_in_strategy == AVF_BARGE_IN_IMMEDIATE ||
                        cfg.barge_in_strategy == AVF_BARGE_IN_HIGH_THRESHOLD) {
                        avf_session_interrupt(this);
                        barge_in_speech_ms = 0;
                    } else if (cfg.barge_in_strategy == AVF_BARGE_IN_SUSTAINED) {
                        const int32_t min_ms = (cfg.barge_in_min_speech_ms > 0) ? cfg.barge_in_min_speech_ms : 180;
                        if (barge_in_speech_ms >= min_ms) {
                            avf_session_interrupt(this);
                            barge_in_speech_ms = 0;
                        }
                    }
                } else {
                    barge_in_speech_ms = 0;
                }
            } else {
                barge_in_speech_ms = 0;
            }
            const size_t max_pre_roll = static_cast<size_t>(cfg.pre_roll_ms > 0 ? cfg.pre_roll_ms : 200) * 16;

            const int32_t min_speech_confirm_ms =
                (cfg.vad.min_speech_ms > 0) ? std::clamp(cfg.vad.min_speech_ms, 32, 500) : 96;

            if (is_speech) {
                silent_frames = 0;
                pending_silence_frames = 0;
                if (!in_speech) {
                    if (pending_speech_ms == 0) {
                        ++capture_context.utterance;
                        capture_context.playback = playback_generation.load(std::memory_order_acquire);
                    }
                    pending_speech_buf.insert(pending_speech_buf.end(), stt_in, stt_in + stt_take);
                    pending_speech_ms += step_ms;
                    if (pending_speech_ms >= min_speech_confirm_ms) {
                        in_speech = true;
                        silence_ms = 0;
                        speech_ms = pending_speech_ms;
                        pre_roll_ring.copy_to(utterance_buf);
                        utterance_buf.insert(utterance_buf.end(),
                                             pending_speech_buf.begin(), pending_speech_buf.end());
                        pending_speech_buf.clear();
                        pending_speech_ms = 0;
                        pending_silence_frames = 0;
                        enqueue_stt_remainder();
                        if (cfg.on_speech_state) cfg.on_speech_state(true, cfg.user_data);
                        emit_vad_event(AVF_VAD_EVENT_SPEECH_START, last_vad_prob.load(std::memory_order_relaxed), true, 0, speech_ms);
                    }
                } else {
                    utterance_buf.insert(utterance_buf.end(), stt_in, stt_in + stt_take);
                    enqueue_stt_remainder();
                    speech_ms += step_ms;
                    silence_ms = 0;
                    trailing_silence_samples = 0;
                }
            } else {
                if (in_speech) {
                    utterance_buf.insert(utterance_buf.end(), stt_in, stt_in + stt_take);
                    silence_ms += step_ms;
                    trailing_silence_samples += stt_take;
                } else if (!pending_speech_buf.empty() && pending_silence_frames == 0) {
                    // Allow 1 brief 32ms consonant/envelope dip during speech onset
                    pending_speech_buf.insert(pending_speech_buf.end(), stt_in, stt_in + stt_take);
                    ++pending_silence_frames;
                } else {
                    if (!pending_speech_buf.empty()) {
                        pre_roll_ring.push(pending_speech_buf.data(), pending_speech_buf.size(), max_pre_roll);
                        pending_speech_buf.clear();
                        pending_speech_ms = 0;
                        pending_silence_frames = 0;
                    }
                    pre_roll_ring.push(stt_in, stt_take, max_pre_roll);
                    ++silent_frames;
                    // Reset Silero VAD internal state periodically during silence so detect_no_reset stays ~1ms
                    if (vad && silent_frames >= 50) {
                        report_error(avf_vad_reset(vad));
                        silent_frames = 0;
                    }
                }
            }
            vad_fifo.consume(kVadWindow);
            stt_fifo.consume(stt_take);

            int32_t eff_end_silence_ms = cfg.end_silence_ms;
            if (in_speech && silence_ms >= eff_end_silence_ms) {
                std::string hint_copy;
                {
                    std::lock_guard<std::mutex> hlk(hint_mutex);
                    if (last_hint_utterance == capture_context.utterance) hint_copy = last_partial_hint;
                }
                if (ends_with_continuation_hint(hint_copy)) {
                    eff_end_silence_ms = static_cast<int32_t>(std::min<int64_t>(
                        static_cast<int64_t>(eff_end_silence_ms) + 250, (std::numeric_limits<int32_t>::max)()));
                }
            }

            const int32_t utterance_duration_ms = static_cast<int32_t>((utterance_buf.size() * 1000u) / 16000u);
            const bool end_by_silence = in_speech && (silence_ms >= eff_end_silence_ms);
            const bool end_by_max_len = in_speech &&
                (utterance_duration_ms >= cfg.max_utterance_ms || speech_ms >= cfg.max_utterance_ms);
            if (end_by_silence || end_by_max_len) {
                if (end_by_silence) {
                    const int32_t pad_ms = std::clamp(cfg.vad.speech_pad_ms > 0 ? cfg.vad.speech_pad_ms : 180, 100, 300);
                    const size_t pad_samples = static_cast<size_t>(pad_ms) * 16;
                    if (trailing_silence_samples > pad_samples) {
                        utterance_buf.resize(utterance_buf.size() - (trailing_silence_samples - pad_samples));
                    }
                }
                enqueue_stt_remainder();
                in_speech = false;
                silence_ms = 0;
                speech_ms = 0;
                if (cfg.on_speech_state) cfg.on_speech_state(false, cfg.user_data);
                emit_vad_event(AVF_VAD_EVENT_SPEECH_END, last_vad_prob.load(std::memory_order_relaxed), false, silence_ms, speech_ms);
                utterances_completed.fetch_add(1, std::memory_order_relaxed);

                enqueue_stt_final(std::move(utterance_buf));
                utterance_buf.clear();
                if (utterance_buf.capacity() > 480000) {
                    utterance_buf.shrink_to_fit();
                }
                if (vad) report_error(avf_vad_reset(vad));
            }
        }
    }
};

struct SessionPlayback {
    avf_session * session = nullptr;
    avf_status_t status = AVF_OK;
    std::string detail{};
    std::vector<float> resampled_pcm{};

    void fail(avf_status_t error) {
        status = error;
        detail = avf_last_error();
        avf_session_interrupt(session);
        session->report_error(assistvoxflow::core::fail(status, detail.c_str()));
    }
};

static void avf_session_tts_chunk_cb(const float * samples,
                                     size_t n_samples,
                                     int32_t sample_rate,
                                     int32_t /*chunk_index*/,
                                     bool is_last,
                                     void * user_data) {
    auto & playback = *static_cast<SessionPlayback *>(user_data);
    auto * s = playback.session;
    if ((!samples && n_samples > 0) || (n_samples == 0 && !is_last)) return;
    if (!s->tts_synthesizing.load(std::memory_order_acquire)) {
        avf_tts_cancel(s->tts);
        return;
    }

    const float * pb_samples = samples;
    size_t pb_frames = n_samples;
    const int32_t target_sr = s->audio_stream ? s->playback_sample_rate : sample_rate;

    if (s->audio_stream && sample_rate != target_sr) {
        if (!s->tts_resampler || s->tts_resampler_in_sr != sample_rate) {
            avf_resampler_config_t rcfg = avf_resampler_config_default();
            rcfg.in_sample_rate = sample_rate;
            rcfg.out_sample_rate = target_sr;
            rcfg.in_channels = 1;
            rcfg.out_channels = 1;
            rcfg.quality = s->cfg.audio_stream.resample_quality;
            avf_resampler_t * replacement = nullptr;
            const auto status = avf_resampler_create(&rcfg, &replacement);
            if (status == AVF_OK) {
                avf_resampler_free(s->tts_resampler);
                s->tts_resampler = replacement;
                s->tts_resampler_in_sr = sample_rate;
            } else {
                playback.fail(status);
                return;
            }
        }
        if (s->tts_resampler && s->tts_resampler_in_sr == sample_rate) {
            const size_t cap = (n_samples * static_cast<size_t>(target_sr)) / static_cast<size_t>(sample_rate) + 256;
            auto & resampled_pb = playback.resampled_pcm;
            if (resampled_pb.size() < cap) resampled_pb.resize(cap);
            size_t written = 0;
            if (n_samples > 0) {
                const auto status = avf_resampler_process(s->tts_resampler, samples, n_samples,
                                                         resampled_pb.data(), cap, &written);
                if (status != AVF_OK) {
                    playback.fail(status);
                    return;
                }
            }
            if (is_last) {
                size_t tail = 0;
                const auto status = avf_resampler_flush(s->tts_resampler, resampled_pb.data() + written,
                                                        cap - written, &tail);
                if (status != AVF_OK) {
                    playback.fail(status);
                    return;
                }
                written += tail;
            }
            pb_samples = resampled_pb.data();
            pb_frames = written;
        }
    }

    if (s->audio_stream) {
        if (is_last) avf_audio_stream_set_playback_expected(s->audio_stream, false);
        size_t offset = 0;
        while (offset < pb_frames &&
               s->tts_synthesizing.load(std::memory_order_acquire) &&
               !s->tts_interrupting.load(std::memory_order_acquire)) {
            size_t written = 0;
            avf_status_t status;
            {
                const std::lock_guard<std::mutex> playback_lock(s->playback_control_mutex);
                if (!s->tts_synthesizing.load(std::memory_order_acquire)) break;
                status = avf_audio_stream_write_playback(
                    s->audio_stream, pb_samples + offset, pb_frames - offset, &written);
            }
            if (status != AVF_OK) {
                playback.fail(status);
                break;
            }
            offset += written;
            if (offset < pb_frames) {
                if (!avf_audio_stream_is_running(s->audio_stream)) {
                    playback.fail(assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Playback stream stopped before accepting all PCM"));
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
    }

    // Feed 16 kHz reference into WebRTC AEC3. Live duplex mode feeds directly
    // from the playback hardware render tap; headless mode feeds here.
    if (s->audio_proc && !s->audio_stream && s->tts_synthesizing.load(std::memory_order_acquire)) {
        s->analyze_render_pcm(samples, n_samples, sample_rate);
    }
}

extern "C" {

avf_session_config_t avf_session_config_default(void) {
    avf_session_config_t cfg{};
    cfg.struct_size = sizeof(avf_session_config_t);
    cfg.stt = avf_stt_config_default();
    cfg.stt_stream = avf_stt_stream_config_default();
    cfg.tts = avf_tts_config_default();
    cfg.vad = avf_vad_config_default();
    cfg.denoiser = avf_denoiser_config_default();
    cfg.audio_proc = avf_audio_proc_config_default();
    cfg.audio_stream = avf_audio_stream_config_default();

    cfg.enable_stt = true;
    cfg.enable_tts = true;
    cfg.enable_vad = true;
    cfg.enable_denoiser = true;
    cfg.enable_audio_proc = true;
    cfg.enable_audio_io = true;
    cfg.enable_barge_in = true;
    cfg.stt_stream_mode = AVF_STT_STREAM_NONE;
    cfg.denoise_mode = AVF_DENOISE_OFF;

    cfg.end_silence_ms = 450;
    cfg.max_utterance_ms = 15000;
    cfg.pre_roll_ms = 200;
    cfg.barge_in_strategy = AVF_BARGE_IN_IMMEDIATE;
    cfg.barge_in_min_speech_ms = 180;
    cfg.barge_in_vad_threshold = 0.75f;
    cfg.on_processed_pcm = nullptr;
    cfg.on_vad_event = nullptr;
    cfg.on_device_event = nullptr;
    cfg.on_stream_event = nullptr;
    return cfg;
}

avf_status_t avf_session_create(const avf_session_config_t * config,
                                avf_session_t ** out_session) try {
    if (!config || !out_session || config->struct_size < sizeof(avf_session_config_t)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid avf_session_config_t");
    }
    *out_session = nullptr;
    if (config->max_utterance_ms <= 0 || config->max_utterance_ms > avf_session::max_utterance_limit_ms) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Session utterance limit must be in [1, 30000] ms");
    }
    if (config->pre_roll_ms > avf_session::max_pre_roll_ms) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Session pre-roll must be at most 2000 ms");
    }
    if (config->denoise_mode < AVF_DENOISE_OFF || config->denoise_mode > AVF_DENOISE_FULL) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid session denoise mode");
    }
    if (config->enable_audio_proc &&
        (config->audio_proc.sample_rate != 16000 || config->audio_proc.channels != 1)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Session audio processing requires 16 kHz mono");
    }
    if (config->enable_audio_io) {
        const auto & audio = config->audio_stream;
        if (audio.mode != AVF_AUDIO_PLAYBACK &&
            (audio.capture_sample_rate != 16000 || audio.capture_channels != 1)) {
            return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Session capture requires 16 kHz mono");
        }
        const bool has_tts = config->enable_tts && config->tts.model_path && config->tts.model_path[0];
        if (has_tts && audio.mode != AVF_AUDIO_CAPTURE && audio.playback_channels != 1) {
            return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Session TTS playback requires mono output");
        }
    }
    assistvoxflow::core::clear_last_error();

    const auto cleanup = [](avf_session_t * session) { (void)avf_session_destroy(&session); };
    std::unique_ptr<avf_session_t, decltype(cleanup)> s(new avf_session_t(), cleanup);
    s->cfg = *config;
    s->base_vad_threshold = (config->vad.threshold > 0.0f) ? config->vad.threshold : 0.5f;

    avf_status_t st = AVF_OK;
    if (s->cfg.enable_stt && s->cfg.stt.model_path && s->cfg.stt.model_path[0]) {
        st = avf_stt_create(&s->cfg.stt, &s->stt);
        if (st != AVF_OK) { return st; }

        const avf_stt_stream_mode_t smode = s->cfg.stt_stream_mode;
        if (smode != AVF_STT_STREAM_NONE) {
            avf_stt_stream_config_t sc = s->cfg.stt_stream;
            sc.mode = smode;
            sc.user_data = s.get();
            sc.on_transcript = [](const char * confirmed, const char * partial, bool is_final, void * ud) {
                auto * sess = static_cast<avf_session *>(ud);
                if (!sess) return;
                {
                    std::lock_guard<std::mutex> hlk(sess->hint_mutex);
                    if (sess->last_hint_utterance != sess->inference_context.utterance) sess->last_partial_hint.clear();
                    sess->last_hint_utterance = sess->inference_context.utterance;
                    if (partial && partial[0] != '\0') {
                        sess->last_partial_hint = partial;
                    } else if (confirmed && confirmed[0] != '\0') {
                        sess->last_partial_hint = confirmed;
                    }
                }
                sess->interrupt_for_confirmed_text(confirmed);
                if (sess->cfg.on_partial_transcript) {
                    sess->cfg.on_partial_transcript(confirmed, partial, is_final, sess->cfg.user_data);
                } else if (sess->cfg.stt_stream.on_transcript) {
                    sess->cfg.stt_stream.on_transcript(confirmed, partial, is_final, sess->cfg.stt_stream.user_data);
                }
            };
            sc.on_stream_event = [](const avf_stt_stream_event_t * ev, void * ud) {
                auto * sess = static_cast<avf_session *>(ud);
                if (!sess) return;
                if (sess->cfg.on_stream_event) {
                    sess->cfg.on_stream_event(ev, sess->cfg.user_data);
                } else if (sess->cfg.stt_stream.on_stream_event) {
                    sess->cfg.stt_stream.on_stream_event(ev, sess->cfg.stt_stream.user_data);
                }
            };
            st = avf_stt_stream_create(s->stt, &sc, &s->stt_stream);
            if (st != AVF_OK) { return st; }
        }
    }
    if (s->cfg.enable_tts && s->cfg.tts.model_path && s->cfg.tts.model_path[0]) {
        st = avf_tts_create(&s->cfg.tts, &s->tts);
        if (st != AVF_OK) { return st; }
    }
    if (s->cfg.enable_vad && s->cfg.vad.model_path && s->cfg.vad.model_path[0]) {
        st = avf_vad_create(&s->cfg.vad, &s->vad);
        if (st != AVF_OK) { return st; }
    }
    if (s->cfg.enable_denoiser && s->cfg.denoise_mode != AVF_DENOISE_OFF &&
        s->cfg.denoiser.model_path && s->cfg.denoiser.model_path[0]) {
        st = avf_denoiser_create(&s->cfg.denoiser, &s->denoiser);
        if (st != AVF_OK) { return st; }
    }
    if (s->cfg.enable_audio_proc) {
        const bool split_agc = s->cfg.audio_proc.enable_agc2 && s->denoiser != nullptr &&
                               s->cfg.denoise_mode == AVF_DENOISE_FULL;
        avf_audio_proc_config_t pre_cfg = s->cfg.audio_proc;
        if (split_agc) {
            pre_cfg.enable_agc2 = false;
        }
        st = avf_audio_proc_create(&pre_cfg, &s->audio_proc);
        if (st == AVF_ERR_DISABLED_FEATURE && !pre_cfg.enable_aec3 && !s->cfg.audio_proc.enable_agc2) {
            s->audio_proc = nullptr;
        } else if (st != AVF_OK) {
            return st;
        }
        if (split_agc && s->audio_proc) {
            avf_audio_proc_config_t post_cfg = s->cfg.audio_proc;
            post_cfg.enable_aec3 = false;
            post_cfg.enable_high_pass_filter = false;
            post_cfg.enable_agc2 = true;
            st = avf_audio_proc_create(&post_cfg, &s->post_agc_proc);
            if (st != AVF_OK) { return st; }
        }
    }
    if (s->cfg.enable_audio_io) {
        avf_audio_stream_config_t scfg = s->cfg.audio_stream;
        if (!s->tts && scfg.mode == AVF_AUDIO_DUPLEX) {
            scfg.mode = AVF_AUDIO_CAPTURE;
        }
        if (s->cfg.on_device_event) {
            scfg.on_device_event = s->cfg.on_device_event;
            scfg.user_data = s->cfg.user_data;
        }
        st = avf_audio_stream_create(&scfg, &s->audio_stream);
        if (st == AVF_ERR_DISABLED_FEATURE) {
            s->audio_stream = nullptr;
        } else if (st != AVF_OK) {
            return st;
        }
        avf_audio_stream_telemetry_t telemetry{};
        if (avf_audio_stream_get_telemetry(s->audio_stream, &telemetry)) {
            s->playback_sample_rate = telemetry.playback_rate;
        }
    }

    assistvoxflow::core::clear_last_error();
    *out_session = s.release();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_status_t avf_session_destroy(avf_session_t ** handle) {
    if (!handle) return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid session pointer");
    auto * session = *handle;
    if (!session) return AVF_OK;
    if (SessionCall::contains(session)) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Cannot close a session from its callback");
    }
    const auto status = avf_session_stop(session);
    const auto state = session->state.load(std::memory_order_acquire);
    if (session->worker.joinable() || session->stt_worker.joinable() ||
        state == avf_session::SessionState::Running || state == avf_session::SessionState::Stopping ||
        state == avf_session::SessionState::Starting) {
        return status != AVF_OK ? status :
            assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Session did not finish stopping");
    }
    char stop_error[2048];
    if (status != AVF_OK) std::snprintf(stop_error, sizeof(stop_error), "%s", avf_last_error());
    *handle = nullptr;
    // Quiesce the device callbacks before releasing the session's audio state.
    if (session->audio_stream) avf_audio_stream_free(session->audio_stream);
    if (session->aec_ref_resampler) avf_resampler_free(session->aec_ref_resampler);
    if (session->tts_resampler) avf_resampler_free(session->tts_resampler);
    if (session->post_agc_proc) avf_audio_proc_free(session->post_agc_proc);
    if (session->audio_proc) avf_audio_proc_free(session->audio_proc);
    if (session->denoiser) avf_denoiser_free(session->denoiser);
    if (session->vad) avf_vad_free(session->vad);
    if (session->tts) avf_tts_free(session->tts);
    if (session->stt_stream) avf_stt_stream_free(session->stt_stream);
    if (session->stt) avf_stt_free(session->stt);
    delete session;
    return status == AVF_OK ? AVF_OK : assistvoxflow::core::fail(status, stop_error);
}

avf_status_t avf_session_start(avf_session_t * session) try {
    if (!session) return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid session");
    if (SessionCall::contains(session)) return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Cannot start a session from its callback");
    std::lock_guard<std::mutex> lifecycle_lock(session->lifecycle_mutex);
    const auto cur_state = session->state.load(std::memory_order_acquire);
    if (cur_state == avf_session::SessionState::Running) return AVF_OK;
    if (cur_state == avf_session::SessionState::Faulted) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Stop the faulted session before starting it again");
    }
    if (cur_state == avf_session::SessionState::Stopping || cur_state == avf_session::SessionState::Starting) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Stop the session before trying to start it again");
    }

    auto rollback = [&] {
        {
            const std::lock_guard<std::mutex> lock(session->stt_mu);
            session->stt_worker_stop = true;
            session->stt_worker_active = false;
            session->state.store(cur_state, std::memory_order_release);
        }
        session->stt_cv.notify_all();
        if (session->stt_worker.joinable()) session->stt_worker.join();
    };

    bool audio_started = false;
    session->state.store(avf_session_t::SessionState::Starting, std::memory_order_release);
    try {
        if (session->stt || session->stt_stream) {
            {
                const std::lock_guard<std::mutex> lock(session->stt_mu);
                session->stt_worker_stop = false;
                session->stt_worker_active = true;
                session->stt_worker_failed = false;
                session->stt_work.clear();
            }
            session->stt_worker = std::thread([session]() {
                session->run_worker(SessionCall::Path::stt, [&] { session->stt_worker_loop(); });
            });
        }
        if (session->audio_stream) {
            const auto status = avf_audio_stream_start(session->audio_stream);
            if (status != AVF_OK) {
                rollback();
                return status;
            }
            audio_started = true;
            session->worker = std::thread([session]() {
                session->run_worker(SessionCall::Path::capture, [&] {
                    {
                        std::unique_lock<std::mutex> lock(session->stt_mu);
                        session->stt_cv.wait(lock, [&] {
                            return session->state.load(std::memory_order_acquire) != avf_session_t::SessionState::Starting;
                        });
                    }
                    std::array<float, 1600> chunk{};
                    while (session->state.load(std::memory_order_acquire) == avf_session::SessionState::Running) {
                        session->drain_render_tap();
                        size_t read_frames = 0;
                        if (avf_audio_stream_read_capture(session->audio_stream,
                                                          chunk.data(), chunk.size(), &read_frames) == AVF_OK &&
                            read_frames > 0) {
                            const std::lock_guard<std::mutex> lock(session->proc_mutex);
                            session->push_capture(chunk.data(), read_frames);
                        } else {
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        }
                    }
                });
            });
        }
    } catch (...) {
        const auto stop_status = audio_started ? avf_audio_stream_stop(session->audio_stream) : AVF_OK;
        rollback();
        if (stop_status != AVF_OK) {
            session->state.store(avf_session::SessionState::Faulted, std::memory_order_release);
            return stop_status;
        }
        return assistvoxflow::core::exception_status();
    }
    {
        const std::lock_guard<std::mutex> lock(session->stt_mu);
        session->state.store(avf_session_t::SessionState::Running, std::memory_order_release);
    }
    session->stt_cv.notify_all();
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_status_t avf_session_stop(avf_session_t * session) try {
    if (!session) return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid session");
    if (SessionCall::contains(session)) return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Cannot stop a session from its callback");
    std::lock_guard<std::mutex> lifecycle_lock(session->lifecycle_mutex);
    const auto state = session->state.load(std::memory_order_acquire);
    if (state == avf_session::SessionState::Stopped || state == avf_session::SessionState::Created) return AVF_OK;
    {
        std::lock_guard<std::mutex> lock(session->stt_mu);
        session->state.store(avf_session::SessionState::Stopping, std::memory_order_release);
    }
    session->stt_cv.notify_all();
    if (session->worker.joinable()) session->worker.join();
    if (session->tts) {
        {
            std::lock_guard<std::mutex> playback_lock(session->playback_control_mutex);
            session->interrupt_playback_locked();
        }
        std::lock_guard<std::mutex> tts_lock(session->tts_mutex);
    }
    const auto status = session->audio_stream ? avf_audio_stream_stop(session->audio_stream) : AVF_OK;
    char stop_error[2048]{};
    if (status != AVF_OK) std::snprintf(stop_error, sizeof(stop_error), "%s", avf_last_error());
    avf_status_t capture_status = AVF_OK;
    char capture_error[2048]{};
    const auto record_capture_error = [&](avf_status_t failure) {
        if (failure != AVF_OK && capture_status == AVF_OK) {
            capture_status = failure;
            std::snprintf(capture_error, sizeof(capture_error), "%s", avf_last_error());
        }
    };
    try {
        if (status == AVF_OK) session->drain_render_tap();
        {
            const SessionCall call(session, SessionCall::Path::capture);
            std::lock_guard<std::mutex> proc_lock(session->proc_mutex);
            if (session->audio_stream && status == AVF_OK) {
                std::array<float, 1600> chunk{};
                while (avf_audio_stream_capture_available(session->audio_stream) != 0) {
                    size_t frames = 0;
                    const auto read_status =
                        avf_audio_stream_read_capture(session->audio_stream, chunk.data(), chunk.size(), &frames);
                    record_capture_error(read_status);
                    if (read_status != AVF_OK || frames == 0) break;
                    session->push_capture(chunk.data(), frames);
                }
                avf_audio_stream_clear_playback(session->audio_stream);
            }
            const auto final_status = session->finish_capture();
            record_capture_error(final_status);
            session->report_error(final_status);
        }
    } catch (...) {
        record_capture_error(assistvoxflow::core::exception_status());
        try {
            const std::lock_guard<std::mutex> lock(session->proc_mutex);
            (void)session->reset_capture();
        } catch (...) { /* Keep the original drain error. */ }
    }
    {
        std::lock_guard<std::mutex> lk(session->stt_mu);
        session->stt_worker_stop = true;
        session->stt_worker_active = false;
    }
    session->stt_cv.notify_all();
    if (session->stt_worker.joinable()) session->stt_worker.join();
    if (session->stt_stream) avf_stt_stream_reset(session->stt_stream);
    session->state.store(status == AVF_OK && capture_status == AVF_OK ? avf_session::SessionState::Stopped :
                         avf_session::SessionState::Faulted, std::memory_order_release);
    if (status != AVF_OK) return assistvoxflow::core::fail(status, stop_error);
    if (capture_status != AVF_OK) return assistvoxflow::core::fail(capture_status, capture_error);
    return AVF_OK;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

bool avf_session_is_running(const avf_session_t * session) {
    return session && session->state.load(std::memory_order_acquire) == avf_session::SessionState::Running;
}

avf_status_t avf_session_speak_text(avf_session_t * session, const char * text) try {
    if (!session || !text) return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid session or text");
    if (!session->tts) return assistvoxflow::core::fail(AVF_ERR_DISABLED_FEATURE, "TTS not configured in session");
    if (SessionCall::contains(session, false)) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Cannot synthesize speech from a capture or synthesis callback");
    }

    std::lock_guard<std::mutex> lk(session->tts_mutex);
    const auto st_now = session->state.load(std::memory_order_acquire);
    if (st_now != avf_session::SessionState::Running) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Start the session before synthesizing speech");
    }
    const SessionCall call(session, SessionCall::Path::synthesis);
    avf_resampler_reset(session->tts_resampler);
    SessionPlayback playback{session};
    const auto prepare = [](void * opaque) {
        auto * s = static_cast<SessionPlayback *>(opaque)->session;
        const std::lock_guard<std::mutex> lock(s->playback_control_mutex);
        if (!avf_session_is_running(s)) {
            return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Session stopped before speech synthesis");
        }
        s->playback_generation.fetch_add(1, std::memory_order_release);
        s->tts_synthesizing.store(true, std::memory_order_release);
        avf_audio_stream_set_playback_expected(s->audio_stream, true);
        return AVF_OK;
    };
    const auto st = assistvoxflow::tts::synthesize_stream(
        session->tts, text, avf_session_tts_chunk_cb, &playback, prepare);
    session->tts_synthesizing.store(false, std::memory_order_release);
    avf_audio_stream_set_playback_expected(session->audio_stream, false);
    if (playback.status != AVF_OK) return assistvoxflow::core::fail(playback.status, playback.detail.c_str());
    return st;
} catch (...) {
    return assistvoxflow::core::exception_status();
}

void avf_session_interrupt(avf_session_t * session) try {
    if (!session) return;
    const std::lock_guard<std::mutex> playback_lock(session->playback_control_mutex);
    session->interrupt_playback_locked();
} catch (...) {
    (void)assistvoxflow::core::exception_status();
}

avf_status_t avf_session_push_capture_pcm(avf_session_t * session,
                                          const float * samples_16k_f32,
                                          size_t n_samples) try {
    if (!session || (!samples_16k_f32 && n_samples > 0)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid session or PCM");
    }
    if (n_samples == 0) {
        return AVF_OK;
    }
    if (!assistvoxflow::core::valid_speech_pcm(samples_16k_f32, n_samples)) {
        return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Session PCM input must be finite and within [-16, 16]");
    }
    if (SessionCall::contains(session, false)) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Cannot push capture PCM from a capture or synthesis callback");
    }
    std::lock_guard<std::mutex> lk(session->proc_mutex);
    if (session->state.load(std::memory_order_acquire) != avf_session::SessionState::Running) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Start the session before pushing PCM");
    }
    const SessionCall call(session, SessionCall::Path::capture);
    try {
        session->push_capture(samples_16k_f32, n_samples);
        return AVF_OK;
    } catch (const std::exception & error) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, error.what());
    } catch (...) {
        return assistvoxflow::core::fail(AVF_ERR_RUNTIME, "Unknown exception processing capture PCM");
    }
} catch (...) {
    return assistvoxflow::core::exception_status();
}

bool avf_session_get_audio_telemetry(const avf_session_t * session, avf_audio_stream_telemetry_t * out) {
    return session && avf_audio_stream_get_telemetry(session->audio_stream, out);
}

uint64_t avf_session_playback_frames_discarded(const avf_session_t * session) {
    return session ? avf_audio_stream_playback_frames_discarded(session->audio_stream) : 0;
}

float avf_session_last_vad_prob(const avf_session_t * session) {
    return session ? session->last_vad_prob.load(std::memory_order_relaxed) : 0.0f;
}

avf_status_t avf_session_flush(avf_session_t * session) try {
    if (!session) return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid session");
    std::lock_guard<std::mutex> lk(session->proc_mutex);
    return session->finish_capture();
} catch (...) {
    return assistvoxflow::core::exception_status();
}

avf_status_t avf_session_reset(avf_session_t * session) try {
    if (!session) return assistvoxflow::core::fail(AVF_ERR_INVALID_ARG, "Invalid session");
    std::lock_guard<std::mutex> lk(session->proc_mutex);
    return session->reset_capture();
} catch (...) {
    return assistvoxflow::core::exception_status();
}

bool avf_session_get_telemetry(const avf_session_t * session, avf_session_telemetry_t * out) {
    if (!session || !out || out->struct_size < sizeof(avf_session_telemetry_t)) return false;
    std::memset(out, 0, sizeof(*out));
    out->struct_size = sizeof(avf_session_telemetry_t);
    avf_audio_stream_telemetry_t audio_tel{};
    if (session->audio_stream && avf_audio_stream_get_telemetry(session->audio_stream, &audio_tel)) {
        out->capture_input_frames_dropped = audio_tel.capture_input_frames_dropped;
        out->capture_ring_frames_dropped = audio_tel.capture_ring_frames_dropped;
        out->playback_underrun_frames = audio_tel.playback_underrun_frames;
    }
    out->processed_pcm_samples = session->processed_pcm_samples.load(std::memory_order_relaxed);
    out->utterances_completed = session->utterances_completed.load(std::memory_order_relaxed);
    out->last_vad_ms = session->last_vad_ms.load(std::memory_order_relaxed);
    out->last_denoise_ms = session->last_denoise_ms.load(std::memory_order_relaxed);
    out->last_stt_ms = session->last_stt_ms.load(std::memory_order_relaxed);
    out->last_end_to_end_ms = session->last_end_to_end_ms.load(std::memory_order_relaxed);
    return true;
}

} // extern "C"
