#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace assistvoxflow::pipeline {

// The session mutex protects this queue. PCM and end-of-utterance events stay ordered.
class SttWorkQueue {
public:
    enum class Kind { Partial, Final, Reset };
    struct Context {
        uint64_t utterance = 0;
        uint64_t playback = 0;
    };
    struct Work {
        Kind kind;
        std::vector<float> pcm;
        bool replay = false;
        Context context{};
    };

    explicit SttWorkQueue(size_t sample_limit, size_t item_limit = 128)
        : sample_limit_(sample_limit), item_limit_(item_limit) {}

    bool push_partial(const float * pcm, size_t size, Context context) {
        if (replay_) return false;
        if (size == 0) return true;
        const bool extend = !work_.empty() && work_.back().kind == Kind::Partial;
        if (size > sample_limit_ - queued_samples_ || (!extend && work_.size() >= item_limit_)) {
            // Free the queued suffix of this utterance. The capture thread
            // still owns the complete final PCM and can submit it for replay.
            if (extend) {
                queued_samples_ -= work_.back().pcm.size();
                work_.pop_back();
            }
            replay_ = true;
            return false;
        }
        if (!extend) {
            work_.push_back({Kind::Partial, {}, false, context});
        }
        auto & pending = work_.back().pcm;
        pending.insert(pending.end(), pcm, pcm + size);
        queued_samples_ += size;
        return true;
    }

    bool push_final(std::vector<float> pcm, Context context) {
        if (!work_.empty() && work_.back().kind == Kind::Partial &&
            (pcm.size() > sample_limit_ - queued_samples_ || work_.size() >= item_limit_)) {
            queued_samples_ -= work_.back().pcm.size();
            work_.pop_back();
            replay_ = true;
        }
        if (pcm.size() > sample_limit_ - queued_samples_ || work_.size() >= item_limit_) {
            // One extra marker can signal overload even if the item budget is full.
            if (work_.empty() || work_.back().kind != Kind::Reset) {
                work_.push_back({Kind::Reset, {}, false});
            }
            replay_ = false;
            return false;
        }
        const size_t samples = pcm.size();
        work_.push_back({Kind::Final, std::move(pcm), replay_, context});
        queued_samples_ += samples;
        replay_ = false;
        return true;
    }

    bool empty() const { return work_.empty(); }

    Work pop() {
        Work out = std::move(work_.front());
        work_.pop_front();
        queued_samples_ -= out.pcm.size();
        return out;
    }

    void clear() {
        work_.clear();
        queued_samples_ = 0;
        replay_ = false;
    }

private:
    std::deque<Work> work_;
    size_t sample_limit_;
    size_t item_limit_;
    size_t queued_samples_ = 0;
    bool replay_ = false;
};

} // namespace assistvoxflow::pipeline
