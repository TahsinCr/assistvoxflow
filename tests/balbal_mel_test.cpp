#include "models/balbal/balbal_internal.hpp"
#include "models/balbal/mel_stream_cache.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

int main() {
    using assistvoxflow::balbal::MelStreamCache;
    using assistvoxflow::balbal::detail::compute_balbal_mel;

    avf_balbal model;
    model.hp.n_mels = 80;
    model.hann_window.resize(512);
    for (size_t i = 0; i < model.hann_window.size(); ++i) {
        model.hann_window[i] = static_cast<float>(0.5 - 0.5 * std::cos(i * 6.283185307179586 / 512));
    }
    model.fb_host.resize(80 * 257);
    for (int band = 0; band < 80; ++band) {
        const int start = band * 3;
        model.mel_bands.push_back({start, start + 12});
        for (int bin = start; bin < start + 12; ++bin) model.fb_host[band * 257 + bin] = 0.09f;
    }

    std::vector<float> pcm(320005);
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.21f * std::sin(0.043f * i) + 0.08f * std::sin(0.231f * i);
    }

    // Start at a different sample after each reset, and finish with a shorter
    // prefix to exercise cached rows that now touch the right-padding boundary.
    MelStreamCache cache;
    std::vector<float> cached, fresh;
    for (size_t offset : {0u, 5u}) {
        cache.reset();
        for (size_t samples : {0u, 1u, 256u, 415u, 416u, 16000u, 80000u, 238400u, 320000u, 56321u}) {
            const auto * input = pcm.data() + offset;
            int64_t cached_frames = 0, fresh_frames = 0;
            compute_balbal_mel(model, input, samples, cached, cached_frames, &cache);
            compute_balbal_mel(model, input, samples, fresh, fresh_frames, nullptr);
            if (cached_frames != fresh_frames || cached.size() != fresh.size() ||
                (!fresh.empty() && std::memcmp(cached.data(), fresh.data(), fresh.size() * sizeof(float)) != 0) ||
                cache.rows.capacity() > MelStreamCache::max_values) {
                std::fprintf(stderr, "Mel cache mismatch at offset %zu, %zu samples\n", offset, samples);
                return 1;
            }
        }
    }
}
