// Linux shared-build probe. Counts scalar C++ new on the calling thread, not malloc or RSS.
// g++ -O2 -Iinclude benchmarks/native_overhead.cpp -Lbuild-cpu -lassistvoxflow -o build-cpu/probe
// LD_LIBRARY_PATH=build-cpu build-cpu/probe
#include <assistvoxflow/assistvoxflow.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>

static thread_local size_t allocations, bytes;

void * operator new(size_t n) {
    ++allocations;
    bytes += n;
    if (void * p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}

void operator delete(void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }

static void check(avf_status_t status) {
    if (status != AVF_OK) {
        std::fprintf(stderr, "%s\n", avf_last_error());
        std::exit(1);
    }
}

template <typename F>
static void measure(const char * name, size_t runs, F operation) {
    operation();
    for (int trial = 0; trial < 9; ++trial) {
        allocations = bytes = 0;
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < runs; ++i) operation();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        const double ns = std::chrono::duration<double, std::nano>(elapsed).count();
        std::printf("%s,%zu,%zu,%.2f\n", name, allocations / runs, bytes / runs, ns / runs);
    }
}

int main() {
    std::puts("operation,new_calls,new_bytes,ns_per_call");
    measure("devices", 5000, [] {
        avf_device_info_t devices[16];
        size_t count = 0;
        check(avf_list_devices(devices, 16, &count));
    });
    measure("catalog", 1000, [] {
        char * json = nullptr;
        check(avf_catalog_get_json(&json, nullptr));
        avf_string_free(json);
    });
    for (int channels = 1; channels <= 2; ++channels) {
        auto cfg = avf_audio_proc_config_default();
        cfg.sample_rate = 16000;
        cfg.channels = channels;
        measure(channels == 1 ? "mono" : "stereo", 200, [&] {
            avf_audio_proc_t * proc = nullptr;
            check(avf_audio_proc_create(&cfg, &proc));
            avf_audio_proc_free(proc);
        });
    }
}
