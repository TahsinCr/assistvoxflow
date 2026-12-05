#include "core/error.hpp"
#include <cstdlib>
#include <cstring>
#include <mutex>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

namespace assistvoxflow::core {

namespace {
thread_local char g_last_error[2048]{};
}

void set_last_error(std::string_view msg) noexcept {
    const size_t n = msg.size() < sizeof(g_last_error) ? msg.size() : sizeof(g_last_error) - 1;
    if (n != 0) std::memmove(g_last_error, msg.data(), n);
    g_last_error[n] = '\0';
}

void clear_last_error() noexcept {
    g_last_error[0] = '\0';
}

const char * get_last_error() noexcept {
    return g_last_error;
}

void configure_allocator_for_large_models() {
#if defined(__linux__) && defined(__GLIBC__)
    static std::once_flag once;
    std::call_once(once, []() {
        const char * tune_env = std::getenv("AVF_TUNE_ALLOCATOR");
        if (!tune_env || (std::strcmp(tune_env, "1") != 0 && std::strcmp(tune_env, "true") != 0)) {
            return;
        }
        // Opt-in via AVF_TUNE_ALLOCATOR=1: keep small allocations fast in arenas, while mapping
        // >=512 KB model/graph buffers directly so model unload returns memory promptly.
        mallopt(M_MMAP_THRESHOLD, 512 * 1024);
        mallopt(M_TRIM_THRESHOLD, 512 * 1024);
    });
#endif
}

} // namespace assistvoxflow::core
