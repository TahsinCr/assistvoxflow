#include "core/error.hpp"
#include <mutex>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

namespace assistvoxflow::core {

namespace {
thread_local std::string g_last_error;
}

void set_last_error(const std::string & msg) {
    g_last_error = msg;
}

void clear_last_error() {
    g_last_error.clear();
}

const char * get_last_error() {
    return g_last_error.c_str();
}

void configure_allocator_for_large_models() {
#if defined(__linux__) && defined(__GLIBC__)
    static std::once_flag once;
    std::call_once(once, []() {
        // Keep small allocations fast in arenas, but map >=512 KB model/graph buffers
        // directly so model unload returns memory to the OS immediately without fragmentation.
        mallopt(M_MMAP_THRESHOLD, 512 * 1024);
        mallopt(M_TRIM_THRESHOLD, 512 * 1024);
    });
#endif
}

} // namespace assistvoxflow::core
