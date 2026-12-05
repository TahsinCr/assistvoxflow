#pragma once

#include "assistvoxflow/types.h"
#include <exception>
#include <new>
#include <string>
#include <string_view>

namespace assistvoxflow::core {

void set_last_error(std::string_view msg) noexcept;
void clear_last_error() noexcept;
const char * get_last_error() noexcept;
void configure_allocator_for_large_models();

inline avf_status_t fail(avf_status_t code, std::string_view msg) noexcept {
    set_last_error(msg);
    return code;
}

// Call only from an active exception handler.
inline avf_status_t exception_status() noexcept {
    try {
        throw;
    } catch (const std::bad_alloc &) {
        return fail(AVF_ERR_RUNTIME, "Out of memory");
    } catch (const std::exception & error) {
        return fail(AVF_ERR_RUNTIME, error.what());
    } catch (...) {
        return fail(AVF_ERR_RUNTIME, "Unknown native exception");
    }
}

} // namespace assistvoxflow::core
