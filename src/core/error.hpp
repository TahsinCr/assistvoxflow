#pragma once

#include "assistvoxflow/types.h"
#include <string>

namespace assistvoxflow::core {

void set_last_error(const std::string & msg);
void clear_last_error();
const char * get_last_error();
void configure_allocator_for_large_models();

inline avf_status_t fail(avf_status_t code, const std::string & msg) {
    set_last_error(msg);
    return code;
}

} // namespace assistvoxflow::core
