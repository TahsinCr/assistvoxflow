#include "core/avf_error.hpp"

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

} // namespace assistvoxflow::core
