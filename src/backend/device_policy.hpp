#pragma once

#include "assistvoxflow/types.h"
#include <string>
#include <vector>

namespace assistvoxflow::backend {

struct ResolvedDevice {
    bool use_gpu = false;
    avf_device_type_t type = AVF_DEVICE_CPU;
    int32_t ggml_index = -1;
    int32_t vulkan_index = -1;
    std::string backend_label; // e.g. "vulkan:1 (NVIDIA GeForce RTX 3060 Laptop GPU)" or "cpu"
    std::string qvac_backend;  // "", "cpu", "opencl", "vulkan", etc.
};

void ensure_ggml_loaded();
size_t device_count();
std::vector<avf_device_info_t> enumerate_devices(bool include_memory = true);

avf_status_t resolve_device(avf_backend_mode_t mode,
                            int32_t requested_device_index,
                            ResolvedDevice & out,
                            bool cpu_or_vulkan_only = false);

} // namespace assistvoxflow::backend
