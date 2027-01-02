#pragma once

#include "assistvoxflow/types.h"
#include <cstdint>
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
// Fill the first n devices, where n is bounded by device_count().
void fill_devices(avf_device_info_t * out, size_t n, bool include_memory);
std::vector<avf_device_info_t> enumerate_devices(bool include_memory = true);

int32_t clamp_threads(int32_t requested, uint32_t max_threads, int32_t fallback_threads);

avf_status_t enforce_vram_budget(avf_backend_mode_t requested_mode,
                                 int32_t requested_device_index,
                                 const char * model_path,
                                 uint32_t max_vram_mb,
                                 ResolvedDevice & dev,
                                 bool cpu_or_vulkan_only = false);

avf_status_t resolve_device(avf_backend_mode_t mode,
                            int32_t requested_device_index,
                            ResolvedDevice & out,
                            bool cpu_or_vulkan_only = false);

} // namespace assistvoxflow::backend
