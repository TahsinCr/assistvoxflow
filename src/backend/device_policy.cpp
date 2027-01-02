#include "backend/device_policy.hpp"
#include "core/error.hpp"

#include <ggml-backend.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <filesystem>
#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace assistvoxflow::backend {

namespace {

std::once_flag g_load_once;

std::string to_lower(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool is_npu_name(const std::string & lname) {
    return lname.find("hexagon") != std::string::npos ||
           lname.find("htp") != std::string::npos ||
           lname.find("npu") != std::string::npos ||
           lname.find("qnn") != std::string::npos ||
           lname.find("xdna") != std::string::npos;
}

bool is_gpu_type(avf_device_type_t t) {
    return t == AVF_DEVICE_GPU || t == AVF_DEVICE_IGPU;
}

bool matches_mode(const avf_device_info_t & d, avf_backend_mode_t mode) {
    const std::string lname = to_lower(d.name);
    switch (mode) {
        case AVF_BACKEND_CPU:
            return d.type == AVF_DEVICE_CPU;
        case AVF_BACKEND_GPU:
            return is_gpu_type(d.type);
        case AVF_BACKEND_NPU:
            return d.type == AVF_DEVICE_NPU;
        case AVF_BACKEND_VULKAN:
            return is_gpu_type(d.type) && d.vulkan_index >= 0;
        case AVF_BACKEND_METAL:
            return is_gpu_type(d.type) && lname.find("metal") != std::string::npos;
        case AVF_BACKEND_CUDA:
            return is_gpu_type(d.type) && lname.find("cuda") != std::string::npos;
        case AVF_BACKEND_OPENCL:
            return is_gpu_type(d.type) && lname.find("opencl") != std::string::npos;
        case AVF_BACKEND_AUTO:
            return true;
    }
    return false;
}

int score_device(const avf_device_info_t & d) {
    if (d.type == AVF_DEVICE_NPU)  return 400;
    if (d.type == AVF_DEVICE_GPU)  return 300;
    if (d.type == AVF_DEVICE_IGPU) return 200;
    return 100;
}

} // namespace

std::string current_module_dir() {
#ifdef _WIN32
    HMODULE mod = nullptr;
    if (GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(&current_module_dir),
            &mod) && mod) {
        char buf[MAX_PATH];
        DWORD n = GetModuleFileNameA(mod, buf, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            std::error_code ec;
            return std::filesystem::path(buf).parent_path().string();
        }
    }
    return {};
#else
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void *>(&current_module_dir), &info) && info.dli_fname) {
        std::error_code ec;
        return std::filesystem::path(info.dli_fname).parent_path().string();
    }
    return {};
#endif
}

void ensure_ggml_loaded() {
    std::call_once(g_load_once, []() {
#ifdef GGML_BACKEND_DL
        if (const char * env_dir = std::getenv("AVF_BACKEND_DIR"); env_dir && env_dir[0] != '\0') {
            ggml_backend_load_all_from_path(env_dir);
        }
        const std::string dir = current_module_dir();
        if (ggml_backend_dev_count() == 0 && !dir.empty()) {
            ggml_backend_load_all_from_path(dir.c_str());
            if (ggml_backend_dev_count() == 0) {
                std::error_code ec;
                const std::filesystem::path bin_dir = std::filesystem::path(dir) / "bin";
                if (std::filesystem::is_directory(bin_dir, ec)) {
                    ggml_backend_load_all_from_path(bin_dir.string().c_str());
                }
            }
        }
        if (ggml_backend_dev_count() == 0) {
            ggml_backend_load_all();
        }
#else
        ggml_backend_load_all();
#endif
    });
}

size_t device_count() {
    ensure_ggml_loaded();
    return ggml_backend_dev_count();
}

std::vector<avf_device_info_t> enumerate_devices(bool include_memory) {
    std::vector<avf_device_info_t> out(device_count());
    fill_devices(out.data(), out.size(), include_memory);
    return out;
}

void fill_devices(avf_device_info_t * out, size_t n, bool include_memory) {
    int32_t vk_idx = 0;
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        auto & info = out[i];
        info = {};
        info.index = static_cast<int32_t>(i);
        info.vulkan_index = -1;

        const char * nm = ggml_backend_dev_name(dev);
        const char * desc = ggml_backend_dev_description(dev);
        if (nm)   std::snprintf(info.name, sizeof(info.name), "%s", nm);
        if (desc) std::snprintf(info.description, sizeof(info.description), "%s", desc);

        const std::string lname = to_lower(info.name);
        const enum ggml_backend_dev_type dt = ggml_backend_dev_type(dev);
        if (is_npu_name(lname) || is_npu_name(to_lower(info.description))) {
            info.type = AVF_DEVICE_NPU;
        } else if (dt == GGML_BACKEND_DEVICE_TYPE_GPU) {
            info.type = AVF_DEVICE_GPU;
        } else if (dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            info.type = AVF_DEVICE_IGPU;
        } else {
            info.type = AVF_DEVICE_CPU;
        }
        const auto registry = ggml_backend_dev_backend_reg(dev);
        const char * registry_name = registry ? ggml_backend_reg_name(registry) : nullptr;
        if (registry_name && to_lower(registry_name) == "vulkan") {
            info.vulkan_index = vk_idx++;
        }

        if (include_memory) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            info.free_memory_bytes = static_cast<uint64_t>(free_b);
            info.total_memory_bytes = static_cast<uint64_t>(total_b);
        }
    }
}

int32_t clamp_threads(int32_t requested, uint32_t max_threads, int32_t fallback_threads) {
    int32_t effective = requested > 0 ? requested : fallback_threads;
    if (effective < 1) {
        effective = 1;
    }
    if (max_threads > 0 && static_cast<uint32_t>(effective) > max_threads) {
        effective = static_cast<int32_t>(std::min<uint32_t>(max_threads, 1024u));
    }
    return effective;
}

avf_status_t enforce_vram_budget(avf_backend_mode_t requested_mode,
                                 int32_t requested_device_index,
                                 const char * model_path,
                                 uint32_t max_vram_mb,
                                 ResolvedDevice & dev,
                                 bool cpu_or_vulkan_only) {
    if (max_vram_mb == 0 || !dev.use_gpu || !model_path || !model_path[0]) {
        return AVF_OK;
    }
    std::error_code ec;
    const auto size_bytes = std::filesystem::file_size(model_path, ec);
    if (ec || size_bytes == 0) {
        return AVF_OK;
    }
    const double est_mb_d = std::ceil((static_cast<double>(size_bytes) * 1.15) / (1024.0 * 1024.0));
    const uint64_t est_mb = static_cast<uint64_t>(std::max(1.0, est_mb_d));
    if (est_mb <= static_cast<uint64_t>(max_vram_mb)) {
        return AVF_OK;
    }
    if (requested_mode == AVF_BACKEND_AUTO && requested_device_index < 0) {
        return resolve_device(AVF_BACKEND_CPU, -1, dev, cpu_or_vulkan_only);
    }
    return core::fail(
        AVF_ERR_OOM,
        "Model estimated VRAM (" + std::to_string(est_mb) +
            " MB) exceeds max_vram_mb budget (" + std::to_string(max_vram_mb) + " MB)");
}

avf_status_t resolve_device(avf_backend_mode_t mode,
                            int32_t requested_device_index,
                            ResolvedDevice & out,
                            bool cpu_or_vulkan_only) {
    // Fast-path explicit CPU mode without loading or enumerating GPU drivers (Vulkan/Mesa/CUDA/OpenCL).
    if (mode == AVF_BACKEND_CPU && requested_device_index < 0) {
        out.ggml_index = 0;
        out.vulkan_index = -1;
        out.use_gpu = false;
        out.type = AVF_DEVICE_CPU;
        out.backend_label = "cpu";
        out.qvac_backend = "cpu";
        return AVF_OK;
    }

    const auto devs = enumerate_devices(false);
    if (devs.empty()) {
        return core::fail(AVF_ERR_RUNTIME, "No GGML backend devices available");
    }

    const auto supported = [cpu_or_vulkan_only](const avf_device_info_t & device) {
        return !cpu_or_vulkan_only || device.type == AVF_DEVICE_CPU || device.vulkan_index >= 0;
    };
    const avf_device_info_t * chosen = nullptr;

    if (requested_device_index >= 0) {
        for (const auto & d : devs) {
            if (d.index == requested_device_index) {
                chosen = &d;
                break;
            }
        }
        if (!chosen) {
            return core::fail(AVF_ERR_INVALID_ARG,
                              "Requested device_index " + std::to_string(requested_device_index) + " is out of range");
        }
        if (!supported(*chosen) || (mode != AVF_BACKEND_AUTO && !matches_mode(*chosen, mode))) {
            return core::fail(AVF_ERR_UNSUPPORTED_BACKEND,
                              std::string("Device '") + chosen->name + "' does not match requested backend mode");
        }
    } else {
        int best_score = -1;
        for (const auto & d : devs) {
            if (!supported(d) || !matches_mode(d, mode)) continue;
            const int sc = score_device(d);
            if (sc > best_score) {
                best_score = sc;
                chosen = &d;
            }
        }
        if (!chosen) {
            if (mode == AVF_BACKEND_GPU) {
                return core::fail(AVF_ERR_NO_GPU, "GPU backend requested but no GPU device found (silent CPU fallback disabled)");
            }
            return core::fail(AVF_ERR_UNSUPPORTED_BACKEND,
                              "Requested backend mode is not available on this system (silent CPU fallback disabled)");
        }
    }

    out.ggml_index = chosen->index;
    out.vulkan_index = chosen->vulkan_index;
    out.type = chosen->type;
    out.use_gpu = is_gpu_type(chosen->type);

    if (!out.use_gpu) {
        out.backend_label = "cpu (" + std::string(chosen->description) + ")";
        out.qvac_backend = "cpu";
    } else {
        out.backend_label = std::string(chosen->name) + " (" + std::string(chosen->description) + ")";
        const std::string lname = to_lower(chosen->name);
        if (lname.find("opencl") != std::string::npos) {
            out.qvac_backend = "opencl";
        } else {
            out.qvac_backend = ""; // let n_gpu_layers + vulkan_device / metal handle it
        }
    }
    return AVF_OK;
}

} // namespace assistvoxflow::backend
