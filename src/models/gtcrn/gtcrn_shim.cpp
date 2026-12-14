#include "backend/device_policy.hpp"
#include "core/mini_json.hpp"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/module.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::assets {

namespace {

struct SafetensorsEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t begin = 0;
    size_t end = 0;
    size_t elements = 1;
};

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant != 0) {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            f = sign | (exp << 23) | (mant << 13);
        } else {
            f = sign;
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

float bf16_to_fp32(uint16_t b) {
    uint32_t f = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

core::TensorShape vec_to_shape(const std::vector<int64_t> & v) {
    core::TensorShape s{};
    s.rank = v.size();
    for (size_t i = 0; i < v.size() && i < core::kMaxTensorRank; ++i) {
        s.dims[i] = v[i];
    }
    return s;
}

class SafetensorsSource final : public TensorSource {
public:
    explicit SafetensorsSource(const std::filesystem::path & path) : path_(path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("Failed to open SafeTensors file: " + path.string());
        }
        const auto end = static_cast<std::streamoff>(f.tellg());
        if (end < 8 || static_cast<uintmax_t>(end) > std::numeric_limits<size_t>::max() ||
            static_cast<uintmax_t>(end) > std::numeric_limits<std::streamsize>::max()) {
            throw std::runtime_error("Truncated SafeTensors file: " + path.string());
        }
        const auto file_size = static_cast<size_t>(end);
        f.seekg(0);
        unsigned char length_bytes[8];
        if (!f.read(reinterpret_cast<char *>(length_bytes), sizeof(length_bytes))) {
            throw std::runtime_error("Failed to read SafeTensors header length: " + path.string());
        }
        uint64_t hdr_len = 0;
        for (size_t i = 0; i < sizeof(length_bytes); ++i) {
            hdr_len |= static_cast<uint64_t>(length_bytes[i]) << (8 * i);
        }
        if (hdr_len == 0 || hdr_len > file_size - sizeof(length_bytes)) {
            throw std::runtime_error("Invalid SafeTensors header length: " + path.string());
        }
        std::string hdr_json(hdr_len, '\0');
        if (!f.read(hdr_json.data(), static_cast<std::streamsize>(hdr_len))) {
            throw std::runtime_error("Failed to read SafeTensors header: " + path.string());
        }
        const size_t data_offset = 8 + static_cast<size_t>(hdr_len);
        raw_data_.resize(file_size - data_offset);
        if (!raw_data_.empty() &&
            !f.read(reinterpret_cast<char *>(raw_data_.data()), static_cast<std::streamsize>(raw_data_.size()))) {
            throw std::runtime_error("Failed to read SafeTensors payload: " + path.string());
        }

        const auto j = assistvoxflow::core::JsonValue::parse(hdr_json);
        if (!j.is_object()) throw std::runtime_error("SafeTensors header must be an object");
        for (const auto & [key, val] : j.as_object()) {
            if (key == "__metadata__") continue;
            SafetensorsEntry e;
            e.dtype = val.at("dtype").as_string();
            const auto & shape = val.at("shape");
            const auto & offsets = val.at("data_offsets");
            auto read_unsigned = [&](const assistvoxflow::core::JsonValue & value) -> uint64_t {
                if (!value.is_integer() || !value.is_unsigned()) {
                    throw std::runtime_error("Invalid SafeTensors integer for: " + key);
                }
                return value.as_u64();
            };
            if (!shape.is_array() || shape.size() > core::kMaxTensorRank ||
                !offsets.is_array() || offsets.size() != 2) {
                throw std::runtime_error("Invalid SafeTensors shape or offsets for: " + key);
            }
            for (const auto & value : shape.as_array()) {
                const auto dim = read_unsigned(value);
                constexpr uint64_t max_elements = static_cast<uint64_t>(std::min<uintmax_t>(
                    (std::numeric_limits<size_t>::max)(), (std::numeric_limits<int64_t>::max)()));
                if (dim > max_elements || (dim && e.elements > max_elements / dim)) {
                    throw std::runtime_error("SafeTensors shape is too large for: " + key);
                }
                e.shape.push_back(static_cast<int64_t>(dim));
                e.elements *= static_cast<size_t>(dim);
            }
            const auto begin = read_unsigned(offsets[0]);
            const auto end = read_unsigned(offsets[1]);
            if (begin > end || end > raw_data_.size()) {
                throw std::runtime_error("SafeTensors offsets outside payload for: " + key);
            }
            e.begin = static_cast<size_t>(begin);
            e.end = static_cast<size_t>(end);
            const size_t width = e.dtype == "I64" ? 8 :
                (e.dtype == "F32" || e.dtype == "I32") ? 4 :
                (e.dtype == "F16" || e.dtype == "BF16") ? 2 : 0;
            const size_t nbytes = e.end - e.begin;
            if (width && (nbytes % width != 0 || nbytes / width != e.elements)) {
                throw std::runtime_error("SafeTensors shape and payload size differ for: " + key);
            }
            entries_.emplace(key, std::move(e));
        }
    }

    const std::filesystem::path & source_path() const noexcept override { return path_; }

    bool has_tensor(std::string_view name) const noexcept override {
        return entries_.find(name) != entries_.end();
    }

    TensorMetadata require_metadata(std::string_view name) const override {
        const auto & e = find_entry(name);
        return TensorMetadata{std::string(name), e.dtype, e.shape};
    }

    std::vector<TensorMetadata> tensors() const override {
        std::vector<TensorMetadata> out;
        out.reserve(entries_.size());
        for (const auto & kv : entries_) out.push_back(require_metadata(kv.first));
        return out;
    }

    void release_storage() const override {
        raw_data_.clear();
        raw_data_.shrink_to_fit();
    }

    RawTensorData require_tensor_data(std::string_view name) const override {
        const auto & e = find_entry(name);
        RawTensorData out;
        out.metadata = TensorMetadata{std::string(name), e.dtype, e.shape};
        check_storage(e);
        const size_t nbytes = e.end - e.begin;
        out.bytes.resize(nbytes);
        if (nbytes > 0) std::memcpy(out.bytes.data(), raw_data_.data() + e.begin, nbytes);
        return out;
    }

    std::vector<float> require_f32(
        std::string_view name,
        const std::optional<std::vector<int64_t>> & expected_shape = std::nullopt) const override {
        const auto & e = find_entry(name);
        if (expected_shape.has_value() && e.shape != *expected_shape) {
            throw std::runtime_error("Tensor shape mismatch for: " + std::string(name));
        }
        check_storage(e);
        if (e.dtype != "F32" && e.dtype != "F16" && e.dtype != "BF16") {
            throw std::runtime_error("Unsupported SafeTensors dtype " + e.dtype + " for " + std::string(name));
        }
        const size_t n_elems = e.elements;
        std::vector<float> out(n_elems);
        if (out.empty()) return out;
        const auto * src = reinterpret_cast<const unsigned char *>(raw_data_.data() + e.begin);
        const uint16_t endian_probe = 1;
        const bool little_endian = *reinterpret_cast<const unsigned char *>(&endian_probe) == 1;
        if (e.dtype == "F32") {
            if (little_endian) {
                std::memcpy(out.data(), src, n_elems * sizeof(float));
            } else {
                for (size_t i = 0; i < n_elems; ++i) {
                    const auto * p = src + i * 4;
                    const uint32_t bits = uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
                        (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
                    std::memcpy(&out[i], &bits, sizeof(bits));
                }
            }
        } else {
            const auto convert = e.dtype == "F16" ? fp16_to_fp32 : bf16_to_fp32;
            for (size_t i = 0; i < n_elems; ++i) {
                const uint16_t bits = uint16_t(src[2 * i]) | (uint16_t(src[2 * i + 1]) << 8);
                out[i] = convert(bits);
            }
        }
        return out;
    }

    std::optional<std::vector<float>> optional_f32(
        std::string_view name,
        const std::optional<std::vector<int64_t>> & expected_shape = std::nullopt) const override {
        if (!has_tensor(name)) return std::nullopt;
        return require_f32(name, expected_shape);
    }

    int64_t require_i64_scalar(std::string_view name) const override {
        const auto & e = find_entry(name);
        check_storage(e);
        if (e.dtype != "I64" || e.elements != 1) {
            throw std::runtime_error("Expected SafeTensors I64 scalar for: " + std::string(name));
        }
        uint64_t bits = 0;
        for (size_t i = 0; i < sizeof(bits); ++i) {
            bits |= std::to_integer<uint64_t>(raw_data_[e.begin + i]) << (8 * i);
        }
        int64_t v = 0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

private:
    void check_storage(const SafetensorsEntry & e) const {
        if (e.end > raw_data_.size()) throw std::runtime_error("SafeTensors storage was released");
    }

    const SafetensorsEntry & find_entry(std::string_view name) const {
        auto it = entries_.find(name);
        if (it == entries_.end()) {
            throw std::runtime_error("Missing tensor in SafeTensors: " + std::string(name));
        }
        return it->second;
    }

    std::filesystem::path path_;
    mutable std::vector<std::byte> raw_data_;
    std::map<std::string, SafetensorsEntry, std::less<>> entries_;
};

} // namespace

ggml_type ggml_type_for_tensor_dtype(std::string_view dtype) {
    if (dtype == "F32") return GGML_TYPE_F32;
    if (dtype == "F16") return GGML_TYPE_F16;
    if (dtype == "BF16") return GGML_TYPE_BF16;
    if (dtype == "I32") return GGML_TYPE_I32;
    if (dtype == "I64") return GGML_TYPE_I64;
    throw std::runtime_error("Unsupported SafeTensors dtype: " + std::string(dtype));
}

std::shared_ptr<const TensorSource> open_tensor_source(const std::filesystem::path & path) {
    return std::make_shared<SafetensorsSource>(path);
}

std::shared_ptr<const TensorSource> open_tensor_source(const std::filesystem::path & path, TensorSourceOptions) {
    return std::make_shared<SafetensorsSource>(path);
}

TensorDataF32 TensorSource::require_f32_tensor(std::string_view name) const {
    const auto md = require_metadata(name);
    return {vec_to_shape(md.shape), require_f32(name, std::nullopt)};
}

TensorDataF32 TensorSource::require_f32_tensor(std::string_view name,
                                               std::initializer_list<int64_t> expected_shape) const {
    std::vector<int64_t> exp(expected_shape);
    return {vec_to_shape(exp), require_f32(name, exp)};
}

void TensorSource::set_backend_tensor(ggml_tensor * tensor, std::string_view name,
                                      TensorStorageType, const std::vector<int64_t> & expected_shape) const {
    set_backend_f32_tensor(tensor, name, expected_shape);
}

void TensorSource::set_backend_f32_tensor(ggml_tensor * tensor, std::string_view name,
                                          const std::vector<int64_t> & expected_shape) const {
    const auto vals = require_f32(name, expected_shape);
    ggml_backend_tensor_set(tensor, vals.data(), 0, vals.size() * sizeof(float));
}

} // namespace engine::assets

namespace engine::core {

TensorShape TensorShape::from_dims(std::initializer_list<int64_t> dims_init) {
    TensorShape s{};
    s.rank = dims_init.size();
    size_t i = 0;
    for (int64_t d : dims_init) {
        if (i < kMaxTensorRank) s.dims[i++] = d;
    }
    return s;
}

int64_t TensorShape::at(size_t index) const {
    if (index >= rank) throw std::runtime_error("TensorShape::at out of range");
    return dims[index];
}

int64_t TensorShape::last_dim() const {
    return rank > 0 ? dims[rank - 1] : 1;
}

int64_t TensorShape::prefix_elements() const {
    int64_t p = 1;
    for (size_t i = 0; i + 1 < rank; ++i) p *= dims[i];
    return p;
}

int64_t TensorShape::num_elements() const {
    int64_t p = 1;
    for (size_t i = 0; i < rank; ++i) p *= dims[i];
    return p;
}

TensorShape TensorShape::with_last_dim(int64_t value) const {
    TensorShape s = *this;
    if (s.rank > 0) s.dims[s.rank - 1] = value;
    return s;
}

std::string TensorShape::to_string() const {
    std::string out = "[";
    for (size_t i = 0; i < rank; ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(dims[i]);
    }
    out += "]";
    return out;
}

bool TensorValue::valid() const noexcept {
    return tensor != nullptr;
}

std::array<int64_t, kMaxTensorRank> to_ggml_dims(const TensorShape & shape) {
    std::array<int64_t, kMaxTensorRank> out = {1, 1, 1, 1};
    for (size_t i = 0; i < shape.rank && i < kMaxTensorRank; ++i) {
        out[i] = shape.dims[shape.rank - 1 - i];
    }
    return out;
}

int logical_axis_to_ggml_axis(size_t rank, int logical_axis) {
    if (logical_axis < 0) logical_axis += static_cast<int>(rank);
    return static_cast<int>(rank) - 1 - logical_axis;
}

ggml_backend_t init_backend(const BackendConfig & config) {
    assistvoxflow::backend::ensure_ggml_loaded();
    ggml_backend_t b = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!b) throw std::runtime_error("Failed to initialize GGML CPU backend");
    set_backend_threads(b, config.threads > 0 ? config.threads : 1);
    return b;
}

bool is_host_backend(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    return dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

void set_backend_threads(ggml_backend_t backend, int threads) {
    if (!backend || threads <= 0 || !is_host_backend(backend)) return;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) return;
    auto fn = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (fn) fn(backend, threads);
}

BackendType backend_type(ggml_backend_t) {
    return BackendType::Cpu;
}

std::vector<ggml_backend_buffer_type_t> cpu_extra_buffer_types(ggml_backend_t) {
    return {};
}

bool buffer_type_supports_matmul_weight(ggml_backend_t, ggml_backend_buffer_type_t, ggml_type, int64_t, int64_t) {
    return false;
}

void trim_backend_pools(ggml_backend_t) {}
void release_backend_graph_resources(ggml_backend_t, ggml_cgraph *, bool) {}
void release_backend_graph_resources(BackendType, ggml_backend_t, ggml_cgraph *, bool) {}
void validate_backend_graph_supported(ggml_backend_t, ggml_cgraph *, const char *) {}

ggml_backend_graph_plan_t create_backend_graph_plan_if_host(ggml_backend_t backend, ggml_cgraph * graph) {
    if (!backend || !graph || !is_host_backend(backend)) return nullptr;
    return ggml_backend_graph_plan_create(backend, graph);
}

void free_backend_graph_plan(ggml_backend_t backend, ggml_backend_graph_plan_t & plan) {
    if (plan && backend) {
        ggml_backend_graph_plan_free(backend, plan);
    }
    plan = nullptr;
}

ggml_status compute_backend_graph(ggml_backend_t backend, ggml_cgraph * graph,
                                  ggml_backend_graph_plan_t plan, const char *) {
    if (plan) return ggml_backend_graph_plan_compute(backend, plan);
    return ggml_backend_graph_compute(backend, graph);
}

void write_tensor_f32(const TensorValue & tensor, const float * values, size_t count) {
    ggml_backend_tensor_set(tensor.tensor, values, 0, count * sizeof(float));
}

void write_tensor_f32(const TensorValue & tensor, const std::vector<float> & values) {
    write_tensor_f32(tensor, values.data(), values.size());
}

void read_tensor_f32_into(const ggml_tensor * tensor, std::vector<float> & values) {
    const size_t n = static_cast<size_t>(ggml_nelements(tensor));
    values.resize(n);
    ggml_backend_tensor_get(tensor, values.data(), 0, n * sizeof(float));
}

TensorValue wrap_tensor(ggml_tensor * tensor, const TensorShape & shape, ggml_type type) {
    return TensorValue{tensor, shape, type};
}

TensorValue make_tensor(ModuleBuildContext & ctx, ggml_type type, const TensorShape & shape) {
    ggml_tensor * t = nullptr;
    const auto & d = shape.dims;
    switch (shape.rank) {
        case 1: t = ggml_new_tensor_1d(ctx.ggml, type, d[0]); break;
        case 2: t = ggml_new_tensor_2d(ctx.ggml, type, d[1], d[0]); break;
        case 3: t = ggml_new_tensor_3d(ctx.ggml, type, d[2], d[1], d[0]); break;
        case 4: t = ggml_new_tensor_4d(ctx.ggml, type, d[3], d[2], d[1], d[0]); break;
        default: throw std::runtime_error("Unsupported tensor rank in make_tensor");
    }
    return TensorValue{t, shape, type};
}

TensorValue reshape_tensor(ModuleBuildContext & ctx, const TensorValue & input, const TensorShape & target_shape) {
    const auto & d = target_shape.dims;
    ggml_tensor * t = nullptr;
    switch (target_shape.rank) {
        case 1: t = ggml_reshape_1d(ctx.ggml, input.tensor, d[0]); break;
        case 2: t = ggml_reshape_2d(ctx.ggml, input.tensor, d[1], d[0]); break;
        case 3: t = ggml_reshape_3d(ctx.ggml, input.tensor, d[2], d[1], d[0]); break;
        case 4: t = ggml_reshape_4d(ctx.ggml, input.tensor, d[3], d[2], d[1], d[0]); break;
        default: throw std::runtime_error("Unsupported tensor rank in reshape_tensor");
    }
    return TensorValue{t, target_shape, input.type};
}

bool has_backend_addressable_layout(const ggml_tensor * tensor) noexcept {
    return tensor && ggml_is_contiguous(tensor);
}

TensorValue ensure_backend_addressable_layout(ModuleBuildContext & ctx, const TensorValue & input) {
    if (ggml_is_contiguous(input.tensor)) return input;
    return TensorValue{ggml_cont(ctx.ggml, input.tensor), input.shape, input.type};
}

void validate_shape(const TensorValue & value, const TensorShape & expected, const char * name) {
    if (value.shape.rank != expected.rank) {
        throw std::runtime_error(std::string("Rank mismatch for ") + (name ? name : ""));
    }
}

void validate_last_dim(const TensorValue & value, int64_t expected, const char * name) {
    if (value.shape.last_dim() != expected) {
        throw std::runtime_error(std::string("Last dim mismatch for ") + (name ? name : ""));
    }
}

void validate_rank_between(const TensorValue & value, size_t min_rank, size_t max_rank, const char * name) {
    if (value.shape.rank < min_rank || value.shape.rank > max_rank) {
        throw std::runtime_error(std::string("Rank out of bounds for ") + (name ? name : ""));
    }
}

bool uses_host_graph_plan(BackendType type) { return type == BackendType::Cpu; }
bool uses_host_graph_plan(ggml_backend_t backend) { return is_host_backend(backend); }
void register_weight_bytes(size_t) {}
void add_uploaded_weight_bytes(size_t) {}
void emit_weight_upload_progress(const std::string &) {}

} // namespace engine::core

namespace engine::debug {
bool timing_log_enabled() noexcept { return false; }
void timing_log_scalar(const std::string &, double) {}
void timing_log_scalar(const std::string &, std::string_view) {}
void timing_log_context_reservation(const std::string &, const ggml_context *) {}
} // namespace engine::debug
