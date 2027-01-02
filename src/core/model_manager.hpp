#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace assistvoxflow::core {

enum class ModelManagerError {
    Ok = 0,
    InvalidArg,
    Io,
    Json,
    NotFound,
    Network,
    Checksum,
    Cancelled,
    Unsupported,
};

struct CatalogEntry {
    std::string kind;
    std::string name;
    std::string quant;
    std::string filename;
    std::string url;
    std::string sha256;
    std::uint32_t min_vram_mb = 0;
    std::uint32_t min_ram_mb = 0;
    std::uint32_t estimated_vram_mb = 0;
    std::uint32_t estimated_ram_mb = 0;
};

struct ModelManagerResult {
    ModelManagerError error = ModelManagerError::Ok;
    std::string message;
    std::filesystem::path path;

    [[nodiscard]] bool ok() const noexcept { return error == ModelManagerError::Ok; }
};

using DownloadProgressFn = std::function<bool(std::uint64_t downloaded, std::uint64_t total)>;

// The view borrows override_storage for file overrides, otherwise static catalog bytes.
[[nodiscard]] std::string_view load_catalog_json(std::string & override_storage);
[[nodiscard]] std::filesystem::path default_cache_root();
[[nodiscard]] std::filesystem::path default_model_cache_dir();

[[nodiscard]] std::optional<CatalogEntry> find_catalog_entry(
    std::string_view kind,
    std::string_view name,
    std::string_view quant
);

[[nodiscard]] std::string compute_file_sha256(const std::filesystem::path & path);
[[nodiscard]] bool verify_file_sha256(
    const std::filesystem::path & path,
    std::string_view expected_hex
);

[[nodiscard]] ModelManagerResult resolve_cached_model(
    std::string_view kind,
    std::string_view name,
    std::string_view quant,
    const std::filesystem::path & cache_dir = {},
    bool verify = false
);

[[nodiscard]] ModelManagerResult download_model(
    std::string_view kind,
    std::string_view name,
    std::string_view quant,
    const std::filesystem::path & cache_dir = {},
    const std::atomic<bool> * cancel_flag = nullptr,
    const DownloadProgressFn & on_progress = {}
);

[[nodiscard]] ModelManagerResult delete_cached_model(
    std::string_view kind,
    std::string_view name,
    std::string_view quant,
    const std::filesystem::path & cache_dir = {}
);

}  // namespace assistvoxflow::core
