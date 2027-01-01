#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace assistvoxflow::core::detail {

enum class HttpDownloadStatus {
    Ok = 0,
    InvalidArg,
    Io,
    Network,
    Cancelled,
    Unsupported,
};

struct HttpDownloadResult {
    HttpDownloadStatus status = HttpDownloadStatus::Ok;
    std::string message;
    std::uint64_t bytes_downloaded = 0;
    std::uint64_t total_bytes = 0;
    std::uint32_t connections_used = 1;
    bool used_parallel = false;
    bool resumed = false;

    [[nodiscard]] bool ok() const noexcept { return status == HttpDownloadStatus::Ok; }
};

struct HardwareDownloadPlan {
    std::uint32_t cpu_cores = 1;
    std::uint64_t total_ram_mb = 0;
    bool is_mobile = false;
    std::uint32_t active_downloads = 1;
    std::uint32_t total_connection_budget = 4;
    std::uint32_t connections = 1;
    std::uint64_t chunk_bytes = 8ULL * 1024ULL * 1024ULL;
    std::size_t socket_buf_bytes = 256 * 1024;
    std::size_t write_buf_bytes = 256 * 1024;
    std::uint64_t min_parallel_bytes = 8ULL * 1024ULL * 1024ULL;
};

struct HttpDownloadOptions {
    std::string user_agent = "AssistVoxFlow/1.5";
    // 0 = auto-tuned dynamically based on hardware profile, file size, and active downloads.
    std::uint32_t max_connections = 0;
    std::uint64_t min_parallel_bytes = 0;
    std::uint64_t min_chunk_bytes = 0;
    std::uint64_t expected_size_bytes = 0;
    std::uint32_t max_retries = 3;
};

using HttpProgressFn = std::function<bool(std::uint64_t downloaded, std::uint64_t total)>;

// Compute hardware- and concurrency-aware download parameters for a transfer of `total_bytes`.
// Exposed for deterministic testing and observability.
[[nodiscard]] HardwareDownloadPlan plan_download_profile(
    std::uint64_t total_bytes,
    std::uint32_t active_downloads,
    const HttpDownloadOptions & options = {}
);

// Current process-wide number of active downloads managed by this engine.
[[nodiscard]] std::uint32_t active_download_count() noexcept;

// Remove sidecar metadata files (`.meta`, `.meta.tmp`) associated with `part_path`.
void remove_download_metadata(const std::filesystem::path & part_path);

// Cross-platform atomic file replace (handles Windows non-overwriting rename).
bool atomic_replace_file(const std::filesystem::path & src, const std::filesystem::path & dst, std::error_code & ec);

// Download `url` into `part_path` with:
// - Automatic server capability probe (redirect resolution + Accept-Ranges / Content-Range / ETag)
// - Dynamic hardware & multi-download concurrency scaling
// - Single-thread curl_multi (Linux/macOS/Android) / native WinHTTP (Windows) / NSURLSession (iOS)
// - Work-stealing chunk queue with HTTP keep-alive connection reuse & direct offset writes
// - Crash-safe resumable `.part.meta` tracking with ETag/size validation
// - Disk-space headroom verification + file preallocation
// - Monotonic throttled progress reporting and responsive cancellation
[[nodiscard]] HttpDownloadResult http_download_file(
    const std::string & url,
    const std::filesystem::path & part_path,
    const HttpDownloadOptions & options,
    const std::atomic<bool> * cancel_flag,
    const HttpProgressFn & on_progress
);

#if defined(__APPLE__) && defined(AVF_USE_NSURLSESSION)
// Implemented in http_downloader_apple.mm for iOS/tvOS/watchOS where libcurl is absent.
[[nodiscard]] HttpDownloadResult http_download_file_apple(
    const std::string & url,
    const std::filesystem::path & part_path,
    const HttpDownloadOptions & options,
    const std::atomic<bool> * cancel_flag,
    const HttpProgressFn & on_progress
);
#endif

}  // namespace assistvoxflow::core::detail
