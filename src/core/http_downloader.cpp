#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "core/http_downloader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <winhttp.h>
#  pragma comment(lib, "winhttp.lib")
#else
#  include <dlfcn.h>
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  if defined(__APPLE__)
#    include <TargetConditionals.h>
#    include <sys/sysctl.h>
#  endif
#endif

#if defined(AVF_USE_LINKED_CURL) && !defined(_WIN32) && !defined(AVF_USE_NSURLSESSION)
#  include <curl/curl.h>
#  include <curl/multi.h>
#endif

namespace assistvoxflow::core::detail {

namespace {

// ---------------------------------------------------------------------------
// Global active-download coordinator & hardware profiler
// ---------------------------------------------------------------------------
std::atomic<std::uint32_t> g_active_downloads{0};

struct ActiveDownloadGuard {
    std::uint32_t snapshot = 1;
    ActiveDownloadGuard() noexcept {
        snapshot = g_active_downloads.fetch_add(1, std::memory_order_acq_rel) + 1;
    }
    ~ActiveDownloadGuard() noexcept {
        g_active_downloads.fetch_sub(1, std::memory_order_acq_rel);
    }
    ActiveDownloadGuard(const ActiveDownloadGuard &) = delete;
    ActiveDownloadGuard & operator=(const ActiveDownloadGuard &) = delete;
};

struct SystemHardware {
    std::uint32_t cpu_cores = 1;
    std::uint64_t total_ram_mb = 4096;
    bool is_mobile = false;
};

SystemHardware detect_system_hardware() {
    static const SystemHardware hw = []() {
        SystemHardware h;
        const unsigned hc = std::thread::hardware_concurrency();
        h.cpu_cores = hc > 0 ? static_cast<std::uint32_t>(hc) : 2u;

#if defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            h.total_ram_mb = static_cast<std::uint64_t>(ms.ullTotalPhys / (1024ULL * 1024ULL));
        }
#elif defined(__APPLE__)
        std::uint64_t mem_bytes = 0;
        std::size_t sz = sizeof(mem_bytes);
        if (::sysctlbyname("hw.memsize", &mem_bytes, &sz, nullptr, 0) == 0 && mem_bytes > 0) {
            h.total_ram_mb = mem_bytes / (1024ULL * 1024ULL);
        }
#else
        const long pages = ::sysconf(_SC_PHYS_PAGES);
        const long page_sz = ::sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && page_sz > 0) {
            h.total_ram_mb = (static_cast<std::uint64_t>(pages) *
                              static_cast<std::uint64_t>(page_sz)) / (1024ULL * 1024ULL);
        }
#endif

#if defined(__ANDROID__) || (defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
        h.is_mobile = true;
#else
        h.is_mobile = (h.cpu_cores <= 2u || (h.total_ram_mb > 0 && h.total_ram_mb <= 3072ULL));
#endif
        return h;
    }();
    return hw;
}

bool is_cancelled(const std::atomic<bool> * flag) noexcept {
    return flag && flag->load(std::memory_order_relaxed);
}

bool sleep_cancellable_ms(int total_ms, const std::atomic<bool> * cancel_flag) {
    constexpr int kStepMs = 25;
    for (int elapsed = 0; elapsed < total_ms; elapsed += kStepMs) {
        if (is_cancelled(cancel_flag)) return false;
        const int rem = std::min(kStepMs, total_ms - elapsed);
        std::this_thread::sleep_for(std::chrono::milliseconds(rem));
    }
    return !is_cancelled(cancel_flag);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

std::string trim_ascii(std::string_view s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    std::size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

std::string sanitize_meta_token(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c >= 0x20 && c <= 0x7e && c != '\r' && c != '\n') {
            out.push_back(static_cast<char>(c));
        }
    }
    return trim_ascii(out);
}

// ---------------------------------------------------------------------------
// Disk space check & preallocation
// ---------------------------------------------------------------------------
bool check_free_space(
    const std::filesystem::path & dir,
    std::uint64_t needed_bytes,
    bool is_mobile,
    std::string & err_msg
) {
    if (needed_bytes == 0) return true;
    std::error_code ec;
    const auto sp = std::filesystem::space(dir, ec);
    if (ec) return true;  // Best-effort check.
    const std::uint64_t headroom = (is_mobile && needed_bytes < 64ULL * 1024ULL * 1024ULL)
        ? (16ULL * 1024ULL * 1024ULL)
        : (64ULL * 1024ULL * 1024ULL);
    const std::uint64_t required = needed_bytes + headroom;
    if (sp.available < required) {
        err_msg = "insufficient disk space for download (need " +
                  std::to_string((required + 1048575ULL) / (1024ULL * 1024ULL)) + " MiB, have " +
                  std::to_string(sp.available / (1024ULL * 1024ULL)) + " MiB)";
        return false;
    }
    return true;
}

bool preallocate_part_file(const std::filesystem::path & part_path, std::uint64_t total_bytes, std::string & err_msg) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(
        part_path.wstring().c_str(),
        GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err_msg = "failed to create temp file for writing";
        return false;
    }
    if (total_bytes > 0) {
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(total_bytes);
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
            CloseHandle(h);
            err_msg = "failed to preallocate temp file";
            return false;
        }
    }
    CloseHandle(h);
    return true;
#else
    const int fd = ::open(part_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) {
        err_msg = "failed to create temp file for writing";
        return false;
    }
    bool ok = true;
    if (total_bytes > 0) {
#  if defined(__linux__) && !defined(__ANDROID__)
        const int frc = ::posix_fallocate(fd, 0, static_cast<off_t>(total_bytes));
        if (frc != 0) {
            if (frc == ENOSPC) {
                ok = false;
                err_msg = "insufficient disk space while preallocating temp file";
            } else {
                // Fallback for filesystems that do not support posix_fallocate (e.g. FAT/tmpfs).
                if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
                    ok = false;
                    err_msg = "failed to preallocate temp file";
                }
            }
        }
#  elif defined(__APPLE__)
        fstore_t store{};
        store.fst_flags = F_ALLOCATECONTIG;
        store.fst_posmode = F_PEOFPOSMODE;
        store.fst_offset = 0;
        store.fst_length = static_cast<off_t>(total_bytes);
        if (::fcntl(fd, F_PREALLOCATE, &store) == -1) {
            store.fst_flags = F_ALLOCATEALL;
            ::fcntl(fd, F_PREALLOCATE, &store);
        }
        if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
            ok = false;
            err_msg = "failed to preallocate temp file";
        }
#  else
        if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
            ok = false;
            err_msg = "failed to preallocate temp file";
        }
#  endif
    }
    ::close(fd);
    return ok;
#endif
}

// ---------------------------------------------------------------------------
// Crash-safe segmented resume metadata (.part.meta)
// ---------------------------------------------------------------------------
struct DownloadChunk {
    std::uint64_t start = 0;
    std::uint64_t end = 0;   // inclusive
    std::uint64_t done = 0;  // bytes written in [start, end]
    std::uint32_t retries = 0;
    bool in_flight = false;

    [[nodiscard]] std::uint64_t length() const noexcept {
        return (end >= start) ? (end - start + 1) : 0;
    }
    [[nodiscard]] bool finished() const noexcept {
        return done >= length();
    }
    [[nodiscard]] std::uint64_t next_offset() const noexcept {
        return start + done;
    }
};

struct SegmentMeta {
    std::uint64_t total_bytes = 0;
    std::string etag;
    std::vector<DownloadChunk> chunks;
};

std::filesystem::path meta_path_for(const std::filesystem::path & part_path) {
    return std::filesystem::path(part_path.string() + ".meta");
}

bool load_segment_meta(const std::filesystem::path & part_path, SegmentMeta & out) {
    std::ifstream ifs(meta_path_for(part_path), std::ios::binary);
    if (!ifs) return false;
    std::string line;
    if (!std::getline(ifs, line) || trim_ascii(line) != "v1") return false;

    SegmentMeta m;
    std::size_t expected_count = 0;
    while (std::getline(ifs, line)) {
        const std::string t = trim_ascii(line);
        if (t.empty()) continue;
        if (t.rfind("total=", 0) == 0) {
            m.total_bytes = std::strtoull(t.c_str() + 6, nullptr, 10);
        } else if (t.rfind("etag=", 0) == 0) {
            m.etag = sanitize_meta_token(std::string_view(t).substr(5));
        } else if (t.rfind("count=", 0) == 0) {
            expected_count = static_cast<std::size_t>(std::strtoull(t.c_str() + 6, nullptr, 10));
            if (expected_count == 0 || expected_count > 1024) return false;
            m.chunks.reserve(expected_count);
        } else {
            DownloadChunk c;
            char * p1 = nullptr;
            char * p2 = nullptr;
            char * p3 = nullptr;
            c.start = std::strtoull(t.c_str(), &p1, 10);
            if (!p1 || *p1 == '\0') return false;
            c.end = std::strtoull(p1, &p2, 10);
            if (!p2 || *p2 == '\0') return false;
            c.done = std::strtoull(p2, &p3, 10);
            if (c.end < c.start || c.done > c.length()) return false;
            m.chunks.push_back(c);
        }
    }
    if (m.total_bytes == 0 || m.chunks.empty() || m.chunks.size() != expected_count) return false;

    // Validate full contiguous coverage [0, total_bytes - 1]
    std::uint64_t cursor = 0;
    for (const auto & c : m.chunks) {
        if (c.start != cursor || c.end >= m.total_bytes) return false;
        cursor = c.end + 1;
    }
    if (cursor != m.total_bytes) return false;
    out = std::move(m);
    return true;
}

void save_segment_meta(const std::filesystem::path & part_path, const SegmentMeta & meta) {
    const auto mp = meta_path_for(part_path);
    const auto tmp = std::filesystem::path(mp.string() + ".tmp");
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return;
        ofs << "v1\n"
            << "total=" << meta.total_bytes << "\n"
            << "etag=" << sanitize_meta_token(meta.etag) << "\n"
            << "count=" << meta.chunks.size() << "\n";
        for (const auto & c : meta.chunks) {
            ofs << c.start << ' ' << c.end << ' ' << c.done << '\n';
        }
        ofs.flush();
        if (!ofs) return;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, mp, ec);
    if (ec) {
        std::filesystem::remove(mp, ec);
        ec.clear();
        std::filesystem::rename(tmp, mp, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }
}

std::vector<DownloadChunk> build_chunk_plan(std::uint64_t total_bytes, std::uint64_t chunk_bytes) {
    std::vector<DownloadChunk> chunks;
    if (total_bytes == 0) return chunks;
    const std::uint64_t step = std::max<std::uint64_t>(chunk_bytes, 16ULL * 1024ULL);
    std::uint64_t offset = 0;
    while (offset < total_bytes) {
        const std::uint64_t remaining = total_bytes - offset;
        const std::uint64_t len = (remaining <= step + (step / 4)) ? remaining : step;
        DownloadChunk c;
        c.start = offset;
        c.end = offset + len - 1;
        c.done = 0;
        chunks.push_back(c);
        offset += len;
    }
    return chunks;
}

// ---------------------------------------------------------------------------
// Monotonic throttled progress reporter (thread-safe)
// ---------------------------------------------------------------------------
class ProgressTracker {
public:
    ProgressTracker(
        std::uint64_t initial_downloaded,
        std::uint64_t total_bytes,
        const HttpProgressFn & cb,
        const std::atomic<bool> * external_cancel
    ) : downloaded_(initial_downloaded),
        total_(total_bytes),
        cb_(cb),
        external_cancel_(external_cancel),
        last_reported_(initial_downloaded),
        last_tp_(std::chrono::steady_clock::now()) {}

    void set_total(std::uint64_t total) noexcept {
        total_.store(total, std::memory_order_relaxed);
    }

    void reset_downloaded(std::uint64_t value) noexcept {
        downloaded_.store(value, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu_);
        last_reported_ = value;
        last_tp_ = std::chrono::steady_clock::now();
    }

    [[nodiscard]] bool cancelled() const noexcept {
        return internal_cancel_.load(std::memory_order_relaxed) || is_cancelled(external_cancel_);
    }

    void request_cancel() noexcept {
        internal_cancel_.store(true, std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t downloaded() const noexcept {
        return downloaded_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t total() const noexcept {
        return total_.load(std::memory_order_relaxed);
    }

    bool add_bytes(std::uint64_t delta, bool force = false) {
        const std::uint64_t cur = downloaded_.fetch_add(delta, std::memory_order_relaxed) + delta;
        if (cancelled()) return false;
        if (!cb_) return true;
        const std::uint64_t tot = total_.load(std::memory_order_relaxed);
        const bool done = (tot > 0 && cur >= tot);
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = std::chrono::steady_clock::now();
        const bool elapsed = (now - last_tp_) >= std::chrono::milliseconds(100);
        const bool step = (cur >= last_reported_ + (512ULL * 1024ULL));
        if (force || done || (cur > last_reported_ && (elapsed || step))) {
            last_reported_ = cur;
            last_tp_ = now;
            if (!cb_(cur, tot)) {
                internal_cancel_.store(true, std::memory_order_relaxed);
                return false;
            }
        }
        return true;
    }

    bool emit_now() {
        return add_bytes(0, true);
    }

private:
    std::atomic<std::uint64_t> downloaded_{0};
    std::atomic<std::uint64_t> total_{0};
    std::atomic<bool> internal_cancel_{false};
    const HttpProgressFn & cb_;
    const std::atomic<bool> * external_cancel_ = nullptr;
    std::mutex mu_;
    std::uint64_t last_reported_ = 0;
    std::chrono::steady_clock::time_point last_tp_;
};

// ---------------------------------------------------------------------------
// Server capability probe result
// ---------------------------------------------------------------------------
struct ProbeInfo {
    bool reachable = false;
    bool retryable = false;
    bool supports_range = false;
    long http_status = 0;
    std::uint64_t total_bytes = 0;
    std::string effective_url;
    std::string etag;
    std::string error_message;
};

// Parse "Content-Range: bytes 0-0/12345" -> returns total (12345) or 0 if unknown.
std::uint64_t parse_content_range_total(std::string_view val) {
    const std::size_t slash = val.rfind('/');
    if (slash == std::string_view::npos || slash + 1 >= val.size()) return 0;
    const std::string total_str = trim_ascii(val.substr(slash + 1));
    if (total_str.empty() || total_str == "*") return 0;
    char * endp = nullptr;
    const unsigned long long v = std::strtoull(total_str.c_str(), &endp, 10);
    if (!endp || endp == total_str.c_str()) return 0;
    return static_cast<std::uint64_t>(v);
}

#if !defined(AVF_USE_NSURLSESSION)

// ===========================================================================
// WINDOWS NATIVE WinHTTP PARALLEL ENGINE
// ===========================================================================
#if defined(_WIN32)

struct ParsedUrlWin {
    std::wstring host;
    INTERNET_PORT port = INTERNET_DEFAULT_HTTPS_PORT;
    std::wstring path;
    bool secure = true;
};

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<std::size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string wide_to_utf8(std::wstring_view w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(static_cast<std::size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

bool parse_url_win(std::string_view url, ParsedUrlWin & out) {
    const std::wstring wurl = utf8_to_wide(url);
    if (wurl.empty()) return false;
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwHostNameLength = static_cast<DWORD>(-1);
    uc.dwUrlPathLength = static_cast<DWORD>(-1);
    uc.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        return false;
    }
    out.host.assign(uc.lpszHostName, uc.dwHostNameLength);
    out.path.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength > 0) {
        out.path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    }
    out.port = uc.nPort;
    out.secure = (uc.nScheme == INTERNET_SCHEME_HTTPS);
    return !out.host.empty();
}

std::string query_winhttp_header_utf8(HINTERNET hReq, DWORD query_id, LPCWSTR custom_name = WINHTTP_HEADER_NAME_BY_INDEX) {
    DWORD sz = 0;
    WinHttpQueryHeaders(hReq, query_id, custom_name, WINHTTP_NO_OUTPUT_BUFFER, &sz, WINHTTP_NO_HEADER_INDEX);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || sz == 0) return {};
    std::wstring buf(sz / sizeof(wchar_t), L'\0');
    if (!WinHttpQueryHeaders(hReq, query_id, custom_name, buf.data(), &sz, WINHTTP_NO_HEADER_INDEX)) return {};
    while (!buf.empty() && buf.back() == L'\0') buf.pop_back();
    return wide_to_utf8(buf);
}

std::string query_winhttp_effective_url(HINTERNET hReq, const std::string & fallback) {
    DWORD sz = 0;
    WinHttpQueryOption(hReq, WINHTTP_OPTION_URL, nullptr, &sz);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || sz == 0) return fallback;
    std::wstring buf(sz / sizeof(wchar_t), L'\0');
    if (!WinHttpQueryOption(hReq, WINHTTP_OPTION_URL, buf.data(), &sz)) return fallback;
    while (!buf.empty() && buf.back() == L'\0') buf.pop_back();
    std::string resolved = wide_to_utf8(buf);
    return resolved.empty() ? fallback : resolved;
}

HINTERNET open_winhttp_session(const std::string & user_agent, DWORD max_conns) {
    const std::wstring wua = utf8_to_wide(user_agent.empty() ? "AssistVoxFlow/1.5" : user_agent);
    HINTERNET hSession = WinHttpOpen(
        wua.c_str(),
        WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
        WINHTTP_NO_PROXY_NAME,
        WINHTTP_NO_PROXY_BYPASS,
        0);
    if (!hSession) return nullptr;
    WinHttpSetTimeouts(hSession, 15000, 25000, 30000, 60000);
    DWORD redirect_policy = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(hSession, WINHTTP_OPTION_REDIRECT_POLICY, &redirect_policy, sizeof(redirect_policy));
    DWORD conns = std::max<DWORD>(max_conns, 8);
    WinHttpSetOption(hSession, WINHTTP_OPTION_MAX_CONNS_PER_SERVER, &conns, sizeof(conns));
    WinHttpSetOption(hSession, WINHTTP_OPTION_MAX_CONNS_PER_1_0_SERVER, &conns, sizeof(conns));
    return hSession;
}

bool win_write_at_offset(HANDLE hFile, const std::uint8_t * data, std::size_t len, std::uint64_t offset) {
    if (len == 0) return true;
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(hFile, li, nullptr, FILE_BEGIN)) return false;
    while (len > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(len, 16U * 1024U * 1024U));
        DWORD written = 0;
        if (!WriteFile(hFile, data, chunk, &written, nullptr) || written == 0) return false;
        data += written;
        len -= written;
    }
    return true;
}

ProbeInfo probe_url_win(HINTERNET hSession, const std::string & url) {
    ProbeInfo info;
    info.effective_url = url;
    ParsedUrlWin pu;
    if (!parse_url_win(url, pu)) {
        info.error_message = "invalid download URL";
        return info;
    }

    auto run_probe = [&](const wchar_t * verb, const wchar_t * extra_headers) -> bool {
        HINTERNET hConnect = WinHttpConnect(hSession, pu.host.c_str(), pu.port, 0);
        if (!hConnect) {
            info.retryable = true;
            info.error_message = "WinHttpConnect failed";
            return false;
        }
        HINTERNET hReq = WinHttpOpenRequest(
            hConnect, verb, pu.path.c_str(), nullptr,
            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
            pu.secure ? WINHTTP_FLAG_SECURE : 0);
        if (!hReq) {
            WinHttpCloseHandle(hConnect);
            info.retryable = true;
            info.error_message = "WinHttpOpenRequest failed";
            return false;
        }
        const DWORD hlen = extra_headers ? static_cast<DWORD>(std::wcslen(extra_headers)) : 0;
        const BOOL ok = WinHttpSendRequest(
            hReq,
            extra_headers ? extra_headers : WINHTTP_NO_ADDITIONAL_HEADERS,
            hlen,
            WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
            WinHttpReceiveResponse(hReq, nullptr);
        if (!ok) {
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConnect);
            info.retryable = true;
            info.error_message = "WinHTTP probe request failed";
            return false;
        }

        DWORD status = 0;
        DWORD sz = sizeof(status);
        WinHttpQueryHeaders(
            hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            WINHTTP_HEADER_NAME_BY_INDEX, &status, &sz, WINHTTP_NO_HEADER_INDEX);
        info.http_status = static_cast<long>(status);
        info.effective_url = query_winhttp_effective_url(hReq, url);

        if (status == 200 || status == 206) {
            info.reachable = true;
            const std::string etag = sanitize_meta_token(query_winhttp_header_utf8(hReq, WINHTTP_QUERY_ETAG));
            if (!etag.empty()) {
                info.etag = etag;
            } else if (info.etag.empty()) {
                info.etag = sanitize_meta_token(query_winhttp_header_utf8(hReq, WINHTTP_QUERY_LAST_MODIFIED));
            }
            if (status == 206) {
                const std::string cr = query_winhttp_header_utf8(hReq, WINHTTP_QUERY_CONTENT_RANGE);
                const std::uint64_t cr_total = parse_content_range_total(cr);
                if (cr_total > 0) {
                    info.total_bytes = cr_total;
                    info.supports_range = true;
                }
            } else {
                const std::string cl = trim_ascii(query_winhttp_header_utf8(hReq, WINHTTP_QUERY_CONTENT_LENGTH));
                if (!cl.empty()) {
                    info.total_bytes = std::strtoull(cl.c_str(), nullptr, 10);
                }
                const std::string ar = to_lower_ascii(query_winhttp_header_utf8(hReq, WINHTTP_QUERY_ACCEPT_RANGES));
                if (ar.find("bytes") != std::string::npos) {
                    info.supports_range = true;
                }
            }
        } else {
            info.retryable = (status == 429 || status >= 500);
            info.error_message = "HTTP status " + std::to_string(status);
        }

        WinHttpCloseHandle(hReq);
        WinHttpCloseHandle(hConnect);
        return true;
    };

    // 1. Lightweight HEAD probe
    run_probe(L"HEAD", nullptr);
    if (info.reachable && info.supports_range && info.total_bytes > 0) {
        return info;
    }

    // 2. Fallback 1-byte Range GET probe (handles servers blocking HEAD or omitting Accept-Ranges on HEAD)
    if (!info.reachable || !info.supports_range || info.total_bytes == 0) {
        ProbeInfo saved = info;
        info = ProbeInfo{};
        info.effective_url = url;
        run_probe(L"GET", L"Range: bytes=0-0\r\n");
        if (!info.reachable && saved.reachable) {
            info = saved;
        }
    }
    return info;
}

HttpDownloadResult download_single_stream_win(
    HINTERNET hSession,
    const std::string & url,
    const std::filesystem::path & part_path,
    std::uint64_t resume_from,
    std::uint64_t known_total,
    const std::string & known_etag,
    const HardwareDownloadPlan & plan,
    std::uint32_t max_retries,
    const std::atomic<bool> * cancel_flag,
    const HttpProgressFn & on_progress
) {
    HttpDownloadResult result;
    result.connections_used = 1;
    result.used_parallel = false;
    result.resumed = (resume_from > 0);

    std::uint64_t offset = resume_from;
    ProgressTracker tracker(offset, known_total, on_progress, cancel_flag);

    for (std::uint32_t attempt = 1; attempt <= std::max<std::uint32_t>(1, max_retries); ++attempt) {
        if (tracker.cancelled()) {
            result.status = HttpDownloadStatus::Cancelled;
            result.message = "download cancelled";
            return result;
        }
        ParsedUrlWin pu;
        if (!parse_url_win(url, pu)) {
            result.status = HttpDownloadStatus::InvalidArg;
            result.message = "invalid download URL";
            return result;
        }

        HINTERNET hConnect = WinHttpConnect(hSession, pu.host.c_str(), pu.port, 0);
        if (!hConnect) {
            if (attempt == max_retries) {
                result.status = HttpDownloadStatus::Network;
                result.message = "WinHttpConnect failed";
                return result;
            }
            if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
                result.status = HttpDownloadStatus::Cancelled;
                result.message = "download cancelled";
                return result;
            }
            continue;
        }
        HINTERNET hReq = WinHttpOpenRequest(
            hConnect, L"GET", pu.path.c_str(), nullptr,
            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
            pu.secure ? WINHTTP_FLAG_SECURE : 0);
        if (!hReq) {
            WinHttpCloseHandle(hConnect);
            if (attempt == max_retries) {
                result.status = HttpDownloadStatus::Network;
                result.message = "WinHttpOpenRequest failed";
                return result;
            }
            if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
                result.status = HttpDownloadStatus::Cancelled;
                result.message = "download cancelled";
                return result;
            }
            continue;
        }

        std::wstring headers;
        if (offset > 0) {
            headers = L"Range: bytes=" + std::to_wstring(offset) + L"-\r\n";
        }
        const BOOL sent = WinHttpSendRequest(
            hReq,
            headers.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : headers.c_str(),
            headers.empty() ? 0 : static_cast<DWORD>(headers.size()),
            WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
            WinHttpReceiveResponse(hReq, nullptr);
        if (!sent) {
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConnect);
            if (attempt == max_retries) {
                result.status = HttpDownloadStatus::Network;
                result.message = "WinHTTP request failed";
                return result;
            }
            if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
                result.status = HttpDownloadStatus::Cancelled;
                result.message = "download cancelled";
                return result;
            }
            continue;
        }

        DWORD status_code = 0;
        DWORD sc_sz = sizeof(status_code);
        WinHttpQueryHeaders(
            hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &sc_sz, WINHTTP_NO_HEADER_INDEX);

        if (status_code == 416 && offset > 0) {
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConnect);
            remove_download_metadata(part_path);
            result.status = HttpDownloadStatus::Ok;
            result.bytes_downloaded = offset;
            result.total_bytes = known_total > 0 ? known_total : offset;
            tracker.emit_now();
            return result;
        }
        if (status_code < 200 || status_code >= 300) {
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConnect);
            const bool retryable = (status_code == 429 || status_code >= 500);
            if (!retryable || attempt == max_retries) {
                result.status = HttpDownloadStatus::Network;
                result.message = "HTTP status " + std::to_string(status_code);
                return result;
            }
            if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
                result.status = HttpDownloadStatus::Cancelled;
                result.message = "download cancelled";
                return result;
            }
            continue;
        }

        const bool appending = (offset > 0 && status_code == 206);
        if (!appending) {
            offset = 0;
            tracker.reset_downloaded(0);
            result.resumed = false;
        }
        const std::string cl = trim_ascii(query_winhttp_header_utf8(hReq, WINHTTP_QUERY_CONTENT_LENGTH));
        const std::uint64_t content_len = cl.empty() ? 0 : std::strtoull(cl.c_str(), nullptr, 10);
        const std::uint64_t total = (content_len > 0) ? (offset + content_len) : known_total;
        if (total > 0) tracker.set_total(total);

        std::string space_err;
        if (total > offset && !check_free_space(part_path.parent_path(), total - offset, plan.is_mobile, space_err)) {
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConnect);
            result.status = HttpDownloadStatus::Io;
            result.message = space_err;
            return result;
        }

        const std::size_t file_buf_sz = plan.is_mobile ? (256 * 1024) : (1024 * 1024);
        std::vector<char> file_buf(file_buf_sz);
        std::ofstream ofs;
        ofs.rdbuf()->pubsetbuf(file_buf.data(), static_cast<std::streamsize>(file_buf.size()));
        ofs.open(part_path, std::ios::binary | (appending ? std::ios::app : std::ios::trunc));
        if (!ofs) {
            WinHttpCloseHandle(hReq);
            WinHttpCloseHandle(hConnect);
            result.status = HttpDownloadStatus::Io;
            result.message = "failed to open temp file for writing";
            return result;
        }

        std::vector<char> buf(plan.socket_buf_bytes);
        bool net_err = false;
        bool io_err = false;
        std::uint64_t written_total = offset;

        for (;;) {
            if (tracker.cancelled()) {
                ofs.flush();
                ofs.close();
                WinHttpCloseHandle(hReq);
                WinHttpCloseHandle(hConnect);
                if (total > 0 && written_total > 0 && written_total < total) {
                    SegmentMeta sm{total, known_etag, {{0, total - 1, written_total, 0, false}}};
                    save_segment_meta(part_path, sm);
                }
                result.status = HttpDownloadStatus::Cancelled;
                result.message = "download cancelled";
                result.bytes_downloaded = written_total;
                result.total_bytes = total;
                return result;
            }
            DWORD read_bytes = 0;
            if (!WinHttpReadData(hReq, buf.data(), static_cast<DWORD>(buf.size()), &read_bytes)) {
                net_err = true;
                break;
            }
            if (read_bytes == 0) break;
            ofs.write(buf.data(), static_cast<std::streamsize>(read_bytes));
            if (!ofs) {
                io_err = true;
                break;
            }
            written_total += read_bytes;
            if (!tracker.add_bytes(read_bytes)) {
                ofs.flush();
                ofs.close();
                WinHttpCloseHandle(hReq);
                WinHttpCloseHandle(hConnect);
                if (total > 0 && written_total > 0 && written_total < total) {
                    SegmentMeta sm{total, known_etag, {{0, total - 1, written_total, 0, false}}};
                    save_segment_meta(part_path, sm);
                }
                result.status = HttpDownloadStatus::Cancelled;
                result.message = "download cancelled by progress callback";
                result.bytes_downloaded = written_total;
                result.total_bytes = total;
                return result;
            }
        }

        ofs.flush();
        if (!ofs) io_err = true;
        ofs.close();
        WinHttpCloseHandle(hReq);
        WinHttpCloseHandle(hConnect);

        if (io_err) {
            result.status = HttpDownloadStatus::Io;
            result.message = "disk write failed";
            return result;
        }
        if (!net_err) {
            remove_download_metadata(part_path);
            tracker.emit_now();
            result.status = HttpDownloadStatus::Ok;
            result.bytes_downloaded = written_total;
            result.total_bytes = total > 0 ? total : written_total;
            return result;
        }

        // Save progress and retry
        offset = written_total;
        if (total > 0 && written_total > 0 && written_total < total) {
            SegmentMeta sm{total, known_etag, {{0, total - 1, written_total, 0, false}}};
            save_segment_meta(part_path, sm);
        }
        if (attempt == max_retries) {
            result.status = HttpDownloadStatus::Network;
            result.message = "WinHttpReadData failed";
            return result;
        }
        if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
            result.status = HttpDownloadStatus::Cancelled;
            result.message = "download cancelled";
            return result;
        }
    }

    result.status = HttpDownloadStatus::Network;
    result.message = "download failed after retries";
    return result;
}

HttpDownloadResult download_parallel_win(
    HINTERNET hSession,
    const std::string & original_url,
    const ProbeInfo & probe,
    const std::filesystem::path & part_path,
    const HttpDownloadOptions & options,
    const HardwareDownloadPlan & initial_plan,
    const std::atomic<bool> * cancel_flag,
    const HttpProgressFn & on_progress,
    bool & out_fallback_single
) {
    out_fallback_single = false;
    HttpDownloadResult result;
    result.used_parallel = true;
    result.total_bytes = probe.total_bytes;

    // Prepare or resume segment metadata
    SegmentMeta meta;
    std::error_code ec;
    bool resumed = false;
    if (std::filesystem::is_regular_file(part_path, ec) &&
        static_cast<std::uint64_t>(std::filesystem::file_size(part_path, ec)) == probe.total_bytes &&
        load_segment_meta(part_path, meta) &&
        meta.total_bytes == probe.total_bytes &&
        (probe.etag.empty() || meta.etag.empty() || meta.etag == probe.etag)) {
        resumed = true;
    } else {
        remove_download_metadata(part_path);
        std::string space_err;
        if (!check_free_space(part_path.parent_path(), probe.total_bytes, initial_plan.is_mobile, space_err)) {
            result.status = HttpDownloadStatus::Io;
            result.message = space_err;
            return result;
        }
        std::string pre_err;
        if (!preallocate_part_file(part_path, probe.total_bytes, pre_err)) {
            result.status = HttpDownloadStatus::Io;
            result.message = pre_err;
            return result;
        }
        meta.total_bytes = probe.total_bytes;
        meta.etag = probe.etag;
        meta.chunks = build_chunk_plan(probe.total_bytes, initial_plan.chunk_bytes);
        save_segment_meta(part_path, meta);
    }

    std::uint64_t initial_done = 0;
    for (const auto & c : meta.chunks) initial_done += c.done;
    result.resumed = (resumed && initial_done > 0);
    if (initial_done >= probe.total_bytes) {
        remove_download_metadata(part_path);
        if (on_progress) on_progress(probe.total_bytes, probe.total_bytes);
        result.status = HttpDownloadStatus::Ok;
        result.bytes_downloaded = probe.total_bytes;
        result.connections_used = 1;
        return result;
    }

    ProgressTracker tracker(initial_done, probe.total_bytes, on_progress, cancel_flag);
    if (initial_done > 0) tracker.emit_now();

    std::mutex q_mu;
    std::string active_url = probe.effective_url.empty() ? original_url : probe.effective_url;
    bool reprobed = false;
    std::atomic<bool> abort_all{false};
    std::atomic<bool> fallback_single{false};
    std::atomic<std::uint32_t> active_workers{0};
    std::atomic<std::uint32_t> throttle_cap{initial_plan.connections};
    std::atomic<std::uint32_t> max_workers_seen{1};
    HttpDownloadStatus fatal_status = HttpDownloadStatus::Ok;
    std::string fatal_msg;
    auto last_meta_save = std::chrono::steady_clock::now();

    auto set_fatal = [&](HttpDownloadStatus st, std::string msg) {
        std::lock_guard<std::mutex> lk(q_mu);
        if (fatal_status == HttpDownloadStatus::Ok) {
            fatal_status = st;
            fatal_msg = std::move(msg);
        }
        abort_all.store(true, std::memory_order_release);
    };

    const std::uint32_t worker_count = std::min<std::uint32_t>(
        initial_plan.connections,
        static_cast<std::uint32_t>(meta.chunks.size()));
    result.connections_used = worker_count;

    auto worker_fn = [&](std::uint32_t worker_idx) {
        HANDLE hFile = CreateFileW(
            part_path.wstring().c_str(),
            GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
        if (hFile == INVALID_HANDLE_VALUE) {
            set_fatal(HttpDownloadStatus::Io, "failed to open temp file in worker");
            return;
        }

        std::vector<std::uint8_t> read_buf(initial_plan.socket_buf_bytes);
        std::vector<std::uint8_t> write_buf;
        write_buf.reserve(initial_plan.write_buf_bytes);

        HINTERNET hConnect = nullptr;
        std::wstring conn_host;
        INTERNET_PORT conn_port = 0;

        auto close_connect = [&]() {
            if (hConnect) {
                WinHttpCloseHandle(hConnect);
                hConnect = nullptr;
                conn_host.clear();
                conn_port = 0;
            }
        };

        for (;;) {
            if (abort_all.load(std::memory_order_acquire) || tracker.cancelled()) break;

            // Dynamic concurrency adaptation: yield if process-wide budget shrank.
            const auto dyn = plan_download_profile(probe.total_bytes, active_download_count(), options);
            const std::uint32_t cap = std::min(dyn.connections, throttle_cap.load(std::memory_order_relaxed));
            if (worker_idx >= cap && active_workers.load(std::memory_order_relaxed) >= cap) {
                if (!sleep_cancellable_ms(100, cancel_flag)) break;
                // Check if any unfinished chunks still remain before looping
                bool any_left = false;
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    for (const auto & c : meta.chunks) {
                        if (!c.finished() && !c.in_flight) { any_left = true; break; }
                    }
                }
                if (!any_left) break;
                continue;
            }

            // Pick next available chunk
            std::size_t idx = meta.chunks.size();
            std::uint64_t req_start = 0;
            std::uint64_t req_end = 0;
            std::string url_copy;
            {
                std::lock_guard<std::mutex> lk(q_mu);
                for (std::size_t i = 0; i < meta.chunks.size(); ++i) {
                    if (!meta.chunks[i].finished() && !meta.chunks[i].in_flight) {
                        meta.chunks[i].in_flight = true;
                        idx = i;
                        req_start = meta.chunks[i].next_offset();
                        req_end = meta.chunks[i].end;
                        url_copy = active_url;
                        break;
                    }
                }
            }
            if (idx == meta.chunks.size()) break;  // Queue drained

            const std::uint32_t now_active = active_workers.fetch_add(1, std::memory_order_relaxed) + 1;
            std::uint32_t prev_max = max_workers_seen.load(std::memory_order_relaxed);
            while (now_active > prev_max && !max_workers_seen.compare_exchange_weak(prev_max, now_active)) {}

            ParsedUrlWin pu;
            if (!parse_url_win(url_copy, pu)) {
                active_workers.fetch_sub(1, std::memory_order_relaxed);
                set_fatal(HttpDownloadStatus::InvalidArg, "invalid resolved URL");
                break;
            }
            if (!hConnect || conn_host != pu.host || conn_port != pu.port) {
                close_connect();
                hConnect = WinHttpConnect(hSession, pu.host.c_str(), pu.port, 0);
                conn_host = pu.host;
                conn_port = pu.port;
            }
            if (!hConnect) {
                active_workers.fetch_sub(1, std::memory_order_relaxed);
                bool can_retry = false;
                std::uint32_t retry_n = 0;
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    meta.chunks[idx].in_flight = false;
                    if (meta.chunks[idx].retries < options.max_retries) {
                        retry_n = ++meta.chunks[idx].retries;
                        can_retry = true;
                    }
                }
                if (can_retry) {
                    sleep_cancellable_ms(400 * (1 << (retry_n - 1)), cancel_flag);
                    continue;
                }
                set_fatal(HttpDownloadStatus::Network, "WinHttpConnect failed in worker");
                break;
            }

            HINTERNET hReq = WinHttpOpenRequest(
                hConnect, L"GET", pu.path.c_str(), nullptr,
                WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                pu.secure ? WINHTTP_FLAG_SECURE : 0);
            if (!hReq) {
                active_workers.fetch_sub(1, std::memory_order_relaxed);
                close_connect();
                bool can_retry = false;
                std::uint32_t retry_n = 0;
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    meta.chunks[idx].in_flight = false;
                    if (meta.chunks[idx].retries < options.max_retries) {
                        retry_n = ++meta.chunks[idx].retries;
                        can_retry = true;
                    }
                }
                if (can_retry) {
                    sleep_cancellable_ms(400 * (1 << (retry_n - 1)), cancel_flag);
                    continue;
                }
                set_fatal(HttpDownloadStatus::Network, "WinHttpOpenRequest failed in worker");
                break;
            }

            const std::wstring range_hdr = L"Range: bytes=" + std::to_wstring(req_start) +
                                           L"-" + std::to_wstring(req_end) + L"\r\n";
            const BOOL ok = WinHttpSendRequest(
                hReq, range_hdr.c_str(), static_cast<DWORD>(range_hdr.size()),
                WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
                WinHttpReceiveResponse(hReq, nullptr);

            DWORD status_code = 0;
            if (ok) {
                DWORD sc_sz = sizeof(status_code);
                WinHttpQueryHeaders(
                    hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                    WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &sc_sz, WINHTTP_NO_HEADER_INDEX);
            }

            if (ok && status_code == 200) {
                // Server ignored Range header; abort parallel and fall back to single-stream.
                WinHttpCloseHandle(hReq);
                active_workers.fetch_sub(1, std::memory_order_relaxed);
                fallback_single.store(true, std::memory_order_release);
                abort_all.store(true, std::memory_order_release);
                break;
            }

            bool chunk_net_err = (!ok || status_code != 206);
            bool chunk_io_err = false;
            std::uint64_t cur_offset = req_start;
            std::uint64_t buf_start_offset = req_start;
            write_buf.clear();

            auto flush_write_buf = [&]() -> bool {
                if (write_buf.empty()) return true;
                if (!win_write_at_offset(hFile, write_buf.data(), write_buf.size(), buf_start_offset)) {
                    return false;
                }
                buf_start_offset += write_buf.size();
                write_buf.clear();
                return true;
            };

            if (!chunk_net_err) {
                const std::uint64_t limit_end = req_end + 1;
                for (;;) {
                    if (abort_all.load(std::memory_order_acquire) || tracker.cancelled()) break;
                    DWORD got = 0;
                    if (!WinHttpReadData(hReq, read_buf.data(), static_cast<DWORD>(read_buf.size()), &got)) {
                        chunk_net_err = true;
                        break;
                    }
                    if (got == 0) break;
                    const std::uint64_t room = (cur_offset < limit_end) ? (limit_end - cur_offset) : 0;
                    const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(got, room));
                    if (take > 0) {
                        if (write_buf.size() + take > initial_plan.write_buf_bytes) {
                            if (!flush_write_buf()) { chunk_io_err = true; break; }
                        }
                        write_buf.insert(write_buf.end(), read_buf.data(), read_buf.data() + take);
                        cur_offset += take;
                        if (!tracker.add_bytes(take)) {
                            abort_all.store(true, std::memory_order_release);
                            break;
                        }
                    }
                    if (cur_offset >= limit_end) break;
                }
                if (!chunk_io_err && !flush_write_buf()) {
                    chunk_io_err = true;
                }
            }

            WinHttpCloseHandle(hReq);
            active_workers.fetch_sub(1, std::memory_order_relaxed);

            if (chunk_io_err) {
                set_fatal(HttpDownloadStatus::Io, "disk write failed in worker");
                break;
            }

            const std::uint64_t newly_written = buf_start_offset - req_start;
            bool need_retry = false;
            std::uint32_t retry_n = 0;
            bool do_reprobe = false;
            {
                std::lock_guard<std::mutex> lk(q_mu);
                meta.chunks[idx].done += newly_written;
                meta.chunks[idx].in_flight = false;

                const bool completed = meta.chunks[idx].finished();
                const auto now = std::chrono::steady_clock::now();
                if (completed || (now - last_meta_save) >= std::chrono::seconds(2)) {
                    save_segment_meta(part_path, meta);
                    last_meta_save = now;
                }

                if (!completed && !abort_all.load(std::memory_order_acquire) && !tracker.cancelled()) {
                    if (status_code == 429 || status_code == 503) {
                        const std::uint32_t cur_cap = throttle_cap.load(std::memory_order_relaxed);
                        if (cur_cap > 1) throttle_cap.store(std::max<std::uint32_t>(1, cur_cap / 2), std::memory_order_relaxed);
                    }
                    if ((status_code == 403 || status_code == 404 || status_code == 410) &&
                        !reprobed && active_url != original_url) {
                        reprobed = true;
                        do_reprobe = true;
                    }
                    const bool retryable = (!ok || status_code == 206 || status_code == 429 ||
                                            status_code >= 500 || do_reprobe);
                    if (retryable && meta.chunks[idx].retries < options.max_retries) {
                        retry_n = ++meta.chunks[idx].retries;
                        need_retry = true;
                    } else if (!retryable || meta.chunks[idx].retries >= options.max_retries) {
                        if (fatal_status == HttpDownloadStatus::Ok) {
                            fatal_status = HttpDownloadStatus::Network;
                            fatal_msg = ok
                                ? ("chunk HTTP status " + std::to_string(status_code))
                                : "WinHTTP chunk transfer failed";
                        }
                        abort_all.store(true, std::memory_order_release);
                    }
                }
            }

            if (do_reprobe) {
                ProbeInfo refreshed = probe_url_win(hSession, original_url);
                if (refreshed.reachable && !refreshed.effective_url.empty()) {
                    std::lock_guard<std::mutex> lk(q_mu);
                    active_url = refreshed.effective_url;
                }
            }
            if (need_retry) {
                close_connect();
                sleep_cancellable_ms(400 * (1 << (retry_n - 1)), cancel_flag);
            }
        }

        close_connect();
        CloseHandle(hFile);
    };

    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (std::uint32_t i = 0; i < worker_count; ++i) {
        workers.emplace_back(worker_fn, i);
    }
    for (auto & t : workers) {
        if (t.joinable()) t.join();
    }

    result.connections_used = max_workers_seen.load(std::memory_order_relaxed);
    std::uint64_t total_done = 0;
    for (const auto & c : meta.chunks) total_done += c.done;
    result.bytes_downloaded = total_done;

    if (fallback_single.load(std::memory_order_acquire)) {
        remove_download_metadata(part_path);
        out_fallback_single = true;
        result.status = HttpDownloadStatus::Network;
        result.message = "server ignored Range header";
        return result;
    }

    if (tracker.cancelled()) {
        save_segment_meta(part_path, meta);
        result.status = HttpDownloadStatus::Cancelled;
        result.message = "download cancelled";
        return result;
    }

    if (fatal_status != HttpDownloadStatus::Ok || total_done < probe.total_bytes) {
        save_segment_meta(part_path, meta);
        result.status = (fatal_status != HttpDownloadStatus::Ok) ? fatal_status : HttpDownloadStatus::Network;
        result.message = fatal_msg.empty() ? "incomplete parallel download" : fatal_msg;
        return result;
    }

    remove_download_metadata(part_path);
    tracker.emit_now();
    result.status = HttpDownloadStatus::Ok;
    return result;
}

#else
// ===========================================================================
// POSIX SINGLE-THREAD EVENT-DRIVEN curl_multi ENGINE (Linux / macOS / Android)
// ===========================================================================

using CurlHandle = void;
using CurlMultiHandle = void;

struct CurlMsgAbi {
    int msg;
    CurlHandle * easy_handle;
    union {
        void * whatever;
        int result;
    } data;
};

struct CurlApi {
    void * so = nullptr;
    int (*global_init)(long) = nullptr;
    CurlHandle * (*easy_init)() = nullptr;
    int (*easy_setopt)(CurlHandle *, int, ...) = nullptr;
    int (*easy_perform)(CurlHandle *) = nullptr;
    int (*easy_getinfo)(CurlHandle *, int, ...) = nullptr;
    void (*easy_cleanup)(CurlHandle *) = nullptr;
    const char * (*easy_strerror)(int) = nullptr;

    CurlMultiHandle * (*multi_init)() = nullptr;
    int (*multi_add_handle)(CurlMultiHandle *, CurlHandle *) = nullptr;
    int (*multi_remove_handle)(CurlMultiHandle *, CurlHandle *) = nullptr;
    int (*multi_perform)(CurlMultiHandle *, int *) = nullptr;
    int (*multi_poll)(CurlMultiHandle *, void *, unsigned int, int, int *) = nullptr;
    int (*multi_wait)(CurlMultiHandle *, void *, unsigned int, int, int *) = nullptr;
    CurlMsgAbi * (*multi_info_read)(CurlMultiHandle *, int *) = nullptr;
    int (*multi_setopt)(CurlMultiHandle *, int, ...) = nullptr;
    int (*multi_cleanup)(CurlMultiHandle *) = nullptr;

    [[nodiscard]] bool loaded_easy() const noexcept {
        return easy_init && easy_setopt && easy_perform && easy_getinfo && easy_cleanup;
    }
    [[nodiscard]] bool loaded_multi() const noexcept {
        return loaded_easy() && multi_init && multi_add_handle && multi_remove_handle &&
               multi_perform && (multi_poll || multi_wait) && multi_info_read && multi_cleanup;
    }
};

const CurlApi & load_curl() {
    static const CurlApi api = []() {
        CurlApi a;
#if defined(AVF_USE_LINKED_CURL)
        a.global_init = [](long flags) -> int { return static_cast<int>(::curl_global_init(flags)); };
        a.easy_init = []() -> CurlHandle * { return ::curl_easy_init(); };
        a.easy_setopt = reinterpret_cast<decltype(a.easy_setopt)>(&::curl_easy_setopt);
        a.easy_perform = [](CurlHandle * h) -> int { return static_cast<int>(::curl_easy_perform(static_cast<CURL *>(h))); };
        a.easy_getinfo = reinterpret_cast<decltype(a.easy_getinfo)>(&::curl_easy_getinfo);
        a.easy_cleanup = [](CurlHandle * h) { ::curl_easy_cleanup(static_cast<CURL *>(h)); };
        a.easy_strerror = [](int c) -> const char * { return ::curl_easy_strerror(static_cast<CURLcode>(c)); };
        a.multi_init = []() -> CurlMultiHandle * { return ::curl_multi_init(); };
        a.multi_add_handle = [](CurlMultiHandle * m, CurlHandle * e) -> int {
            return static_cast<int>(::curl_multi_add_handle(static_cast<CURLM *>(m), static_cast<CURL *>(e)));
        };
        a.multi_remove_handle = [](CurlMultiHandle * m, CurlHandle * e) -> int {
            return static_cast<int>(::curl_multi_remove_handle(static_cast<CURLM *>(m), static_cast<CURL *>(e)));
        };
        a.multi_perform = [](CurlMultiHandle * m, int * r) -> int {
            return static_cast<int>(::curl_multi_perform(static_cast<CURLM *>(m), r));
        };
        a.multi_poll = reinterpret_cast<decltype(a.multi_poll)>(&::curl_multi_poll);
        a.multi_wait = reinterpret_cast<decltype(a.multi_wait)>(&::curl_multi_wait);
        a.multi_info_read = reinterpret_cast<decltype(a.multi_info_read)>(&::curl_multi_info_read);
        a.multi_setopt = reinterpret_cast<decltype(a.multi_setopt)>(&::curl_multi_setopt);
        a.multi_cleanup = [](CurlMultiHandle * m) -> int {
            return static_cast<int>(::curl_multi_cleanup(static_cast<CURLM *>(m)));
        };
#else
        auto resolve = [](void * handle, const char * sym) -> void * {
            return ::dlsym(handle, sym);
        };
        // First check if host process already linked libcurl (common on Android/embedded builds).
        void * source_handle = nullptr;
        if (resolve(RTLD_DEFAULT, "curl_easy_init") != nullptr) {
            source_handle = RTLD_DEFAULT;
        } else {
#  if defined(__APPLE__)
            const char * candidates[] = {"/usr/lib/libcurl.4.dylib", "/usr/lib/libcurl.dylib", "libcurl.4.dylib", "libcurl.dylib"};
#  elif defined(__ANDROID__)
            const char * candidates[] = {"libcurl.so", "libcurl.so.4"};
#  else
            const char * candidates[] = {"libcurl.so.4", "libcurl-gnutls.so.4", "libcurl.so"};
#  endif
            for (const char * name : candidates) {
                a.so = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
                if (a.so) {
                    source_handle = a.so;
                    break;
                }
            }
        }
        if (!source_handle) return a;
        a.global_init = reinterpret_cast<decltype(a.global_init)>(resolve(source_handle, "curl_global_init"));
        a.easy_init = reinterpret_cast<decltype(a.easy_init)>(resolve(source_handle, "curl_easy_init"));
        a.easy_setopt = reinterpret_cast<decltype(a.easy_setopt)>(resolve(source_handle, "curl_easy_setopt"));
        a.easy_perform = reinterpret_cast<decltype(a.easy_perform)>(resolve(source_handle, "curl_easy_perform"));
        a.easy_getinfo = reinterpret_cast<decltype(a.easy_getinfo)>(resolve(source_handle, "curl_easy_getinfo"));
        a.easy_cleanup = reinterpret_cast<decltype(a.easy_cleanup)>(resolve(source_handle, "curl_easy_cleanup"));
        a.easy_strerror = reinterpret_cast<decltype(a.easy_strerror)>(resolve(source_handle, "curl_easy_strerror"));
        a.multi_init = reinterpret_cast<decltype(a.multi_init)>(resolve(source_handle, "curl_multi_init"));
        a.multi_add_handle = reinterpret_cast<decltype(a.multi_add_handle)>(resolve(source_handle, "curl_multi_add_handle"));
        a.multi_remove_handle = reinterpret_cast<decltype(a.multi_remove_handle)>(resolve(source_handle, "curl_multi_remove_handle"));
        a.multi_perform = reinterpret_cast<decltype(a.multi_perform)>(resolve(source_handle, "curl_multi_perform"));
        a.multi_poll = reinterpret_cast<decltype(a.multi_poll)>(resolve(source_handle, "curl_multi_poll"));
        a.multi_wait = reinterpret_cast<decltype(a.multi_wait)>(resolve(source_handle, "curl_multi_wait"));
        a.multi_info_read = reinterpret_cast<decltype(a.multi_info_read)>(resolve(source_handle, "curl_multi_info_read"));
        a.multi_setopt = reinterpret_cast<decltype(a.multi_setopt)>(resolve(source_handle, "curl_multi_setopt"));
        a.multi_cleanup = reinterpret_cast<decltype(a.multi_cleanup)>(resolve(source_handle, "curl_multi_cleanup"));
#endif
        if (a.global_init) {
            a.global_init(3L);  // CURL_GLOBAL_DEFAULT
        }
        return a;
    }();
    return api;
}

// Verified stable libcurl ABI numeric constants (curl.h / multi.h)
constexpr int DL_CURLOPT_WRITEDATA = 10001;
constexpr int DL_CURLOPT_URL = 10002;
constexpr int DL_CURLOPT_RANGE = 10007;
constexpr int DL_CURLOPT_USERAGENT = 10018;
constexpr int DL_CURLOPT_HEADERDATA = 10029;
constexpr int DL_CURLOPT_XFERINFODATA = 10057;
constexpr int DL_CURLOPT_PRIVATE = 10103;
constexpr int DL_CURLOPT_LOW_SPEED_LIMIT = 19;
constexpr int DL_CURLOPT_LOW_SPEED_TIME = 20;
constexpr int DL_CURLOPT_NOPROGRESS = 43;
constexpr int DL_CURLOPT_NOBODY = 44;
constexpr int DL_CURLOPT_FAILONERROR = 45;
constexpr int DL_CURLOPT_FOLLOWLOCATION = 52;
constexpr int DL_CURLOPT_MAXREDIRS = 68;
constexpr int DL_CURLOPT_CONNECTTIMEOUT = 78;
constexpr int DL_CURLOPT_BUFFERSIZE = 98;
constexpr int DL_CURLOPT_NOSIGNAL = 99;
constexpr int DL_CURLOPT_TCP_KEEPALIVE = 213;
constexpr int DL_CURLOPT_TCP_KEEPIDLE = 214;
constexpr int DL_CURLOPT_TCP_KEEPINTVL = 215;
constexpr int DL_CURLOPT_PIPEWAIT = 237;
constexpr int DL_CURLOPT_WRITEFUNCTION = 20011;
constexpr int DL_CURLOPT_HEADERFUNCTION = 20079;
constexpr int DL_CURLOPT_XFERINFOFUNCTION = 20219;
constexpr int DL_CURLOPT_RESUME_FROM_LARGE = 30116;

constexpr int DL_CURLINFO_EFFECTIVE_URL = 0x100001;
constexpr int DL_CURLINFO_RESPONSE_CODE = 0x200002;
constexpr int DL_CURLINFO_CONTENT_LENGTH_DOWNLOAD_T = 0x60000f;

constexpr int DL_CURLMOPT_PIPELINING = 3;
constexpr int DL_CURLMOPT_MAX_HOST_CONNECTIONS = 7;
constexpr int DL_CURLMOPT_MAX_TOTAL_CONNECTIONS = 13;
constexpr long DL_CURLPIPE_MULTIPLEX = 2L;
constexpr int DL_CURLMSG_DONE = 1;

constexpr int DL_CURLE_COULDNT_CONNECT = 7;
constexpr int DL_CURLE_PARTIAL_FILE = 18;
constexpr int DL_CURLE_WRITE_ERROR = 23;
constexpr int DL_CURLE_OPERATION_TIMEDOUT = 28;
constexpr int DL_CURLE_RANGE_ERROR = 33;
constexpr int DL_CURLE_ABORTED_BY_CALLBACK = 42;
constexpr int DL_CURLE_GOT_NOTHING = 52;
constexpr int DL_CURLE_RECV_ERROR = 56;

bool is_retryable_curl(int rc, long http_code) noexcept {
    if (http_code == 429 || http_code == 500 || http_code == 502 || http_code == 503 || http_code == 504) {
        return true;
    }
    return rc == DL_CURLE_COULDNT_CONNECT ||
           rc == DL_CURLE_PARTIAL_FILE ||
           rc == DL_CURLE_OPERATION_TIMEDOUT ||
           rc == DL_CURLE_GOT_NOTHING ||
           rc == DL_CURLE_RECV_ERROR;
}

bool pwrite_all(int fd, const std::uint8_t * data, std::size_t len, std::uint64_t offset) {
    while (len > 0) {
#if defined(__ANDROID__) && defined(__ANDROID_API__) && (__ANDROID_API__ < 24)
        const ssize_t w = ::pwrite64(fd, data, len, static_cast<off64_t>(offset));
#else
        const ssize_t w = ::pwrite(fd, data, len, static_cast<off_t>(offset));
#endif
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        data += static_cast<std::size_t>(w);
        len -= static_cast<std::size_t>(w);
        offset += static_cast<std::uint64_t>(w);
    }
    return true;
}

struct CurlProbeState {
    long status_code = 0;
    bool accept_ranges = false;
    std::uint64_t content_length = 0;
    std::uint64_t content_range_total = 0;
    std::string etag;
    std::string last_modified;
    bool abort_body_on_200 = false;
    bool aborted_cleanly = false;
};

std::size_t curl_probe_header_cb(char * ptr, std::size_t size, std::size_t nmemb, void * ud) {
    auto * st = static_cast<CurlProbeState *>(ud);
    const std::size_t total = size * nmemb;
    const std::string_view line(ptr, total);
    if (line.rfind("HTTP/", 0) == 0) {
        // Reset per-response headers across redirects
        st->accept_ranges = false;
        st->content_length = 0;
        st->content_range_total = 0;
        st->etag.clear();
        st->last_modified.clear();
        const std::size_t sp = line.find(' ');
        if (sp != std::string_view::npos) {
            st->status_code = std::strtol(line.data() + sp + 1, nullptr, 10);
        }
        return total;
    }
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) return total;
    const std::string key = to_lower_ascii(trim_ascii(line.substr(0, colon)));
    const std::string val = trim_ascii(line.substr(colon + 1));
    if (key == "accept-ranges") {
        if (to_lower_ascii(val).find("bytes") != std::string::npos) {
            st->accept_ranges = true;
        }
    } else if (key == "content-length") {
        st->content_length = std::strtoull(val.c_str(), nullptr, 10);
    } else if (key == "content-range") {
        const std::uint64_t t = parse_content_range_total(val);
        if (t > 0) st->content_range_total = t;
    } else if (key == "etag") {
        st->etag = sanitize_meta_token(val);
    } else if (key == "last-modified") {
        st->last_modified = sanitize_meta_token(val);
    }
    return total;
}

std::size_t curl_probe_write_cb(char *, std::size_t size, std::size_t nmemb, void * ud) {
    auto * st = static_cast<CurlProbeState *>(ud);
    if (st->abort_body_on_200 && st->status_code == 200) {
        st->aborted_cleanly = true;
        return 0;  // Stop immediately; headers already captured.
    }
    return size * nmemb;
}

ProbeInfo probe_url_curl(
    const CurlApi & curl,
    const std::string & url,
    const std::string & user_agent,
    const std::atomic<bool> * cancel_flag
) {
    auto run_probe = [&](bool range_get) -> ProbeInfo {
        ProbeInfo info;
        info.effective_url = url;
        if (is_cancelled(cancel_flag)) {
            info.error_message = "download cancelled";
            return info;
        }
        CurlHandle * h = curl.easy_init();
        if (!h) {
            info.retryable = true;
            info.error_message = "curl_easy_init failed";
            return info;
        }
        CurlProbeState st;
        st.abort_body_on_200 = range_get;
        curl.easy_setopt(h, DL_CURLOPT_URL, url.c_str());
        curl.easy_setopt(h, DL_CURLOPT_USERAGENT, user_agent.c_str());
        curl.easy_setopt(h, DL_CURLOPT_FOLLOWLOCATION, 1L);
        curl.easy_setopt(h, DL_CURLOPT_MAXREDIRS, 10L);
        curl.easy_setopt(h, DL_CURLOPT_NOSIGNAL, 1L);
        curl.easy_setopt(h, DL_CURLOPT_CONNECTTIMEOUT, 15L);
        curl.easy_setopt(h, DL_CURLOPT_LOW_SPEED_LIMIT, 1L);
        curl.easy_setopt(h, DL_CURLOPT_LOW_SPEED_TIME, 20L);
        curl.easy_setopt(h, DL_CURLOPT_HEADERFUNCTION, &curl_probe_header_cb);
        curl.easy_setopt(h, DL_CURLOPT_HEADERDATA, &st);
        curl.easy_setopt(h, DL_CURLOPT_WRITEFUNCTION, &curl_probe_write_cb);
        curl.easy_setopt(h, DL_CURLOPT_WRITEDATA, &st);
        if (range_get) {
            curl.easy_setopt(h, DL_CURLOPT_RANGE, "0-0");
        } else {
            curl.easy_setopt(h, DL_CURLOPT_NOBODY, 1L);
        }

        const int rc = curl.easy_perform(h);
        long code = 0;
        curl.easy_getinfo(h, DL_CURLINFO_RESPONSE_CODE, &code);
        const char * eff = nullptr;
        curl.easy_getinfo(h, DL_CURLINFO_EFFECTIVE_URL, &eff);
        if (eff && eff[0]) info.effective_url = eff;
        long long cl_info = -1;
        curl.easy_getinfo(h, DL_CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &cl_info);
        curl.easy_cleanup(h);

        info.http_status = code;
        const bool ok_rc = (rc == 0) || (rc == DL_CURLE_WRITE_ERROR && st.aborted_cleanly);
        if (ok_rc && (code == 200 || code == 206)) {
            info.reachable = true;
            info.etag = !st.etag.empty() ? st.etag : st.last_modified;
            if (code == 206 && st.content_range_total > 0) {
                info.supports_range = true;
                info.total_bytes = st.content_range_total;
            } else {
                info.supports_range = st.accept_ranges;
                info.total_bytes = st.content_length > 0
                    ? st.content_length
                    : (cl_info > 0 ? static_cast<std::uint64_t>(cl_info) : 0);
            }
        } else {
            info.retryable = is_retryable_curl(rc, code);
            info.error_message = (code > 0)
                ? ("HTTP status " + std::to_string(code))
                : (curl.easy_strerror ? std::string(curl.easy_strerror(rc)) : "probe failed");
        }
        return info;
    };

    ProbeInfo head = run_probe(false);
    if (head.reachable && head.supports_range && head.total_bytes > 0) {
        return head;
    }
    ProbeInfo range = run_probe(true);
    if (range.reachable) return range;
    return head;
}

// Single-stream curl_easy downloader (used for small files or Range-unsupported servers)
struct CurlSingleState {
    std::filesystem::path part_path;
    std::ofstream * ofs = nullptr;
    std::uint64_t resume_offset = 0;
    std::uint64_t written_session = 0;
    ProgressTracker * tracker = nullptr;
    bool opened = false;
    bool cancelled = false;
    bool io_error = false;
    bool saw_200_reset = false;
    long status_code = 0;
};

std::size_t curl_single_header_cb(char * ptr, std::size_t size, std::size_t nmemb, void * ud) {
    auto * st = static_cast<CurlSingleState *>(ud);
    const std::size_t total = size * nmemb;
    const std::string_view line(ptr, total);
    if (line.rfind("HTTP/", 0) == 0) {
        const std::size_t sp = line.find(' ');
        if (sp != std::string_view::npos) {
            st->status_code = std::strtol(line.data() + sp + 1, nullptr, 10);
            if (st->status_code == 200 && st->resume_offset > 0) {
                st->saw_200_reset = true;
            } else if (st->status_code == 206) {
                st->saw_200_reset = false;
            }
        }
    }
    return total;
}

std::size_t curl_single_write_cb(char * ptr, std::size_t size, std::size_t nmemb, void * ud) {
    auto * st = static_cast<CurlSingleState *>(ud);
    if (st->tracker->cancelled()) {
        st->cancelled = true;
        return 0;
    }
    if (!st->opened) {
        const bool truncate = (st->resume_offset == 0) || st->saw_200_reset;
        if (truncate) {
            st->resume_offset = 0;
            st->tracker->reset_downloaded(0);
        }
        st->ofs->open(st->part_path, std::ios::binary | (truncate ? std::ios::trunc : std::ios::app));
        if (!(*st->ofs)) {
            st->io_error = true;
            return 0;
        }
        st->opened = true;
    }
    const std::size_t total = size * nmemb;
    st->ofs->write(ptr, static_cast<std::streamsize>(total));
    if (!(*st->ofs)) {
        st->io_error = true;
        return 0;
    }
    st->written_session += total;
    if (!st->tracker->add_bytes(total)) {
        st->cancelled = true;
        return 0;
    }
    return total;
}

int curl_single_xfer_cb(void * clientp, long long dltotal, long long, long long, long long) {
    auto * st = static_cast<CurlSingleState *>(clientp);
    if (st->tracker->cancelled()) {
        st->cancelled = true;
        return 1;
    }
    if (st->opened && dltotal > 0 && st->tracker->total() == 0) {
        st->tracker->set_total(st->resume_offset + static_cast<std::uint64_t>(dltotal));
    }
    return 0;
}

HttpDownloadResult download_single_stream_curl(
    const CurlApi & curl,
    const std::string & url,
    const std::filesystem::path & part_path,
    std::uint64_t resume_from,
    std::uint64_t known_total,
    const std::string & known_etag,
    const HttpDownloadOptions & options,
    const HardwareDownloadPlan & plan,
    const std::atomic<bool> * cancel_flag,
    const HttpProgressFn & on_progress
) {
    HttpDownloadResult result;
    result.connections_used = 1;
    result.used_parallel = false;
    result.resumed = (resume_from > 0);

    std::uint64_t offset = resume_from;
    ProgressTracker tracker(offset, known_total, on_progress, cancel_flag);
    const std::uint32_t max_attempts = std::max<std::uint32_t>(1, options.max_retries);

    for (std::uint32_t attempt = 1; attempt <= max_attempts; ++attempt) {
        if (tracker.cancelled()) {
            result.status = HttpDownloadStatus::Cancelled;
            result.message = "download cancelled";
            return result;
        }
        std::string space_err;
        if (known_total > offset &&
            !check_free_space(part_path.parent_path(), known_total - offset, plan.is_mobile, space_err)) {
            result.status = HttpDownloadStatus::Io;
            result.message = space_err;
            return result;
        }

        const std::size_t file_buf_sz = plan.is_mobile ? (256 * 1024) : (1024 * 1024);
        std::vector<char> file_buf(file_buf_sz);
        std::ofstream ofs;
        ofs.rdbuf()->pubsetbuf(file_buf.data(), static_cast<std::streamsize>(file_buf.size()));

        CurlHandle * h = curl.easy_init();
        if (!h) {
            result.status = HttpDownloadStatus::Network;
            result.message = "curl_easy_init failed";
            return result;
        }

        CurlSingleState st;
        st.part_path = part_path;
        st.ofs = &ofs;
        st.resume_offset = offset;
        st.tracker = &tracker;

        curl.easy_setopt(h, DL_CURLOPT_URL, url.c_str());
        curl.easy_setopt(h, DL_CURLOPT_USERAGENT, options.user_agent.c_str());
        curl.easy_setopt(h, DL_CURLOPT_FOLLOWLOCATION, 1L);
        curl.easy_setopt(h, DL_CURLOPT_MAXREDIRS, 10L);
        curl.easy_setopt(h, DL_CURLOPT_FAILONERROR, 1L);
        curl.easy_setopt(h, DL_CURLOPT_NOSIGNAL, 1L);
        curl.easy_setopt(h, DL_CURLOPT_TCP_KEEPALIVE, 1L);
        curl.easy_setopt(h, DL_CURLOPT_TCP_KEEPIDLE, 30L);
        curl.easy_setopt(h, DL_CURLOPT_TCP_KEEPINTVL, 15L);
        curl.easy_setopt(h, DL_CURLOPT_BUFFERSIZE, static_cast<long>(plan.socket_buf_bytes));
        curl.easy_setopt(h, DL_CURLOPT_CONNECTTIMEOUT, 20L);
        curl.easy_setopt(h, DL_CURLOPT_LOW_SPEED_LIMIT, 1024L);
        curl.easy_setopt(h, DL_CURLOPT_LOW_SPEED_TIME, 30L);
        curl.easy_setopt(h, DL_CURLOPT_HEADERFUNCTION, &curl_single_header_cb);
        curl.easy_setopt(h, DL_CURLOPT_HEADERDATA, &st);
        curl.easy_setopt(h, DL_CURLOPT_WRITEFUNCTION, &curl_single_write_cb);
        curl.easy_setopt(h, DL_CURLOPT_WRITEDATA, &st);
        curl.easy_setopt(h, DL_CURLOPT_NOPROGRESS, 0L);
        curl.easy_setopt(h, DL_CURLOPT_XFERINFOFUNCTION, &curl_single_xfer_cb);
        curl.easy_setopt(h, DL_CURLOPT_XFERINFODATA, &st);
        if (offset > 0) {
            curl.easy_setopt(h, DL_CURLOPT_RESUME_FROM_LARGE, static_cast<long long>(offset));
        }

        const int rc = curl.easy_perform(h);
        long http_code = 0;
        curl.easy_getinfo(h, DL_CURLINFO_RESPONSE_CODE, &http_code);
        curl.easy_cleanup(h);

        if (ofs.is_open()) {
            ofs.flush();
            if (!ofs) st.io_error = true;
            ofs.close();
        }

        const std::uint64_t final_pos = st.resume_offset + st.written_session;
        const std::uint64_t tot = tracker.total();
        if (st.saw_200_reset) result.resumed = false;

        if (st.cancelled || rc == DL_CURLE_ABORTED_BY_CALLBACK || tracker.cancelled()) {
            if (tot > 0 && final_pos > 0 && final_pos < tot) {
                SegmentMeta sm{tot, known_etag, {{0, tot - 1, final_pos, 0, false}}};
                save_segment_meta(part_path, sm);
            }
            result.status = HttpDownloadStatus::Cancelled;
            result.message = "download cancelled";
            result.bytes_downloaded = final_pos;
            result.total_bytes = tot;
            return result;
        }
        if (st.io_error) {
            result.status = HttpDownloadStatus::Io;
            result.message = "failed while writing downloaded bytes";
            return result;
        }
        if ((rc == DL_CURLE_RANGE_ERROR || http_code == 416) && offset > 0) {
            remove_download_metadata(part_path);
            tracker.emit_now();
            result.status = HttpDownloadStatus::Ok;
            result.bytes_downloaded = offset;
            result.total_bytes = tot > 0 ? tot : offset;
            return result;
        }
        if (rc == 0) {
            remove_download_metadata(part_path);
            tracker.emit_now();
            result.status = HttpDownloadStatus::Ok;
            result.bytes_downloaded = final_pos;
            result.total_bytes = tot > 0 ? tot : final_pos;
            return result;
        }

        // Save progress for resume
        if (tot > 0 && final_pos > 0 && final_pos < tot) {
            SegmentMeta sm{tot, known_etag, {{0, tot - 1, final_pos, 0, false}}};
            save_segment_meta(part_path, sm);
        }
        offset = final_pos;
        if (!is_retryable_curl(rc, http_code) || attempt == max_attempts) {
            result.status = HttpDownloadStatus::Network;
            result.message = "download failed";
            if (curl.easy_strerror) {
                result.message += ": ";
                result.message += curl.easy_strerror(rc);
            }
            if (http_code > 0) {
                result.message += " (HTTP " + std::to_string(http_code) + ")";
            }
            return result;
        }
        if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
            result.status = HttpDownloadStatus::Cancelled;
            result.message = "download cancelled";
            return result;
        }
    }

    result.status = HttpDownloadStatus::Network;
    result.message = "download failed after retries";
    return result;
}

// Single-thread curl_multi segmented chunk downloader
struct MultiChunkSlot {
    CurlHandle * easy = nullptr;
    std::size_t chunk_index = 0;
    int fd = -1;
    std::uint64_t req_start = 0;
    std::uint64_t req_end = 0;
    std::uint64_t cur_offset = 0;
    std::uint64_t buf_start_offset = 0;
    std::size_t write_buf_cap = 256 * 1024;
    std::vector<std::uint8_t> write_buf;
    std::string range_str;
    long status_code = 0;
    bool got_200_instead_of_206 = false;
    bool io_error = false;
    bool cancelled = false;
    ProgressTracker * tracker = nullptr;

    bool flush() {
        if (write_buf.empty()) return true;
        if (!pwrite_all(fd, write_buf.data(), write_buf.size(), buf_start_offset)) {
            io_error = true;
            return false;
        }
        buf_start_offset += write_buf.size();
        write_buf.clear();
        return true;
    }
};

std::size_t curl_multi_header_cb(char * ptr, std::size_t size, std::size_t nmemb, void * ud) {
    auto * slot = static_cast<MultiChunkSlot *>(ud);
    const std::size_t total = size * nmemb;
    const std::string_view line(ptr, total);
    if (line.rfind("HTTP/", 0) == 0) {
        const std::size_t sp = line.find(' ');
        if (sp != std::string_view::npos) {
            slot->status_code = std::strtol(line.data() + sp + 1, nullptr, 10);
        }
    }
    return total;
}

std::size_t curl_multi_write_cb(char * ptr, std::size_t size, std::size_t nmemb, void * ud) {
    auto * slot = static_cast<MultiChunkSlot *>(ud);
    if (slot->tracker->cancelled()) {
        slot->cancelled = true;
        return 0;
    }
    if (slot->status_code == 200) {
        slot->got_200_instead_of_206 = true;
        return 0;
    }
    if (slot->status_code != 206) {
        return 0;  // Never write non-206 body bytes into .part
    }
    const std::size_t incoming = size * nmemb;
    const std::uint64_t limit_end = slot->req_end + 1;
    const std::uint64_t room = (slot->cur_offset < limit_end) ? (limit_end - slot->cur_offset) : 0;
    const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(incoming, room));
    if (take > 0) {
        if (slot->write_buf.size() + take > slot->write_buf_cap) {
            if (!slot->flush()) return 0;
        }
        const auto * bytes = reinterpret_cast<const std::uint8_t *>(ptr);
        slot->write_buf.insert(slot->write_buf.end(), bytes, bytes + take);
        slot->cur_offset += take;
        if (!slot->tracker->add_bytes(take)) {
            slot->cancelled = true;
            return 0;
        }
    }
    return incoming;
}

HttpDownloadResult download_parallel_curl(
    const CurlApi & curl,
    const std::string & original_url,
    const ProbeInfo & probe,
    const std::filesystem::path & part_path,
    const HttpDownloadOptions & options,
    const HardwareDownloadPlan & initial_plan,
    const std::atomic<bool> * cancel_flag,
    const HttpProgressFn & on_progress,
    bool & out_fallback_single
) {
    out_fallback_single = false;
    HttpDownloadResult result;
    result.used_parallel = true;
    result.total_bytes = probe.total_bytes;

    // Load or initialize resumable segment metadata
    SegmentMeta meta;
    std::error_code ec;
    bool resumed = false;
    if (std::filesystem::is_regular_file(part_path, ec) &&
        static_cast<std::uint64_t>(std::filesystem::file_size(part_path, ec)) == probe.total_bytes &&
        load_segment_meta(part_path, meta) &&
        meta.total_bytes == probe.total_bytes &&
        (probe.etag.empty() || meta.etag.empty() || meta.etag == probe.etag)) {
        resumed = true;
    } else {
        remove_download_metadata(part_path);
        std::string space_err;
        if (!check_free_space(part_path.parent_path(), probe.total_bytes, initial_plan.is_mobile, space_err)) {
            result.status = HttpDownloadStatus::Io;
            result.message = space_err;
            return result;
        }
        std::string pre_err;
        if (!preallocate_part_file(part_path, probe.total_bytes, pre_err)) {
            result.status = HttpDownloadStatus::Io;
            result.message = pre_err;
            return result;
        }
        meta.total_bytes = probe.total_bytes;
        meta.etag = probe.etag;
        meta.chunks = build_chunk_plan(probe.total_bytes, initial_plan.chunk_bytes);
        save_segment_meta(part_path, meta);
    }

    std::uint64_t initial_done = 0;
    for (const auto & c : meta.chunks) initial_done += c.done;
    result.resumed = (resumed && initial_done > 0);
    if (initial_done >= probe.total_bytes) {
        remove_download_metadata(part_path);
        if (on_progress) on_progress(probe.total_bytes, probe.total_bytes);
        result.status = HttpDownloadStatus::Ok;
        result.bytes_downloaded = probe.total_bytes;
        result.connections_used = 1;
        return result;
    }

    const int fd = ::open(part_path.c_str(), O_RDWR);
    if (fd < 0) {
        result.status = HttpDownloadStatus::Io;
        result.message = "failed to open preallocated temp file";
        return result;
    }

    CurlMultiHandle * multi = curl.multi_init();
    if (!multi) {
        ::close(fd);
        result.status = HttpDownloadStatus::Network;
        result.message = "curl_multi_init failed";
        return result;
    }

    // Configure curl_multi connection pool
    if (curl.multi_setopt) {
        curl.multi_setopt(multi, DL_CURLMOPT_PIPELINING, DL_CURLPIPE_MULTIPLEX);
        curl.multi_setopt(multi, DL_CURLMOPT_MAX_HOST_CONNECTIONS,
                          static_cast<long>(std::max<std::uint32_t>(initial_plan.total_connection_budget, 8)));
        curl.multi_setopt(multi, DL_CURLMOPT_MAX_TOTAL_CONNECTIONS,
                          static_cast<long>(std::max<std::uint32_t>(initial_plan.total_connection_budget, 8)));
    }

    ProgressTracker tracker(initial_done, probe.total_bytes, on_progress, cancel_flag);
    if (initial_done > 0) tracker.emit_now();

    std::string active_url = probe.effective_url.empty() ? original_url : probe.effective_url;
    bool reprobed = false;
    std::uint32_t throttle_cap = initial_plan.total_connection_budget;
    std::uint32_t max_in_flight_seen = 1;

    struct PendingRetry {
        std::size_t chunk_index = 0;
        std::chrono::steady_clock::time_point ready_at;
    };
    std::vector<PendingRetry> retry_wait;
    std::vector<std::unique_ptr<MultiChunkSlot>> active_slots;

    auto is_waiting_retry = [&](std::size_t idx) -> bool {
        for (const auto & pr : retry_wait) {
            if (pr.chunk_index == idx) return true;
        }
        return false;
    };

    auto launch_chunk = [&](std::size_t idx, const HardwareDownloadPlan & cur_plan) -> bool {
        auto slot = std::make_unique<MultiChunkSlot>();
        slot->chunk_index = idx;
        slot->fd = fd;
        slot->req_start = meta.chunks[idx].next_offset();
        slot->req_end = meta.chunks[idx].end;
        slot->cur_offset = slot->req_start;
        slot->buf_start_offset = slot->req_start;
        slot->write_buf_cap = cur_plan.write_buf_bytes;
        slot->write_buf.reserve(cur_plan.write_buf_bytes);
        slot->range_str = std::to_string(slot->req_start) + "-" + std::to_string(slot->req_end);
        slot->tracker = &tracker;

        CurlHandle * e = curl.easy_init();
        if (!e) return false;
        slot->easy = e;

        curl.easy_setopt(e, DL_CURLOPT_URL, active_url.c_str());
        curl.easy_setopt(e, DL_CURLOPT_USERAGENT, options.user_agent.c_str());
        curl.easy_setopt(e, DL_CURLOPT_RANGE, slot->range_str.c_str());
        curl.easy_setopt(e, DL_CURLOPT_FOLLOWLOCATION, 1L);
        curl.easy_setopt(e, DL_CURLOPT_MAXREDIRS, 10L);
        curl.easy_setopt(e, DL_CURLOPT_FAILONERROR, 1L);
        curl.easy_setopt(e, DL_CURLOPT_NOSIGNAL, 1L);
        curl.easy_setopt(e, DL_CURLOPT_TCP_KEEPALIVE, 1L);
        curl.easy_setopt(e, DL_CURLOPT_TCP_KEEPIDLE, 30L);
        curl.easy_setopt(e, DL_CURLOPT_TCP_KEEPINTVL, 15L);
        curl.easy_setopt(e, DL_CURLOPT_PIPEWAIT, 0L);  // Prefer genuine parallel sockets for max throughput
        curl.easy_setopt(e, DL_CURLOPT_BUFFERSIZE, static_cast<long>(cur_plan.socket_buf_bytes));
        curl.easy_setopt(e, DL_CURLOPT_CONNECTTIMEOUT, 20L);
        curl.easy_setopt(e, DL_CURLOPT_LOW_SPEED_LIMIT, 1024L);
        curl.easy_setopt(e, DL_CURLOPT_LOW_SPEED_TIME, 30L);
        curl.easy_setopt(e, DL_CURLOPT_NOPROGRESS, 1L);
        curl.easy_setopt(e, DL_CURLOPT_HEADERFUNCTION, &curl_multi_header_cb);
        curl.easy_setopt(e, DL_CURLOPT_HEADERDATA, slot.get());
        curl.easy_setopt(e, DL_CURLOPT_WRITEFUNCTION, &curl_multi_write_cb);
        curl.easy_setopt(e, DL_CURLOPT_WRITEDATA, slot.get());
        curl.easy_setopt(e, DL_CURLOPT_PRIVATE, slot.get());

        if (curl.multi_add_handle(multi, e) != 0) {
            curl.easy_cleanup(e);
            return false;
        }
        meta.chunks[idx].in_flight = true;
        active_slots.push_back(std::move(slot));
        if (active_slots.size() > max_in_flight_seen) {
            max_in_flight_seen = static_cast<std::uint32_t>(active_slots.size());
        }
        return true;
    };

    HttpDownloadStatus fatal_status = HttpDownloadStatus::Ok;
    std::string fatal_msg;
    bool need_fallback = false;
    auto last_meta_save = std::chrono::steady_clock::now();

    for (;;) {
        if (tracker.cancelled()) {
            fatal_status = HttpDownloadStatus::Cancelled;
            fatal_msg = "download cancelled";
            break;
        }

        // Release any retries whose backoff timer elapsed
        const auto now = std::chrono::steady_clock::now();
        retry_wait.erase(
            std::remove_if(retry_wait.begin(), retry_wait.end(), [&](const PendingRetry & pr) {
                return pr.ready_at <= now;
            }),
            retry_wait.end());

        // Dynamic concurrency scaling: re-check process-wide active download count before launching new chunks!
        const auto dyn_plan = plan_download_profile(probe.total_bytes, active_download_count(), options);
        const std::uint32_t target_conns = std::max<std::uint32_t>(
            1u, std::min(dyn_plan.connections, throttle_cap));

        while (active_slots.size() < target_conns) {
            std::size_t next_idx = meta.chunks.size();
            for (std::size_t i = 0; i < meta.chunks.size(); ++i) {
                if (!meta.chunks[i].finished() && !meta.chunks[i].in_flight && !is_waiting_retry(i)) {
                    next_idx = i;
                    break;
                }
            }
            if (next_idx == meta.chunks.size()) break;
            if (!launch_chunk(next_idx, dyn_plan)) {
                fatal_status = HttpDownloadStatus::Network;
                fatal_msg = "failed to schedule curl_multi chunk handle";
                break;
            }
        }
        if (fatal_status != HttpDownloadStatus::Ok) break;

        if (active_slots.empty()) {
            if (retry_wait.empty()) break;  // All chunks finished!
            // Wait briefly for next scheduled retry (responsive to cancel)
            if (!sleep_cancellable_ms(40, cancel_flag)) {
                fatal_status = HttpDownloadStatus::Cancelled;
                fatal_msg = "download cancelled";
                break;
            }
            continue;
        }

        int still_running = 0;
        const int mrc = curl.multi_perform(multi, &still_running);
        if (mrc != 0) {
            fatal_status = HttpDownloadStatus::Network;
            fatal_msg = "curl_multi_perform failed";
            break;
        }

        // Drain completed handles
        int msgs_left = 0;
        while (CurlMsgAbi * msg = curl.multi_info_read(multi, &msgs_left)) {
            if (msg->msg != DL_CURLMSG_DONE) continue;
            CurlHandle * done_easy = msg->easy_handle;
            const int easy_rc = msg->data.result;
            long http_code = 0;
            curl.easy_getinfo(done_easy, DL_CURLINFO_RESPONSE_CODE, &http_code);

            auto it = std::find_if(active_slots.begin(), active_slots.end(), [&](const auto & p) {
                return p->easy == done_easy;
            });
            if (it == active_slots.end()) {
                curl.multi_remove_handle(multi, done_easy);
                curl.easy_cleanup(done_easy);
                continue;
            }

            std::unique_ptr<MultiChunkSlot> slot = std::move(*it);
            active_slots.erase(it);
            curl.multi_remove_handle(multi, done_easy);
            curl.easy_cleanup(done_easy);

            // Flush any buffered bytes for this slot
            if (!slot->io_error) slot->flush();
            const std::uint64_t written = slot->buf_start_offset - slot->req_start;
            auto & chunk = meta.chunks[slot->chunk_index];
            chunk.done += written;
            chunk.in_flight = false;

            if (slot->got_200_instead_of_206) {
                need_fallback = true;
                break;
            }
            if (slot->io_error) {
                fatal_status = HttpDownloadStatus::Io;
                fatal_msg = "disk write failed";
                break;
            }
            if (slot->cancelled || tracker.cancelled()) {
                fatal_status = HttpDownloadStatus::Cancelled;
                fatal_msg = "download cancelled";
                break;
            }

            if (chunk.finished()) {
                save_segment_meta(part_path, meta);
                last_meta_save = std::chrono::steady_clock::now();
                continue;
            }

            // Chunk did not finish: handle rate limiting, presigned URL refresh, or retry
            if (http_code == 429 || http_code == 503) {
                if (throttle_cap > 1) throttle_cap = std::max<std::uint32_t>(1u, throttle_cap / 2);
            }
            bool refreshed_url = false;
            if ((http_code == 403 || http_code == 404 || http_code == 410) &&
                !reprobed && active_url != original_url) {
                reprobed = true;
                ProbeInfo rp = probe_url_curl(curl, original_url, options.user_agent, cancel_flag);
                if (rp.reachable && !rp.effective_url.empty()) {
                    active_url = rp.effective_url;
                    refreshed_url = true;
                }
            }

            const bool retryable = is_retryable_curl(easy_rc, http_code) ||
                                   (easy_rc == 0 && http_code == 206) || refreshed_url;
            if (retryable && chunk.retries < options.max_retries) {
                ++chunk.retries;
                const int backoff_ms = 400 * (1 << (chunk.retries - 1));
                retry_wait.push_back({
                    slot->chunk_index,
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(backoff_ms),
                });
                save_segment_meta(part_path, meta);
                last_meta_save = std::chrono::steady_clock::now();
            } else {
                fatal_status = HttpDownloadStatus::Network;
                fatal_msg = "chunk download failed";
                if (curl.easy_strerror && easy_rc != 0) {
                    fatal_msg += ": ";
                    fatal_msg += curl.easy_strerror(easy_rc);
                }
                if (http_code > 0) {
                    fatal_msg += " (HTTP " + std::to_string(http_code) + ")";
                }
                break;
            }
        }

        if (need_fallback || fatal_status != HttpDownloadStatus::Ok) break;

        // Periodic checkpoint for very large chunks
        if ((std::chrono::steady_clock::now() - last_meta_save) >= std::chrono::seconds(3)) {
            // Snapshot durable bytes currently flushed on disk (done + slot flushed delta)
            SegmentMeta snap = meta;
            for (const auto & s : active_slots) {
                const std::uint64_t flushed_delta = s->buf_start_offset - s->req_start;
                snap.chunks[s->chunk_index].done =
                    std::min(snap.chunks[s->chunk_index].length(),
                             meta.chunks[s->chunk_index].done + flushed_delta);
            }
            save_segment_meta(part_path, snap);
            last_meta_save = std::chrono::steady_clock::now();
        }

        // Event-driven wait (zero busy spin, < 50 ms cancel responsiveness)
        if (still_running > 0) {
            int numfds = 0;
            if (curl.multi_poll) {
                curl.multi_poll(multi, nullptr, 0, 50, &numfds);
            } else if (curl.multi_wait) {
                curl.multi_wait(multi, nullptr, 0, 50, &numfds);
                if (numfds == 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
        }
    }

    // Flush & cleanly detach any remaining active handles
    for (auto & slot : active_slots) {
        if (!slot->io_error && !need_fallback) {
            slot->flush();
            const std::uint64_t written = slot->buf_start_offset - slot->req_start;
            meta.chunks[slot->chunk_index].done += written;
        }
        meta.chunks[slot->chunk_index].in_flight = false;
        curl.multi_remove_handle(multi, slot->easy);
        curl.easy_cleanup(slot->easy);
    }
    active_slots.clear();
    curl.multi_cleanup(multi);
    ::close(fd);

    result.connections_used = max_in_flight_seen;
    std::uint64_t total_done = 0;
    for (const auto & c : meta.chunks) total_done += c.done;
    result.bytes_downloaded = total_done;

    if (need_fallback) {
        remove_download_metadata(part_path);
        out_fallback_single = true;
        result.status = HttpDownloadStatus::Network;
        result.message = "server ignored Range header";
        return result;
    }

    if (fatal_status == HttpDownloadStatus::Cancelled || tracker.cancelled()) {
        save_segment_meta(part_path, meta);
        result.status = HttpDownloadStatus::Cancelled;
        result.message = "download cancelled";
        return result;
    }

    if (fatal_status != HttpDownloadStatus::Ok || total_done < probe.total_bytes) {
        save_segment_meta(part_path, meta);
        result.status = (fatal_status != HttpDownloadStatus::Ok) ? fatal_status : HttpDownloadStatus::Network;
        result.message = fatal_msg.empty() ? "incomplete parallel download" : fatal_msg;
        return result;
    }

    remove_download_metadata(part_path);
    tracker.emit_now();
    result.status = HttpDownloadStatus::Ok;
    return result;
}

#endif  // _WIN32
#endif  // !AVF_USE_NSURLSESSION

}  // namespace

// ---------------------------------------------------------------------------
// Public detail API
// ---------------------------------------------------------------------------
std::uint32_t active_download_count() noexcept {
    return g_active_downloads.load(std::memory_order_acquire);
}

void remove_download_metadata(const std::filesystem::path & part_path) {
    std::error_code ec;
    const auto mp = meta_path_for(part_path);
    std::filesystem::remove(mp, ec);
    std::filesystem::remove(std::filesystem::path(mp.string() + ".tmp"), ec);
}

HardwareDownloadPlan plan_download_profile(
    std::uint64_t total_bytes,
    std::uint32_t active_downloads,
    const HttpDownloadOptions & options
) {
    const SystemHardware hw = detect_system_hardware();
    const std::uint32_t active = std::max<std::uint32_t>(1u, active_downloads);

    HardwareDownloadPlan p;
    p.cpu_cores = hw.cpu_cores;
    p.total_ram_mb = hw.total_ram_mb;
    p.is_mobile = hw.is_mobile;
    p.active_downloads = active;

    // Hardware-adaptive process-wide connection budget & per-file cap
    std::uint32_t max_per_file = 6u;
    if (hw.is_mobile) {
        p.total_connection_budget = 4u;
        max_per_file = 4u;
    } else if (hw.cpu_cores >= 8u && hw.total_ram_mb >= 8192ULL) {
        p.total_connection_budget = 12u;
        max_per_file = 8u;
    } else {
        p.total_connection_budget = 8u;
        max_per_file = 6u;
    }
    if (options.max_connections > 0) {
        max_per_file = std::clamp<std::uint32_t>(options.max_connections, 1u, 16u);
        p.total_connection_budget = std::max(p.total_connection_budget, max_per_file);
    }

    // Memory-aware buffer tuning (shrinks automatically on mobile or multi-file downloads)
    const bool constrained = hw.is_mobile || active >= 3u;
#if defined(_WIN32)
    p.socket_buf_bytes = constrained ? (128 * 1024) : (256 * 1024);
#else
    p.socket_buf_bytes = constrained ? (128 * 1024) : (512 * 1024);
#endif
    p.write_buf_bytes = constrained ? (128 * 1024) : (256 * 1024);

    // Parallelism thresholds
    p.min_parallel_bytes = (options.min_parallel_bytes > 0)
        ? options.min_parallel_bytes
        : (8ULL * 1024ULL * 1024ULL);
    const std::uint64_t min_chunk = (options.min_chunk_bytes > 0)
        ? options.min_chunk_bytes
        : (4ULL * 1024ULL * 1024ULL);

    // Scale connections dynamically across concurrent downloads
    std::uint32_t fair_share = std::max<std::uint32_t>(1u, p.total_connection_budget / active);
    std::uint32_t conns = std::min(fair_share, max_per_file);

    if (total_bytes > 0) {
        if (total_bytes < p.min_parallel_bytes) {
            conns = 1u;
        } else {
            const std::uint64_t max_by_size = std::max<std::uint64_t>(1ULL, total_bytes / min_chunk);
            conns = static_cast<std::uint32_t>(std::min<std::uint64_t>(conns, max_by_size));
        }
        // Choose work-stealing chunk size: target ~4 chunks per connection, clamped to [min_chunk, 32 MiB]
        const std::uint64_t target_chunks = std::clamp<std::uint64_t>(
            static_cast<std::uint64_t>(conns) * 4ULL, 1ULL, 64ULL);
        const std::uint64_t ideal_chunk = total_bytes / target_chunks;
        const std::uint64_t max_chunk = hw.is_mobile ? (16ULL * 1024ULL * 1024ULL) : (32ULL * 1024ULL * 1024ULL);
        p.chunk_bytes = std::clamp<std::uint64_t>(ideal_chunk, min_chunk, std::max(min_chunk, max_chunk));
    } else {
        conns = 1u;
        p.chunk_bytes = min_chunk;
    }

    p.connections = std::max<std::uint32_t>(1u, conns);
    return p;
}

HttpDownloadResult http_download_file(
    const std::string & url,
    const std::filesystem::path & part_path,
    const HttpDownloadOptions & options,
    const std::atomic<bool> * cancel_flag,
    const HttpProgressFn & on_progress
) {
    if (url.empty()) {
        return {HttpDownloadStatus::InvalidArg, "download URL must not be empty", 0, 0, 1, false, false};
    }
    if (is_cancelled(cancel_flag)) {
        return {HttpDownloadStatus::Cancelled, "download cancelled", 0, 0, 1, false, false};
    }

#if defined(__APPLE__) && defined(AVF_USE_NSURLSESSION)
    return http_download_file_apple(url, part_path, options, cancel_flag, on_progress);
#else
    ActiveDownloadGuard active_guard;

    std::error_code ec;
    if (part_path.has_parent_path()) {
        std::filesystem::create_directories(part_path.parent_path(), ec);
        if (ec) {
            return {HttpDownloadStatus::Io, "failed to create download directory: " + ec.message(),
                    0, 0, 1, false, false};
        }
    }

    // Helper: determine safe single-stream resume offset (never resume a multi-chunk sparse file sequentially)
    auto compute_single_resume = [&](std::uint64_t probed_total, const std::string & probed_etag) -> std::uint64_t {
        if (!std::filesystem::is_regular_file(part_path, ec)) return 0;
        const std::uint64_t existing_sz = static_cast<std::uint64_t>(std::filesystem::file_size(part_path, ec));
        if (existing_sz == 0) return 0;

        SegmentMeta sm;
        if (load_segment_meta(part_path, sm)) {
            // If previous attempt was multi-chunk, do NOT resume sequentially from file_size.
            if (sm.chunks.size() != 1) {
                remove_download_metadata(part_path);
                return 0;
            }
            if ((probed_total > 0 && sm.total_bytes != probed_total) ||
                (!probed_etag.empty() && !sm.etag.empty() && sm.etag != probed_etag)) {
                remove_download_metadata(part_path);
                return 0;
            }
            return std::min(existing_sz, sm.chunks[0].done);
        }
        // No metadata sidecar: safe to resume sequential partial file if smaller than total (or total unknown)
        if (probed_total == 0 || existing_sz <= probed_total) {
            return existing_sz;
        }
        return 0;
    };

#  if defined(_WIN32)
    const auto initial_guess = plan_download_profile(options.expected_size_bytes, active_guard.snapshot, options);
    HINTERNET hSession = open_winhttp_session(options.user_agent, initial_guess.total_connection_budget);
    if (!hSession) {
        return {HttpDownloadStatus::Network, "WinHttpOpen failed", 0, 0, 1, false, false};
    }

    ProbeInfo probe;
    for (std::uint32_t attempt = 1; attempt <= std::max<std::uint32_t>(1u, options.max_retries); ++attempt) {
        if (is_cancelled(cancel_flag)) {
            WinHttpCloseHandle(hSession);
            return {HttpDownloadStatus::Cancelled, "download cancelled", 0, 0, 1, false, false};
        }
        probe = probe_url_win(hSession, url);
        if (probe.reachable || !probe.retryable || attempt == options.max_retries) break;
        if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
            WinHttpCloseHandle(hSession);
            return {HttpDownloadStatus::Cancelled, "download cancelled", 0, 0, 1, false, false};
        }
    }

    const std::uint64_t total_size = probe.total_bytes > 0 ? probe.total_bytes : options.expected_size_bytes;
    const auto plan = plan_download_profile(total_size, active_download_count(), options);

    if (probe.reachable && probe.supports_range && probe.total_bytes >= plan.min_parallel_bytes && plan.connections >= 2u) {
        bool fallback_single = false;
        auto res = download_parallel_win(
            hSession, url, probe, part_path, options, plan, cancel_flag, on_progress, fallback_single);
        if (!fallback_single) {
            WinHttpCloseHandle(hSession);
            return res;
        }
    }

    const std::uint64_t single_resume = compute_single_resume(probe.total_bytes, probe.etag);
    const std::string & target_url = (probe.reachable && !probe.effective_url.empty()) ? probe.effective_url : url;
    auto res = download_single_stream_win(
        hSession, target_url, part_path, single_resume, total_size, probe.etag,
        plan, options.max_retries, cancel_flag, on_progress);
    WinHttpCloseHandle(hSession);
    return res;

#  else  // POSIX (libcurl + curl_multi)
    const CurlApi & curl = load_curl();
    if (!curl.loaded_easy()) {
        return {HttpDownloadStatus::Unsupported, "system libcurl is not available", 0, 0, 1, false, false};
    }

    ProbeInfo probe;
    for (std::uint32_t attempt = 1; attempt <= std::max<std::uint32_t>(1u, options.max_retries); ++attempt) {
        if (is_cancelled(cancel_flag)) {
            return {HttpDownloadStatus::Cancelled, "download cancelled", 0, 0, 1, false, false};
        }
        probe = probe_url_curl(curl, url, options.user_agent, cancel_flag);
        if (probe.reachable || !probe.retryable || attempt == options.max_retries) break;
        if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
            return {HttpDownloadStatus::Cancelled, "download cancelled", 0, 0, 1, false, false};
        }
    }

    const std::uint64_t total_size = probe.total_bytes > 0 ? probe.total_bytes : options.expected_size_bytes;
    const auto plan = plan_download_profile(total_size, active_download_count(), options);

    if (curl.loaded_multi() && probe.reachable && probe.supports_range &&
        probe.total_bytes >= plan.min_parallel_bytes && plan.connections >= 2u) {
        bool fallback_single = false;
        auto res = download_parallel_curl(
            curl, url, probe, part_path, options, plan, cancel_flag, on_progress, fallback_single);
        if (!fallback_single) {
            return res;
        }
    }

    const std::uint64_t single_resume = compute_single_resume(probe.total_bytes, probe.etag);
    const std::string & target_url = (probe.reachable && !probe.effective_url.empty()) ? probe.effective_url : url;
    return download_single_stream_curl(
        curl, target_url, part_path, single_resume, total_size, probe.etag,
        options, plan, cancel_flag, on_progress);
#  endif
#endif
}

}  // namespace assistvoxflow::core::detail
