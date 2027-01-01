#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "core/http_downloader.hpp"

#include <algorithm>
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

std::atomic<std::uint32_t> g_active_downloads{0};

struct ActiveDownloadGuard {
    std::uint32_t snapshot = 1;
    ActiveDownloadGuard() noexcept : snapshot(g_active_downloads.fetch_add(1, std::memory_order_acq_rel) + 1) {}
    ~ActiveDownloadGuard() noexcept { g_active_downloads.fetch_sub(1, std::memory_order_acq_rel); }
    ActiveDownloadGuard(const ActiveDownloadGuard &) = delete;
    ActiveDownloadGuard & operator=(const ActiveDownloadGuard &) = delete;
};

struct SystemHardware {
    std::uint32_t cpu_cores = 2;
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
        if (GlobalMemoryStatusEx(&ms)) h.total_ram_mb = static_cast<std::uint64_t>(ms.ullTotalPhys >> 20);
#elif defined(__APPLE__)
        std::uint64_t mem = 0;
        std::size_t sz = sizeof(mem);
        if (::sysctlbyname("hw.memsize", &mem, &sz, nullptr, 0) == 0 && mem > 0) h.total_ram_mb = mem >> 20;
#else
        const long pages = ::sysconf(_SC_PHYS_PAGES), psz = ::sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && psz > 0) h.total_ram_mb = (static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(psz)) >> 20;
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
    for (int t = 0; t < total_ms; t += 25) {
        if (is_cancelled(cancel_flag)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(std::min(25, total_ms - t)));
    }
    return !is_cancelled(cancel_flag);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::string trim_ascii(std::string_view s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

std::string sanitize_meta_token(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c >= 0x20 && c <= 0x7e && c != '\r' && c != '\n') out.push_back(static_cast<char>(c));
    }
    return trim_ascii(out);
}

bool check_free_space(const std::filesystem::path & dir, std::uint64_t needed, bool is_mobile, std::string & err) {
    if (needed == 0) return true;
    std::error_code ec;
    const auto sp = std::filesystem::space(dir, ec);
    if (ec) return true;
    const std::uint64_t headroom = (is_mobile && needed < (64ULL << 20)) ? (16ULL << 20) : (64ULL << 20);
    if (sp.available < needed + headroom) {
        err = "insufficient disk space for download (need " +
              std::to_string((needed + headroom + 1048575ULL) >> 20) + " MiB, have " +
              std::to_string(sp.available >> 20) + " MiB)";
        return false;
    }
    return true;
}

bool preallocate_part_file(const std::filesystem::path & part_path, std::uint64_t total_bytes, std::string & err) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(part_path.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "failed to create temp file"; return false; }
    bool ok = true;
    if (total_bytes > 0) {
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(total_bytes);
        ok = SetFilePointerEx(h, li, nullptr, FILE_BEGIN) && SetEndOfFile(h);
        if (!ok) err = "failed to preallocate temp file";
    }
    CloseHandle(h);
    return ok;
#else
    const int fd = ::open(part_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) { err = "failed to create temp file"; return false; }
    bool ok = true;
    if (total_bytes > 0) {
#  if defined(__linux__) && !defined(__ANDROID__)
        const int frc = ::posix_fallocate(fd, 0, static_cast<off_t>(total_bytes));
        if (frc == ENOSPC) { ok = false; err = "insufficient disk space while preallocating temp file"; }
        else if (frc != 0 && ::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) { ok = false; err = "failed to preallocate temp file"; }
#  elif defined(__APPLE__)
        fstore_t st{F_ALLOCATECONTIG, F_PEOFPOSMODE, 0, static_cast<off_t>(total_bytes), 0};
        if (::fcntl(fd, F_PREALLOCATE, &st) == -1) { st.fst_flags = F_ALLOCATEALL; ::fcntl(fd, F_PREALLOCATE, &st); }
        if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) { ok = false; err = "failed to preallocate temp file"; }
#  else
        if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) { ok = false; err = "failed to preallocate temp file"; }
#  endif
    }
    ::close(fd);
    return ok;
#endif
}

struct DownloadChunk {
    std::uint64_t start = 0, end = 0, done = 0;
    std::uint32_t retries = 0;
    bool in_flight = false;
    [[nodiscard]] std::uint64_t length() const noexcept { return (end >= start) ? (end - start + 1) : 0; }
    [[nodiscard]] bool finished() const noexcept { return done >= length(); }
    [[nodiscard]] std::uint64_t next_offset() const noexcept { return start + done; }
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
    std::string line;
    if (!ifs || !std::getline(ifs, line) || trim_ascii(line) != "v1") return false;
    SegmentMeta m;
    std::size_t expected = 0;
    while (std::getline(ifs, line)) {
        const std::string t = trim_ascii(line);
        if (t.empty()) continue;
        if (t.rfind("total=", 0) == 0) m.total_bytes = std::strtoull(t.c_str() + 6, nullptr, 10);
        else if (t.rfind("etag=", 0) == 0) m.etag = sanitize_meta_token(std::string_view(t).substr(5));
        else if (t.rfind("count=", 0) == 0) {
            expected = static_cast<std::size_t>(std::strtoull(t.c_str() + 6, nullptr, 10));
            if (expected == 0 || expected > 1024) return false;
            m.chunks.reserve(expected);
        } else {
            DownloadChunk c;
            char * p1 = nullptr, * p2 = nullptr, * p3 = nullptr;
            c.start = std::strtoull(t.c_str(), &p1, 10);
            if (!p1 || !*p1) return false;
            c.end = std::strtoull(p1, &p2, 10);
            if (!p2 || !*p2) return false;
            c.done = std::strtoull(p2, &p3, 10);
            if (c.end < c.start || c.done > c.length()) return false;
            m.chunks.push_back(c);
        }
    }
    if (m.total_bytes == 0 || m.chunks.size() != expected) return false;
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
        ofs << "v1\ntotal=" << meta.total_bytes << "\netag=" << sanitize_meta_token(meta.etag)
            << "\ncount=" << meta.chunks.size() << "\n";
        for (const auto & c : meta.chunks) ofs << c.start << ' ' << c.end << ' ' << c.done << '\n';
        if (!ofs.flush()) return;
    }
    std::error_code ec;
    if (!atomic_replace_file(tmp, mp, ec)) std::filesystem::remove(tmp, ec);
}

std::vector<DownloadChunk> build_chunk_plan(std::uint64_t total_bytes, std::uint64_t chunk_bytes) {
    std::vector<DownloadChunk> chunks;
    const std::uint64_t step = std::max<std::uint64_t>(chunk_bytes, 16ULL * 1024ULL);
    for (std::uint64_t off = 0; off < total_bytes;) {
        const std::uint64_t rem = total_bytes - off;
        const std::uint64_t len = (rem <= step + (step / 4)) ? rem : step;
        chunks.push_back({off, off + len - 1, 0, 0, false});
        off += len;
    }
    return chunks;
}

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

std::uint64_t parse_content_range_total(std::string_view val) {
    const std::size_t slash = val.rfind('/');
    if (slash == std::string_view::npos || slash + 1 >= val.size()) return 0;
    const std::string s = trim_ascii(val.substr(slash + 1));
    if (s.empty() || s == "*") return 0;
    char * endp = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &endp, 10);
    return (endp && endp != s.c_str()) ? static_cast<std::uint64_t>(v) : 0;
}

bool parse_content_range_start(std::string_view val, std::uint64_t & out_start) {
    const std::string lower = to_lower_ascii(trim_ascii(val));
    if (lower.rfind("bytes ", 0) != 0) return false;
    const std::string_view rest(lower.data() + 6, lower.size() - 6);
    const std::size_t dash = rest.find('-');
    if (dash == std::string_view::npos || dash == 0) return false;
    const std::string start_s = trim_ascii(rest.substr(0, dash));
    char * endp = nullptr;
    const unsigned long long v = std::strtoull(start_s.c_str(), &endp, 10);
    if (!endp || endp == start_s.c_str()) return false;
    out_start = static_cast<std::uint64_t>(v);
    return true;
}

class ProgressTracker {
public:
    ProgressTracker(std::uint64_t init, std::uint64_t total, const HttpProgressFn & cb, const std::atomic<bool> * ext_cancel)
        : downloaded_(init), total_(total), cb_(cb), ext_cancel_(ext_cancel),
          last_reported_(init), last_tp_(std::chrono::steady_clock::now()) {}

    void set_total(std::uint64_t t) noexcept { total_.store(t, std::memory_order_relaxed); }
    void reset_downloaded(std::uint64_t v) noexcept {
        downloaded_.store(v, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu_);
        last_reported_ = v;
        last_tp_ = std::chrono::steady_clock::now();
    }
    [[nodiscard]] bool cancelled() const noexcept {
        return internal_cancel_.load(std::memory_order_relaxed) || is_cancelled(ext_cancel_);
    }
    [[nodiscard]] std::uint64_t total() const noexcept { return total_.load(std::memory_order_relaxed); }

    bool add_bytes(std::uint64_t delta, bool force = false) {
        const std::uint64_t cur = downloaded_.fetch_add(delta, std::memory_order_relaxed) + delta;
        if (cancelled()) return false;
        if (!cb_) return true;
        const std::uint64_t tot = total_.load(std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = std::chrono::steady_clock::now();
        if (force || (tot > 0 && cur >= tot) ||
            (cur > last_reported_ && ((now - last_tp_) >= std::chrono::milliseconds(100) || cur >= last_reported_ + (512ULL << 10)))) {
            last_reported_ = cur;
            last_tp_ = now;
            if (!cb_(cur, tot)) {
                internal_cancel_.store(true, std::memory_order_relaxed);
                return false;
            }
        }
        return true;
    }
    bool emit_now() { return add_bytes(0, true); }

private:
    std::atomic<std::uint64_t> downloaded_{0}, total_{0};
    std::atomic<bool> internal_cancel_{false};
    const HttpProgressFn & cb_;
    const std::atomic<bool> * ext_cancel_ = nullptr;
    std::mutex mu_;
    std::uint64_t last_reported_ = 0;
    std::chrono::steady_clock::time_point last_tp_;
};

#if !defined(AVF_USE_NSURLSESSION)

// Shared parallel session setup & finalization (used by both WinHTTP and curl_multi)
enum class PrepState { Ready, AlreadyDone, Error };

PrepState prepare_parallel_session(
    const ProbeInfo & probe,
    const std::filesystem::path & part_path,
    const HardwareDownloadPlan & plan,
    SegmentMeta & meta,
    std::uint64_t & out_initial_done,
    bool & out_resumed,
    HttpDownloadResult & out_result
) {
    std::error_code ec;
    out_resumed = false;
    if (std::filesystem::is_regular_file(part_path, ec) &&
        static_cast<std::uint64_t>(std::filesystem::file_size(part_path, ec)) == probe.total_bytes &&
        load_segment_meta(part_path, meta) &&
        meta.total_bytes == probe.total_bytes &&
        (probe.etag.empty() || meta.etag.empty() || meta.etag == probe.etag)) {
        out_resumed = true;
    } else {
        remove_download_metadata(part_path);
        std::string err;
        if (!check_free_space(part_path.parent_path(), probe.total_bytes, plan.is_mobile, err) ||
            !preallocate_part_file(part_path, probe.total_bytes, err)) {
            out_result.status = HttpDownloadStatus::Io;
            out_result.message = err;
            return PrepState::Error;
        }
        meta = {probe.total_bytes, probe.etag, build_chunk_plan(probe.total_bytes, plan.chunk_bytes)};
        save_segment_meta(part_path, meta);
    }
    out_initial_done = 0;
    for (const auto & c : meta.chunks) out_initial_done += c.done;
    out_resumed = (out_resumed && out_initial_done > 0);
    if (out_initial_done >= probe.total_bytes) {
        remove_download_metadata(part_path);
        out_result.status = HttpDownloadStatus::Ok;
        out_result.bytes_downloaded = probe.total_bytes;
        out_result.total_bytes = probe.total_bytes;
        out_result.connections_used = 1;
        out_result.resumed = out_resumed;
        return PrepState::AlreadyDone;
    }
    return PrepState::Ready;
}

HttpDownloadResult finalize_parallel_session(
    const std::filesystem::path & part_path,
    const SegmentMeta & meta,
    std::uint64_t expected_total,
    std::uint32_t max_conns_seen,
    bool resumed,
    bool need_fallback,
    bool cancelled,
    HttpDownloadStatus fatal_status,
    const std::string & fatal_msg,
    ProgressTracker & tracker,
    bool & out_fallback_single
) {
    HttpDownloadResult res;
    res.used_parallel = true;
    res.resumed = resumed;
    res.total_bytes = expected_total;
    res.connections_used = max_conns_seen;
    for (const auto & c : meta.chunks) res.bytes_downloaded += c.done;

    if (need_fallback) {
        std::error_code ec;
        remove_download_metadata(part_path);
        std::filesystem::remove(part_path, ec);
        out_fallback_single = true;
        res.status = HttpDownloadStatus::Network;
        res.message = "server ignored Range header";
        return res;
    }
    if (cancelled || fatal_status == HttpDownloadStatus::Cancelled) {
        save_segment_meta(part_path, meta);
        res.status = HttpDownloadStatus::Cancelled;
        res.message = "download cancelled";
        return res;
    }
    if (fatal_status != HttpDownloadStatus::Ok || res.bytes_downloaded < expected_total) {
        save_segment_meta(part_path, meta);
        res.status = (fatal_status != HttpDownloadStatus::Ok) ? fatal_status : HttpDownloadStatus::Network;
        res.message = fatal_msg.empty() ? "incomplete parallel download" : fatal_msg;
        return res;
    }
    remove_download_metadata(part_path);
    tracker.emit_now();
    res.status = HttpDownloadStatus::Ok;
    return res;
}

template <typename ProbeFn>
ProbeInfo retry_probe(ProbeFn && fn, std::uint32_t max_retries, const std::atomic<bool> * cancel_flag, bool & out_cancelled) {
    out_cancelled = false;
    ProbeInfo probe;
    const std::uint32_t tries = std::max<std::uint32_t>(1u, max_retries);
    for (std::uint32_t i = 1; i <= tries; ++i) {
        if (is_cancelled(cancel_flag)) { out_cancelled = true; return probe; }
        probe = fn();
        if (probe.reachable || !probe.retryable || i == tries) break;
        if (!sleep_cancellable_ms(400 * (1 << (i - 1)), cancel_flag)) { out_cancelled = true; return probe; }
    }
    return probe;
}

// ===========================================================================
// WINDOWS NATIVE WinHTTP ENGINE
// ===========================================================================
#if defined(_WIN32)

struct WinHttpHandle {
    HINTERNET h = nullptr;
    WinHttpHandle() = default;
    explicit WinHttpHandle(HINTERNET handle) noexcept : h(handle) {}
    ~WinHttpHandle() { reset(); }
    WinHttpHandle(const WinHttpHandle &) = delete;
    WinHttpHandle & operator=(const WinHttpHandle &) = delete;
    void reset(HINTERNET next = nullptr) noexcept { if (h) WinHttpCloseHandle(h); h = next; }
    explicit operator bool() const noexcept { return h != nullptr; }
    operator HINTERNET() const noexcept { return h; }
};

struct ParsedUrlWin {
    std::wstring host, path;
    INTERNET_PORT port = INTERNET_DEFAULT_HTTPS_PORT;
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
    uc.dwHostNameLength = uc.dwUrlPathLength = uc.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) return false;
    out.host.assign(uc.lpszHostName, uc.dwHostNameLength);
    out.path.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength > 0) out.path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    out.port = uc.nPort;
    out.secure = (uc.nScheme == INTERNET_SCHEME_HTTPS);
    return !out.host.empty();
}

std::string query_win_header(HINTERNET hReq, DWORD id) {
    DWORD sz = 0;
    WinHttpQueryHeaders(hReq, id, WINHTTP_HEADER_NAME_BY_INDEX, WINHTTP_NO_OUTPUT_BUFFER, &sz, WINHTTP_NO_HEADER_INDEX);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || sz == 0) return {};
    std::wstring buf(sz / sizeof(wchar_t), L'\0');
    if (!WinHttpQueryHeaders(hReq, id, WINHTTP_HEADER_NAME_BY_INDEX, buf.data(), &sz, WINHTTP_NO_HEADER_INDEX)) return {};
    while (!buf.empty() && buf.back() == L'\0') buf.pop_back();
    return wide_to_utf8(buf);
}

DWORD query_win_status(HINTERNET hReq) {
    DWORD status = 0, sz = sizeof(status);
    WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &sz, WINHTTP_NO_HEADER_INDEX);
    return status;
}

std::string query_win_effective_url(HINTERNET hReq, const std::string & fallback) {
    DWORD sz = 0;
    WinHttpQueryOption(hReq, WINHTTP_OPTION_URL, nullptr, &sz);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || sz == 0) return fallback;
    std::wstring buf(sz / sizeof(wchar_t), L'\0');
    if (!WinHttpQueryOption(hReq, WINHTTP_OPTION_URL, buf.data(), &sz)) return fallback;
    while (!buf.empty() && buf.back() == L'\0') buf.pop_back();
    const std::string resolved = wide_to_utf8(buf);
    return resolved.empty() ? fallback : resolved;
}

HINTERNET open_winhttp_session(const std::string & ua, DWORD max_conns) {
    const std::wstring wua = utf8_to_wide(ua.empty() ? "AssistVoxFlow/1.5" : ua);
    HINTERNET s = WinHttpOpen(wua.c_str(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!s) return nullptr;
    WinHttpSetTimeouts(s, 15000, 25000, 30000, 60000);
    DWORD redir = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(s, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof(redir));
    DWORD conns = std::max<DWORD>(max_conns, 8);
    WinHttpSetOption(s, WINHTTP_OPTION_MAX_CONNS_PER_SERVER, &conns, sizeof(conns));
    WinHttpSetOption(s, WINHTTP_OPTION_MAX_CONNS_PER_1_0_SERVER, &conns, sizeof(conns));
    return s;
}

bool win_write_at(HANDLE hFile, const std::uint8_t * data, std::size_t len, std::uint64_t offset) {
    if (len == 0) return true;
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(hFile, li, nullptr, FILE_BEGIN)) return false;
    while (len > 0) {
        DWORD written = 0;
        const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(len, 16U << 20));
        if (!WriteFile(hFile, data, chunk, &written, nullptr) || written == 0) return false;
        data += written;
        len -= written;
    }
    return true;
}

ProbeInfo probe_url_win(HINTERNET hSession, const std::string & url) {
    ParsedUrlWin pu;
    if (!parse_url_win(url, pu)) return {false, false, false, 0, 0, url, {}, "invalid download URL"};

    auto run_one = [&](const wchar_t * verb, const wchar_t * hdrs) -> ProbeInfo {
        ProbeInfo info;
        info.effective_url = url;
        WinHttpHandle conn(WinHttpConnect(hSession, pu.host.c_str(), pu.port, 0));
        if (!conn) { info.retryable = true; info.error_message = "WinHttpConnect failed"; return info; }
        WinHttpHandle req(WinHttpOpenRequest(conn, verb, pu.path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                             WINHTTP_DEFAULT_ACCEPT_TYPES, pu.secure ? WINHTTP_FLAG_SECURE : 0));
        const DWORD hlen = hdrs ? static_cast<DWORD>(std::wcslen(hdrs)) : 0;
        if (!req || !WinHttpSendRequest(req, hdrs ? hdrs : WINHTTP_NO_ADDITIONAL_HEADERS, hlen,
                                        WINHTTP_NO_REQUEST_DATA, 0, 0, 0) || !WinHttpReceiveResponse(req, nullptr)) {
            info.retryable = true;
            info.error_message = "WinHTTP probe failed";
            return info;
        }
        const DWORD st = query_win_status(req);
        info.http_status = static_cast<long>(st);
        info.effective_url = query_win_effective_url(req, url);
        if (st == 200 || st == 206) {
            info.reachable = true;
            info.etag = sanitize_meta_token(query_win_header(req, WINHTTP_QUERY_ETAG));
            if (info.etag.empty()) info.etag = sanitize_meta_token(query_win_header(req, WINHTTP_QUERY_LAST_MODIFIED));
            if (st == 206) {
                const std::uint64_t t = parse_content_range_total(query_win_header(req, WINHTTP_QUERY_CONTENT_RANGE));
                if (t > 0) { info.total_bytes = t; info.supports_range = true; }
            } else {
                const std::string cl = trim_ascii(query_win_header(req, WINHTTP_QUERY_CONTENT_LENGTH));
                if (!cl.empty()) info.total_bytes = std::strtoull(cl.c_str(), nullptr, 10);
                info.supports_range = to_lower_ascii(query_win_header(req, WINHTTP_QUERY_ACCEPT_RANGES)).find("bytes") != std::string::npos;
            }
        } else {
            info.retryable = (st == 429 || st >= 500);
            info.error_message = "HTTP status " + std::to_string(st);
        }
        return info;
    };

    ProbeInfo head = run_one(L"HEAD", nullptr);
    if (head.reachable && head.supports_range && head.total_bytes > 0) return head;
    if (head.http_status == 401 || head.http_status == 404 || head.http_status == 410) return head;
    ProbeInfo range = run_one(L"GET", L"Range: bytes=0-0\r\n");
    return range.reachable ? range : head;
}

HttpDownloadResult download_single_stream_win(
    HINTERNET hSession, const std::string & url, const std::filesystem::path & part_path,
    std::uint64_t resume_from, std::uint64_t known_total, const std::string & known_etag,
    const HardwareDownloadPlan & plan, std::uint32_t max_retries,
    const std::atomic<bool> * cancel_flag, const HttpProgressFn & on_progress
) {
    HttpDownloadResult res;
    res.resumed = (resume_from > 0);
    std::uint64_t offset = resume_from;
    ProgressTracker tracker(offset, known_total, on_progress, cancel_flag);
    const std::uint32_t tries = std::max<std::uint32_t>(1u, max_retries);

    for (std::uint32_t attempt = 1; attempt <= tries; ++attempt) {
        if (tracker.cancelled()) { res.status = HttpDownloadStatus::Cancelled; res.message = "download cancelled"; return res; }
        ParsedUrlWin pu;
        if (!parse_url_win(url, pu)) { res.status = HttpDownloadStatus::InvalidArg; res.message = "invalid URL"; return res; }
        WinHttpHandle conn(WinHttpConnect(hSession, pu.host.c_str(), pu.port, 0));
        WinHttpHandle req(conn ? WinHttpOpenRequest(conn, L"GET", pu.path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                                    WINHTTP_DEFAULT_ACCEPT_TYPES, pu.secure ? WINHTTP_FLAG_SECURE : 0) : nullptr);
        const std::wstring hdrs = offset > 0 ? (L"Range: bytes=" + std::to_wstring(offset) + L"-\r\n") : L"";
        const bool ok = req && WinHttpSendRequest(req, hdrs.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : hdrs.c_str(),
                                                  static_cast<DWORD>(hdrs.size()), WINHTTP_NO_REQUEST_DATA, 0, 0, 0)
                            && WinHttpReceiveResponse(req, nullptr);
        if (!ok) {
            if (attempt == tries) { res.status = HttpDownloadStatus::Network; res.message = "WinHTTP request failed"; return res; }
            if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
                res.status = HttpDownloadStatus::Cancelled; res.message = "download cancelled"; return res;
            }
            continue;
        }
        const DWORD st = query_win_status(req);
        if (st == 416 && offset > 0) {
            remove_download_metadata(part_path);
            tracker.emit_now();
            res.bytes_downloaded = offset;
            res.total_bytes = known_total > 0 ? known_total : offset;
            return res;
        }
        if (st < 200 || st >= 300) {
            if (!(st == 429 || st >= 500) || attempt == tries) {
                res.status = HttpDownloadStatus::Network; res.message = "HTTP status " + std::to_string(st); return res;
            }
            if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
                res.status = HttpDownloadStatus::Cancelled; res.message = "download cancelled"; return res;
            }
            continue;
        }
        const bool appending = (offset > 0 && st == 206);
        if (!appending) { offset = 0; tracker.reset_downloaded(0); res.resumed = false; }
        const std::string cl = trim_ascii(query_win_header(req, WINHTTP_QUERY_CONTENT_LENGTH));
        const std::uint64_t total = cl.empty() ? known_total : (offset + std::strtoull(cl.c_str(), nullptr, 10));
        if (total > 0) tracker.set_total(total);

        std::string space_err;
        if (total > offset && !check_free_space(part_path.parent_path(), total - offset, plan.is_mobile, space_err)) {
            res.status = HttpDownloadStatus::Io; res.message = space_err; return res;
        }
        std::vector<char> fbuf(plan.is_mobile ? (256 << 10) : (1 << 20)), rbuf(plan.socket_buf_bytes);
        std::ofstream ofs;
        ofs.rdbuf()->pubsetbuf(fbuf.data(), static_cast<std::streamsize>(fbuf.size()));
        ofs.open(part_path, std::ios::binary | (appending ? std::ios::app : std::ios::trunc));
        if (!ofs) { res.status = HttpDownloadStatus::Io; res.message = "failed to open temp file"; return res; }

        bool net_err = false, io_err = false;
        std::uint64_t written = offset;
        for (;;) {
            if (tracker.cancelled()) break;
            DWORD got = 0;
            if (!WinHttpReadData(req, rbuf.data(), static_cast<DWORD>(rbuf.size()), &got)) { net_err = true; break; }
            if (got == 0) break;
            ofs.write(rbuf.data(), static_cast<std::streamsize>(got));
            if (!ofs) { io_err = true; break; }
            written += got;
            if (!tracker.add_bytes(got)) break;
        }
        ofs.flush();
        if (!ofs) io_err = true;
        ofs.close();

        if (io_err) { res.status = HttpDownloadStatus::Io; res.message = "disk write failed"; return res; }
        if (tracker.cancelled()) {
            if (total > 0 && written > 0 && written < total) save_segment_meta(part_path, {total, known_etag, {{0, total - 1, written, 0, false}}});
            res.status = HttpDownloadStatus::Cancelled; res.message = "download cancelled"; res.bytes_downloaded = written; res.total_bytes = total; return res;
        }
        if (!net_err) {
            remove_download_metadata(part_path);
            tracker.emit_now();
            res.bytes_downloaded = written; res.total_bytes = total > 0 ? total : written; return res;
        }
        offset = written;
        if (total > 0 && written > 0 && written < total) save_segment_meta(part_path, {total, known_etag, {{0, total - 1, written, 0, false}}});
        if (attempt == tries || !sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
            res.status = tracker.cancelled() ? HttpDownloadStatus::Cancelled : HttpDownloadStatus::Network;
            res.message = tracker.cancelled() ? "download cancelled" : "WinHttpReadData failed";
            return res;
        }
    }
    res.status = HttpDownloadStatus::Network; res.message = "download failed after retries"; return res;
}

HttpDownloadResult download_parallel_win(
    HINTERNET hSession, const std::string & original_url, const ProbeInfo & probe,
    const std::filesystem::path & part_path, const HttpDownloadOptions & options,
    const HardwareDownloadPlan & plan, const std::atomic<bool> * cancel_flag,
    const HttpProgressFn & on_progress, bool & out_fallback_single
) {
    out_fallback_single = false;
    SegmentMeta meta;
    std::uint64_t initial_done = 0;
    bool resumed = false;
    HttpDownloadResult early;
    const PrepState prep = prepare_parallel_session(probe, part_path, plan, meta, initial_done, resumed, early);
    if (prep != PrepState::Ready) {
        if (prep == PrepState::AlreadyDone && on_progress) on_progress(probe.total_bytes, probe.total_bytes);
        return early;
    }

    ProgressTracker tracker(initial_done, probe.total_bytes, on_progress, cancel_flag);
    if (initial_done > 0) tracker.emit_now();

    std::mutex q_mu;
    std::string active_url = probe.effective_url.empty() ? original_url : probe.effective_url;
    bool reprobed = false;
    std::atomic<bool> abort_all{false}, fallback_single{false};
    std::atomic<std::uint32_t> active_workers{0}, throttle_cap{plan.connections}, max_workers_seen{1};
    HttpDownloadStatus fatal_status = HttpDownloadStatus::Ok;
    std::string fatal_msg;
    auto last_meta_save = std::chrono::steady_clock::now();

    auto set_fatal = [&](HttpDownloadStatus st, std::string msg) {
        std::lock_guard<std::mutex> lk(q_mu);
        if (fatal_status == HttpDownloadStatus::Ok) { fatal_status = st; fatal_msg = std::move(msg); }
        abort_all.store(true, std::memory_order_release);
    };

    const std::uint32_t worker_count = std::min<std::uint32_t>(plan.connections, static_cast<std::uint32_t>(meta.chunks.size()));

    auto worker_fn = [&](std::uint32_t worker_idx) {
        HANDLE hFile = CreateFileW(part_path.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) { set_fatal(HttpDownloadStatus::Io, "failed to open temp file"); return; }

        std::vector<std::uint8_t> rbuf(plan.socket_buf_bytes), wbuf;
        wbuf.reserve(plan.write_buf_bytes);
        WinHttpHandle hConnect;
        std::wstring conn_host;
        INTERNET_PORT conn_port = 0;

        for (;;) {
            if (abort_all.load(std::memory_order_acquire) || tracker.cancelled()) break;
            const auto dyn = plan_download_profile(probe.total_bytes, active_download_count(), options);
            const std::uint32_t cap = std::min(dyn.connections, throttle_cap.load(std::memory_order_relaxed));
            if (worker_idx >= cap && active_workers.load(std::memory_order_relaxed) >= cap) {
                if (!sleep_cancellable_ms(100, cancel_flag)) break;
                bool any_left = false;
                { std::lock_guard<std::mutex> lk(q_mu); for (const auto & c : meta.chunks) if (!c.finished() && !c.in_flight) { any_left = true; break; } }
                if (!any_left) break;
                continue;
            }

            std::size_t idx = meta.chunks.size();
            std::uint64_t req_start = 0, req_end = 0;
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
            if (idx == meta.chunks.size()) break;

            const std::uint32_t now_act = active_workers.fetch_add(1, std::memory_order_relaxed) + 1;
            for (std::uint32_t pm = max_workers_seen.load(std::memory_order_relaxed);
                 now_act > pm && !max_workers_seen.compare_exchange_weak(pm, now_act);) {}

            ParsedUrlWin pu;
            if (!parse_url_win(url_copy, pu)) { active_workers.fetch_sub(1); set_fatal(HttpDownloadStatus::InvalidArg, "invalid URL"); break; }
            if (!hConnect || conn_host != pu.host || conn_port != pu.port) {
                hConnect.reset(WinHttpConnect(hSession, pu.host.c_str(), pu.port, 0));
                conn_host = pu.host; conn_port = pu.port;
            }

            WinHttpHandle hReq(hConnect ? WinHttpOpenRequest(hConnect, L"GET", pu.path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                                             WINHTTP_DEFAULT_ACCEPT_TYPES, pu.secure ? WINHTTP_FLAG_SECURE : 0) : nullptr);
            const std::wstring rhdr = L"Range: bytes=" + std::to_wstring(req_start) + L"-" + std::to_wstring(req_end) + L"\r\n";
            const bool ok = hReq && WinHttpSendRequest(hReq, rhdr.c_str(), static_cast<DWORD>(rhdr.size()), WINHTTP_NO_REQUEST_DATA, 0, 0, 0)
                                 && WinHttpReceiveResponse(hReq, nullptr);
            const DWORD st = ok ? query_win_status(hReq) : 0;

            bool range_mismatch = false;
            if (ok && st == 206) {
                std::uint64_t cr_start = 0;
                const std::string cr = query_win_header(hReq, WINHTTP_QUERY_CONTENT_RANGE);
                if (!cr.empty() && parse_content_range_start(cr, cr_start) && cr_start != req_start) {
                    range_mismatch = true;
                }
            }
            if (ok && (st == 200 || range_mismatch)) {
                active_workers.fetch_sub(1, std::memory_order_relaxed);
                fallback_single.store(true, std::memory_order_release);
                abort_all.store(true, std::memory_order_release);
                break;
            }

            bool io_err = false;
            std::uint64_t cur_off = req_start, buf_off = req_start;
            wbuf.clear();
            auto flush_wbuf = [&]() -> bool {
                if (wbuf.empty()) return true;
                if (!win_write_at(hFile, wbuf.data(), wbuf.size(), buf_off)) return false;
                buf_off += wbuf.size();
                wbuf.clear();
                return true;
            };

            if (ok && st == 206) {
                const std::uint64_t limit = req_end + 1;
                for (;;) {
                    if (abort_all.load(std::memory_order_acquire) || tracker.cancelled()) break;
                    DWORD got = 0;
                    if (!WinHttpReadData(hReq, rbuf.data(), static_cast<DWORD>(rbuf.size()), &got) || got == 0) break;
                    const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(got, cur_off < limit ? limit - cur_off : 0));
                    if (take > 0) {
                        if (wbuf.size() + take > plan.write_buf_bytes && !flush_wbuf()) { io_err = true; break; }
                        wbuf.insert(wbuf.end(), rbuf.data(), rbuf.data() + take);
                        cur_off += take;
                        if (!tracker.add_bytes(take)) { abort_all.store(true, std::memory_order_release); break; }
                    }
                    if (cur_off >= limit) break;
                }
                if (!io_err && !flush_wbuf()) io_err = true;
            }
            active_workers.fetch_sub(1, std::memory_order_relaxed);

            if (io_err) { set_fatal(HttpDownloadStatus::Io, "disk write failed"); break; }

            bool need_retry = false, do_reprobe = false;
            std::uint32_t retry_n = 0;
            {
                std::lock_guard<std::mutex> lk(q_mu);
                meta.chunks[idx].done += (buf_off - req_start);
                meta.chunks[idx].in_flight = false;
                const bool done = meta.chunks[idx].finished();
                const auto now = std::chrono::steady_clock::now();
                if (done || (now - last_meta_save) >= std::chrono::seconds(2)) {
                    save_segment_meta(part_path, meta);
                    last_meta_save = now;
                }
                if (!done && !abort_all.load(std::memory_order_acquire) && !tracker.cancelled()) {
                    if (st == 429 || st == 503) {
                        const std::uint32_t c = throttle_cap.load(std::memory_order_relaxed);
                        if (c > 1) throttle_cap.store(std::max<std::uint32_t>(1, c / 2), std::memory_order_relaxed);
                    }
                    if ((st == 403 || st == 404 || st == 410) && !reprobed && active_url != original_url) {
                        reprobed = true; do_reprobe = true;
                    }
                    const bool retryable = (!ok || st == 206 || st == 429 || st >= 500 || do_reprobe);
                    if (retryable && meta.chunks[idx].retries < options.max_retries) {
                        retry_n = ++meta.chunks[idx].retries; need_retry = true;
                    } else {
                        if (fatal_status == HttpDownloadStatus::Ok) {
                            fatal_status = HttpDownloadStatus::Network;
                            fatal_msg = ok ? ("chunk HTTP status " + std::to_string(st)) : "WinHTTP chunk failed";
                        }
                        abort_all.store(true, std::memory_order_release);
                    }
                }
            }
            if (do_reprobe) {
                ProbeInfo rp = probe_url_win(hSession, original_url);
                if (rp.reachable && !rp.effective_url.empty()) { std::lock_guard<std::mutex> lk(q_mu); active_url = rp.effective_url; }
            }
            if (need_retry) {
                hConnect.reset();
                sleep_cancellable_ms(400 * (1 << (retry_n - 1)), cancel_flag);
            }
        }
        CloseHandle(hFile);
    };

    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (std::uint32_t i = 0; i < worker_count; ++i) workers.emplace_back(worker_fn, i);
    for (auto & t : workers) if (t.joinable()) t.join();

    return finalize_parallel_session(
        part_path, meta, probe.total_bytes, max_workers_seen.load(std::memory_order_relaxed),
        resumed, fallback_single.load(std::memory_order_acquire), tracker.cancelled(),
        fatal_status, fatal_msg, tracker, out_fallback_single);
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
    union { void * whatever; int result; } data;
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

    [[nodiscard]] bool loaded_easy() const noexcept { return easy_init && easy_setopt && easy_perform && easy_getinfo && easy_cleanup; }
    [[nodiscard]] bool loaded_multi() const noexcept {
        return loaded_easy() && multi_init && multi_add_handle && multi_remove_handle &&
               multi_perform && (multi_poll || multi_wait) && multi_info_read && multi_cleanup;
    }
};

template <typename Fn>
void load_sym(void * handle, const char * name, Fn & out) {
    out = reinterpret_cast<Fn>(::dlsym(handle, name));
}

const CurlApi & load_curl() {
    static const CurlApi api = []() {
        CurlApi a;
#if defined(AVF_USE_LINKED_CURL)
        a.global_init = [](long f) -> int { return static_cast<int>(::curl_global_init(f)); };
        a.easy_init = []() -> CurlHandle * { return ::curl_easy_init(); };
        a.easy_setopt = reinterpret_cast<decltype(a.easy_setopt)>(&::curl_easy_setopt);
        a.easy_perform = [](CurlHandle * h) -> int { return static_cast<int>(::curl_easy_perform(static_cast<CURL *>(h))); };
        a.easy_getinfo = reinterpret_cast<decltype(a.easy_getinfo)>(&::curl_easy_getinfo);
        a.easy_cleanup = [](CurlHandle * h) { ::curl_easy_cleanup(static_cast<CURL *>(h)); };
        a.easy_strerror = [](int c) -> const char * { return ::curl_easy_strerror(static_cast<CURLcode>(c)); };
        a.multi_init = []() -> CurlMultiHandle * { return ::curl_multi_init(); };
        a.multi_add_handle = [](CurlMultiHandle * m, CurlHandle * e) -> int { return static_cast<int>(::curl_multi_add_handle(static_cast<CURLM *>(m), static_cast<CURL *>(e))); };
        a.multi_remove_handle = [](CurlMultiHandle * m, CurlHandle * e) -> int { return static_cast<int>(::curl_multi_remove_handle(static_cast<CURLM *>(m), static_cast<CURL *>(e))); };
        a.multi_perform = [](CurlMultiHandle * m, int * r) -> int { return static_cast<int>(::curl_multi_perform(static_cast<CURLM *>(m), r)); };
        a.multi_poll = reinterpret_cast<decltype(a.multi_poll)>(&::curl_multi_poll);
        a.multi_wait = reinterpret_cast<decltype(a.multi_wait)>(&::curl_multi_wait);
        a.multi_info_read = reinterpret_cast<decltype(a.multi_info_read)>(&::curl_multi_info_read);
        a.multi_setopt = reinterpret_cast<decltype(a.multi_setopt)>(&::curl_multi_setopt);
        a.multi_cleanup = [](CurlMultiHandle * m) -> int { return static_cast<int>(::curl_multi_cleanup(static_cast<CURLM *>(m))); };
#else
        void * src = ::dlsym(RTLD_DEFAULT, "curl_easy_init") ? RTLD_DEFAULT : nullptr;
        if (!src) {
#  if defined(__APPLE__)
            const char * cands[] = {"/usr/lib/libcurl.4.dylib", "/usr/lib/libcurl.dylib", "libcurl.4.dylib", "libcurl.dylib"};
#  elif defined(__ANDROID__)
            const char * cands[] = {"libcurl.so", "libcurl.so.4"};
#  else
            const char * cands[] = {"libcurl.so.4", "libcurl-gnutls.so.4", "libcurl.so"};
#  endif
            for (const char * n : cands) { if ((a.so = ::dlopen(n, RTLD_LAZY | RTLD_LOCAL))) { src = a.so; break; } }
        }
        if (!src) return a;
        load_sym(src, "curl_global_init", a.global_init);
        load_sym(src, "curl_easy_init", a.easy_init);
        load_sym(src, "curl_easy_setopt", a.easy_setopt);
        load_sym(src, "curl_easy_perform", a.easy_perform);
        load_sym(src, "curl_easy_getinfo", a.easy_getinfo);
        load_sym(src, "curl_easy_cleanup", a.easy_cleanup);
        load_sym(src, "curl_easy_strerror", a.easy_strerror);
        load_sym(src, "curl_multi_init", a.multi_init);
        load_sym(src, "curl_multi_add_handle", a.multi_add_handle);
        load_sym(src, "curl_multi_remove_handle", a.multi_remove_handle);
        load_sym(src, "curl_multi_perform", a.multi_perform);
        load_sym(src, "curl_multi_poll", a.multi_poll);
        load_sym(src, "curl_multi_wait", a.multi_wait);
        load_sym(src, "curl_multi_info_read", a.multi_info_read);
        load_sym(src, "curl_multi_setopt", a.multi_setopt);
        load_sym(src, "curl_multi_cleanup", a.multi_cleanup);
#endif
        if (a.global_init) a.global_init(3L);
        return a;
    }();
    return api;
}

// Verified libcurl ABI constants (curl.h / multi.h)
enum : int {
    DL_CURLOPT_WRITEDATA = 10001, DL_CURLOPT_URL = 10002, DL_CURLOPT_RANGE = 10007,
    DL_CURLOPT_USERAGENT = 10018, DL_CURLOPT_HEADERDATA = 10029, DL_CURLOPT_XFERINFODATA = 10057,
    DL_CURLOPT_PRIVATE = 10103, DL_CURLOPT_LOW_SPEED_LIMIT = 19, DL_CURLOPT_LOW_SPEED_TIME = 20,
    DL_CURLOPT_NOPROGRESS = 43, DL_CURLOPT_NOBODY = 44, DL_CURLOPT_FAILONERROR = 45,
    DL_CURLOPT_FOLLOWLOCATION = 52, DL_CURLOPT_MAXREDIRS = 68, DL_CURLOPT_CONNECTTIMEOUT = 78,
    DL_CURLOPT_BUFFERSIZE = 98, DL_CURLOPT_NOSIGNAL = 99, DL_CURLOPT_TCP_KEEPALIVE = 213,
    DL_CURLOPT_TCP_KEEPIDLE = 214, DL_CURLOPT_TCP_KEEPINTVL = 215, DL_CURLOPT_PIPEWAIT = 237,
    DL_CURLOPT_WRITEFUNCTION = 20011, DL_CURLOPT_HEADERFUNCTION = 20079,
    DL_CURLOPT_XFERINFOFUNCTION = 20219, DL_CURLOPT_RESUME_FROM_LARGE = 30116,
    DL_CURLINFO_EFFECTIVE_URL = 0x100001, DL_CURLINFO_RESPONSE_CODE = 0x200002,
    DL_CURLINFO_CONTENT_LENGTH_DOWNLOAD_T = 0x60000f,
    DL_CURLMOPT_PIPELINING = 3, DL_CURLMOPT_MAX_HOST_CONNECTIONS = 7, DL_CURLMOPT_MAX_TOTAL_CONNECTIONS = 13,
    DL_CURLMSG_DONE = 1,
    DL_CURLE_COULDNT_CONNECT = 7, DL_CURLE_PARTIAL_FILE = 18, DL_CURLE_WRITE_ERROR = 23,
    DL_CURLE_OPERATION_TIMEDOUT = 28, DL_CURLE_RANGE_ERROR = 33, DL_CURLE_ABORTED_BY_CALLBACK = 42,
    DL_CURLE_GOT_NOTHING = 52, DL_CURLE_RECV_ERROR = 56,
};

bool is_retryable_curl(int rc, long code) noexcept {
    return code == 429 || code == 500 || code == 502 || code == 503 || code == 504 ||
           rc == DL_CURLE_COULDNT_CONNECT || rc == DL_CURLE_PARTIAL_FILE ||
           rc == DL_CURLE_OPERATION_TIMEDOUT || rc == DL_CURLE_GOT_NOTHING || rc == DL_CURLE_RECV_ERROR;
}

void apply_common_curl_opts(const CurlApi & curl, CurlHandle * h, const std::string & url, const std::string & ua, long buf_sz) {
    curl.easy_setopt(h, DL_CURLOPT_URL, url.c_str());
    curl.easy_setopt(h, DL_CURLOPT_USERAGENT, ua.c_str());
    curl.easy_setopt(h, DL_CURLOPT_FOLLOWLOCATION, 1L);
    curl.easy_setopt(h, DL_CURLOPT_MAXREDIRS, 10L);
    curl.easy_setopt(h, DL_CURLOPT_NOSIGNAL, 1L);
    curl.easy_setopt(h, DL_CURLOPT_TCP_KEEPALIVE, 1L);
    curl.easy_setopt(h, DL_CURLOPT_TCP_KEEPIDLE, 30L);
    curl.easy_setopt(h, DL_CURLOPT_TCP_KEEPINTVL, 15L);
    curl.easy_setopt(h, DL_CURLOPT_CONNECTTIMEOUT, 20L);
    curl.easy_setopt(h, DL_CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl.easy_setopt(h, DL_CURLOPT_LOW_SPEED_TIME, 30L);
    if (buf_sz > 0) curl.easy_setopt(h, DL_CURLOPT_BUFFERSIZE, buf_sz);
}

bool pwrite_all(int fd, const std::uint8_t * data, std::size_t len, std::uint64_t offset) {
    while (len > 0) {
#if defined(__ANDROID__) && defined(__ANDROID_API__) && (__ANDROID_API__ < 24)
        const ssize_t w = ::pwrite64(fd, data, len, static_cast<off64_t>(offset));
#else
        const ssize_t w = ::pwrite(fd, data, len, static_cast<off_t>(offset));
#endif
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        data += static_cast<std::size_t>(w);
        len -= static_cast<std::size_t>(w);
        offset += static_cast<std::uint64_t>(w);
    }
    return true;
}

struct CurlProbeState {
    long status_code = 0;
    bool accept_ranges = false, abort_body_on_200 = false, aborted_cleanly = false;
    std::uint64_t content_length = 0, content_range_total = 0;
    std::string etag, last_modified;
};

std::size_t curl_probe_header_cb(char * ptr, std::size_t sz, std::size_t nm, void * ud) {
    auto * st = static_cast<CurlProbeState *>(ud);
    const std::size_t n = sz * nm;
    const std::string_view line(ptr, n);
    if (line.rfind("HTTP/", 0) == 0) {
        st->accept_ranges = false; st->content_length = 0; st->content_range_total = 0;
        st->etag.clear(); st->last_modified.clear();
        if (const std::size_t sp = line.find(' '); sp != std::string_view::npos)
            st->status_code = std::strtol(line.data() + sp + 1, nullptr, 10);
        return n;
    }
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) return n;
    const std::string k = to_lower_ascii(trim_ascii(line.substr(0, colon)));
    const std::string v = trim_ascii(line.substr(colon + 1));
    if (k == "accept-ranges") st->accept_ranges = (to_lower_ascii(v).find("bytes") != std::string::npos);
    else if (k == "content-length") st->content_length = std::strtoull(v.c_str(), nullptr, 10);
    else if (k == "content-range") { if (auto t = parse_content_range_total(v); t > 0) st->content_range_total = t; }
    else if (k == "etag") st->etag = sanitize_meta_token(v);
    else if (k == "last-modified") st->last_modified = sanitize_meta_token(v);
    return n;
}

std::size_t curl_probe_write_cb(char *, std::size_t sz, std::size_t nm, void * ud) {
    auto * st = static_cast<CurlProbeState *>(ud);
    if (st->abort_body_on_200 && st->status_code == 200) { st->aborted_cleanly = true; return 0; }
    return sz * nm;
}

ProbeInfo probe_url_curl(const CurlApi & curl, const std::string & url, const std::string & ua, const std::atomic<bool> * cancel_flag) {
    auto run_one = [&](bool range_get) -> ProbeInfo {
        ProbeInfo info;
        info.effective_url = url;
        if (is_cancelled(cancel_flag)) { info.error_message = "download cancelled"; return info; }
        CurlHandle * h = curl.easy_init();
        if (!h) { info.retryable = true; info.error_message = "curl_easy_init failed"; return info; }
        CurlProbeState st;
        st.abort_body_on_200 = range_get;
        apply_common_curl_opts(curl, h, url, ua, 0);
        curl.easy_setopt(h, DL_CURLOPT_LOW_SPEED_LIMIT, 1L);
        curl.easy_setopt(h, DL_CURLOPT_LOW_SPEED_TIME, 20L);
        curl.easy_setopt(h, DL_CURLOPT_HEADERFUNCTION, &curl_probe_header_cb);
        curl.easy_setopt(h, DL_CURLOPT_HEADERDATA, &st);
        curl.easy_setopt(h, DL_CURLOPT_WRITEFUNCTION, &curl_probe_write_cb);
        curl.easy_setopt(h, DL_CURLOPT_WRITEDATA, &st);
        if (range_get) curl.easy_setopt(h, DL_CURLOPT_RANGE, "0-0");
        else curl.easy_setopt(h, DL_CURLOPT_NOBODY, 1L);

        const int rc = curl.easy_perform(h);
        long code = 0;
        const char * eff = nullptr;
        long long cl = -1;
        curl.easy_getinfo(h, DL_CURLINFO_RESPONSE_CODE, &code);
        curl.easy_getinfo(h, DL_CURLINFO_EFFECTIVE_URL, &eff);
        curl.easy_getinfo(h, DL_CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &cl);
        if (eff && eff[0]) info.effective_url = eff;
        curl.easy_cleanup(h);
        info.http_status = code;
        if (((rc == 0) || (rc == DL_CURLE_WRITE_ERROR && st.aborted_cleanly)) && (code == 200 || code == 206)) {
            info.reachable = true;
            info.etag = !st.etag.empty() ? st.etag : st.last_modified;
            if (code == 206 && st.content_range_total > 0) {
                info.supports_range = true;
                info.total_bytes = st.content_range_total;
            } else {
                info.supports_range = st.accept_ranges;
                info.total_bytes = st.content_length > 0 ? st.content_length : (cl > 0 ? static_cast<std::uint64_t>(cl) : 0);
            }
        } else {
            info.retryable = is_retryable_curl(rc, code);
            info.error_message = code > 0 ? ("HTTP status " + std::to_string(code))
                                          : (curl.easy_strerror ? std::string(curl.easy_strerror(rc)) : "probe failed");
        }
        return info;
    };

    ProbeInfo head = run_one(false);
    if (head.reachable && head.supports_range && head.total_bytes > 0) return head;
    if (head.http_status == 401 || head.http_status == 404 || head.http_status == 410) return head;
    ProbeInfo range = run_one(true);
    return range.reachable ? range : head;
}

struct CurlSingleState {
    std::filesystem::path part_path;
    std::ofstream * ofs = nullptr;
    std::uint64_t resume_offset = 0, written_session = 0;
    ProgressTracker * tracker = nullptr;
    long status_code = 0;
    bool opened = false, cancelled = false, io_error = false, saw_200_reset = false;
};

std::size_t curl_single_header_cb(char * ptr, std::size_t sz, std::size_t nm, void * ud) {
    auto * st = static_cast<CurlSingleState *>(ud);
    const std::size_t n = sz * nm;
    const std::string_view line(ptr, n);
    if (line.rfind("HTTP/", 0) == 0) {
        if (const std::size_t sp = line.find(' '); sp != std::string_view::npos) {
            st->status_code = std::strtol(line.data() + sp + 1, nullptr, 10);
            if (st->status_code == 200 && st->resume_offset > 0) st->saw_200_reset = true;
            else if (st->status_code == 206) st->saw_200_reset = false;
        }
    }
    return n;
}

std::size_t curl_single_write_cb(char * ptr, std::size_t sz, std::size_t nm, void * ud) {
    auto * st = static_cast<CurlSingleState *>(ud);
    if (st->tracker->cancelled()) { st->cancelled = true; return 0; }
    const std::size_t n = sz * nm;
    if (st->status_code >= 300 && st->status_code < 400) return n;  // Discard redirect body cleanly.
    if (!st->opened) {
        const bool trunc = (st->resume_offset == 0) || st->saw_200_reset;
        if (trunc) { st->resume_offset = 0; st->tracker->reset_downloaded(0); }
        st->ofs->open(st->part_path, std::ios::binary | (trunc ? std::ios::trunc : std::ios::app));
        if (!(*st->ofs)) { st->io_error = true; return 0; }
        st->opened = true;
    }
    st->ofs->write(ptr, static_cast<std::streamsize>(n));
    if (!(*st->ofs)) { st->io_error = true; return 0; }
    st->written_session += n;
    if (!st->tracker->add_bytes(n)) { st->cancelled = true; return 0; }
    return n;
}

int curl_single_xfer_cb(void * ud, long long dltotal, long long, long long, long long) {
    auto * st = static_cast<CurlSingleState *>(ud);
    if (st->tracker->cancelled()) { st->cancelled = true; return 1; }
    if (st->opened && dltotal > 0 && st->tracker->total() == 0)
        st->tracker->set_total(st->resume_offset + static_cast<std::uint64_t>(dltotal));
    return 0;
}

HttpDownloadResult download_single_stream_curl(
    const CurlApi & curl, const std::string & url, const std::filesystem::path & part_path,
    std::uint64_t resume_from, std::uint64_t known_total, const std::string & known_etag,
    const HttpDownloadOptions & options, const HardwareDownloadPlan & plan,
    const std::atomic<bool> * cancel_flag, const HttpProgressFn & on_progress
) {
    HttpDownloadResult res;
    res.resumed = (resume_from > 0);
    std::uint64_t offset = resume_from;
    ProgressTracker tracker(offset, known_total, on_progress, cancel_flag);
    const std::uint32_t tries = std::max<std::uint32_t>(1u, options.max_retries);

    for (std::uint32_t attempt = 1; attempt <= tries; ++attempt) {
        if (tracker.cancelled()) { res.status = HttpDownloadStatus::Cancelled; res.message = "download cancelled"; return res; }
        std::string space_err;
        if (known_total > offset && !check_free_space(part_path.parent_path(), known_total - offset, plan.is_mobile, space_err)) {
            res.status = HttpDownloadStatus::Io; res.message = space_err; return res;
        }
        std::vector<char> fbuf(plan.is_mobile ? (256 << 10) : (1 << 20));
        std::ofstream ofs;
        ofs.rdbuf()->pubsetbuf(fbuf.data(), static_cast<std::streamsize>(fbuf.size()));

        CurlHandle * h = curl.easy_init();
        if (!h) { res.status = HttpDownloadStatus::Network; res.message = "curl_easy_init failed"; return res; }
        CurlSingleState st{part_path, &ofs, offset, 0, &tracker};
        apply_common_curl_opts(curl, h, url, options.user_agent, static_cast<long>(plan.socket_buf_bytes));
        curl.easy_setopt(h, DL_CURLOPT_FAILONERROR, 1L);
        curl.easy_setopt(h, DL_CURLOPT_HEADERFUNCTION, &curl_single_header_cb);
        curl.easy_setopt(h, DL_CURLOPT_HEADERDATA, &st);
        curl.easy_setopt(h, DL_CURLOPT_WRITEFUNCTION, &curl_single_write_cb);
        curl.easy_setopt(h, DL_CURLOPT_WRITEDATA, &st);
        curl.easy_setopt(h, DL_CURLOPT_NOPROGRESS, 0L);
        curl.easy_setopt(h, DL_CURLOPT_XFERINFOFUNCTION, &curl_single_xfer_cb);
        curl.easy_setopt(h, DL_CURLOPT_XFERINFODATA, &st);
        if (offset > 0) curl.easy_setopt(h, DL_CURLOPT_RESUME_FROM_LARGE, static_cast<long long>(offset));

        const int rc = curl.easy_perform(h);
        long http_code = 0;
        curl.easy_getinfo(h, DL_CURLINFO_RESPONSE_CODE, &http_code);
        curl.easy_cleanup(h);
        if (ofs.is_open()) { ofs.flush(); if (!ofs) st.io_error = true; ofs.close(); }

        const std::uint64_t pos = st.resume_offset + st.written_session, tot = tracker.total();
        if (st.saw_200_reset) res.resumed = false;
        if (st.cancelled || rc == DL_CURLE_ABORTED_BY_CALLBACK || tracker.cancelled()) {
            if (tot > 0 && pos > 0 && pos < tot) save_segment_meta(part_path, {tot, known_etag, {{0, tot - 1, pos, 0, false}}});
            res.status = HttpDownloadStatus::Cancelled; res.message = "download cancelled"; res.bytes_downloaded = pos; res.total_bytes = tot; return res;
        }
        if (st.io_error) { res.status = HttpDownloadStatus::Io; res.message = "disk write failed"; return res; }
        if ((rc == DL_CURLE_RANGE_ERROR || http_code == 416) && offset > 0) {
            remove_download_metadata(part_path); tracker.emit_now();
            res.bytes_downloaded = offset; res.total_bytes = tot > 0 ? tot : offset; return res;
        }
        if (rc == 0) {
            remove_download_metadata(part_path); tracker.emit_now();
            res.bytes_downloaded = pos; res.total_bytes = tot > 0 ? tot : pos; return res;
        }
        if (tot > 0 && pos > 0 && pos < tot) save_segment_meta(part_path, {tot, known_etag, {{0, tot - 1, pos, 0, false}}});
        offset = pos;
        if (!is_retryable_curl(rc, http_code) || attempt == tries) {
            res.status = HttpDownloadStatus::Network;
            res.message = "download failed";
            if (curl.easy_strerror) { res.message += ": "; res.message += curl.easy_strerror(rc); }
            if (http_code > 0) res.message += " (HTTP " + std::to_string(http_code) + ")";
            return res;
        }
        if (!sleep_cancellable_ms(400 * (1 << (attempt - 1)), cancel_flag)) {
            res.status = HttpDownloadStatus::Cancelled; res.message = "download cancelled"; return res;
        }
    }
    res.status = HttpDownloadStatus::Network; res.message = "download failed after retries"; return res;
}

struct MultiChunkSlot {
    CurlHandle * easy = nullptr;
    std::size_t chunk_index = 0;
    int fd = -1;
    std::uint64_t req_start = 0, req_end = 0, cur_offset = 0, buf_start_offset = 0;
    std::size_t write_buf_cap = 256 << 10;
    std::vector<std::uint8_t> write_buf;
    std::string range_str;
    long status_code = 0;
    bool got_200 = false, range_mismatch = false, io_error = false, cancelled = false;
    ProgressTracker * tracker = nullptr;

    bool flush() {
        if (write_buf.empty()) return true;
        if (!pwrite_all(fd, write_buf.data(), write_buf.size(), buf_start_offset)) { io_error = true; return false; }
        buf_start_offset += write_buf.size();
        write_buf.clear();
        return true;
    }
};

std::size_t curl_multi_header_cb(char * ptr, std::size_t sz, std::size_t nm, void * ud) {
    auto * s = static_cast<MultiChunkSlot *>(ud);
    const std::size_t n = sz * nm;
    const std::string_view line(ptr, n);
    if (line.rfind("HTTP/", 0) == 0) {
        s->range_mismatch = false;
        if (const std::size_t sp = line.find(' '); sp != std::string_view::npos)
            s->status_code = std::strtol(line.data() + sp + 1, nullptr, 10);
        return n;
    }
    const std::size_t colon = line.find(':');
    if (colon != std::string_view::npos && s->status_code == 206) {
        if (to_lower_ascii(trim_ascii(line.substr(0, colon))) == "content-range") {
            std::uint64_t cr_start = 0;
            if (parse_content_range_start(line.substr(colon + 1), cr_start) && cr_start != s->req_start) {
                s->range_mismatch = true;
            }
        }
    }
    return n;
}

std::size_t curl_multi_write_cb(char * ptr, std::size_t sz, std::size_t nm, void * ud) {
    auto * s = static_cast<MultiChunkSlot *>(ud);
    if (s->tracker->cancelled()) { s->cancelled = true; return 0; }
    const std::size_t n = sz * nm;
    if (s->status_code >= 300 && s->status_code < 400) return n;  // Discard redirect body cleanly.
    if (s->status_code == 200 || s->range_mismatch) { s->got_200 = true; return 0; }
    if (s->status_code != 206) return 0;
    const std::uint64_t limit = s->req_end + 1;
    const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(n, s->cur_offset < limit ? limit - s->cur_offset : 0));
    if (take > 0) {
        if (s->write_buf.size() + take > s->write_buf_cap && !s->flush()) return 0;
        const auto * b = reinterpret_cast<const std::uint8_t *>(ptr);
        s->write_buf.insert(s->write_buf.end(), b, b + take);
        s->cur_offset += take;
        if (!s->tracker->add_bytes(take)) { s->cancelled = true; return 0; }
    }
    return n;
}

HttpDownloadResult download_parallel_curl(
    const CurlApi & curl, const std::string & original_url, const ProbeInfo & probe,
    const std::filesystem::path & part_path, const HttpDownloadOptions & options,
    const HardwareDownloadPlan & plan, const std::atomic<bool> * cancel_flag,
    const HttpProgressFn & on_progress, bool & out_fallback_single
) {
    out_fallback_single = false;
    SegmentMeta meta;
    std::uint64_t initial_done = 0;
    bool resumed = false;
    HttpDownloadResult early;
    const PrepState prep = prepare_parallel_session(probe, part_path, plan, meta, initial_done, resumed, early);
    if (prep != PrepState::Ready) {
        if (prep == PrepState::AlreadyDone && on_progress) on_progress(probe.total_bytes, probe.total_bytes);
        return early;
    }

    const int fd = ::open(part_path.c_str(), O_RDWR);
    if (fd < 0) return {HttpDownloadStatus::Io, "failed to open temp file", initial_done, probe.total_bytes, 1, true, resumed};
    CurlMultiHandle * multi = curl.multi_init();
    if (!multi) { ::close(fd); return {HttpDownloadStatus::Network, "curl_multi_init failed", initial_done, probe.total_bytes, 1, true, resumed}; }
    if (curl.multi_setopt) {
        const long max_c = static_cast<long>(std::max<std::uint32_t>(plan.total_connection_budget, 8));
        curl.multi_setopt(multi, DL_CURLMOPT_PIPELINING, 2L);  // CURLPIPE_MULTIPLEX
        curl.multi_setopt(multi, DL_CURLMOPT_MAX_HOST_CONNECTIONS, max_c);
        curl.multi_setopt(multi, DL_CURLMOPT_MAX_TOTAL_CONNECTIONS, max_c);
    }

    ProgressTracker tracker(initial_done, probe.total_bytes, on_progress, cancel_flag);
    if (initial_done > 0) tracker.emit_now();

    std::string active_url = probe.effective_url.empty() ? original_url : probe.effective_url;
    bool reprobed = false, need_fallback = false;
    std::uint32_t throttle_cap = plan.total_connection_budget, max_seen = 1;
    std::vector<std::pair<std::size_t, std::chrono::steady_clock::time_point>> retry_wait;
    std::vector<std::unique_ptr<MultiChunkSlot>> active_slots;
    HttpDownloadStatus fatal_status = HttpDownloadStatus::Ok;
    std::string fatal_msg;
    auto last_meta_save = std::chrono::steady_clock::now();

    auto is_waiting = [&](std::size_t i) {
        return std::any_of(retry_wait.begin(), retry_wait.end(), [i](const auto & p) { return p.first == i; });
    };

    auto launch_chunk = [&](std::size_t idx, const HardwareDownloadPlan & cur_plan) -> bool {
        auto s = std::make_unique<MultiChunkSlot>();
        s->chunk_index = idx; s->fd = fd;
        s->req_start = s->cur_offset = s->buf_start_offset = meta.chunks[idx].next_offset();
        s->req_end = meta.chunks[idx].end;
        s->write_buf_cap = cur_plan.write_buf_bytes;
        s->write_buf.reserve(cur_plan.write_buf_bytes);
        s->range_str = std::to_string(s->req_start) + "-" + std::to_string(s->req_end);
        s->tracker = &tracker;
        CurlHandle * e = curl.easy_init();
        if (!e) return false;
        s->easy = e;
        apply_common_curl_opts(curl, e, active_url, options.user_agent, static_cast<long>(cur_plan.socket_buf_bytes));
        curl.easy_setopt(e, DL_CURLOPT_RANGE, s->range_str.c_str());
        curl.easy_setopt(e, DL_CURLOPT_FAILONERROR, 1L);
        curl.easy_setopt(e, DL_CURLOPT_PIPEWAIT, 0L);
        curl.easy_setopt(e, DL_CURLOPT_NOPROGRESS, 1L);
        curl.easy_setopt(e, DL_CURLOPT_HEADERFUNCTION, &curl_multi_header_cb);
        curl.easy_setopt(e, DL_CURLOPT_HEADERDATA, s.get());
        curl.easy_setopt(e, DL_CURLOPT_WRITEFUNCTION, &curl_multi_write_cb);
        curl.easy_setopt(e, DL_CURLOPT_WRITEDATA, s.get());
        curl.easy_setopt(e, DL_CURLOPT_PRIVATE, s.get());
        if (curl.multi_add_handle(multi, e) != 0) { curl.easy_cleanup(e); return false; }
        meta.chunks[idx].in_flight = true;
        active_slots.push_back(std::move(s));
        max_seen = std::max<std::uint32_t>(max_seen, static_cast<std::uint32_t>(active_slots.size()));
        return true;
    };

    for (;;) {
        if (tracker.cancelled()) { fatal_status = HttpDownloadStatus::Cancelled; break; }
        const auto now = std::chrono::steady_clock::now();
        retry_wait.erase(std::remove_if(retry_wait.begin(), retry_wait.end(), [&](const auto & p) { return p.second <= now; }), retry_wait.end());

        const auto dyn = plan_download_profile(probe.total_bytes, active_download_count(), options);
        const std::uint32_t target = std::max<std::uint32_t>(1u, std::min(dyn.connections, throttle_cap));
        while (active_slots.size() < target) {
            std::size_t next = meta.chunks.size();
            for (std::size_t i = 0; i < meta.chunks.size(); ++i) {
                if (!meta.chunks[i].finished() && !meta.chunks[i].in_flight && !is_waiting(i)) { next = i; break; }
            }
            if (next == meta.chunks.size()) break;
            if (!launch_chunk(next, dyn)) { fatal_status = HttpDownloadStatus::Network; fatal_msg = "failed to schedule chunk"; break; }
        }
        if (fatal_status != HttpDownloadStatus::Ok) break;
        if (active_slots.empty()) {
            if (retry_wait.empty()) break;
            if (!sleep_cancellable_ms(40, cancel_flag)) { fatal_status = HttpDownloadStatus::Cancelled; break; }
            continue;
        }

        int running = 0;
        if (curl.multi_perform(multi, &running) != 0) { fatal_status = HttpDownloadStatus::Network; fatal_msg = "curl_multi_perform failed"; break; }

        int msgs_left = 0;
        while (CurlMsgAbi * msg = curl.multi_info_read(multi, &msgs_left)) {
            if (msg->msg != DL_CURLMSG_DONE) continue;
            CurlHandle * done_e = msg->easy_handle;
            const int easy_rc = msg->data.result;
            long code = 0;
            curl.easy_getinfo(done_e, DL_CURLINFO_RESPONSE_CODE, &code);
            auto it = std::find_if(active_slots.begin(), active_slots.end(), [&](const auto & p) { return p->easy == done_e; });
            curl.multi_remove_handle(multi, done_e);
            curl.easy_cleanup(done_e);
            if (it == active_slots.end()) continue;

            std::unique_ptr<MultiChunkSlot> s = std::move(*it);
            active_slots.erase(it);
            if (!s->io_error) s->flush();
            auto & chunk = meta.chunks[s->chunk_index];
            chunk.done += (s->buf_start_offset - s->req_start);
            chunk.in_flight = false;

            if (s->got_200) { need_fallback = true; break; }
            if (s->io_error) { fatal_status = HttpDownloadStatus::Io; fatal_msg = "disk write failed"; break; }
            if (s->cancelled || tracker.cancelled()) { fatal_status = HttpDownloadStatus::Cancelled; break; }
            if (chunk.finished()) { save_segment_meta(part_path, meta); last_meta_save = std::chrono::steady_clock::now(); continue; }

            if (code == 429 || code == 503) throttle_cap = std::max<std::uint32_t>(1u, throttle_cap / 2);
            bool refreshed = false;
            if ((code == 403 || code == 404 || code == 410) && !reprobed && active_url != original_url) {
                reprobed = true;
                ProbeInfo rp = probe_url_curl(curl, original_url, options.user_agent, cancel_flag);
                if (rp.reachable && !rp.effective_url.empty()) { active_url = rp.effective_url; refreshed = true; }
            }
            if ((is_retryable_curl(easy_rc, code) || (easy_rc == 0 && code == 206) || refreshed) && chunk.retries < options.max_retries) {
                ++chunk.retries;
                retry_wait.push_back({s->chunk_index, std::chrono::steady_clock::now() + std::chrono::milliseconds(400 * (1 << (chunk.retries - 1)))});
                save_segment_meta(part_path, meta);
                last_meta_save = std::chrono::steady_clock::now();
            } else {
                fatal_status = HttpDownloadStatus::Network;
                fatal_msg = "chunk download failed";
                if (curl.easy_strerror && easy_rc != 0) { fatal_msg += ": "; fatal_msg += curl.easy_strerror(easy_rc); }
                if (code > 0) fatal_msg += " (HTTP " + std::to_string(code) + ")";
                break;
            }
        }
        if (need_fallback || fatal_status != HttpDownloadStatus::Ok) break;

        if ((std::chrono::steady_clock::now() - last_meta_save) >= std::chrono::seconds(3)) {
            SegmentMeta snap = meta;
            for (const auto & s : active_slots)
                snap.chunks[s->chunk_index].done = std::min(snap.chunks[s->chunk_index].length(), meta.chunks[s->chunk_index].done + (s->buf_start_offset - s->req_start));
            save_segment_meta(part_path, snap);
            last_meta_save = std::chrono::steady_clock::now();
        }
        if (running > 0) {
            int nfds = 0;
            if (curl.multi_poll) curl.multi_poll(multi, nullptr, 0, 50, &nfds);
            else if (curl.multi_wait) { curl.multi_wait(multi, nullptr, 0, 50, &nfds); if (nfds == 0) std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
        }
    }

    for (auto & s : active_slots) {
        if (!s->io_error && !need_fallback) { s->flush(); meta.chunks[s->chunk_index].done += (s->buf_start_offset - s->req_start); }
        meta.chunks[s->chunk_index].in_flight = false;
        curl.multi_remove_handle(multi, s->easy);
        curl.easy_cleanup(s->easy);
    }
    curl.multi_cleanup(multi);
    ::close(fd);

    return finalize_parallel_session(
        part_path, meta, probe.total_bytes, max_seen, resumed,
        need_fallback, tracker.cancelled(), fatal_status, fatal_msg, tracker, out_fallback_single);
}

#endif  // _WIN32
#endif  // !AVF_USE_NSURLSESSION

}  // namespace

std::uint32_t active_download_count() noexcept { return g_active_downloads.load(std::memory_order_acquire); }

void remove_download_metadata(const std::filesystem::path & part_path) {
    std::error_code ec;
    const auto mp = meta_path_for(part_path);
    std::filesystem::remove(mp, ec);
    std::filesystem::remove(std::filesystem::path(mp.string() + ".tmp"), ec);
}

bool atomic_replace_file(const std::filesystem::path & src, const std::filesystem::path & dst, std::error_code & ec) {
    ec.clear();
    std::filesystem::rename(src, dst, ec);
    if (!ec) return true;
    std::error_code rm_ec;
    std::filesystem::remove(dst, rm_ec);
    ec.clear();
    std::filesystem::rename(src, dst, ec);
    return !ec;
}

HardwareDownloadPlan plan_download_profile(
    std::uint64_t total_bytes, std::uint32_t active_downloads, const HttpDownloadOptions & options
) {
    const SystemHardware hw = detect_system_hardware();
    const std::uint32_t active = std::max<std::uint32_t>(1u, active_downloads);
    HardwareDownloadPlan p;
    p.cpu_cores = hw.cpu_cores;
    p.total_ram_mb = hw.total_ram_mb;
    p.is_mobile = hw.is_mobile;
    p.active_downloads = active;

    std::uint32_t max_per_file = 6u;
    if (hw.is_mobile) { p.total_connection_budget = 4u; max_per_file = 4u; }
    else if (hw.cpu_cores >= 8u && hw.total_ram_mb >= 8192ULL) { p.total_connection_budget = 12u; max_per_file = 8u; }
    else { p.total_connection_budget = 8u; max_per_file = 6u; }
    if (options.max_connections > 0) {
        max_per_file = std::clamp<std::uint32_t>(options.max_connections, 1u, 16u);
        p.total_connection_budget = std::max(p.total_connection_budget, max_per_file);
    }

    const bool constrained = hw.is_mobile || active >= 3u;
#if defined(_WIN32)
    p.socket_buf_bytes = constrained ? (128u << 10) : (256u << 10);
#else
    p.socket_buf_bytes = constrained ? (128u << 10) : (512u << 10);
#endif
    p.write_buf_bytes = constrained ? (128u << 10) : (256u << 10);
    p.min_parallel_bytes = options.min_parallel_bytes > 0 ? options.min_parallel_bytes : (8ULL << 20);
    const std::uint64_t min_chunk = options.min_chunk_bytes > 0 ? options.min_chunk_bytes : (4ULL << 20);

    std::uint32_t conns = std::min(std::max<std::uint32_t>(1u, p.total_connection_budget / active), max_per_file);
    if (total_bytes == 0 || total_bytes < p.min_parallel_bytes) {
        conns = 1u;
        p.chunk_bytes = min_chunk;
    } else {
        conns = static_cast<std::uint32_t>(std::min<std::uint64_t>(conns, std::max<std::uint64_t>(1ULL, total_bytes / min_chunk)));
        const std::uint64_t target_chunks = std::clamp<std::uint64_t>(static_cast<std::uint64_t>(conns) * 4ULL, 1ULL, 64ULL);
        const std::uint64_t max_chunk = hw.is_mobile ? (16ULL << 20) : (32ULL << 20);
        p.chunk_bytes = std::clamp<std::uint64_t>(total_bytes / target_chunks, min_chunk, std::max(min_chunk, max_chunk));
    }
    p.connections = std::max<std::uint32_t>(1u, conns);
    return p;
}

HttpDownloadResult http_download_file(
    const std::string & url, const std::filesystem::path & part_path, const HttpDownloadOptions & options,
    const std::atomic<bool> * cancel_flag, const HttpProgressFn & on_progress
) {
    if (url.empty()) return {HttpDownloadStatus::InvalidArg, "download URL must not be empty", 0, 0, 1, false, false};
    if (is_cancelled(cancel_flag)) return {HttpDownloadStatus::Cancelled, "download cancelled", 0, 0, 1, false, false};
    ActiveDownloadGuard active_guard;
#if defined(__APPLE__) && defined(AVF_USE_NSURLSESSION)
    return http_download_file_apple(url, part_path, options, cancel_flag, on_progress);
#else
    std::error_code ec;
    if (part_path.has_parent_path()) {
        std::filesystem::create_directories(part_path.parent_path(), ec);
        if (ec) return {HttpDownloadStatus::Io, "failed to create download dir: " + ec.message(), 0, 0, 1, false, false};
    }

    auto single_resume = [&](std::uint64_t probed_total, const std::string & probed_etag) -> std::uint64_t {
        if (!std::filesystem::is_regular_file(part_path, ec)) return 0;
        const std::uint64_t sz = static_cast<std::uint64_t>(std::filesystem::file_size(part_path, ec));
        if (sz == 0) return 0;
        SegmentMeta sm;
        if (load_segment_meta(part_path, sm)) {
            if (sm.chunks.size() != 1 || (probed_total > 0 && sm.total_bytes != probed_total) ||
                (!probed_etag.empty() && !sm.etag.empty() && sm.etag != probed_etag)) {
                remove_download_metadata(part_path);
                return 0;
            }
            return std::min(sz, sm.chunks[0].done);
        }
        return (probed_total == 0 || sz <= probed_total) ? sz : 0;
    };

    bool probe_cancelled = false;
#  if defined(_WIN32)
    const auto guess = plan_download_profile(options.expected_size_bytes, active_guard.snapshot, options);
    WinHttpHandle hSession(open_winhttp_session(options.user_agent, guess.total_connection_budget));
    if (!hSession) return {HttpDownloadStatus::Network, "WinHttpOpen failed", 0, 0, 1, false, false};

    const ProbeInfo probe = retry_probe([&]() { return probe_url_win(hSession, url); }, options.max_retries, cancel_flag, probe_cancelled);
    if (probe_cancelled) return {HttpDownloadStatus::Cancelled, "download cancelled", 0, 0, 1, false, false};

    const std::uint64_t total_size = probe.total_bytes > 0 ? probe.total_bytes : options.expected_size_bytes;
    const auto plan = plan_download_profile(total_size, active_download_count(), options);
    bool fallback = false;
    if (probe.reachable && probe.supports_range && probe.total_bytes >= plan.min_parallel_bytes && plan.connections >= 2u) {
        auto res = download_parallel_win(hSession, url, probe, part_path, options, plan, cancel_flag, on_progress, fallback);
        if (!fallback) return res;
    }
    const std::uint64_t resume_off = fallback ? 0ULL : single_resume(probe.total_bytes, probe.etag);
    const std::string & target = (probe.reachable && !probe.effective_url.empty()) ? probe.effective_url : url;
    return download_single_stream_win(hSession, target, part_path, resume_off,
                                      total_size, probe.etag, plan, options.max_retries, cancel_flag, on_progress);
#  else
    const CurlApi & curl = load_curl();
    if (!curl.loaded_easy()) return {HttpDownloadStatus::Unsupported, "system libcurl is not available", 0, 0, 1, false, false};

    const ProbeInfo probe = retry_probe([&]() { return probe_url_curl(curl, url, options.user_agent, cancel_flag); },
                                        options.max_retries, cancel_flag, probe_cancelled);
    if (probe_cancelled) return {HttpDownloadStatus::Cancelled, "download cancelled", 0, 0, 1, false, false};

    const std::uint64_t total_size = probe.total_bytes > 0 ? probe.total_bytes : options.expected_size_bytes;
    const auto plan = plan_download_profile(total_size, active_download_count(), options);
    bool fallback = false;
    if (curl.loaded_multi() && probe.reachable && probe.supports_range &&
        probe.total_bytes >= plan.min_parallel_bytes && plan.connections >= 2u) {
        auto res = download_parallel_curl(curl, url, probe, part_path, options, plan, cancel_flag, on_progress, fallback);
        if (!fallback) return res;
    }
    const std::uint64_t resume_off = fallback ? 0ULL : single_resume(probe.total_bytes, probe.etag);
    const std::string & target = (probe.reachable && !probe.effective_url.empty()) ? probe.effective_url : url;
    return download_single_stream_curl(curl, target, part_path, resume_off,
                                       total_size, probe.etag, options, plan, cancel_flag, on_progress);
#  endif
#endif
}

}  // namespace assistvoxflow::core::detail
