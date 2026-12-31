#include "core/model_manager.hpp"
#include "core/mini_json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>
#include <vector>

#if defined(AVF_CATALOG_EMBED_HEADER)
#include AVF_CATALOG_EMBED_HEADER
#endif

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  ifdef AVF_ENABLE_MODEL_DOWNLOAD
#    include <winhttp.h>
#  endif
#else
#  include <dlfcn.h>
#  include <fcntl.h>
#  include <sys/file.h>
#  include <unistd.h>
#endif

namespace assistvoxflow::core {

namespace {

std::string to_lower(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

std::string trim(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

bool valid_sha256_hex(std::string_view s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

class Sha256 {
public:
    Sha256() {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    }

    void update(const std::uint8_t * data, std::size_t len) {
        total_bytes_ += len;
        while (len > 0) {
            const std::size_t take = std::min<std::size_t>(64 - buf_len_, len);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            data += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
    }

    std::string final_hex() {
        const std::uint64_t total_bits = total_bytes_ * 8ULL;
        const std::uint8_t pad = 0x80;
        update(&pad, 1);
        const std::uint8_t zero = 0;
        while (buf_len_ != 56) update(&zero, 1);
        std::uint8_t len_be[8]{};
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<std::uint8_t>((total_bits >> (56 - i * 8)) & 0xffu);
        }
        std::memcpy(buf_.data() + 56, len_be, 8);
        compress(buf_.data());
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (std::uint32_t w : h_) oss << std::setw(8) << w;
        return oss.str();
    }

private:
    static constexpr std::array<std::uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    static inline std::uint32_t rotr(std::uint32_t x, std::uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const std::uint8_t * block) {
        std::uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
                   (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
                   (static_cast<std::uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        std::uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    std::array<std::uint32_t, 8> h_{};
    std::array<std::uint8_t, 64> buf_{};
    std::size_t buf_len_ = 0;
    std::uint64_t total_bytes_ = 0;
};

class FileLock {
public:
    explicit FileLock(const std::filesystem::path & lock_path) {
        std::error_code ec;
        if (lock_path.has_parent_path()) std::filesystem::create_directories(lock_path.parent_path(), ec);
#if defined(_WIN32)
        h_ = CreateFileW(lock_path.wstring().c_str(), GENERIC_READ | GENERIC_WRITE,
                         FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_ != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            locked_ = (LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov) != 0);
        }
#else
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd_ >= 0 && ::flock(fd_, LOCK_EX) == 0) locked_ = true;
#endif
    }
    ~FileLock() {
#if defined(_WIN32)
        if (h_ != INVALID_HANDLE_VALUE) {
            if (locked_) { OVERLAPPED ov{}; UnlockFileEx(h_, 0, 1, 0, &ov); }
            CloseHandle(h_);
        }
#else
        if (fd_ >= 0) {
            if (locked_) ::flock(fd_, LOCK_UN);
            ::close(fd_);
        }
#endif
    }
    FileLock(const FileLock &) = delete;
    FileLock & operator=(const FileLock &) = delete;
private:
#if defined(_WIN32)
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    bool locked_ = false;
};

std::string json_str(const JsonValue & obj, const char * key, const std::string & def = {}) {
    if (!obj.is_object() || !obj.contains(key)) return def;
    const auto & v = obj.at(key);
    return v.is_string() ? v.as_string() : def;
}

std::uint32_t json_u32(const JsonValue & obj, const char * key, std::uint32_t def = 0) {
    if (!obj.is_object() || !obj.contains(key)) return def;
    const auto & v = obj.at(key);
    if (v.is_number()) return static_cast<std::uint32_t>(v.as_u64());
    return def;
}

std::string safe_segment(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.') {
            out.push_back(static_cast<char>(std::tolower(c)));
        } else {
            out.push_back('_');
        }
    }
    while (!out.empty() && (out.front() == '.' || out.front() == '_')) out.erase(out.begin());
    while (!out.empty() && out.back() == '.') out.pop_back();
    return out.empty() ? std::string("model") : out;
}

std::filesystem::path safe_model_dest(const std::filesystem::path & root, const CatalogEntry & entry) {
    return root / safe_segment(entry.kind) / safe_segment(entry.name) /
           std::filesystem::path(entry.filename).filename();
}

std::filesystem::path verified_sidecar_path(const std::filesystem::path & file_path) {
    return std::filesystem::path(file_path.string() + ".verified");
}

struct FileStatStamp {
    std::uint64_t size = 0;
    std::int64_t mtime_ns = 0;
};

bool stat_file_stamp(const std::filesystem::path & path, FileStatStamp & out) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec) return false;
    const auto mt = std::filesystem::last_write_time(path, ec);
    if (ec) return false;
    out.size = static_cast<std::uint64_t>(sz);
    out.mtime_ns = static_cast<std::int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(mt.time_since_epoch()).count());
    return true;
}

bool verified_sidecar_matches(const std::filesystem::path & path, std::string_view expected_sha256) {
    FileStatStamp st;
    if (!stat_file_stamp(path, st)) return false;
    std::ifstream ifs(verified_sidecar_path(path), std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    try {
        const JsonValue j = JsonValue::parse(oss.str());
        if (!j.is_object()) return false;
        if (j.at("size").as_u64() != st.size) return false;
        if (static_cast<std::int64_t>(j.at("mtime_ns").as_i64()) != st.mtime_ns) return false;
        const std::string recorded = to_lower(json_str(j, "sha256"));
        return !recorded.empty() && recorded == to_lower(expected_sha256);
    } catch (...) {
        return false;
    }
}

void write_verified_sidecar(const std::filesystem::path & path, std::string_view sha256_hex) {
    FileStatStamp st;
    if (!stat_file_stamp(path, st)) return;
    const auto sidecar = verified_sidecar_path(path);
    const auto tmp = std::filesystem::path(sidecar.string() + ".tmp");
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return;
        ofs << "{\"size\":" << st.size
            << ",\"mtime_ns\":" << st.mtime_ns
            << ",\"sha256\":\"" << to_lower(sha256_hex) << "\"}";
        ofs.flush();
        if (!ofs) return;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, sidecar, ec);
    if (ec) {
        std::filesystem::remove(sidecar, ec);
        ec.clear();
        std::filesystem::rename(tmp, sidecar, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }
}

void remove_verified_sidecar(const std::filesystem::path & path) {
    std::error_code ec;
    std::filesystem::remove(verified_sidecar_path(path), ec);
}

#ifdef AVF_ENABLE_MODEL_DOWNLOAD
#if defined(_WIN32)
ModelManagerResult http_download_once(
    const std::string & url,
    const std::filesystem::path & part_path,
    std::uint64_t resume_from,
    const std::atomic<bool> * cancel_flag,
    const DownloadProgressFn & on_progress,
    bool & out_retryable
) {
    out_retryable = false;
    int wlen = MultiByteToWideChar(CP_UTF8, 0, url.c_str(), static_cast<int>(url.size()), nullptr, 0);
    if (wlen <= 0) return {ModelManagerError::InvalidArg, "invalid URL", {}};
    std::wstring wurl(static_cast<std::size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, url.c_str(), static_cast<int>(url.size()), wurl.data(), wlen);

    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwHostNameLength = static_cast<DWORD>(-1);
    uc.dwUrlPathLength = static_cast<DWORD>(-1);
    uc.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        return {ModelManagerError::InvalidArg, "invalid URL", {}};
    }
    std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring path(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength > 0) path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);

    HINTERNET hSession = WinHttpOpen(L"AssistVoxFlow/1.5", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) { out_retryable = true; return {ModelManagerError::Network, "WinHttpOpen failed", {}}; }
    WinHttpSetTimeouts(hSession, 15000, 30000, 30000, 60000);
    DWORD redirect_policy = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(hSession, WINHTTP_OPTION_REDIRECT_POLICY, &redirect_policy, sizeof(redirect_policy));
    HINTERNET hConnect = WinHttpConnect(hSession, host.c_str(), uc.nPort, 0);
    if (!hConnect) { WinHttpCloseHandle(hSession); out_retryable = true; return {ModelManagerError::Network, "WinHttpConnect failed", {}}; }
    HINTERNET hRequest = WinHttpOpenRequest(hConnect, L"GET", path.c_str(), nullptr,
                                            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                                            uc.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        out_retryable = true;
        return {ModelManagerError::Network, "WinHttpOpenRequest failed", {}};
    }
    std::wstring headers;
    if (resume_from > 0) headers = L"Range: bytes=" + std::to_wstring(resume_from) + L"-\r\n";
    const BOOL ok = WinHttpSendRequest(
        hRequest, headers.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : headers.c_str(),
        headers.empty() ? 0 : static_cast<DWORD>(headers.size()),
        WINHTTP_NO_REQUEST_DATA, 0, 0, 0) && WinHttpReceiveResponse(hRequest, nullptr);
    if (!ok) {
        WinHttpCloseHandle(hRequest); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        out_retryable = true;
        return {ModelManagerError::Network, "WinHTTP request failed", {}};
    }
    DWORD status_code = 0, sc_sz = sizeof(status_code);
    WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &sc_sz, WINHTTP_NO_HEADER_INDEX);
    if (status_code == 416 && resume_from > 0) {
        WinHttpCloseHandle(hRequest); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        return {ModelManagerError::Ok, "", part_path};
    }
    if (status_code < 200 || status_code >= 300) {
        WinHttpCloseHandle(hRequest); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        out_retryable = (status_code == 429 || status_code >= 500);
        return {ModelManagerError::Network, "HTTP status " + std::to_string(status_code), {}};
    }
    const bool appending = (resume_from > 0 && status_code == 206);
    std::uint64_t content_len = 0;
    wchar_t cl_buf[64]{}; DWORD cl_sz = sizeof(cl_buf);
    if (WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_CONTENT_LENGTH,
                            WINHTTP_HEADER_NAME_BY_INDEX, cl_buf, &cl_sz, WINHTTP_NO_HEADER_INDEX)) {
        content_len = std::wcstoull(cl_buf, nullptr, 10);
    }
    const std::uint64_t total = appending ? (resume_from + content_len) : content_len;
    std::uint64_t downloaded = appending ? resume_from : 0;
    std::vector<char> file_buf(1024 * 1024);
    std::ofstream ofs;
    ofs.rdbuf()->pubsetbuf(file_buf.data(), static_cast<std::streamsize>(file_buf.size()));
    ofs.open(part_path, std::ios::binary | (appending ? std::ios::app : std::ios::trunc));
    if (!ofs) {
        WinHttpCloseHandle(hRequest); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        return {ModelManagerError::Io, "failed to open temp file", {}};
    }
    std::vector<char> buf(256 * 1024);
    auto last_tp = std::chrono::steady_clock::now();
    std::uint64_t last_dl = downloaded;
    for (;;) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            WinHttpCloseHandle(hRequest); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
            return {ModelManagerError::Cancelled, "download cancelled", {}};
        }
        DWORD read_b = 0;
        if (!WinHttpReadData(hRequest, buf.data(), static_cast<DWORD>(buf.size()), &read_b)) {
            WinHttpCloseHandle(hRequest); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
            out_retryable = true;
            return {ModelManagerError::Network, "WinHttpReadData failed", {}};
        }
        if (read_b == 0) break;
        ofs.write(buf.data(), static_cast<std::streamsize>(read_b));
        if (!ofs) {
            WinHttpCloseHandle(hRequest); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
            return {ModelManagerError::Io, "disk write failed", {}};
        }
        downloaded += read_b;
        if (on_progress) {
            const auto now = std::chrono::steady_clock::now();
            const bool done = (total > 0 && downloaded >= total);
            if (done || (now - last_tp) >= std::chrono::milliseconds(100) || downloaded >= last_dl + 512ULL * 1024ULL) {
                last_tp = now;
                last_dl = downloaded;
                if (!on_progress(downloaded, total)) {
                    WinHttpCloseHandle(hRequest); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
                    return {ModelManagerError::Cancelled, "download cancelled by progress callback", {}};
                }
            }
        }
    }
    ofs.flush();
    if (!ofs) {
        WinHttpCloseHandle(hRequest); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        return {ModelManagerError::Io, "disk flush failed", {}};
    }
    ofs.close();
    WinHttpCloseHandle(hRequest); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
    return {ModelManagerError::Ok, "", part_path};
}
ModelManagerResult http_download_to_file(
    const std::string & url,
    const std::filesystem::path & part_path,
    std::uint64_t resume_from,
    const std::atomic<bool> * cancel_flag,
    const DownloadProgressFn & on_progress
) {
    constexpr int kMaxAttempts = 3;
    std::uint64_t offset = resume_from;
    for (int attempt = 1; attempt <= kMaxAttempts; ++attempt) {
        bool retryable = false;
        auto res = http_download_once(url, part_path, offset, cancel_flag, on_progress, retryable);
        if (res.ok() || res.error == ModelManagerError::Cancelled || !retryable || attempt == kMaxAttempts) {
            return res;
        }
        std::error_code ec;
        if (std::filesystem::is_regular_file(part_path, ec)) {
            offset = static_cast<std::uint64_t>(std::filesystem::file_size(part_path, ec));
        }
        const int sleep_ms = 500 * (1 << (attempt - 1));
        for (int i = 0; i < sleep_ms; i += 50) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                return {ModelManagerError::Cancelled, "download cancelled", {}};
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    return {ModelManagerError::Network, "download failed after retries", {}};
}
#else
using CurlHandle = void;
struct CurlApi {
    void * so = nullptr;
    CurlHandle * (*easy_init)() = nullptr;
    int (*easy_setopt)(CurlHandle *, int, ...) = nullptr;
    int (*easy_perform)(CurlHandle *) = nullptr;
    int (*easy_getinfo)(CurlHandle *, int, ...) = nullptr;
    void (*easy_cleanup)(CurlHandle *) = nullptr;
    const char * (*easy_strerror)(int) = nullptr;
    bool loaded() const noexcept { return easy_init && easy_setopt && easy_perform && easy_getinfo && easy_cleanup; }
};
const CurlApi & load_curl() {
    static CurlApi api = []() {
        CurlApi a;
#if defined(__APPLE__)
        const char * cands[] = {"/usr/lib/libcurl.dylib", "libcurl.4.dylib", "libcurl.dylib"};
#else
        const char * cands[] = {"libcurl.so.4", "libcurl-gnutls.so.4", "libcurl.so"};
#endif
        for (const char * n : cands) { a.so = ::dlopen(n, RTLD_LAZY | RTLD_LOCAL); if (a.so) break; }
        if (!a.so) return a;
        a.easy_init = reinterpret_cast<decltype(a.easy_init)>(::dlsym(a.so, "curl_easy_init"));
        a.easy_setopt = reinterpret_cast<decltype(a.easy_setopt)>(::dlsym(a.so, "curl_easy_setopt"));
        a.easy_perform = reinterpret_cast<decltype(a.easy_perform)>(::dlsym(a.so, "curl_easy_perform"));
        a.easy_getinfo = reinterpret_cast<decltype(a.easy_getinfo)>(::dlsym(a.so, "curl_easy_getinfo"));
        a.easy_cleanup = reinterpret_cast<decltype(a.easy_cleanup)>(::dlsym(a.so, "curl_easy_cleanup"));
        a.easy_strerror = reinterpret_cast<decltype(a.easy_strerror)>(::dlsym(a.so, "curl_easy_strerror"));
        return a;
    }();
    return api;
}
struct CurlState {
    std::filesystem::path part_path;
    std::ofstream * ofs = nullptr;
    std::uint64_t resume = 0;
    const std::atomic<bool> * cancel = nullptr;
    const DownloadProgressFn * prog = nullptr;
    bool opened = false;
    bool cancelled = false;
    bool io_err = false;
    bool saw_200_reset = false;
    std::uint64_t last = 0;
    std::chrono::steady_clock::time_point last_tp{};
};
size_t curl_header(char * p, size_t sz, size_t nm, void * ud) {
    auto * s = static_cast<CurlState *>(ud);
    const size_t n = sz * nm;
    const std::string_view line(p, n);
    if (line.rfind("HTTP/", 0) == 0) {
        const size_t sp = line.find(' ');
        if (sp != std::string_view::npos) {
            const long st = std::strtol(line.data() + sp + 1, nullptr, 10);
            if (st == 200 && s->resume > 0) s->saw_200_reset = true;
            else if (st == 206) s->saw_200_reset = false;
        }
    }
    return n;
}
size_t curl_write(char * p, size_t sz, size_t nm, void * ud) {
    auto * s = static_cast<CurlState *>(ud);
    if (s->cancel && s->cancel->load(std::memory_order_relaxed)) { s->cancelled = true; return 0; }
    if (!s->opened) {
        const bool trunc = (s->resume == 0) || s->saw_200_reset;
        if (trunc) s->resume = 0;
        s->ofs->open(s->part_path, std::ios::binary | (trunc ? std::ios::trunc : std::ios::app));
        if (!(*s->ofs)) { s->io_err = true; return 0; }
        s->opened = true;
    }
    const size_t n = sz * nm;
    s->ofs->write(p, static_cast<std::streamsize>(n));
    if (!(*s->ofs)) { s->io_err = true; return 0; }
    return n;
}
int curl_xfer(void * ud, long long dlt, long long dln, long long, long long) {
    auto * s = static_cast<CurlState *>(ud);
    if (s->cancel && s->cancel->load(std::memory_order_relaxed)) { s->cancelled = true; return 1; }
    if (s->prog && *s->prog && s->opened) {
        const std::uint64_t cur = s->resume + (dln > 0 ? static_cast<std::uint64_t>(dln) : 0);
        const std::uint64_t tot = (dlt > 0) ? (s->resume + static_cast<std::uint64_t>(dlt)) : 0;
        const auto now = std::chrono::steady_clock::now();
        const bool done = (tot > 0 && cur >= tot);
        if (done || (cur != s->last && ((now - s->last_tp) >= std::chrono::milliseconds(100) || cur >= s->last + 512ULL * 1024ULL))) {
            s->last = cur;
            s->last_tp = now;
            if (!(*s->prog)(cur, tot)) { s->cancelled = true; return 1; }
        }
    }
    return 0;
}
ModelManagerResult http_download_once(
    const CurlApi & curl,
    const std::string & url,
    const std::filesystem::path & part_path,
    std::uint64_t resume_from,
    const std::atomic<bool> * cancel_flag,
    const DownloadProgressFn & on_progress,
    bool & out_retryable
) {
    out_retryable = false;
    std::vector<char> file_buf(1024 * 1024);
    std::ofstream ofs;
    ofs.rdbuf()->pubsetbuf(file_buf.data(), static_cast<std::streamsize>(file_buf.size()));
    CurlHandle * h = curl.easy_init();
    if (!h) { out_retryable = true; return {ModelManagerError::Network, "curl_easy_init failed", {}}; }
    CurlState st;
    st.part_path = part_path;
    st.ofs = &ofs;
    st.resume = resume_from;
    st.cancel = cancel_flag;
    st.prog = on_progress ? &on_progress : nullptr;
    st.last_tp = std::chrono::steady_clock::now();
    curl.easy_setopt(h, 10002, url.c_str());          // CURLOPT_URL
    curl.easy_setopt(h, 10018, "AssistVoxFlow/1.5");  // CURLOPT_USERAGENT
    curl.easy_setopt(h, 52, 1L);                      // CURLOPT_FOLLOWLOCATION
    curl.easy_setopt(h, 45, 1L);                      // CURLOPT_FAILONERROR
    curl.easy_setopt(h, 99, 1L);                      // CURLOPT_NOSIGNAL
    curl.easy_setopt(h, 213, 1L);                     // CURLOPT_TCP_KEEPALIVE
    curl.easy_setopt(h, 98, 512L * 1024L);            // CURLOPT_BUFFERSIZE
    curl.easy_setopt(h, 78, 20L);                     // CURLOPT_CONNECTTIMEOUT
    curl.easy_setopt(h, 19, 1024L);                   // CURLOPT_LOW_SPEED_LIMIT
    curl.easy_setopt(h, 20, 30L);                     // CURLOPT_LOW_SPEED_TIME
    curl.easy_setopt(h, 20079, &curl_header);         // CURLOPT_HEADERFUNCTION
    curl.easy_setopt(h, 10029, &st);                  // CURLOPT_HEADERDATA
    curl.easy_setopt(h, 20011, &curl_write);          // CURLOPT_WRITEFUNCTION
    curl.easy_setopt(h, 10001, &st);                  // CURLOPT_WRITEDATA
    curl.easy_setopt(h, 43, 0L);                      // CURLOPT_NOPROGRESS
    curl.easy_setopt(h, 20219, &curl_xfer);           // CURLOPT_XFERINFOFUNCTION
    curl.easy_setopt(h, 10057, &st);                  // CURLOPT_XFERINFODATA
    if (resume_from > 0) curl.easy_setopt(h, 30116, static_cast<long long>(resume_from));
    const int rc = curl.easy_perform(h);
    long code = 0;
    curl.easy_getinfo(h, 0x200002, &code);
    curl.easy_cleanup(h);
    if (ofs.is_open()) {
        ofs.flush();
        if (!ofs) st.io_err = true;
        ofs.close();
    }
    if (st.cancelled || rc == 42) return {ModelManagerError::Cancelled, "download cancelled", {}};
    if (st.io_err) return {ModelManagerError::Io, "disk write failed", {}};
    if ((rc == 33 || code == 416) && resume_from > 0) return {ModelManagerError::Ok, "", part_path};
    if (rc != 0) {
        out_retryable = (code == 429 || code >= 500 || rc == 7 || rc == 18 || rc == 28 || rc == 52 || rc == 56);
        std::string msg = "download failed";
        if (curl.easy_strerror) { msg += ": "; msg += curl.easy_strerror(rc); }
        if (code > 0) msg += " (HTTP " + std::to_string(code) + ")";
        return {ModelManagerError::Network, msg, {}};
    }
    return {ModelManagerError::Ok, "", part_path};
}
ModelManagerResult http_download_to_file(
    const std::string & url,
    const std::filesystem::path & part_path,
    std::uint64_t resume_from,
    const std::atomic<bool> * cancel_flag,
    const DownloadProgressFn & on_progress
) {
    const CurlApi & curl = load_curl();
    if (!curl.loaded()) return {ModelManagerError::Unsupported, "system libcurl is not available", {}};
    constexpr int kMaxAttempts = 3;
    std::uint64_t offset = resume_from;
    for (int attempt = 1; attempt <= kMaxAttempts; ++attempt) {
        bool retryable = false;
        auto res = http_download_once(curl, url, part_path, offset, cancel_flag, on_progress, retryable);
        if (res.ok() || res.error == ModelManagerError::Cancelled || !retryable || attempt == kMaxAttempts) {
            return res;
        }
        std::error_code ec;
        if (std::filesystem::is_regular_file(part_path, ec)) {
            offset = static_cast<std::uint64_t>(std::filesystem::file_size(part_path, ec));
        }
        const int sleep_ms = 500 * (1 << (attempt - 1));
        for (int i = 0; i < sleep_ms; i += 50) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                return {ModelManagerError::Cancelled, "download cancelled", {}};
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    return {ModelManagerError::Network, "download failed after retries", {}};
}
#endif
#endif

} // namespace

std::string load_catalog_json() {
    if (const char * env_path = std::getenv("ASSISTVOXFLOW_CATALOG_PATH"); env_path && env_path[0]) {
        std::ifstream ifs(env_path, std::ios::binary);
        if (ifs) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
#if defined(AVF_CATALOG_EMBED_HEADER)
    return std::string(kEmbeddedModelsCatalogJson, kEmbeddedModelsCatalogJsonSize);
#else
    return R"({"schema_version":2,"models":[]})";
#endif
}

std::filesystem::path default_cache_root() {
    if (const char * env = std::getenv("ASSISTVOXFLOW_CACHE_DIR"); env && env[0]) return std::filesystem::path(env);
    if (const char * env = std::getenv("ASSISTVOXFLOW_CACHE"); env && env[0]) return std::filesystem::path(env);
#if defined(_WIN32)
    if (const char * local = std::getenv("LOCALAPPDATA"); local && local[0])
        return std::filesystem::path(local) / "assistvoxflow";
    if (const char * home = std::getenv("USERPROFILE"); home && home[0])
        return std::filesystem::path(home) / ".cache" / "assistvoxflow";
#elif defined(__APPLE__)
    if (const char * home = std::getenv("HOME"); home && home[0])
        return std::filesystem::path(home) / "Library" / "Caches" / "assistvoxflow";
#else
    if (const char * xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0])
        return std::filesystem::path(xdg) / "assistvoxflow";
    if (const char * home = std::getenv("HOME"); home && home[0])
        return std::filesystem::path(home) / ".cache" / "assistvoxflow";
#endif
    return std::filesystem::temp_directory_path() / "assistvoxflow";
}

std::filesystem::path default_model_cache_dir() {
    return default_cache_root() / "models";
}

std::optional<CatalogEntry> find_catalog_entry(
    std::string_view kind,
    std::string_view name,
    std::string_view quant
) {
    try {
        const JsonValue payload = JsonValue::parse(load_catalog_json());
        if (!payload.is_object() || !payload.contains("models")) return std::nullopt;
        const auto & models = payload.at("models");
        if (!models.is_array()) return std::nullopt;
        const std::string k_key = to_lower(trim(kind));
        const std::string n_key = to_lower(trim(name));
        const std::string q_key = to_lower(trim(quant));
        for (const auto & item : models.as_array()) {
            if (!item.is_object()) continue;
            const std::string ik = to_lower(json_str(item, "kind"));
            const std::string in = to_lower(json_str(item, "name"));
            const std::string iq = to_lower(json_str(item, "quant"));
            if (!k_key.empty() && ik != k_key) continue;
            if (in != n_key) continue;
            if (!q_key.empty() && iq != q_key) continue;
            CatalogEntry e;
            e.kind = ik;
            e.name = json_str(item, "name");
            e.quant = json_str(item, "quant");
            e.filename = json_str(item, "filename");
            e.url = json_str(item, "url");
            e.sha256 = to_lower(json_str(item, "sha256"));
            e.min_vram_mb = json_u32(item, "min_vram_mb", 0);
            e.min_ram_mb = json_u32(item, "min_ram_mb", 512);
            e.estimated_vram_mb = json_u32(item, "estimated_vram_mb", e.min_vram_mb);
            e.estimated_ram_mb = json_u32(item, "estimated_ram_mb", e.min_ram_mb);
            if (!e.filename.empty()) return e;
        }
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

std::string compute_file_sha256(const std::filesystem::path & path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return {};
    Sha256 h;
    std::vector<std::uint8_t> buf(1024 * 1024);
    while (ifs) {
        ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const auto got = static_cast<std::size_t>(ifs.gcount());
        if (got > 0) h.update(buf.data(), got);
    }
    return h.final_hex();
}

bool verify_file_sha256(const std::filesystem::path & path, std::string_view expected_hex) {
    const std::string exp = to_lower(trim(expected_hex));
    if (!valid_sha256_hex(exp)) return false;
    const std::string actual = compute_file_sha256(path);
    return !actual.empty() && actual == exp;
}

ModelManagerResult resolve_cached_model(
    std::string_view kind,
    std::string_view name,
    std::string_view quant,
    const std::filesystem::path & cache_dir,
    bool verify
) {
    if (name.empty()) return {ModelManagerError::InvalidArg, "model name must not be empty", {}};
    const auto entry = find_catalog_entry(kind, name, quant);
    if (!entry.has_value()) return {ModelManagerError::NotFound, "model not found in catalog", {}};
    const auto root = cache_dir.empty() ? default_model_cache_dir() : cache_dir;
    const auto dest = safe_model_dest(root, *entry);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(dest, ec)) {
        return {ModelManagerError::NotFound, "model not present in local cache", {}};
    }
    if (!entry->sha256.empty()) {
        if (!verify && verified_sidecar_matches(dest, entry->sha256)) {
            return {ModelManagerError::Ok, "", dest};
        }
        if (!verify_file_sha256(dest, entry->sha256)) {
            remove_verified_sidecar(dest);
            return {ModelManagerError::Checksum, "cached model SHA-256 mismatch", {}};
        }
        write_verified_sidecar(dest, entry->sha256);
    }
    return {ModelManagerError::Ok, "", dest};
}

ModelManagerResult download_model(
    std::string_view kind,
    std::string_view name,
    std::string_view quant,
    const std::filesystem::path & cache_dir,
    const std::atomic<bool> * cancel_flag,
    const DownloadProgressFn & on_progress
) {
#ifndef AVF_ENABLE_MODEL_DOWNLOAD
    (void)kind; (void)name; (void)quant; (void)cache_dir; (void)cancel_flag; (void)on_progress;
    return {ModelManagerError::Unsupported, "built with AVF_ENABLE_MODEL_DOWNLOAD=OFF", {}};
#else
    if (name.empty()) return {ModelManagerError::InvalidArg, "model name must not be empty", {}};
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
        return {ModelManagerError::Cancelled, "download cancelled", {}};
    }
    const auto entry = find_catalog_entry(kind, name, quant);
    if (!entry.has_value()) return {ModelManagerError::NotFound, "model not found in catalog", {}};
    if (entry->url.empty()) return {ModelManagerError::InvalidArg, "catalog entry has no download URL", {}};
    if (entry->url.rfind("hf-whisper://", 0) == 0) {
        return {ModelManagerError::Unsupported, "model requires local conversion from " + entry->url, {}};
    }

    const auto root = cache_dir.empty() ? default_model_cache_dir() : cache_dir;
    const auto dest = safe_model_dest(root, *entry);
    std::error_code ec;
    std::filesystem::create_directories(dest.parent_path(), ec);
    if (ec) return {ModelManagerError::Io, "failed to create cache dir: " + ec.message(), {}};

    FileLock guard(std::filesystem::path(dest.string() + ".lock"));
    if (std::filesystem::is_regular_file(dest, ec)) {
        if (entry->sha256.empty() || verified_sidecar_matches(dest, entry->sha256)) {
            return {ModelManagerError::Ok, "", dest};
        }
        if (verify_file_sha256(dest, entry->sha256)) {
            write_verified_sidecar(dest, entry->sha256);
            return {ModelManagerError::Ok, "", dest};
        }
        remove_verified_sidecar(dest);
        std::filesystem::remove(dest, ec);
    }
    const auto part_path = std::filesystem::path(dest.string() + ".part");
    std::uint64_t resume_from = 0;
    if (std::filesystem::is_regular_file(part_path, ec)) {
        resume_from = static_cast<std::uint64_t>(std::filesystem::file_size(part_path, ec));
    }
    auto dl = http_download_to_file(entry->url, part_path, resume_from, cancel_flag, on_progress);
    if (!dl.ok()) return dl;
    if (!entry->sha256.empty() && !verify_file_sha256(part_path, entry->sha256)) {
        std::filesystem::remove(part_path, ec);
        return {ModelManagerError::Checksum, "downloaded model SHA-256 verification failed", {}};
    }
    std::filesystem::rename(part_path, dest, ec);
    if (ec) {
        std::filesystem::remove(dest, ec);
        ec.clear();
        std::filesystem::rename(part_path, dest, ec);
        if (ec) return {ModelManagerError::Io, "failed to move verified model: " + ec.message(), {}};
    }
    if (!entry->sha256.empty()) {
        write_verified_sidecar(dest, entry->sha256);
    }
    return {ModelManagerError::Ok, "", dest};
#endif
}

ModelManagerResult delete_cached_model(
    std::string_view kind,
    std::string_view name,
    std::string_view quant,
    const std::filesystem::path & cache_dir
) {
    const auto entry = find_catalog_entry(kind, name, quant);
    if (!entry.has_value()) return {ModelManagerError::NotFound, "model not found in catalog", {}};
    const auto root = cache_dir.empty() ? default_model_cache_dir() : cache_dir;
    const auto dest = safe_model_dest(root, *entry);
    std::error_code ec;
    bool removed = false;
    if (std::filesystem::exists(dest, ec)) removed |= std::filesystem::remove(dest, ec);
    remove_verified_sidecar(dest);
    const auto part_path = std::filesystem::path(dest.string() + ".part");
    if (std::filesystem::exists(part_path, ec)) removed |= std::filesystem::remove(part_path, ec);
    if (!removed) return {ModelManagerError::NotFound, "cached model not found", {}};
    return {ModelManagerError::Ok, "", dest};
}

}  // namespace assistvoxflow::core
