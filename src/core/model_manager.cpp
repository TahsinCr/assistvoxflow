#include "core/model_manager.hpp"
#include "core/http_downloader.hpp"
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
#else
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
ModelManagerError map_download_status(detail::HttpDownloadStatus s) noexcept {
    switch (s) {
        case detail::HttpDownloadStatus::Ok: return ModelManagerError::Ok;
        case detail::HttpDownloadStatus::InvalidArg: return ModelManagerError::InvalidArg;
        case detail::HttpDownloadStatus::Io: return ModelManagerError::Io;
        case detail::HttpDownloadStatus::Network: return ModelManagerError::Network;
        case detail::HttpDownloadStatus::Cancelled: return ModelManagerError::Cancelled;
        case detail::HttpDownloadStatus::Unsupported: return ModelManagerError::Unsupported;
    }
    return ModelManagerError::Network;
}

ModelManagerResult http_download_to_file(
    const std::string & url,
    const std::filesystem::path & part_path,
    const std::atomic<bool> * cancel_flag,
    const DownloadProgressFn & on_progress
) {
    detail::HttpDownloadOptions opts;
    opts.user_agent = "AssistVoxFlow/1.5";
    const auto res = detail::http_download_file(url, part_path, opts, cancel_flag, on_progress);
    if (!res.ok()) {
        return {map_download_status(res.status), res.message, {}};
    }
    return {ModelManagerError::Ok, "", part_path};
}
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
    auto dl = http_download_to_file(entry->url, part_path, cancel_flag, on_progress);
    if (!dl.ok()) return dl;
    if (!entry->sha256.empty() && !verify_file_sha256(part_path, entry->sha256)) {
        std::filesystem::remove(part_path, ec);
        detail::remove_download_metadata(part_path);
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
    detail::remove_download_metadata(part_path);
    if (!removed) return {ModelManagerError::NotFound, "cached model not found", {}};
    return {ModelManagerError::Ok, "", dest};
}

}  // namespace assistvoxflow::core
