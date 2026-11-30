#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <string>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace assistvoxflow::core {

/**
 * Portable read-only memory-mapped file helper (POSIX + Windows).
 * Supports page advice hints and partial range release to keep file-backed RSS minimal.
 */
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile() { close(); }

    MappedFile(const MappedFile &) = delete;
    MappedFile & operator=(const MappedFile &) = delete;

    MappedFile(MappedFile && other) noexcept { *this = std::move(other); }
    MappedFile & operator=(MappedFile && other) noexcept {
        if (this != &other) {
            close();
            data_ = other.data_;
            size_ = other.size_;
#ifdef _WIN32
            hfile_ = other.hfile_;
            hmap_ = other.hmap_;
            other.hfile_ = INVALID_HANDLE_VALUE;
            other.hmap_ = nullptr;
#else
            fd_ = other.fd_;
            other.fd_ = -1;
#endif
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    bool open(const char * path) {
        close();
        if (!path || !path[0]) return false;
#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
        if (wlen > 0) {
            std::wstring wpath(static_cast<size_t>(wlen), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wlen);
            hfile_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        } else {
            hfile_ = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        }
        if (hfile_ == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hfile_, &li) || li.QuadPart <= 0 ||
            static_cast<uint64_t>(li.QuadPart) > std::numeric_limits<size_t>::max()) {
            close();
            return false;
        }
        size_ = static_cast<size_t>(li.QuadPart);
        hmap_ = CreateFileMappingW(hfile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hmap_) {
            close();
            return false;
        }
        data_ = static_cast<const uint8_t *>(MapViewOfFile(hmap_, FILE_MAP_READ, 0, 0, 0));
        if (!data_) {
            close();
            return false;
        }
        return true;
#else
        fd_ = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0 ||
            static_cast<uintmax_t>(st.st_size) > std::numeric_limits<size_t>::max()) {
            close();
            return false;
        }
        size_ = static_cast<size_t>(st.st_size);
        void * p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            close();
            return false;
        }
        data_ = static_cast<const uint8_t *>(p);
        return true;
#endif
    }

    void close() {
#ifdef _WIN32
        if (data_) { UnmapViewOfFile(data_); data_ = nullptr; }
        if (hmap_) { CloseHandle(hmap_); hmap_ = nullptr; }
        if (hfile_ != INVALID_HANDLE_VALUE) { CloseHandle(hfile_); hfile_ = INVALID_HANDLE_VALUE; }
#else
        if (data_) { ::munmap(const_cast<uint8_t *>(data_), size_); data_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        size_ = 0;
    }

    void advise_sequential() const {
#ifndef _WIN32
        if (data_ && size_ > 0) {
            ::madvise(const_cast<uint8_t *>(data_), size_, MADV_SEQUENTIAL);
        }
#endif
    }

    void advise_random(size_t offset = 0, size_t len = 0) const {
#ifndef _WIN32
        if (!data_ || size_ == 0 || offset >= size_) return;
        const size_t ps = page_size();
        const size_t available = size_ - offset;
        const size_t raw_len = (len == 0 || len > available) ? available : len;
        const size_t aligned_off = (offset / ps) * ps;
        const size_t aligned_len = (offset + raw_len) - aligned_off;
        if (aligned_len > 0) {
            ::madvise(const_cast<uint8_t *>(data_) + aligned_off, aligned_len, MADV_RANDOM);
        }
#else
        (void)offset;
        (void)len;
#endif
    }

    void release_range(size_t offset, size_t len) const {
#ifndef _WIN32
        if (!data_ || size_ == 0 || len == 0 || offset >= size_) return;
        const size_t ps = page_size();
        const size_t end = (len > size_ - offset) ? size_ : (offset + len);
        const size_t padding = (ps - offset % ps) % ps;
        if (padding >= end - offset) return;
        const size_t start_page = offset + padding;
        const size_t end_page = (end / ps) * ps;
        if (end_page > start_page) {
            ::madvise(const_cast<uint8_t *>(data_) + start_page, end_page - start_page, MADV_DONTNEED);
        }
#else
        (void)offset;
        (void)len;
#endif
    }

    const uint8_t * data() const { return data_; }
    size_t size() const { return size_; }
    bool is_open() const { return data_ != nullptr && size_ > 0; }

private:
#ifndef _WIN32
    static size_t page_size() {
        static const size_t ps = []() {
            const long v = ::sysconf(_SC_PAGESIZE);
            return v > 0 ? static_cast<size_t>(v) : static_cast<size_t>(4096);
        }();
        return ps;
    }
#endif

    const uint8_t * data_ = nullptr;
    size_t size_ = 0;
#ifdef _WIN32
    HANDLE hfile_ = INVALID_HANDLE_VALUE;
    HANDLE hmap_ = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace assistvoxflow::core
