#include "assistvoxflow/assistvoxflow.h"
#include "core/http_downloader.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  pragma comment(lib, "ws2_32.lib")
using sock_t = SOCKET;
static constexpr sock_t kBadSock = INVALID_SOCKET;
static void close_sock(sock_t s) { closesocket(s); }
#else
#  include <arpa/inet.h>
#  include <csignal>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <unistd.h>
using sock_t = int;
static constexpr sock_t kBadSock = -1;
static void close_sock(sock_t s) { ::close(s); }
#endif

namespace {

void check(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "FAIL [http_downloader_test]: " << msg << "\n";
        std::exit(1);
    }
}

bool send_all(sock_t s, const char * data, std::size_t len) {
    while (len > 0) {
#if defined(_WIN32)
        const int n = ::send(s, data, static_cast<int>(std::min<std::size_t>(len, 65536)), 0);
#elif defined(MSG_NOSIGNAL)
        const ssize_t n = ::send(s, data, len, MSG_NOSIGNAL);
#else
        const ssize_t n = ::send(s, data, len, 0);
#endif
        if (n <= 0) return false;
        data += n;
        len -= static_cast<std::size_t>(n);
    }
    return true;
}

// Tiny cross-platform HTTP/1.1 mock server for parallel Range, resume, redirect, retry, and fallback tests.
class MiniHttpServer {
public:
    explicit MiniHttpServer(const std::string & payload) : payload_(payload) {}

    bool start() {
#if defined(_WIN32)
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
#endif
        listen_sock_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_sock_ == kBadSock) return false;
        int opt = 1;
        ::setsockopt(listen_sock_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&opt), sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        if (::bind(listen_sock_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
            close_sock(listen_sock_);
            listen_sock_ = kBadSock;
            return false;
        }
        socklen_t len = sizeof(addr);
        if (::getsockname(listen_sock_, reinterpret_cast<sockaddr *>(&addr), &len) != 0) {
            close_sock(listen_sock_);
            listen_sock_ = kBadSock;
            return false;
        }
        port_ = ntohs(addr.sin_port);
        if (::listen(listen_sock_, 64) != 0) {
            close_sock(listen_sock_);
            listen_sock_ = kBadSock;
            return false;
        }

        accept_thread_ = std::thread([this]() { accept_loop(); });
        return true;
    }

    void stop() {
        stop_.store(true);
        if (listen_sock_ != kBadSock) {
            // Wake blocking accept() via loopback connect
            sock_t wake = ::socket(AF_INET, SOCK_STREAM, 0);
            if (wake != kBadSock) {
                sockaddr_in addr{};
                addr.sin_family = AF_INET;
                addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                addr.sin_port = htons(port_);
                (void)::connect(wake, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
                close_sock(wake);
            }
            close_sock(listen_sock_);
            listen_sock_ = kBadSock;
        }
        if (accept_thread_.joinable()) accept_thread_.join();
        for (auto & t : client_threads_) {
            if (t.joinable()) t.join();
        }
#if defined(_WIN32)
        WSACleanup();
#endif
    }

    [[nodiscard]] std::uint16_t port() const noexcept { return port_; }

private:
    void accept_loop() {
        while (!stop_.load()) {
            sock_t client = ::accept(listen_sock_, nullptr, nullptr);
            if (client == kBadSock) break;
            if (stop_.load()) {
                close_sock(client);
                break;
            }
            client_threads_.emplace_back([this, client]() { handle_client(client); });
        }
    }

    void handle_client(sock_t client) {
        std::string req;
        char buf[4096];
        while (req.find("\r\n\r\n") == std::string::npos && req.size() < 16384) {
#if defined(_WIN32)
            const int n = ::recv(client, buf, sizeof(buf), 0);
#else
            const ssize_t n = ::recv(client, buf, sizeof(buf), 0);
#endif
            if (n <= 0) {
                close_sock(client);
                return;
            }
            req.append(buf, static_cast<std::size_t>(n));
        }

        // Parse request line
        std::istringstream iss(req);
        std::string method, path;
        iss >> method >> path;

        // Parse Range header (case-insensitive)
        bool has_range = false;
        std::string range_val;
        std::string line;
        std::getline(iss, line);
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) break;
            const std::size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string key = line.substr(0, colon);
            for (char & c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (key == "range") {
                has_range = true;
                range_val = line.substr(colon + 1);
                while (!range_val.empty() && range_val.front() == ' ') range_val.erase(range_val.begin());
            }
        }

        if (path == "/redir.bin") {
            const std::string body = "<html><body>Moved to /flaky.bin</body></html>";
            const std::string resp =
                "HTTP/1.1 302 Found\r\n"
                "Location: /flaky.bin\r\n"
                "Content-Type: text/html\r\n"
                "Content-Length: " + std::to_string(body.size()) + "\r\n"
                "Connection: close\r\n\r\n" + body;
            send_all(client, resp.data(), resp.size());
            close_sock(client);
            return;
        }

        if (path == "/badproxy.bin") {
            // Broken proxy: advertises Accept-Ranges + returns 206 with Content-Range starting at 0
            // even when asked for a non-zero offset! Downloader must detect mismatch and fall back safely.
            if (method == "HEAD") {
                const std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Accept-Ranges: bytes\r\n"
                    "Content-Length: " + std::to_string(payload_.size()) + "\r\n"
                    "Connection: close\r\n\r\n";
                send_all(client, hdr.data(), hdr.size());
                close_sock(client);
                return;
            }
            if (has_range) {
                const std::string hdr =
                    "HTTP/1.1 206 Partial Content\r\n"
                    "Content-Range: bytes 0-" + std::to_string(payload_.size() - 1) + "/" +
                    std::to_string(payload_.size()) + "\r\n"
                    "Content-Length: " + std::to_string(payload_.size()) + "\r\n"
                    "Connection: close\r\n\r\n";
                send_all(client, hdr.data(), hdr.size());
                send_all(client, payload_.data(), payload_.size());
                close_sock(client);
                return;
            }
            const std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Length: " + std::to_string(payload_.size()) + "\r\n"
                "Connection: close\r\n\r\n";
            send_all(client, hdr.data(), hdr.size());
            send_all(client, payload_.data(), payload_.size());
            close_sock(client);
            return;
        }

        if (path == "/norange.bin") {
            if (method == "HEAD") {
                const std::string resp = "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                send_all(client, resp.data(), resp.size());
                close_sock(client);
                return;
            }
            const std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/octet-stream\r\n"
                "Content-Length: " + std::to_string(payload_.size()) + "\r\n"
                "Connection: close\r\n\r\n";
            send_all(client, hdr.data(), hdr.size());
            send_all(client, payload_.data(), payload_.size());
            close_sock(client);
            return;
        }

        if (path == "/flaky.bin" && method == "GET" && has_range && range_val != "bytes=0-0") {
            if (flaky_hits_.fetch_add(1) == 0) {
                const std::string resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                send_all(client, resp.data(), resp.size());
                close_sock(client);
                return;
            }
        }

        if (path == "/slow.bin" && method == "GET") {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        if (method == "HEAD") {
            const std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Accept-Ranges: bytes\r\n"
                "ETag: \"avf-test-etag-v1\"\r\n"
                "Content-Length: " + std::to_string(payload_.size()) + "\r\n"
                "Connection: close\r\n\r\n";
            send_all(client, hdr.data(), hdr.size());
            close_sock(client);
            return;
        }

        if (has_range && range_val.rfind("bytes=", 0) == 0) {
            const std::string spec = range_val.substr(6);
            const std::size_t dash = spec.find('-');
            std::size_t start = 0;
            std::size_t end = payload_.size() - 1;
            if (dash != std::string::npos) {
                start = static_cast<std::size_t>(std::strtoull(spec.substr(0, dash).c_str(), nullptr, 10));
                if (dash + 1 < spec.size()) {
                    end = static_cast<std::size_t>(std::strtoull(spec.substr(dash + 1).c_str(), nullptr, 10));
                }
            }
            if (start >= payload_.size()) {
                const std::string resp = "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                send_all(client, resp.data(), resp.size());
                close_sock(client);
                return;
            }
            if (end >= payload_.size()) end = payload_.size() - 1;
            const std::size_t len = end - start + 1;
            const std::string hdr =
                "HTTP/1.1 206 Partial Content\r\n"
                "Accept-Ranges: bytes\r\n"
                "ETag: \"avf-test-etag-v1\"\r\n"
                "Content-Range: bytes " + std::to_string(start) + "-" + std::to_string(end) + "/" +
                std::to_string(payload_.size()) + "\r\n"
                "Content-Length: " + std::to_string(len) + "\r\n"
                "Connection: close\r\n\r\n";
            send_all(client, hdr.data(), hdr.size());
            send_all(client, payload_.data() + start, len);
            close_sock(client);
            return;
        }

        const std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Accept-Ranges: bytes\r\n"
            "ETag: \"avf-test-etag-v1\"\r\n"
            "Content-Length: " + std::to_string(payload_.size()) + "\r\n"
            "Connection: close\r\n\r\n";
        send_all(client, hdr.data(), hdr.size());
        send_all(client, payload_.data(), payload_.size());
        close_sock(client);
    }

    const std::string & payload_;
    sock_t listen_sock_ = kBadSock;
    std::uint16_t port_ = 0;
    std::atomic<bool> stop_{false};
    std::atomic<int> flaky_hits_{0};
    std::thread accept_thread_;
    std::vector<std::thread> client_threads_;
};

std::string read_file_bytes(const std::filesystem::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

}  // namespace

int main() {
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif
    using namespace assistvoxflow::core::detail;

    // 1. Hardware & multi-download concurrency planning
    {
        const auto single_large = plan_download_profile(256ULL * 1024ULL * 1024ULL, 1);
        const auto quad_large = plan_download_profile(256ULL * 1024ULL * 1024ULL, 4);
        const auto small_file = plan_download_profile(1ULL * 1024ULL * 1024ULL, 1);
        check(single_large.connections >= 2, "large single download must use >= 2 connections");
        check(quad_large.connections <= single_large.connections,
              "multi-download concurrency must scale down per-file connections");
        check(small_file.connections == 1, "small file must use single connection");
    }

    constexpr std::size_t kPayloadSize = 512 * 1024;
    std::string payload(kPayloadSize, '\0');
    for (std::size_t i = 0; i < kPayloadSize; ++i) {
        payload[i] = static_cast<char>((i * 131u + (i >> 8) * 19u + 41u) & 0xffu);
    }

    auto tmp = std::filesystem::temp_directory_path() /
               ("avf_dl_test_" + std::to_string(std::rand()));
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);

    MiniHttpServer svr(payload);
    check(svr.start(), "failed to start MiniHttpServer");
    const std::string base = "http://127.0.0.1:" + std::to_string(svr.port());

    HttpDownloadOptions opts;
    opts.min_parallel_bytes = 64 * 1024;
    opts.min_chunk_bytes = 16 * 1024;
    opts.max_connections = 4;

    // 2. Parallel multi-chunk download + monotonic progress + exact byte verification
    {
        const auto part = tmp / "parallel.part";
        std::uint64_t prev = 0, last = 0;
        bool monotonic = true;
        auto res = http_download_file(base + "/big.bin", part, opts, nullptr,
            [&](std::uint64_t dl, std::uint64_t) -> bool {
                if (dl < prev) monotonic = false;
                prev = dl;
                last = dl;
                return true;
            });
        check(res.ok(), res.message.c_str());
        check(res.used_parallel && res.connections_used >= 2, "expected parallel download with >= 2 connections");
        check(monotonic && last == kPayloadSize, "progress must be monotonic and reach total_bytes");
        check(read_file_bytes(part) == payload, "parallel payload mismatch");
        check(!std::filesystem::exists(part.string() + ".meta"), ".part.meta must be removed on completion");
    }

    // 3. Mid-download cancellation + resumable .part.meta continuation
    {
        const auto part = tmp / "resumable.part";
        std::atomic<bool> cancel{false};
        auto c_res = http_download_file(base + "/slow.bin", part, opts, &cancel,
            [&](std::uint64_t dl, std::uint64_t) -> bool {
                if (dl >= 64 * 1024) {
                    cancel.store(true);
                    return false;
                }
                return true;
            });
        check(c_res.status == HttpDownloadStatus::Cancelled, "expected Cancelled mid-download");
        check(std::filesystem::is_regular_file(part.string() + ".meta"), ".part.meta must exist after cancel");

        auto r_res = http_download_file(base + "/slow.bin", part, opts, nullptr, {});
        check(r_res.ok(), r_res.message.c_str());
        check(r_res.resumed, "expected resumed download from .part.meta");
        check(read_file_bytes(part) == payload, "resumed payload mismatch");
        check(!std::filesystem::exists(part.string() + ".meta"), ".part.meta must be removed after resume");
    }

    // 4. Fallback to single-stream when server ignores Range (200 OK)
    {
        const auto part = tmp / "norange.part";
        auto res = http_download_file(base + "/norange.bin", part, opts, nullptr, {});
        check(res.ok(), res.message.c_str());
        check(!res.used_parallel, "200 OK server must fall back to single-stream");
        check(read_file_bytes(part) == payload, "fallback payload mismatch");
    }

    // 5. 302 Redirect + transient 503 retry recovery
    {
        const auto part = tmp / "redir.part";
        auto res = http_download_file(base + "/redir.bin", part, opts, nullptr, {});
        check(res.ok(), res.message.c_str());
        check(read_file_bytes(part) == payload, "redirect+retry payload mismatch");
    }

    // 6. Broken proxy returning 206 with mismatched Content-Range start offset -> safe single-stream fallback
    {
        const auto part = tmp / "badproxy.part";
        auto res = http_download_file(base + "/badproxy.bin", part, opts, nullptr, {});
        check(res.ok(), res.message.c_str());
        check(!res.used_parallel, "mismatched Content-Range start must fall back to single-stream");
        check(read_file_bytes(part) == payload, "badproxy fallback payload mismatch");
    }

    // 7. Concurrent multi-file downloads
    {
        const auto p1 = tmp / "c1.part";
        const auto p2 = tmp / "c2.part";
        HttpDownloadResult r1, r2;
        std::thread t1([&]() { r1 = http_download_file(base + "/slow.bin", p1, opts, nullptr, {}); });
        std::thread t2([&]() { r2 = http_download_file(base + "/slow.bin", p2, opts, nullptr, {}); });
        t1.join();
        t2.join();
        check(r1.ok() && r2.ok(), "concurrent downloads must both succeed");
        check(read_file_bytes(p1) == payload && read_file_bytes(p2) == payload, "concurrent payload mismatch");
        check(active_download_count() == 0, "active_download_count must return to 0");
    }

    svr.stop();
    std::filesystem::remove_all(tmp, ec);

    std::cout << "[PASS] avf_http_downloader_test (parallel curl_multi/WinHTTP, resume, fallback, redirect+retry, concurrent scaling)\n";
    return 0;
}
