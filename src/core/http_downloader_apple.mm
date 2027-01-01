#include "core/http_downloader.hpp"

#if defined(__APPLE__) && defined(AVF_USE_NSURLSESSION)

#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace assistvoxflow::core::detail {
namespace {

bool pwrite_all_apple(int fd, const void * data, std::size_t len, std::uint64_t off) {
    const auto * p = static_cast<const std::uint8_t *>(data);
    while (len > 0) {
        const ssize_t w = ::pwrite(fd, p, len, static_cast<off_t>(off));
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        p += static_cast<std::size_t>(w); len -= static_cast<std::size_t>(w); off += static_cast<std::uint64_t>(w);
    }
    return true;
}

struct AppleTaskState {
    int fd = -1;
    std::uint64_t req_end = 0, cur_offset = 0, total_bytes = 0;
    bool expect_range = false, io_error = false;
    long status_code = 0;
    std::atomic<std::uint64_t> * total_dl = nullptr;
    const std::atomic<bool> * ext_cancel = nullptr;
    std::atomic<bool> * int_cancel = nullptr;
    const HttpProgressFn * on_progress = nullptr;
    std::mutex * prog_mu = nullptr;
    std::uint64_t * last_rep = nullptr;
    std::chrono::steady_clock::time_point * last_tp = nullptr;
    dispatch_semaphore_t done_sem = nil;
    NSError * net_error = nil;
};

}  // namespace
}  // namespace assistvoxflow::core::detail

@interface AVFDownloadTaskDelegate : NSObject <NSURLSessionDataDelegate>
@property (nonatomic, assign) assistvoxflow::core::detail::AppleTaskState * state;
@end

@implementation AVFDownloadTaskDelegate

- (void)URLSession:(NSURLSession *)session dataTask:(NSURLSessionDataTask *)task
didReceiveResponse:(NSURLResponse *)resp completionHandler:(void (^)(NSURLSessionResponseDisposition))handler {
    (void)session; (void)task;
    auto * st = self.state;
    if ([resp isKindOfClass:[NSHTTPURLResponse class]]) st->status_code = static_cast<long>([(NSHTTPURLResponse *)resp statusCode]);
    const bool ok = st->expect_range ? (st->status_code == 206) : (st->status_code >= 200 && st->status_code < 300);
    handler(ok ? NSURLSessionResponseAllow : NSURLSessionResponseCancel);
}

- (void)URLSession:(NSURLSession *)session dataTask:(NSURLSessionDataTask *)task didReceiveData:(NSData *)data {
    (void)session;
    auto * st = self.state;
    if ((st->ext_cancel && st->ext_cancel->load(std::memory_order_relaxed)) || st->int_cancel->load(std::memory_order_relaxed)) {
        [task cancel]; return;
    }
    std::size_t take = static_cast<std::size_t>(data.length);
    if (st->expect_range) {
        const std::uint64_t limit = st->req_end + 1;
        take = static_cast<std::size_t>(std::min<std::uint64_t>(take, st->cur_offset < limit ? limit - st->cur_offset : 0));
    }
    if (take == 0) return;
    if (!assistvoxflow::core::detail::pwrite_all_apple(st->fd, data.bytes, take, st->cur_offset)) {
        st->io_error = true; [task cancel]; return;
    }
    st->cur_offset += take;
    const std::uint64_t cur = st->total_dl->fetch_add(take, std::memory_order_relaxed) + take;
    if (st->on_progress && *st->on_progress) {
        std::lock_guard<std::mutex> lk(*st->prog_mu);
        const auto now = std::chrono::steady_clock::now();
        if ((st->total_bytes > 0 && cur >= st->total_bytes) ||
            (cur > *st->last_rep && ((now - *st->last_tp) >= std::chrono::milliseconds(100) || cur >= *st->last_rep + (512ULL << 10)))) {
            *st->last_rep = cur; *st->last_tp = now;
            if (!(*st->on_progress)(cur, st->total_bytes)) { st->int_cancel->store(true, std::memory_order_relaxed); [task cancel]; }
        }
    }
}

- (void)URLSession:(NSURLSession *)session task:(NSURLSessionTask *)task didCompleteWithError:(NSError *)err {
    (void)session; (void)task;
    self.state->net_error = err;
    dispatch_semaphore_signal(self.state->done_sem);
}

@end

namespace assistvoxflow::core::detail {

HttpDownloadResult http_download_file_apple(
    const std::string & url, const std::filesystem::path & part_path,
    const HttpDownloadOptions & options, const std::atomic<bool> * cancel_flag, const HttpProgressFn & on_progress
) {
    @autoreleasepool {
        HttpDownloadResult res;
        NSURL * nsUrl = [NSURL URLWithString:[NSString stringWithUTF8String:url.c_str()]];
        if (!nsUrl) return {HttpDownloadStatus::InvalidArg, "invalid download URL", 0, 0, 1, false, false};

        const auto init_plan = plan_download_profile(options.expected_size_bytes, active_download_count(), options);
        NSURLSessionConfiguration * cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        cfg.HTTPMaximumConnectionsPerHost = static_cast<NSInteger>(std::max<std::uint32_t>(init_plan.connections, 4));
        cfg.timeoutIntervalForRequest = 30.0;
        cfg.timeoutIntervalForResource = 3600.0;
        cfg.requestCachePolicy = NSURLRequestReloadIgnoringLocalCacheData;
        if (!options.user_agent.empty())
            cfg.HTTPAdditionalHeaders = @{@"User-Agent": [NSString stringWithUTF8String:options.user_agent.c_str()]};

        __block bool supports_range = false;
        __block std::uint64_t total_bytes = options.expected_size_bytes;
        __block NSURL * eff_url = nsUrl;
        {
            NSURLSession * ps = [NSURLSession sessionWithConfiguration:cfg];
            NSMutableURLRequest * req = [NSMutableURLRequest requestWithURL:nsUrl];
            [req setValue:@"bytes=0-0" forHTTPHeaderField:@"Range"];
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [[ps dataTaskWithRequest:req completionHandler:^(NSData *, NSURLResponse * resp, NSError * err) {
                if (!err && [resp isKindOfClass:[NSHTTPURLResponse class]]) {
                    auto * h = (NSHTTPURLResponse *)resp;
                    if (h.URL) eff_url = h.URL;
                    if (h.statusCode == 206) {
                        NSString * cr = [h valueForHTTPHeaderField:@"Content-Range"];
                        NSRange sl = cr ? [cr rangeOfString:@"/" options:NSBackwardsSearch] : NSMakeRange(NSNotFound, 0);
                        if (sl.location != NSNotFound && sl.location + 1 < cr.length) {
                            if (auto tot = static_cast<std::uint64_t>([[cr substringFromIndex:sl.location + 1] longLongValue]); tot > 0) {
                                total_bytes = tot; supports_range = true;
                            }
                        }
                    } else if (h.statusCode == 200 && h.expectedContentLength > 0) {
                        total_bytes = static_cast<std::uint64_t>(h.expectedContentLength);
                    }
                }
                dispatch_semaphore_signal(sem);
            }] resume];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            [ps finishTasksAndInvalidate];
        }

        const auto plan = plan_download_profile(total_bytes, active_download_count(), options);
        const bool parallel = supports_range && total_bytes >= plan.min_parallel_bytes && plan.connections >= 2;

        std::error_code ec;
        if (part_path.has_parent_path()) std::filesystem::create_directories(part_path.parent_path(), ec);
        if (total_bytes > 0) {
            const auto sp = std::filesystem::space(part_path.has_parent_path() ? part_path.parent_path() : std::filesystem::path("."), ec);
            if (!ec) {
                const std::uint64_t headroom = (total_bytes < (64ULL << 20)) ? (16ULL << 20) : (64ULL << 20);
                if (sp.available < total_bytes + headroom) {
                    return {HttpDownloadStatus::Io, "insufficient disk space for download", 0, total_bytes, 1, parallel, false};
                }
            }
        }
        const std::uint32_t max_tries = std::max<std::uint32_t>(1u, options.max_retries);
        for (std::uint32_t attempt = 1; attempt <= max_tries; ++attempt) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                return {HttpDownloadStatus::Cancelled, "download cancelled", 0, total_bytes, 1, parallel, false};
            }
            const int fd = ::open(part_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
            if (fd < 0 || (parallel && ::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0)) {
                if (fd >= 0) ::close(fd);
                return {HttpDownloadStatus::Io, "failed to prepare temp file", 0, total_bytes, 1, parallel, false};
            }

            std::atomic<std::uint64_t> total_dl{0};
            std::atomic<bool> int_cancel{false}, any_io{false}, any_net{false};
            std::mutex prog_mu;
            std::uint64_t last_rep = 0;
            auto last_tp = std::chrono::steady_clock::now();

            auto run_segment = [&](bool ranged, std::uint64_t start, std::uint64_t end) {
                @autoreleasepool {
                    AppleTaskState st{fd, end, start, total_bytes, ranged, false, 0,
                                      &total_dl, cancel_flag, &int_cancel, on_progress ? &on_progress : nullptr,
                                      &prog_mu, &last_rep, &last_tp, dispatch_semaphore_create(0), nil};
                    AVFDownloadTaskDelegate * del = [[AVFDownloadTaskDelegate alloc] init];
                    del.state = &st;
                    NSURLSession * sess = [NSURLSession sessionWithConfiguration:cfg delegate:del delegateQueue:nil];
                    NSMutableURLRequest * req = [NSMutableURLRequest requestWithURL:eff_url];
                    if (ranged) [req setValue:[NSString stringWithFormat:@"bytes=%llu-%llu",
                                               static_cast<unsigned long long>(start), static_cast<unsigned long long>(end)]
                           forHTTPHeaderField:@"Range"];
                    [[sess dataTaskWithRequest:req] resume];
                    dispatch_semaphore_wait(st.done_sem, DISPATCH_TIME_FOREVER);
                    [sess finishTasksAndInvalidate];
                    if (st.io_error) any_io.store(true);
                    if (st.net_error != nil || (ranged ? (st.status_code != 206 || st.cur_offset <= end) : (st.status_code < 200 || st.status_code >= 300)))
                        any_net.store(true);
                }
            };

            std::uint32_t used_conns = 1;
            if (!parallel) {
                run_segment(false, 0, 0);
            } else {
                const std::uint64_t seg = (total_bytes + plan.connections - 1) / plan.connections;
                std::vector<std::thread> workers;
                for (std::uint32_t i = 0; i < plan.connections; ++i) {
                    const std::uint64_t s = static_cast<std::uint64_t>(i) * seg;
                    if (s >= total_bytes) break;
                    workers.emplace_back(run_segment, true, s, std::min<std::uint64_t>(total_bytes - 1, s + seg - 1));
                }
                used_conns = static_cast<std::uint32_t>(workers.size());
                for (auto & t : workers) if (t.joinable()) t.join();
            }
            ::close(fd);

            if ((cancel_flag && cancel_flag->load(std::memory_order_relaxed)) || int_cancel.load())
                return {HttpDownloadStatus::Cancelled, "download cancelled", total_dl.load(), total_bytes, used_conns, parallel, false};
            if (any_io.load())
                return {HttpDownloadStatus::Io, "disk write failed", total_dl.load(), total_bytes, used_conns, parallel, false};
            if (!any_net.load() && (!parallel || total_dl.load() >= total_bytes)) {
                if (on_progress) on_progress(total_dl.load(), total_bytes > 0 ? total_bytes : total_dl.load());
                return {HttpDownloadStatus::Ok, "", total_dl.load(), total_bytes > 0 ? total_bytes : total_dl.load(), used_conns, parallel, false};
            }
            if (attempt < max_tries) {
                const int wait_ms = 400 * (1 << (attempt - 1));
                for (int t = 0; t < wait_ms; t += 25) {
                    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed))
                        return {HttpDownloadStatus::Cancelled, "download cancelled", total_dl.load(), total_bytes, used_conns, parallel, false};
                    std::this_thread::sleep_for(std::chrono::milliseconds(std::min(25, wait_ms - t)));
                }
            }
        }
        return {HttpDownloadStatus::Network, "NSURLSession download failed after retries", 0, total_bytes, 1, parallel, false};
    }
}

}  // namespace assistvoxflow::core::detail
#endif
