#include "core/http_downloader.hpp"

#if defined(__APPLE__) && defined(AVF_USE_NSURLSESSION)

#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace assistvoxflow::core::detail {

namespace {

bool pwrite_all_apple(int fd, const void * data, std::size_t len, std::uint64_t offset) {
    const auto * p = static_cast<const std::uint8_t *>(data);
    while (len > 0) {
        const ssize_t w = ::pwrite(fd, p, len, static_cast<off_t>(offset));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        p += static_cast<std::size_t>(w);
        len -= static_cast<std::size_t>(w);
        offset += static_cast<std::uint64_t>(w);
    }
    return true;
}

bool preallocate_apple(const std::filesystem::path & path, std::uint64_t total_bytes) {
    const int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return false;
    bool ok = true;
    if (total_bytes > 0) {
        fstore_t store{};
        store.fst_flags = F_ALLOCATECONTIG;
        store.fst_posmode = F_PEOFPOSMODE;
        store.fst_offset = 0;
        store.fst_length = static_cast<off_t>(total_bytes);
        if (::fcntl(fd, F_PREALLOCATE, &store) == -1) {
            store.fst_flags = F_ALLOCATEALL;
            ::fcntl(fd, F_PREALLOCATE, &store);
        }
        ok = (::ftruncate(fd, static_cast<off_t>(total_bytes)) == 0);
    }
    ::close(fd);
    return ok;
}

struct AppleChunkState {
    int fd = -1;
    std::uint64_t req_start = 0;
    std::uint64_t req_end = 0;
    std::uint64_t cur_offset = 0;
    std::atomic<std::uint64_t> * total_downloaded = nullptr;
    std::uint64_t total_bytes = 0;
    const std::atomic<bool> * cancel_flag = nullptr;
    const HttpProgressFn * on_progress = nullptr;
    std::mutex * progress_mu = nullptr;
    std::uint64_t * last_reported = nullptr;
    std::chrono::steady_clock::time_point * last_tp = nullptr;
    std::atomic<bool> * internal_cancel = nullptr;
    bool io_error = false;
    long status_code = 0;
    bool expect_range = false;
    dispatch_semaphore_t done_sem = nil;
    NSError * net_error = nil;
};

}  // namespace

}  // namespace assistvoxflow::core::detail

@interface AVFDownloadTaskDelegate : NSObject <NSURLSessionDataDelegate>
@property (nonatomic, assign) assistvoxflow::core::detail::AppleChunkState * state;
@end

@implementation AVFDownloadTaskDelegate

- (void)URLSession:(NSURLSession *)session
          dataTask:(NSURLSessionDataTask *)dataTask
didReceiveResponse:(NSURLResponse *)response
 completionHandler:(void (^)(NSURLSessionResponseDisposition))completionHandler {
    (void)session;
    auto * st = self.state;
    if ([response isKindOfClass:[NSHTTPURLResponse class]]) {
        st->status_code = static_cast<long>([(NSHTTPURLResponse *)response statusCode]);
    }
    if (st->expect_range && st->status_code != 206) {
        completionHandler(NSURLSessionResponseCancel);
        return;
    }
    if (!st->expect_range && (st->status_code < 200 || st->status_code >= 300)) {
        completionHandler(NSURLSessionResponseCancel);
        return;
    }
    completionHandler(NSURLSessionResponseAllow);
}

- (void)URLSession:(NSURLSession *)session
          dataTask:(NSURLSessionDataTask *)dataTask
    didReceiveData:(NSData *)data {
    (void)session;
    auto * st = self.state;
    if ((st->cancel_flag && st->cancel_flag->load(std::memory_order_relaxed)) ||
        st->internal_cancel->load(std::memory_order_relaxed)) {
        [dataTask cancel];
        return;
    }
    const std::size_t len = static_cast<std::size_t>(data.length);
    if (len == 0) return;
    std::size_t take = len;
    if (st->expect_range) {
        const std::uint64_t limit = st->req_end + 1;
        const std::uint64_t room = (st->cur_offset < limit) ? (limit - st->cur_offset) : 0;
        take = static_cast<std::size_t>(std::min<std::uint64_t>(len, room));
    }
    if (take > 0) {
        if (!assistvoxflow::core::detail::pwrite_all_apple(st->fd, data.bytes, take, st->cur_offset)) {
            st->io_error = true;
            [dataTask cancel];
            return;
        }
        st->cur_offset += take;
        const std::uint64_t cur = st->total_downloaded->fetch_add(take, std::memory_order_relaxed) + take;
        if (st->on_progress && *st->on_progress) {
            std::lock_guard<std::mutex> lk(*st->progress_mu);
            const auto now = std::chrono::steady_clock::now();
            const bool done = (st->total_bytes > 0 && cur >= st->total_bytes);
            if (done || (cur > *st->last_reported &&
                         ((now - *st->last_tp) >= std::chrono::milliseconds(100) ||
                          cur >= *st->last_reported + 512ULL * 1024ULL))) {
                *st->last_reported = cur;
                *st->last_tp = now;
                if (!(*st->on_progress)(cur, st->total_bytes)) {
                    st->internal_cancel->store(true, std::memory_order_relaxed);
                    [dataTask cancel];
                }
            }
        }
    }
}

- (void)URLSession:(NSURLSession *)session
              task:(NSURLSessionTask *)task
didCompleteWithError:(NSError *)error {
    (void)session;
    (void)task;
    self.state->net_error = error;
    dispatch_semaphore_signal(self.state->done_sem);
}

@end

namespace assistvoxflow::core::detail {

HttpDownloadResult http_download_file_apple(
    const std::string & url,
    const std::filesystem::path & part_path,
    const HttpDownloadOptions & options,
    const std::atomic<bool> * cancel_flag,
    const HttpProgressFn & on_progress
) {
    @autoreleasepool {
        HttpDownloadResult res;
        NSString * nsUrlStr = [NSString stringWithUTF8String:url.c_str()];
        NSURL * nsUrl = [NSURL URLWithString:nsUrlStr];
        if (!nsUrl) {
            res.status = HttpDownloadStatus::InvalidArg;
            res.message = "invalid download URL";
            return res;
        }

        const auto initial_plan = plan_download_profile(options.expected_size_bytes, 1, options);
        NSURLSessionConfiguration * cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        cfg.HTTPMaximumConnectionsPerHost = static_cast<NSInteger>(std::max<std::uint32_t>(initial_plan.connections, 4));
        cfg.timeoutIntervalForRequest = 30.0;
        cfg.timeoutIntervalForResource = 3600.0;
        cfg.requestCachePolicy = NSURLRequestReloadIgnoringLocalCacheData;
        if (!options.user_agent.empty()) {
            cfg.HTTPAdditionalHeaders = @{
                @"User-Agent": [NSString stringWithUTF8String:options.user_agent.c_str()]
            };
        }

        // Probe server via 1-byte Range GET (resolves redirects + verifies Range support + total size)
        __block bool supports_range = false;
        __block std::uint64_t total_bytes = options.expected_size_bytes;
        __block NSURL * effective_url = nsUrl;
        {
            NSURLSession * probe_sess = [NSURLSession sessionWithConfiguration:cfg];
            NSMutableURLRequest * req = [NSMutableURLRequest requestWithURL:nsUrl];
            req.HTTPMethod = @"GET";
            [req setValue:@"bytes=0-0" forHTTPHeaderField:@"Range"];
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            NSURLSessionDataTask * task = [probe_sess dataTaskWithRequest:req
                                                        completionHandler:^(NSData * data, NSURLResponse * resp, NSError * err) {
                (void)data;
                if (!err && [resp isKindOfClass:[NSHTTPURLResponse class]]) {
                    auto * http = (NSHTTPURLResponse *)resp;
                    if (http.URL) effective_url = http.URL;
                    if (http.statusCode == 206) {
                        NSString * cr = [http valueForHTTPHeaderField:@"Content-Range"];
                        if (cr) {
                            NSRange slash = [cr rangeOfString:@"/" options:NSBackwardsSearch];
                            if (slash.location != NSNotFound && slash.location + 1 < cr.length) {
                                std::uint64_t tot = static_cast<std::uint64_t>([[cr substringFromIndex:slash.location + 1] longLongValue]);
                                if (tot > 0) {
                                    total_bytes = tot;
                                    supports_range = true;
                                }
                            }
                        }
                    } else if (http.statusCode == 200 && http.expectedContentLength > 0) {
                        total_bytes = static_cast<std::uint64_t>(http.expectedContentLength);
                    }
                }
                dispatch_semaphore_signal(sem);
            }];
            [task resume];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            [probe_sess finishTasksAndInvalidate];
        }

        const auto plan = plan_download_profile(total_bytes, 1, options);
        const bool use_parallel = supports_range && total_bytes >= plan.min_parallel_bytes && plan.connections >= 2;

        std::error_code ec;
        if (part_path.has_parent_path()) std::filesystem::create_directories(part_path.parent_path(), ec);
        if (!preallocate_apple(part_path, use_parallel ? total_bytes : 0)) {
            res.status = HttpDownloadStatus::Io;
            res.message = "failed to prepare temp file";
            return res;
        }
        const int fd = ::open(part_path.c_str(), O_RDWR);
        if (fd < 0) {
            res.status = HttpDownloadStatus::Io;
            res.message = "failed to open temp file";
            return res;
        }

        std::atomic<std::uint64_t> total_dl{0};
        std::atomic<bool> internal_cancel{false};
        std::mutex prog_mu;
        std::uint64_t last_rep = 0;
        auto last_tp = std::chrono::steady_clock::now();

        if (!use_parallel) {
            AppleChunkState st;
            st.fd = fd;
            st.total_downloaded = &total_dl;
            st.total_bytes = total_bytes;
            st.cancel_flag = cancel_flag;
            st.on_progress = on_progress ? &on_progress : nullptr;
            st.progress_mu = &prog_mu;
            st.last_reported = &last_rep;
            st.last_tp = &last_tp;
            st.internal_cancel = &internal_cancel;
            st.expect_range = false;
            st.done_sem = dispatch_semaphore_create(0);

            AVFDownloadTaskDelegate * del = [[AVFDownloadTaskDelegate alloc] init];
            del.state = &st;
            NSURLSession * sess = [NSURLSession sessionWithConfiguration:cfg delegate:del delegateQueue:nil];
            NSURLSessionDataTask * task = [sess dataTaskWithURL:effective_url];
            [task resume];
            dispatch_semaphore_wait(st.done_sem, DISPATCH_TIME_FOREVER);
            [sess finishTasksAndInvalidate];
            ::close(fd);

            if ((cancel_flag && cancel_flag->load(std::memory_order_relaxed)) || internal_cancel.load()) {
                res.status = HttpDownloadStatus::Cancelled;
                res.message = "download cancelled";
                return res;
            }
            if (st.io_error) {
                res.status = HttpDownloadStatus::Io;
                res.message = "disk write failed";
                return res;
            }
            if (st.net_error != nil || st.status_code < 200 || st.status_code >= 300) {
                res.status = HttpDownloadStatus::Network;
                res.message = st.net_error ? std::string(st.net_error.localizedDescription.UTF8String) : "HTTP download failed";
                return res;
            }
            res.status = HttpDownloadStatus::Ok;
            res.bytes_downloaded = total_dl.load();
            res.total_bytes = total_bytes > 0 ? total_bytes : res.bytes_downloaded;
            res.connections_used = 1;
            return res;
        }

        // Parallel segmented NSURLSession download (mobile-tuned connection budget)
        const std::uint32_t conns = plan.connections;
        const std::uint64_t seg_sz = (total_bytes + conns - 1) / conns;
        std::vector<std::thread> workers;
        std::atomic<bool> any_io_err{false};
        std::atomic<bool> any_net_err{false};

        for (std::uint32_t i = 0; i < conns; ++i) {
            const std::uint64_t start = static_cast<std::uint64_t>(i) * seg_sz;
            if (start >= total_bytes) break;
            const std::uint64_t end = std::min<std::uint64_t>(total_bytes - 1, start + seg_sz - 1);
            workers.emplace_back([&, start, end]() {
                @autoreleasepool {
                    AppleChunkState st;
                    st.fd = fd;
                    st.req_start = start;
                    st.req_end = end;
                    st.cur_offset = start;
                    st.total_downloaded = &total_dl;
                    st.total_bytes = total_bytes;
                    st.cancel_flag = cancel_flag;
                    st.on_progress = on_progress ? &on_progress : nullptr;
                    st.progress_mu = &prog_mu;
                    st.last_reported = &last_rep;
                    st.last_tp = &last_tp;
                    st.internal_cancel = &internal_cancel;
                    st.expect_range = true;
                    st.done_sem = dispatch_semaphore_create(0);

                    AVFDownloadTaskDelegate * del = [[AVFDownloadTaskDelegate alloc] init];
                    del.state = &st;
                    NSURLSession * sess = [NSURLSession sessionWithConfiguration:cfg delegate:del delegateQueue:nil];
                    NSMutableURLRequest * req = [NSMutableURLRequest requestWithURL:effective_url];
                    [req setValue:[NSString stringWithFormat:@"bytes=%llu-%llu",
                                   static_cast<unsigned long long>(start),
                                   static_cast<unsigned long long>(end)]
                        forHTTPHeaderField:@"Range"];
                    NSURLSessionDataTask * task = [sess dataTaskWithRequest:req];
                    [task resume];
                    dispatch_semaphore_wait(st.done_sem, DISPATCH_TIME_FOREVER);
                    [sess finishTasksAndInvalidate];

                    if (st.io_error) any_io_err.store(true);
                    if (st.net_error != nil || st.status_code != 206 || st.cur_offset <= end) {
                        any_net_err.store(true);
                    }
                }
            });
        }
        for (auto & t : workers) {
            if (t.joinable()) t.join();
        }
        ::close(fd);

        if ((cancel_flag && cancel_flag->load(std::memory_order_relaxed)) || internal_cancel.load()) {
            res.status = HttpDownloadStatus::Cancelled;
            res.message = "download cancelled";
            return res;
        }
        if (any_io_err.load()) {
            res.status = HttpDownloadStatus::Io;
            res.message = "disk write failed";
            return res;
        }
        if (any_net_err.load() || total_dl.load() < total_bytes) {
            res.status = HttpDownloadStatus::Network;
            res.message = "parallel NSURLSession download incomplete";
            return res;
        }
        if (on_progress) on_progress(total_bytes, total_bytes);
        res.status = HttpDownloadStatus::Ok;
        res.bytes_downloaded = total_bytes;
        res.total_bytes = total_bytes;
        res.connections_used = static_cast<std::uint32_t>(workers.size());
        res.used_parallel = (workers.size() >= 2);
        return res;
    }
}

}  // namespace assistvoxflow::core::detail

#endif  // __APPLE__ && AVF_USE_NSURLSESSION
