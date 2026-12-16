#include "core/uploader.h"

#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace seppia::cuda {
namespace {

template <class SliceT>
const std::byte* slice_ptr(const SliceT& s) noexcept {
    if (s.host_src != nullptr) return s.host_src;
    return (s.file != nullptr && s.file_offset_bytes <= s.file->size())
               ? (s.file->data() + s.file_offset_bytes)
               : nullptr;
}

bool can_direct_into(const void* dst, std::size_t off, std::size_t bytes,
                     std::size_t align) noexcept {
    const std::size_t mask = align - 1;
    return ((reinterpret_cast<std::uintptr_t>(dst) | off | bytes) & mask) == 0;
}

template <class SliceT>
std::vector<std::size_t> sort_indices(std::span<const SliceT> slices) {
    std::vector<std::size_t> order;
    order.reserve(slices.size());
    for (std::size_t i = 0; i < slices.size(); ++i) {
        if (slices[i].size_bytes > 0) order.push_back(i);
    }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const auto& sa = slices[a];
        const auto& sb = slices[b];
        if (sa.file != sb.file) {
            return reinterpret_cast<std::uintptr_t>(sa.file) <
                   reinterpret_cast<std::uintptr_t>(sb.file);
        }
        return sa.file_offset_bytes < sb.file_offset_bytes;
    });
    return order;
}

template <class SliceT>
std::size_t coalesce_span(std::span<const SliceT> slices, const std::vector<std::size_t>& order,
                          std::size_t start_idx, std::size_t max_span_bytes,
                          std::size_t& span_start, std::size_t& span_end) noexcept {
    const auto& first = slices[order[start_idx]];
    span_start = static_cast<std::size_t>(first.file_offset_bytes);
    span_end = span_start + first.size_bytes;
    std::size_t j = start_idx + 1;
    while (j < order.size()) {
        const auto& next = slices[order[j]];
        if (next.file != first.file) break;
        const std::size_t next_off = static_cast<std::size_t>(next.file_offset_bytes);
        if (next_off > span_end + Uploader::k_coalesce_gap_bytes) break;
        const std::size_t cand_end = std::max(span_end, next_off + next.size_bytes);
        if (cand_end - span_start > max_span_bytes) break;
        span_end = cand_end;
        ++j;
    }
    return j;
}

}  // namespace

Uploader::Uploader(std::size_t bounce_bytes, int reader_threads)
    : bounce_bytes_(math::align_up(bounce_bytes, k_direct_align_bytes)),
      threads_(reader_threads) {
    if (bounce_bytes == 0 || reader_threads <= 0) {
        throw std::invalid_argument(
            "cuda::Uploader: bounce_bytes and reader_threads must be positive");
    }
    try {
        for (int t = 1; t < threads_; ++t) {
            workers_.emplace_back([this, t] { worker_loop(t); });
        }
    } catch (const std::exception&) {
        stop_workers();
        threads_ = 1;
        stop_ = false;
        perf::state().note_engine("uploader_unpinned", "worker_thread_failed");
    }
}

Uploader::~Uploader() noexcept {
    stop_workers();
    release_gpu();
    if (host_bounce_ != nullptr) {
        os::free_host(host_bounce_, host_bounce_alloc_bytes_);
        host_bounce_ = nullptr;
        host_bounce_alloc_bytes_ = 0;
    }
}

bool Uploader::ensure_gpu() {
    if (gpu_init_attempted_) return ready_;
    gpu_init_attempted_ = true;
    const std::size_t alloc_bytes = bounce_bytes_ + 2 * k_direct_align_bytes;
    auto fail = [&](const char* reason, bool clear) {
        perf::state().note_engine("uploader_unpinned", reason);
        if (clear) clear_gpu_buffers();
        return false;
    };
    const os::HostMemInfo mem = os::host_mem_info();
    const std::size_t avail_bytes = mem.effective_available_bytes();
    if (mem.total_bytes > 0 &&
        (2 * alloc_bytes > avail_bytes || k_headroom_bytes > avail_bytes - 2 * alloc_bytes)) {
        return fail("low_host_ram", false);
    }
    try {
        for (int i = 0; i < k_bounce_count; ++i) {
            buf_[static_cast<std::size_t>(i)] = PinnedHost(alloc_bytes, k_headroom_bytes);
            if (!buf_[static_cast<std::size_t>(i)].is_pinned()) {
                return fail("pinned_alloc_failed", true);
            }
            done_[static_cast<std::size_t>(i)] = Event::create(cudaEventDisableTiming);
        }
    } catch (const std::exception&) {
        return fail("pinned_alloc_failed", true);
    }
    ready_ = true;
    return true;
}

std::byte* Uploader::ensure_host_bounce() {
    if (host_bounce_ == nullptr) {
        host_bounce_alloc_bytes_ = k_host_bounce_bytes + 2 * k_direct_align_bytes;
        host_bounce_ = static_cast<std::byte*>(os::alloc_host(host_bounce_alloc_bytes_));
    }
    return host_bounce_;
}

std::byte* Uploader::acquire_slot() {
    const auto su = static_cast<std::size_t>(slot_);
    if (in_flight_[su]) {
        done_[su].sync();
        in_flight_[su] = false;
    }
    return buf_[su].data();
}

void Uploader::record_or_sync_slot(Stream stream) noexcept {
    const auto su = static_cast<std::size_t>(slot_);
    try {
        done_[su].record(stream);
        in_flight_[su] = true;
        slot_ ^= 1;
    } catch (...) {
        drain_teardown(stream);
        in_flight_[su] = false;
    }
}

void Uploader::submit_slot(Stream stream) {
    const auto su = static_cast<std::size_t>(slot_);
    try {
        done_[su].record(stream);
    } catch (...) {
        drain_teardown(stream);
        in_flight_[su] = false;
        throw;
    }
    in_flight_[su] = true;
    slot_ ^= 1;
}

void Uploader::run_copy(std::byte* dst, const std::byte* src, std::size_t bytes) {
    run_job({JobKind::copy_warm, dst, src, nullptr, 0, bytes, 64});
}

void Uploader::run_direct(std::byte* dst, const os::MappedFile* file, std::size_t file_off,
                          std::size_t bytes, std::size_t align) {
    run_job({JobKind::read_direct, dst, nullptr, file, file_off, bytes, align});
}

void Uploader::run_cached(std::byte* dst, const os::MappedFile* file, std::size_t file_off,
                          std::size_t bytes) {
    run_job({JobKind::read_cached, dst, nullptr, file, file_off, bytes, 64});
}

Uploader::FilePlan Uploader::plan_read(const os::MappedFile* file, std::size_t file_off,
                                       std::size_t bytes) noexcept {
    if (!file || bytes == 0) return {};
    if (file->prefers_cached_read() && file->prefers_cached_read_cold()) {
        return {JobKind::read_cached, 0};
    }
    if (file->is_cached(file_off, bytes)) {
        return {file->prefers_cached_read() ? JobKind::read_cached : JobKind::copy_warm, 0};
    }
    if (file->prefers_cached_read_cold()) {
        return {JobKind::read_cached, 0};
    }
    const std::size_t align = file->direct_align_bytes();
    if (align > 0 && align <= k_direct_align_bytes && math::is_pow2(align)) {
        return {JobKind::read_direct, align};
    }
    return {file->prefers_cached_read() ? JobKind::read_cached : JobKind::copy_warm, 0};
}

std::size_t Uploader::fill_from_file(std::byte* dst, const os::MappedFile* file,
                                     std::size_t span_start, std::size_t span_bytes,
                                     FilePlan plan) {
    if (plan.kind == JobKind::read_direct) {
        const std::size_t aligned_off = span_start & ~(plan.align - 1);
        const std::size_t read_len =
            math::align_up((span_start - aligned_off) + span_bytes, plan.align);
        run_direct(dst, file, aligned_off, read_len, plan.align);
        return aligned_off;
    }
    if (plan.kind == JobKind::read_cached) {
        run_cached(dst, file, span_start, span_bytes);
        return span_start;
    }
    run_copy(dst, file->data() + span_start, span_bytes);
    return span_start;
}

void Uploader::read_host_chunk(std::byte* dst, const os::MappedFile* file, std::size_t file_off,
                               std::size_t bytes, FilePlan plan) {
    if (plan.kind == JobKind::copy_warm) {
        run_copy(dst, file->data() + file_off, bytes);
    } else if (plan.kind == JobKind::read_cached) {
        run_cached(dst, file, file_off, bytes);
    } else if (can_direct_into(dst, file_off, bytes, plan.align)) {
        run_direct(dst, file, file_off, bytes, plan.align);
    } else {
        std::byte* bounce = ensure_host_bounce();
        const std::size_t base_off = fill_from_file(bounce, file, file_off, bytes, plan);
        run_copy(dst, bounce + (file_off - base_off), bytes);
    }
}

UploadStats Uploader::upload(std::span<const UploadSlice> slices, Stream stream) {
    perf::Range range("uploader::upload");
    const auto t0 = std::chrono::steady_clock::now();
    UploadStats stats{};

    for (const UploadSlice& s : slices) {
        if (s.size_bytes == 0) continue;
        if (s.dst_dev == nullptr) {
            throw std::invalid_argument("cuda::Uploader::upload: null device destination");
        }
        if (s.file == nullptr && s.host_src == nullptr) {
            throw std::invalid_argument("cuda::Uploader::upload: slice needs file or host_src");
        }
        stats.bytes += s.size_bytes;
    }

    const std::vector<std::size_t> order = sort_indices(slices);
    if (order.empty()) return stats;

    if (!ensure_gpu()) {
        bool has_host_src = false;
        for (std::size_t idx : order) {
            const UploadSlice& c = slices[idx];
            if (c.file == nullptr) has_host_src = true;
            CUDA_CHECK(cudaMemcpyAsync(c.dst_dev, slice_ptr(c), c.size_bytes, cudaMemcpyHostToDevice,
                                       stream));
        }
        if (has_host_src) sync_setup(stream);
        stats.elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return stats;
    }

    for (std::size_t i = 0; i < order.size();) {
        const UploadSlice& first = slices[order[i]];
        if (first.file == nullptr) {
            if (first.size_bytes > bounce_bytes_) {
                auto* dst = static_cast<std::byte*>(first.dst_dev);
                const std::byte* src = first.host_src;
                for (std::size_t off = 0; off < first.size_bytes;) {
                    const std::size_t chunk = std::min(bounce_bytes_, first.size_bytes - off);
                    std::byte* slot_buf = acquire_slot();
                    run_copy(slot_buf, src + off, chunk);
                    CUDA_CHECK(cudaMemcpyAsync(dst + off, slot_buf, chunk, cudaMemcpyHostToDevice,
                                               stream));
                    submit_slot(stream);
                    off += chunk;
                }
                ++i;
                continue;
            }
            std::byte* slot_buf = acquire_slot();
            std::size_t used = 0;
            bool queued = false;
            try {
                while (i < order.size()) {
                    const UploadSlice& item = slices[order[i]];
                    if (item.file != nullptr) break;
                    const std::size_t aligned_used = math::align_up(used, 16u);
                    if (aligned_used + item.size_bytes > bounce_bytes_) break;
                    run_copy(slot_buf + aligned_used, item.host_src, item.size_bytes);
                    CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, slot_buf + aligned_used,
                                               item.size_bytes, cudaMemcpyHostToDevice, stream));
                    used = aligned_used + item.size_bytes;
                    queued = true;
                    ++i;
                }
            } catch (...) {
                if (queued) record_or_sync_slot(stream);
                throw;
            }
            if (queued) submit_slot(stream);
            continue;
        }

        if (first.size_bytes > bounce_bytes_) {
            auto* dst = static_cast<std::byte*>(first.dst_dev);
            const os::MappedFile* file = first.file;
            for (std::size_t off = 0; off < first.size_bytes;) {
                const std::size_t chunk = std::min(bounce_bytes_, first.size_bytes - off);
                const std::size_t file_off =
                    static_cast<std::size_t>(first.file_offset_bytes) + off;
                const FilePlan plan = plan_read(file, file_off, chunk);
                std::byte* slot_buf = acquire_slot();
                const std::size_t base_off = fill_from_file(slot_buf, file, file_off, chunk, plan);
                CUDA_CHECK(cudaMemcpyAsync(dst + off, slot_buf + (file_off - base_off), chunk,
                                           cudaMemcpyHostToDevice, stream));
                submit_slot(stream);
                off += chunk;
            }
            ++i;
            continue;
        }

        std::size_t span_start = 0;
        std::size_t span_end = 0;
        const std::size_t j =
            coalesce_span(slices, order, i, bounce_bytes_, span_start, span_end);
        const std::size_t span_bytes = span_end - span_start;
        const os::MappedFile* file = first.file;
        const FilePlan plan = plan_read(file, span_start, span_bytes);
        std::byte* slot_buf = acquire_slot();
        const std::size_t base_off = fill_from_file(slot_buf, file, span_start, span_bytes, plan);
        bool queued = false;
        try {
            for (std::size_t k = i; k < j; ++k) {
                const UploadSlice& item = slices[order[k]];
                const std::size_t item_off = static_cast<std::size_t>(item.file_offset_bytes);
                CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, slot_buf + (item_off - base_off),
                                           item.size_bytes, cudaMemcpyHostToDevice, stream));
                queued = true;
            }
        } catch (...) {
            if (queued) record_or_sync_slot(stream);
            throw;
        }
        submit_slot(stream);
        i = j;
    }

    stats.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

void Uploader::read_host(void* dst_host, const os::MappedFile* file, uint64_t file_offset_bytes,
                         std::size_t size_bytes, const std::byte* host_src) {
    if (size_bytes == 0) return;
    const HostReadSlice item{file, file_offset_bytes, size_bytes, dst_host, host_src};
    read_host_batch(std::span<const HostReadSlice>(&item, 1));
}

void Uploader::read_host_batch(std::span<const HostReadSlice> copies) {
    const std::vector<std::size_t> order = sort_indices(copies);
    if (order.empty()) return;
    for (std::size_t i = 0; i < order.size();) {
        const HostReadSlice& first = copies[order[i]];
        if (first.file == nullptr) {
            run_copy(static_cast<std::byte*>(first.dst_host), first.host_src, first.size_bytes);
            ++i;
            continue;
        }
        if (first.size_bytes > k_host_bounce_bytes) {
            auto* dst = static_cast<std::byte*>(first.dst_host);
            const os::MappedFile* file = first.file;
            for (std::size_t off = 0; off < first.size_bytes;) {
                const std::size_t chunk = std::min(k_host_bounce_bytes, first.size_bytes - off);
                const std::size_t file_off =
                    static_cast<std::size_t>(first.file_offset_bytes) + off;
                read_host_chunk(dst + off, file, file_off, chunk,
                                plan_read(file, file_off, chunk));
                off += chunk;
            }
            ++i;
            continue;
        }

        std::size_t span_start = 0;
        std::size_t span_end = 0;
        const std::size_t j =
            coalesce_span(copies, order, i, k_host_bounce_bytes, span_start, span_end);
        const std::size_t span_bytes = span_end - span_start;
        const os::MappedFile* file = first.file;
        const FilePlan plan = plan_read(file, span_start, span_bytes);
        if (j == i + 1) {
            read_host_chunk(static_cast<std::byte*>(first.dst_host), file,
                            static_cast<std::size_t>(first.file_offset_bytes), first.size_bytes,
                            plan);
        } else if (plan.kind == JobKind::copy_warm) {
            for (std::size_t k = i; k < j; ++k) {
                const HostReadSlice& item = copies[order[k]];
                run_copy(static_cast<std::byte*>(item.dst_host), slice_ptr(item), item.size_bytes);
            }
        } else {
            std::byte* bounce = ensure_host_bounce();
            const std::size_t base_off = fill_from_file(bounce, file, span_start, span_bytes, plan);
            for (std::size_t k = i; k < j; ++k) {
                const HostReadSlice& item = copies[order[k]];
                const std::size_t item_off = static_cast<std::size_t>(item.file_offset_bytes);
                run_copy(static_cast<std::byte*>(item.dst_host), bounce + (item_off - base_off),
                         item.size_bytes);
            }
        }
        i = j;
    }
}

void Uploader::drain() noexcept {
    for (std::size_t i = 0; i < static_cast<std::size_t>(k_bounce_count); ++i) {
        if (in_flight_[i] && done_[i]) {
            done_[i].sync_noexcept();
            in_flight_[i] = false;
        }
    }
}

void Uploader::clear_gpu_buffers() noexcept {
    drain();
    for (std::size_t i = 0; i < static_cast<std::size_t>(k_bounce_count); ++i) {
        done_[i].reset();
        buf_[i].reset();
    }
    ready_ = false;
}

void Uploader::release_gpu() noexcept {
    clear_gpu_buffers();
    gpu_init_attempted_ = false;
}

void Uploader::run_slice(const Job& j, int tid, int nthreads) {
    const std::size_t t = static_cast<std::size_t>(tid);
    const std::size_t nt = static_cast<std::size_t>(nthreads);
    if (j.kind == JobKind::read_direct) {
        const std::size_t units = j.bytes / j.align;
        const std::size_t begin = ((units * t) / nt) * j.align;
        const std::size_t end =
            (tid + 1 == nthreads) ? j.bytes : ((units * (t + 1)) / nt) * j.align;
        if (end > begin) j.file->read_direct(j.file_off + begin, j.dst + begin, end - begin);
        return;
    }
    constexpr std::size_t k_line = 64;
    const std::size_t units = (j.bytes + k_line - 1) / k_line;
    const std::size_t begin = std::min(j.bytes, ((units * t) / nt) * k_line);
    const std::size_t end =
        (tid + 1 == nthreads) ? j.bytes : std::min(j.bytes, ((units * (t + 1)) / nt) * k_line);
    if (end <= begin) return;
    if (j.kind == JobKind::read_cached) {
        j.file->read_cached(j.file_off + begin, j.dst + begin, end - begin);
    } else {
        os::copy_stream(j.dst + begin, j.src + begin, end - begin);
    }
}

void Uploader::run_job(const Job& job) {
    if (job.bytes == 0) return;
    const std::size_t min_parallel =
        (job.kind == JobKind::copy_warm) ? k_parallel_min_bytes : k_min_chunk_bytes;
    if (job.bytes < min_parallel || workers_.empty()) {
        run_slice(job, 0, 1);
        return;
    }
    {
        std::lock_guard lock(mu_);
        job_ = job;
        job_err_ = nullptr;
        pending_ = threads_ - 1;
        ++gen_;
    }
    cv_.notify_all();
    std::exception_ptr main_err;
    try {
        run_slice(job, 0, threads_);
    } catch (...) {
        main_err = std::current_exception();
    }
    std::exception_ptr worker_err;
    {
        std::unique_lock lock(mu_);
        done_cv_.wait(lock, [this] { return pending_ == 0; });
        worker_err = std::exchange(job_err_, nullptr);
    }
    if (main_err) std::rethrow_exception(main_err);
    if (worker_err) std::rethrow_exception(worker_err);
}

void Uploader::worker_loop(int tid) {
    uint64_t seen = 0;
    for (;;) {
        Job j{};
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
            j = job_;
        }
        std::exception_ptr err;
        try {
            run_slice(j, tid, threads_);
        } catch (...) {
            err = std::current_exception();
        }
        std::lock_guard lock(mu_);
        if (err && !job_err_) job_err_ = err;
        if (--pending_ == 0) done_cv_.notify_one();
    }
}

void Uploader::stop_workers() noexcept {
    {
        std::lock_guard lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
}

}  // namespace seppia::cuda
