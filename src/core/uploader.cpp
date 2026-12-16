#include "core/uploader.h"

#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace seppia::cuda {
namespace {

constexpr std::size_t k_conv_staging_headroom_bytes = std::size_t{64} << 20;

struct AlignedStagingGuard {
    std::byte* ptr = nullptr;
    AlignedStagingGuard(std::size_t bytes, std::size_t align)
        : ptr(static_cast<std::byte*>(os::alloc_aligned(bytes, align))) {}
    ~AlignedStagingGuard() noexcept { os::free_aligned(ptr); }
    AlignedStagingGuard(const AlignedStagingGuard&) = delete;
    AlignedStagingGuard& operator=(const AlignedStagingGuard&) = delete;
};

struct ExecSlotSync {
    std::vector<DeviceStream> devices;
    std::unordered_map<int, std::size_t> dev_to_idx;
    std::vector<std::array<Event, Uploader::k_bounce_count>> events;
    std::array<std::vector<bool>, Uploader::k_bounce_count> in_flight;
    int slot = 0;

    explicit ExecSlotSync(std::span<const DeviceStream> ds) : devices(ds.begin(), ds.end()) {
        dev_to_idx.reserve(devices.size());
        events.resize(devices.size());
        for (int s = 0; s < Uploader::k_bounce_count; ++s) {
            in_flight[static_cast<std::size_t>(s)].assign(devices.size(), false);
        }
        for (std::size_t i = 0; i < devices.size(); ++i) {
            if (!dev_to_idx.emplace(devices[i].device_id, i).second) {
                throw std::invalid_argument("cuda::Uploader::execute: duplicate device_id");
            }
            DeviceGuard guard(devices[i].device_id);
            for (int s = 0; s < Uploader::k_bounce_count; ++s) {
                events[i][static_cast<std::size_t>(s)] = Event::create(cudaEventDisableTiming);
            }
        }
    }

    ~ExecSlotSync() noexcept {
        for (int s = 0; s < Uploader::k_bounce_count; ++s) {
            const auto su = static_cast<std::size_t>(s);
            for (std::size_t d = 0; d < devices.size(); ++d) {
                if (in_flight[su][d] && events[d][su]) {
                    drain_teardown(events[d][su]);
                    in_flight[su][d] = false;
                }
            }
        }
    }

    ExecSlotSync(const ExecSlotSync&) = delete;
    ExecSlotSync& operator=(const ExecSlotSync&) = delete;

    std::size_t index_of(int dev_id) const {
        const auto it = dev_to_idx.find(dev_id);
        if (it == dev_to_idx.end()) {
            throw std::invalid_argument("cuda::Uploader::execute: missing device_id in device_streams");
        }
        return it->second;
    }

    void wait_slot(int s) {
        const auto su = static_cast<std::size_t>(s);
        for (std::size_t d = 0; d < devices.size(); ++d) {
            if (in_flight[su][d]) {
                sync_stage(events[d][su]);
                in_flight[su][d] = false;
            }
        }
    }

    void record_slot(int s, const std::vector<bool>& touched) {
        const auto su = static_cast<std::size_t>(s);
        bool any = false;
        for (std::size_t d = 0; d < devices.size(); ++d) {
            if (!touched[d]) continue;
            any = true;
            try {
                DeviceGuard guard(devices[d].device_id);
                events[d][su].record(devices[d].stream);
                in_flight[su][d] = true;
            } catch (...) {
                drain_teardown(devices[d].stream);
                in_flight[su][d] = false;
                throw;
            }
        }
        if (any) slot ^= 1;
    }

    void drain_all_streams() {
        for (const DeviceStream& ds : devices) {
            DeviceGuard guard(ds.device_id);
            sync_setup(ds.stream);
        }
        for (int s = 0; s < Uploader::k_bounce_count; ++s) {
            std::fill(in_flight[static_cast<std::size_t>(s)].begin(),
                      in_flight[static_cast<std::size_t>(s)].end(), false);
        }
    }
};

}  // namespace

Uploader::Uploader(std::size_t bounce_bytes, int reader_threads)
    : bounce_bytes_(std::max(bounce_bytes, k_min_chunk_bytes)),
      threads_(std::clamp(reader_threads, 1, 32)) {
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw > 0) threads_ = std::min(threads_, static_cast<int>(hw));
    if (threads_ <= 1) return;
    workers_.reserve(static_cast<std::size_t>(threads_ - 1));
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
        }
    } catch (const std::exception&) {
        return fail("pinned_alloc_failed", true);
    }
    ready_ = true;
    return true;
}

std::byte* Uploader::ensure_host_bounce() {
    if (host_bounce_ == nullptr) {
        host_bounce_alloc_bytes_ =
            std::max(bounce_bytes_, k_host_bounce_bytes) + 2 * k_direct_align_bytes;
        host_bounce_ = static_cast<std::byte*>(os::alloc_host(host_bounce_alloc_bytes_));
    }
    return host_bounce_;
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
        return {JobKind::read_cached, 0, false};
    }
    if (file->is_cached(file_off, bytes)) {
        return {file->prefers_cached_read() ? JobKind::read_cached : JobKind::copy_warm, 0, false};
    }
    if (file->prefers_cached_read_cold()) {
        return {JobKind::read_cached, 0, false};
    }
    const std::size_t align = file->direct_align_bytes();
    if (align > 0 && align <= k_direct_align_bytes && math::is_pow2(align)) {
        return {JobKind::read_direct, align, true};
    }
    return {file->prefers_cached_read() ? JobKind::read_cached : JobKind::copy_warm, 0, true};
}

Uploader::FillResult Uploader::fill_from_file(std::byte* dst, const os::MappedFile* file,
                                              std::size_t span_start, std::size_t span_bytes,
                                              FilePlan plan, bool release_pages) {
    FillResult res{};
    if (plan.kind == JobKind::read_direct) {
        const std::size_t aligned_off = span_start & ~(plan.align - 1);
        const std::size_t read_len =
            math::align_up((span_start - aligned_off) + span_bytes, plan.align);
        run_direct(dst, file, aligned_off, read_len, plan.align);
        res.base_off = aligned_off;
        if (file->direct_align_bytes() == 0) {
            res.fell_back_buffered = true;
            perf::state().note_engine("loader_buffered_io", "direct_io_unavailable");
            if (release_pages) file->advise_dontneed(span_start, span_bytes);
        } else {
            res.used_direct = true;
        }
        return res;
    }
    if (plan.kind == JobKind::read_cached) {
        run_cached(dst, file, span_start, span_bytes);
    } else {
        run_copy(dst, file->data() + span_start, span_bytes);
    }
    res.base_off = span_start;
    if (plan.is_cold) {
        res.fell_back_buffered = true;
        perf::state().note_engine("loader_buffered_io", "direct_io_unavailable");
        if (release_pages) file->advise_dontneed(span_start, span_bytes);
    }
    return res;
}

LoadPlanResult Uploader::execute(const load::CompiledLoadPlan& compiled,
                                 std::span<const DeviceStream> device_streams,
                                 bool release_pages, bool release_staging_after) {
    perf::Range range("uploader::execute");
    const auto t0 = std::chrono::steady_clock::now();

    LoadPlanResult out{};
    out.plan = compiled.stats;

    bool has_device_work = false;
    for (const load::LoadItem& it : compiled.primary_items) {
        if (it.dst_kind == load::DstKind::device) has_device_work = true;
    }
    for (const load::LoadItem& it : compiled.host_src_items) {
        if (it.dst_kind == load::DstKind::device) has_device_work = true;
    }
    for (const load::ReuseCopy& rc : compiled.reuse_copies) {
        if (rc.kind != load::CopyKind::host_to_host) has_device_work = true;
    }

    if (!has_device_work) {
        if (!device_streams.empty()) {
            std::unordered_map<int, std::size_t> seen;
            for (const DeviceStream& ds : device_streams) {
                if (!seen.emplace(ds.device_id, 1).second) {
                    throw std::invalid_argument("cuda::Uploader::execute: duplicate device_id");
                }
            }
        }
        const load::HostExecResult hr = load::execute_host(compiled, threads_, release_pages);
        out.upload.bytes = static_cast<std::size_t>(hr.bytes);
        out.upload.elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        out.used_direct_io = hr.used_direct_io;
        out.fell_back_to_buffered = hr.fell_back_to_buffered;
        if (release_staging_after) release_gpu();
        return out;
    }

    ExecSlotSync sync(device_streams);
    for (const load::LoadItem& it : compiled.primary_items) {
        if (it.dst_kind == load::DstKind::device) (void)sync.index_of(it.device_id);
    }
    for (const load::LoadItem& it : compiled.host_src_items) {
        if (it.dst_kind == load::DstKind::device) (void)sync.index_of(it.device_id);
    }
    for (const load::ReuseCopy& rc : compiled.reuse_copies) {
        if (rc.kind == load::CopyKind::host_to_device) {
            (void)sync.index_of(rc.dst_device_id);
        } else if (rc.kind == load::CopyKind::device_to_device) {
            (void)sync.index_of(rc.src_device_id);
            (void)sync.index_of(rc.dst_device_id);
        }
    }

    const bool pinned_ok = ensure_gpu();
    const std::size_t cap_bytes = pinned_ok ? bounce_bytes_ : std::max(bounce_bytes_, k_host_bounce_bytes);

    auto acquire_buf = [&]() -> std::byte* {
        if (pinned_ok) {
            sync.wait_slot(sync.slot);
            return buf_[static_cast<std::size_t>(sync.slot)].data();
        }
        return ensure_host_bounce();
    };

    auto commit_slot = [&](const std::vector<bool>& touched) {
        if (pinned_ok) {
            sync.record_slot(sync.slot, touched);
            return;
        }
        for (std::size_t d = 0; d < sync.devices.size(); ++d) {
            if (!touched[d]) continue;
            DeviceGuard guard(sync.devices[d].device_id);
            sync_setup(sync.devices[d].stream);
        }
    };

    auto h2d_async = [&](int dev_id, void* dst_dev, const void* src_host, std::size_t bytes,
                         std::vector<bool>& touched) {
        const std::size_t didx = sync.index_of(dev_id);
        DeviceGuard guard(sync.devices[didx].device_id);
        CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice,
                                   sync.devices[didx].stream));
        touched[didx] = true;
    };

    auto stage_device_conv_and_copy = [&](int dev_id, void* dst_dev, const void* src_host,
                                          std::size_t bytes, const load::ConvertFn& conv_fn) {
        if (bytes <= cap_bytes) {
            std::byte* slot_buf = acquire_buf();
            conv_fn(slot_buf, src_host, bytes);
            std::vector<bool> touched(sync.devices.size(), false);
            h2d_async(dev_id, dst_dev, slot_buf, bytes, touched);
            commit_slot(touched);
            return;
        }
        if (!os::has_ram_headroom(bytes, k_conv_staging_headroom_bytes)) {
            throw std::runtime_error(
                "cuda::Uploader::execute: insufficient host RAM for oversized conversion staging");
        }
        AlignedStagingGuard tmp(bytes, k_direct_align_bytes);
        conv_fn(tmp.ptr, src_host, bytes);
        auto* dst_b = static_cast<std::byte*>(dst_dev);
        for (std::size_t off = 0; off < bytes;) {
            const std::size_t chunk = std::min(cap_bytes, bytes - off);
            std::byte* slot_buf = acquire_buf();
            run_copy(slot_buf, tmp.ptr + off, chunk);
            std::vector<bool> touched(sync.devices.size(), false);
            h2d_async(dev_id, dst_b + off, slot_buf, chunk, touched);
            commit_slot(touched);
            off += chunk;
        }
    };

    for (const load::LoadItem& item : compiled.host_src_items) {
        if (item.bytes == 0) continue;
        if (item.dst_kind == load::DstKind::host) {
            if (item.conv_fn) {
                item.conv_fn(item.dst, item.host_src, item.bytes);
            } else {
                run_copy(static_cast<std::byte*>(item.dst), item.host_src, item.bytes);
            }
        } else if (item.conv_fn) {
            stage_device_conv_and_copy(item.device_id, item.dst, item.host_src, item.bytes,
                                       item.conv_fn);
        } else {
            auto* dst_b = static_cast<std::byte*>(item.dst);
            for (std::size_t off = 0; off < item.bytes;) {
                const std::size_t chunk = std::min(cap_bytes, item.bytes - off);
                std::byte* slot_buf = acquire_buf();
                run_copy(slot_buf, item.host_src + off, chunk);
                std::vector<bool> touched(sync.devices.size(), false);
                h2d_async(item.device_id, dst_b + off, slot_buf, chunk, touched);
                commit_slot(touched);
                off += chunk;
            }
        }
        out.upload.bytes += item.bytes;
    }

    for (const load::CoalescedSpan& sp : compiled.spans) {
        const os::MappedFile* file = sp.file;
        const std::size_t span_start = static_cast<std::size_t>(sp.start_offset);
        const std::size_t span_bytes = static_cast<std::size_t>(sp.end_offset - sp.start_offset);

        const bool fits_slot = sp.direct.aligned_bytes <= cap_bytes;
        if (!fits_slot) {
            for (const std::size_t idx : sp.item_indices) {
                const load::LoadItem& item = compiled.primary_items[idx];
                if (!item.conv_fn) {
                    auto* dst_b = static_cast<std::byte*>(item.dst);
                    for (std::size_t off = 0; off < item.bytes;) {
                        const std::size_t chunk = std::min(cap_bytes, item.bytes - off);
                        const std::size_t foff = static_cast<std::size_t>(item.file_offset) + off;
                        const FilePlan fp = plan_read(file, foff, chunk);
                        std::byte* slot_buf = acquire_buf();
                        const FillResult fr =
                            fill_from_file(slot_buf, file, foff, chunk, fp, release_pages);
                        if (fr.used_direct) out.used_direct_io = true;
                        if (fr.fell_back_buffered) out.fell_back_to_buffered = true;
                        const std::byte* src_ptr = slot_buf + (foff - fr.base_off);
                        if (item.dst_kind == load::DstKind::host) {
                            run_copy(dst_b + off, src_ptr, chunk);
                        } else {
                            std::vector<bool> touched(sync.devices.size(), false);
                            h2d_async(item.device_id, dst_b + off, src_ptr, chunk, touched);
                            commit_slot(touched);
                        }
                        off += chunk;
                    }
                    out.upload.bytes += item.bytes;
                } else {
                    const load::DirectWindow dw = load::align_direct_window(
                        item.file_offset, item.bytes, file->size(), k_direct_align_bytes);
                    const std::size_t need = static_cast<std::size_t>(dw.aligned_bytes);
                    if (!os::has_ram_headroom(need, k_conv_staging_headroom_bytes)) {
                        throw std::runtime_error(
                            "cuda::Uploader::execute: insufficient host RAM for oversized item");
                    }
                    AlignedStagingGuard raw_buf(need, k_direct_align_bytes);
                    const FilePlan fp =
                        plan_read(file, static_cast<std::size_t>(item.file_offset), item.bytes);
                    const FillResult fr =
                        fill_from_file(raw_buf.ptr, file, static_cast<std::size_t>(item.file_offset),
                                       item.bytes, fp, release_pages);
                    if (fr.used_direct) out.used_direct_io = true;
                    if (fr.fell_back_buffered) out.fell_back_to_buffered = true;
                    const std::byte* src_ptr =
                        raw_buf.ptr + (static_cast<std::size_t>(item.file_offset) - fr.base_off);
                    if (item.dst_kind == load::DstKind::host) {
                        item.conv_fn(item.dst, src_ptr, item.bytes);
                    } else {
                        stage_device_conv_and_copy(item.device_id, item.dst, src_ptr, item.bytes,
                                                   item.conv_fn);
                    }
                    out.upload.bytes += item.bytes;
                }
            }
            continue;
        }

        const FilePlan fp = plan_read(file, span_start, span_bytes);
        std::byte* slot_buf = acquire_buf();
        const FillResult fr =
            fill_from_file(slot_buf, file, span_start, span_bytes, fp, release_pages);
        if (fr.used_direct) out.used_direct_io = true;
        if (fr.fell_back_buffered) out.fell_back_to_buffered = true;

        std::vector<bool> touched(sync.devices.size(), false);
        std::vector<std::size_t> deferred_dev_convs;
        for (const std::size_t idx : sp.item_indices) {
            const load::LoadItem& item = compiled.primary_items[idx];
            const std::byte* src_ptr =
                slot_buf + (static_cast<std::size_t>(item.file_offset) - fr.base_off);
            if (item.dst_kind == load::DstKind::host) {
                if (item.conv_fn) {
                    item.conv_fn(item.dst, src_ptr, item.bytes);
                } else {
                    run_copy(static_cast<std::byte*>(item.dst), src_ptr, item.bytes);
                }
                out.upload.bytes += item.bytes;
            } else if (!item.conv_fn) {
                h2d_async(item.device_id, item.dst, src_ptr, item.bytes, touched);
                out.upload.bytes += item.bytes;
            } else {
                deferred_dev_convs.push_back(idx);
            }
        }

        if (!deferred_dev_convs.empty()) {
            std::vector<std::vector<std::byte>> saved_raw;
            saved_raw.reserve(deferred_dev_convs.size());
            for (const std::size_t idx : deferred_dev_convs) {
                const load::LoadItem& item = compiled.primary_items[idx];
                const std::byte* src_ptr =
                    slot_buf + (static_cast<std::size_t>(item.file_offset) - fr.base_off);
                std::vector<std::byte> copy(item.bytes);
                std::memcpy(copy.data(), src_ptr, item.bytes);
                saved_raw.push_back(std::move(copy));
            }
            commit_slot(touched);
            for (std::size_t k = 0; k < deferred_dev_convs.size(); ++k) {
                const load::LoadItem& item = compiled.primary_items[deferred_dev_convs[k]];
                stage_device_conv_and_copy(item.device_id, item.dst, saved_raw[k].data(),
                                           item.bytes, item.conv_fn);
                out.upload.bytes += item.bytes;
            }
        } else {
            commit_slot(touched);
        }
    }

    sync.drain_all_streams();

    for (const load::HookFn& hook : compiled.after_reads_hooks) {
        if (hook) hook();
    }

    for (const load::ReuseCopy& rc : compiled.reuse_copies) {
        if (rc.bytes == 0) continue;
        if (rc.kind == load::CopyKind::host_to_host) {
            if (rc.conv_fn) {
                rc.conv_fn(rc.dst, rc.src, rc.bytes);
            } else {
                run_copy(static_cast<std::byte*>(rc.dst), static_cast<const std::byte*>(rc.src),
                         rc.bytes);
            }
        } else if (rc.kind == load::CopyKind::host_to_device) {
            if (rc.conv_fn) {
                stage_device_conv_and_copy(rc.dst_device_id, rc.dst, rc.src, rc.bytes, rc.conv_fn);
            } else {
                const std::size_t didx = sync.index_of(rc.dst_device_id);
                DeviceGuard guard(sync.devices[didx].device_id);
                CUDA_CHECK(cudaMemcpyAsync(rc.dst, rc.src, rc.bytes, cudaMemcpyHostToDevice,
                                           sync.devices[didx].stream));
            }
        } else {
            const std::size_t dst_idx = sync.index_of(rc.dst_device_id);
            DeviceGuard guard(sync.devices[dst_idx].device_id);
            if (rc.src_device_id == rc.dst_device_id) {
                CUDA_CHECK(cudaMemcpyAsync(rc.dst, rc.src, rc.bytes, cudaMemcpyDeviceToDevice,
                                           sync.devices[dst_idx].stream));
            } else {
                CUDA_CHECK(cudaMemcpyPeerAsync(rc.dst, rc.dst_device_id, rc.src, rc.src_device_id,
                                               rc.bytes, sync.devices[dst_idx].stream));
            }
        }
        out.upload.bytes += rc.bytes;
    }

    sync.drain_all_streams();

    if (release_staging_after) release_gpu();

    out.upload.elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

LoadPlanResult Uploader::execute(const load::LoadPlan& plan, Stream stream, int device_id,
                                 bool release_pages, bool release_staging_after) {
    const load::CompiledLoadPlan compiled =
        plan.compile(k_coalesce_gap_bytes, bounce_bytes_, k_direct_align_bytes);
    const DeviceStream ds{device_id, stream};
    return execute(compiled, std::span<const DeviceStream>(&ds, 1), release_pages,
                   release_staging_after);
}

UploadStats Uploader::upload(std::span<const UploadSlice> slices, Stream stream) {
    perf::Range range("uploader::upload");
    int dev_id = 0;
    CUDA_CHECK(cudaGetDevice(&dev_id));

    load::LoadPlan plan;
    for (const UploadSlice& s : slices) {
        if (s.size_bytes == 0) continue;
        if (s.dst_dev == nullptr) {
            throw std::invalid_argument("cuda::Uploader::upload: null device destination");
        }
        if (s.file == nullptr && s.host_src == nullptr) {
            throw std::invalid_argument("cuda::Uploader::upload: slice needs file or host_src");
        }
        plan.add_device(s.file, s.file_offset_bytes, s.size_bytes, s.dst_dev, dev_id, {},
                        s.host_src);
    }
    if (plan.empty()) return UploadStats{};
    return execute(plan, stream, dev_id, false, false).upload;
}

void Uploader::read_host(void* dst_host, const os::MappedFile* file, uint64_t file_offset_bytes,
                         std::size_t size_bytes, const std::byte* host_src) {
    if (size_bytes == 0) return;
    const HostReadSlice item{file, file_offset_bytes, size_bytes, dst_host, host_src};
    read_host_batch(std::span<const HostReadSlice>(&item, 1));
}

void Uploader::read_host_batch(std::span<const HostReadSlice> copies) {
    load::LoadPlan plan;
    for (const HostReadSlice& c : copies) {
        if (c.size_bytes == 0) continue;
        plan.add_host(c.file, c.file_offset_bytes, c.size_bytes, c.dst_host, {}, c.host_src);
    }
    if (plan.empty()) return;
    const load::CompiledLoadPlan compiled =
        plan.compile(k_coalesce_gap_bytes, k_host_bounce_bytes, k_direct_align_bytes);
    (void)load::execute_host(compiled, threads_, false);
}

void Uploader::drain() noexcept {}

void Uploader::clear_gpu_buffers() noexcept {
    for (std::size_t i = 0; i < static_cast<std::size_t>(k_bounce_count); ++i) {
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
