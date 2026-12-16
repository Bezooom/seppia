#include "core/load_plan.h"

#include "core/math.h"
#include "core/perf.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace seppia::load {
namespace {

constexpr std::size_t k_host_chunk_bytes = std::size_t{16} << 20;
constexpr std::size_t k_direct_align_cap_bytes = 4096;
constexpr std::size_t k_parallel_direct_min_bytes = std::size_t{256} << 10;
constexpr std::size_t k_parallel_warm_min_bytes = std::size_t{4} << 20;
constexpr std::size_t k_conv_ram_headroom_bytes = std::size_t{64} << 20;

struct ReuseKey {
    const os::MappedFile* file = nullptr;
    uint64_t offset = 0;
    std::size_t bytes = 0;

    bool operator<(const ReuseKey& o) const noexcept {
        return std::tie(file, offset, bytes) < std::tie(o.file, o.offset, o.bytes);
    }
};

struct AlignedScratch {
    std::byte* ptr = nullptr;
    std::size_t bytes = 0;

    AlignedScratch(std::size_t n_bytes, std::size_t align)
        : ptr(static_cast<std::byte*>(os::alloc_aligned(n_bytes, align))), bytes(n_bytes) {}
    ~AlignedScratch() noexcept { os::free_aligned(ptr); }
    AlignedScratch(const AlignedScratch&) = delete;
    AlignedScratch& operator=(const AlignedScratch&) = delete;
};

bool is_direct_dst_aligned(const void* dst, uint64_t file_off, std::size_t bytes,
                           std::size_t align) noexcept {
    if (align == 0 || !math::is_pow2(align)) return false;
    const std::size_t mask = align - 1;
    return (reinterpret_cast<std::uintptr_t>(dst) & mask) == 0 && (file_off & mask) == 0 &&
           (bytes & mask) == 0;
}

template <class SliceFn>
void run_parallel_slices(int threads, std::size_t total_units, SliceFn&& fn) {
    const int n_workers = std::clamp(threads, 1, 32);
    if (n_workers <= 1 || total_units <= 1) {
        fn(0, 1);
        return;
    }
    const int active = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(n_workers),
                                                              total_units));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(active - 1));
    std::vector<std::exception_ptr> errs(static_cast<std::size_t>(active));

    auto join_pool = [&]() noexcept {
        for (std::thread& t : pool) {
            if (t.joinable()) t.join();
        }
    };

    try {
        for (int tid = 1; tid < active; ++tid) {
            pool.emplace_back([&, tid, active] {
                try {
                    fn(tid, active);
                } catch (...) {
                    errs[static_cast<std::size_t>(tid)] = std::current_exception();
                }
            });
        }
        try {
            fn(0, active);
        } catch (...) {
            errs[0] = std::current_exception();
        }
    } catch (...) {
        join_pool();
        throw;
    }
    join_pool();
    for (std::exception_ptr& e : errs) {
        if (e) std::rethrow_exception(e);
    }
}

void read_direct_parallel(const os::MappedFile* file, uint64_t aligned_off, std::byte* dst,
                          std::size_t aligned_bytes, std::size_t align, int threads) {
    if (aligned_bytes == 0) return;
    const std::size_t units = aligned_bytes / align;
    if (aligned_bytes < k_parallel_direct_min_bytes || threads <= 1 || units <= 1) {
        file->read_direct(static_cast<std::size_t>(aligned_off), dst, aligned_bytes);
        return;
    }
    run_parallel_slices(threads, units, [&](int tid, int nt) {
        const std::size_t t = static_cast<std::size_t>(tid);
        const std::size_t n = static_cast<std::size_t>(nt);
        const std::size_t begin = ((units * t) / n) * align;
        const std::size_t end = (tid + 1 == nt) ? aligned_bytes : ((units * (t + 1)) / n) * align;
        if (end > begin) {
            file->read_direct(static_cast<std::size_t>(aligned_off + begin), dst + begin,
                              end - begin);
        }
    });
}

void read_buffered_parallel(const os::MappedFile* file, uint64_t offset, std::byte* dst,
                            std::size_t bytes, bool use_read_cached, int threads) {
    if (bytes == 0) return;
    const std::size_t min_par =
        use_read_cached ? k_parallel_direct_min_bytes : k_parallel_warm_min_bytes;
    constexpr std::size_t k_line = 64;
    const std::size_t units = (bytes + k_line - 1) / k_line;
    if (bytes < min_par || threads <= 1 || units <= 1) {
        if (use_read_cached) {
            file->read_cached(static_cast<std::size_t>(offset), dst, bytes);
        } else {
            os::copy_stream(dst, file->data() + offset, bytes);
        }
        return;
    }
    run_parallel_slices(threads, units, [&](int tid, int nt) {
        const std::size_t t = static_cast<std::size_t>(tid);
        const std::size_t n = static_cast<std::size_t>(nt);
        const std::size_t begin = std::min(bytes, ((units * t) / n) * k_line);
        const std::size_t end =
            (tid + 1 == nt) ? bytes : std::min(bytes, ((units * (t + 1)) / n) * k_line);
        if (end <= begin) return;
        if (use_read_cached) {
            file->read_cached(static_cast<std::size_t>(offset + begin), dst + begin, end - begin);
        } else {
            os::copy_stream(dst + begin, file->data() + offset + begin, end - begin);
        }
    });
}

struct ReadOutcome {
    uint64_t base_offset = 0;
    bool used_direct = false;
    bool fell_back_buffered = false;
};

ReadOutcome read_window_into_buffer(const os::MappedFile* file, uint64_t start_off,
                                    std::size_t span_bytes, std::byte* aligned_buf, int threads,
                                    bool release_pages) {
    ReadOutcome out{};
    const bool cached = file->is_cached(static_cast<std::size_t>(start_off), span_bytes);
    const bool prefer_cached_cold = file->prefers_cached_read_cold();

    if (cached) {
        read_buffered_parallel(file, start_off, aligned_buf, span_bytes,
                               file->prefers_cached_read(), threads);
        out.base_offset = start_off;
        return out;
    }

    if (prefer_cached_cold) {
        read_buffered_parallel(file, start_off, aligned_buf, span_bytes, true, threads);
        out.base_offset = start_off;
        return out;
    }

    const std::size_t align_before = file->direct_align_bytes();
    if (align_before > 0 && align_before <= k_direct_align_cap_bytes && math::is_pow2(align_before)) {
        const DirectWindow win =
            align_direct_window(start_off, span_bytes, file->size(), align_before);
        read_direct_parallel(file, win.aligned_offset, aligned_buf,
                             static_cast<std::size_t>(win.aligned_bytes), align_before, threads);
        out.base_offset = win.aligned_offset;
        if (file->direct_align_bytes() == 0) {
            out.fell_back_buffered = true;
            perf::state().note_engine("loader_buffered_io", "direct_io_unavailable");
            if (release_pages) {
                file->advise_dontneed(static_cast<std::size_t>(start_off), span_bytes);
            }
        } else {
            out.used_direct = true;
        }
        return out;
    }

    read_buffered_parallel(file, start_off, aligned_buf, span_bytes, file->prefers_cached_read(),
                           threads);
    out.base_offset = start_off;
    out.fell_back_buffered = true;
    perf::state().note_engine("loader_buffered_io", "direct_io_unavailable");
    if (release_pages) {
        file->advise_dontneed(static_cast<std::size_t>(start_off), span_bytes);
    }
    return out;
}

}  // namespace

void LoadPlan::add_host(const os::MappedFile* file, uint64_t file_offset, std::size_t bytes,
                        void* dst_host, ConvertFn conv_fn, const std::byte* host_src) {
    items_.push_back(LoadItem{
        .file = file,
        .file_offset = file_offset,
        .bytes = bytes,
        .dst_kind = DstKind::host,
        .dst = dst_host,
        .device_id = 0,
        .host_src = host_src,
        .conv_fn = std::move(conv_fn),
        .allow_reuse = false,
    });
}

void LoadPlan::add_device(const os::MappedFile* file, uint64_t file_offset, std::size_t bytes,
                          void* dst_dev, int device_id, ConvertFn conv_fn,
                          const std::byte* host_src) {
    items_.push_back(LoadItem{
        .file = file,
        .file_offset = file_offset,
        .bytes = bytes,
        .dst_kind = DstKind::device,
        .dst = dst_dev,
        .device_id = device_id,
        .host_src = host_src,
        .conv_fn = std::move(conv_fn),
        .allow_reuse = false,
    });
}

void LoadPlan::append_reusing(LoadItem item) {
    item.allow_reuse = true;
    items_.push_back(std::move(item));
}

void LoadPlan::after_reads(HookFn hook) {
    if (hook) hooks_.push_back(std::move(hook));
}

DirectWindow align_direct_window(uint64_t offset, uint64_t bytes, uint64_t file_size,
                                 std::size_t align_bytes) {
    if (align_bytes == 0 || !math::is_pow2(align_bytes)) {
        throw std::invalid_argument("align_direct_window: align_bytes must be a positive power of two");
    }
    if (offset > file_size || bytes > file_size - offset) {
        throw std::out_of_range("align_direct_window: range exceeds file size");
    }
    const uint64_t align = static_cast<uint64_t>(align_bytes);
    const uint64_t mask = align - 1ULL;
    const uint64_t aligned_offset = offset & ~mask;
    const uint64_t head_pad = offset - aligned_offset;
    if (bytes == 0) {
        return DirectWindow{aligned_offset, 0, 0, head_pad};
    }
    const uint64_t end_raw = offset + bytes;
    if (end_raw > std::numeric_limits<uint64_t>::max() - mask) {
        throw std::overflow_error("align_direct_window: aligned end overflows uint64_t");
    }
    const uint64_t aligned_end = (end_raw + mask) & ~mask;
    const uint64_t aligned_bytes = aligned_end - aligned_offset;
    const uint64_t valid_bytes = std::min<uint64_t>(aligned_bytes, file_size - aligned_offset);
    return DirectWindow{aligned_offset, aligned_bytes, valid_bytes, head_pad};
}

CompiledLoadPlan LoadPlan::compile(std::size_t coalesce_gap_bytes, std::size_t max_span_bytes,
                                   std::size_t direct_align_bytes) const {
    if (direct_align_bytes == 0 || !math::is_pow2(direct_align_bytes)) {
        throw std::invalid_argument("LoadPlan::compile: direct_align_bytes must be a power of two");
    }
    if (max_span_bytes < direct_align_bytes) {
        throw std::invalid_argument(
            "LoadPlan::compile: max_span_bytes must be >= direct_align_bytes");
    }

    CompiledLoadPlan out{};
    out.after_reads_hooks = hooks_;

    std::vector<LoadItem> file_items;
    file_items.reserve(items_.size());

    for (const LoadItem& item : items_) {
        if (item.bytes == 0) continue;
        if (item.dst == nullptr) {
            throw std::invalid_argument("LoadPlan::compile: null destination pointer");
        }
        if (item.file == nullptr && item.host_src == nullptr) {
            throw std::invalid_argument("LoadPlan::compile: item requires file or host_src");
        }
        if (item.dst_kind == DstKind::device && item.device_id < 0) {
            throw std::invalid_argument("LoadPlan::compile: negative device_id");
        }
        if (item.file != nullptr) {
            const uint64_t fsz = static_cast<uint64_t>(item.file->size());
            if (item.file_offset > fsz || item.bytes > fsz - item.file_offset) {
                throw std::out_of_range("LoadPlan::compile: file range exceeds mapped file size");
            }
            file_items.push_back(item);
        } else {
            out.host_src_items.push_back(item);
        }
        ++out.stats.total_items;
        out.stats.logical_bytes += static_cast<uint64_t>(item.bytes);
    }

    std::map<ReuseKey, std::vector<std::size_t>> reuse_groups;
    std::vector<bool> grouped(file_items.size(), false);
    for (std::size_t i = 0; i < file_items.size(); ++i) {
        const LoadItem& it = file_items[i];
        if (!it.allow_reuse) continue;
        reuse_groups[ReuseKey{it.file, it.file_offset, it.bytes}].push_back(i);
        grouped[i] = true;
    }

    for (std::size_t i = 0; i < file_items.size(); ++i) {
        if (!grouped[i]) out.primary_items.push_back(file_items[i]);
    }

    for (const auto& [key, indices] : reuse_groups) {
        (void)key;
        std::size_t chosen = indices.size();
        for (std::size_t k = 0; k < indices.size(); ++k) {
            const LoadItem& it = file_items[indices[k]];
            if (it.dst_kind == DstKind::host && !it.conv_fn) {
                chosen = k;
                break;
            }
        }
        if (chosen == indices.size()) {
            for (std::size_t k = 0; k < indices.size(); ++k) {
                const LoadItem& it = file_items[indices[k]];
                if (!it.conv_fn) {
                    chosen = k;
                    break;
                }
            }
        }

        if (chosen == indices.size()) {
            for (const std::size_t idx : indices) {
                out.primary_items.push_back(file_items[idx]);
            }
            continue;
        }

        const LoadItem& primary = file_items[indices[chosen]];
        out.primary_items.push_back(primary);

        for (std::size_t k = 0; k < indices.size(); ++k) {
            if (k == chosen) continue;
            const LoadItem& cur = file_items[indices[k]];

            if (primary.dst_kind == DstKind::host) {
                const CopyKind ck = (cur.dst_kind == DstKind::host) ? CopyKind::host_to_host
                                                                    : CopyKind::host_to_device;
                out.reuse_copies.push_back(ReuseCopy{
                    .kind = ck,
                    .src = primary.dst,
                    .src_device_id = 0,
                    .dst = cur.dst,
                    .dst_device_id = cur.dst_kind == DstKind::device ? cur.device_id : 0,
                    .bytes = cur.bytes,
                    .conv_fn = cur.conv_fn,
                });
                out.stats.saved_dedup_bytes += static_cast<uint64_t>(cur.bytes);
            } else {
                if (cur.dst_kind == DstKind::device && !cur.conv_fn) {
                    out.reuse_copies.push_back(ReuseCopy{
                        .kind = CopyKind::device_to_device,
                        .src = primary.dst,
                        .src_device_id = primary.device_id,
                        .dst = cur.dst,
                        .dst_device_id = cur.device_id,
                        .bytes = cur.bytes,
                        .conv_fn = {},
                    });
                    out.stats.saved_dedup_bytes += static_cast<uint64_t>(cur.bytes);
                } else {
                    out.primary_items.push_back(cur);
                }
            }
        }
    }

    std::vector<std::size_t> order(out.primary_items.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const LoadItem& la = out.primary_items[a];
        const LoadItem& lb = out.primary_items[b];
        return std::tie(la.file, la.file_offset, la.bytes) <
               std::tie(lb.file, lb.file_offset, lb.bytes);
    });

    for (const std::size_t idx : order) {
        const LoadItem& it = out.primary_items[idx];
        const uint64_t item_end = it.file_offset + static_cast<uint64_t>(it.bytes);
        const uint64_t fsz = static_cast<uint64_t>(it.file->size());

        bool merged = false;
        if (!out.spans.empty()) {
            CoalescedSpan& prev = out.spans.back();
            if (prev.file == it.file) {
                const bool gap_ok = (it.file_offset <= prev.end_offset) ||
                                    ((it.file_offset - prev.end_offset) <= coalesce_gap_bytes);
                if (gap_ok) {
                    const uint64_t cand_end = std::max(prev.end_offset, item_end);
                    const uint64_t cand_len = cand_end - prev.start_offset;
                    if (cand_len <= max_span_bytes) {
                        const DirectWindow cand_win = align_direct_window(
                            prev.start_offset, cand_len, fsz, direct_align_bytes);
                        if (cand_win.aligned_bytes <= max_span_bytes) {
                            prev.end_offset = cand_end;
                            prev.direct = cand_win;
                            prev.item_indices.push_back(idx);
                            merged = true;
                        }
                    }
                }
            }
        }

        if (!merged) {
            CoalescedSpan sp{};
            sp.file = it.file;
            sp.start_offset = it.file_offset;
            sp.end_offset = item_end;
            sp.direct = align_direct_window(sp.start_offset, sp.end_offset - sp.start_offset, fsz,
                                            direct_align_bytes);
            sp.item_indices.push_back(idx);
            out.spans.push_back(std::move(sp));
        }
    }

    out.stats.primary_items = out.primary_items.size();
    out.stats.host_src_items = out.host_src_items.size();
    out.stats.reused_items = out.reuse_copies.size();
    out.stats.coalesced_spans = out.spans.size();
    for (const CoalescedSpan& sp : out.spans) {
        out.stats.disk_read_bytes += sp.direct.valid_bytes;
    }
    return out;
}

HostExecResult execute_host(const CompiledLoadPlan& compiled, int threads, bool release_pages) {
    for (const LoadItem& it : compiled.primary_items) {
        if (it.dst_kind != DstKind::host) {
            throw std::invalid_argument("load::execute_host: plan contains device primary item");
        }
    }
    for (const LoadItem& it : compiled.host_src_items) {
        if (it.dst_kind != DstKind::host) {
            throw std::invalid_argument("load::execute_host: plan contains device host_src item");
        }
    }
    for (const ReuseCopy& rc : compiled.reuse_copies) {
        if (rc.kind != CopyKind::host_to_host) {
            throw std::invalid_argument("load::execute_host: plan contains non-H2H reuse copy");
        }
    }

    HostExecResult res{};
    for (const LoadItem& it : compiled.host_src_items) {
        if (it.bytes == 0) continue;
        if (it.conv_fn) {
            it.conv_fn(it.dst, it.host_src, it.bytes);
        } else {
            os::copy_stream(it.dst, it.host_src, it.bytes);
        }
        res.bytes += static_cast<uint64_t>(it.bytes);
    }

    std::unique_ptr<AlignedScratch> shared_bounce;
    auto get_bounce = [&](std::size_t need) -> std::byte* {
        const std::size_t alloc_sz = std::max(need, k_host_chunk_bytes + 2 * k_direct_align_cap_bytes);
        if (!shared_bounce || shared_bounce->bytes < alloc_sz) {
            shared_bounce = std::make_unique<AlignedScratch>(alloc_sz, k_direct_align_cap_bytes);
        }
        return shared_bounce->ptr;
    };

    for (const CoalescedSpan& sp : compiled.spans) {
        const os::MappedFile* file = sp.file;
        const uint64_t span_len = sp.end_offset - sp.start_offset;

        if (sp.item_indices.size() == 1) {
            const LoadItem& item = compiled.primary_items[sp.item_indices[0]];
            if (!item.conv_fn && item.bytes <= k_host_chunk_bytes) {
                const bool cached =
                    file->is_cached(static_cast<std::size_t>(item.file_offset), item.bytes);
                const std::size_t align = file->direct_align_bytes();
                if (!cached && !file->prefers_cached_read_cold() && align > 0 &&
                    align <= k_direct_align_cap_bytes &&
                    is_direct_dst_aligned(item.dst, item.file_offset, item.bytes, align)) {
                    read_direct_parallel(file, item.file_offset, static_cast<std::byte*>(item.dst),
                                         item.bytes, align, threads);
                    if (file->direct_align_bytes() == 0) {
                        res.fell_back_to_buffered = true;
                        perf::state().note_engine("loader_buffered_io", "direct_io_unavailable");
                        if (release_pages) {
                            file->advise_dontneed(static_cast<std::size_t>(item.file_offset),
                                                  item.bytes);
                        }
                    } else {
                        res.used_direct_io = true;
                    }
                    res.bytes += static_cast<uint64_t>(item.bytes);
                    continue;
                }
            }
        }

        if (sp.direct.aligned_bytes > k_host_chunk_bytes && sp.item_indices.size() == 1) {
            const LoadItem& item = compiled.primary_items[sp.item_indices[0]];
            if (!item.conv_fn) {
                std::byte* bounce = get_bounce(k_host_chunk_bytes + 2 * k_direct_align_cap_bytes);
                auto* dst = static_cast<std::byte*>(item.dst);
                for (std::size_t off = 0; off < item.bytes;) {
                    const std::size_t chunk = std::min(k_host_chunk_bytes, item.bytes - off);
                    const uint64_t cur_off = item.file_offset + off;
                    const ReadOutcome ro =
                        read_window_into_buffer(file, cur_off, chunk, bounce, threads, release_pages);
                    if (ro.used_direct) res.used_direct_io = true;
                    if (ro.fell_back_buffered) res.fell_back_to_buffered = true;
                    os::copy_stream(dst + off, bounce + (cur_off - ro.base_offset), chunk);
                    off += chunk;
                }
                res.bytes += static_cast<uint64_t>(item.bytes);
                continue;
            }
            const std::size_t need = static_cast<std::size_t>(sp.direct.aligned_bytes);
            if (!os::has_ram_headroom(need, k_conv_ram_headroom_bytes)) {
                throw std::runtime_error("load::execute_host: insufficient host RAM for oversized "
                                         "conversion staging buffer");
            }
            AlignedScratch big(need, k_direct_align_cap_bytes);
            const ReadOutcome ro = read_window_into_buffer(file, sp.start_offset,
                                                           static_cast<std::size_t>(span_len),
                                                           big.ptr, threads, release_pages);
            if (ro.used_direct) res.used_direct_io = true;
            if (ro.fell_back_buffered) res.fell_back_to_buffered = true;
            item.conv_fn(item.dst, big.ptr + (item.file_offset - ro.base_offset), item.bytes);
            res.bytes += static_cast<uint64_t>(item.bytes);
            continue;
        }

        std::byte* bounce = get_bounce(static_cast<std::size_t>(sp.direct.aligned_bytes));
        const ReadOutcome ro = read_window_into_buffer(
            file, sp.start_offset, static_cast<std::size_t>(span_len), bounce, threads,
            release_pages);
        if (ro.used_direct) res.used_direct_io = true;
        if (ro.fell_back_buffered) res.fell_back_to_buffered = true;

        for (const std::size_t idx : sp.item_indices) {
            const LoadItem& item = compiled.primary_items[idx];
            const std::byte* src_ptr = bounce + (item.file_offset - ro.base_offset);
            if (item.conv_fn) {
                item.conv_fn(item.dst, src_ptr, item.bytes);
            } else {
                os::copy_stream(item.dst, src_ptr, item.bytes);
            }
            res.bytes += static_cast<uint64_t>(item.bytes);
        }
    }

    for (const HookFn& hook : compiled.after_reads_hooks) {
        if (hook) hook();
    }

    for (const ReuseCopy& rc : compiled.reuse_copies) {
        if (rc.bytes == 0) continue;
        if (rc.conv_fn) {
            rc.conv_fn(rc.dst, rc.src, rc.bytes);
        } else {
            os::copy_stream(rc.dst, rc.src, rc.bytes);
        }
        res.bytes += static_cast<uint64_t>(rc.bytes);
    }

    return res;
}

}  // namespace seppia::load
