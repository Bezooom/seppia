#pragma once

#include "core/os.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace seppia::load {

using ConvertFn = std::function<void(void* dst, const void* src, std::size_t bytes)>;
using HookFn = std::function<void()>;

enum class DstKind : uint8_t { host = 0, device = 1 };

struct LoadItem {
    const os::MappedFile* file = nullptr;
    uint64_t file_offset = 0;
    std::size_t bytes = 0;
    DstKind dst_kind = DstKind::device;
    void* dst = nullptr;
    int device_id = 0;
    const std::byte* host_src = nullptr;
    ConvertFn conv_fn;
    bool allow_reuse = false;
};

enum class CopyKind : uint8_t { host_to_host = 0, host_to_device = 1, device_to_device = 2 };

struct ReuseCopy {
    CopyKind kind = CopyKind::host_to_device;
    const void* src = nullptr;
    int src_device_id = 0;
    void* dst = nullptr;
    int dst_device_id = 0;
    std::size_t bytes = 0;
    ConvertFn conv_fn;
};

struct DirectWindow {
    uint64_t aligned_offset = 0;
    uint64_t aligned_bytes = 0;
    uint64_t valid_bytes = 0;
    uint64_t head_pad = 0;
};

struct CoalescedSpan {
    const os::MappedFile* file = nullptr;
    uint64_t start_offset = 0;
    uint64_t end_offset = 0;
    DirectWindow direct{};
    std::vector<std::size_t> item_indices;
};

struct LoadPlanStats {
    std::size_t total_items = 0;
    std::size_t primary_items = 0;
    std::size_t host_src_items = 0;
    std::size_t reused_items = 0;
    std::size_t coalesced_spans = 0;
    uint64_t logical_bytes = 0;
    uint64_t disk_read_bytes = 0;
    uint64_t saved_dedup_bytes = 0;
};

struct CompiledLoadPlan {
    std::vector<LoadItem> primary_items;
    std::vector<LoadItem> host_src_items;
    std::vector<CoalescedSpan> spans;
    std::vector<HookFn> after_reads_hooks;
    std::vector<ReuseCopy> reuse_copies;
    LoadPlanStats stats{};
};

class LoadPlan {
  public:
    void add_host(const os::MappedFile* file, uint64_t file_offset, std::size_t bytes,
                  void* dst_host, ConvertFn conv_fn = {}, const std::byte* host_src = nullptr);
    void add_device(const os::MappedFile* file, uint64_t file_offset, std::size_t bytes,
                    void* dst_dev, int device_id = 0, ConvertFn conv_fn = {},
                    const std::byte* host_src = nullptr);
    void append_reusing(LoadItem item);
    void after_reads(HookFn hook);

    std::size_t size() const noexcept { return items_.size(); }
    bool empty() const noexcept { return items_.empty(); }

    CompiledLoadPlan compile(std::size_t coalesce_gap_bytes = std::size_t{64} << 10,
                             std::size_t max_span_bytes = std::size_t{16} << 20,
                             std::size_t direct_align_bytes = 4096) const;

  private:
    std::vector<LoadItem> items_;
    std::vector<HookFn> hooks_;
};

DirectWindow align_direct_window(uint64_t offset, uint64_t bytes, uint64_t file_size,
                                 std::size_t align_bytes = 4096);

struct HostExecResult {
    uint64_t bytes = 0;
    bool used_direct_io = false;
    bool fell_back_to_buffered = false;
};

HostExecResult execute_host(const CompiledLoadPlan& compiled, int threads = 8,
                            bool release_pages = true);

}  // namespace seppia::load
