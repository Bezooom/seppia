#include "seppia/tier.h"

#include "core/cuda_check.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "seppia/vram.h"
#include "tier/budget.h"
#include "tier/internal.h"
#include "tier/disk.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::tier {
namespace {

constexpr std::size_t k_disk_stage_max_bytes = std::size_t{32} << 20;
constexpr std::size_t k_disk_stage_min_bytes = std::size_t{4} << 20;

std::optional<cuda::PinnedHost> try_pin_stage(std::size_t total_bytes) {
    if (total_bytes == 0) return std::nullopt;
    const std::size_t floor_bytes = std::min(total_bytes, k_disk_stage_min_bytes);
    std::size_t want = std::min(total_bytes, k_disk_stage_max_bytes);
    while (want >= floor_bytes) {
        if (auto buf = cuda::try_pin(want)) return buf;
        if (want <= floor_bytes) break;
        want = std::max(want / 2, floor_bytes);
    }
    return std::nullopt;
}

template <bool k_d2h, class HostPtr, class SpanT>
void copy_spans_staged(HostPtr host, std::span<const SpanT> spans, cuda::PinnedHost& stage,
                       Stream stream) {
    using DevPtr = std::conditional_t<k_d2h, const std::byte*, std::byte*>;
    const std::size_t cap = stage.bytes();
    std::byte* const buf = stage.data();
    auto xfer_1d = [&](DevPtr dev_ptr, HostPtr host_ptr, std::size_t bytes) {
        if constexpr (k_d2h) {
            CUDA_CHECK(cudaMemcpyAsync(buf, dev_ptr, bytes, cudaMemcpyDefault, stream));
            cuda::sync_download(stream);
            std::memcpy(host_ptr, buf, bytes);
        } else {
            std::memcpy(buf, host_ptr, bytes);
            CUDA_CHECK(cudaMemcpyAsync(dev_ptr, buf, bytes, cudaMemcpyDefault, stream));
            cuda::sync_setup(stream);
        }
    };
    auto xfer_2d = [&](DevPtr dev_ptr, std::size_t stride, HostPtr host_ptr, std::size_t row_bytes,
                       std::size_t n_rows) {
        const std::size_t bytes = n_rows * row_bytes;
        if constexpr (k_d2h) {
            CUDA_CHECK(cudaMemcpy2DAsync(buf, row_bytes, dev_ptr, stride, row_bytes, n_rows,
                                         cudaMemcpyDefault, stream));
            cuda::sync_download(stream);
            std::memcpy(host_ptr, buf, bytes);
        } else {
            std::memcpy(buf, host_ptr, bytes);
            CUDA_CHECK(cudaMemcpy2DAsync(dev_ptr, stride, buf, row_bytes, row_bytes, n_rows,
                                         cudaMemcpyDefault, stream));
            cuda::sync_setup(stream);
        }
    };
    for (const SpanT& s : spans) {
        const std::size_t packed = s.packed_bytes();
        if (packed == 0) continue;
        const auto dev = static_cast<DevPtr>(s.ptr);
        const std::size_t stride = s.effective_stride_bytes();
        if (s.rows == 1 || stride == s.row_bytes) {
            for (std::size_t off = 0; off < packed;) {
                const std::size_t chunk = std::min(packed - off, cap);
                xfer_1d(dev + off, host + off, chunk);
                off += chunk;
            }
        } else if (s.row_bytes <= cap) {
            const std::size_t rows_per_chunk = std::max<std::size_t>(1, cap / s.row_bytes);
            for (std::size_t row = 0; row < s.rows;) {
                const std::size_t n_rows = std::min(s.rows - row, rows_per_chunk);
                xfer_2d(dev + row * stride, stride, host + row * s.row_bytes, s.row_bytes, n_rows);
                row += n_rows;
            }
        } else {
            for (std::size_t row = 0; row < s.rows; ++row) {
                for (std::size_t off = 0; off < s.row_bytes;) {
                    const std::size_t chunk = std::min(s.row_bytes - off, cap);
                    xfer_1d(dev + row * stride + off, host + row * s.row_bytes + off, chunk);
                    off += chunk;
                }
            }
        }
        host += packed;
    }
}

class CudaDisk final : public Store {
  public:
    explicit CudaDisk(std::unique_ptr<Store> inner) : inner_(std::move(inner)) {}

    Kind kind() const noexcept override { return inner_->kind(); }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                           uint64_t tenant_ns = 0,
                                           std::span<const ImageDigest> images = {}) const override {
        return inner_->find_prefix(prompt, min_tokens, tenant_ns, images);
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override { return inner_->meta(id); }

    std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                 Stream stream, uint64_t protected_id = 0) override {
        const std::size_t total_bytes = validate_spans(src, "CudaDisk", "park");
        if (total_bytes == 0) {
            return inner_->park_bytes(std::move(entry), {}, protected_id);
        }
        if (auto pinned = cuda::try_pin(total_bytes)) {
            copy_spans_d2h(pinned->data(), src, stream);
            cuda::sync_download(stream);
            return inner_->park_bytes(std::move(entry),
                                      std::span<const std::byte>(pinned->data(), total_bytes),
                                      protected_id);
        }
        std::vector<std::byte> host(total_bytes);
        if (auto stage = try_pin_stage(total_bytes)) {
            copy_spans_staged<true>(host.data(), src, *stage, stream);
        } else {
            perf::state().note("tier_disk_pageable_d2h", "disk KV park copies via pageable host buffer");
            copy_spans_d2h(host.data(), src, stream);
            cuda::sync_download(stream);
        }
        return inner_->park_bytes(std::move(entry), host, protected_id);
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) override {
        const std::size_t dst_bytes = validate_spans(dst, "CudaDisk", "restore");
        const auto m = inner_->meta(id);
        if (!m) return false;
        if (dst_bytes != m->payload_bytes) {
            throw std::invalid_argument("tier::CudaDisk::restore: dst bytes mismatch payload_bytes");
        }
        if (dst_bytes == 0) {
            return inner_->restore_bytes(id, {});
        }
        if (auto pinned = cuda::try_pin(dst_bytes)) {
            const std::span<std::byte> buf(pinned->data(), dst_bytes);
            if (!inner_->restore_bytes(id, buf)) return false;
            copy_spans_h2d(buf.data(), dst, stream);
            cuda::sync_setup(stream);
            return true;
        }
        std::vector<std::byte> host(dst_bytes);
        if (!inner_->restore_bytes(id, host)) return false;
        if (auto stage = try_pin_stage(dst_bytes)) {
            copy_spans_staged<false>(host.data(), dst, *stage, stream);
        } else {
            perf::state().note("tier_disk_pageable_h2d", "disk KV restore copies via pageable host buffer");
            copy_spans_h2d(host.data(), dst, stream);
            cuda::sync_setup(stream);
        }
        return true;
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob,
                                       uint64_t protected_id = 0) override {
        return inner_->park_bytes(std::move(entry), blob, protected_id);
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        return inner_->restore_bytes(id, out_blob);
    }

    void remove(uint64_t id) override { inner_->remove(id); }
    void clear(TierMask mask = TierMask::all) override { inner_->clear(mask); }
    Stats stats() const override { return inner_->stats(); }
    std::vector<std::shared_ptr<const Meta>> list_entries() const override {
        return inner_->list_entries();
    }
    std::size_t flush_to_disk() override { return inner_->flush_to_disk(); }

  private:
    std::unique_ptr<Store> inner_;
};

}  // namespace

std::unique_ptr<Store> make(const Settings& settings, const Fingerprint& fingerprint,
                            std::size_t full_snapshot_bytes) {
    const std::size_t disk_budget_bytes = settings.disk_budget_bytes.value_or(k_default_disk_budget_bytes);
    const bool has_disk = settings.disk_dir.has_value() && !settings.disk_dir->empty() && disk_budget_bytes > 0;
    if (settings.host_mode == HostMode::disabled && !has_disk) return nullptr;

    auto make_disk_tier = [&]() -> std::unique_ptr<Store> {
        if (!has_disk) return nullptr;
        return std::make_unique<CudaDisk>(disk::open(*settings.disk_dir, disk_budget_bytes, fingerprint));
    };

    if (settings.host_mode == HostMode::fixed_bytes) {
        if (settings.host_budget_bytes == 0) return make_disk_tier();
        auto pinned = pin_host(settings.host_budget_bytes);
        return open_host(std::move(pinned), make_disk_tier());
    }
    if (settings.host_mode != HostMode::auto_size) return make_disk_tier();

    const std::size_t page_bytes = os::page_size_bytes();
    std::size_t initial_budget_bytes = 0;
    if (settings.planned_host_budget_bytes.has_value()) {
        initial_budget_bytes =
            detail::align_down_pages(*settings.planned_host_budget_bytes, page_bytes);
        if (initial_budget_bytes == 0) {
            perf::state().note_engine("tier_host_disabled",
                                      "planned host KV budget is 0; host tier skipped");
            return make_disk_tier();
        }
    } else {
        const os::HostMemInfo mem = os::host_mem_info();
        const std::size_t pin_cap = vram::probe_host_budget(
            mem, cuda::PinnedHost::total_pinned_bytes(), os::host_pin_limit_bytes(),
            os::host_pin_headroom_bytes(), os::has_host_pin_limit_override(), os::k_is_windows,
            false);
        const std::size_t two_snap = vram::sat_add(full_snapshot_bytes, full_snapshot_bytes);
        const std::size_t quarter_cap = std::min(mem.total_bytes / 4, std::size_t{32} << 30);
        initial_budget_bytes =
            detail::align_down_pages(std::min(pin_cap, std::max(two_snap, quarter_cap)), page_bytes);
        if (initial_budget_bytes == 0) {
            perf::state().note_engine("tier_host_disabled",
                                      "safe host pin budget is 0; host tier skipped");
            return make_disk_tier();
        }
    }

    std::size_t chosen_budget_bytes = 0;
    std::string last_error;
    auto pinned = detail::retry_auto_host(
        initial_budget_bytes, full_snapshot_bytes, page_bytes,
        [&](std::size_t budget_bytes) { return pin_host(budget_bytes); }, &chosen_budget_bytes,
        &last_error);
    if (pinned) {
        if (chosen_budget_bytes < initial_budget_bytes) {
            std::string msg = "auto host KV parking reduced from " +
                              cuda::detail::format_mib(initial_budget_bytes) + " MiB to " +
                              cuda::detail::format_mib(chosen_budget_bytes) + " MiB";
            if (!last_error.empty()) msg += " (" + last_error + ")";
            log::warn(msg);
        }
        return open_host(std::move(pinned), make_disk_tier());
    }

    const std::string reason =
        "auto host KV parking disabled (" +
        (last_error.empty() ? std::string("unable to allocate RAM") : last_error) + ")";
    log::warn(reason);
    perf::state().note_engine("tier_host_disabled", reason.c_str());
    return make_disk_tier();
}

}
