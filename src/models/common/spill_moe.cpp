#include "models/common/spill_moe.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/stream.h"
#include "core/vmm.h"
#include "kernels/moe/spill_ring.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::models {
namespace {

constexpr int k_pinned_ring_slots = 4;
constexpr int k_pe128_tail_tokens = 256;
constexpr std::size_t k_probe_h2d_bytes = std::size_t{16} << 20;
constexpr double k_default_pcie_gbps = 12.0;
constexpr float k_miss_ema_alpha = 0.2f;

bool grow_two_planes_with_rollback(cuda::Heap& w13, std::size_t w13_target, cuda::Heap& w2,
                                   std::size_t w2_target, cuda::VmmReservoir* reservoir) noexcept {
    const std::size_t w13_prev = w13.mapped_bytes();
    const std::size_t w2_prev = w2.mapped_bytes();
    const std::size_t w13_gran = w13.granularity_bytes();
    const std::size_t w2_gran = w2.granularity_bytes();
    try {
        cuda::vmm_grow_elastic(w13, w13_target, reservoir, w13_gran);
        cuda::vmm_grow_elastic(w2, w2_target, reservoir, w2_gran);
        return true;
    } catch (...) {
        if (!w2.is_fallback() && w2.mapped_bytes() > w2_prev) {
            auto rb2 = w2.detach_tail_chunks(w2_prev, w2.mapped_bytes() - w2_prev);
            if (reservoir != nullptr && !rb2.empty()) reservoir->deposit(std::move(rb2));
        }
        if (!w13.is_fallback() && w13.mapped_bytes() > w13_prev) {
            auto rb13 = w13.detach_tail_chunks(w13_prev, w13.mapped_bytes() - w13_prev);
            if (reservoir != nullptr && !rb13.empty()) reservoir->deposit(std::move(rb13));
        }
        return false;
    }
}

double probe_pcie_h2d_gbps(int device_id, Stream stream) noexcept {
    try {
        cuda::DeviceGuard guard(device_id);
        auto pinned = cuda::try_pin(k_probe_h2d_bytes);
        if (!pinned.has_value()) return k_default_pcie_gbps;
        cuda::DeviceBuffer dst(k_probe_h2d_bytes);
        std::memset(pinned->data(), 0x5A, k_probe_h2d_bytes);
        cuda::Event ev0 = cuda::Event::create(false);
        cuda::Event ev1 = cuda::Event::create(false);
        CUDA_CHECK(cudaMemcpyAsync(dst.data(), pinned->data(), k_probe_h2d_bytes,
                                   cudaMemcpyHostToDevice, stream));
        ev0.record(stream);
        CUDA_CHECK(cudaMemcpyAsync(dst.data(), pinned->data(), k_probe_h2d_bytes,
                                   cudaMemcpyHostToDevice, stream));
        ev1.record(stream);
        cuda::sync_setup(stream);
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
        if (!std::isfinite(ms) || ms <= 1e-4f) return k_default_pcie_gbps;
        return (static_cast<double>(k_probe_h2d_bytes) / 1e9) / (static_cast<double>(ms) * 1e-3);
    } catch (...) {
        return k_default_pcie_gbps;
    }
}

std::size_t sum_mapped_bytes(const cuda::Heap& a, const cuda::Heap& b) noexcept {
    return a.mapped_bytes() + b.mapped_bytes();
}

}  // namespace

struct SpillMoe::Impl {
    struct LayerRuntime {
        SpillMoeLayerDesc desc{};
        int max_slots = 0;
        int floor_slots = 0;
        int live_slots = 0;
        std::size_t tab_offset = 0;
        std::size_t log_offset = 0;
        cuda::Heap w13_heap;
        cuda::Heap w2_heap;
        LayerLruState lru;
        cuda::Event done_ev;
        cuda::Event promo_ev;
        bool has_done_ev = false;
        bool promo_in_flight = false;
        std::vector<PromoClaim> queued_claims;
        std::vector<PromoClaim> active_claims;
    };

    struct PrefillState {
        bool active = false;
        Stream stream = nullptr;
        std::array<cuda::DeviceBuffer, 2> w13_buf;
        std::array<cuda::DeviceBuffer, 2> w2_buf;
        std::array<cuda::DeviceBuffer, 2> miss_map_dev;
        std::array<cuda::PinnedHost, 2> miss_map_host;
        std::array<cuda::Event, 2> ready_ev;
        std::array<cuda::Event, 2> done_ev;
        std::array<int, 2> bank_layer{-1, -1};
        std::array<bool, 2> bank_held{false, false};
        std::array<bool, 2> bank_used{false, false};
        std::vector<std::vector<int32_t>> off_experts;
        std::vector<std::vector<int32_t>> miss_slot_maps;
        std::vector<cuda::PinnedHost> pe128_host;
        std::vector<int> pe128_tokens;
        std::size_t lent_before_prefill = 0;
        bool lent_for_prefill = false;
    };

    SpillMoeConfig cfg{};
    gpu::Facts facts{};
    cuda::VmmReservoir* reservoir = nullptr;
    std::vector<LayerRuntime> layers;

    int max_hidden = 0;
    int max_inter = 0;
    int max_top_k = 0;
    int max_experts = 0;
    int crossover_tokens = 256;
    std::size_t total_tab_elems = 0;
    std::size_t total_log_elems = 0;
    std::size_t initial_vmm_bytes = 0;
    std::size_t lent_bytes = 0;
    bool is_fallback_vmm = false;

    cuda::OwnedStream copy_stream;
    cuda::OwnedStream side_stream;
    cuda::Event side_fork_ev;
    cuda::Event side_join_ev;
    cuda::Event log_done_ev;
    Stream bound_compute_stream = nullptr;

    cuda::DeviceBuffer d_tab_all;
    cuda::DeviceBuffer d_log_all;
    cuda::DeviceBuffer d_seq;
    cuda::DeviceBuffer d_merge_state;
    std::array<cuda::PinnedHost, k_pinned_ring_slots> ring_tab_host;
    std::array<cuda::Event, k_pinned_ring_slots> ring_ev;
    std::array<bool, k_pinned_ring_slots> ring_used{};
    uint64_t ring_cursor = 0;

    cuda::PinnedHost h_log_all;
    bool log_in_flight = false;

    cuda::MappedHost bell_mapped;
    cuda::MappedHost ids_mapped;
    cuda::MappedHost x_mapped;
    cuda::MappedHost out_mapped;

    std::unique_ptr<ExpertPool> pool;

    std::mutex server_mu;
    std::condition_variable server_cv;
    std::atomic<bool> window_active{false};
    std::atomic<bool> stop_server{false};
    std::atomic<uint32_t> last_served_ticket{0};
    std::mutex err_mu;
    std::exception_ptr server_err;
    std::thread server_thread;

    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_misses{0};
    std::atomic<uint64_t> stat_cpu_misses{0};
    std::atomic<uint64_t> stat_promotions{0};
    std::atomic<float> miss_frac_ema{0.0f};

    PrefillState prefill{};

    kernels::moe::MoeBell* bell_host() noexcept {
        return reinterpret_cast<kernels::moe::MoeBell*>(bell_mapped.data());
    }
    kernels::moe::MoeBell* bell_dev() noexcept {
        return reinterpret_cast<kernels::moe::MoeBell*>(bell_mapped.device_ptr());
    }
    int32_t* ids_host_ptr() noexcept { return reinterpret_cast<int32_t*>(ids_mapped.data()); }
    int32_t* ids_dev_ptr() noexcept { return reinterpret_cast<int32_t*>(ids_mapped.device_ptr()); }
    float* x_host_ptr() noexcept { return reinterpret_cast<float*>(x_mapped.data()); }
    float* x_dev_ptr() noexcept { return reinterpret_cast<float*>(x_mapped.device_ptr()); }
    float* out_host_ptr() noexcept { return reinterpret_cast<float*>(out_mapped.data()); }
    float* out_dev_ptr() noexcept { return reinterpret_cast<float*>(out_mapped.device_ptr()); }

    void check_server_error() {
        std::lock_guard lk(err_mu);
        if (server_err) {
            std::exception_ptr e = server_err;
            server_err = nullptr;
            std::rethrow_exception(e);
        }
    }

    void start_server_thread() {
        server_thread = std::thread([this]() noexcept { server_loop(); });
    }

    void server_loop() noexcept {
        auto* bell = bell_host();
        std::atomic_ref<uint32_t> ring_ticket(bell->ring_ticket);
        std::atomic_ref<uint32_t> done_ticket(bell->done_ticket);
        std::atomic_ref<uint32_t> abort_flag(bell->abort);

        while (true) {
            {
                std::unique_lock lk(server_mu);
                server_cv.wait(lk, [&]() noexcept {
                    return stop_server.load(std::memory_order_acquire) ||
                           window_active.load(std::memory_order_acquire);
                });
            }
            if (stop_server.load(std::memory_order_acquire)) break;

            while (window_active.load(std::memory_order_acquire) &&
                   !stop_server.load(std::memory_order_acquire)) {
                if (abort_flag.load(std::memory_order_acquire) != 0u) {
                    os::cpu_relax();
                    continue;
                }
                const uint32_t ticket = ring_ticket.load(std::memory_order_acquire);
                const uint32_t prev = last_served_ticket.load(std::memory_order_relaxed);
                if (ticket == 0u || ticket == prev) {
                    os::cpu_relax();
                    continue;
                }
                try {
                    const uint32_t meta = bell->meta;
                    const int layer = static_cast<int>((meta >> 8) & 0xFFu);
                    const int rows = static_cast<int>(meta >> 16);
                    SEPPIA_CHECK(layer >= 0 && static_cast<std::size_t>(layer) < layers.size(),
                                 "SpillMoe::server_loop: layer index out of range");
                    SEPPIA_CHECK(rows > 0 && rows <= cfg.max_decode_rows,
                                 "SpillMoe::server_loop: row count out of range");
                    const LayerRuntime& lr = layers[static_cast<std::size_t>(layer)];
                    const std::size_t pairs =
                        static_cast<std::size_t>(rows) * static_cast<std::size_t>(lr.desc.shape.top_k);
                    const int32_t* ids_h = ids_host_ptr();
                    uint64_t missed_pairs = 0;
                    for (std::size_t i = 0; i < pairs; ++i) {
                        if (ids_h[i] >= 0) ++missed_pairs;
                    }
                    pool->run_layer(
                        lr.desc.host_experts, lr.desc.shape, lr.desc.w13_stride_bytes,
                        lr.desc.w2_stride_bytes, rows, std::span<const int32_t>(ids_h, pairs),
                        std::span<const float>(x_host_ptr(), static_cast<std::size_t>(rows) *
                                                                 static_cast<std::size_t>(lr.desc.shape.hidden)),
                        std::span<float>(out_host_ptr(),
                                         pairs * static_cast<std::size_t>(lr.desc.shape.hidden)));
                    stat_cpu_misses.fetch_add(missed_pairs, std::memory_order_relaxed);
                    last_served_ticket.store(ticket, std::memory_order_relaxed);
                    done_ticket.store(ticket, std::memory_order_release);
                } catch (...) {
                    {
                        std::lock_guard lk(err_mu);
                        if (!server_err) server_err = std::current_exception();
                    }
                    abort_flag.store(1u, std::memory_order_release);
                    window_active.store(false, std::memory_order_release);
                    break;
                }
            }
        }
    }

    void upload_slot_tables_async(Stream stream) {
        const std::size_t slot = static_cast<std::size_t>(ring_cursor & (k_pinned_ring_slots - 1));
        if (ring_used[slot]) {
            cuda::sync_stage(ring_ev[slot]);
        }
        auto* dst = reinterpret_cast<int32_t*>(ring_tab_host[slot].data());
        for (LayerRuntime& lr : layers) {
            const std::span<const int32_t> tab = lr.lru.expert_to_slot();
            std::memcpy(dst + lr.tab_offset, tab.data(), tab.size() * sizeof(int32_t));
            lr.lru.clear_dirty();
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tab_all.data(), dst, total_tab_elems * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        ring_ev[slot].record(stream);
        ring_used[slot] = true;
        ++ring_cursor;
    }

    void copy_expert_to_vram_async(const LayerRuntime& lr, int expert_id, int dst_slot,
                                   Stream stream) const {
        const std::byte* src_w13 =
            static_cast<const std::byte*>(lr.desc.host_experts.w13) +
            static_cast<std::size_t>(expert_id) * lr.desc.w13_stride_bytes;
        const std::byte* src_w2 =
            static_cast<const std::byte*>(lr.desc.host_experts.w2) +
            static_cast<std::size_t>(expert_id) * lr.desc.w2_stride_bytes;
        std::byte* dst_w13 = static_cast<std::byte*>(lr.w13_heap.base()) +
                             static_cast<std::size_t>(dst_slot) * lr.desc.w13_stride_bytes;
        std::byte* dst_w2 = static_cast<std::byte*>(lr.w2_heap.base()) +
                            static_cast<std::size_t>(dst_slot) * lr.desc.w2_stride_bytes;
        CUDA_CHECK(cudaMemcpyAsync(dst_w13, src_w13, lr.desc.w13_stride_bytes,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dst_w2, src_w2, lr.desc.w2_stride_bytes,
                                   cudaMemcpyHostToDevice, stream));
    }

    void prefetch_prefill_bank(int bank, int layer_idx) {
        const LayerRuntime& lr = layers[static_cast<std::size_t>(layer_idx)];
        const auto& off = prefill.off_experts[static_cast<std::size_t>(layer_idx)];
        const auto& map_host = prefill.miss_slot_maps[static_cast<std::size_t>(layer_idx)];
        auto* map_pin = reinterpret_cast<int32_t*>(prefill.miss_map_host[bank].data());
        std::memcpy(map_pin, map_host.data(), map_host.size() * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(prefill.miss_map_dev[bank].data(), map_pin,
                                   map_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   copy_stream.get()));
        auto* dst_w13 = static_cast<std::byte*>(prefill.w13_buf[bank].data());
        auto* dst_w2 = static_cast<std::byte*>(prefill.w2_buf[bank].data());
        const auto* src_w13 = static_cast<const std::byte*>(lr.desc.host_experts.w13);
        const auto* src_w2 = static_cast<const std::byte*>(lr.desc.host_experts.w2);
        for (std::size_t i = 0; i < off.size(); ++i) {
            const std::size_t eid = static_cast<std::size_t>(off[i]);
            CUDA_CHECK(cudaMemcpyAsync(dst_w13 + i * lr.desc.w13_stride_bytes,
                                       src_w13 + eid * lr.desc.w13_stride_bytes,
                                       lr.desc.w13_stride_bytes, cudaMemcpyHostToDevice,
                                       copy_stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(dst_w2 + i * lr.desc.w2_stride_bytes,
                                       src_w2 + eid * lr.desc.w2_stride_bytes,
                                       lr.desc.w2_stride_bytes, cudaMemcpyHostToDevice,
                                       copy_stream.get()));
        }
        prefill.ready_ev[bank].record(copy_stream.get());
        prefill.bank_layer[bank] = layer_idx;
        prefill.bank_used[bank] = true;
    }

    std::size_t current_mapped_bytes() const noexcept {
        std::size_t total = 0;
        for (const LayerRuntime& lr : layers) {
            total += sum_mapped_bytes(lr.w13_heap, lr.w2_heap);
        }
        return total;
    }

    std::size_t mutate_kv_lend(std::size_t target_lent_bytes, Stream compute_stream) {
        if (is_fallback_vmm || layers.empty()) return 0;
        cuda::DeviceGuard dev_guard(cfg.device_id);
        const std::size_t cur_lent = lent_bytes;
        if (target_lent_bytes == cur_lent) return cur_lent;

        if (target_lent_bytes > cur_lent) {
            std::vector<int> next_live(layers.size());
            for (std::size_t i = 0; i < layers.size(); ++i) next_live[i] = layers[i].live_slots;

            std::size_t est_freed = 0;
            const std::size_t need = target_lent_bytes - cur_lent;
            while (est_freed < need) {
                int best = -1;
                double best_ratio = -1.0;
                for (std::size_t i = 0; i < layers.size(); ++i) {
                    if (next_live[i] <= layers[i].floor_slots) continue;
                    const double ratio = static_cast<double>(next_live[i]) /
                                         static_cast<double>(layers[i].desc.slot_weight);
                    if (ratio > best_ratio) {
                        best_ratio = ratio;
                        best = static_cast<int>(i);
                    }
                }
                if (best < 0) break;
                const auto bi = static_cast<std::size_t>(best);
                --next_live[bi];
                const std::size_t g13 = layers[bi].w13_heap.granularity_bytes();
                const std::size_t g2 = layers[bi].w2_heap.granularity_bytes();
                const std::size_t cur_m13 = math::align_up(
                    static_cast<std::size_t>(next_live[bi] + 1) * layers[bi].desc.w13_stride_bytes,
                    g13);
                const std::size_t nxt_m13 = math::align_up(
                    static_cast<std::size_t>(next_live[bi]) * layers[bi].desc.w13_stride_bytes, g13);
                const std::size_t cur_m2 = math::align_up(
                    static_cast<std::size_t>(next_live[bi] + 1) * layers[bi].desc.w2_stride_bytes,
                    g2);
                const std::size_t nxt_m2 = math::align_up(
                    static_cast<std::size_t>(next_live[bi]) * layers[bi].desc.w2_stride_bytes, g2);
                est_freed += (cur_m13 > nxt_m13 ? cur_m13 - nxt_m13 : 0) +
                             (cur_m2 > nxt_m2 ? cur_m2 - nxt_m2 : 0);
            }

            bool any_change = false;
            for (std::size_t i = 0; i < layers.size(); ++i) {
                if (next_live[i] < layers[i].live_slots) {
                    any_change = true;
                    break;
                }
            }
            if (!any_change) return lent_bytes;

            cuda::sync_setup(copy_stream.get());
            if (compute_stream != nullptr) cuda::sync_setup(compute_stream);

            for (std::size_t i = 0; i < layers.size(); ++i) {
                LayerRuntime& lr = layers[i];
                if (next_live[i] >= lr.live_slots) continue;
                lr.lru.cancel_in_flight();
                lr.promo_in_flight = false;
                lr.queued_claims.clear();
                lr.active_claims.clear();
                lr.lru.resize_live_slots(next_live[i]);
                lr.live_slots = next_live[i];

                const std::size_t keep13 =
                    static_cast<std::size_t>(next_live[i]) * lr.desc.w13_stride_bytes;
                const std::size_t keep2 =
                    static_cast<std::size_t>(next_live[i]) * lr.desc.w2_stride_bytes;
                if (lr.w13_heap.mapped_bytes() > keep13) {
                    auto chunks = lr.w13_heap.detach_tail_chunks(
                        keep13, lr.w13_heap.mapped_bytes() - keep13);
                    if (reservoir != nullptr && !chunks.empty()) {
                        reservoir->deposit(std::move(chunks));
                    }
                }
                if (lr.w2_heap.mapped_bytes() > keep2) {
                    auto chunks = lr.w2_heap.detach_tail_chunks(
                        keep2, lr.w2_heap.mapped_bytes() - keep2);
                    if (reservoir != nullptr && !chunks.empty()) {
                        reservoir->deposit(std::move(chunks));
                    }
                }
            }
            const std::size_t mapped_now = current_mapped_bytes();
            lent_bytes = initial_vmm_bytes > mapped_now ? initial_vmm_bytes - mapped_now : 0;
            return lent_bytes;
        }

        std::vector<int> target_live(layers.size());
        for (std::size_t i = 0; i < layers.size(); ++i) target_live[i] = layers[i].live_slots;
        if (target_lent_bytes == 0) {
            for (std::size_t i = 0; i < layers.size(); ++i) target_live[i] = layers[i].max_slots;
        } else {
            std::size_t est_regrow = 0;
            const std::size_t want_reclaim = cur_lent - target_lent_bytes;
            while (est_regrow < want_reclaim) {
                int best = -1;
                double best_ratio = std::numeric_limits<double>::infinity();
                for (std::size_t i = 0; i < layers.size(); ++i) {
                    if (target_live[i] >= layers[i].max_slots) continue;
                    const double ratio = static_cast<double>(target_live[i]) /
                                         static_cast<double>(layers[i].desc.slot_weight);
                    if (ratio < best_ratio) {
                        best_ratio = ratio;
                        best = static_cast<int>(i);
                    }
                }
                if (best < 0) break;
                const auto bi = static_cast<std::size_t>(best);
                const std::size_t g13 = layers[bi].w13_heap.granularity_bytes();
                const std::size_t g2 = layers[bi].w2_heap.granularity_bytes();
                const std::size_t cur_m13 = math::align_up(
                    static_cast<std::size_t>(target_live[bi]) * layers[bi].desc.w13_stride_bytes,
                    g13);
                const std::size_t nxt_m13 = math::align_up(
                    static_cast<std::size_t>(target_live[bi] + 1) * layers[bi].desc.w13_stride_bytes,
                    g13);
                const std::size_t cur_m2 = math::align_up(
                    static_cast<std::size_t>(target_live[bi]) * layers[bi].desc.w2_stride_bytes,
                    g2);
                const std::size_t nxt_m2 = math::align_up(
                    static_cast<std::size_t>(target_live[bi] + 1) * layers[bi].desc.w2_stride_bytes,
                    g2);
                ++target_live[bi];
                est_regrow += (nxt_m13 > cur_m13 ? nxt_m13 - cur_m13 : 0) +
                              (nxt_m2 > cur_m2 ? nxt_m2 - cur_m2 : 0);
            }
        }

        cuda::sync_setup(copy_stream.get());
        if (compute_stream != nullptr) cuda::sync_setup(compute_stream);

        for (std::size_t i = 0; i < layers.size(); ++i) {
            LayerRuntime& lr = layers[i];
            if (target_live[i] <= lr.live_slots) continue;
            const std::size_t w13_target =
                static_cast<std::size_t>(target_live[i]) * lr.desc.w13_stride_bytes;
            const std::size_t w2_target =
                static_cast<std::size_t>(target_live[i]) * lr.desc.w2_stride_bytes;
            if (!grow_two_planes_with_rollback(lr.w13_heap, w13_target, lr.w2_heap, w2_target,
                                               reservoir)) {
                break;
            }
            lr.live_slots = target_live[i];
            lr.lru.resize_live_slots(target_live[i]);
        }
        const std::size_t mapped_now = current_mapped_bytes();
        lent_bytes = initial_vmm_bytes > mapped_now ? initial_vmm_bytes - mapped_now : 0;
        return lent_bytes;
    }

    void end_prefill() noexcept {
        if (!prefill.active) return;
        try {
            cuda::DeviceGuard dev_guard(cfg.device_id);
            if (prefill.stream != nullptr) cuda::drain_teardown(prefill.stream);
            cuda::drain_teardown(copy_stream.get());

            for (int b = 0; b < 2; ++b) {
                prefill.w13_buf[b] = cuda::DeviceBuffer{};
                prefill.w2_buf[b] = cuda::DeviceBuffer{};
                prefill.miss_map_dev[b] = cuda::DeviceBuffer{};
                prefill.miss_map_host[b] = cuda::PinnedHost{};
                prefill.bank_layer[b] = -1;
                prefill.bank_held[b] = false;
                prefill.bank_used[b] = false;
            }

            if (prefill.lent_for_prefill) {
                (void)mutate_kv_lend(prefill.lent_before_prefill, prefill.stream);
                prefill.lent_for_prefill = false;
            }

            bool any_warm = false;
            std::vector<float> scores;
            for (std::size_t i = 0; i < layers.size(); ++i) {
                const int tok = prefill.pe128_tokens[i];
                if (tok <= 0 || !prefill.pe128_host[i]) continue;
                LayerRuntime& lr = layers[i];
                if (lr.live_slots <= 0) continue;
                const auto* ids_ptr = reinterpret_cast<const int32_t*>(prefill.pe128_host[i].data());
                const std::size_t cnt =
                    static_cast<std::size_t>(tok) * static_cast<std::size_t>(lr.desc.shape.top_k);
                compute_pe128_scores(lr.desc.shape.experts, tok, lr.desc.shape.top_k,
                                     std::span<const int32_t>(ids_ptr, cnt), scores);
                const std::vector<int32_t> ranked = rank_experts_pe128(scores, lr.live_slots);
                if (ranked.empty()) continue;

                lr.lru.cancel_in_flight();
                lr.promo_in_flight = false;
                lr.queued_claims.clear();
                lr.active_claims.clear();
                lr.lru.reset(lr.desc.shape.experts, lr.max_slots, cfg.policy);
                lr.lru.resize_live_slots(lr.live_slots);

                int slot = 0;
                for (int32_t eid : ranked) {
                    if (slot >= lr.live_slots) break;
                    PromoClaim c{static_cast<int>(i), eid, -1, slot};
                    copy_expert_to_vram_async(lr, eid, slot, copy_stream.get());
                    lr.lru.land_claim(c);
                    ++slot;
                }
                if (slot > 0) any_warm = true;
            }
            if (any_warm) {
                cuda::drain_teardown(copy_stream.get());
                if (prefill.stream != nullptr) {
                    upload_slot_tables_async(prefill.stream);
                }
            }
        } catch (...) {
        }
        prefill.pe128_tokens.assign(layers.size(), 0);
        prefill.off_experts.clear();
        prefill.miss_slot_maps.clear();
        prefill.active = false;
        prefill.stream = nullptr;
    }

    void teardown() noexcept {
        end_prefill();
        if (bell_mapped) {
            std::atomic_ref<uint32_t> abort_flag(bell_host()->abort);
            abort_flag.store(1u, std::memory_order_release);
        }
        window_active.store(false, std::memory_order_release);
        stop_server.store(true, std::memory_order_release);
        {
            std::lock_guard lk(server_mu);
        }
        server_cv.notify_all();
        if (server_thread.joinable()) server_thread.join();

        if (copy_stream) cuda::drain_teardown(copy_stream.get());
        if (side_stream) cuda::drain_teardown(side_stream.get());
        if (bound_compute_stream != nullptr) cuda::drain_teardown(bound_compute_stream);
    }
};

SpillMoe::PrefillGuard::~PrefillGuard() noexcept {
    if (owner_ != nullptr && owner_->impl_ != nullptr && is_staged_) {
        owner_->impl_->end_prefill();
    }
}

SpillMoe::PrefillGuard::PrefillGuard(PrefillGuard&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      stream_(std::exchange(other.stream_, nullptr)),
      is_staged_(std::exchange(other.is_staged_, false)) {}

SpillMoe::PrefillGuard& SpillMoe::PrefillGuard::operator=(PrefillGuard&& other) noexcept {
    if (this != &other) {
        if (owner_ != nullptr && owner_->impl_ != nullptr && is_staged_) {
            owner_->impl_->end_prefill();
        }
        owner_ = std::exchange(other.owner_, nullptr);
        stream_ = std::exchange(other.stream_, nullptr);
        is_staged_ = std::exchange(other.is_staged_, false);
    }
    return *this;
}

kernels::PrefillMissStage SpillMoe::PrefillGuard::stage_layer(int layer_index, bool hold_stage,
                                                              Stream compute_stream) {
    SEPPIA_CHECK(is_staged_ && owner_ != nullptr && owner_->impl_ != nullptr,
                 "SpillMoe::PrefillGuard::stage_layer: guard is not staged");
    auto& impl = *owner_->impl_;
    SEPPIA_CHECK(layer_index >= 0 && static_cast<std::size_t>(layer_index) < impl.layers.size(),
                 "SpillMoe::PrefillGuard::stage_layer: layer_index out of range");
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    impl.prefill.stream = compute_stream;

    const int bank = layer_index & 1;
    const int other = bank ^ 1;
    const int next_other_layer = layer_index + 1;
    if (impl.prefill.bank_used[other] && !impl.prefill.bank_held[other] &&
        next_other_layer < static_cast<int>(impl.layers.size()) &&
        impl.prefill.bank_layer[other] != next_other_layer) {
        impl.prefill.done_ev[other].record(compute_stream);
        impl.prefill.done_ev[other].wait(impl.copy_stream.get());
        impl.prefetch_prefill_bank(other, next_other_layer);
    }

    if (impl.prefill.bank_layer[bank] != layer_index) {
        if (impl.prefill.bank_used[bank]) {
            impl.prefill.done_ev[bank].record(compute_stream);
            impl.prefill.done_ev[bank].wait(impl.copy_stream.get());
        }
        impl.prefetch_prefill_bank(bank, layer_index);
    }

    impl.prefill.ready_ev[bank].wait(compute_stream);
    impl.prefill.bank_held[bank] = hold_stage;

    const auto& lr = impl.layers[static_cast<std::size_t>(layer_index)];
    kernels::PrefillMissStage st{};
    st.staged_experts = lr.desc.host_experts;
    st.staged_experts.w13 = impl.prefill.w13_buf[bank].data();
    st.staged_experts.w2 = impl.prefill.w2_buf[bank].data();
    st.slot_table_dev =
        static_cast<const int32_t*>(impl.d_tab_all.data()) + lr.tab_offset;
    st.miss_slot_map_dev =
        static_cast<const int32_t*>(impl.prefill.miss_map_dev[bank].data());
    return st;
}

void SpillMoe::PrefillGuard::record_pe128(int layer_index, int tokens, const int32_t* ids_dev,
                                          Stream compute_stream) {
    if (!is_staged_ || owner_ == nullptr || owner_->impl_ == nullptr || ids_dev == nullptr ||
        tokens <= 0) {
        return;
    }
    auto& impl = *owner_->impl_;
    if (layer_index < 0 || static_cast<std::size_t>(layer_index) >= impl.layers.size()) return;
    const auto li = static_cast<std::size_t>(layer_index);
    if (!impl.prefill.pe128_host[li]) return;

    const auto& lr = impl.layers[li];
    const int take = std::min(tokens, k_pe128_tail_tokens);
    const std::size_t top_k = static_cast<std::size_t>(lr.desc.shape.top_k);
    const int32_t* src = ids_dev + static_cast<std::size_t>(tokens - take) * top_k;
    CUDA_CHECK(cudaMemcpyAsync(impl.prefill.pe128_host[li].data(), src,
                               static_cast<std::size_t>(take) * top_k * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, compute_stream));
    impl.prefill.pe128_tokens[li] = take;
}

SpillMoe::SideStreamGuard::SideStreamGuard(SpillMoe& owner, Stream main_stream)
    : owner_(&owner), main_stream_(main_stream), active_stream_(main_stream) {
    if (owner.impl_ != nullptr && owner.impl_->cfg.use_side_stream && owner.impl_->side_stream) {
        cuda::DeviceGuard dev_guard(owner.impl_->cfg.device_id);
        owner.impl_->side_fork_ev.record(main_stream);
        owner.impl_->side_fork_ev.wait(owner.impl_->side_stream.get());
        active_stream_ = owner.impl_->side_stream.get();
        is_active_ = true;
    }
}

SpillMoe::SideStreamGuard::~SideStreamGuard() noexcept {
    if (!is_active_ || owner_ == nullptr || owner_->impl_ == nullptr) return;
    try {
        cuda::DeviceGuard dev_guard(owner_->impl_->cfg.device_id);
        owner_->impl_->side_join_ev.record(active_stream_);
        owner_->impl_->side_join_ev.wait(main_stream_);
    } catch (...) {
    }
}

SpillMoe::SpillMoe() noexcept = default;

SpillMoe::~SpillMoe() noexcept {
    if (impl_ != nullptr) impl_->teardown();
}

std::unique_ptr<SpillMoe> SpillMoe::create(const SpillMoeConfig& cfg, const gpu::Facts& facts,
                                           Stream setup_stream, cuda::VmmReservoir* reservoir) {
    SEPPIA_CHECK(!cfg.layers.empty() && cfg.layers.size() <= 255u,
                 "SpillMoe::create: layer count must be in [1, 255]");
    SEPPIA_CHECK(cfg.max_decode_rows > 0 && cfg.max_decode_rows <= k_spill_max_decode_rows,
                 "SpillMoe::create: max_decode_rows must be in [1, 32]");

    auto out = std::unique_ptr<SpillMoe>(new SpillMoe());
    out->impl_ = std::make_unique<Impl>();
    Impl& impl = *out->impl_;
    impl.cfg = cfg;
    impl.facts = facts;
    impl.reservoir = reservoir;
    impl.bound_compute_stream = setup_stream;

    cuda::DeviceGuard dev_guard(cfg.device_id);
    const bool use_vmm = cfg.use_vmm && cuda::vmm_supported(cfg.device_id);
    impl.is_fallback_vmm = !use_vmm;
    impl.copy_stream = cuda::OwnedStream::create(false);
    if (cfg.use_side_stream) {
        impl.side_stream = cuda::OwnedStream::create(true);
    }
    impl.side_fork_ev = cuda::Event::create();
    impl.side_join_ev = cuda::Event::create();
    impl.log_done_ev = cuda::Event::create();
    for (int i = 0; i < k_pinned_ring_slots; ++i) impl.ring_ev[i] = cuda::Event::create();
    for (int b = 0; b < 2; ++b) {
        impl.prefill.ready_ev[b] = cuda::Event::create();
        impl.prefill.done_ev[b] = cuda::Event::create();
    }

    impl.layers.resize(cfg.layers.size());
    std::size_t total_host_expert_bytes = 0;
    for (std::size_t i = 0; i < cfg.layers.size(); ++i) {
        const SpillMoeLayerDesc& d = cfg.layers[i];
        SEPPIA_CHECK(d.shape.experts > 0 && d.shape.top_k > 0 && d.shape.hidden > 0 &&
                         d.shape.inter > 0,
                     "SpillMoe::create: invalid MoE shape");
        SEPPIA_CHECK(d.vram_slots > 0 && d.vram_slots < d.shape.experts,
                     "SpillMoe::create: vram_slots must be in (0, experts)");
        SEPPIA_CHECK(std::isfinite(d.slot_weight) && d.slot_weight > 0.0f,
                     "SpillMoe::create: slot_weight must be positive finite");
        SEPPIA_CHECK(d.host_experts.w13 != nullptr && d.host_experts.w2 != nullptr,
                     "SpillMoe::create: host_experts pointers must be non-null");
        SEPPIA_CHECK(d.host_experts.w13_format == kernels::ExpertFormat::mxfp4 &&
                         d.host_experts.w2_format == kernels::ExpertFormat::mxfp4 &&
                         d.host_experts.w13_layout == kernels::ExpertLayout::row_major &&
                         d.host_experts.w2_layout == kernels::ExpertLayout::row_major,
                     "SpillMoe::create: requires MXFP4 row-major experts");
        SEPPIA_CHECK(kernels::is_supported_moe_act_layout(d.host_experts.gate_up, d.shape.act),
                     "SpillMoe::create: unsupported gate_up / MoeAct combination");
        SEPPIA_CHECK(d.w13_stride_bytes > 0 && d.w2_stride_bytes > 0,
                     "SpillMoe::create: expert strides must be positive");

        Impl::LayerRuntime& lr = impl.layers[i];
        lr.desc = d;
        lr.max_slots = d.vram_slots;
        lr.floor_slots = std::min(d.vram_slots, d.shape.top_k);
        lr.live_slots = d.vram_slots;
        lr.tab_offset = impl.total_tab_elems;
        lr.log_offset = impl.total_log_elems;
        lr.done_ev = cuda::Event::create();
        lr.promo_ev = cuda::Event::create();
        lr.lru.reset(d.shape.experts, d.vram_slots, cfg.policy);
        lr.lru.seed_initial(d.vram_slots);

        impl.total_tab_elems += static_cast<std::size_t>(d.shape.experts);
        impl.total_log_elems +=
            static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(d.shape.top_k);
        impl.max_hidden = std::max(impl.max_hidden, d.shape.hidden);
        impl.max_inter = std::max(impl.max_inter, d.shape.inter);
        impl.max_top_k = std::max(impl.max_top_k, d.shape.top_k);
        impl.max_experts = std::max(impl.max_experts, d.shape.experts);
        total_host_expert_bytes +=
            static_cast<std::size_t>(d.shape.experts) * (d.w13_stride_bytes + d.w2_stride_bytes);

        const std::size_t w13_bytes = static_cast<std::size_t>(d.vram_slots) * d.w13_stride_bytes;
        const std::size_t w2_bytes = static_cast<std::size_t>(d.vram_slots) * d.w2_stride_bytes;
        if (use_vmm) {
            lr.w13_heap.reserve(w13_bytes);
            lr.w13_heap.grow(w13_bytes, lr.w13_heap.granularity_bytes());
            lr.w2_heap.reserve(w2_bytes);
            lr.w2_heap.grow(w2_bytes, lr.w2_heap.granularity_bytes());
            impl.initial_vmm_bytes += sum_mapped_bytes(lr.w13_heap, lr.w2_heap);
        } else {
            lr.w13_heap = cuda::Heap::make_fallback();
            lr.w13_heap.reserve(w13_bytes);
            lr.w13_heap.grow(w13_bytes, 0);
            lr.w2_heap = cuda::Heap::make_fallback();
            lr.w2_heap.reserve(w2_bytes);
            lr.w2_heap.grow(w2_bytes, 0);
        }
        CUDA_CHECK(cudaMemcpyAsync(lr.w13_heap.base(), d.host_experts.w13, w13_bytes,
                                   cudaMemcpyHostToDevice, setup_stream));
        CUDA_CHECK(cudaMemcpyAsync(lr.w2_heap.base(), d.host_experts.w2, w2_bytes,
                                   cudaMemcpyHostToDevice, setup_stream));
    }

    const std::size_t tab_bytes = impl.total_tab_elems * sizeof(int32_t);
    const std::size_t log_bytes = impl.total_log_elems * sizeof(int32_t);
    impl.d_tab_all = cuda::DeviceBuffer(tab_bytes);
    impl.d_log_all = cuda::DeviceBuffer(log_bytes);
    impl.d_seq = cuda::DeviceBuffer(sizeof(uint32_t));
    impl.d_merge_state = cuda::DeviceBuffer(sizeof(uint32_t));
    CUDA_CHECK(cudaMemsetAsync(impl.d_log_all.data(), 0xFF, log_bytes, setup_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_seq.data(), 0, sizeof(uint32_t), setup_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_merge_state.data(), 0, sizeof(uint32_t), setup_stream));

    for (int i = 0; i < k_pinned_ring_slots; ++i) {
        auto pin = cuda::try_pin(tab_bytes);
        SEPPIA_CHECK(pin.has_value(), "SpillMoe::create: host pin budget exhausted for d_tab ring");
        impl.ring_tab_host[i] = std::move(*pin);
    }
    {
        auto pin = cuda::try_pin(log_bytes);
        SEPPIA_CHECK(pin.has_value(), "SpillMoe::create: host pin budget exhausted for d_log");
        impl.h_log_all = std::move(*pin);
    }

    auto bell_opt = cuda::try_map(sizeof(kernels::moe::MoeBell));
    SEPPIA_CHECK(bell_opt.has_value(), "SpillMoe::create: failed to map MoeBell");
    impl.bell_mapped = std::move(*bell_opt);
    std::memset(impl.bell_mapped.data(), 0, sizeof(kernels::moe::MoeBell));

    const std::size_t ids_bytes =
        static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(impl.max_top_k) *
        sizeof(int32_t);
    const std::size_t x_bytes =
        static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(impl.max_hidden) *
        sizeof(float);
    const std::size_t out_bytes =
        static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(impl.max_top_k) *
        static_cast<std::size_t>(impl.max_hidden) * sizeof(float);

    auto ids_opt = cuda::try_map(ids_bytes);
    auto x_opt = cuda::try_map(x_bytes);
    auto out_opt = cuda::try_map(out_bytes);
    SEPPIA_CHECK(ids_opt.has_value() && x_opt.has_value() && out_opt.has_value(),
                 "SpillMoe::create: host map budget exhausted for mapped activation/output buffers");
    impl.ids_mapped = std::move(*ids_opt);
    impl.x_mapped = std::move(*x_opt);
    impl.out_mapped = std::move(*out_opt);

    impl.upload_slot_tables_async(setup_stream);

    const os::CpuTopology topo = os::probe_cpu_topology();
    char pci_buf[32]{};
    const bool has_pci =
        (cudaDeviceGetPCIBusId(pci_buf, static_cast<int>(sizeof(pci_buf)), cfg.device_id) ==
         cudaSuccess);
    if (!has_pci) (void)cudaGetLastError();
    const int gpu_numa = has_pci ? os::pci_device_numa_node(pci_buf) : -1;
    const std::size_t gpu_numa_free =
        gpu_numa >= 0 ? os::numa_node_free_bytes(gpu_numa) : std::size_t{0};
    const bool gpu_numa_ok = gpu_numa >= 0 ? os::is_numa_node_allowed(gpu_numa) : false;
    const ExpertPoolPlan plan =
        plan_expert_pool(topo, gpu_numa, total_host_expert_bytes, gpu_numa_free, gpu_numa_ok);
    impl.pool = std::make_unique<ExpertPool>(plan, impl.max_hidden, impl.max_inter,
                                             cfg.max_decode_rows, impl.max_top_k);

    const HostComputeProbe host_probe = probe_host_compute(impl.pool->worker_count());
    const double pcie_gbps = probe_pcie_h2d_gbps(cfg.device_id, setup_stream);
    const Impl::LayerRuntime& l0 = impl.layers[0];
    const double init_hit =
        static_cast<double>(l0.live_slots) / static_cast<double>(l0.desc.shape.experts);
    CrossoverInput cin{};
    cin.dram_gbps = host_probe.dram_gbps;
    cin.pcie_h2d_gbps = pcie_gbps;
    cin.hbm_gbps = facts.mem_bw_gbps > 0 ? static_cast<double>(facts.mem_bw_gbps) : 900.0;
    cin.cpu_gflops = host_probe.cpu_gflops;
    cin.hit_rate = init_hit;
    cin.experts = l0.desc.shape.experts;
    cin.top_k = l0.desc.shape.top_k;
    cin.hidden = l0.desc.shape.hidden;
    cin.expert_slab_bytes = l0.desc.w13_stride_bytes + l0.desc.w2_stride_bytes;
    impl.crossover_tokens = compute_crossover_tokens(cin);

    impl.prefill.pe128_host.resize(impl.layers.size());
    impl.prefill.pe128_tokens.assign(impl.layers.size(), 0);

    cuda::sync_setup(setup_stream);
    impl.start_server_thread();
    return out;
}

kernels::Expert SpillMoe::layer_gpu_view(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return {};
    }
    const Impl::LayerRuntime& lr = impl_->layers[static_cast<std::size_t>(layer_index)];
    kernels::Expert view = lr.desc.host_experts;
    view.w13 = lr.w13_heap.base();
    view.w2 = lr.w2_heap.base();
    return view;
}

void SpillMoe::begin_window(Stream compute_stream) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::begin_window: null instance");
    Impl& impl = *impl_;
    impl.check_server_error();
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);

    if (impl.log_in_flight) {
        cuda::sync_download(impl.log_done_ev);
        impl.log_in_flight = false;
    }

    bool any_dirty = false;
    for (Impl::LayerRuntime& lr : impl.layers) {
        if (lr.promo_in_flight && lr.promo_ev.is_ready()) {
            for (const PromoClaim& c : lr.active_claims) {
                lr.lru.land_claim(c);
                impl.stat_promotions.fetch_add(1, std::memory_order_relaxed);
            }
            lr.active_claims.clear();
            lr.promo_in_flight = false;
        }
        if (lr.lru.is_dirty()) any_dirty = true;
    }

    if (any_dirty) {
        impl.upload_slot_tables_async(compute_stream);
    }

    for (Impl::LayerRuntime& lr : impl.layers) {
        lr.lru.begin_spec_window();
    }

    impl.bound_compute_stream = compute_stream;
    impl.window_active.store(true, std::memory_order_release);
    {
        std::lock_guard lk(impl.server_mu);
    }
    impl.server_cv.notify_one();
}

void SpillMoe::record_layer_ring(int layer_index, int rows, const int32_t* ids_dev,
                                 int32_t* remapped_ids_dev, const uint16_t* x_bf16_dev,
                                 Stream moe_stream, bool enable_pdl) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::record_layer_ring: null instance");
    Impl& impl = *impl_;
    SEPPIA_CHECK(layer_index >= 0 && static_cast<std::size_t>(layer_index) < impl.layers.size(),
                 "SpillMoe::record_layer_ring: layer_index out of range");
    const Impl::LayerRuntime& lr = impl.layers[static_cast<std::size_t>(layer_index)];

    kernels::moe::SpillRingArgs args{};
    args.layer = layer_index;
    args.rows = rows;
    args.top_k = lr.desc.shape.top_k;
    args.hidden = lr.desc.shape.hidden;
    args.experts = lr.desc.shape.experts;
    args.slot_table_dev = static_cast<const int32_t*>(impl.d_tab_all.data()) + lr.tab_offset;
    args.ids_dev = ids_dev;
    args.remapped_ids_dev = remapped_ids_dev;
    args.log_dst_dev = static_cast<int32_t*>(impl.d_log_all.data()) + lr.log_offset;
    args.x_bf16_dev = x_bf16_dev;
    args.seq_dev = static_cast<uint32_t*>(impl.d_seq.data());
    args.bell_dev = impl.bell_dev();
    args.ids_host_dev = impl.ids_dev_ptr();
    args.x_host_dev = impl.x_dev_ptr();
    kernels::moe::launch_spill_ring(args, moe_stream, enable_pdl);
}

void SpillMoe::record_layer_merge(int layer_index, int rows, const int32_t* ids_dev,
                                  const float* wts_dev, float* out_f32_dev, bool is_per_slot_output,
                                  const void* next_dense_weight, std::size_t next_dense_bytes,
                                  Stream moe_stream, bool enable_pdl) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::record_layer_merge: null instance");
    Impl& impl = *impl_;
    SEPPIA_CHECK(layer_index >= 0 && static_cast<std::size_t>(layer_index) < impl.layers.size(),
                 "SpillMoe::record_layer_merge: layer_index out of range");
    Impl::LayerRuntime& lr = impl.layers[static_cast<std::size_t>(layer_index)];

    const std::size_t l2_cap = impl.facts.l2_bytes / 2u;
    const std::size_t prefetch_bytes =
        (impl.cfg.use_l2_prefetch && next_dense_weight != nullptr && l2_cap >= 128u)
            ? std::min(next_dense_bytes, l2_cap)
            : 0u;

    kernels::moe::SpillMergeArgs args{};
    args.rows = rows;
    args.top_k = lr.desc.shape.top_k;
    args.hidden = lr.desc.shape.hidden;
    args.is_per_slot_output = is_per_slot_output;
    args.slot_table_dev = static_cast<const int32_t*>(impl.d_tab_all.data()) + lr.tab_offset;
    args.ids_dev = ids_dev;
    args.wts_dev = wts_dev;
    args.seq_dev = static_cast<const uint32_t*>(impl.d_seq.data());
    args.merge_state_dev = static_cast<uint32_t*>(impl.d_merge_state.data());
    args.bell_dev = impl.bell_dev();
    args.out_host_dev = impl.out_dev_ptr();
    args.out_f32_dev = out_f32_dev;
    args.prefetch_ptr = prefetch_bytes >= 128u ? next_dense_weight : nullptr;
    args.prefetch_bytes = prefetch_bytes;
    kernels::moe::launch_spill_merge(args, moe_stream, enable_pdl);

    lr.done_ev.record_external(moe_stream);
    lr.has_done_ev = true;
}

void SpillMoe::after_graph_launch(Stream compute_stream) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::after_graph_launch: null instance");
    Impl& impl = *impl_;
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);

    // Flush WDDM command batching immediately so GPU doorbell rings without TDR stall.
    if (impl.cfg.is_wddm) {
        const cudaError_t q = cudaStreamQuery(compute_stream);
        if (q != cudaSuccess && q != cudaErrorNotReady) CUDA_CHECK(q);
    }

    CUDA_CHECK(cudaMemcpyAsync(impl.h_log_all.data(), impl.d_log_all.data(),
                               impl.total_log_elems * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               compute_stream));
    impl.log_done_ev.record(compute_stream);
    impl.log_in_flight = true;

    for (Impl::LayerRuntime& lr : impl.layers) {
        if (lr.promo_in_flight || lr.queued_claims.empty()) continue;
        if (lr.has_done_ev) {
            lr.done_ev.wait(impl.copy_stream.get());
        }
        for (const PromoClaim& c : lr.queued_claims) {
            impl.copy_expert_to_vram_async(lr, c.new_expert, c.dst_slot, impl.copy_stream.get());
        }
        lr.promo_ev.record(impl.copy_stream.get());
        lr.active_claims = std::move(lr.queued_claims);
        lr.queued_claims.clear();
        lr.promo_in_flight = true;
    }
}

void SpillMoe::settle_accepted(int accepted_rows) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::settle_accepted: null instance");
    Impl& impl = *impl_;

    if (impl.log_in_flight) {
        cuda::sync_download(impl.log_done_ev);
        impl.log_in_flight = false;
    }
    impl.window_active.store(false, std::memory_order_release);
    impl.check_server_error();

    const int rows = std::clamp(accepted_rows, 0, impl.cfg.max_decode_rows);
    const auto* h_log = reinterpret_cast<const int32_t*>(impl.h_log_all.data());
    uint64_t win_hits = 0;
    uint64_t win_misses = 0;

    for (std::size_t i = 0; i < impl.layers.size(); ++i) {
        Impl::LayerRuntime& lr = impl.layers[i];
        const std::size_t pairs =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(lr.desc.shape.top_k);
        const std::span<const int32_t> ids(h_log + lr.log_offset, pairs);
        const std::span<const int32_t> tab = lr.lru.expert_to_slot();
        for (int32_t e : ids) {
            if (e < 0 || e >= lr.desc.shape.experts) continue;
            if (tab[static_cast<std::size_t>(e)] >= 0) {
                ++win_hits;
            } else {
                ++win_misses;
            }
        }
        lr.lru.settle_accepted(rows, lr.desc.shape.top_k, ids);
        if (rows > 0 && !lr.promo_in_flight && lr.queued_claims.empty()) {
            lr.lru.observe_window(rows, lr.desc.shape.top_k, ids, static_cast<int>(i),
                                  lr.queued_claims);
        }
    }

    if (win_hits + win_misses > 0) {
        impl.stat_hits.fetch_add(win_hits, std::memory_order_relaxed);
        impl.stat_misses.fetch_add(win_misses, std::memory_order_relaxed);
        const float cur_miss =
            static_cast<float>(win_misses) / static_cast<float>(win_hits + win_misses);
        const float prev_ema = impl.miss_frac_ema.load(std::memory_order_relaxed);
        const float next_ema =
            prev_ema == 0.0f ? cur_miss
                             : (1.0f - k_miss_ema_alpha) * prev_ema + k_miss_ema_alpha * cur_miss;
        impl.miss_frac_ema.store(next_ema, std::memory_order_relaxed);
    }
}

SpillMoe::PrefillGuard SpillMoe::begin_prefill(int prompt_tokens, std::size_t need_scratch_bytes,
                                               Stream compute_stream) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::begin_prefill: null instance");
    Impl& impl = *impl_;
    if (prompt_tokens <= impl.crossover_tokens || impl.prefill.active) {
        return PrefillGuard(this, compute_stream, false);
    }

    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    if (impl.log_in_flight) {
        cuda::sync_download(impl.log_done_ev);
        impl.log_in_flight = false;
    }
    impl.window_active.store(false, std::memory_order_release);

    cuda::sync_setup(impl.copy_stream.get());
    if (compute_stream != nullptr) cuda::sync_setup(compute_stream);

    for (Impl::LayerRuntime& lr : impl.layers) {
        if (lr.promo_in_flight) {
            for (const PromoClaim& c : lr.active_claims) {
                lr.lru.land_claim(c);
                impl.stat_promotions.fetch_add(1, std::memory_order_relaxed);
            }
            lr.active_claims.clear();
            lr.promo_in_flight = false;
        }
        lr.queued_claims.clear();
    }

    std::size_t max_w13_stage = 0;
    std::size_t max_w2_stage = 0;
    for (const Impl::LayerRuntime& lr : impl.layers) {
        const std::size_t off_n =
            static_cast<std::size_t>(std::max(0, lr.desc.shape.experts - lr.live_slots));
        max_w13_stage = std::max(max_w13_stage, std::max<std::size_t>(1, off_n) * lr.desc.w13_stride_bytes);
        max_w2_stage = std::max(max_w2_stage, std::max<std::size_t>(1, off_n) * lr.desc.w2_stride_bytes);
    }
    const std::size_t map_bytes = static_cast<std::size_t>(impl.max_experts) * sizeof(int32_t);
    const std::size_t stage_total_bytes = 2u * (max_w13_stage + max_w2_stage + map_bytes);

    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    const bool got_mem = (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess);
    if (!got_mem) (void)cudaGetLastError();

    const std::size_t want_vram = stage_total_bytes + need_scratch_bytes;
    impl.prefill.lent_before_prefill = impl.lent_bytes;
    impl.prefill.lent_for_prefill = false;
    if (got_mem && free_vram < want_vram && !impl.is_fallback_vmm) {
        const std::size_t deficit = want_vram - free_vram;
        const std::size_t prev_lent = impl.lent_bytes;
        (void)impl.mutate_kv_lend(prev_lent + deficit, compute_stream);
        if (impl.lent_bytes > prev_lent) {
            impl.prefill.lent_for_prefill = true;
            max_w13_stage = 0;
            max_w2_stage = 0;
            for (const Impl::LayerRuntime& lr : impl.layers) {
                const std::size_t off_n =
                    static_cast<std::size_t>(std::max(0, lr.desc.shape.experts - lr.live_slots));
                max_w13_stage = std::max(max_w13_stage,
                                         std::max<std::size_t>(1, off_n) * lr.desc.w13_stride_bytes);
                max_w2_stage = std::max(max_w2_stage,
                                        std::max<std::size_t>(1, off_n) * lr.desc.w2_stride_bytes);
            }
        }
    }

    try {
        for (int b = 0; b < 2; ++b) {
            impl.prefill.w13_buf[b] = cuda::DeviceBuffer(max_w13_stage);
            impl.prefill.w2_buf[b] = cuda::DeviceBuffer(max_w2_stage);
            impl.prefill.miss_map_dev[b] = cuda::DeviceBuffer(map_bytes);
            auto pin = cuda::try_pin(map_bytes);
            SEPPIA_CHECK(pin.has_value(), "SpillMoe::begin_prefill: pin exhausted for miss_map");
            impl.prefill.miss_map_host[b] = std::move(*pin);
            impl.prefill.bank_layer[b] = -1;
            impl.prefill.bank_held[b] = false;
            impl.prefill.bank_used[b] = false;
        }
    } catch (...) {
        for (int b = 0; b < 2; ++b) {
            impl.prefill.w13_buf[b] = cuda::DeviceBuffer{};
            impl.prefill.w2_buf[b] = cuda::DeviceBuffer{};
            impl.prefill.miss_map_dev[b] = cuda::DeviceBuffer{};
            impl.prefill.miss_map_host[b] = cuda::PinnedHost{};
        }
        if (impl.prefill.lent_for_prefill) {
            (void)impl.mutate_kv_lend(impl.prefill.lent_before_prefill, compute_stream);
            impl.prefill.lent_for_prefill = false;
        }
        perf::state().note("spill_prefill_decode_fallback",
                           "2-bank prefill staging OOM; fell back to decode windows");
        return PrefillGuard(this, compute_stream, false);
    }

    impl.upload_slot_tables_async(compute_stream);
    impl.prefill.off_experts.assign(impl.layers.size(), {});
    impl.prefill.miss_slot_maps.assign(impl.layers.size(), {});
    impl.prefill.pe128_tokens.assign(impl.layers.size(), 0);
    for (std::size_t i = 0; i < impl.layers.size(); ++i) {
        const Impl::LayerRuntime& lr = impl.layers[i];
        const std::span<const int32_t> tab = lr.lru.expert_to_slot();
        auto& off = impl.prefill.off_experts[i];
        auto& map = impl.prefill.miss_slot_maps[i];
        map.assign(static_cast<std::size_t>(lr.desc.shape.experts), -1);
        for (int e = 0; e < lr.desc.shape.experts; ++e) {
            if (tab[static_cast<std::size_t>(e)] < 0) {
                map[static_cast<std::size_t>(e)] = static_cast<int32_t>(off.size());
                off.push_back(e);
            }
        }
        if (!impl.prefill.pe128_host[i]) {
            const std::size_t pe_bytes =
                static_cast<std::size_t>(k_pe128_tail_tokens) *
                static_cast<std::size_t>(lr.desc.shape.top_k) * sizeof(int32_t);
            if (auto pin = cuda::try_pin(pe_bytes)) {
                impl.prefill.pe128_host[i] = std::move(*pin);
            }
        }
    }

    impl.prefill.active = true;
    impl.prefill.stream = compute_stream;
    impl.prefetch_prefill_bank(0, 0);
    if (impl.layers.size() > 1u) {
        impl.prefetch_prefill_bank(1, 1);
    }
    return PrefillGuard(this, compute_stream, true);
}

void SpillMoe::abort() noexcept {
    if (impl_ == nullptr) return;
    if (impl_->bell_mapped) {
        std::atomic_ref<uint32_t> abort_flag(impl_->bell_host()->abort);
        abort_flag.store(1u, std::memory_order_release);
    }
    impl_->window_active.store(false, std::memory_order_release);
}

void SpillMoe::recover(Stream compute_stream) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::recover: null instance");
    Impl& impl = *impl_;
    abort();
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
    cuda::sync_setup(impl.copy_stream.get());
    if (impl.side_stream) cuda::sync_setup(impl.side_stream.get());

    impl.log_in_flight = false;
    {
        std::lock_guard lk(impl.err_mu);
        impl.server_err = nullptr;
    }

    auto* bell = impl.bell_host();
    std::atomic_ref<uint32_t>(bell->ring_ticket).store(0u, std::memory_order_relaxed);
    bell->meta = 0u;
    std::atomic_ref<uint32_t>(bell->done_ticket).store(0u, std::memory_order_relaxed);
    std::atomic_ref<uint32_t>(bell->abort).store(0u, std::memory_order_release);
    impl.last_served_ticket.store(0u, std::memory_order_release);

    CUDA_CHECK(cudaMemsetAsync(impl.d_seq.data(), 0, sizeof(uint32_t), compute_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_merge_state.data(), 0, sizeof(uint32_t), compute_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_log_all.data(), 0xFF,
                               impl.total_log_elems * sizeof(int32_t), compute_stream));

    for (Impl::LayerRuntime& lr : impl.layers) {
        lr.lru.cancel_in_flight();
        lr.promo_in_flight = false;
        lr.queued_claims.clear();
        lr.active_claims.clear();
    }
    impl.upload_slot_tables_async(compute_stream);
    cuda::sync_setup(compute_stream);
}

std::size_t SpillMoe::set_kv_lend_bytes(std::size_t target_lent_bytes, Stream compute_stream) {
    if (impl_ == nullptr) return 0;
    return impl_->mutate_kv_lend(target_lent_bytes, compute_stream);
}

void SpillMoe::set_reservoir(cuda::VmmReservoir* reservoir) noexcept {
    if (impl_ != nullptr) impl_->reservoir = reservoir;
}

SpillStats SpillMoe::stats(bool reset_request_counters) noexcept {
    SpillStats s{};
    if (impl_ == nullptr) return s;
    const uint64_t hits = reset_request_counters
                              ? impl_->stat_hits.exchange(0, std::memory_order_relaxed)
                              : impl_->stat_hits.load(std::memory_order_relaxed);
    const uint64_t misses = reset_request_counters
                                ? impl_->stat_misses.exchange(0, std::memory_order_relaxed)
                                : impl_->stat_misses.load(std::memory_order_relaxed);
    const uint64_t cpu_m = reset_request_counters
                               ? impl_->stat_cpu_misses.exchange(0, std::memory_order_relaxed)
                               : impl_->stat_cpu_misses.load(std::memory_order_relaxed);
    const uint64_t promos = reset_request_counters
                                ? impl_->stat_promotions.exchange(0, std::memory_order_relaxed)
                                : impl_->stat_promotions.load(std::memory_order_relaxed);
    s.is_active = true;
    s.mode = SpillMode::hybrid;
    s.hit_pct = (hits + misses > 0) ? (100.0 * static_cast<double>(hits) /
                                       static_cast<double>(hits + misses))
                                    : 100.0;
    s.cpu_misses = cpu_m;
    s.promotions = promos;
    s.crossover_tokens = impl_->crossover_tokens;
    s.miss_frac_ema = impl_->miss_frac_ema.load(std::memory_order_relaxed);
    return s;
}

int SpillMoe::layer_count() const noexcept {
    return impl_ != nullptr ? static_cast<int>(impl_->layers.size()) : 0;
}

int SpillMoe::live_slots(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return 0;
    }
    return impl_->layers[static_cast<std::size_t>(layer_index)].live_slots;
}

int SpillMoe::max_slots(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return 0;
    }
    return impl_->layers[static_cast<std::size_t>(layer_index)].max_slots;
}

int SpillMoe::crossover_tokens() const noexcept {
    return impl_ != nullptr ? impl_->crossover_tokens : 0;
}

std::size_t SpillMoe::lent_bytes() const noexcept {
    return impl_ != nullptr ? impl_->lent_bytes : 0;
}

bool SpillMoe::is_fallback_vmm() const noexcept {
    return impl_ != nullptr ? impl_->is_fallback_vmm : true;
}

}  // namespace seppia::models
