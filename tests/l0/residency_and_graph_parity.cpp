#include "l0_common.h"

#include "core/arena.h"
#include "core/cuda_check.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "models/common/graph.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "seppia/tier.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <variant>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

struct GraphKey {
    int rows = 0;
    int tag = 0;
    bool operator==(const GraphKey&) const noexcept = default;
};

void verify_vmm_heap_residency(const GpuContext& ctx) {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    cuda::Heap heap;
    heap.reserve(16 * k_mib);
    const std::size_t gran = std::max<std::size_t>(heap.granularity_bytes(), 2 * k_mib);
    const std::size_t slice_a = gran;
    const std::size_t slice_b = gran;

    auto* ptr_a = static_cast<uint32_t*>(heap.alloc(slice_a));
    SEPPIA_TEST_CHECK(ptr_a != nullptr);

    const std::size_t words_a = slice_a / sizeof(uint32_t);
    std::vector<uint32_t> pat_a(words_a);
    for (std::size_t i = 0; i < words_a; ++i) {
        pat_a[i] = static_cast<uint32_t>(i * 747796405u + 2891336453u);
    }
    CUDA_CHECK(cudaMemcpyAsync(ptr_a, pat_a.data(), slice_a, cudaMemcpyHostToDevice, ctx.stream.get()));
    ctx.sync();

    if (!heap.is_fallback()) {
        const std::size_t mapped_before = heap.mapped_bytes();
        heap.grow(mapped_before + slice_b);
        SEPPIA_TEST_CHECK(heap.mapped_bytes() >= mapped_before + slice_b);
        heap.shrink(mapped_before);
        SEPPIA_TEST_EQ(heap.mapped_bytes(), mapped_before);
        heap.grow(mapped_before + slice_b);
        SEPPIA_TEST_CHECK(heap.mapped_bytes() >= mapped_before + slice_b);
        heap.trim();
        SEPPIA_TEST_EQ(heap.mapped_bytes(), mapped_before);
    }

    std::vector<uint32_t> got_a(words_a, 0u);
    CUDA_CHECK(cudaMemcpyAsync(got_a.data(), ptr_a, slice_a, cudaMemcpyDeviceToHost, ctx.stream.get()));
    ctx.sync();
    SEPPIA_TEST_CHECK(got_a == pat_a);

    heap.release();
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});

    if (cuda::vmm_supported()) {
        cuda::Heap heap_a;
        cuda::Heap heap_b;
        heap_a.reserve(16 * k_mib);
        heap_b.reserve(16 * k_mib);
        const std::size_t g = std::max<std::size_t>(heap_a.granularity_bytes(), 2 * k_mib);
        heap_a.grow(g * 3);
        heap_b.grow(g);
        SEPPIA_TEST_EQ(heap_a.mapped_bytes(), g * 3);
        SEPPIA_TEST_EQ(heap_b.mapped_bytes(), g);

        auto moved = heap_a.detach_tail_chunks(g, g * 2);
        SEPPIA_TEST_EQ(heap_a.mapped_bytes(), g);
        SEPPIA_TEST_CHECK(!moved.empty());
        heap_b.attach_tail_chunks(std::move(moved));
        SEPPIA_TEST_EQ(heap_b.mapped_bytes(), g * 3);

        auto back = heap_b.detach_tail_chunks(g, g * 2);
        SEPPIA_TEST_EQ(heap_b.mapped_bytes(), g);
        heap_a.attach_tail_chunks(std::move(back));
        SEPPIA_TEST_EQ(heap_a.mapped_bytes(), g * 3);

        {
            auto dropped = heap_a.detach_tail_chunks(g, g);
            SEPPIA_TEST_EQ(heap_a.mapped_bytes(), g * 2);
        }

        std::vector<cuda::VmmChunk> bad_chunks;
        bad_chunks.emplace_back();
        SEPPIA_TEST_THROWS(heap_b.attach_tail_chunks(std::move(bad_chunks)), std::invalid_argument);
        SEPPIA_TEST_EQ(heap_b.mapped_bytes(), g);

        heap_a.release();
        heap_b.release();
    }
}

void verify_graph_and_park_restore_parity(const GpuContext& ctx) {
    constexpr int k_hidden = 512;
    constexpr int k_inter = 1024;
    constexpr int k_max_m = 4;

    Rng rng(20261215);
    const std::vector<float> nw_f = randn(rng, k_hidden, 0.25, 1.0);
    const std::vector<float> fc1_f = randn(rng, static_cast<std::size_t>(2 * k_inter) * k_hidden, 0.04);
    const std::vector<float> fc2_f = randn(rng, static_cast<std::size_t>(k_hidden) * k_inter, 0.04);
    const std::vector<float> x_f = randn_bf16(rng, static_cast<std::size_t>(k_max_m) * k_hidden, 0.5);

    DeviceArray<uint16_t> d_nw_bf16(to_bf16(nw_f));
    DeviceArray<uint16_t> d_fc1_bf16(to_bf16(fc1_f));
    DeviceArray<uint16_t> d_fc2_bf16(to_bf16(fc2_f));

    DeviceArray<uint8_t> d_fc1_i8(static_cast<std::size_t>(2 * k_inter) * k_hidden);
    DeviceArray<float> d_fc1_sc(2 * k_inter);
    kernels::dense::quantize_int8_rows(d_fc1_bf16.get(), 2 * k_inter, k_hidden, d_fc1_i8.get(),
                                       d_fc1_sc.get(), ctx.stream.get());

    DeviceArray<uint8_t> d_fc2_i8(static_cast<std::size_t>(k_hidden) * k_inter);
    DeviceArray<float> d_fc2_sc(k_hidden);
    kernels::dense::quantize_int8_rows(d_fc2_bf16.get(), k_hidden, k_inter, d_fc2_i8.get(),
                                       d_fc2_sc.get(), ctx.stream.get());
    ctx.sync();

    weights::Dense w_fc1{};
    w_fc1.data = d_fc1_i8.get();
    w_fc1.scales = d_fc1_sc.get();
    w_fc1.rows = 2 * k_inter;
    w_fc1.cols = k_hidden;
    w_fc1.format = weights::DenseFormat::int8;

    weights::Dense w_fc2{};
    w_fc2.data = d_fc2_i8.get();
    w_fc2.scales = d_fc2_sc.get();
    w_fc2.rows = k_hidden;
    w_fc2.cols = k_inter;
    w_fc2.format = weights::DenseFormat::int8;

    const nn::RmsNorm<__nv_bfloat16> norm{
        reinterpret_cast<const __nv_bfloat16*>(d_nw_bf16.get()), 1e-6f};
    const nn::Mlp mlp{
        .fc1 = nn::Linear{w_fc1, nullptr, &ctx.facts, &ctx.paths},
        .up = {},
        .fc2 = nn::Linear{w_fc2, nullptr, &ctx.facts, &ctx.paths},
        .act = nn::Activation::swiglu,
    };

    DeviceArray<uint16_t> d_x(to_bf16(x_f));
    DeviceArray<uint16_t> d_y(static_cast<std::size_t>(k_max_m) * k_hidden);

    nn::Ctx meas = nn::Ctx::measure();
    {
        auto sc = meas.scope();
        const nn::Tensor<const __nv_bfloat16> tx{nullptr, k_max_m, k_hidden};
        const nn::Tensor<__nv_bfloat16> ty{nullptr, k_max_m, k_hidden};
        mlp.forward(meas, norm, tx, ty);
    }
    const std::size_t scratch_bytes = std::max<std::size_t>(meas.total_bytes(), 4096u);
    cuda::Arena scratch(scratch_bytes);

    auto run_forward = [&](int m) {
        nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
        auto sc = c.scope();
        const nn::Tensor<const __nv_bfloat16> tx{
            reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, k_hidden};
        const nn::Tensor<__nv_bfloat16> ty{
            reinterpret_cast<__nv_bfloat16*>(d_y.get()), m, k_hidden};
        mlp.forward(c, norm, tx, ty);
    };
    auto poison_all = [&] {
        d_y.poison_nan(ctx.stream.get());
        CUDA_CHECK(cudaMemsetAsync(scratch.data(), 0xFF, scratch.capacity_bytes(), ctx.stream.get()));
    };
    auto download_prefix_f64 = [&](int m) {
        const auto h = bf16_download(d_y);
        std::vector<double> out(static_cast<std::size_t>(m) * k_hidden);
        for (std::size_t i = 0; i < out.size(); ++i) {
            SEPPIA_TEST_CHECK(std::isfinite(h[i]));
            out[i] = static_cast<double>(h[i]);
        }
        return out;
    };

    poison_all();
    run_forward(1);
    ctx.sync();
    const std::vector<double> eager_m1 = download_prefix_f64(1);

    poison_all();
    run_forward(4);
    ctx.sync();
    const std::vector<double> eager_m4 = download_prefix_f64(4);

    perf::GraphStats gstats;
    model::GraphCache<GraphKey, std::monostate, 2> cache;

    for (int rep = 0; rep < 3; ++rep) {
        for (int m : {1, 4}) {
            poison_all();
            const GraphKey key{m, 0};
            const auto res =
                model::capture_or_replay(cache, key, ctx.stream.get(), [&] { run_forward(m); });
            model::record_graph_result(gstats, res, "residency_graph_fallback");
            ctx.sync();

            SEPPIA_TEST_CHECK(res.status != model::GraphReplay::fallback);
            if (rep == 0) {
                SEPPIA_TEST_CHECK(res.status == model::GraphReplay::captured);
            } else {
                SEPPIA_TEST_CHECK(res.status == model::GraphReplay::hit);
            }

            const auto got_all = bf16_download(d_y);
            const std::vector<float> got(got_all.begin(),
                                         got_all.begin() + static_cast<std::ptrdiff_t>(m * k_hidden));
            const auto& ref = (m == 1) ? eager_m1 : eager_m4;
            SEPPIA_TEST_EQ(rel_l2(got, ref), 0.0);
            SEPPIA_TEST_NEAR(rms_ratio(got, ref), 1.0, 1e-12);
        }
    }

    SEPPIA_TEST_CHECK(gstats.seen.load(std::memory_order_acquire));
    SEPPIA_TEST_CHECK(!gstats.off.load(std::memory_order_acquire));
    SEPPIA_TEST_EQ(gstats.captures.load(std::memory_order_acquire), 2);
    SEPPIA_TEST_EQ(gstats.replays.load(std::memory_order_acquire), 6);

    poison_all();
    const auto evict_res = model::capture_or_replay(cache, GraphKey{2, 1}, ctx.stream.get(),
                                                    [&] { run_forward(2); });
    ctx.sync();
    SEPPIA_TEST_CHECK(evict_res.status == model::GraphReplay::captured);
    SEPPIA_TEST_EQ(cache.entries.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(!cache.contains(GraphKey{1, 0}));
    SEPPIA_TEST_CHECK(cache.contains(GraphKey{4, 0}));
    SEPPIA_TEST_CHECK(cache.contains(GraphKey{2, 1}));

    const std::size_t snap_bytes = d_x.bytes() + d_fc1_i8.bytes() + d_fc2_i8.bytes();
    tier::Settings tset{};
    tset.host_mode = tier::HostMode::fixed_bytes;
    tset.host_budget_bytes = snap_bytes * 2u;
    tset.min_park_tokens = 4;
    tier::Fingerprint fp{};
    fp.model_hash = 0x5E991A0000000001ULL;
    auto store = tier::make(tset, fp, snap_bytes);
    SEPPIA_TEST_CHECK(store != nullptr);

    const std::array<ConstDeviceSpan, 3> src_spans = {
        ConstDeviceSpan{d_x.get(), d_x.bytes()},
        ConstDeviceSpan{d_fc1_i8.get(), d_fc1_i8.bytes()},
        ConstDeviceSpan{d_fc2_i8.get(), d_fc2_i8.bytes()},
    };
    tier::Entry entry{};
    entry.tokens = {10, 20, 30, 40, 50, 60};
    const auto parked_id = store->park(std::move(entry), src_spans, ctx.stream.get());
    SEPPIA_TEST_CHECK(parked_id.has_value());

    d_x.poison(0xAA, ctx.stream.get());
    d_fc1_i8.poison(0x55, ctx.stream.get());
    d_fc2_i8.poison(0x33, ctx.stream.get());
    ctx.sync();

    const std::array<DeviceSpan, 3> dst_spans = {
        DeviceSpan{d_x.get(), d_x.bytes()},
        DeviceSpan{d_fc1_i8.get(), d_fc1_i8.bytes()},
        DeviceSpan{d_fc2_i8.get(), d_fc2_i8.bytes()},
    };
    SEPPIA_TEST_CHECK(store->restore(*parked_id, dst_spans, ctx.stream.get()));

    poison_all();
    const auto post_res =
        model::capture_or_replay(cache, GraphKey{4, 0}, ctx.stream.get(), [&] { run_forward(4); });
    ctx.sync();
    SEPPIA_TEST_CHECK(post_res.status == model::GraphReplay::hit);

    const auto post_y = bf16_download(d_y);
    SEPPIA_TEST_EQ(rel_l2(post_y, eager_m4), 0.0);
    SEPPIA_TEST_NEAR(rms_ratio(post_y, eager_m4), 1.0, 1e-12);

    store->clear();
    cache.clear();
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("residency_and_graph_parity", [] {
        GpuContext ctx;
        // Warm CUDA context + cuBLASLt singleton handles before capturing steady-state VramScope baseline.
        verify_graph_and_park_restore_parity(ctx);
        ctx.sync();

        VramScope vram;
        verify_vmm_heap_residency(ctx);
        verify_graph_and_park_restore_parity(ctx);
        ctx.sync();
        vram.check_clean("residency_and_graph_parity");

        std::printf("PASS residency_and_graph_parity: eager==graph (3x rel_l2=0), VMM grow/shrink/trim, "
                    "tier park->poison->restore parity, VramScope clean\n");
    });
}
