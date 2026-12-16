#include "l0_common.h"

#include "kernels/moe/cache.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace cache = seppia::kernels::moe::cache;
namespace moe = seppia::kernels::moe;

namespace {

constexpr int k_experts = 16;
constexpr int k_slots = 4;
constexpr std::size_t k_stride = 4096 + 48;
constexpr std::size_t k_factor_stride = sizeof(float);

uint8_t pattern(int expert, std::size_t b) noexcept {
    return static_cast<uint8_t>((expert * 37 + static_cast<int>(b % 251)) & 0xff);
}

struct Fixture {
    GpuContext ctx;
    cuda::MappedHost host_w;
    cuda::MappedHost host_f;
    cuda::DeviceBuffer pool_w;
    cuda::DeviceBuffer pool_f;
    cuda::DeviceBuffer table_mem;
    cache::Table t{};

    Fixture() {
        auto w = cuda::try_map(k_experts * k_stride);
        auto f = cuda::try_map(k_experts * k_factor_stride);
        SEPPIA_TEST_CHECK(w.has_value() && f.has_value());
        host_w = std::move(*w);
        host_f = std::move(*f);
        auto* hw = static_cast<uint8_t*>(host_w.data());
        auto* hf = static_cast<float*>(host_f.data());
        for (int e = 0; e < k_experts; ++e) {
            for (std::size_t b = 0; b < k_stride; ++b) hw[e * k_stride + b] = pattern(e, b);
            hf[e] = static_cast<float>(e) + 0.5f;
        }
        pool_w = cuda::DeviceBuffer(k_slots * k_stride);
        pool_f = cuda::DeviceBuffer(k_slots * 16);
        table_mem = cuda::DeviceBuffer(cache::bytes(k_experts, k_slots));
        t = cache::bind(table_mem.data(), k_experts, k_slots);
        t.planes[0] = cache::Plane{static_cast<const std::byte*>(host_w.device_ptr()),
                                   static_cast<std::byte*>(pool_w.data()), k_stride};
        t.planes[1] = cache::Plane{static_cast<const std::byte*>(host_f.device_ptr()),
                                   static_cast<std::byte*>(pool_f.data()), k_factor_stride};
        t.plane_count = 2;
        cache::seed(t, ctx.stream.get());
        ctx.sync();
    }

    std::vector<int32_t> remap(const std::vector<int32_t>& idx) {
        DeviceArray<int32_t> d_idx(idx);
        DeviceArray<int32_t> d_out(idx.size());
        cache::remap(t, d_idx.get(), static_cast<int>(idx.size()), d_out.get(), ctx.stream.get());
        cache::fill(t, ctx.facts.sms, ctx.stream.get());
        ctx.sync();
        return d_out.download();
    }

    std::vector<int32_t> expert_slot() const {
        std::vector<int32_t> out(k_experts);
        CUDA_CHECK(cudaMemcpy(out.data(), t.expert_slot, out.size() * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        return out;
    }

    cache::Stats stats() const {
        cache::Stats s{};
        CUDA_CHECK(cudaMemcpy(&s, t.stats, sizeof(s), cudaMemcpyDeviceToHost));
        return s;
    }

    void expect_slot_holds(int slot, int expert) const {
        std::vector<uint8_t> w(k_stride);
        CUDA_CHECK(cudaMemcpy(w.data(), static_cast<const uint8_t*>(pool_w.data()) + slot * k_stride,
                              k_stride, cudaMemcpyDeviceToHost));
        for (std::size_t b = 0; b < k_stride; ++b) SEPPIA_TEST_CHECK(w[b] == pattern(expert, b));
        float f = 0.0f;
        CUDA_CHECK(cudaMemcpy(&f, static_cast<const std::byte*>(pool_f.data()) + slot * k_factor_stride,
                              sizeof(f), cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(f, static_cast<float>(expert) + 0.5f);
    }
};

void test_seed_and_hits(Fixture& fx) {
    for (int s = 0; s < k_slots; ++s) fx.expect_slot_holds(s, s);
    const std::vector<int32_t> out = fx.remap({3, 0, 1, 3});
    SEPPIA_TEST_CHECK(out == (std::vector<int32_t>{3, 0, 1, 3}));
    const cache::Stats s = fx.stats();
    SEPPIA_TEST_EQ(s.hits, 3ULL);
    SEPPIA_TEST_EQ(s.misses, 0ULL);
}

void test_lru_eviction(Fixture& fx) {
    (void)fx.remap({1, 2, 3});
    const std::vector<int32_t> out = fx.remap({5});
    SEPPIA_TEST_EQ(out[0], 0);
    fx.expect_slot_holds(0, 5);
    const std::vector<int32_t> es = fx.expert_slot();
    SEPPIA_TEST_EQ(es[0], -1);
    SEPPIA_TEST_EQ(es[5], 0);
    const cache::Stats s = fx.stats();
    SEPPIA_TEST_EQ(s.hits, 6ULL);
    SEPPIA_TEST_EQ(s.misses, 1ULL);
}

void test_active_set_pinning(Fixture& fx) {
    const std::vector<int32_t> out = fx.remap({7, 1, 9, 1});
    SEPPIA_TEST_EQ(out[1], 1);
    SEPPIA_TEST_EQ(out[3], 1);
    SEPPIA_TEST_EQ(out[0], 2);
    SEPPIA_TEST_EQ(out[2], 3);
    fx.expect_slot_holds(1, 1);
    fx.expect_slot_holds(2, 7);
    fx.expect_slot_holds(3, 9);
    fx.expect_slot_holds(0, 5);
    const std::vector<int32_t> es = fx.expert_slot();
    SEPPIA_TEST_EQ(es[2], -1);
    SEPPIA_TEST_EQ(es[3], -1);
}

void test_split_tiles_preserves_cache(Fixture& fx) {
    const std::vector<int32_t> es_before = fx.expert_slot();
    const std::vector<int> experts{1, 8, 9, 10, 11, 12};
    std::vector<moe::TileDesc> tiles;
    for (std::size_t i = 0; i < experts.size(); ++i) {
        const int e = experts[i];
        tiles.push_back(moe::TileDesc{e, static_cast<int32_t>(i) * 64, 32, 0});
        tiles.push_back(moe::TileDesc{e, static_cast<int32_t>(i) * 64 + 32, 32, 0});
    }
    const int n_tiles = static_cast<int>(tiles.size());
    DeviceArray<moe::TileDesc> d_tiles(tiles);
    DeviceArray<int32_t> d_n(std::vector<int32_t>{n_tiles});
    DeviceArray<moe::TileDesc> d_hit(tiles.size());
    DeviceArray<int32_t> d_hit_n(1);
    DeviceArray<moe::TileDesc> d_miss(tiles.size());
    DeviceArray<int32_t> d_miss_n(1);
    moe::RouteWork work{};
    work.tiles = d_tiles.get();
    work.tiles_n = d_n.get();

    DeviceArray<int32_t> d_miss_exp(k_experts);
    DeviceArray<int32_t> d_miss_exp_n(1);
    const cache::Stats before = fx.stats();
    cache::split_tiles(fx.t, work, d_hit.get(), d_hit_n.get(), d_miss.get(), d_miss_n.get(),
                       d_miss_exp.get(), d_miss_exp_n.get(), fx.ctx.stream.get());
    fx.ctx.sync();
    SEPPIA_TEST_EQ(d_miss_exp_n.download()[0], 4);

    const int got_hit = d_hit_n.download()[0];
    const int got_miss = d_miss_n.download()[0];
    SEPPIA_TEST_EQ(got_hit, 4);
    SEPPIA_TEST_EQ(got_miss, 8);
    SEPPIA_TEST_CHECK(fx.expert_slot() == es_before);

    const std::vector<moe::TileDesc> hit_out = d_hit.download();
    const std::vector<moe::TileDesc> miss_out = d_miss.download();
    std::set<int32_t> hit_experts;
    for (int i = 0; i < got_hit; i += 2) {
        const int slot = hit_out[static_cast<std::size_t>(i)].expert;
        SEPPIA_TEST_EQ(hit_out[static_cast<std::size_t>(i + 1)].expert, slot);
        const int src = hit_out[static_cast<std::size_t>(i)].pair_begin / 64;
        const int e = experts[static_cast<std::size_t>(src)];
        SEPPIA_TEST_EQ(slot, es_before[static_cast<std::size_t>(e)]);
        fx.expect_slot_holds(slot, e);
        hit_experts.insert(e);
    }
    SEPPIA_TEST_CHECK(hit_experts == (std::set<int32_t>{1, 9}));

    std::set<int32_t> miss_experts;
    for (int i = 0; i < got_miss; i += 2) {
        const int e = miss_out[static_cast<std::size_t>(i)].expert;
        SEPPIA_TEST_EQ(miss_out[static_cast<std::size_t>(i + 1)].expert, e);
        SEPPIA_TEST_EQ(es_before[static_cast<std::size_t>(e)], -1);
        miss_experts.insert(e);
    }
    SEPPIA_TEST_CHECK(miss_experts == (std::set<int32_t>{8, 10, 11, 12}));

    const cache::Stats after = fx.stats();
    SEPPIA_TEST_EQ(after.hits - before.hits, 2ULL);
    SEPPIA_TEST_EQ(after.misses - before.misses, 4ULL);

    constexpr int k_stage_cap = 2;
    cuda::DeviceBuffer stage_w(k_stage_cap * k_stride);
    cuda::DeviceBuffer stage_f(k_stage_cap * 16);
    cache::StagePlanes sp{};
    sp.planes[0] = cache::Plane{static_cast<const std::byte*>(fx.host_w.device_ptr()),
                                static_cast<std::byte*>(stage_w.data()), k_stride};
    sp.planes[1] = cache::Plane{static_cast<const std::byte*>(fx.host_f.device_ptr()),
                                static_cast<std::byte*>(stage_f.data()), k_factor_stride};
    sp.plane_count = 2;
    DeviceArray<moe::TileDesc> d_batch(tiles.size());
    DeviceArray<int32_t> d_batch_n(1);
    DeviceArray<int32_t> d_batch_cnt(1);
    std::set<int32_t> staged_seen;
    for (int start = 0; start < 4; start += k_stage_cap) {
        cache::stage_batch(k_experts, d_miss.get(), d_miss_n.get(), d_miss_exp.get(),
                           d_miss_exp_n.get(), start, k_stage_cap, d_batch.get(), d_batch_n.get(),
                           d_batch_cnt.get(), sp, fx.ctx.facts.sms, fx.ctx.stream.get());
        fx.ctx.sync();
        SEPPIA_TEST_EQ(d_batch_cnt.download()[0], 2);
        const int bn = d_batch_n.download()[0];
        SEPPIA_TEST_EQ(bn, 4);
        const std::vector<moe::TileDesc> bout = d_batch.download();
        for (int i = 0; i < bn; i += 2) {
            const int s = bout[static_cast<std::size_t>(i)].expert;
            SEPPIA_TEST_CHECK(s >= 0 && s < k_stage_cap);
            SEPPIA_TEST_EQ(bout[static_cast<std::size_t>(i + 1)].expert, s);
            const int src = bout[static_cast<std::size_t>(i)].pair_begin / 64;
            const int e = experts[static_cast<std::size_t>(src)];
            staged_seen.insert(e);
            std::vector<uint8_t> w(k_stride);
            CUDA_CHECK(cudaMemcpy(w.data(), static_cast<const uint8_t*>(stage_w.data()) + s * k_stride,
                                  k_stride, cudaMemcpyDeviceToHost));
            for (std::size_t b = 0; b < k_stride; ++b) SEPPIA_TEST_CHECK(w[b] == pattern(e, b));
        }
    }
    SEPPIA_TEST_CHECK(staged_seen == miss_experts);
    SEPPIA_TEST_CHECK(fx.expert_slot() == es_before);
}

void test_resize_shrink_and_regrow(Fixture& fx) {
    cache::resize(fx.t, 2, fx.ctx.stream.get());
    fx.ctx.sync();
    SEPPIA_TEST_EQ(fx.t.live_slots, 2);

    const std::vector<int32_t> es_shrunk = fx.expert_slot();
    SEPPIA_TEST_EQ(es_shrunk[5], 0);
    SEPPIA_TEST_EQ(es_shrunk[1], 1);
    SEPPIA_TEST_EQ(es_shrunk[7], -1);
    SEPPIA_TEST_EQ(es_shrunk[9], -1);

    const std::vector<int32_t> out_small = fx.remap({13, 14});
    SEPPIA_TEST_CHECK(out_small[0] >= 0 && out_small[0] < 2);
    SEPPIA_TEST_CHECK(out_small[1] >= 0 && out_small[1] < 2);
    SEPPIA_TEST_CHECK(out_small[0] != out_small[1]);
    fx.expect_slot_holds(out_small[0], 13);
    fx.expect_slot_holds(out_small[1], 14);

    cache::resize(fx.t, k_slots, fx.ctx.stream.get());
    fx.ctx.sync();
    SEPPIA_TEST_EQ(fx.t.live_slots, k_slots);
    SEPPIA_TEST_EQ(fx.t.min_occupied_slots, 2);

    const std::vector<int32_t> out_regrow = fx.remap({4, 6});
    SEPPIA_TEST_EQ(out_regrow[0], 2);
    SEPPIA_TEST_EQ(out_regrow[1], 3);
    fx.expect_slot_holds(2, 4);
    fx.expect_slot_holds(3, 6);
    const std::vector<int32_t> es_regrow = fx.expert_slot();
    SEPPIA_TEST_EQ(es_regrow[13], out_small[0]);
    SEPPIA_TEST_EQ(es_regrow[14], out_small[1]);
    SEPPIA_TEST_EQ(es_regrow[4], 2);
    SEPPIA_TEST_EQ(es_regrow[6], 3);
}

void test_wide_fast_hit_and_miss() {
    constexpr int k_e = 128;
    constexpr int k_s = 64;
    GpuContext ctx;
    auto hw = cuda::try_map(k_e * k_stride);
    SEPPIA_TEST_CHECK(hw.has_value());
    auto* hp = static_cast<uint8_t*>(hw->data());
    for (int e = 0; e < k_e; ++e) {
        for (std::size_t b = 0; b < k_stride; ++b) hp[e * k_stride + b] = pattern(e, b);
    }
    cuda::DeviceBuffer pool(k_s * k_stride);
    cuda::DeviceBuffer tbl(cache::bytes(k_e, k_s));
    cache::Table t = cache::bind(tbl.data(), k_e, k_s);
    t.planes[0] = cache::Plane{static_cast<const std::byte*>(hw->device_ptr()),
                               static_cast<std::byte*>(pool.data()), k_stride};
    t.plane_count = 1;
    cache::seed(t, ctx.stream.get());
    ctx.sync();

    std::vector<int32_t> hit_in(64);
    for (int i = 0; i < 64; ++i) hit_in[static_cast<std::size_t>(i)] = i % 24;
    DeviceArray<int32_t> d_in(hit_in);
    DeviceArray<int32_t> d_out(64);
    cache::remap(t, d_in.get(), 64, d_out.get(), ctx.stream.get());
    cache::fill(t, ctx.facts.sms, ctx.stream.get());
    ctx.sync();

    const std::vector<int32_t> out = d_out.download();
    for (int i = 0; i < 64; ++i) SEPPIA_TEST_EQ(out[static_cast<std::size_t>(i)], i % 24);
    cache::Stats st{};
    CUDA_CHECK(cudaMemcpy(&st, t.stats, sizeof(st), cudaMemcpyDeviceToHost));
    SEPPIA_TEST_EQ(st.hits, 24ULL);
    SEPPIA_TEST_EQ(st.misses, 0ULL);

    std::vector<int32_t> miss_in = hit_in;
    miss_in[63] = 100;
    d_in.upload(miss_in);
    cache::remap(t, d_in.get(), 64, d_out.get(), ctx.stream.get());
    cache::fill(t, ctx.facts.sms, ctx.stream.get());
    ctx.sync();
    const std::vector<int32_t> out2 = d_out.download();
    const int slot100 = out2[63];
    SEPPIA_TEST_CHECK(slot100 >= 0 && slot100 < k_s);
    std::vector<uint8_t> got(k_stride);
    CUDA_CHECK(cudaMemcpy(got.data(), static_cast<const uint8_t*>(pool.data()) + slot100 * k_stride,
                          k_stride, cudaMemcpyDeviceToHost));
    for (std::size_t b = 0; b < k_stride; ++b) SEPPIA_TEST_CHECK(got[b] == pattern(100, b));
    CUDA_CHECK(cudaMemcpy(&st, t.stats, sizeof(st), cudaMemcpyDeviceToHost));
    SEPPIA_TEST_EQ(st.misses, 1ULL);
}

void test_fetch_scratch_zero_lru_and_overflow(bool fast) {
    GpuContext ctx;
    constexpr int k_e = 24;
    constexpr int k_fetch = 8;
    const std::size_t odd_stride = fast ? 1029u : 4099u;

    std::array<cuda::MappedHost, cache::k_max_planes> host_planes;
    std::array<cuda::DeviceBuffer, cache::k_max_planes> dev_planes;
    for (int p = 0; p < cache::k_max_planes; ++p) {
        auto m = cuda::try_map(k_e * odd_stride);
        SEPPIA_TEST_CHECK(m.has_value());
        host_planes[static_cast<std::size_t>(p)] = std::move(*m);
        auto* hp = static_cast<uint8_t*>(host_planes[static_cast<std::size_t>(p)].data());
        for (int e = 0; e < k_e; ++e) {
            for (std::size_t b = 0; b < odd_stride; ++b) {
                hp[static_cast<std::size_t>(e) * odd_stride + b] =
                    static_cast<uint8_t>((pattern(e, b) + p * 19) & 0xFF);
            }
        }
        dev_planes[static_cast<std::size_t>(p)] = cuda::DeviceBuffer(k_fetch * odd_stride);
    }

    cuda::DeviceBuffer tbl_mem(cache::bytes(k_e, 0, k_fetch));
    cache::Table t = cache::bind(tbl_mem.data(), k_e, 0, k_fetch);
    for (int p = 0; p < cache::k_max_planes; ++p) {
        t.planes[p] = cache::Plane{
            static_cast<const std::byte*>(host_planes[static_cast<std::size_t>(p)].device_ptr()),
            static_cast<std::byte*>(dev_planes[static_cast<std::size_t>(p)].data()),
            odd_stride,
        };
    }
    t.plane_count = cache::k_max_planes;
    cache::seed(t, ctx.stream.get());
    ctx.sync();

    {
        const std::vector<int32_t> dup_in{5, 5, 5, 12, 12};
        DeviceArray<int32_t> d_in(dup_in);
        DeviceArray<int32_t> d_out(dup_in.size());
        cache::remap(t, d_in.get(), static_cast<int>(dup_in.size()), d_out.get(), ctx.stream.get());
        cache::fill(t, ctx.facts.sms, ctx.stream.get());
        ctx.sync();

        uint32_t ctl[3]{};
        CUDA_CHECK(cudaMemcpy(ctl, t.ctl, sizeof(ctl), cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(ctl[2], 2u);
        const auto out = d_out.download();
        SEPPIA_TEST_EQ(out[0], out[1]);
        SEPPIA_TEST_EQ(out[1], out[2]);
        SEPPIA_TEST_EQ(out[3], out[4]);
        SEPPIA_TEST_CHECK(out[0] != out[3]);

        for (int p = 0; p < cache::k_max_planes; ++p) {
            std::vector<uint8_t> got(odd_stride, 0);
            CUDA_CHECK(cudaMemcpy(
                got.data(),
                static_cast<const uint8_t*>(dev_planes[static_cast<std::size_t>(p)].data()) +
                    static_cast<std::size_t>(out[0]) * odd_stride,
                odd_stride, cudaMemcpyDeviceToHost));
            const auto* ref =
                static_cast<const uint8_t*>(host_planes[static_cast<std::size_t>(p)].data()) +
                5 * odd_stride;
            SEPPIA_TEST_CHECK(std::memcmp(got.data(), ref, odd_stride) == 0);
        }

        DeviceArray<int32_t> d_too_many(k_fetch + 1);
        DeviceArray<int32_t> d_too_out(k_fetch + 1);
        SEPPIA_TEST_THROWS(
            cache::remap(t, d_too_many.get(), k_fetch + 1, d_too_out.get(), ctx.stream.get()),
            std::runtime_error);
    }

    {
        constexpr int k_lru = 2;
        constexpr int k_total_phys = k_fetch + k_lru;
        cuda::DeviceBuffer pool(k_total_phys * odd_stride);
        cuda::DeviceBuffer tmem(cache::bytes(k_e, k_lru, k_fetch));
        cache::Table mt = cache::bind(tmem.data(), k_e, k_lru, k_fetch);
        mt.planes[0] = cache::Plane{static_cast<const std::byte*>(host_planes[0].device_ptr()),
                                    static_cast<std::byte*>(pool.data()), odd_stride};
        mt.plane_count = 1;
        cache::seed(mt, ctx.stream.get());
        ctx.sync();

        const std::vector<int32_t> over_in{10, 11, 12, 13, 14, 15};
        DeviceArray<int32_t> d_in(over_in);
        DeviceArray<int32_t> d_out(over_in.size());
        cache::remap(mt, d_in.get(), static_cast<int>(over_in.size()), d_out.get(), ctx.stream.get());
        cache::fill(mt, ctx.facts.sms, ctx.stream.get());
        ctx.sync();
        const auto out = d_out.download();
        for (std::size_t i = 0; i < over_in.size(); ++i) {
            SEPPIA_TEST_CHECK(out[i] >= 0 && out[i] < k_total_phys);
            std::vector<uint8_t> got(odd_stride, 0);
            CUDA_CHECK(cudaMemcpy(
                got.data(),
                static_cast<const uint8_t*>(pool.data()) + static_cast<std::size_t>(out[i]) * odd_stride,
                odd_stride, cudaMemcpyDeviceToHost));
            const auto* ref = static_cast<const uint8_t*>(host_planes[0].data()) +
                              static_cast<std::size_t>(over_in[i]) * odd_stride;
            SEPPIA_TEST_CHECK(std::memcmp(got.data(), ref, odd_stride) == 0);
        }

        cache::resize(mt, 0, ctx.stream.get());
        cache::remap(mt, d_in.get(), static_cast<int>(over_in.size()), d_out.get(), ctx.stream.get());
        cache::fill(mt, ctx.facts.sms, ctx.stream.get());
        ctx.sync();
        for (int32_t s : d_out.download()) {
            SEPPIA_TEST_CHECK(s >= 0 && s < k_fetch);
        }
        cache::resize(mt, k_lru, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(mt.live_slots, k_lru);
    }

    {
        constexpr int k_e2 = 160;
        constexpr int k_s2 = 128;
        const std::size_t s2_stride = fast ? 1024u : 4096u;
        auto hw = cuda::try_map(k_e2 * s2_stride);
        SEPPIA_TEST_CHECK(hw.has_value());
        auto* hp = static_cast<uint8_t*>(hw->data());
        for (int e = 0; e < k_e2; ++e) {
            for (std::size_t b = 0; b < s2_stride; ++b) {
                hp[static_cast<std::size_t>(e) * s2_stride + b] = pattern(e, b);
            }
        }
        for (bool use_pdl : {false, true}) {
            if (use_pdl && !ctx.facts.has_pdl) continue;
            cuda::DeviceBuffer pool(k_s2 * s2_stride);
            cuda::DeviceBuffer tmem(cache::bytes(k_e2, k_s2));
            cache::Table pt = cache::bind(tmem.data(), k_e2, k_s2);
            pt.planes[0] = cache::Plane{static_cast<const std::byte*>(hw->device_ptr()),
                                        static_cast<std::byte*>(pool.data()), s2_stride};
            pt.plane_count = 1;
            cache::seed(pt, ctx.stream.get());
            ctx.sync();

            for (int n : {8, 32, 33, 64, 65, 128}) {
                std::vector<int32_t> miss_wave(static_cast<std::size_t>(n));
                for (int i = 0; i < n; ++i) miss_wave[static_cast<std::size_t>(i)] = (i == 0) ? 140 : (i % 16);
                DeviceArray<int32_t> d_in(miss_wave);
                DeviceArray<int32_t> d_out(static_cast<std::size_t>(n));
                cache::remap(pt, d_in.get(), n, d_out.get(), ctx.stream.get(), use_pdl);
                cache::fill(pt, ctx.facts.sms, ctx.stream.get(), use_pdl);
                std::vector<int32_t> hit_wave(static_cast<std::size_t>(n), 140);
                DeviceArray<int32_t> d_hit_in(hit_wave);
                DeviceArray<int32_t> d_hit_out(static_cast<std::size_t>(n));
                cache::remap(pt, d_hit_in.get(), n, d_hit_out.get(), ctx.stream.get(), use_pdl);
                cache::fill(pt, ctx.facts.sms, ctx.stream.get(), use_pdl);
                ctx.sync();
                uint32_t ctl[3]{};
                CUDA_CHECK(cudaMemcpy(ctl, pt.ctl, sizeof(ctl), cudaMemcpyDeviceToHost));
                SEPPIA_TEST_EQ(ctl[2], 0u);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_cache", [fast] {
        Fixture fx;
        test_seed_and_hits(fx);
        test_lru_eviction(fx);
        test_active_set_pinning(fx);
        test_split_tiles_preserves_cache(fx);
        test_resize_shrink_and_regrow(fx);
        test_wide_fast_hit_and_miss();
        test_fetch_scratch_zero_lru_and_overflow(fast);
    });
}
