#include "l0_common.h"

#include "core/os.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/spill_ring.h"
#include "models/common/spill_moe_host.h"
#include "nn/moe.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace kmoe = seppia::kernels::moe;

std::vector<uint8_t> make_mxfp4_weights(LockGen& gen, int rows, int cols,
                                        bool extreme_ue8m0 = false) {
    const int nblocks = cols / 32;
    std::vector<uint8_t> out(static_cast<std::size_t>(rows) * nblocks *
                             sizeof(kernels::BlockMXFP4));
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            uint8_t* p = out.data() + (static_cast<std::size_t>(r) * nblocks + b) *
                                          sizeof(kernels::BlockMXFP4);
            uint8_t e = static_cast<uint8_t>(122 + (gen.next() % 8u));
            if (extreme_ue8m0 && ((r + b) % 7 == 0)) {
                e = ((r + b) & 1) ? uint8_t{0x00} : uint8_t{0x7E};
            }
            p[0] = e;
            for (int j = 0; j < 16; ++j) p[1 + j] = static_cast<uint8_t>(gen.next() & 0xFFu);
        }
    }
    return out;
}

double rel_l2(std::span<const float> got, std::span<const float> ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

struct MappedRingState {
    cuda::MappedHost bell_buf;
    cuda::MappedHost ids_buf;
    cuda::MappedHost x_buf;
    cuda::MappedHost out_buf;

    MappedRingState(int max_rows, int max_top_k, int hidden)
        : bell_buf(sizeof(kmoe::MoeBell)),
          ids_buf(static_cast<std::size_t>(max_rows) * max_top_k * sizeof(int32_t)),
          x_buf(static_cast<std::size_t>(max_rows) * hidden * sizeof(float)),
          out_buf(static_cast<std::size_t>(max_rows) * max_top_k * hidden * sizeof(float)) {
        std::memset(bell_buf.data(), 0, sizeof(kmoe::MoeBell));
    }

    kmoe::MoeBell* bell_host() noexcept { return static_cast<kmoe::MoeBell*>(bell_buf.data()); }
    kmoe::MoeBell* bell_dev() noexcept {
        return static_cast<kmoe::MoeBell*>(bell_buf.device_ptr());
    }
    int32_t* ids_host() noexcept { return static_cast<int32_t*>(ids_buf.data()); }
    int32_t* ids_dev() noexcept { return static_cast<int32_t*>(ids_buf.device_ptr()); }
    float* x_host() noexcept { return static_cast<float*>(x_buf.data()); }
    float* x_dev() noexcept { return static_cast<float*>(x_buf.device_ptr()); }
    float* out_host() noexcept { return static_cast<float*>(out_buf.data()); }
    float* out_dev() noexcept { return static_cast<float*>(out_buf.device_ptr()); }
};

void run_gpu_mxfp4_chunked(const uint16_t* x_bf16, int rows, const int32_t* idx, const float* wts,
                           const weights::Expert& ex, uint16_t* act_bf16, float* out_f32,
                           const kmoe::Workspace& ws, const kmoe::LaunchPolicy& pol,
                           Stream stream, const kmoe::Shape& shape) {
    for (int r0 = 0; r0 < rows; r0 += kmoe::k_max_decode_m) {
        const int m = std::min(kmoe::k_max_decode_m, rows - r0);
        const std::size_t p_off = static_cast<std::size_t>(r0) * shape.top_k;
        kmoe::up(x_bf16 + static_cast<std::size_t>(r0) * shape.hidden, m, idx + p_off, ex,
                 act_bf16 + p_off * shape.inter, pol, stream, shape, nullptr, &ws);
        kmoe::down(act_bf16 + p_off * shape.inter, m, idx + p_off, wts + p_off, ex, nullptr,
                   nullptr, out_f32 + static_cast<std::size_t>(r0) * shape.hidden, nullptr, ws,
                   pol, stream, shape);
    }
}

void test_m0_and_all_hit_fast_path(const GpuContext& ctx) {
    const int hidden = 128;
    const int inter = 96;
    const int experts = 8;
    const int top_k = 4;

    MappedRingState ring(8, top_k, hidden);
    DeviceArray<uint32_t> d_seq(1);
    DeviceArray<uint32_t> d_merge_state(1);
    DeviceArray<int32_t> d_slot_table(std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7});
    DeviceArray<int32_t> d_ids(std::vector<int32_t>{0, 2, 5, 7, 1, 3, 4, 6});
    DeviceArray<int32_t> d_remapped(8);
    DeviceArray<int32_t> d_log(8);
    DeviceArray<uint16_t> d_x(2 * hidden);
    DeviceArray<float> d_wts(std::vector<float>(8, 0.25f));
    DeviceArray<float> d_out(std::vector<float>(2 * hidden, 3.5f));

    kmoe::SpillRingArgs r0{};
    r0.rows = 0;
    kmoe::launch_spill_ring(r0, ctx.stream.get(), ctx.paths.pdl == gpu::PdlMode::on);
    kmoe::SpillMergeArgs m0{};
    m0.rows = 0;
    kmoe::launch_spill_merge(m0, ctx.stream.get(), ctx.paths.pdl == gpu::PdlMode::on);

    kmoe::SpillRingArgs ra{};
    ra.layer = 1;
    ra.rows = 2;
    ra.top_k = top_k;
    ra.hidden = hidden;
    ra.experts = experts;
    ra.slot_table_dev = d_slot_table.get();
    ra.ids_dev = d_ids.get();
    ra.remapped_ids_dev = d_remapped.get();
    ra.log_dst_dev = d_log.get();
    ra.x_bf16_dev = d_x.get();
    ra.seq_dev = d_seq.get();
    ra.bell_dev = ring.bell_dev();
    ra.ids_host_dev = ring.ids_dev();
    ra.x_host_dev = ring.x_dev();

    kmoe::SpillMergeArgs ma{};
    ma.rows = 2;
    ma.top_k = top_k;
    ma.hidden = hidden;
    ma.experts = experts;
    ma.slot_table_dev = d_slot_table.get();
    ma.ids_dev = d_ids.get();
    ma.wts_dev = d_wts.get();
    ma.seq_dev = d_seq.get();
    ma.merge_state_dev = d_merge_state.get();
    ma.bell_dev = ring.bell_dev();
    ma.out_host_dev = ring.out_dev();
    ma.out_f32_dev = d_out.get();

    const bool pdl = ctx.paths.pdl == gpu::PdlMode::on && ctx.facts.has_pdl;
    kmoe::launch_spill_ring(ra, ctx.stream.get(), pdl);
    kmoe::launch_spill_merge(ma, ctx.stream.get(), pdl);
    ctx.sync();

    SEPPIA_TEST_EQ(d_seq.download()[0], uint32_t{0});
    SEPPIA_TEST_EQ(ring.bell_host()->ring_ticket, uint32_t{0});
    const auto remapped = d_remapped.download();
    const auto orig = d_ids.download();
    for (std::size_t i = 0; i < orig.size(); ++i) SEPPIA_TEST_EQ(remapped[i], orig[i]);
    const auto out = d_out.download();
    for (float v : out) SEPPIA_TEST_EQ(v, 3.5f);
    (void)inter;
}

void test_cpu_vs_gpu_mxfp4_parity_and_100pct_miss(const GpuContext& ctx) {
    const int hidden = 128;
    const int inter = 96;
    const int experts = 8;
    const int top_k = 4;
    const int vram_slots = 4;
    const bool pdl = ctx.paths.pdl == gpu::PdlMode::on && ctx.facts.has_pdl;
    const kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);

    struct ModeSpec {
        weights::GateUpLayout layout;
        kmoe::MoeAct act;
        bool softcap;
        float swiglu_limit;
        float act_clamp;
    };
    const std::array<ModeSpec, 5> modes{{
        {weights::GateUpLayout::nongated, kmoe::MoeAct::squared_relu_tanh, false, 0.0f, 10.0f},
        {weights::GateUpLayout::interleaved, kmoe::MoeAct::swiglu, false, 0.0f, 0.0f},
        {weights::GateUpLayout::interleaved, kmoe::MoeAct::swiglu, true, 0.0f, 0.0f},
        {weights::GateUpLayout::split, kmoe::MoeAct::swiglu, false, 7.0f, 0.0f},
        {weights::GateUpLayout::split, kmoe::MoeAct::swiglu, true, 0.0f, 0.0f},
    }};

    models::ExpertPoolPlan pplan{};
    pplan.worker_count = 4;
    models::ExpertPool pool(pplan, hidden, inter, 16, top_k);

    LockGen gen(0x55AA1234ULL);
    for (const ModeSpec& ms : modes) {
        const int w13_r = kernels::w13_rows(ms.layout, inter);
        const std::size_t w13_stride =
            static_cast<std::size_t>(w13_r) * (hidden / 32) * sizeof(kernels::BlockMXFP4);
        const std::size_t w2_stride =
            static_cast<std::size_t>(hidden) * (inter / 32) * sizeof(kernels::BlockMXFP4);
        const auto h_w13 = make_mxfp4_weights(gen, experts * w13_r, hidden, true);
        const auto h_w2 = make_mxfp4_weights(gen, experts * hidden, inter, true);

        DeviceArray<uint8_t> d_w13_full(h_w13);
        DeviceArray<uint8_t> d_w2_full(h_w2);

        std::vector<uint8_t> h_w13_vram(static_cast<std::size_t>(vram_slots) * w13_stride);
        std::vector<uint8_t> h_w2_vram(static_cast<std::size_t>(vram_slots) * w2_stride);
        std::vector<int32_t> slot_table_mixed(experts, -1);
        for (int s = 0; s < vram_slots; ++s) {
            const int e = s * 2;
            slot_table_mixed[e] = s;
            std::memcpy(h_w13_vram.data() + static_cast<std::size_t>(s) * w13_stride,
                        h_w13.data() + static_cast<std::size_t>(e) * w13_stride, w13_stride);
            std::memcpy(h_w2_vram.data() + static_cast<std::size_t>(s) * w2_stride,
                        h_w2.data() + static_cast<std::size_t>(e) * w2_stride, w2_stride);
        }
        DeviceArray<uint8_t> d_w13_vram(h_w13_vram);
        DeviceArray<uint8_t> d_w2_vram(h_w2_vram);

        weights::Expert ex_full{};
        ex_full.w13 = d_w13_full.get();
        ex_full.w2 = d_w2_full.get();
        ex_full.w13_format = weights::ExpertFormat::mxfp4;
        ex_full.w2_format = weights::ExpertFormat::mxfp4;
        ex_full.gate_up = ms.layout;

        weights::Expert ex_vram = ex_full;
        ex_vram.w13 = d_w13_vram.get();
        ex_vram.w2 = d_w2_vram.get();

        weights::Expert ex_host = ex_full;
        ex_host.w13 = h_w13.data();
        ex_host.w2 = h_w2.data();

        kmoe::Shape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.softcap_act = ms.softcap;
        shape.swiglu_limit = ms.swiglu_limit;
        shape.act = ms.act;
        shape.act_clamp = ms.act_clamp;

        const auto wb = kmoe::workspace_bytes(pol, 8, 0, shape);
        DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> d_counters(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
        d_counters.zero(ctx.stream.get());
        kmoe::Workspace ws{d_scratch.get(), d_scratch.bytes(), d_counters.get(),
                           d_counters.bytes()};

        const std::array<int, 5> m_list{1, 2, 4, 8, 16};
        for (int rows : m_list) {
            for (bool all_miss : {false, true}) {
                if (all_miss && rows > 4) continue;
                const std::vector<int32_t> st_vec =
                    all_miss ? std::vector<int32_t>(experts, -1) : slot_table_mixed;
                DeviceArray<int32_t> d_slot_table(st_vec);

                const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(rows) * hidden, 0.5f);
                std::vector<uint16_t> h_xb(h_xf.size());
                for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
                DeviceArray<uint16_t> d_x(h_xb);

                std::vector<int32_t> h_ids(static_cast<std::size_t>(rows) * top_k);
                std::vector<float> h_wts(static_cast<std::size_t>(rows) * top_k);
                for (int r = 0; r < rows; ++r) {
                    for (int k = 0; k < top_k; ++k) {
                        h_ids[static_cast<std::size_t>(r) * top_k + k] = (r + k * 2 + 1) % experts;
                        h_wts[static_cast<std::size_t>(r) * top_k + k] =
                            0.1f * static_cast<float>(k + 1);
                    }
                }
                DeviceArray<int32_t> d_ids(h_ids);
                DeviceArray<float> d_wts(h_wts);
                DeviceArray<int32_t> d_remapped(static_cast<std::size_t>(rows) * top_k);
                DeviceArray<uint16_t> d_act(static_cast<std::size_t>(rows) * top_k * inter);
                DeviceArray<float> d_out_ref(static_cast<std::size_t>(rows) * hidden);
                DeviceArray<float> d_out_hyb(static_cast<std::size_t>(rows) * hidden);
                d_out_hyb.poison_nan(ctx.stream.get());

                run_gpu_mxfp4_chunked(d_x.get(), rows, d_ids.get(), d_wts.get(), ex_full,
                                      d_act.get(), d_out_ref.get(), ws, pol, ctx.stream.get(),
                                      shape);
                ctx.sync();
                const auto ref_vec = d_out_ref.download();

                MappedRingState ring(rows, top_k, hidden);
                DeviceArray<uint32_t> d_seq(1);
                DeviceArray<uint32_t> d_merge_state(1);

                std::atomic<bool> done_flag{false};
                std::thread doorbell([&]() {
                    auto* ring_t = reinterpret_cast<std::atomic<uint32_t>*>(
                        &ring.bell_host()->ring_ticket);
                    auto* done_t = reinterpret_cast<std::atomic<uint32_t>*>(
                        &ring.bell_host()->done_ticket);
                    uint32_t t = 0;
                    while ((t = ring_t->load(std::memory_order_acquire)) == 0u) {
                        if (done_flag.load(std::memory_order_acquire)) return;
                        os::cpu_relax();
                    }
                    pool.run_layer(ex_host, shape, w13_stride, w2_stride, rows,
                                   std::span<const int32_t>(
                                       ring.ids_host(), static_cast<std::size_t>(rows) * top_k),
                                   std::span<const float>(
                                       ring.x_host(), static_cast<std::size_t>(rows) * hidden),
                                   std::span<float>(
                                       ring.out_host(),
                                       static_cast<std::size_t>(rows) * top_k * hidden));
                    done_t->store(t, std::memory_order_release);
                });

                kmoe::SpillRingArgs ra{};
                ra.layer = 0;
                ra.rows = rows;
                ra.top_k = top_k;
                ra.hidden = hidden;
                ra.experts = experts;
                ra.slot_table_dev = d_slot_table.get();
                ra.ids_dev = d_ids.get();
                ra.remapped_ids_dev = d_remapped.get();
                ra.x_bf16_dev = d_x.get();
                ra.seq_dev = d_seq.get();
                ra.bell_dev = ring.bell_dev();
                ra.ids_host_dev = ring.ids_dev();
                ra.x_host_dev = ring.x_dev();

                kmoe::SpillMergeArgs ma{};
                ma.rows = rows;
                ma.top_k = top_k;
                ma.hidden = hidden;
                ma.experts = experts;
                ma.slot_table_dev = d_slot_table.get();
                ma.ids_dev = d_ids.get();
                ma.wts_dev = d_wts.get();
                ma.seq_dev = d_seq.get();
                ma.merge_state_dev = d_merge_state.get();
                ma.bell_dev = ring.bell_dev();
                ma.out_host_dev = ring.out_dev();
                ma.out_f32_dev = d_out_hyb.get();

                kmoe::launch_spill_ring(ra, ctx.stream.get(), pdl);
                run_gpu_mxfp4_chunked(d_x.get(), rows, d_remapped.get(), d_wts.get(), ex_vram,
                                      d_act.get(), d_out_hyb.get(), ws, pol, ctx.stream.get(),
                                      shape);
                kmoe::launch_spill_merge(ma, ctx.stream.get(), pdl);
                ctx.sync();
                done_flag.store(true, std::memory_order_release);
                doorbell.join();

                const auto hyb_vec = d_out_hyb.download();
                for (float v : hyb_vec) SEPPIA_TEST_CHECK(std::isfinite(v));
                const models::CpuMoeIsa isa = pool.active_isa(rows);
                const bool is_q8 =
                    (isa == models::CpuMoeIsa::avx512_vnni || isa == models::CpuMoeIsa::avx2);
                const double tol = is_q8 ? 5e-2 : 3e-3;
                SEPPIA_TEST_CHECK(rel_l2(hyb_vec, ref_vec) < tol);
            }
        }
    }
}

void test_per_slot_abort_graph_and_warmer(const GpuContext& ctx, bool fast_mode) {
    const int hidden = 128;
    const int inter = 96;
    const int experts = 8;
    const int top_k = 4;
    const int rows = 2;
    const bool pdl = ctx.paths.pdl == gpu::PdlMode::on && ctx.facts.has_pdl;
    const kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);

    {
        MappedRingState ring(rows, top_k, hidden);
        DeviceArray<int32_t> d_slot_table(std::vector<int32_t>{0, -1, 1, -1, 2, -1, 3, -1});
        DeviceArray<int32_t> d_ids(std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7});
        DeviceArray<int32_t> d_remapped(rows * top_k);
        DeviceArray<uint16_t> d_x(rows * hidden);
        std::vector<float> h_wts{0.1f, 0.25f, 0.3f, 0.5f, 0.2f, 0.75f, 0.4f, 0.8f};
        DeviceArray<float> d_wts(h_wts);
        DeviceArray<uint32_t> d_seq(1);
        DeviceArray<uint32_t> d_merge_state(1);
        DeviceArray<float> d_slots(std::vector<float>(rows * top_k * hidden, 7.0f));
        DeviceArray<uint8_t> d_odd_prefetch(300);

        std::thread server([&]() {
            auto* ring_t =
                reinterpret_cast<std::atomic<uint32_t>*>(&ring.bell_host()->ring_ticket);
            auto* done_t =
                reinterpret_cast<std::atomic<uint32_t>*>(&ring.bell_host()->done_ticket);
            uint32_t t = 0;
            while ((t = ring_t->load(std::memory_order_acquire)) == 0u) os::cpu_relax();
            for (int p = 0; p < rows * top_k; ++p) {
                if (ring.ids_host()[p] >= 0) {
                    for (int ch = 0; ch < hidden; ++ch) {
                        ring.out_host()[static_cast<std::size_t>(p) * hidden + ch] =
                            static_cast<float>(p + 1) * 2.0f;
                    }
                }
            }
            done_t->store(t, std::memory_order_release);
        });

        kmoe::SpillRingArgs ra{};
        ra.layer = 0;
        ra.rows = rows;
        ra.top_k = top_k;
        ra.hidden = hidden;
        ra.experts = experts;
        ra.slot_table_dev = d_slot_table.get();
        ra.ids_dev = d_ids.get();
        ra.remapped_ids_dev = d_remapped.get();
        ra.x_bf16_dev = d_x.get();
        ra.seq_dev = d_seq.get();
        ra.bell_dev = ring.bell_dev();
        ra.ids_host_dev = ring.ids_dev();
        ra.x_host_dev = ring.x_dev();

        kmoe::SpillMergeArgs ma{};
        ma.rows = rows;
        ma.top_k = top_k;
        ma.hidden = hidden;
        ma.experts = experts;
        ma.is_per_slot_output = true;
        ma.slot_table_dev = d_slot_table.get();
        ma.ids_dev = d_ids.get();
        ma.wts_dev = d_wts.get();
        ma.seq_dev = d_seq.get();
        ma.merge_state_dev = d_merge_state.get();
        ma.bell_dev = ring.bell_dev();
        ma.out_host_dev = ring.out_dev();
        ma.out_f32_dev = d_slots.get();
        ma.prefetch_ptr = d_odd_prefetch.get();
        ma.prefetch_bytes = 300;

        kmoe::launch_spill_ring(ra, ctx.stream.get(), pdl);
        kmoe::launch_spill_merge(ma, ctx.stream.get(), pdl);
        ctx.sync();
        server.join();

        const auto slots = d_slots.download();
        for (int p = 0; p < rows * top_k; ++p) {
            const float expected = (p % 2 == 1) ? (h_wts[p] * static_cast<float>(p + 1) * 2.0f) : 7.0f;
            for (int ch = 0; ch < hidden; ++ch) {
                SEPPIA_TEST_CHECK(std::fabs(slots[static_cast<std::size_t>(p) * hidden + ch] -
                                            expected) < 1e-5f);
            }
        }

        DeviceArray<float> d_sentinel(std::vector<float>(rows * hidden, 42.0f));
        auto* abort_a = reinterpret_cast<std::atomic<uint32_t>*>(&ring.bell_host()->abort);
        abort_a->store(1u, std::memory_order_release);

        ma.is_per_slot_output = false;
        ma.out_f32_dev = d_sentinel.get();
        ma.prefetch_ptr = nullptr;
        ma.prefetch_bytes = 0;

        kmoe::launch_spill_ring(ra, ctx.stream.get(), pdl);
        kmoe::launch_spill_merge(ma, ctx.stream.get(), pdl);
        ctx.sync();

        SEPPIA_TEST_EQ(ring.bell_host()->ring_ticket, uint32_t{1});
        const auto after_abort = d_sentinel.download();
        for (float v : after_abort) SEPPIA_TEST_EQ(v, 42.0f);
    }

    {
        const int wrap_rows = 8;
        const int wrap_hidden = 512;
        MappedRingState ring(wrap_rows, top_k, wrap_hidden);
        DeviceArray<int32_t> d_slot_table(std::vector<int32_t>{0, -1, 1, -1, 2, -1, 3, -1});
        std::vector<int32_t> h_ids(static_cast<std::size_t>(wrap_rows * top_k));
        std::vector<float> h_wts(static_cast<std::size_t>(wrap_rows * top_k), 0.5f);
        for (int p = 0; p < wrap_rows * top_k; ++p) h_ids[p] = p % experts;
        DeviceArray<int32_t> d_ids(h_ids);
        DeviceArray<int32_t> d_remapped(wrap_rows * top_k);
        DeviceArray<uint16_t> d_x(wrap_rows * wrap_hidden);
        DeviceArray<float> d_wts(h_wts);
        DeviceArray<uint32_t> d_seq(std::vector<uint32_t>{0x3FFFFFFFu});
        DeviceArray<uint32_t> d_merge_state(std::vector<uint32_t>{(0x3FFFFFFFu << 2) | 2u});
        DeviceArray<float> d_slots(std::vector<float>(wrap_rows * top_k * wrap_hidden, 7.0f));

        std::thread server([&]() {
            auto* ring_t =
                reinterpret_cast<std::atomic<uint32_t>*>(&ring.bell_host()->ring_ticket);
            auto* done_t =
                reinterpret_cast<std::atomic<uint32_t>*>(&ring.bell_host()->done_ticket);
            uint32_t t = 0;
            while ((t = ring_t->load(std::memory_order_acquire)) == 0u) os::cpu_relax();
            for (int p = 0; p < wrap_rows * top_k; ++p) {
                if (ring.ids_host()[p] >= 0) {
                    for (int ch = 0; ch < wrap_hidden; ++ch) {
                        ring.out_host()[static_cast<std::size_t>(p) * wrap_hidden + ch] = 6.0f;
                    }
                }
            }
            done_t->store(t, std::memory_order_release);
        });

        kmoe::SpillRingArgs ra{};
        ra.layer = 0;
        ra.rows = wrap_rows;
        ra.top_k = top_k;
        ra.hidden = wrap_hidden;
        ra.experts = experts;
        ra.slot_table_dev = d_slot_table.get();
        ra.ids_dev = d_ids.get();
        ra.remapped_ids_dev = d_remapped.get();
        ra.x_bf16_dev = d_x.get();
        ra.seq_dev = d_seq.get();
        ra.bell_dev = ring.bell_dev();
        ra.ids_host_dev = ring.ids_dev();
        ra.x_host_dev = ring.x_dev();

        kmoe::SpillMergeArgs ma{};
        ma.rows = wrap_rows;
        ma.top_k = top_k;
        ma.hidden = wrap_hidden;
        ma.experts = experts;
        ma.is_per_slot_output = true;
        ma.slot_table_dev = d_slot_table.get();
        ma.ids_dev = d_ids.get();
        ma.wts_dev = d_wts.get();
        ma.seq_dev = d_seq.get();
        ma.merge_state_dev = d_merge_state.get();
        ma.bell_dev = ring.bell_dev();
        ma.out_host_dev = ring.out_dev();
        ma.out_f32_dev = d_slots.get();

        kmoe::launch_spill_ring(ra, ctx.stream.get(), pdl);
        kmoe::launch_spill_merge(ma, ctx.stream.get(), pdl);
        ctx.sync();
        server.join();

        SEPPIA_TEST_EQ(d_seq.download()[0], uint32_t{1});
        const auto got = d_slots.download();
        for (int p = 0; p < wrap_rows * top_k; ++p) {
            const float want = (h_ids[p] % 2 == 1) ? 3.0f : 7.0f;
            SEPPIA_TEST_CHECK(std::fabs(got[static_cast<std::size_t>(p) * wrap_hidden] - want) <
                              1e-5f);
        }
    }

    {
        LockGen gen(0xCAFE9911ULL);
        const int w13_r = 2 * inter;
        const std::size_t w13_stride =
            static_cast<std::size_t>(w13_r) * (hidden / 32) * sizeof(kernels::BlockMXFP4);
        const std::size_t w2_stride =
            static_cast<std::size_t>(hidden) * (inter / 32) * sizeof(kernels::BlockMXFP4);
        const auto h_w13 = make_mxfp4_weights(gen, experts * w13_r, hidden, false);
        const auto h_w2 = make_mxfp4_weights(gen, experts * hidden, inter, false);

        std::vector<uint8_t> h_w13_vram(4u * w13_stride);
        std::vector<uint8_t> h_w2_vram(4u * w2_stride);
        std::vector<int32_t> st_vec(experts, -1);
        for (int s = 0; s < 4; ++s) {
            st_vec[s] = s;
            std::memcpy(h_w13_vram.data() + static_cast<std::size_t>(s) * w13_stride,
                        h_w13.data() + static_cast<std::size_t>(s) * w13_stride, w13_stride);
            std::memcpy(h_w2_vram.data() + static_cast<std::size_t>(s) * w2_stride,
                        h_w2.data() + static_cast<std::size_t>(s) * w2_stride, w2_stride);
        }
        DeviceArray<uint8_t> d_w13_vram(h_w13_vram);
        DeviceArray<uint8_t> d_w2_vram(h_w2_vram);
        DeviceArray<int32_t> d_slot_table(st_vec);

        weights::Expert ex_vram{};
        ex_vram.w13 = d_w13_vram.get();
        ex_vram.w2 = d_w2_vram.get();
        ex_vram.w13_format = weights::ExpertFormat::mxfp4;
        ex_vram.w2_format = weights::ExpertFormat::mxfp4;
        ex_vram.gate_up = weights::GateUpLayout::interleaved;

        weights::Expert ex_host = ex_vram;
        ex_host.w13 = h_w13.data();
        ex_host.w2 = h_w2.data();

        kmoe::Shape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.softcap_act = false;

        const auto wb = kmoe::workspace_bytes(pol, 8, 0, shape);
        DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> d_counters(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
        d_counters.zero(ctx.stream.get());
        kmoe::Workspace ws{d_scratch.get(), d_scratch.bytes(), d_counters.get(),
                           d_counters.bytes()};

        const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(rows) * hidden, 0.5f);
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<int32_t> d_ids(std::vector<int32_t>{0, 4, 1, 5, 2, 6, 3, 7});
        DeviceArray<float> d_wts(std::vector<float>(rows * top_k, 0.25f));
        DeviceArray<int32_t> d_remapped(rows * top_k);
        DeviceArray<uint16_t> d_act(rows * top_k * inter);
        DeviceArray<float> d_out_eager(rows * hidden);
        DeviceArray<float> d_out_graph(rows * hidden);
        DeviceArray<uint32_t> d_seq(1);
        DeviceArray<uint32_t> d_merge_state(1);
        DeviceArray<uint8_t> d_pref(256u * 1024u);

        MappedRingState ring(rows, top_k, hidden);
        models::ExpertPoolPlan pplan{};
        pplan.worker_count = 4;
        models::ExpertPool pool(pplan, hidden, inter, 8, top_k);

        const int replays = fast_mode ? 4 : 100;
        const uint32_t total_expected = static_cast<uint32_t>(1 + replays);

        std::thread server([&]() {
            auto* ring_t =
                reinterpret_cast<std::atomic<uint32_t>*>(&ring.bell_host()->ring_ticket);
            auto* done_t =
                reinterpret_cast<std::atomic<uint32_t>*>(&ring.bell_host()->done_ticket);
            uint32_t last = 0;
            for (uint32_t iter = 0; iter < total_expected; ++iter) {
                uint32_t t = 0;
                while ((t = ring_t->load(std::memory_order_acquire)) == last) os::cpu_relax();
                last = t;
                pool.run_layer(ex_host, shape, w13_stride, w2_stride, rows,
                               std::span<const int32_t>(ring.ids_host(), rows * top_k),
                               std::span<const float>(ring.x_host(), rows * hidden),
                               std::span<float>(ring.out_host(), rows * top_k * hidden));
                done_t->store(t, std::memory_order_release);
            }
        });

        kmoe::SpillRingArgs ra{};
        ra.layer = 0;
        ra.rows = rows;
        ra.top_k = top_k;
        ra.hidden = hidden;
        ra.experts = experts;
        ra.slot_table_dev = d_slot_table.get();
        ra.ids_dev = d_ids.get();
        ra.remapped_ids_dev = d_remapped.get();
        ra.x_bf16_dev = d_x.get();
        ra.seq_dev = d_seq.get();
        ra.bell_dev = ring.bell_dev();
        ra.ids_host_dev = ring.ids_dev();
        ra.x_host_dev = ring.x_dev();

        kmoe::SpillMergeArgs ma{};
        ma.rows = rows;
        ma.top_k = top_k;
        ma.hidden = hidden;
        ma.experts = experts;
        ma.slot_table_dev = d_slot_table.get();
        ma.ids_dev = d_ids.get();
        ma.wts_dev = d_wts.get();
        ma.seq_dev = d_seq.get();
        ma.merge_state_dev = d_merge_state.get();
        ma.bell_dev = ring.bell_dev();
        ma.out_host_dev = ring.out_dev();
        ma.out_f32_dev = d_out_eager.get();
        ma.prefetch_ptr = d_pref.get();
        ma.prefetch_bytes = d_pref.bytes();

        kmoe::launch_spill_ring(ra, ctx.stream.get(), pdl);
        run_gpu_mxfp4_chunked(d_x.get(), rows, d_remapped.get(), d_wts.get(), ex_vram, d_act.get(),
                              d_out_eager.get(), ws, pol, ctx.stream.get(), shape);
        kmoe::launch_spill_merge(ma, ctx.stream.get(), pdl);
        ctx.sync();
        const auto eager_out = d_out_eager.download();

        cuda::Event ext_ev = cuda::Event::create();
        ma.out_f32_dev = d_out_graph.get();
        cuda::Graph graph;
        graph.capture(ctx.stream.get(), [&]() {
            kmoe::launch_spill_ring(ra, ctx.stream.get(), pdl);
            run_gpu_mxfp4_chunked(d_x.get(), rows, d_remapped.get(), d_wts.get(), ex_vram,
                                  d_act.get(), d_out_graph.get(), ws, pol, ctx.stream.get(), shape);
            kmoe::launch_spill_merge(ma, ctx.stream.get(), pdl);
            ext_ev.record_external(ctx.stream.get());
        });
        graph.instantiate(ctx.stream.get());

        for (int r = 0; r < replays; ++r) {
            graph.launch(ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(ext_ev.is_ready());
        }
        server.join();

        const auto graph_out = d_out_graph.download();
        SEPPIA_TEST_EQ(graph_out.size(), eager_out.size());
        for (std::size_t i = 0; i < eager_out.size(); ++i) {
            SEPPIA_TEST_EQ(graph_out[i], eager_out[i]);
        }
    }
}

void test_split_tiles_by_slot_map(const GpuContext& ctx) {
    const int experts = 8;
    std::vector<kmoe::TileDesc> h_tiles{
        {.expert = 0, .pair_begin = 0, .pairs = 8, .pad = 0},
        {.expert = 1, .pair_begin = 8, .pairs = 6, .pad = 0},
        {.expert = 3, .pair_begin = 14, .pairs = 4, .pad = 0},
        {.expert = 4, .pair_begin = 18, .pairs = 5, .pad = 0},
        {.expert = 7, .pair_begin = 23, .pairs = 7, .pad = 0},
    };
    DeviceArray<kmoe::TileDesc> d_in_tiles(h_tiles);
    DeviceArray<int32_t> d_in_n(std::vector<int32_t>{static_cast<int32_t>(h_tiles.size())});
    DeviceArray<int32_t> d_slot_table(std::vector<int32_t>{2, -1, 0, -1, 1, -1, 3, -1});
    DeviceArray<int32_t> d_miss_map(std::vector<int32_t>{-1, 10, -1, 11, -1, 12, -1, 13});
    DeviceArray<kmoe::TileDesc> d_hit_tiles(h_tiles.size());
    DeviceArray<kmoe::TileDesc> d_miss_tiles(h_tiles.size());
    DeviceArray<int32_t> d_hit_n(1);
    DeviceArray<int32_t> d_miss_n(1);

    kmoe::RouteWork work{};
    work.tiles = d_in_tiles.get();
    work.tiles_n = d_in_n.get();

    kmoe::cache::split_tiles_by_slot_map(d_slot_table.get(), d_miss_map.get(), experts, work,
                                         d_hit_tiles.get(), d_hit_n.get(), d_miss_tiles.get(),
                                         d_miss_n.get(), ctx.stream.get());
    ctx.sync();

    SEPPIA_TEST_EQ(d_hit_n.download()[0], 2);
    SEPPIA_TEST_EQ(d_miss_n.download()[0], 3);
    const auto hits = d_hit_tiles.download();
    const auto misses = d_miss_tiles.download();
    SEPPIA_TEST_EQ(hits[0].expert, 2);
    SEPPIA_TEST_EQ(hits[1].expert, 1);
    SEPPIA_TEST_EQ(misses[0].expert, 10);
    SEPPIA_TEST_EQ(misses[1].expert, 11);
    SEPPIA_TEST_EQ(misses[2].expert, 13);
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast_mode = true;
    }
    if (skip_without_gpu()) return 77;
    return seppia::test::run("kernels_moe_spill_ring", [&] {
        VramScope scope;
        GpuContext ctx;
        test_m0_and_all_hit_fast_path(ctx);
        test_cpu_vs_gpu_mxfp4_parity_and_100pct_miss(ctx);
        test_per_slot_abort_graph_and_warmer(ctx, fast_mode);
        test_split_tiles_by_slot_map(ctx);
    });
}
