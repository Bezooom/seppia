#include "core/arena.h"
#include "core/cuda_check.h"
#include "core/heap.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/stream.h"
#include "core/vmm.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "models/common/spill_moe.h"
#include "nn/ctx.h"
#include "nn/moe.h"
#include "seppia/gpu.h"
#include "test_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models;

struct GpuCtx {
    cuda::OwnedStream stream;
    gpu::Facts facts{};
    gpu::Paths paths{};

    GpuCtx() {
        CUDA_CHECK(cudaSetDevice(0));
        stream = cuda::OwnedStream::create(false);
        facts = gpu::read(0);
        paths = gpu::pick(facts, gpu::Preset::auto_pick, {}).precision.paths;
    }
};

uint16_t f32_to_bf16_bits(float v) noexcept {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

float bf16_bits_to_f32(uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

std::vector<uint8_t> make_random_mxfp4_matrix(int experts, int rows, int cols, uint32_t seed) {
    SEPPIA_TEST_CHECK((cols % 32) == 0);
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / 32);
    const std::size_t row_bytes = blocks_per_row * 17u;
    std::vector<uint8_t> out(static_cast<std::size_t>(experts) * static_cast<std::size_t>(rows) *
                             row_bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(121, 126);
    for (std::size_t r = 0; r < static_cast<std::size_t>(experts) * static_cast<std::size_t>(rows);
         ++r) {
        uint8_t* rp = out.data() + r * row_bytes;
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            uint8_t* blk = rp + b * 17u;
            blk[0] = static_cast<uint8_t>(exp_dist(rng));
            for (int i = 1; i < 17; ++i) {
                blk[i] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
    }
    return out;
}

std::vector<uint16_t> make_random_bf16_matrix(int rows, int cols, uint32_t seed) {
    std::vector<uint16_t> out(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    for (uint16_t& v : out) v = f32_to_bf16_bits(dist(rng));
    return out;
}

double rel_l2_err(const std::vector<float>& a, const std::vector<float>& b) {
    SEPPIA_TEST_EQ(a.size(), b.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(num) / std::max(1e-6, std::sqrt(den));
}

struct SyntheticTwoLayerMoe {
    int hidden = 256;
    int inter = 128;
    int experts = 16;
    int top_k = 4;
    int vram_slots = 8;
    std::size_t w13_stride = 0;
    std::size_t w2_stride = 0;
    kernels::MoeShape shape{};
    std::array<cuda::PinnedHost, 2> host_w13;
    std::array<cuda::PinnedHost, 2> host_w2;
    std::array<cuda::DeviceBuffer, 2> ref_w13;
    std::array<cuda::DeviceBuffer, 2> ref_w2;
    std::array<kernels::Expert, 2> host_views{};
    std::array<kernels::Expert, 2> ref_views{};

    explicit SyntheticTwoLayerMoe(Stream stream, int h = 256, int i_sz = 128, int e = 16,
                                  int k = 4, int slots = 8)
        : hidden(h), inter(i_sz), experts(e), top_k(k), vram_slots(slots) {
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.softcap_act = false;
        shape.act = kernels::MoeAct::swiglu;

        w13_stride = static_cast<std::size_t>(2 * inter) * static_cast<std::size_t>(hidden / 32) * 17u;
        w2_stride = static_cast<std::size_t>(hidden) * static_cast<std::size_t>(inter / 32) * 17u;
        const std::size_t w13_total = static_cast<std::size_t>(experts) * w13_stride;
        const std::size_t w2_total = static_cast<std::size_t>(experts) * w2_stride;

        for (int l = 0; l < 2; ++l) {
            auto w13_vec = make_random_mxfp4_matrix(experts, 2 * inter, hidden,
                                                    1000u + static_cast<uint32_t>(l) * 17u);
            auto w2_vec = make_random_mxfp4_matrix(experts, hidden, inter,
                                                   2000u + static_cast<uint32_t>(l) * 31u);
            auto p13 = cuda::try_pin(w13_total);
            auto p2 = cuda::try_pin(w2_total);
            SEPPIA_TEST_CHECK(p13.has_value() && p2.has_value());
            host_w13[l] = std::move(*p13);
            host_w2[l] = std::move(*p2);
            std::memcpy(host_w13[l].data(), w13_vec.data(), w13_total);
            std::memcpy(host_w2[l].data(), w2_vec.data(), w2_total);

            ref_w13[l] = cuda::DeviceBuffer(w13_total);
            ref_w2[l] = cuda::DeviceBuffer(w2_total);
            CUDA_CHECK(cudaMemcpyAsync(ref_w13[l].data(), host_w13[l].data(), w13_total,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ref_w2[l].data(), host_w2[l].data(), w2_total,
                                       cudaMemcpyHostToDevice, stream));

            kernels::Expert ex{};
            ex.w13 = host_w13[l].data();
            ex.w2 = host_w2[l].data();
            ex.w13_format = kernels::ExpertFormat::mxfp4;
            ex.w2_format = kernels::ExpertFormat::mxfp4;
            ex.gate_up = kernels::GateUpLayout::interleaved;
            ex.w13_layout = kernels::ExpertLayout::row_major;
            ex.w2_layout = kernels::ExpertLayout::row_major;
            host_views[l] = ex;

            kernels::Expert rex = ex;
            rex.w13 = ref_w13[l].data();
            rex.w2 = ref_w2[l].data();
            ref_views[l] = rex;
        }
        cuda::sync_setup(stream);
    }

    SpillMoeConfig make_config(bool use_vmm = true) const {
        SpillMoeConfig cfg{};
        cfg.device_id = 0;
        cfg.max_decode_rows = 32;
        cfg.use_l2_prefetch = true;
        cfg.use_vmm = use_vmm;
        for (int l = 0; l < 2; ++l) {
            SpillMoeLayerDesc d{};
            d.layer = l;
            d.vram_slots = vram_slots;
            d.slot_weight = (l == 0) ? 1.5f : 1.0f;
            d.w13_stride_bytes = w13_stride;
            d.w2_stride_bytes = w2_stride;
            d.host_experts = host_views[l];
            d.shape = shape;
            cfg.layers.push_back(d);
        }
        return cfg;
    }
};

void run_gpu_resident_decode(const GpuCtx& ctx, const kernels::Expert& ex,
                             const kernels::MoeShape& shape, int m, const uint16_t* d_x,
                             const int32_t* d_ids, const float* d_wts, float* d_out,
                             cuda::DeviceBuffer& act_buf, cuda::DeviceBuffer& ws_buf,
                             cuda::DeviceBuffer& cnt_buf) {
    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    const kernels::moe::Workspace mws{ws_buf.data(), ws_buf.bytes(),
                                      static_cast<uint32_t*>(cnt_buf.data()), cnt_buf.bytes()};
    kernels::moe::up(d_x, m, d_ids, ex, static_cast<uint16_t*>(act_buf.data()), pol,
                     ctx.stream.get(), shape, nullptr, &mws);
    kernels::moe::down(static_cast<const uint16_t*>(act_buf.data()), m, d_ids, d_wts, ex, nullptr,
                       nullptr, d_out, nullptr, mws, pol, ctx.stream.get(), shape);
}

void test_hybrid_vs_resident_parity_and_graph_replay(GpuCtx& ctx, bool fast) {
    SyntheticTwoLayerMoe syn(ctx.stream.get());
    auto spill = SpillMoe::create(syn.make_config(), ctx.facts, ctx.stream.get());
    SEPPIA_TEST_CHECK(spill->crossover_tokens() >= 32);

    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    const auto wb = kernels::moe::workspace_bytes(pol, 16, 0, syn.shape);
    cuda::DeviceBuffer ws_buf(std::max<std::size_t>(wb.scratch_bytes, 4096));
    cuda::DeviceBuffer cnt_buf(std::max<std::size_t>(wb.counter_bytes, 256));
    cuda::DeviceBuffer act_buf(static_cast<std::size_t>(16 * syn.top_k * syn.inter) *
                               sizeof(uint16_t));
    cuda::DeviceBuffer d_x(static_cast<std::size_t>(16 * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_ids(static_cast<std::size_t>(16 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_slot_ids(static_cast<std::size_t>(16 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_wts(static_cast<std::size_t>(16 * syn.top_k) * sizeof(float));
    cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(16 * syn.hidden) * sizeof(float));
    cuda::DeviceBuffer d_out_hyb(static_cast<std::size_t>(16 * syn.hidden) * sizeof(float));
    cuda::DeviceBuffer d_prefetch(4096);

    const std::vector<int> widths = fast ? std::vector<int>{1, 4, 8} : std::vector<int>{1, 2, 4, 8};
    for (int m : widths) {
        auto h_x = make_random_bf16_matrix(m, syn.hidden, 3000u + static_cast<uint32_t>(m));
        std::vector<int32_t> h_ids(static_cast<std::size_t>(m * syn.top_k));
        std::vector<float> h_wts(static_cast<std::size_t>(m * syn.top_k));
        for (int r = 0; r < m; ++r) {
            h_ids[static_cast<std::size_t>(r * syn.top_k + 0)] = (r * 2) % syn.vram_slots;
            h_ids[static_cast<std::size_t>(r * syn.top_k + 1)] = (r * 2 + 1) % syn.vram_slots;
            h_ids[static_cast<std::size_t>(r * syn.top_k + 2)] =
                syn.vram_slots + (r % (syn.experts - syn.vram_slots));
            h_ids[static_cast<std::size_t>(r * syn.top_k + 3)] =
                syn.vram_slots + ((r + 3) % (syn.experts - syn.vram_slots));
            for (int k = 0; k < syn.top_k; ++k) {
                h_wts[static_cast<std::size_t>(r * syn.top_k + k)] = 0.25f;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_ids.data(), h_ids.data(), h_ids.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_wts.data(), h_wts.data(), h_wts.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));

        run_gpu_resident_decode(ctx, syn.ref_views[0], syn.shape, m,
                                static_cast<const uint16_t*>(d_x.data()),
                                static_cast<const int32_t*>(d_ids.data()),
                                static_cast<const float*>(d_wts.data()),
                                static_cast<float*>(d_out_ref.data()), act_buf, ws_buf, cnt_buf);

        spill->begin_window(ctx.stream.get());
        spill->record_layer_ring(0, m, static_cast<const int32_t*>(d_ids.data()),
                                 static_cast<int32_t*>(d_slot_ids.data()),
                                 static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
        run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, m,
                                static_cast<const uint16_t*>(d_x.data()),
                                static_cast<const int32_t*>(d_slot_ids.data()),
                                static_cast<const float*>(d_wts.data()),
                                static_cast<float*>(d_out_hyb.data()), act_buf, ws_buf, cnt_buf);
        spill->record_layer_merge(0, m, static_cast<const int32_t*>(d_ids.data()),
                                  static_cast<const float*>(d_wts.data()),
                                  static_cast<float*>(d_out_hyb.data()), false, d_prefetch.data(),
                                  d_prefetch.bytes(), ctx.stream.get(), false);
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(m);

        std::vector<float> ref_h(static_cast<std::size_t>(m * syn.hidden));
        std::vector<float> hyb_h(static_cast<std::size_t>(m * syn.hidden));
        CUDA_CHECK(cudaMemcpyAsync(ref_h.data(), d_out_ref.data(), ref_h.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(hyb_h.data(), d_out_hyb.data(), hyb_h.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        cuda::sync_download(ctx.stream.get());
        const double err = rel_l2_err(hyb_h, ref_h);
        SEPPIA_TEST_CHECK(err < 1.5e-2);
    }

    const SpillStats st = spill->stats();
    SEPPIA_TEST_CHECK(st.is_active);
    SEPPIA_TEST_EQ(st.mode, SpillMode::hybrid);
    SEPPIA_TEST_CHECK(st.cpu_misses > 0);

    const int gm = 4;
    auto h_gx = make_random_bf16_matrix(gm, syn.hidden, 4040u);
    std::vector<int32_t> h_gids = {0, 1, 9, 10, 2, 3, 11, 12, 4, 5, 13, 14, 6, 7, 15, 8};
    std::vector<float> h_gwts(static_cast<std::size_t>(gm * syn.top_k), 0.25f);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_gx.data(), h_gx.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_ids.data(), h_gids.data(), h_gids.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_wts.data(), h_gwts.data(), h_gwts.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    run_gpu_resident_decode(ctx, syn.ref_views[0], syn.shape, gm,
                            static_cast<const uint16_t*>(d_x.data()),
                            static_cast<const int32_t*>(d_ids.data()),
                            static_cast<const float*>(d_wts.data()),
                            static_cast<float*>(d_out_ref.data()), act_buf, ws_buf, cnt_buf);
    cuda::sync_setup(ctx.stream.get());

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(ctx.stream.get(), cudaStreamCaptureModeRelaxed));
    spill->record_layer_ring(0, gm, static_cast<const int32_t*>(d_ids.data()),
                             static_cast<int32_t*>(d_slot_ids.data()),
                             static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
    run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, gm,
                            static_cast<const uint16_t*>(d_x.data()),
                            static_cast<const int32_t*>(d_slot_ids.data()),
                            static_cast<const float*>(d_wts.data()),
                            static_cast<float*>(d_out_hyb.data()), act_buf, ws_buf, cnt_buf);
    spill->record_layer_merge(0, gm, static_cast<const int32_t*>(d_ids.data()),
                              static_cast<const float*>(d_wts.data()),
                              static_cast<float*>(d_out_hyb.data()), false, nullptr, 0,
                              ctx.stream.get(), false);
    CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    std::vector<float> ref_g(static_cast<std::size_t>(gm * syn.hidden));
    CUDA_CHECK(cudaMemcpyAsync(ref_g.data(), d_out_ref.data(), ref_g.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    cuda::sync_download(ctx.stream.get());

    const int reps = fast ? 4 : 16;
    for (int r = 0; r < reps; ++r) {
        spill->begin_window(ctx.stream.get());
        CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream.get()));
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(gm);

        std::vector<float> got(static_cast<std::size_t>(gm * syn.hidden));
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out_hyb.data(), got.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        cuda::sync_download(ctx.stream.get());
        SEPPIA_TEST_CHECK(rel_l2_err(got, ref_g) < 1.5e-2);
    }

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

void test_pinned_ring_wraparound_and_2hit_promotion(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get());
    auto cfg = syn.make_config();
    cfg.policy.admit_uses = 2;
    cfg.policy.admit_margin = 0;
    auto spill = SpillMoe::create(cfg, ctx.facts, ctx.stream.get());

    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    const auto wb = kernels::moe::workspace_bytes(pol, 4, 0, syn.shape);
    cuda::DeviceBuffer ws_buf(std::max<std::size_t>(wb.scratch_bytes, 4096));
    cuda::DeviceBuffer cnt_buf(std::max<std::size_t>(wb.counter_bytes, 256));
    cuda::DeviceBuffer act_buf(static_cast<std::size_t>(4 * syn.top_k * syn.inter) * sizeof(uint16_t));
    cuda::DeviceBuffer d_x(static_cast<std::size_t>(4 * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_ids(static_cast<std::size_t>(4 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_slot_ids(static_cast<std::size_t>(4 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_wts(static_cast<std::size_t>(4 * syn.top_k) * sizeof(float));
    cuda::DeviceBuffer d_out(static_cast<std::size_t>(4 * syn.hidden) * sizeof(float));

    auto h_x = make_random_bf16_matrix(4, syn.hidden, 5050u);
    std::vector<float> h_wts(static_cast<std::size_t>(4 * syn.top_k), 0.25f);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_wts.data(), h_wts.data(), h_wts.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));

    {
        std::vector<int32_t> one_miss = {0, 1, 2, 11, 0, 1, 2, 15, 0, 1, 2, 15, 0, 1, 2, 15};
        CUDA_CHECK(cudaMemcpyAsync(d_ids.data(), one_miss.data(), one_miss.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        spill->begin_window(ctx.stream.get());
        spill->record_layer_ring(0, 4, static_cast<const int32_t*>(d_ids.data()),
                                 static_cast<int32_t*>(d_slot_ids.data()),
                                 static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
        run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, 4,
                                static_cast<const uint16_t*>(d_x.data()),
                                static_cast<const int32_t*>(d_slot_ids.data()),
                                static_cast<const float*>(d_wts.data()),
                                static_cast<float*>(d_out.data()), act_buf, ws_buf, cnt_buf);
        spill->record_layer_merge(0, 4, static_cast<const int32_t*>(d_ids.data()),
                                  static_cast<const float*>(d_wts.data()),
                                  static_cast<float*>(d_out.data()), false, nullptr, 0,
                                  ctx.stream.get(), false);
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(1);
        cuda::sync_setup(ctx.stream.get());
        spill->begin_window(ctx.stream.get());
        spill->settle_accepted(0);
        SEPPIA_TEST_EQ(spill->stats().promotions, uint64_t{0});
    }

    for (int w = 0; w < 12; ++w) {
        const int cold = 12 + (w / 3) % 4;
        std::vector<int32_t> h_ids = {0, 1, 2, cold, 0, 1, 2, 15, 0, 1, 2, 15, 0, 1, 2, 15};
        CUDA_CHECK(cudaMemcpyAsync(d_ids.data(), h_ids.data(), h_ids.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        spill->begin_window(ctx.stream.get());
        spill->record_layer_ring(0, 4, static_cast<const int32_t*>(d_ids.data()),
                                 static_cast<int32_t*>(d_slot_ids.data()),
                                 static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
        run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, 4,
                                static_cast<const uint16_t*>(d_x.data()),
                                static_cast<const int32_t*>(d_slot_ids.data()),
                                static_cast<const float*>(d_wts.data()),
                                static_cast<float*>(d_out.data()), act_buf, ws_buf, cnt_buf);
        spill->record_layer_merge(0, 4, static_cast<const int32_t*>(d_ids.data()),
                                  static_cast<const float*>(d_wts.data()),
                                  static_cast<float*>(d_out.data()), false, nullptr, 0,
                                  ctx.stream.get(), false);
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(1);
    }
    cuda::sync_setup(ctx.stream.get());
    spill->begin_window(ctx.stream.get());
    spill->settle_accepted(0);

    const SpillStats st = spill->stats();
    SEPPIA_TEST_CHECK(st.promotions >= 1);
}

void test_prefill_crossover_staged_parity_and_pe128(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get());
    auto spill = SpillMoe::create(syn.make_config(), ctx.facts, ctx.stream.get());

    {
        auto inert = spill->begin_prefill(16, 0, ctx.stream.get());
        SEPPIA_TEST_CHECK(!inert.is_staged());
    }

    const int tokens = 32;
    auto h_x = make_random_bf16_matrix(tokens, syn.hidden, 6060u);
    std::vector<float> h_logits(static_cast<std::size_t>(tokens * syn.experts));
    std::mt19937 rng(7070u);
    std::uniform_real_distribution<float> ldist(-1.0f, 1.0f);
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < syn.experts; ++e) {
            const float bias = (t >= tokens - 8 && e >= 12) ? 4.0f : 0.0f;
            h_logits[static_cast<std::size_t>(t * syn.experts + e)] = ldist(rng) + bias;
        }
    }

    cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_logits(h_logits.size() * sizeof(float));
    cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(tokens * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_out_staged(static_cast<std::size_t>(tokens * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_top_idx(static_cast<std::size_t>(tokens * syn.top_k) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_logits.data(), h_logits.data(), h_logits.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));

    const nn::MoE moe_ref{syn.ref_views[0], nullptr, nullptr, &ctx.facts, &ctx.paths, syn.shape};
    const nn::MoE moe_sp0{spill->layer_gpu_view(0), nullptr, nullptr, &ctx.facts, &ctx.paths,
                          syn.shape};
    const nn::MoE moe_sp1{spill->layer_gpu_view(1), nullptr, nullptr, &ctx.facts, &ctx.paths,
                          syn.shape};

    nn::PrefillMissStage dummy_stage{};
    nn::Ctx m_staged = nn::Ctx::measure();
    moe_sp0.prefill(m_staged, nn::Tensor<const __nv_bfloat16>{nullptr, tokens, syn.hidden},
                    static_cast<const float*>(d_logits.data()),
                    nn::Tensor<__nv_bfloat16>{nullptr, tokens, syn.hidden}, {}, nullptr,
                    RouterScore::softmax, nullptr, &dummy_stage,
                    static_cast<int32_t*>(d_top_idx.data()));

    const std::size_t scratch_bytes =
        math::align_up(m_staged.peak_bytes + (std::size_t{2} << 20), std::size_t{4096});
    cuda::Arena scratch(scratch_bytes);

    {
        nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
        moe_ref.prefill(c,
                        nn::Tensor<const __nv_bfloat16>{
                            reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens, syn.hidden},
                        static_cast<const float*>(d_logits.data()),
                        nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out_ref.data()),
                                                  tokens, syn.hidden},
                        {}, nullptr, RouterScore::softmax);
    }

    {
        auto guard = spill->begin_prefill(spill->crossover_tokens() + 64, 0, ctx.stream.get());
        SEPPIA_TEST_CHECK(guard.is_staged());

        const auto st0 = guard.stage_layer(0, ctx.stream.get());
        {
            nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
            moe_sp0.prefill(
                c,
                nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(d_x.data()),
                                                tokens, syn.hidden},
                static_cast<const float*>(d_logits.data()),
                nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out_staged.data()),
                                          tokens, syn.hidden},
                {}, nullptr, RouterScore::softmax, nullptr, &st0,
                static_cast<int32_t*>(d_top_idx.data()));
        }
        guard.record_pe128(0, tokens, static_cast<const int32_t*>(d_top_idx.data()),
                           ctx.stream.get());

        const auto st1 = guard.stage_layer(1, ctx.stream.get());
        nn::Ctx c1 = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
        moe_sp1.prefill(
            c1,
            nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(d_x.data()),
                                            tokens, syn.hidden},
            static_cast<const float*>(d_logits.data()),
            nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out_staged.data()),
                                      tokens, syn.hidden},
            {}, nullptr, RouterScore::softmax, nullptr, &st1,
            static_cast<int32_t*>(d_top_idx.data()));
        guard.record_pe128(1, tokens, static_cast<const int32_t*>(d_top_idx.data()),
                           ctx.stream.get());

        const auto st0_chk = guard.stage_layer(0, ctx.stream.get());
        nn::Ctx c0 = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
        moe_sp0.prefill(
            c0,
            nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(d_x.data()),
                                            tokens, syn.hidden},
            static_cast<const float*>(d_logits.data()),
            nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out_staged.data()),
                                      tokens, syn.hidden},
            {}, nullptr, RouterScore::softmax, nullptr, &st0_chk,
            static_cast<int32_t*>(d_top_idx.data()));
    }

    std::vector<uint16_t> h_ref_u16(static_cast<std::size_t>(tokens * syn.hidden));
    std::vector<uint16_t> h_stg_u16(static_cast<std::size_t>(tokens * syn.hidden));
    CUDA_CHECK(cudaMemcpyAsync(h_ref_u16.data(), d_out_ref.data(),
                               h_ref_u16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                               ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(h_stg_u16.data(), d_out_staged.data(),
                               h_stg_u16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                               ctx.stream.get()));
    cuda::sync_download(ctx.stream.get());

    std::vector<float> ref_f(h_ref_u16.size()), stg_f(h_stg_u16.size());
    for (std::size_t i = 0; i < h_ref_u16.size(); ++i) {
        ref_f[i] = bf16_bits_to_f32(h_ref_u16[i]);
        stg_f[i] = bf16_bits_to_f32(h_stg_u16[i]);
    }
    SEPPIA_TEST_CHECK(rel_l2_err(stg_f, ref_f) < 1e-2);

    {
        const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
        const auto wb = kernels::moe::workspace_bytes(pol, 1, 0, syn.shape);
        cuda::DeviceBuffer ws_b(std::max<std::size_t>(wb.scratch_bytes, 4096));
        cuda::DeviceBuffer cnt_b(std::max<std::size_t>(wb.counter_bytes, 256));
        cuda::DeviceBuffer act_b(static_cast<std::size_t>(syn.top_k * syn.inter) * sizeof(uint16_t));
        cuda::DeviceBuffer d_ids_warm(static_cast<std::size_t>(syn.top_k) * sizeof(int32_t));
        cuda::DeviceBuffer d_slot_warm(static_cast<std::size_t>(syn.top_k) * sizeof(int32_t));
        cuda::DeviceBuffer d_wts_warm(static_cast<std::size_t>(syn.top_k) * sizeof(float));
        cuda::DeviceBuffer d_out_warm(static_cast<std::size_t>(syn.hidden) * sizeof(float));
        const std::array<int32_t, 4> warm_ids{12, 13, 14, 15};
        const std::array<float, 4> warm_wts{0.25f, 0.25f, 0.25f, 0.25f};
        CUDA_CHECK(cudaMemcpyAsync(d_ids_warm.data(), warm_ids.data(), sizeof(warm_ids),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_wts_warm.data(), warm_wts.data(), sizeof(warm_wts),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        const uint64_t misses_before = spill->stats().cpu_misses;
        spill->begin_window(ctx.stream.get());
        spill->record_layer_ring(0, 1, static_cast<const int32_t*>(d_ids_warm.data()),
                                 static_cast<int32_t*>(d_slot_warm.data()),
                                 static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
        run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, 1,
                                static_cast<const uint16_t*>(d_x.data()),
                                static_cast<const int32_t*>(d_slot_warm.data()),
                                static_cast<const float*>(d_wts_warm.data()),
                                static_cast<float*>(d_out_warm.data()), act_b, ws_b, cnt_b);
        spill->record_layer_merge(0, 1, static_cast<const int32_t*>(d_ids_warm.data()),
                                  static_cast<const float*>(d_wts_warm.data()),
                                  static_cast<float*>(d_out_warm.data()), false, nullptr, 0,
                                  ctx.stream.get(), false);
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(1);
        SEPPIA_TEST_EQ(spill->stats().cpu_misses, misses_before);
    }
    {
        std::vector<cuda::PinnedHost> h4_w13(4);
        std::vector<cuda::PinnedHost> h4_w2(4);
        std::vector<cuda::DeviceBuffer> r4_w13(4);
        std::vector<cuda::DeviceBuffer> r4_w2(4);
        std::vector<kernels::Expert> ref4(4);
        SpillMoeConfig cfg4{};
        cfg4.device_id = 0;
        cfg4.max_decode_rows = 32;
        const std::size_t w13_tot = static_cast<std::size_t>(syn.experts) * syn.w13_stride;
        const std::size_t w2_tot = static_cast<std::size_t>(syn.experts) * syn.w2_stride;
        for (int l = 0; l < 4; ++l) {
            auto v13 = make_random_mxfp4_matrix(syn.experts, 2 * syn.inter, syn.hidden,
                                                9000u + static_cast<uint32_t>(l) * 19u);
            auto v2 = make_random_mxfp4_matrix(syn.experts, syn.hidden, syn.inter,
                                               9500u + static_cast<uint32_t>(l) * 23u);
            auto p13 = cuda::try_pin(w13_tot);
            auto p2 = cuda::try_pin(w2_tot);
            SEPPIA_TEST_CHECK(p13.has_value() && p2.has_value());
            h4_w13[l] = std::move(*p13);
            h4_w2[l] = std::move(*p2);
            std::memcpy(h4_w13[l].data(), v13.data(), w13_tot);
            std::memcpy(h4_w2[l].data(), v2.data(), w2_tot);
            r4_w13[l] = cuda::DeviceBuffer(w13_tot);
            r4_w2[l] = cuda::DeviceBuffer(w2_tot);
            CUDA_CHECK(cudaMemcpyAsync(r4_w13[l].data(), h4_w13[l].data(), w13_tot,
                                       cudaMemcpyHostToDevice, ctx.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(r4_w2[l].data(), h4_w2[l].data(), w2_tot,
                                       cudaMemcpyHostToDevice, ctx.stream.get()));
            kernels::Expert ex{};
            ex.w13 = h4_w13[l].data();
            ex.w2 = h4_w2[l].data();
            ex.w13_format = kernels::ExpertFormat::mxfp4;
            ex.w2_format = kernels::ExpertFormat::mxfp4;
            ex.gate_up = kernels::GateUpLayout::interleaved;
            ex.w13_layout = kernels::ExpertLayout::row_major;
            ex.w2_layout = kernels::ExpertLayout::row_major;
            SpillMoeLayerDesc ld{};
            ld.layer = l;
            ld.vram_slots = 4 + (l % 4);
            ld.w13_stride_bytes = syn.w13_stride;
            ld.w2_stride_bytes = syn.w2_stride;
            ld.host_experts = ex;
            ld.shape = syn.shape;
            cfg4.layers.push_back(ld);
            ex.w13 = r4_w13[l].data();
            ex.w2 = r4_w2[l].data();
            ref4[l] = ex;
        }
        cuda::sync_setup(ctx.stream.get());
        auto spill4 = SpillMoe::create(cfg4, ctx.facts, ctx.stream.get());
        std::vector<cuda::DeviceBuffer> d_out4(4);
        for (int l = 0; l < 4; ++l) {
            d_out4[l] = cuda::DeviceBuffer(static_cast<std::size_t>(tokens * syn.hidden) *
                                           sizeof(uint16_t));
        }
        {
            auto g4 = spill4->begin_prefill(spill4->crossover_tokens() + 64, 0, ctx.stream.get());
            SEPPIA_TEST_CHECK(g4.is_staged());
            for (int l = 0; l < 4; ++l) {
                const auto st = g4.stage_layer(l, ctx.stream.get());
                const nn::MoE moe_l{spill4->layer_gpu_view(l), nullptr, nullptr, &ctx.facts,
                                    &ctx.paths, syn.shape};
                nn::Ctx cl =
                    nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
                moe_l.prefill(
                    cl,
                    nn::Tensor<const __nv_bfloat16>{
                        reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens, syn.hidden},
                    static_cast<const float*>(d_logits.data()),
                    nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out4[l].data()),
                                              tokens, syn.hidden},
                    {}, nullptr, RouterScore::softmax, nullptr, &st,
                    static_cast<int32_t*>(d_top_idx.data()));
            }
        }
        for (int l = 0; l < 4; ++l) {
            const nn::MoE moe_r{ref4[l], nullptr, nullptr, &ctx.facts, &ctx.paths, syn.shape};
            nn::Ctx cr = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
            moe_r.prefill(
                cr,
                nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(d_x.data()),
                                                tokens, syn.hidden},
                static_cast<const float*>(d_logits.data()),
                nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out_ref.data()),
                                          tokens, syn.hidden},
                {}, nullptr, RouterScore::softmax);
            CUDA_CHECK(cudaMemcpyAsync(h_ref_u16.data(), d_out_ref.data(),
                                       h_ref_u16.size() * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, ctx.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(h_stg_u16.data(), d_out4[l].data(),
                                       h_stg_u16.size() * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, ctx.stream.get()));
            cuda::sync_download(ctx.stream.get());
            for (std::size_t i = 0; i < h_ref_u16.size(); ++i) {
                ref_f[i] = bf16_bits_to_f32(h_ref_u16[i]);
                stg_f[i] = bf16_bits_to_f32(h_stg_u16[i]);
            }
            SEPPIA_TEST_CHECK(rel_l2_err(stg_f, ref_f) < 1e-2);
        }
    }
}

void test_vmm_lend_reclaim_zero_leak_and_two_plane_oom(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get(), 1024, 512, 16, 4, 12);
    cuda::VmmReservoir reservoir(std::size_t{64} << 20);
    auto spill = SpillMoe::create(syn.make_config(/*use_vmm=*/true), ctx.facts, ctx.stream.get(),
                                  &reservoir);

    if (!spill->is_fallback_vmm()) {
        std::size_t free0 = 0, total0 = 0;
        CUDA_CHECK(cudaMemGetInfo(&free0, &total0));

        for (int cycle = 0; cycle < 3; ++cycle) {
            const std::size_t lent =
                spill->set_kv_lend_bytes(std::size_t{8} << 20, ctx.stream.get());
            SEPPIA_TEST_CHECK(lent > 0);
            SEPPIA_TEST_CHECK(reservoir.cached_bytes() > 0);
            SEPPIA_TEST_CHECK(spill->live_slots(0) >= syn.top_k);
            SEPPIA_TEST_CHECK(spill->live_slots(1) >= syn.top_k);

            {
                auto guard =
                    spill->begin_prefill(spill->crossover_tokens() + 32, 0, ctx.stream.get());
                SEPPIA_TEST_CHECK(guard.is_staged());
            }

            const std::size_t rem = spill->set_kv_lend_bytes(0, ctx.stream.get());
            SEPPIA_TEST_EQ(rem, std::size_t{0});
            SEPPIA_TEST_EQ(spill->live_slots(0), spill->max_slots(0));
            SEPPIA_TEST_EQ(spill->live_slots(1), spill->max_slots(1));
        }

        reservoir.clear();
        cuda::sync_setup(ctx.stream.get());
        std::size_t free1 = 0, total1 = 0;
        CUDA_CHECK(cudaMemGetInfo(&free1, &total1));
        const std::size_t leak = free0 > free1 ? (free0 - free1) : 0;
        SEPPIA_TEST_CHECK(leak <= (std::size_t{2} << 20));
    }

    auto fb_spill = SpillMoe::create(syn.make_config(/*use_vmm=*/false), ctx.facts,
                                     ctx.stream.get(), nullptr);
    SEPPIA_TEST_CHECK(fb_spill->is_fallback_vmm());
    SEPPIA_TEST_EQ(fb_spill->set_kv_lend_bytes(std::size_t{8} << 20, ctx.stream.get()),
                   std::size_t{0});

    if (cuda::vmm_supported(0)) {
        cuda::VmmReservoir rb_res(std::size_t{32} << 20);
        cuda::Heap w13;
        cuda::Heap w2;
        w13.reserve(std::size_t{8} << 20);
        const std::size_t gran = w13.granularity_bytes();
        w13.grow(gran, gran);
        w2.reserve(gran);
        w2.grow(gran, gran);

        const std::size_t w13_prev = w13.mapped_bytes();
        bool rolled_back = false;
        try {
            cuda::vmm_grow_elastic(w13, gran * 2u, &rb_res, gran);
            cuda::vmm_grow_elastic(w2, gran * 2u, &rb_res, gran);
        } catch (...) {
            if (w13.mapped_bytes() > w13_prev) {
                auto rb = w13.detach_tail_chunks(w13_prev, w13.mapped_bytes() - w13_prev);
                rb_res.deposit(std::move(rb));
                rolled_back = true;
            }
        }
        SEPPIA_TEST_CHECK(rolled_back);
        SEPPIA_TEST_EQ(w13.mapped_bytes(), w13_prev);
        SEPPIA_TEST_EQ(w2.mapped_bytes(), gran);
        SEPPIA_TEST_EQ(rb_res.cached_bytes(), gran);
        rb_res.clear();
    }
}

void test_abort_recover_and_inflight_teardown(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get());
    auto spill = SpillMoe::create(syn.make_config(), ctx.facts, ctx.stream.get());

    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    const auto wb = kernels::moe::workspace_bytes(pol, 4, 0, syn.shape);
    cuda::DeviceBuffer ws_buf(std::max<std::size_t>(wb.scratch_bytes, 4096));
    cuda::DeviceBuffer cnt_buf(std::max<std::size_t>(wb.counter_bytes, 256));
    cuda::DeviceBuffer act_buf(static_cast<std::size_t>(4 * syn.top_k * syn.inter) * sizeof(uint16_t));
    cuda::DeviceBuffer d_x(static_cast<std::size_t>(4 * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_ids(static_cast<std::size_t>(4 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_slot_ids(static_cast<std::size_t>(4 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_wts(static_cast<std::size_t>(4 * syn.top_k) * sizeof(float));
    cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(4 * syn.hidden) * sizeof(float));
    cuda::DeviceBuffer d_out_hyb(static_cast<std::size_t>(4 * syn.hidden) * sizeof(float));

    auto h_x = make_random_bf16_matrix(2, syn.hidden, 8080u);
    std::vector<int32_t> h_ids = {0, 1, 10, 11, 2, 3, 12, 13};
    std::vector<float> h_wts(8, 0.25f);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_ids.data(), h_ids.data(), h_ids.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_wts.data(), h_wts.data(), h_wts.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));

    spill->begin_window(ctx.stream.get());
    spill->abort();
    spill->record_layer_ring(0, 2, static_cast<const int32_t*>(d_ids.data()),
                             static_cast<int32_t*>(d_slot_ids.data()),
                             static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
    spill->record_layer_merge(0, 2, static_cast<const int32_t*>(d_ids.data()),
                              static_cast<const float*>(d_wts.data()),
                              static_cast<float*>(d_out_hyb.data()), false, nullptr, 0,
                              ctx.stream.get(), false);
    spill->recover(ctx.stream.get());

    run_gpu_resident_decode(ctx, syn.ref_views[0], syn.shape, 2,
                            static_cast<const uint16_t*>(d_x.data()),
                            static_cast<const int32_t*>(d_ids.data()),
                            static_cast<const float*>(d_wts.data()),
                            static_cast<float*>(d_out_ref.data()), act_buf, ws_buf, cnt_buf);
    spill->begin_window(ctx.stream.get());
    spill->record_layer_ring(0, 2, static_cast<const int32_t*>(d_ids.data()),
                             static_cast<int32_t*>(d_slot_ids.data()),
                             static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
    run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, 2,
                            static_cast<const uint16_t*>(d_x.data()),
                            static_cast<const int32_t*>(d_slot_ids.data()),
                            static_cast<const float*>(d_wts.data()),
                            static_cast<float*>(d_out_hyb.data()), act_buf, ws_buf, cnt_buf);
    spill->record_layer_merge(0, 2, static_cast<const int32_t*>(d_ids.data()),
                              static_cast<const float*>(d_wts.data()),
                              static_cast<float*>(d_out_hyb.data()), false, nullptr, 0,
                              ctx.stream.get(), false);
    spill->after_graph_launch(ctx.stream.get());
    spill->settle_accepted(2);

    std::vector<float> ref_h(static_cast<std::size_t>(2 * syn.hidden));
    std::vector<float> hyb_h(static_cast<std::size_t>(2 * syn.hidden));
    CUDA_CHECK(cudaMemcpyAsync(ref_h.data(), d_out_ref.data(), ref_h.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(hyb_h.data(), d_out_hyb.data(), hyb_h.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    cuda::sync_download(ctx.stream.get());
    SEPPIA_TEST_CHECK(rel_l2_err(hyb_h, ref_h) < 1.5e-2);

    {
        auto doomed = SpillMoe::create(syn.make_config(), ctx.facts, ctx.stream.get());
        doomed->begin_window(ctx.stream.get());
    }
}

void test_multichunk_span_prefill_parity_and_coalescing(GpuCtx& ctx) {
    constexpr int k_layers = 4;
    constexpr int k_hidden = 256;
    constexpr int k_inter = 128;
    constexpr int k_experts = 16;
    constexpr int k_top_k = 4;
    constexpr int k_vram_slots = 6;

    kernels::MoeShape shape{};
    shape.hidden = k_hidden;
    shape.inter = k_inter;
    shape.experts = k_experts;
    shape.top_k = k_top_k;
    shape.softcap_act = false;
    shape.act = kernels::MoeAct::swiglu;

    const std::size_t w13_stride =
        static_cast<std::size_t>(2 * k_inter) * static_cast<std::size_t>(k_hidden / 32) * 17u;
    const std::size_t w2_stride =
        static_cast<std::size_t>(k_hidden) * static_cast<std::size_t>(k_inter / 32) * 17u;
    const std::size_t w13_tot = static_cast<std::size_t>(k_experts) * w13_stride;
    const std::size_t w2_tot = static_cast<std::size_t>(k_experts) * w2_stride;

    std::vector<cuda::PinnedHost> h_w13(k_layers);
    std::vector<cuda::PinnedHost> h_w2(k_layers);
    std::vector<cuda::DeviceBuffer> r_w13(k_layers);
    std::vector<cuda::DeviceBuffer> r_w2(k_layers);
    std::vector<kernels::Expert> ref_views(k_layers);
    SpillMoeConfig cfg{};
    cfg.device_id = 0;
    cfg.max_decode_rows = 32;
    cfg.policy.admit_uses = 1;
    cfg.policy.admit_margin = 0;
    for (int l = 0; l < k_layers; ++l) {
        auto v13 = make_random_mxfp4_matrix(k_experts, 2 * k_inter, k_hidden,
                                            11000u + static_cast<uint32_t>(l) * 37u);
        auto v2 = make_random_mxfp4_matrix(k_experts, k_hidden, k_inter,
                                           12000u + static_cast<uint32_t>(l) * 41u);
        auto p13 = cuda::try_pin(w13_tot);
        auto p2 = cuda::try_pin(w2_tot);
        SEPPIA_TEST_CHECK(p13.has_value() && p2.has_value());
        h_w13[l] = std::move(*p13);
        h_w2[l] = std::move(*p2);
        std::memcpy(h_w13[l].data(), v13.data(), w13_tot);
        std::memcpy(h_w2[l].data(), v2.data(), w2_tot);
        r_w13[l] = cuda::DeviceBuffer(w13_tot);
        r_w2[l] = cuda::DeviceBuffer(w2_tot);
        CUDA_CHECK(cudaMemcpyAsync(r_w13[l].data(), h_w13[l].data(), w13_tot,
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(r_w2[l].data(), h_w2[l].data(), w2_tot,
                                   cudaMemcpyHostToDevice, ctx.stream.get()));

        kernels::Expert ex{};
        ex.w13 = h_w13[l].data();
        ex.w2 = h_w2[l].data();
        ex.w13_format = kernels::ExpertFormat::mxfp4;
        ex.w2_format = kernels::ExpertFormat::mxfp4;
        ex.gate_up = kernels::GateUpLayout::interleaved;
        ex.w13_layout = kernels::ExpertLayout::row_major;
        ex.w2_layout = kernels::ExpertLayout::row_major;

        SpillMoeLayerDesc ld{};
        ld.layer = l;
        ld.vram_slots = k_vram_slots;
        ld.w13_stride_bytes = w13_stride;
        ld.w2_stride_bytes = w2_stride;
        ld.host_experts = ex;
        ld.shape = shape;
        cfg.layers.push_back(ld);

        ex.w13 = r_w13[l].data();
        ex.w2 = r_w2[l].data();
        ref_views[l] = ex;
    }
    cuda::sync_setup(ctx.stream.get());

    auto spill = SpillMoe::create(cfg, ctx.facts, ctx.stream.get());

    constexpr int k_chunk = 24;
    const std::array<std::pair<int, int>, 3> cases{{
        {k_chunk, k_chunk},
        {3 * k_chunk, 3 * k_chunk},
        {2 * k_chunk + 7, 2 * k_chunk + 7},
    }};
    const int max_tokens = 3 * k_chunk;

    nn::PrefillMissStage dummy_stage{};
    const nn::MoE moe_probe{spill->layer_gpu_view(0), nullptr, nullptr, &ctx.facts, &ctx.paths,
                            shape};
    nn::Ctx m_ctx = nn::Ctx::measure();
    moe_probe.prefill(m_ctx, nn::Tensor<const __nv_bfloat16>{nullptr, k_chunk, k_hidden}, nullptr,
                      nn::Tensor<__nv_bfloat16>{nullptr, k_chunk, k_hidden}, {}, nullptr,
                      RouterScore::softmax, nullptr, &dummy_stage, nullptr);
    cuda::Arena scratch(math::align_up(m_ctx.peak_bytes + (std::size_t{2} << 20), 4096u));

    cuda::DeviceBuffer d_x(static_cast<std::size_t>(max_tokens * k_hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_logits(static_cast<std::size_t>(max_tokens * k_experts) * sizeof(float));
    cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(max_tokens * k_hidden) *
                                 sizeof(uint16_t));
    cuda::DeviceBuffer d_top_idx(static_cast<std::size_t>(k_chunk * k_top_k) * sizeof(int32_t));

    for (std::size_t ci_case = 0; ci_case < cases.size(); ++ci_case) {
        const int total_tokens = cases[ci_case].first;
        const int req_span = cases[ci_case].second;
        auto h_x = make_random_bf16_matrix(total_tokens, k_hidden,
                                           13000u + static_cast<uint32_t>(ci_case));
        std::vector<float> h_logits(static_cast<std::size_t>(total_tokens * k_experts));
        std::mt19937 rng(14000u + static_cast<uint32_t>(ci_case));
        std::uniform_real_distribution<float> ldist(-1.0f, 1.0f);
        for (int t = 0; t < total_tokens; ++t) {
            for (int e = 0; e < k_experts; ++e) {
                const bool hot_tail = (t >= total_tokens - 16) && (e == 1 || e == 7 || e == 10 || e == 14);
                h_logits[static_cast<std::size_t>(t * k_experts + e)] =
                    ldist(rng) + (hot_tail ? 5.0f : 0.0f);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_logits.data(), h_logits.data(), h_logits.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));

        const int guard_tokens = std::max(total_tokens, spill->crossover_tokens() + 64);
        const std::size_t per_tok_bytes = static_cast<std::size_t>(3 * k_hidden) * sizeof(float);
        auto guard =
            spill->begin_prefill(guard_tokens, 0, ctx.stream.get(), k_chunk, per_tok_bytes);
        SEPPIA_TEST_CHECK(guard.is_staged());
        SEPPIA_TEST_CHECK(guard.span_plan().chunks_per_span >= 2);
        SEPPIA_TEST_EQ(guard.span_plan().state_bytes,
                       static_cast<std::size_t>(guard.span_plan().span_tokens) * per_tok_bytes);

        std::vector<cuda::DeviceBuffer> d_layer_out(k_layers);
        for (int l = 0; l < k_layers; ++l) {
            d_layer_out[l] = cuda::DeviceBuffer(
                static_cast<std::size_t>(total_tokens * k_hidden) * sizeof(uint16_t));
        }

        const int pass_span = (ci_case == 1) ? (2 * k_chunk) : req_span;
        int done = 0;
        while (done < total_tokens) {
            if (done > 0) guard.prefetch_pass_start(ctx.stream.get());
            const int pass_toks = std::min(pass_span, total_tokens - done);
            const int num_chunks = math::ceil_div(pass_toks, k_chunk);
            for (int l = 0; l < k_layers; ++l) {
                const nn::MoE moe_sp{spill->layer_gpu_view(l), nullptr, nullptr, &ctx.facts,
                                     &ctx.paths, shape};
                for (int ci = 0; ci < num_chunks; ++ci) {
                    const int off = done + ci * k_chunk;
                    const int cur = std::min(k_chunk, pass_toks - ci * k_chunk);
                    const auto st = guard.stage_layer(l, ctx.stream.get());
                    nn::Ctx c =
                        nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
                    moe_sp.prefill(
                        c,
                        nn::Tensor<const __nv_bfloat16>{
                            reinterpret_cast<const __nv_bfloat16*>(d_x.data()) +
                                static_cast<std::size_t>(off) * k_hidden,
                            cur, k_hidden},
                        static_cast<const float*>(d_logits.data()) +
                            static_cast<std::size_t>(off) * k_experts,
                        nn::Tensor<__nv_bfloat16>{
                            reinterpret_cast<__nv_bfloat16*>(d_layer_out[l].data()) +
                                static_cast<std::size_t>(off) * k_hidden,
                            cur, k_hidden},
                        {}, nullptr, RouterScore::softmax, nullptr, &st,
                        static_cast<int32_t*>(d_top_idx.data()));
                    guard.record_pe128(l, cur, static_cast<const int32_t*>(d_top_idx.data()),
                                       ctx.stream.get());
                }
            }
            done += pass_toks;
        }
        guard = SpillMoe::PrefillGuard{};

        std::vector<uint16_t> h_ref_u16(static_cast<std::size_t>(total_tokens * k_hidden));
        std::vector<uint16_t> h_got_u16(static_cast<std::size_t>(total_tokens * k_hidden));
        std::vector<float> ref_f(h_ref_u16.size());
        std::vector<float> got_f(h_got_u16.size());
        for (int l = 0; l < k_layers; ++l) {
            const nn::MoE moe_r{ref_views[l], nullptr, nullptr, &ctx.facts, &ctx.paths, shape};
            for (int off = 0; off < total_tokens; off += k_chunk) {
                const int cur = std::min(k_chunk, total_tokens - off);
                nn::Ctx cr =
                    nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
                moe_r.prefill(
                    cr,
                    nn::Tensor<const __nv_bfloat16>{
                        reinterpret_cast<const __nv_bfloat16*>(d_x.data()) +
                            static_cast<std::size_t>(off) * k_hidden,
                        cur, k_hidden},
                    static_cast<const float*>(d_logits.data()) +
                        static_cast<std::size_t>(off) * k_experts,
                    nn::Tensor<__nv_bfloat16>{
                        reinterpret_cast<__nv_bfloat16*>(d_out_ref.data()) +
                            static_cast<std::size_t>(off) * k_hidden,
                        cur, k_hidden},
                    {}, nullptr, RouterScore::softmax);
            }
            CUDA_CHECK(cudaMemcpyAsync(h_ref_u16.data(), d_out_ref.data(),
                                       h_ref_u16.size() * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, ctx.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(h_got_u16.data(), d_layer_out[l].data(),
                                       h_got_u16.size() * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, ctx.stream.get()));
            cuda::sync_download(ctx.stream.get());
            for (std::size_t i = 0; i < h_ref_u16.size(); ++i) {
                ref_f[i] = bf16_bits_to_f32(h_ref_u16[i]);
                got_f[i] = bf16_bits_to_f32(h_got_u16[i]);
            }
            SEPPIA_TEST_CHECK(rel_l2_err(got_f, ref_f) < 1e-2);
        }
    }

    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    const auto wb = kernels::moe::workspace_bytes(pol, 1, 0, shape);
    cuda::DeviceBuffer ws_b(std::max<std::size_t>(wb.scratch_bytes, 4096));
    cuda::DeviceBuffer cnt_b(std::max<std::size_t>(wb.counter_bytes, 256));
    cuda::DeviceBuffer act_b(static_cast<std::size_t>(k_top_k * k_inter) * sizeof(uint16_t));
    cuda::DeviceBuffer d_ids_w(static_cast<std::size_t>(k_top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_slot_w(static_cast<std::size_t>(k_top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_wts_w(static_cast<std::size_t>(k_top_k) * sizeof(float));
    cuda::DeviceBuffer d_out_w(static_cast<std::size_t>(k_hidden) * sizeof(float));
    const std::array<int32_t, 4> hot_ids{1, 7, 10, 14};
    const std::array<float, 4> hot_wts{0.25f, 0.25f, 0.25f, 0.25f};
    CUDA_CHECK(cudaMemcpyAsync(d_ids_w.data(), hot_ids.data(), sizeof(hot_ids),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_wts_w.data(), hot_wts.data(), sizeof(hot_wts),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    const uint64_t misses_before = spill->stats().cpu_misses;
    spill->begin_window(ctx.stream.get());
    spill->record_layer_ring(0, 1, static_cast<const int32_t*>(d_ids_w.data()),
                             static_cast<int32_t*>(d_slot_w.data()),
                             static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
    run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), shape, 1,
                            static_cast<const uint16_t*>(d_x.data()),
                            static_cast<const int32_t*>(d_slot_w.data()),
                            static_cast<const float*>(d_wts_w.data()),
                            static_cast<float*>(d_out_w.data()), act_b, ws_b, cnt_b);
    spill->record_layer_merge(0, 1, static_cast<const int32_t*>(d_ids_w.data()),
                              static_cast<const float*>(d_wts_w.data()),
                              static_cast<float*>(d_out_w.data()), false, nullptr, 0,
                              ctx.stream.get(), false);
    spill->after_graph_launch(ctx.stream.get());
    spill->settle_accepted(1);
    SEPPIA_TEST_EQ(spill->stats().cpu_misses, misses_before);
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return 77;
    }
    return seppia::test::run("models_spill_moe", [fast] {
        GpuCtx ctx;
        test_hybrid_vs_resident_parity_and_graph_replay(ctx, fast);
        test_pinned_ring_wraparound_and_2hit_promotion(ctx);
        test_prefill_crossover_staged_parity_and_pe128(ctx);
        test_multichunk_span_prefill_parity_and_coalescing(ctx);
        test_vmm_lend_reclaim_zero_leak_and_two_plane_oom(ctx);
        test_abort_recover_and_inflight_teardown(ctx);
    });
}
