#include "nn/attn.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mla.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "nn/norm.h"
#include "nn/tensor.h"
#include "models/inkling2/arch.h"
#include "test_support.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using namespace seppia;

static_assert(std::is_trivially_copyable_v<nn::Tensor<__nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<nn::Tensor<const __nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<nn::Tensor<__half>>);
static_assert(std::is_trivially_copyable_v<nn::Tensor<float>>);
static_assert(!std::is_polymorphic_v<nn::Tensor<__nv_bfloat16>>);
static_assert(!std::is_polymorphic_v<nn::Tensor<float>>);

static_assert(std::is_trivially_copyable_v<nn::CodedTensor>);
static_assert(!std::is_polymorphic_v<nn::CodedTensor>);

static_assert(std::is_trivially_copyable_v<nn::Tap>);
static_assert(!std::is_polymorphic_v<nn::Tap>);
static_assert(std::is_trivially_copyable_v<nn::Workspace>);
static_assert(!std::is_polymorphic_v<nn::Workspace>);
static_assert(!std::is_polymorphic_v<nn::Ctx>);
static_assert(!std::is_polymorphic_v<nn::Ctx::Scope>);

static_assert(std::is_trivially_copyable_v<nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<nn::RmsNorm<__nv_bfloat16, float>>);
static_assert(std::is_trivially_copyable_v<nn::RmsNorm<__half, __half>>);
static_assert(std::is_trivially_copyable_v<nn::RmsNorm<__half, float>>);
static_assert(!std::is_polymorphic_v<nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>>);
static_assert(!std::is_polymorphic_v<nn::RmsNorm<__half, float>>);

static_assert(std::is_trivially_copyable_v<nn::LayerNorm<__nv_bfloat16, __nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<nn::LayerNorm<__nv_bfloat16, float>>);
static_assert(std::is_trivially_copyable_v<nn::LayerNorm<float, __nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<nn::LayerNorm<float, float>>);
static_assert(!std::is_polymorphic_v<nn::LayerNorm<__nv_bfloat16, __nv_bfloat16>>);
static_assert(!std::is_polymorphic_v<nn::LayerNorm<float, float>>);

static_assert(std::is_trivially_copyable_v<nn::Linear>);
static_assert(!std::is_polymorphic_v<nn::Linear>);
static_assert(std::is_trivially_copyable_v<nn::Mlp>);
static_assert(!std::is_polymorphic_v<nn::Mlp>);
static_assert(std::is_trivially_copyable_v<nn::Embedding>);
static_assert(!std::is_polymorphic_v<nn::Embedding>);
static_assert(std::is_trivially_copyable_v<nn::KvView>);
static_assert(!std::is_polymorphic_v<nn::KvView>);
static_assert(std::is_trivially_copyable_v<nn::Attention>);
static_assert(!std::is_polymorphic_v<nn::Attention>);
static_assert(std::is_trivially_copyable_v<nn::DualLatentCacheView>);
static_assert(!std::is_polymorphic_v<nn::DualLatentCacheView>);
static_assert(std::is_trivially_copyable_v<nn::DualLatentAttention>);
static_assert(!std::is_polymorphic_v<nn::DualLatentAttention>);
static_assert(std::is_trivially_copyable_v<nn::MoE>);
static_assert(!std::is_polymorphic_v<nn::MoE>);
static_assert(std::is_trivially_copyable_v<nn::LmHead>);
static_assert(!std::is_polymorphic_v<nn::LmHead>);
static_assert(std::is_trivially_copyable_v<nn::Sampler>);
static_assert(!std::is_polymorphic_v<nn::Sampler>);

void test_tensor_views_and_slices() {
    nn::Tensor<__nv_bfloat16> null_t{nullptr, 16, 64};
    SEPPIA_TEST_CHECK(!null_t.empty());
    SEPPIA_TEST_CHECK(!null_t.has_data());
    SEPPIA_TEST_EQ(null_t.numel(), std::size_t{1024});
    SEPPIA_TEST_EQ(null_t.bytes(), std::size_t{2048});

    const auto null_slice = null_t.slice(4, 8);
    SEPPIA_TEST_CHECK(null_slice.data == nullptr);
    SEPPIA_TEST_EQ(null_slice.rows, 8);
    SEPPIA_TEST_EQ(null_slice.cols, 64);

    const auto zero_slice = null_t.slice(16, 0);
    SEPPIA_TEST_CHECK(zero_slice.data == nullptr);
    SEPPIA_TEST_CHECK(zero_slice.empty());

    SEPPIA_TEST_THROWS((void)null_t.slice(-1, 4), std::out_of_range);
    SEPPIA_TEST_THROWS((void)null_t.slice(0, -1), std::out_of_range);
    SEPPIA_TEST_THROWS((void)null_t.slice(12, 8), std::out_of_range);
    SEPPIA_TEST_THROWS((void)null_t.slice(17, 0), std::out_of_range);
    SEPPIA_TEST_THROWS((void)null_t.slice(1, INT_MAX), std::out_of_range);

    std::vector<__nv_bfloat16> storage(16 * 64);
    nn::Tensor<__nv_bfloat16> live{storage.data(), 16, 64};
    SEPPIA_TEST_CHECK(live.has_data());
    SEPPIA_TEST_CHECK(live.row(3) == storage.data() + 3 * 64);

    const auto sub = live.slice(5, 6);
    SEPPIA_TEST_CHECK(sub.data == storage.data() + 5 * 64);
    SEPPIA_TEST_EQ(sub.rows, 6);
    SEPPIA_TEST_EQ(sub.cols, 64);

    const auto empty_sub = live.slice(5, 0);
    SEPPIA_TEST_CHECK(empty_sub.data == nullptr);
    SEPPIA_TEST_EQ(empty_sub.rows, 0);

    const auto f32_view = live.view_as<float>(16, 32);
    SEPPIA_TEST_CHECK(static_cast<const void*>(f32_view.data) == static_cast<const void*>(live.data));
    SEPPIA_TEST_EQ(f32_view.rows, 16);
    SEPPIA_TEST_EQ(f32_view.cols, 32);
    SEPPIA_TEST_EQ(f32_view.bytes(), live.bytes());

    SEPPIA_TEST_THROWS((void)live.view_as<float>(16, 33), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)live.view_as<float>(-1, 32), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)live.view_as<float>(16, -1), std::invalid_argument);

    const nn::Tensor<const __nv_bfloat16> const_view = live;
    SEPPIA_TEST_CHECK(const_view.data == live.data);
    SEPPIA_TEST_EQ(const_view.rows, live.rows);
    SEPPIA_TEST_EQ(const_view.cols, live.cols);
}

void test_coded_tensor() {
    alignas(16) std::byte codes[64]{};
    alignas(16) std::byte scales[16]{};
    alignas(16) std::byte zeros[16]{};
    const std::int32_t row_map[2]{0, 1};
    const std::int32_t strip_map[2]{2, 3};
    const weights::Dense dense{
          .data = codes,
          .scales = scales,
          .zeros = zeros,
          .row_map = row_map,
          .rows = 128,
          .cols = 128,
          .group_elems = 32,
          .format = weights::DenseFormat::nvfp4,
          .exl3_bits = 4,
          .exl3_codebook = 1,
          .exl3_flags = weights::k_exl3_flag_strips,
          .layout = weights::DenseLayout::s8tc_16x32,
          .strip_map = strip_map,
          .map_strips = 2,
          .global_scale = 0.25f,
    };
    const nn::CodedTensor coded = nn::CodedTensor::from(dense);
    SEPPIA_TEST_CHECK(!coded.empty());
    SEPPIA_TEST_CHECK(coded.has_data());
    const weights::Dense roundtrip = coded.view();
    SEPPIA_TEST_CHECK(roundtrip.data == dense.data);
    SEPPIA_TEST_CHECK(roundtrip.scales == dense.scales);
    SEPPIA_TEST_CHECK(roundtrip.zeros == dense.zeros);
    SEPPIA_TEST_CHECK(roundtrip.row_map == dense.row_map);
    SEPPIA_TEST_EQ(roundtrip.rows, dense.rows);
    SEPPIA_TEST_EQ(roundtrip.cols, dense.cols);
    SEPPIA_TEST_EQ(roundtrip.group_elems, dense.group_elems);
    SEPPIA_TEST_EQ(roundtrip.format, dense.format);
    SEPPIA_TEST_EQ(roundtrip.exl3_bits, dense.exl3_bits);
    SEPPIA_TEST_EQ(roundtrip.exl3_codebook, dense.exl3_codebook);
    SEPPIA_TEST_EQ(roundtrip.exl3_flags, dense.exl3_flags);
    SEPPIA_TEST_EQ(roundtrip.layout, dense.layout);
    SEPPIA_TEST_CHECK(roundtrip.strip_map == dense.strip_map);
    SEPPIA_TEST_EQ(roundtrip.map_strips, dense.map_strips);
    SEPPIA_TEST_EQ(roundtrip.global_scale, dense.global_scale);
}

void test_ctx_measure_and_scope_peak() {
    nn::Ctx mc = nn::Ctx::measure();
    SEPPIA_TEST_CHECK(mc.is_measuring());
    SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{0});

    const auto zero_t = mc.alloc<float>(0, 64);
    SEPPIA_TEST_CHECK(zero_t.empty());
    SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{0});

    const auto zero_ws = mc.alloc_ws(0);
    SEPPIA_TEST_CHECK(zero_ws.data == nullptr && zero_ws.bytes == 0);
    SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{0});

    {
        auto outer = mc.scope();
        const auto a = mc.alloc<__nv_bfloat16>(16, 64);
        SEPPIA_TEST_CHECK(a.data == nullptr && a.rows == 16 && a.cols == 64);
        SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{2048});

        {
            auto branch_a = mc.scope();
            const auto b = mc.alloc<float>(32, 64);
            SEPPIA_TEST_CHECK(b.data == nullptr);
            SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{2048 + 8192});
        }
        SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{2048});

        {
            auto branch_b = mc.scope();
            const auto ws = mc.alloc_ws(1000);
            SEPPIA_TEST_CHECK(ws.data == nullptr && ws.bytes == 1000);
            SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{2048 + 1000});
        }
        SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{2048});
    }

    SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{0});
    SEPPIA_TEST_EQ(mc.peak_bytes, std::size_t{2048 + 8192});
    SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{10240});
    SEPPIA_TEST_EQ(mc.total_bytes(4096), std::size_t{12288});
}

void test_ctx_over_pointers_and_lifo() {
    SEPPIA_TEST_THROWS((void)nn::Ctx::over(nullptr, 1024, nullptr), std::invalid_argument);

    alignas(256) std::byte buf[4096]{};
    nn::Ctx c = nn::Ctx::over(buf, sizeof(buf), nullptr);
    SEPPIA_TEST_CHECK(!c.is_measuring());

    const auto a = c.alloc<float>(1, 3);
    SEPPIA_TEST_CHECK(reinterpret_cast<std::byte*>(a.data) == buf);
    SEPPIA_TEST_EQ(c.scratch.offset, std::size_t{12});

    std::byte* reused_ptr = nullptr;
    {
        auto s = c.scope();
        const auto b = c.alloc<float>(1, 10);
        reused_ptr = reinterpret_cast<std::byte*>(b.data);
        SEPPIA_TEST_CHECK(reused_ptr == buf + 256);
        SEPPIA_TEST_EQ(c.scratch.offset, std::size_t{256 + 40});
    }
    SEPPIA_TEST_EQ(c.scratch.offset, std::size_t{12});

    {
        auto s1 = c.scope();
        auto s2 = std::move(s1);
        const auto b2 = c.alloc<std::byte>(1, 100);
        SEPPIA_TEST_CHECK(b2.data == reused_ptr);
        s2.rewind();
        SEPPIA_TEST_EQ(c.scratch.offset, std::size_t{12});
    }

    {
        auto s1 = c.scope();
        (void)c.alloc<__nv_bfloat16>(8, 64);
        auto s2 = c.scope();
        (void)c.alloc<__nv_bfloat16>(8, 64);
        s1.rewind();
        SEPPIA_TEST_THROWS(s2.rewind(), std::logic_error);
    }

    SEPPIA_TEST_THROWS((void)c.alloc_ws(8192), std::runtime_error);
}

void test_tap_and_measuring_ops() {
    struct Record {
        int slot = -1;
        int rows = -1;
        int row_begin = -1;
        int calls = 0;
    };
    Record rec{};
    const nn::Tap tap{
          [](void* p, int slot, const __nv_bfloat16*, int rows, int row_begin, cudaStream_t) {
              auto* r = static_cast<Record*>(p);
              r->slot = slot;
              r->rows = rows;
              r->row_begin = row_begin;
              ++r->calls;
          },
          &rec,
          10,
    };
    SEPPIA_TEST_CHECK(tap.active());
    const nn::Tap shifted = tap.shift(5);
    shifted.emit(2, nn::Tensor<const __nv_bfloat16>{nullptr, 7, 16}, 3, nullptr);
    SEPPIA_TEST_EQ(rec.calls, 1);
    SEPPIA_TEST_EQ(rec.slot, 17);
    SEPPIA_TEST_EQ(rec.rows, 7);
    SEPPIA_TEST_EQ(rec.row_begin, 3);

    const nn::Tap inactive{};
    SEPPIA_TEST_CHECK(!inactive.active());
    inactive.emit(0, nn::Tensor<const __nv_bfloat16>{nullptr, 4, 4}, 0, nullptr);

    nn::Ctx mc = nn::Ctx::measure();
    const nn::Tensor<__nv_bfloat16> x{nullptr, 8, 64};
    const auto y1 = nn::RmsNorm<__nv_bfloat16>{nullptr, 1e-6f}(mc, x);
    const auto y2 = nn::LayerNorm<__nv_bfloat16>{nullptr, nullptr, 1e-5f}(mc, x);
    nn::add_inplace(mc, y1, y2);
    SEPPIA_TEST_EQ(y1.rows, 8);
    SEPPIA_TEST_EQ(y1.cols, 64);
    SEPPIA_TEST_EQ(y2.rows, 8);
    SEPPIA_TEST_EQ(y2.cols, 64);
    SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{2048});

    const nn::Tensor<__nv_bfloat16> bad{nullptr, 7, 64};
    SEPPIA_TEST_THROWS((nn::RmsNorm<__nv_bfloat16>{}.forward(mc, x, bad)), std::invalid_argument);
    SEPPIA_TEST_THROWS((nn::LayerNorm<__nv_bfloat16>{}.forward(mc, x, bad)), std::invalid_argument);
    SEPPIA_TEST_THROWS(nn::add_inplace(mc, bad, x), std::invalid_argument);
}

void test_measure_linear_and_mlp() {
    {
        nn::Ctx mc = nn::Ctx::measure();
        nn::Linear lin{};
        lin.w.rows = 128;
        lin.w.cols = 2304;
        lin.w.format = weights::DenseFormat::bf16;
        const nn::Tensor<__nv_bfloat16> x{nullptr, 4, 2304};
        const auto y = lin(mc, x);
        SEPPIA_TEST_EQ(y.rows, 4);
        SEPPIA_TEST_EQ(y.cols, 128);
        SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{4 * 128 * 2});
        nn::Ctx mc_add = nn::Ctx::measure();
        lin.add_to(mc_add, x, y);
        SEPPIA_TEST_EQ(mc_add.total_bytes(), std::size_t{4 * 128 * 4});
    }

    {
        nn::Ctx mc = nn::Ctx::measure();
        nn::Linear lin{};
        lin.w.rows = 64;
        lin.w.cols = 128;
        lin.w.format = weights::DenseFormat::int4;
        lin.blas_workspace_bytes = 4096;
        const nn::Tensor<__nv_bfloat16> x{nullptr, 16, 128};
        const nn::Tensor<__nv_bfloat16> y{nullptr, 16, 64};
        lin.forward(mc, x, y);
        SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{64 * 128 * 2 + 4096});
    }

    {
        nn::Ctx mc = nn::Ctx::measure();
        nn::Linear fc1{};
        fc1.w.rows = 256;
        fc1.w.cols = 64;
        fc1.blas_workspace_bytes = 2048;
        nn::Linear fc2{};
        fc2.w.rows = 64;
        fc2.w.cols = 128;
        fc2.blas_workspace_bytes = 2048;
        const nn::Mlp fused{.fc1 = fc1, .fc2 = fc2, .act = nn::Activation::swiglu};
        const nn::Tensor<__nv_bfloat16> x{nullptr, 16, 64};
        const auto y = fused(mc, x);
        SEPPIA_TEST_EQ(y.rows, 16);
        SEPPIA_TEST_EQ(y.cols, 64);
        SEPPIA_TEST_CHECK(mc.total_bytes() >= std::size_t{16 * 256 * 2 + 16 * 128 * 2 + 2048});

        nn::Linear gate{};
        gate.w.rows = 128;
        gate.w.cols = 64;
        gate.blas_workspace_bytes = 2048;
        nn::Linear up{};
        up.w.rows = 128;
        up.w.cols = 64;
        up.blas_workspace_bytes = 2048;
        const nn::Mlp split{.fc1 = gate, .up = up, .fc2 = fc2, .act = nn::Activation::swiglu};
        SEPPIA_TEST_CHECK(split.is_split_gate());
        nn::Ctx mc2 = nn::Ctx::measure();
        const nn::Tensor<__nv_bfloat16> h{nullptr, 16, 64};
        split.add_to(mc2, nn::RmsNorm<__nv_bfloat16>{nullptr, 1e-6f}, h);
        SEPPIA_TEST_CHECK(mc2.total_bytes() >= std::size_t{16 * 64 * 2 + 16 * 128 * 4 + 2048});

        const nn::Mlp bad_split{.fc1 = gate, .up = up, .fc2 = fc2, .act = nn::Activation::gelu_tanh};
        SEPPIA_TEST_THROWS(bad_split.forward(mc2, x, h), std::invalid_argument);
    }
}

void test_measure_embedding_attn_moe_head() {
    {
        nn::Ctx mc = nn::Ctx::measure();
        nn::Embedding emb{};
        emb.table.rows = 1024;
        emb.table.cols = 64;
        emb.table.format = weights::DenseFormat::bf16;
        const auto out = emb(mc, static_cast<const std::int32_t*>(nullptr), 12);
        SEPPIA_TEST_EQ(out.rows, 12);
        SEPPIA_TEST_EQ(out.cols, 64);
        SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{12 * 64 * 2});

        const std::int32_t host_ids[3]{0, 1, 2};
        const auto host_out = emb.forward_host(mc, host_ids);
        SEPPIA_TEST_EQ(host_out.rows, 3);
        SEPPIA_TEST_EQ(host_out.cols, 64);
        SEPPIA_TEST_THROWS((void)emb(mc, static_cast<const std::int64_t*>(nullptr), 4),
                           std::invalid_argument);
    }

    {
        nn::Ctx mc = nn::Ctx::measure();
        const nn::Attention attn{.max_ctx_tokens = 2048, .window = 0, .log_scaling = true};
        const nn::KvView kv{.format = kv::Format::seal4, .capacity_rows = 2048};
        SEPPIA_TEST_CHECK(kv.is_sealed());
        SEPPIA_TEST_CHECK(!kv.is_sliding());
        const auto wb = attn.workspace_bytes(4, kv::Format::seal4);
        kernels::attn::Decode d{};
        d.m = 4;
        attn.decode(mc, d, kv);
        SEPPIA_TEST_EQ(mc.total_bytes(), math::align_up(wb.scratch_bytes, std::size_t{256}) +
                                             math::align_up(wb.counter_bytes, std::size_t{256}));
        d.m = kernels::attn::k_max_decode_m + 1;
        SEPPIA_TEST_THROWS(attn.decode(mc, d, kv), std::invalid_argument);
    }

    {
        nn::Ctx mc = nn::Ctx::measure();
        const nn::MoE moe{.blas_workspace_bytes = 4096};
        const nn::Tensor<__nv_bfloat16> x_dec{nullptr, 2, seppia::models::inkling2::k_hidden};
        moe.decode(mc, x_dec, nullptr, nullptr, nullptr, nullptr, nullptr);
        const std::size_t dec_bytes = mc.total_bytes();
        SEPPIA_TEST_CHECK(dec_bytes >= std::size_t(2 * seppia::models::inkling2::k_top_k) * seppia::models::inkling2::k_inter * 2);

        nn::Ctx mc_pf = nn::Ctx::measure();
        const nn::Tensor<__nv_bfloat16> x_pf{nullptr, 16, seppia::models::inkling2::k_hidden};
        const float dummy_logits = 0.0f;
        const auto y_pf = moe.prefill(mc_pf, x_pf, &dummy_logits);
        SEPPIA_TEST_EQ(y_pf.rows, 16);
        SEPPIA_TEST_EQ(y_pf.cols, seppia::models::inkling2::k_hidden);
        SEPPIA_TEST_CHECK(mc_pf.total_bytes() > kernels::moe::route_scratch_bytes(16));
    }

    {
        nn::Ctx mc = nn::Ctx::measure();
        nn::LmHead head{};
        head.w.rows = 1024;
        head.w.cols = seppia::models::inkling2::k_hidden;
        head.w.format = weights::DenseFormat::bf16;
        const nn::Tensor<__nv_bfloat16> x{nullptr, 2, seppia::models::inkling2::k_hidden};
        const auto logits = head(mc, x);
        SEPPIA_TEST_EQ(logits.rows, 2);
        SEPPIA_TEST_EQ(logits.cols, 1024);
        SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{2 * 1024 * 4});

        nn::Ctx mc_s = nn::Ctx::measure();
        const nn::Sampler sampler{.params = {.temperature = 0.8f, .top_k = 40, .top_p = 0.9f}};
        const auto wb = nn::Sampler::workspace_bytes(2);
        kernels::head::SamplerRng rng{42, 0};
        sampler.sample(mc_s, logits, rng, nullptr);
        SEPPIA_TEST_EQ(mc_s.total_bytes(), math::align_up(wb.scratch_bytes, std::size_t{256}) +
                                               math::align_up(wb.counter_bytes, std::size_t{256}));
    }
}

void test_pruned_unembed_eligibility() {
    using F = weights::DenseFormat;
    using L = weights::DenseLayout;
    const uint8_t dummy_data = 0;
    const float dummy_scale = 1.0f;
    const std::int32_t dummy_map = 0;

    for (F fmt : {F::bf16, F::fp8, F::int8, F::int4, F::q4_0, F::q5_0, F::q8_0, F::q2_k, F::q3_k,
                  F::q4_k, F::q5_k, F::q6_k, F::iq4_nl, F::iq4_xs, F::mxfp4, F::nvfp4}) {
        SEPPIA_TEST_CHECK(kernels::head::pruned::supports_format(fmt, L::row_major));
    }
    for (F fmt : {F::exl3, F::mxfp8, F::mxfp8_block32, F::fp8_block, F::q4_1, F::q5_1, F::q2_0,
                  F::iq1_s, F::iq1_m, F::iq2_xxs, F::iq2_xs, F::iq2_s, F::iq3_xxs, F::iq3_s}) {
        SEPPIA_TEST_CHECK(!kernels::head::pruned::supports_format(fmt, L::row_major));
    }

    for (F fmt : {F::q4_0, F::q5_0, F::q8_0, F::q3_k, F::q4_k, F::q5_k, F::q6_k, F::iq4_nl, F::iq4_xs}) {
        SEPPIA_TEST_CHECK(kernels::head::pruned::supports_format(fmt, L::s8tc_16x32));
    }
    for (F fmt : {F::bf16, F::fp8, F::int8, F::int4, F::q2_k, F::mxfp4, F::exl3, F::mxfp8,
                  F::mxfp8_block32, F::nvfp4, F::fp8_block, F::q4_1, F::q5_1, F::q2_0, F::iq1_s,
                  F::iq1_m, F::iq2_xxs, F::iq2_xs, F::iq2_s, F::iq3_xxs, F::iq3_s}) {
        SEPPIA_TEST_CHECK(!kernels::head::pruned::supports_format(fmt, L::s8tc_16x32));
    }

    auto check_head = [&](weights::Dense w, bool expect) {
        nn::LmHead head{};
        head.w = w;
        SEPPIA_TEST_EQ(head.supports_pruned(), expect);
        SEPPIA_TEST_EQ(kernels::head::pruned::supports_weights(w), expect);
    };

    for (int cols : {2048, 2304}) {
        for (F fmt : {F::bf16, F::q4_0, F::q5_0, F::q8_0, F::q4_k, F::q5_k, F::q6_k, F::iq4_nl,
                      F::iq4_xs, F::mxfp4}) {
            weights::Dense w{};
            w.data = &dummy_data;
            w.rows = 1024;
            w.cols = cols;
            w.format = fmt;
            check_head(w, true);
            w.scales = &dummy_scale;
            check_head(w, fmt == F::q8_0);
        }
        for (F fmt : {F::fp8, F::int8}) {
            weights::Dense w{};
            w.data = &dummy_data;
            w.rows = 1024;
            w.cols = cols;
            w.format = fmt;
            check_head(w, false);
            w.scales = &dummy_scale;
            check_head(w, true);
        }
        {
            weights::Dense w{};
            w.data = &dummy_data;
            w.scales = &dummy_scale;
            w.rows = 1024;
            w.cols = cols;
            w.format = F::int4;
            w.group_elems = 128;
            check_head(w, true);
            w.group_elems = 64;
            check_head(w, false);
            w.group_elems = 128;
            w.scales = nullptr;
            check_head(w, false);
        }
        for (F fmt : {F::q4_0, F::q5_0, F::q8_0, F::q4_k, F::q5_k, F::q6_k, F::iq4_nl, F::iq4_xs}) {
            weights::Dense w{};
            w.data = &dummy_data;
            w.rows = 1024;
            w.cols = cols;
            w.format = fmt;
            w.layout = L::s8tc_16x32;
            check_head(w, true);
            w.scales = &dummy_scale;
            check_head(w, false);
        }
    }

    weights::Dense bad{};
    bad.data = &dummy_data;
    bad.rows = 1024;
    bad.cols = 2048;
    bad.format = F::exl3;
    check_head(bad, false);
    bad.format = F::bf16;
    bad.row_map = &dummy_map;
    check_head(bad, false);
    bad.row_map = nullptr;
    for (int ok_cols : {512, 1536, 8192}) {
        bad.cols = ok_cols;
        check_head(bad, true);
    }
    for (int bad_cols : {256, 1664, 8448}) {
        bad.cols = bad_cols;
        check_head(bad, false);
    }
    bad.cols = 2048;
    bad.data = nullptr;
    check_head(bad, false);
}

void test_nn_quant_act_selection_measure_and_chunking() {
    alignas(16) std::byte d0[64]{};
    alignas(16) std::byte d1[64]{};
    alignas(16) float s0[4]{1.0f, 1.0f, 1.0f, 1.0f};

    gpu::Facts sm86{};
    sm86.cc_major = 8;
    sm86.cc_minor = 6;
    gpu::Facts sm89{};
    sm89.cc_major = 8;
    sm89.cc_minor = 9;
    sm89.has_fp8 = true;
    gpu::Facts sm120{};
    sm120.cc_major = 12;
    sm120.cc_minor = 0;
    sm120.has_fp8 = true;
    sm120.has_block_scaled_mma = true;
    const gpu::Paths paths{};

    auto make_w = [&](weights::DenseFormat fmt, int rows, int cols,
                      weights::DenseLayout layout = weights::DenseLayout::row_major,
                      const void* sc = nullptr, int grp = 0) {
        weights::Dense w{};
        w.data = d0;
        w.scales = sc;
        w.rows = rows;
        w.cols = cols;
        w.group_elems = grp;
        w.format = fmt;
        w.layout = layout;
        return w;
    };

    const nn::Tensor<const __nv_bfloat16> x128{nullptr, 128, 2048};
    const nn::Tensor<const __nv_bfloat16> x32{nullptr, 32, 2048};

    {
        nn::Ctx mc = nn::Ctx::measure();
        const auto w_a = make_w(weights::DenseFormat::q8_0, 2048, 2048,
                                weights::DenseLayout::row_major, s0);
        const auto w_b = make_w(weights::DenseFormat::q8_0, 1024, 2048,
                                weights::DenseLayout::row_major, s0);
        const nn::QuantAct single = nn::prepare_quant_act(mc, x128, {&w_a}, sm86, paths);
        SEPPIA_TEST_CHECK(!single.valid());
        const nn::QuantAct q8 = nn::prepare_quant_act(mc, x128, {&w_a, &w_b}, sm86, paths);
        SEPPIA_TEST_EQ(q8.kind, nn::QuantActKind::q8_tc);
        SEPPIA_TEST_EQ(q8.rows, 128);
        SEPPIA_TEST_EQ(q8.cols, 2048);
        const std::size_t after_prep = mc.scratch.offset;
        nn::Linear lin_a{.w = w_a, .facts = &sm86, .paths = &paths};
        nn::Linear lin_b{.w = w_b, .facts = &sm86, .paths = &paths};
        const auto ya = mc.alloc<__nv_bfloat16>(128, 2048);
        const auto yb = mc.alloc<__nv_bfloat16>(128, 1024);
        const std::size_t before_lin = mc.scratch.offset;
        lin_a.forward(mc, x128, ya, &q8);
        SEPPIA_TEST_EQ(mc.peak_bytes, before_lin);
        lin_b.forward(mc, x128, yb, &q8);
        SEPPIA_TEST_EQ(mc.peak_bytes, before_lin);
        SEPPIA_TEST_CHECK(after_prep > 0);
    }

    {
        nn::Ctx mc = nn::Ctx::measure();
        auto w_a = make_w(weights::DenseFormat::mxfp8, 2048, 2048, weights::DenseLayout::row_major,
                          d1, 0);
        w_a.swizzled_scales = d1;
        auto w_b = make_w(weights::DenseFormat::mxfp8, 2048, 2048, weights::DenseLayout::row_major,
                          d1, 0);
        w_b.swizzled_scales = d1;
        const nn::QuantAct qa = nn::prepare_quant_act(mc, x128, {&w_a, &w_b}, sm120, paths);
        const auto expected_mx = kernels::blas::supports_mxfp8_gemm() ? nn::QuantActKind::mxfp8
                                                                      : nn::QuantActKind::none;
        SEPPIA_TEST_EQ(qa.kind, expected_mx);
    }

    {
        nn::Ctx mc = nn::Ctx::measure();
        const auto w_a = make_w(weights::DenseFormat::fp8, 2048, 2048,
                                weights::DenseLayout::row_major, s0, 0);
        const auto w_b = make_w(weights::DenseFormat::fp8, 2048, 2048,
                                weights::DenseLayout::row_major, s0, 0);
        const nn::QuantAct qa = nn::prepare_quant_act(mc, x128, {&w_a, &w_b}, sm89, paths);
        SEPPIA_TEST_EQ(qa.kind, nn::QuantActKind::fp8);
    }

    {
        nn::Ctx mc = nn::Ctx::measure();
        const auto w_a = make_w(weights::DenseFormat::int8, 2048, 2048,
                                weights::DenseLayout::row_major, s0, 0);
        const auto w_b = make_w(weights::DenseFormat::int8, 2048, 2048,
                                weights::DenseLayout::row_major, s0, 0);
        SEPPIA_TEST_EQ(nn::preferred_quant_act_kind(w_a, 128, sm86, paths), nn::QuantActKind::int8);
        const nn::QuantAct qa = nn::prepare_quant_act(mc, x128, {&w_a, &w_b}, sm86, paths);
        SEPPIA_TEST_EQ(qa.kind, nn::QuantActKind::int8);
    }

    {
        nn::Ctx mc = nn::Ctx::measure();
        const auto w_a = make_w(weights::DenseFormat::q4_k, 2048, 2048,
                                weights::DenseLayout::s8tc_16x32);
        const auto w_b = make_w(weights::DenseFormat::q4_k, 1024, 2048,
                                weights::DenseLayout::s8tc_16x32);
        SEPPIA_TEST_EQ(nn::preferred_quant_act_kind(w_a, 32, sm86, paths),
                       nn::QuantActKind::q8_small);
        const nn::QuantAct qa = nn::prepare_quant_act(mc, x32, {&w_a, &w_b}, sm86, paths);
        SEPPIA_TEST_EQ(qa.kind, nn::QuantActKind::q8_small);
        SEPPIA_TEST_CHECK(qa.has_sum);
    }

    {
        nn::Ctx mc = nn::Ctx::measure();
        const nn::Tensor<const __nv_bfloat16> x192{nullptr, 192, 2048};
        const auto w_a = make_w(weights::DenseFormat::fp8, 2048, 2048,
                                weights::DenseLayout::row_major, s0, 0);
        const auto w_b = make_w(weights::DenseFormat::fp8, 2048, 2048,
                                weights::DenseLayout::row_major, s0, 0);
        const nn::QuantAct qa = nn::prepare_quant_act(mc, x192, {&w_a, &w_b}, sm89, paths);
        SEPPIA_TEST_EQ(qa.kind, nn::QuantActKind::fp8);
        nn::Linear lin{.w = w_a, .facts = &sm89, .paths = &paths, .chunk_rows = 64};
        const auto y = mc.alloc<__nv_bfloat16>(192, 2048);
        const std::size_t before = mc.scratch.offset;
        lin.forward(mc, x192, y, &qa);
        const std::size_t fp8_peak = mc.peak_bytes;
        SEPPIA_TEST_CHECK(fp8_peak >= before + std::size_t{192} * 2048 * 2);

        nn::QuantAct bad_shape = qa;
        bad_shape.rows = 128;
        SEPPIA_TEST_THROWS(lin.forward(mc, x192, y, &bad_shape), std::runtime_error);

        nn::QuantAct no_src = qa;
        no_src.source_valid = false;
        const auto w_bf16 = make_w(weights::DenseFormat::bf16, 2048, 2048);
        nn::Linear lin_bf16{.w = w_bf16, .facts = &sm89, .paths = &paths};
        SEPPIA_TEST_THROWS(lin_bf16.forward(mc, x192, y, &no_src), std::runtime_error);
    }
}

}

int main() {
    return seppia::test::run("nn_ctx", [] {
        test_tensor_views_and_slices();
        test_coded_tensor();
        test_ctx_measure_and_scope_peak();
        test_ctx_over_pointers_and_lifo();
        test_tap_and_measuring_ops();
        test_measure_linear_and_mlp();
        test_measure_embedding_attn_moe_head();
        test_pruned_unembed_eligibility();
        test_nn_quant_act_selection_measure_and_chunking();
    });
}
