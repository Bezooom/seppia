#include "core/checkpoint.h"
#include "models/common/exl3_helpers.h"
#include "models/common/footprint_helpers.h"
#include "models/common/registry.h"
#include "seppia/memory_plan.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

using namespace seppia;

void test_exl3_bits_and_trellis_bytes() {
    for (int b : {2, 3, 4, 6, 8}) {
        SEPPIA_TEST_CHECK(model::is_supported_exl3_bits(b));
    }
    for (int b : {-1, 0, 1, 5, 7, 9, 16}) {
        SEPPIA_TEST_CHECK(!model::is_supported_exl3_bits(b));
    }
    for (int b : {2, 3, 4}) {
        SEPPIA_TEST_CHECK(model::is_supported_exl3_moe_bits(b));
    }
    for (int b : {0, 1, 5, 6, 7, 8}) {
        SEPPIA_TEST_CHECK(!model::is_supported_exl3_moe_bits(b));
    }

    SEPPIA_TEST_EQ(model::exl3_trellis_bytes(128, 256, 4),
                   static_cast<std::size_t>(16u * 8u * 64u * sizeof(std::int16_t)));
    SEPPIA_TEST_EQ(model::exl3_trellis_bytes(256, 512, 2),
                   static_cast<std::size_t>(32u * 16u * 32u * sizeof(std::int16_t)));
    SEPPIA_TEST_EQ(model::exl3_trellis_bytes(256, 512, 3),
                   static_cast<std::size_t>(32u * 16u * 48u * sizeof(std::int16_t)));
    SEPPIA_TEST_EQ(model::exl3_trellis_bytes(256, 512, 6),
                   static_cast<std::size_t>(32u * 16u * 96u * sizeof(std::int16_t)));
    SEPPIA_TEST_EQ(model::exl3_trellis_bytes(256, 512, 8),
                   static_cast<std::size_t>(32u * 16u * 128u * sizeof(std::int16_t)));

    SEPPIA_TEST_EQ(model::exl3_trellis_bytes(0, 128, 4), std::size_t{0});
    SEPPIA_TEST_EQ(model::exl3_trellis_bytes(128, 120, 4), std::size_t{0});
    SEPPIA_TEST_EQ(model::exl3_trellis_bytes(128, 128, 5), std::size_t{0});
}

void test_parse_exl3_trellis_bits_and_vec() {
    for (int b : {2, 3, 4, 6, 8}) {
        checkpoint::TensorInfo ti{};
        ti.storage = weights::Storage::i16;
        ti.shape = {32, 16, static_cast<std::int64_t>(b * 16)};
        ti.bytes = model::exl3_trellis_bytes(256, 512, b);
        SEPPIA_TEST_EQ(model::parse_exl3_trellis_bits(ti, 256, 512, "unit"), b);
    }

    {
        checkpoint::TensorInfo bad_dtype{};
        bad_dtype.storage = weights::Storage::f16;
        bad_dtype.shape = {32, 16, 64};
        bool threw = false;
        try {
            (void)model::parse_exl3_trellis_bits(bad_dtype, 256, 512, "bad_dtype");
        } catch (const std::exception&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    }

    {
        checkpoint::TensorInfo bad_bits{};
        bad_bits.storage = weights::Storage::i16;
        bad_bits.shape = {32, 16, 5 * 16};
        bool threw = false;
        try {
            (void)model::parse_exl3_trellis_bits(bad_bits, 256, 512, "bad_bits");
        } catch (const std::exception&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    }

    {
        checkpoint::TensorInfo bad_shape{};
        bad_shape.storage = weights::Storage::i16;
        bad_shape.shape = {16, 16, 64};
        bool threw = false;
        try {
            (void)model::parse_exl3_trellis_bits(bad_shape, 256, 512, "bad_shape");
        } catch (const std::exception&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    }

    {
        checkpoint::TensorInfo vec{};
        vec.storage = weights::Storage::f16;
        vec.shape = {512};
        vec.bytes = 512u * sizeof(std::uint16_t);
        model::check_exl3_vec(vec, 512, "ok_vec");
    }

    {
        checkpoint::TensorInfo bad_vec{};
        bad_vec.storage = weights::Storage::bf16;
        bad_vec.shape = {512};
        bool threw = false;
        try {
            model::check_exl3_vec(bad_vec, 512, "bad_vec");
        } catch (const std::exception&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    }
}

void test_memory_plan_pruned_unembed_and_embed_residency() {
    SEPPIA_TEST_CHECK(!models::embed_needs_host_stage(models::EmbedResidency::vram));
    SEPPIA_TEST_CHECK(!models::embed_needs_host_stage(models::EmbedResidency::mapped_host));
    SEPPIA_TEST_CHECK(models::embed_needs_host_stage(models::EmbedResidency::pinned_host));

    const std::size_t est_q8 = models::estimate_pruned_unembed_bytes(
        131072, 2560, weights::Storage::q8_0, weights::DenseFormat::q8_0, true);
    SEPPIA_TEST_CHECK(est_q8 > 0);
    SEPPIA_TEST_EQ(models::estimate_pruned_unembed_bytes(
                       131072, 2560, weights::Storage::q8_0, weights::DenseFormat::q8_0, false),
                   std::size_t{0});
    SEPPIA_TEST_EQ(models::estimate_pruned_unembed_bytes(
                       131072, 2560, weights::Storage::i16, weights::DenseFormat::exl3, true),
                   std::size_t{0});

    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    gpu::DeviceSnapshot dev{};
    dev.device_id = 0;
    dev.total_vram_bytes = 24 * k_gib;
    dev.cuda_free_bytes = 22 * k_gib;
    dev.facts.cc_major = 8;
    dev.facts.cc_minor = 9;
    dev.facts.sms = 128;
    dev.facts.vram_bytes = 24 * k_gib;

    gpu::HostSnapshot host{};
    host.mem.total_bytes = 64 * k_gib;
    host.mem.available_bytes = 48 * k_gib;
    host.mem.commit_available_bytes = 48 * k_gib;
    host.pin_limit_bytes = 32 * k_gib;
    host.pin_headroom_bytes = k_gib;
    host.page_bytes = 4096;

    gpu::ModelFootprint fp_base{};
    fp_base.static_dense_bytes = 2 * k_gib;
    fp_base.embed_bytes = 256 * k_mib;
    fp_base.lm_head_bytes = 256 * k_mib;
    fp_base.decode_scratch_bytes = 64 * k_mib;
    fp_base.prefill_peak_bytes = 128 * k_mib;
    fp_base.graph_overhead_bytes = 32 * k_mib;
    fp_base.default_kv_format = kv::Format::k8v4;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp_base.kv_fallback[i] = kv::Format::k8v4;
    }
    models::fill_gqa_kv_footprints(ModelConfig::inkling2_mini(), fp_base);

    gpu::ModelFootprint fp_pruned = fp_base;
    fp_pruned.pruned_unembed_bytes = 512 * k_mib;

    gpu::PlanRequest req{};
    const std::span<const gpu::DeviceSnapshot> devs(&dev, 1);
    const auto plan_base = gpu::plan_memory(devs, host, fp_base, req);
    const auto plan_pruned = gpu::plan_memory(devs, host, fp_pruned, req);
    SEPPIA_TEST_CHECK(plan_base.is_feasible && plan_pruned.is_feasible);
    SEPPIA_TEST_CHECK(plan_pruned.cards[0].static_weights_bytes >
                      plan_base.cards[0].static_weights_bytes);
    SEPPIA_TEST_EQ(plan_pruned.cards[0].static_weights_bytes -
                       plan_base.cards[0].static_weights_bytes,
                   fp_pruned.pruned_unembed_bytes);
}

}  // namespace

int main() {
    return seppia::test::run("models_exl3_helpers", [] {
        test_exl3_bits_and_trellis_bytes();
        test_parse_exl3_trellis_bits_and_vec();
        test_memory_plan_pruned_unembed_and_embed_residency();
    });
}
