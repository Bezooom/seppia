#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/common/expert_tier.h"
#include "models/common/graph.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
using namespace seppia::models;

uint8_t expert_byte(int layer, int expert, std::size_t off) noexcept {
    return static_cast<uint8_t>(((layer + 1) * 53 + expert * 31 + static_cast<int>(off % 241)) &
                                0xFF);
}

void write_nvme_backing(const std::filesystem::path& path, int num_layers, int experts,
                        std::size_t stride_bytes, std::size_t offset_bytes) {
    const std::size_t payload_bytes =
        offset_bytes + static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(experts) *
                           stride_bytes;
    const std::size_t padded_bytes = ((payload_bytes + 4095u) / 4096u) * 4096u;
    std::vector<uint8_t> buf(padded_bytes, 0xCC);
    for (int l = 0; l < num_layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            const std::size_t base =
                offset_bytes +
                (static_cast<std::size_t>(l) * static_cast<std::size_t>(experts) +
                 static_cast<std::size_t>(e)) *
                    stride_bytes;
            for (std::size_t b = 0; b < stride_bytes; ++b) {
                buf[base + b] = expert_byte(l, e, b);
            }
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    SEPPIA_TEST_CHECK(out.good());
}

void run_expert_tier_lifecycle(GpuContext& ctx, bool fast) {
    const int num_layers = 2;
    const int experts = 16;
    const std::size_t stride_bytes = fast ? 4096u : 16384u;
    constexpr std::size_t k_unaligned_slice_off = 32;

    test::TempDir tmp("seppia_l0_expert_tier");
    const std::filesystem::path nvme_path = tmp.child("experts.bin");
    write_nvme_backing(nvme_path, num_layers, experts, stride_bytes, k_unaligned_slice_off);
    const os::MappedFile mf(nvme_path);

    {
        perf::state().reset();
        int graph_clears = 0;

        std::vector<ExpertLayerDesc> nvme_descs(static_cast<std::size_t>(num_layers));
        for (int l = 0; l < num_layers; ++l) {
            auto& d = nvme_descs[static_cast<std::size_t>(l)];
            d.layer = l;
            d.experts = experts;
            d.fetch_scratch_slots = 4;
            d.lru_slots = 4;
            d.ram_slots = 4;
            d.nvme_slots = 8;
            d.plane_count = 1;
            d.planes[0].stride_bytes = stride_bytes;
            d.planes[0].nvme_file = &mf;
            d.planes[0].nvme_offset_bytes =
                k_unaligned_slice_off +
                static_cast<std::size_t>(l) * static_cast<std::size_t>(experts) * stride_bytes;
        }

        ExpertTier tier;
        tier.init(0, nvme_descs, std::size_t{4} << 20, 0x12345678ULL, ctx.stream.get(),
                  [&] { ++graph_clears; });
        SEPPIA_TEST_CHECK(!tier.supports_in_graph_fill());
        SEPPIA_TEST_EQ(test::perf_engine_note_count("decode_graph_off_offload_tier"),
                       std::size_t{1});

        for (int l = 0; l < num_layers; ++l) {
            for (int e : {0, 7, 15}) {
                const int phys_slot = 0;
                tier.fetch_nvme_expert_to_slot(static_cast<std::size_t>(l), 0, e, phys_slot,
                                               ctx.stream.get());
                ctx.sync();
                const auto& tbl = tier.table(static_cast<std::size_t>(l));
                std::vector<uint8_t> got(stride_bytes, 0);
                CUDA_CHECK(cudaMemcpy(got.data(), tbl.planes[0].dst + phys_slot * stride_bytes,
                                      stride_bytes, cudaMemcpyDeviceToHost));
                for (std::size_t b = 0; b < stride_bytes; ++b) {
                    SEPPIA_TEST_EQ(got[b], expert_byte(l, e, b));
                }
            }
        }

        const ExpertSwapJob job{.layer = 0, .plane = 0, .promote_expert = 11,
                                .demote_expert = 0, .dst_slot = 4};
        SEPPIA_TEST_CHECK(tier.begin_async_swap(job, ctx.stream.get()));
        SEPPIA_TEST_CHECK(tier.policy().swap_state() == SwapState::usage_in_flight);
        SEPPIA_TEST_CHECK(tier.step_async_swap(ctx.stream.get()) == SwapState::demote_copy);
        SEPPIA_TEST_CHECK(tier.step_async_swap(ctx.stream.get()) == SwapState::promote_copy);
        SEPPIA_TEST_CHECK(tier.step_async_swap(ctx.stream.get()) == SwapState::finalize);
        SEPPIA_TEST_CHECK(tier.step_async_swap(ctx.stream.get()) == SwapState::idle);
        ctx.sync();

        {
            const auto& tbl = tier.table(0);
            std::vector<uint8_t> got(stride_bytes, 0);
            CUDA_CHECK(cudaMemcpy(got.data(), tbl.planes[0].dst + 4 * stride_bytes, stride_bytes,
                                  cudaMemcpyDeviceToHost));
            for (std::size_t b = 0; b < stride_bytes; ++b) {
                SEPPIA_TEST_EQ(got[b], expert_byte(0, 11, b));
            }
        }

        for (int interrupt_step : {0, 1, 2}) {
            SEPPIA_TEST_CHECK(tier.begin_async_swap(job, ctx.stream.get()));
            for (int s = 0; s < interrupt_step; ++s) {
                (void)tier.step_async_swap(ctx.stream.get());
            }
            LentVmmBatch lent = tier.release_vmm_chunks(std::size_t{16} << 20, ctx.stream.get());
            SEPPIA_TEST_CHECK(tier.policy().swap_state() == SwapState::idle);
            tier.reclaim_vmm_chunks(std::move(lent), ctx.stream.get());
        }

        {
            LentVmmBatch lent_zero = tier.release_vmm_chunks(0, ctx.stream.get());
            SEPPIA_TEST_EQ(lent_zero.total_bytes, std::size_t{0});
            const int clears_before = graph_clears;
            LentVmmBatch lent_huge =
                tier.release_vmm_chunks(std::size_t{1} << 30, ctx.stream.get());
            tier.reclaim_vmm_chunks(std::move(lent_huge), ctx.stream.get());
            SEPPIA_TEST_CHECK(graph_clears >= clears_before);
            SEPPIA_TEST_CHECK(tier.set_cache_slots(0, ctx.stream.get()));
            SEPPIA_TEST_EQ(tier.live_slots(0), 0);
            SEPPIA_TEST_CHECK(tier.set_cache_slots(4, ctx.stream.get()));
            SEPPIA_TEST_EQ(tier.live_slots(0), 4);
        }

        {
            bool threw = false;
            LentVmmBatch vis_borrow =
                tier.release_vmm_chunks(std::size_t{4} << 20, ctx.stream.get());
            try {
                throw std::runtime_error("simulated vision encode failure");
            } catch (const std::runtime_error&) {
                threw = true;
                tier.reclaim_vmm_chunks(std::move(vis_borrow), ctx.stream.get());
            }
            SEPPIA_TEST_CHECK(threw);
        }

        SEPPIA_TEST_CHECK(tier.begin_async_swap(job, ctx.stream.get()));
        (void)tier.step_async_swap(ctx.stream.get());
    }

    {
        std::vector<uint8_t> host_mem(static_cast<std::size_t>(experts) * stride_bytes);
        for (int e = 0; e < experts; ++e) {
            for (std::size_t b = 0; b < stride_bytes; ++b) {
                host_mem[static_cast<std::size_t>(e) * stride_bytes + b] = expert_byte(0, e, b);
            }
        }
        std::vector<ExpertLayerDesc> uva_descs(1);
        uva_descs[0].layer = 0;
        uva_descs[0].experts = experts;
        uva_descs[0].fetch_scratch_slots = 4;
        uva_descs[0].lru_slots = 4;
        uva_descs[0].ram_slots = 12;
        uva_descs[0].nvme_slots = 0;
        uva_descs[0].plane_count = 1;
        uva_descs[0].planes[0].stride_bytes = stride_bytes;
        uva_descs[0].planes[0].host_src = reinterpret_cast<const std::byte*>(host_mem.data());

        ExpertTier uva_tier;
        uva_tier.init(0, uva_descs, std::size_t{4} << 20, 0x9999ULL, ctx.stream.get());
        SEPPIA_TEST_CHECK(uva_tier.supports_in_graph_fill());

        model::GraphCache<int, std::monostate, 2> gcache;
        DeviceArray<int32_t> d_idx(std::vector<int32_t>{1, 5, 9, 13});
        DeviceArray<int32_t> d_out(4);
        auto run_wave = [&] {
            kernels::moe::cache::remap(uva_tier.table(0), d_idx.get(), 4, d_out.get(),
                                       ctx.stream.get());
            kernels::moe::cache::fill(uva_tier.table(0), ctx.facts.sms, ctx.stream.get());
        };
        const auto r1 = model::capture_or_replay(gcache, 1, ctx.stream.get(), run_wave);
        ctx.sync();
        SEPPIA_TEST_CHECK(r1.status == model::GraphReplay::captured);
        gcache.clear();

        const ExpertSwapJob uva_job{.layer = 0, .plane = 0, .promote_expert = 14,
                                    .demote_expert = 0, .dst_slot = 5};
        SEPPIA_TEST_CHECK(uva_tier.begin_async_swap(uva_job, ctx.stream.get()));
        SEPPIA_TEST_CHECK(uva_tier.step_async_swap(ctx.stream.get()) == SwapState::demote_copy);
        SEPPIA_TEST_CHECK(uva_tier.step_async_swap(ctx.stream.get()) == SwapState::promote_copy);
        SEPPIA_TEST_CHECK(uva_tier.step_async_swap(ctx.stream.get()) == SwapState::finalize);
        SEPPIA_TEST_CHECK(uva_tier.step_async_swap(ctx.stream.get()) == SwapState::idle);
        ctx.sync();
        std::vector<uint8_t> uva_got(stride_bytes, 0);
        CUDA_CHECK(cudaMemcpy(uva_got.data(), uva_tier.table(0).planes[0].dst + 5 * stride_bytes,
                              stride_bytes, cudaMemcpyDeviceToHost));
        for (std::size_t b = 0; b < stride_bytes; ++b) {
            SEPPIA_TEST_EQ(uva_got[b], expert_byte(0, 14, b));
        }
    }

    {
        std::vector<ExpertLayerDesc> unbacked_descs(1);
        unbacked_descs[0].layer = 0;
        unbacked_descs[0].experts = experts;
        unbacked_descs[0].fetch_scratch_slots = 4;
        unbacked_descs[0].lru_slots = 4;
        unbacked_descs[0].plane_count = 1;
        unbacked_descs[0].planes[0].stride_bytes = stride_bytes;

        ExpertTier unbacked_tier;
        unbacked_tier.init(0, unbacked_descs, 0, 0x3333ULL, ctx.stream.get());
        const ExpertSwapJob bad_job{.layer = 0, .plane = 0, .promote_expert = 11,
                                    .demote_expert = 0, .dst_slot = 4};
        SEPPIA_TEST_CHECK(unbacked_tier.begin_async_swap(bad_job, ctx.stream.get()));
        SEPPIA_TEST_CHECK(unbacked_tier.step_async_swap(ctx.stream.get()) == SwapState::demote_copy);
        SEPPIA_TEST_THROWS((void)unbacked_tier.step_async_swap(ctx.stream.get()),
                           std::runtime_error);
        SEPPIA_TEST_CHECK(unbacked_tier.policy().swap_state() == SwapState::idle);
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count >= 2) {
        std::vector<uint8_t> peer_src(static_cast<std::size_t>(experts) * stride_bytes);
        for (int e = 0; e < experts; ++e) {
            for (std::size_t b = 0; b < stride_bytes; ++b) {
                peer_src[static_cast<std::size_t>(e) * stride_bytes + b] = expert_byte(1, e, b);
            }
        }
        int can_p2p = 0;
        (void)cudaDeviceCanAccessPeer(&can_p2p, 0, 1);
        std::vector<ExpertLayerDesc> peer_descs(1);
        peer_descs[0].layer = 1;
        peer_descs[0].experts = experts;
        peer_descs[0].fetch_scratch_slots = 4;
        peer_descs[0].lru_slots = 0;
        peer_descs[0].peer_device_id = 1;
        peer_descs[0].peer_vram_slots = experts;
        peer_descs[0].supports_p2p = (can_p2p != 0);
        peer_descs[0].plane_count = 1;
        peer_descs[0].planes[0].stride_bytes = stride_bytes;
        peer_descs[0].planes[0].host_src = reinterpret_cast<const std::byte*>(peer_src.data());

        ExpertTier peer_tier;
        peer_tier.init(0, peer_descs, 0, 0x2222ULL, ctx.stream.get());
        peer_tier.fetch_peer_expert_to_slot(0, 0, 12, 0, ctx.stream.get());
        ctx.sync();
        std::vector<uint8_t> got(stride_bytes, 0);
        CUDA_CHECK(cudaMemcpy(got.data(), peer_tier.table(0).planes[0].dst, stride_bytes,
                              cudaMemcpyDeviceToHost));
        for (std::size_t b = 0; b < stride_bytes; ++b) {
            SEPPIA_TEST_EQ(got[b], expert_byte(1, 12, b));
        }
    }

    ctx.sync();
}

void run_coalesced_split_nvme_and_lru(GpuContext& ctx, bool fast) {
    const int experts = 16;
    const std::size_t half_stride = fast ? 2048u : 4096u;
    const std::size_t full_stride = half_stride * 2u;
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "seppia_expert_tier_split_nvme";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    const std::filesystem::path gate_path = dir / "gate.bin";
    const std::filesystem::path up_path = dir / "up.bin";
    write_nvme_backing(gate_path, 1, experts, half_stride, 4096u);
    write_nvme_backing(up_path, 1, experts, half_stride, 4096u);
    const os::MappedFile gate_file(gate_path);
    const os::MappedFile up_file(up_path);

    std::vector<ExpertLayerDesc> descs(1);
    descs[0].layer = 0;
    descs[0].experts = experts;
    descs[0].fetch_scratch_slots = 4;
    descs[0].lru_slots = 4;
    descs[0].ram_slots = 4;
    descs[0].nvme_slots = experts - 8;
    descs[0].plane_count = 1;
    descs[0].planes[0].stride_bytes = full_stride;
    descs[0].planes[0].nvme_file = &gate_file;
    descs[0].planes[0].nvme_offset_bytes = 4096u;
    descs[0].planes[0].nvme_file_hi = &up_file;
    descs[0].planes[0].nvme_offset_hi_bytes = 4096u;

    ExpertTier tier;
    tier.init(0, descs, std::size_t{4} * full_stride, 0x3333ULL, ctx.stream.get());
    SEPPIA_TEST_CHECK(!tier.supports_in_graph_fill());

    const std::array<int32_t, 4> ram_seed = {0, 1, 2, 3};
    tier.seed_ram_from_nvme(0, ram_seed);

    const std::array<int32_t, 4> lru_seed = {10, 11, 2, 3};
    tier.seed_lru_experts(0, lru_seed, ctx.stream.get());

    const std::array<int32_t, 6> req = {11, 14, 1, 15, 10, 7};
    std::array<int32_t, 6> slots{};
    tier.resolve_and_fetch_nvme(0, req, slots, ctx.stream.get());
    ctx.sync();

    std::vector<uint8_t> got(full_stride, 0u);
    const auto* base = static_cast<const std::byte*>(tier.plane_gpu_base(0, 0));
    SEPPIA_TEST_CHECK(base != nullptr);
    for (std::size_t i = 0; i < req.size(); ++i) {
        SEPPIA_TEST_CHECK(slots[i] >= 0 && slots[i] < 8);
        CUDA_CHECK(cudaMemcpy(got.data(), base + static_cast<std::size_t>(slots[i]) * full_stride,
                              full_stride, cudaMemcpyDeviceToHost));
        for (std::size_t b = 0; b < half_stride; ++b) {
            SEPPIA_TEST_EQ(got[b], expert_byte(0, req[i], b));
            SEPPIA_TEST_EQ(got[half_stride + b], expert_byte(0, req[i], b));
        }
    }

    tier.release();
    std::filesystem::remove_all(dir, ec);
}

void test_expert_tier_lifecycle(bool fast) {
    GpuContext ctx;
    run_expert_tier_lifecycle(ctx, fast);
    run_coalesced_split_nvme_and_lru(ctx, fast);
    VramScope vram;
    run_expert_tier_lifecycle(ctx, fast);
    run_coalesced_split_nvme_and_lru(ctx, fast);
    vram.check_clean("models_expert_tier");
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("models_expert_tier", [fast] { test_expert_tier_lifecycle(fast); });
}
