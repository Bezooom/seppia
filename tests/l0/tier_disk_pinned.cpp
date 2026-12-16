#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/perf.h"
#include "core/stream.h"
#include "l0_common.h"
#include "seppia/tier.h"
#include "tier/disk.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::byte> make_pattern(std::size_t bytes, uint8_t seed) {
    std::vector<std::byte> out(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        out[i] = static_cast<std::byte>((i * 31u + seed) & 0xFFu);
    }
    return out;
}

}  // namespace

int main() {
    if (seppia::test::l0::skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("tier_disk_pinned", [] {
        namespace fs = std::filesystem;
        using namespace seppia;

        test::TempDir tmp("seppia_test_tier_disk_pinned");
        const fs::path& dir = tmp.path();

        tier::Fingerprint fp{};
        fp.model_hash = 0xCAFEBABE12345678ULL;
        fp.policy_hash = 0x11223344ULL;

        cuda::OwnedStream stream = cuda::OwnedStream::create();

        constexpr std::size_t k_contig_bytes = 65536;
        constexpr std::size_t k_rows = 32;
        constexpr std::size_t k_row_bytes = 512;
        constexpr std::size_t k_stride_bytes = 768;
        constexpr std::size_t k_strided_alloc_bytes = k_rows * k_stride_bytes;
        constexpr std::size_t k_total_bytes = k_contig_bytes + k_rows * k_row_bytes;

        const auto src_contig = make_pattern(k_contig_bytes, 7);
        const auto src_strided = make_pattern(k_strided_alloc_bytes, 19);

        cuda::DeviceBuffer dev_src_c(k_contig_bytes);
        cuda::DeviceBuffer dev_src_s(k_strided_alloc_bytes);
        cuda::DeviceBuffer dev_dst_c(k_contig_bytes);
        cuda::DeviceBuffer dev_dst_s(k_strided_alloc_bytes);

        CUDA_CHECK(cudaMemcpyAsync(dev_src_c.data(), src_contig.data(), k_contig_bytes,
                                   cudaMemcpyHostToDevice, stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(dev_src_s.data(), src_strided.data(), k_strided_alloc_bytes,
                                   cudaMemcpyHostToDevice, stream.get()));
        cuda::sync_setup(stream.get());

        const std::vector<ConstDeviceSpan> src_spans = {
            ConstDeviceSpan{dev_src_c.data(), k_contig_bytes, k_contig_bytes, 1},
            ConstDeviceSpan{dev_src_s.data(), k_row_bytes, k_stride_bytes, k_rows},
        };
        const std::vector<DeviceSpan> dst_spans = {
            DeviceSpan{dev_dst_c.data(), k_contig_bytes, k_contig_bytes, 1},
            DeviceSpan{dev_dst_s.data(), k_row_bytes, k_stride_bytes, k_rows},
        };

        auto verify_dst = [&]() {
            cuda::sync_download(stream.get());
            std::vector<std::byte> got_c(k_contig_bytes);
            std::vector<std::byte> got_s(k_strided_alloc_bytes);
            CUDA_CHECK(cudaMemcpy(got_c.data(), dev_dst_c.data(), k_contig_bytes,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_s.data(), dev_dst_s.data(), k_strided_alloc_bytes,
                                  cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(got_c == src_contig);
            for (std::size_t r = 0; r < k_rows; ++r) {
                for (std::size_t c = 0; c < k_row_bytes; ++c) {
                    const std::size_t idx = r * k_stride_bytes + c;
                    SEPPIA_TEST_CHECK(got_s[idx] == src_strided[idx]);
                }
            }
        };

        {
            tier::Settings disk_only{};
            disk_only.host_mode = tier::HostMode::disabled;
            disk_only.disk_dir = dir;
            disk_only.disk_budget_bytes = std::size_t{64} << 20;

            auto store = tier::make(disk_only, fp, k_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);

            perf::state().reset();
            tier::Entry warmed{{10, 20, 30, 40, 50}, {1, 2}, {3, 4}, true};
            const auto id = store->park(std::move(warmed), src_spans, stream.get());
            SEPPIA_TEST_CHECK(id.has_value());
            SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_d2h"), std::size_t{0});

            dev_dst_c.zero_async(stream.get());
            dev_dst_s.zero_async(stream.get());
            SEPPIA_TEST_CHECK(store->restore(*id, dst_spans, stream.get()));
            SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{0});
            verify_dst();
        }

        {
            tier::Settings host_and_disk{};
            host_and_disk.host_mode = tier::HostMode::fixed_bytes;
            host_and_disk.host_budget_bytes = std::size_t{4} << 20;
            host_and_disk.disk_dir = dir;
            host_and_disk.disk_budget_bytes = std::size_t{64} << 20;

            auto store = tier::make(host_and_disk, fp, k_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);

            const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60};
            const auto first = store->find_prefix(prompt, 4);
            SEPPIA_TEST_CHECK(first.has_value());
            SEPPIA_TEST_CHECK(first->resident == tier::Location::disk);
            SEPPIA_TEST_CHECK(store->stats().host.has_value());
            SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);

            perf::state().reset();
            dev_dst_c.zero_async(stream.get());
            dev_dst_s.zero_async(stream.get());
            SEPPIA_TEST_CHECK(store->restore(first->id, dst_spans, stream.get()));
            SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{0});
            SEPPIA_TEST_EQ(store->stats().host->slots_used, 1);
            verify_dst();

            const auto second = store->find_prefix(prompt, 4);
            SEPPIA_TEST_CHECK(second.has_value());
            SEPPIA_TEST_CHECK(second->resident == tier::Location::host_ram);

            dev_dst_c.zero_async(stream.get());
            dev_dst_s.zero_async(stream.get());
            SEPPIA_TEST_CHECK(store->restore(second->id, dst_spans, stream.get()));
            SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{0});
            verify_dst();
        }

        {
            tier::Settings tiny_host{};
            tiny_host.host_mode = tier::HostMode::fixed_bytes;
            tiny_host.host_budget_bytes = 4096;
            tiny_host.disk_dir = dir;
            tiny_host.disk_budget_bytes = std::size_t{64} << 20;

            auto store = tier::make(tiny_host, fp, k_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);

            const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60};
            const auto match = store->find_prefix(prompt, 4);
            SEPPIA_TEST_CHECK(match.has_value());
            SEPPIA_TEST_CHECK(match->resident == tier::Location::disk);

            perf::state().reset();
            dev_dst_c.zero_async(stream.get());
            dev_dst_s.zero_async(stream.get());
            SEPPIA_TEST_CHECK(store->restore(match->id, dst_spans, stream.get()));
            SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{0});
            SEPPIA_TEST_EQ(store->stats().host->slots_used, 0);
            verify_dst();
        }

        {
            constexpr std::size_t k_big_contig_bytes = std::size_t{8} << 20;
            constexpr std::size_t k_big_rows = 256;
            constexpr std::size_t k_big_row_bytes = 8192;
            constexpr std::size_t k_big_stride_bytes = 12288;
            constexpr std::size_t k_big_strided_alloc_bytes = k_big_rows * k_big_stride_bytes;
            constexpr std::size_t k_big_total_bytes =
                k_big_contig_bytes + k_big_rows * k_big_row_bytes;

            const auto big_c = make_pattern(k_big_contig_bytes, 41);
            const auto big_s = make_pattern(k_big_strided_alloc_bytes, 73);
            cuda::DeviceBuffer d_src_c(k_big_contig_bytes);
            cuda::DeviceBuffer d_src_s(k_big_strided_alloc_bytes);
            cuda::DeviceBuffer d_dst_c(k_big_contig_bytes);
            cuda::DeviceBuffer d_dst_s(k_big_strided_alloc_bytes);
            CUDA_CHECK(cudaMemcpyAsync(d_src_c.data(), big_c.data(), k_big_contig_bytes,
                                       cudaMemcpyHostToDevice, stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_src_s.data(), big_s.data(), k_big_strided_alloc_bytes,
                                       cudaMemcpyHostToDevice, stream.get()));
            cuda::sync_setup(stream.get());

            const std::vector<ConstDeviceSpan> big_src = {
                ConstDeviceSpan{d_src_c.data(), k_big_contig_bytes, k_big_contig_bytes, 1},
                ConstDeviceSpan{d_src_s.data(), k_big_row_bytes, k_big_stride_bytes, k_big_rows},
            };
            const std::vector<DeviceSpan> big_dst = {
                DeviceSpan{d_dst_c.data(), k_big_contig_bytes, k_big_contig_bytes, 1},
                DeviceSpan{d_dst_s.data(), k_big_row_bytes, k_big_stride_bytes, k_big_rows},
            };

            const fs::path staged_dir = dir / "staged";
            tier::Settings staged_cfg{};
            staged_cfg.host_mode = tier::HostMode::disabled;
            staged_cfg.disk_dir = staged_dir;
            staged_cfg.disk_budget_bytes = std::size_t{64} << 20;

            auto store = tier::make(staged_cfg, fp, k_big_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);

            std::optional<uint64_t> id;
            {
                test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "6");
                perf::state().reset();
                id = store->park(tier::Entry{{99, 100, 101, 102}, {}, {}, false}, big_src,
                                 stream.get());
                SEPPIA_TEST_CHECK(id.has_value());
                SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_d2h"), std::size_t{0});

                d_dst_c.zero_async(stream.get());
                d_dst_s.zero_async(stream.get());
                SEPPIA_TEST_CHECK(store->restore(*id, big_dst, stream.get()));
                SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{0});
                cuda::sync_download(stream.get());
            }

            std::vector<std::byte> got_c(k_big_contig_bytes);
            std::vector<std::byte> got_s(k_big_strided_alloc_bytes);
            CUDA_CHECK(
                cudaMemcpy(got_c.data(), d_dst_c.data(), k_big_contig_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_s.data(), d_dst_s.data(), k_big_strided_alloc_bytes,
                                  cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(got_c == big_c);
            for (std::size_t r = 0; r < k_big_rows; ++r) {
                for (std::size_t c = 0; c < k_big_row_bytes; ++c) {
                    const std::size_t idx = r * k_big_stride_bytes + c;
                    SEPPIA_TEST_CHECK(got_s[idx] == big_s[idx]);
                }
            }

            {
                test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "1");
                perf::state().reset();
                d_dst_c.zero_async(stream.get());
                d_dst_s.zero_async(stream.get());
                SEPPIA_TEST_CHECK(store->restore(*id, big_dst, stream.get()));
                SEPPIA_TEST_EQ(test::perf_note_count("tier_disk_pageable_h2d"), std::size_t{1});
            }
        }

        {
            test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
            tier::Settings fixed_cfg{};
            fixed_cfg.host_mode = tier::HostMode::fixed_bytes;
            fixed_cfg.host_budget_bytes = std::size_t{4} << 20;
            bool threw_with_reason = false;
            try {
                (void)tier::make(fixed_cfg, fp, std::size_t{1} << 20);
            } catch (const std::runtime_error& e) {
                const std::string msg = e.what();
                threw_with_reason = msg.find("exceeds host pin limit") != std::string::npos;
            }
            SEPPIA_TEST_CHECK(threw_with_reason);
        }

        {
            test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "8");
            test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "4");
            perf::state().reset();
            tier::Settings auto_cfg{};
            auto_cfg.host_mode = tier::HostMode::auto_size;
            auto_cfg.planned_host_budget_bytes = std::size_t{4} << 20;
            auto store = tier::make(auto_cfg, fp, std::size_t{1} << 20);
            SEPPIA_TEST_CHECK(store == nullptr);
            SEPPIA_TEST_EQ(test::perf_engine_note_count("tier_host_disabled"), std::size_t{1});
            SEPPIA_TEST_CHECK(
                test::perf_engine_note_reason("tier_host_disabled").find("exceeds available host RAM") !=
                std::string::npos);
        }

        {
            perf::state().reset();
            tier::Settings zero_cfg{};
            zero_cfg.host_mode = tier::HostMode::auto_size;
            zero_cfg.planned_host_budget_bytes = 0;
            zero_cfg.disk_dir = dir;
            zero_cfg.disk_budget_bytes = std::size_t{64} << 20;
            auto store = tier::make(zero_cfg, fp, k_total_bytes);
            SEPPIA_TEST_CHECK(store != nullptr);
            SEPPIA_TEST_CHECK(!store->stats().host.has_value());
            SEPPIA_TEST_EQ(test::perf_engine_note_count("tier_host_disabled"), std::size_t{1});
        }
    });
}
