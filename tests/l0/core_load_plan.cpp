#include "core/cuda_check.h"
#include "core/gguf.h"
#include "core/load_plan.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/pack_v3.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "core/stream.h"
#include "core/uploader.h"
#include "gguf_writer.h"
#include "gpu_support.h"
#include "pack_v3_writer.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;

std::vector<std::byte> make_pattern_bytes(std::size_t bytes, uint8_t seed) {
    std::vector<std::byte> out(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        out[i] = static_cast<std::byte>((i * 131u + seed) & 0xFFu);
    }
    return out;
}

std::vector<std::byte> download_dev(const void* d_ptr, std::size_t bytes, Stream stream) {
    std::vector<std::byte> out(bytes);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_ptr, bytes, cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    return out;
}

void run_gpu_suite(bool fast_mode) {
    int dev0 = 0;
    CUDA_CHECK(cudaGetDevice(&dev0));
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));

    cuda::OwnedStream warm_s = cuda::OwnedStream::create();
    {
        cuda::DeviceBuffer warm(4096);
        cuda::sync_setup(warm_s.get());
    }

    test::VramScope vram;
    const std::size_t pins0 = cuda::PinnedHost::total_pinned_bytes();

    test::TempDir tmp("seppia_l0_load_plan", fs::current_path());

    const std::size_t big_bytes = fast_mode ? ((std::size_t{4} << 20) + 4096) : (std::size_t{12} << 20);
    const std::vector<std::byte> big_raw = make_pattern_bytes(big_bytes, 7);
    const std::vector<float> gguf_vals(1024, 3.25f);
    test::GgufWriter gw;
    gw.header(1, 1);
    gw.kv_str("general.architecture", "qwen3");
    gw.add_f32_tensor("t.gg", {static_cast<uint64_t>(gguf_vals.size())}, gguf_vals);
    gw.emit_tensors(32);

    const fs::path gguf_path = tmp.child("a.gguf");
    gw.write_to(gguf_path);
    const gguf::File gf(gguf_path);

    const fs::path st_path = tmp.child("b.safetensors");
    const std::vector<float> st_vals(2048, -1.5f);
    const safetensors::WriteTensor wt{
        "t.st", weights::Storage::f32, {static_cast<int64_t>(st_vals.size())},
        std::as_bytes(std::span<const float>(st_vals))};
    safetensors::write_file(st_path, std::span<const safetensors::WriteTensor>(&wt, 1));
    const safetensors::File sf(st_path);

    const fs::path pack_p1 = tmp.child("c-01.seppia");
    test::write_pack_v3_fixture(pack_p1, {{"sec0", big_raw, 0}, {"sec1", make_pattern_bytes(65536, 99), 1}});
    const pack::PackFile pf(pack_p1);

    {
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        cuda::Uploader uploader(std::size_t{2} << 20, 8);

        const gguf::TensorInfo& gti = gf.require("t.gg");
        const safetensors::TensorInfo& sti = sf.require("t.st");
        const pack::Section& psec0 = pf.require_section("sec0");
        const pack::Section& psec1 = pf.require_section("sec1");

        cuda::DeviceBuffer d_gg(gti.bytes);
        cuda::DeviceBuffer d_gg_reuse(gti.bytes);
        cuda::DeviceBuffer d_st_conv(sti.bytes);
        cuda::DeviceBuffer d_big(psec0.bytes);
        cuda::DeviceBuffer d_p1_conv(psec1.bytes);
        std::vector<std::byte> h_p1(psec1.bytes);
        std::vector<std::byte> h_p1_copy(psec1.bytes);
        int hook_ran = 0;

        auto xor_conv = [](void* dst, const void* src, std::size_t n) {
            const auto* s = static_cast<const uint8_t*>(src);
            auto* d = static_cast<uint8_t*>(dst);
            for (std::size_t i = 0; i < n; ++i) d[i] = static_cast<uint8_t>(s[i] ^ 0x3Cu);
        };

        load::LoadPlan plan;
        plan.append_reusing(
            load::LoadItem{gf.mapped_file(), gti.file_offset, gti.bytes, load::DstKind::device, d_gg.data(), dev0});
        plan.append_reusing(
            load::LoadItem{gf.mapped_file(), gti.file_offset, gti.bytes, load::DstKind::device, d_gg_reuse.data(), dev0});
        plan.add_device(sf.mapped_file(), sti.file_offset, sti.bytes, d_st_conv.data(), dev0, xor_conv);
        plan.add_device(psec0.mapped, psec0.offset, psec0.bytes, d_big.data(), dev0);
        plan.append_reusing(
            load::LoadItem{psec1.mapped, psec1.offset, psec1.bytes, load::DstKind::host, h_p1.data(), 0});
        plan.append_reusing(
            load::LoadItem{psec1.mapped, psec1.offset, psec1.bytes, load::DstKind::host, h_p1_copy.data(), 0});
        plan.append_reusing(
            load::LoadItem{psec1.mapped, psec1.offset, psec1.bytes, load::DstKind::device, d_p1_conv.data(), dev0, nullptr, xor_conv});
        plan.after_reads([&] {
            SEPPIA_TEST_EQ(std::memcmp(h_p1.data(), psec1.data, psec1.bytes), 0);
            ++hook_ran;
        });

        const auto res = uploader.execute(plan, stream.get(), dev0, true, false);
        SEPPIA_TEST_EQ(hook_ran, 1);
        SEPPIA_TEST_CHECK(res.upload.bytes > 0);
        SEPPIA_TEST_CHECK(cuda::PinnedHost::total_pinned_bytes() > pins0);

        const auto got_gg = download_dev(d_gg.data(), gti.bytes, stream.get());
        const auto got_gg_r = download_dev(d_gg_reuse.data(), gti.bytes, stream.get());
        SEPPIA_TEST_EQ(std::memcmp(got_gg.data(), gti.data, gti.bytes), 0);
        SEPPIA_TEST_EQ(std::memcmp(got_gg_r.data(), gti.data, gti.bytes), 0);

        const auto got_big = download_dev(d_big.data(), psec0.bytes, stream.get());
        SEPPIA_TEST_EQ(std::memcmp(got_big.data(), big_raw.data(), big_raw.size()), 0);

        const auto got_st_conv = download_dev(d_st_conv.data(), sti.bytes, stream.get());
        for (std::size_t i = 0; i < sti.bytes; i += 31) {
            const uint8_t exp = static_cast<uint8_t>(static_cast<uint8_t>(sti.data[i]) ^ 0x3Cu);
            SEPPIA_TEST_EQ(static_cast<uint8_t>(got_st_conv[i]), exp);
        }
        const auto got_p1_conv = download_dev(d_p1_conv.data(), psec1.bytes, stream.get());
        for (std::size_t i = 0; i < psec1.bytes; i += 31) {
            const uint8_t exp = static_cast<uint8_t>(static_cast<uint8_t>(psec1.data[i]) ^ 0x3Cu);
            SEPPIA_TEST_EQ(static_cast<uint8_t>(got_p1_conv[i]), exp);
        }
        SEPPIA_TEST_EQ(std::memcmp(h_p1_copy.data(), psec1.data, psec1.bytes), 0);

        uploader.release_gpu();
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pins0);

        load::LoadPlan p_rel;
        p_rel.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), dev0);
        (void)uploader.execute(p_rel, stream.get(), dev0, false, true);
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pins0);
    }

    {
        perf::state().reset();
        const fs::path direct_path = tmp.child("direct_probe.bin");
        const std::vector<std::byte> direct_data =
            make_pattern_bytes((std::size_t{4} << 20) + 4096, 42);
        test::detail::write_bytes_file(direct_path, direct_data);
        const os::MappedFile direct_mf(direct_path);
        direct_mf.advise_dontneed();

        test::ScopedEnv low_ram("SEPPIA_HOST_RAM_MB", "10");
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        cuda::DeviceBuffer d_buf(direct_data.size());
        cuda::Uploader uploader(std::size_t{4} << 20, 4);
        load::LoadPlan plan;
        plan.add_device(&direct_mf, 0, direct_data.size(), d_buf.data(), dev0);
        const auto res = uploader.execute(plan, stream.get(), dev0, true, true);
        if (direct_mf.direct_align_bytes() > 0) {
            SEPPIA_TEST_CHECK(res.used_direct_io && !res.fell_back_to_buffered);
            SEPPIA_TEST_CHECK(perf::state().format_warnings().find("loader_buffered_io") ==
                              std::string::npos);
        }
        const auto got = download_dev(d_buf.data(), direct_data.size(), stream.get());
        SEPPIA_TEST_EQ(std::memcmp(got.data(), direct_data.data(), direct_data.size()), 0);
    }

    {
        perf::state().reset();
        test::TempDir tmp_buf("seppia_l0_buffered");
        const fs::path buf_path = tmp_buf.child("buf_probe.bin");
        const std::vector<std::byte> buf_data = make_pattern_bytes(std::size_t{1} << 20, 55);
        test::detail::write_bytes_file(buf_path, buf_data);
        const os::MappedFile buf_mf(buf_path);
        buf_mf.advise_dontneed();
        if (buf_mf.direct_align_bytes() == 0) {
            test::ScopedEnv low_ram("SEPPIA_HOST_RAM_MB", "10");
            cuda::OwnedStream stream = cuda::OwnedStream::create();
            cuda::DeviceBuffer d_buf(buf_data.size());
            cuda::Uploader uploader(std::size_t{2} << 20, 2);
            load::LoadPlan plan;
            plan.add_device(&buf_mf, 0, buf_data.size(), d_buf.data(), dev0);
            const auto res = uploader.execute(plan, stream.get(), dev0, true, true);
            SEPPIA_TEST_CHECK(res.fell_back_to_buffered);
            SEPPIA_TEST_CHECK(perf::state().format_warnings().find("loader_buffered_io") !=
                              std::string::npos);
            perf::state().reset_request();
            SEPPIA_TEST_CHECK(perf::state().format_warnings().find("loader_buffered_io") !=
                              std::string::npos);
            perf::state().reset();
            SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());
        }
    }

    {
        perf::state().reset();
        test::ScopedEnv pin0("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        test::ScopedEnv ram4("SEPPIA_HOST_RAM_MB", "4");
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        const gguf::TensorInfo& gti = gf.require("t.gg");
        cuda::DeviceBuffer d_gg(gti.bytes);
        cuda::Uploader uploader(std::size_t{2} << 20, 2);
        load::LoadPlan plan;
        plan.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), dev0);
        (void)uploader.execute(plan, stream.get(), dev0, false, true);
        const auto got = download_dev(d_gg.data(), gti.bytes, stream.get());
        SEPPIA_TEST_EQ(std::memcmp(got.data(), gti.data, gti.bytes), 0);
        SEPPIA_TEST_CHECK(perf::state().format_warnings().find("uploader_unpinned") !=
                          std::string::npos);
        perf::state().reset_request();
        SEPPIA_TEST_CHECK(perf::state().format_warnings().find("uploader_unpinned") !=
                          std::string::npos);
        perf::state().reset();
    }

    if (dev_count >= 2) {
        cuda::OwnedStream s0 = cuda::OwnedStream::create();
        cuda::DeviceBuffer d0(65536);
        cuda::OwnedStream s1;
        cuda::DeviceBuffer d1;
        {
            cuda::DeviceGuard g1(1);
            s1 = cuda::OwnedStream::create();
            d1 = cuda::DeviceBuffer(65536);
        }
        const pack::Section& psec1 = pf.require_section("sec1");
        load::LoadPlan plan;
        plan.append_reusing(
            load::LoadItem{psec1.mapped, psec1.offset, psec1.bytes, load::DstKind::device, d0.data(), 0});
        plan.append_reusing(
            load::LoadItem{psec1.mapped, psec1.offset, psec1.bytes, load::DstKind::device, d1.data(), 1});
        const std::array<cuda::DeviceStream, 2> streams = {
            cuda::DeviceStream{0, s0.get()},
            cuda::DeviceStream{1, s1.get()},
        };
        cuda::Uploader uploader(std::size_t{2} << 20, 2);
        (void)uploader.execute(plan.compile(), streams, false, true);
        {
            cuda::DeviceGuard g1(1);
            const auto got1 = download_dev(d1.data(), psec1.bytes, s1.get());
            SEPPIA_TEST_EQ(std::memcmp(got1.data(), psec1.data, psec1.bytes), 0);
        }
    }

    {
        cuda::OwnedStream stream = cuda::OwnedStream::create();
        const gguf::TensorInfo& gti = gf.require("t.gg");
        cuda::DeviceBuffer d_gg(gti.bytes);
        cuda::Uploader uploader(std::size_t{2} << 20, 2);

        load::LoadPlan p_bad_conv;
        p_bad_conv.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), dev0,
                              [](void*, const void*, std::size_t) {
                                  throw std::runtime_error("conv fail");
                              });
        SEPPIA_TEST_THROWS((void)uploader.execute(p_bad_conv, stream.get(), dev0, false, true),
                           std::runtime_error);

        load::LoadPlan p_bad_hook;
        p_bad_hook.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), dev0);
        p_bad_hook.after_reads([] { throw std::runtime_error("hook fail"); });
        SEPPIA_TEST_THROWS((void)uploader.execute(p_bad_hook, stream.get(), dev0, false, true),
                           std::runtime_error);

        load::LoadPlan p_bad_dev;
        p_bad_dev.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), 99);
        const cuda::DeviceStream ds0{dev0, stream.get()};
        SEPPIA_TEST_THROWS(
            (void)uploader.execute(p_bad_dev.compile(), std::span<const cuda::DeviceStream>(&ds0, 1)),
            std::invalid_argument);

        int dev_after = -1;
        CUDA_CHECK(cudaGetDevice(&dev_after));
        SEPPIA_TEST_EQ(dev_after, dev0);

        load::LoadPlan p_ok;
        p_ok.add_device(gf.mapped_file(), gti.file_offset, gti.bytes, d_gg.data(), dev0);
        (void)uploader.execute(p_ok, stream.get(), dev0, false, true);
        const auto got = download_dev(d_gg.data(), gti.bytes, stream.get());
        SEPPIA_TEST_EQ(std::memcmp(got.data(), gti.data, gti.bytes), 0);
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pins0);
    }

    vram.check_clean("core_load_plan_gpu");
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") {
            fast_mode = true;
        } else {
            std::fprintf(stderr, "core_load_plan_gpu: unknown flag '%s'\n", argv[i]);
            return EXIT_FAILURE;
        }
    }
    if (seppia::test::skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("core_load_plan_gpu", [&] { run_gpu_suite(fast_mode); });
}
