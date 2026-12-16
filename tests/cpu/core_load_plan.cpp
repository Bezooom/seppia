#include "core/load_plan.h"
#include "core/os.h"
#include "core/perf.h"
#include "test_support.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;

class StartGate {
  public:
    explicit StartGate(int count) noexcept : remaining_(count) {}
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(mu_);
        if (--remaining_ == 0) {
            cv_.notify_all();
            return;
        }
        cv_.wait(lk, [&] { return remaining_ == 0; });
    }

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    int remaining_ = 0;
};

void write_pattern_file(const fs::path& path, std::size_t bytes) {
    std::vector<std::byte> buf(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        buf[i] = static_cast<std::byte>((i * 131u + 17u) & 0xFFu);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    SEPPIA_TEST_CHECK(out.good());
}

void test_align_direct_window_and_coalescing() {
    const auto w_eof = load::align_direct_window(5000, 1000, 6000, 4096);
    SEPPIA_TEST_EQ(w_eof.aligned_offset, uint64_t{4096});
    SEPPIA_TEST_EQ(w_eof.aligned_bytes, uint64_t{4096});
    SEPPIA_TEST_EQ(w_eof.aligned_bytes % 4096ULL, uint64_t{0});
    SEPPIA_TEST_EQ(w_eof.valid_bytes, uint64_t{6000 - 4096});
    SEPPIA_TEST_EQ(w_eof.head_pad, uint64_t{5000 - 4096});

    SEPPIA_TEST_THROWS((void)load::align_direct_window(0, 16, 64, 0), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)load::align_direct_window(0, 16, 64, 3000), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)load::align_direct_window(100, 1, 64, 4096), std::out_of_range);
    SEPPIA_TEST_THROWS((void)load::align_direct_window(0, 65, 64, 4096), std::out_of_range);
    SEPPIA_TEST_THROWS((void)load::align_direct_window(UINT64_MAX - 10, 10, UINT64_MAX, 4096),
                       std::overflow_error);

    test::TempDir tmp("seppia_lp_coalesce");
    const fs::path fpath = tmp.child("blob.bin");
    write_pattern_file(fpath, std::size_t{20} << 20);
    const os::MappedFile mf(fpath);

    std::vector<std::byte> b0(4096);
    std::vector<std::byte> b1(4096);
    std::vector<std::byte> b2(4096);
    std::vector<std::byte> big(std::size_t{5} << 20);

    load::LoadPlan plan;
    plan.add_host(&mf, 0, b0.size(), b0.data());
    plan.add_host(&mf, 4096 + (32u << 10), b1.size(), b1.data());
    plan.add_host(&mf, 4096 + (32u << 10) + 4096 + (128u << 10), b2.size(), b2.data());
    plan.add_host(&mf, std::size_t{8} << 20, big.size(), big.data());

    const auto c = plan.compile(std::size_t{64} << 10, std::size_t{4} << 20, 4096);
    SEPPIA_TEST_EQ(c.spans.size(), std::size_t{3});
    SEPPIA_TEST_EQ(c.spans[0].item_indices.size(), std::size_t{2});
    SEPPIA_TEST_EQ(c.spans[1].item_indices.size(), std::size_t{1});
    SEPPIA_TEST_EQ(c.spans[2].item_indices.size(), std::size_t{1});
    SEPPIA_TEST_EQ(c.spans[2].end_offset - c.spans[2].start_offset, big.size());
}

void test_dedup_and_corruption_guards() {
    test::TempDir tmp("seppia_lp_dedup");
    const fs::path fpath = tmp.child("weights.bin");
    write_pattern_file(fpath, 131072);
    const os::MappedFile mf(fpath);

    int d0 = 0;
    int d1 = 0;
    int h0 = 0;
    int h1 = 0;
    auto xor_conv = [](void* dst, const void* src, std::size_t bytes) {
        const auto* s = static_cast<const uint8_t*>(src);
        auto* d = static_cast<uint8_t*>(dst);
        for (std::size_t i = 0; i < bytes; ++i) d[i] = static_cast<uint8_t>(s[i] ^ 0x5Au);
    };

    {
        load::LoadPlan p;
        p.append_reusing(load::LoadItem{&mf, 0, 4096, load::DstKind::device, &d0, 0});
        p.append_reusing(load::LoadItem{&mf, 0, 4096, load::DstKind::device, &d1, 1});
        p.append_reusing(load::LoadItem{&mf, 0, 4096, load::DstKind::host, &h0, 0});
        p.append_reusing(load::LoadItem{&mf, 0, 4096, load::DstKind::host, &h1, 0, nullptr, xor_conv});

        const auto c = p.compile();
        SEPPIA_TEST_EQ(c.primary_items.size(), std::size_t{1});
        SEPPIA_TEST_EQ(c.primary_items[0].dst_kind, load::DstKind::host);
        SEPPIA_TEST_EQ(c.primary_items[0].dst, static_cast<void*>(&h0));
        SEPPIA_TEST_EQ(c.reuse_copies.size(), std::size_t{3});
        SEPPIA_TEST_EQ(c.stats.saved_dedup_bytes, uint64_t{3 * 4096});
        for (const load::ReuseCopy& rc : c.reuse_copies) {
            SEPPIA_TEST_CHECK(rc.kind == load::CopyKind::host_to_device ||
                              rc.kind == load::CopyKind::host_to_host);
        }
    }

    {
        load::LoadPlan p;
        p.append_reusing(load::LoadItem{&mf, 8192, 4096, load::DstKind::device, &d0, 0});
        p.append_reusing(load::LoadItem{&mf, 8192, 4096, load::DstKind::host, &h0, 0, nullptr, xor_conv});
        p.append_reusing(load::LoadItem{&mf, 8192, 4096, load::DstKind::device, &d1, 1, nullptr, xor_conv});

        const auto c = p.compile();
        SEPPIA_TEST_EQ(c.primary_items.size(), std::size_t{3});
        SEPPIA_TEST_EQ(c.reuse_copies.size(), std::size_t{0});
    }

    {
        load::LoadPlan p;
        p.append_reusing(load::LoadItem{&mf, 16384, 4096, load::DstKind::device, &d0, 0});
        p.append_reusing(load::LoadItem{&mf, 16384, 4096, load::DstKind::device, &d1, 1});
        const auto c = p.compile();
        SEPPIA_TEST_EQ(c.primary_items.size(), std::size_t{1});
        SEPPIA_TEST_EQ(c.reuse_copies.size(), std::size_t{1});
        SEPPIA_TEST_EQ(c.reuse_copies[0].kind, load::CopyKind::device_to_device);
        SEPPIA_TEST_CHECK(!c.reuse_copies[0].conv_fn);
    }

    {
        std::array<std::byte, 64> src_a{};
        std::array<std::byte, 64> src_b{};
        src_a.fill(std::byte{0x11});
        src_b.fill(std::byte{0x22});
        std::array<std::byte, 64> dst_a{};
        std::array<std::byte, 64> dst_b{};

        load::LoadPlan p;
        p.append_reusing(
            load::LoadItem{nullptr, 0, 64, load::DstKind::host, dst_a.data(), 0, src_a.data()});
        p.append_reusing(
            load::LoadItem{nullptr, 0, 64, load::DstKind::host, dst_b.data(), 0, src_b.data()});
        const auto c = p.compile();
        SEPPIA_TEST_EQ(c.host_src_items.size(), std::size_t{2});
        SEPPIA_TEST_EQ(c.reuse_copies.size(), std::size_t{0});
        const auto hr = load::execute_host(c, 2, false);
        SEPPIA_TEST_EQ(hr.bytes, uint64_t{128});
        SEPPIA_TEST_EQ(dst_a[0], std::byte{0x11});
        SEPPIA_TEST_EQ(dst_b[0], std::byte{0x22});
    }
}

void test_invalid_inputs() {
    test::TempDir tmp("seppia_lp_invalid");
    const fs::path fpath = tmp.child("small.bin");
    write_pattern_file(fpath, 8192);
    const os::MappedFile mf(fpath);
    std::array<std::byte, 64> dst{};

    {
        load::LoadPlan p;
        p.add_host(&mf, 0, 0, nullptr);
        const auto c = p.compile();
        SEPPIA_TEST_EQ(c.stats.total_items, std::size_t{0});
    }
    {
        load::LoadPlan p;
        p.add_host(&mf, 0, 64, nullptr);
        SEPPIA_TEST_THROWS((void)p.compile(), std::invalid_argument);
    }
    {
        load::LoadPlan p;
        p.add_host(nullptr, 0, 64, dst.data());
        SEPPIA_TEST_THROWS((void)p.compile(), std::invalid_argument);
    }
    {
        load::LoadPlan p;
        p.add_device(&mf, 0, 64, dst.data(), -1);
        SEPPIA_TEST_THROWS((void)p.compile(), std::invalid_argument);
    }
    {
        load::LoadPlan p;
        p.add_host(&mf, 8192, 64, dst.data());
        SEPPIA_TEST_THROWS((void)p.compile(), std::out_of_range);
    }
    {
        load::LoadPlan p;
        p.add_host(&mf, UINT64_MAX - 16, 32, dst.data());
        SEPPIA_TEST_THROWS((void)p.compile(), std::out_of_range);
    }
    {
        load::LoadPlan p;
        p.add_host(&mf, 0, 64, dst.data());
        SEPPIA_TEST_THROWS((void)p.compile(4096, 8192, 3000), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)p.compile(4096, 2048, 4096), std::invalid_argument);
    }
    {
        load::LoadPlan p;
        p.add_device(&mf, 0, 64, dst.data(), 0);
        const auto c = p.compile();
        SEPPIA_TEST_THROWS((void)load::execute_host(c), std::invalid_argument);
    }
}

void test_multithreaded_execute_host_stress() {
    test::TempDir tmp("seppia_lp_mt");
    const fs::path fpath = tmp.child("big.bin");
    constexpr std::size_t k_file_bytes = (std::size_t{4} << 20) + 65536;
    write_pattern_file(fpath, k_file_bytes);
    const os::MappedFile mf(fpath);

    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                const std::size_t sz_big = (t == 0) ? (std::size_t{4} << 20) : (std::size_t{64} << 10);
                std::vector<std::byte> dst_primary(sz_big);
                std::vector<std::byte> dst_reuse_raw(sz_big);
                std::vector<std::byte> dst_reuse_conv(sz_big);
                std::vector<std::byte> dst_conv(4096);
                std::atomic<int> hook_order{0};

                load::LoadPlan plan;
                plan.append_reusing(
                    load::LoadItem{&mf, 0, sz_big, load::DstKind::host, dst_primary.data(), 0});
                plan.append_reusing(
                    load::LoadItem{&mf, 0, sz_big, load::DstKind::host, dst_reuse_raw.data(), 0});
                plan.append_reusing(load::LoadItem{
                    &mf,
                    0,
                    sz_big,
                    load::DstKind::host,
                    dst_reuse_conv.data(),
                    0,
                    nullptr,
                    [](void* dst, const void* src, std::size_t n) {
                        const auto* s = static_cast<const uint8_t*>(src);
                        auto* d = static_cast<uint8_t*>(dst);
                        for (std::size_t i = 0; i < n; ++i) d[i] = static_cast<uint8_t>(s[i] ^ 0xA5u);
                    },
                });
                plan.add_host(&mf, 4096, dst_conv.size(), dst_conv.data(),
                              [](void* dst, const void* src, std::size_t n) {
                                  const auto* s = static_cast<const uint8_t*>(src);
                                  auto* d = static_cast<uint8_t*>(dst);
                                  for (std::size_t i = 0; i < n; ++i) {
                                      d[i] = static_cast<uint8_t>(s[i] + 1u);
                                  }
                              });
                plan.after_reads([&] {
                    if (dst_primary[0] != mf.data()[0]) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    hook_order.fetch_add(1, std::memory_order_acq_rel);
                });

                const auto compiled = plan.compile();
                const auto hr = load::execute_host(compiled, (t == 0) ? 8 : 2, false);
                if (hook_order.load(std::memory_order_acquire) != 1 || hr.bytes == 0) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                if (std::memcmp(dst_primary.data(), mf.data(), sz_big) != 0 ||
                    std::memcmp(dst_reuse_raw.data(), mf.data(), sz_big) != 0) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                for (std::size_t i = 0; i < sz_big; i += 257) {
                    const auto exp = static_cast<uint8_t>(static_cast<uint8_t>(mf.data()[i]) ^ 0xA5u);
                    if (static_cast<uint8_t>(dst_reuse_conv[i]) != exp) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
                for (std::size_t i = 0; i < dst_conv.size(); ++i) {
                    const auto exp = static_cast<uint8_t>(static_cast<uint8_t>(mf.data()[4096 + i]) + 1u);
                    if (static_cast<uint8_t>(dst_conv[i]) != exp) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& w : workers) w.join();
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);

    {
        std::vector<std::byte> out(4096);
        load::LoadPlan p;
        p.add_host(&mf, 0, out.size(), out.data(),
                   [](void*, const void*, std::size_t) { throw std::runtime_error("conv boom"); });
        SEPPIA_TEST_THROWS((void)load::execute_host(p.compile(), 4, false), std::runtime_error);
    }
    {
        std::vector<std::byte> out(4096);
        load::LoadPlan p;
        p.add_host(&mf, 0, out.size(), out.data());
        p.after_reads([] { throw std::runtime_error("hook boom"); });
        SEPPIA_TEST_THROWS((void)load::execute_host(p.compile(), 4, false), std::runtime_error);
    }
}

}  // namespace

int main() {
    return seppia::test::run("core_load_plan_cpu", [] {
        test_align_direct_window_and_coalescing();
        test_dedup_and_corruption_guards();
        test_invalid_inputs();
        test_multithreaded_execute_host_stress();
    });
}
