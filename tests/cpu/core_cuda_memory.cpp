#include "core/heap.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace seppia;

bool has_cuda_device() noexcept {
    if (!cuda::has_driver()) return false;
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void test_try_pin_contract() {
    std::string err;
    SEPPIA_TEST_CHECK(!cuda::try_pin(0, 0, &err).has_value());
    SEPPIA_TEST_CHECK(err.find("0 bytes") != std::string::npos);

    {
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, 0, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds host pin limit") != std::string::npos);
        SEPPIA_TEST_CHECK(err.find("SEPPIA_HOST_PIN_LIMIT_MB") != std::string::npos);

        cuda::PinnedHost buf = cuda::PinnedHost::unpinned(4096);
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        perf::state().reset();
        err.clear();
        SEPPIA_TEST_CHECK(!buf.pin(0, 4096, 0, "host_pin_pageable", &err));
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        SEPPIA_TEST_CHECK(err.find("exceeds host pin limit") != std::string::npos);
        SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{1});
        SEPPIA_TEST_EQ(test::perf_note_reason("host_pin_pageable"), std::string("pin_quota"));

        err.clear();
        SEPPIA_TEST_CHECK(buf.device_ptr(&err) == nullptr);
        SEPPIA_TEST_CHECK(err.find("cudaHostGetDevicePointer failed") != std::string::npos);
    }

    {
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "1");
        const std::size_t page_bytes = os::page_size_bytes();
        const std::size_t over_limit_bytes = (std::size_t{1} << 20) + 1;
        perf::state().reset();
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(over_limit_bytes, 0, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds host pin limit") != std::string::npos);
        SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{0});

        const std::size_t before_pinned_bytes = cuda::PinnedHost::total_pinned_bytes();
        if (auto mapped = cuda::try_map(128, 0)) {
            SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(),
                           before_pinned_bytes + page_bytes);
            mapped.reset();
        }
        SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), before_pinned_bytes);

        if (!cuda::has_driver()) {
            err.clear();
            SEPPIA_TEST_CHECK(!cuda::try_pin(4096, 0, &err).has_value());
            SEPPIA_TEST_CHECK(err.find("NVIDIA CUDA driver not found") != std::string::npos);
            SEPPIA_TEST_THROWS((void)cuda::DeviceBuffer(64), std::runtime_error);
            SEPPIA_TEST_THROWS((void)cuda::MappedHost(64), std::runtime_error);
        }
    }

    {
        test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "4");
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, std::size_t{8} << 20, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);
        SEPPIA_TEST_CHECK(err.find("headroom") != std::string::npos);

        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(std::size_t{5} << 20, 0, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);

        cuda::PinnedHost buf = cuda::PinnedHost::unpinned(4096);
        err.clear();
        SEPPIA_TEST_CHECK(!buf.pin(0, 4096, std::size_t{8} << 20, "host_pin_pageable", &err));
        SEPPIA_TEST_CHECK(!buf.is_pinned());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);

        test::ScopedEnv headroom_env("SEPPIA_HOST_PIN_HEADROOM_MB", "8");
        perf::state().reset();
        err.clear();
        SEPPIA_TEST_CHECK(!cuda::try_pin(4096, 0, &err).has_value());
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);
        SEPPIA_TEST_CHECK(err.find("headroom") != std::string::npos);
        SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{0});
    }

    {
        cuda::PinnedHost u1 = cuda::PinnedHost::unpinned(8192);
        SEPPIA_TEST_CHECK(!u1.is_pinned());
        SEPPIA_TEST_CHECK(u1.device_ptr() == nullptr);
        cuda::PinnedHost u2(std::move(u1));
        SEPPIA_TEST_CHECK(u1.data() == nullptr && u2.bytes() == 8192);
        cuda::PinnedHost u3;
        u3 = std::move(u2);
        SEPPIA_TEST_CHECK(u2.data() == nullptr && u3.bytes() == 8192);
        if (has_cuda_device()) {
            test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
            if (u3.pin(4096, 4096)) {
                SEPPIA_TEST_CHECK(u3.is_pinned());
                SEPPIA_TEST_CHECK(u3.device_ptr() == nullptr);
                u3.unpin();
            }
            if (u3.pin(0, 8192)) {
                void* p_dev = u3.device_ptr();
                cuda::PinnedHost u4(std::move(u3));
                SEPPIA_TEST_CHECK(u3.device_ptr() == nullptr);
                SEPPIA_TEST_EQ(u4.device_ptr(), p_dev);
                cuda::PinnedHost u5;
                u5 = std::move(u4);
                SEPPIA_TEST_CHECK(u4.device_ptr() == nullptr);
                SEPPIA_TEST_EQ(u5.device_ptr(), p_dev);
                u5.reset();
                SEPPIA_TEST_CHECK(u5.data() == nullptr && u5.device_ptr() == nullptr);
            }
        } else {
            u3.reset();
            SEPPIA_TEST_CHECK(u3.data() == nullptr);
        }
    }
}

void test_pin_headroom_trim_retry() {
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_page_bytes = 4096;

    {
        int measures = 0;
        int trims = 0;
        std::string err = "stale";
        const auto res = cuda::detail::check_pin_headroom_with_trim(
            4 * k_gib, 2 * k_gib, 0, 16 * k_gib, k_page_bytes,
            [&]() -> std::optional<std::size_t> {
                ++measures;
                return 16 * k_gib;
            },
            [&] { ++trims; }, &err);
        SEPPIA_TEST_EQ(res, cuda::detail::PinCheckResult::ok);
        SEPPIA_TEST_EQ(measures, 1);
        SEPPIA_TEST_EQ(trims, 0);
        SEPPIA_TEST_CHECK(err.empty());
    }

    {
        int measures = 0;
        int trims = 0;
        std::string err;
        const auto res = cuda::detail::check_pin_headroom_with_trim(
            4 * k_gib, 2 * k_gib, 0, 16 * k_gib, k_page_bytes,
            [&]() -> std::optional<std::size_t> {
                ++measures;
                return std::nullopt;
            },
            [&] { ++trims; }, &err);
        SEPPIA_TEST_EQ(res, cuda::detail::PinCheckResult::ok);
        SEPPIA_TEST_EQ(measures, 1);
        SEPPIA_TEST_EQ(trims, 0);
        SEPPIA_TEST_CHECK(err.empty());
    }

    {
        int measures = 0;
        int trims = 0;
        std::string err = "stale";
        const auto res = cuda::detail::check_pin_headroom_with_trim(
            4 * k_gib, 2 * k_gib, 0, 16 * k_gib, k_page_bytes,
            [&]() -> std::optional<std::size_t> {
                ++measures;
                return trims == 0 ? 3 * k_gib : 10 * k_gib;
            },
            [&] { ++trims; }, &err);
        SEPPIA_TEST_EQ(res, cuda::detail::PinCheckResult::ok);
        SEPPIA_TEST_EQ(measures, 2);
        SEPPIA_TEST_EQ(trims, 1);
        SEPPIA_TEST_CHECK(err.empty());
    }

    {
        int measures = 0;
        int trims = 0;
        std::string err;
        const auto res = cuda::detail::check_pin_headroom_with_trim(
            4 * k_gib, 2 * k_gib, 0, 16 * k_gib, k_page_bytes,
            [&]() -> std::optional<std::size_t> {
                ++measures;
                return trims == 0 ? 3 * k_gib : 5 * k_gib;
            },
            [&] { ++trims; }, &err);
        SEPPIA_TEST_EQ(res, cuda::detail::PinCheckResult::low_host_ram);
        SEPPIA_TEST_EQ(measures, 2);
        SEPPIA_TEST_EQ(trims, 1);
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);
        SEPPIA_TEST_CHECK(err.find("5120.0") != std::string::npos);
    }

    {
        int measures = 0;
        int trims = 0;
        std::string err;
        const auto res = cuda::detail::check_pin_headroom_with_trim(
            4 * k_gib, 2 * k_gib, 14 * k_gib, 16 * k_gib, k_page_bytes,
            [&]() -> std::optional<std::size_t> {
                ++measures;
                return 16 * k_gib;
            },
            [&] { ++trims; }, &err);
        SEPPIA_TEST_EQ(res, cuda::detail::PinCheckResult::pin_quota);
        SEPPIA_TEST_EQ(measures, 1);
        SEPPIA_TEST_EQ(trims, 0);
        SEPPIA_TEST_CHECK(err.find("exceeds host pin limit") != std::string::npos);
    }

    {
        int measures = 0;
        int trims = 0;
        std::string err;
        const auto res = cuda::detail::check_pin_headroom_with_trim(
            4 * k_gib, 2 * k_gib, 14 * k_gib, 16 * k_gib, k_page_bytes,
            [&]() -> std::optional<std::size_t> {
                ++measures;
                return 3 * k_gib;
            },
            [&] { ++trims; }, &err);
        SEPPIA_TEST_EQ(res, cuda::detail::PinCheckResult::low_host_ram);
        SEPPIA_TEST_EQ(measures, 1);
        SEPPIA_TEST_EQ(trims, 0);
        SEPPIA_TEST_CHECK(err.find("exceeds available host RAM") != std::string::npos);
    }
}

void check_gpu_roundtrip(void* dev_ptr, std::size_t bytes, uint8_t seed) {
    std::vector<uint8_t> src(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        src[i] = static_cast<uint8_t>((seed + i * 31u) & 0xFFu);
    }
    SEPPIA_TEST_EQ(cudaMemcpy(dev_ptr, src.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
    std::vector<uint8_t> dst(bytes, 0);
    SEPPIA_TEST_EQ(cudaMemcpy(dst.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    SEPPIA_TEST_CHECK(dst == src);
}

void test_heap_reserve_policy() {
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_mib = std::size_t{1} << 20;

    SEPPIA_TEST_EQ(cuda::choose_default_reserve_bytes(16 * k_gib), 16 * k_gib);
    SEPPIA_TEST_EQ(cuda::choose_default_reserve_bytes(16 * k_gib, 200 * k_mib), 16 * k_gib);
    SEPPIA_TEST_EQ(cuda::choose_default_reserve_bytes(16 * k_gib, 24 * k_gib), 24 * k_gib);
    SEPPIA_TEST_EQ(cuda::choose_default_reserve_bytes(0, 0), std::size_t{0});
    SEPPIA_TEST_EQ(cuda::choose_default_reserve_bytes(0, 64 * k_mib), 64 * k_mib);

    const std::size_t gran = 2 * k_mib;
    const std::size_t floor = 200 * k_mib;
    const std::vector<std::size_t> expected = {
        8 * k_gib, 4 * k_gib, 2 * k_gib, 1 * k_gib, 512 * k_mib, 256 * k_mib, 200 * k_mib, 0,
    };
    std::size_t cur = 16 * k_gib;
    for (const std::size_t want : expected) {
        cur = cuda::next_reserve_retry_bytes(cur, floor, gran);
        SEPPIA_TEST_EQ(cur, want);
    }
    SEPPIA_TEST_EQ(cuda::next_reserve_retry_bytes(floor, floor, gran), std::size_t{0});
    SEPPIA_TEST_EQ(cuda::next_reserve_retry_bytes(16 * k_gib, floor, 0), std::size_t{0});
    SEPPIA_TEST_EQ(cuda::next_reserve_retry_bytes(6 * k_mib, 4 * k_mib, gran), 4 * k_mib);
    SEPPIA_TEST_EQ(cuda::next_reserve_retry_bytes(4 * k_mib, 4 * k_mib, gran), std::size_t{0});
}

void test_vmm_supported_probe() {
    SEPPIA_TEST_CHECK(!cuda::vmm_supported(-2));
    const bool ok = cuda::vmm_supported();
    if (has_cuda_device()) {
        int dev = 0;
        SEPPIA_TEST_EQ(cudaGetDevice(&dev), cudaSuccess);
        SEPPIA_TEST_EQ(ok, cuda::vmm_supported(dev));
    }
}

void test_heap_fallback_slab_alloc() {
    if (!has_cuda_device()) return;

    perf::state().reset();
    cuda::Heap heap = cuda::Heap::make_fallback();
    SEPPIA_TEST_CHECK(heap.is_fallback());

    struct Allocation {
        void* ptr = nullptr;
        std::size_t bytes = 0;
        std::size_t align_bytes = 0;
        uint8_t seed = 0;
    };
    std::vector<Allocation> allocs = {
        {nullptr, 4096, 256, 0x11},
        {nullptr, 1024, 512, 0x22},
        {nullptr, std::size_t{20} << 20, 4096, 0x33},
        {nullptr, 8192, 256, 0x44},
    };
    for (Allocation& a : allocs) {
        a.ptr = heap.alloc(a.bytes, a.align_bytes);
        SEPPIA_TEST_CHECK(a.ptr != nullptr);
        SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(a.ptr) % a.align_bytes, std::size_t{0});
    }
    SEPPIA_TEST_EQ(test::perf_note_count("vmm_fallback"), std::size_t{1});
    SEPPIA_TEST_CHECK(heap.used_bytes() > 0);
    SEPPIA_TEST_CHECK(heap.used_bytes() <= heap.mapped_bytes());
    SEPPIA_TEST_CHECK(heap.mapped_bytes() <= (std::size_t{36} << 20) + 4096);
    SEPPIA_TEST_CHECK(heap.granularity_bytes() > 0);

    for (std::size_t i = 0; i < allocs.size(); ++i) {
        const auto a_lo = reinterpret_cast<std::uintptr_t>(allocs[i].ptr);
        const auto a_hi = a_lo + allocs[i].bytes;
        for (std::size_t j = i + 1; j < allocs.size(); ++j) {
            const auto b_lo = reinterpret_cast<std::uintptr_t>(allocs[j].ptr);
            const auto b_hi = b_lo + allocs[j].bytes;
            SEPPIA_TEST_CHECK(a_hi <= b_lo || b_hi <= a_lo);
        }
    }

    for (const Allocation& a : allocs) {
        check_gpu_roundtrip(a.ptr, std::min<std::size_t>(a.bytes, 4096), a.seed);
    }

    const std::size_t saved_used = heap.used_bytes();
    const std::size_t saved_mapped = heap.mapped_bytes();

    cuda::Heap moved(std::move(heap));
    SEPPIA_TEST_EQ(heap.used_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(moved.used_bytes(), saved_used);
    SEPPIA_TEST_EQ(moved.mapped_bytes(), saved_mapped);

    cuda::Heap assigned;
    assigned = std::move(moved);
    SEPPIA_TEST_EQ(moved.used_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(moved.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(assigned.used_bytes(), saved_used);
    SEPPIA_TEST_EQ(assigned.mapped_bytes(), saved_mapped);

    assigned.trim();
    assigned.shrink(0);
    check_gpu_roundtrip(allocs[0].ptr, 1024, 0x55);

    assigned.release();
    SEPPIA_TEST_EQ(assigned.base(), nullptr);
    SEPPIA_TEST_EQ(assigned.used_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(assigned.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(assigned.granularity_bytes(), std::size_t{0});
    SEPPIA_TEST_CHECK(assigned.is_fallback());

    SEPPIA_TEST_CHECK(assigned.detach_tail_chunks(0, 4096).empty());
    cuda::VmmChunk empty_chunk{};
    SEPPIA_TEST_CHECK(empty_chunk.handle == 0 && empty_chunk.bytes == 0);
    cuda::VmmChunk moved_chunk(std::move(empty_chunk));
    SEPPIA_TEST_CHECK(moved_chunk.handle == 0);
    std::vector<cuda::VmmChunk> bad_chunks;
    bad_chunks.push_back(std::move(moved_chunk));
    SEPPIA_TEST_THROWS(assigned.attach_tail_chunks(std::move(bad_chunks)), std::runtime_error);

    void* reused = assigned.alloc(4096, 256);
    SEPPIA_TEST_CHECK(reused != nullptr);
    check_gpu_roundtrip(reused, 4096, 0x66);
    assigned.release();
}

void test_heap_fallback_contiguous_reserve() {
    if (!has_cuda_device()) return;

    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_total = 4 * k_mib;

    cuda::Heap heap = cuda::Heap::make_fallback();
    heap.reserve(k_total);
    SEPPIA_TEST_CHECK(heap.base() != nullptr);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_CHECK(heap.granularity_bytes() > 0);

    void* slice_a = heap.reserve_slice(1 * k_mib, 256);
    void* slice_b = heap.reserve_slice(2 * k_mib, 512);
    SEPPIA_TEST_EQ(slice_a, heap.base());
    const auto base_addr = reinterpret_cast<std::uintptr_t>(heap.base());
    const auto b_addr = reinterpret_cast<std::uintptr_t>(slice_b);
    SEPPIA_TEST_CHECK(b_addr >= base_addr + 1 * k_mib);
    SEPPIA_TEST_CHECK(b_addr + 2 * k_mib <= base_addr + k_total);
    SEPPIA_TEST_EQ(b_addr % 512, std::size_t{0});
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});

    heap.grow(1 * k_mib);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), 1 * k_mib);
    heap.grow(k_total);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), k_total);

    bool threw_bad_alloc = false;
    try {
        heap.grow(k_total + 1);
    } catch (const std::bad_alloc&) {
        threw_bad_alloc = true;
    }
    SEPPIA_TEST_CHECK(threw_bad_alloc);

    check_gpu_roundtrip(slice_a, 4096, 0x77);
    check_gpu_roundtrip(slice_b, 4096, 0x88);

    heap.release();
    SEPPIA_TEST_EQ(heap.base(), nullptr);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(heap.used_bytes(), std::size_t{0});

    heap.reserve(k_mib);
    void* fixed_a = heap.alloc(4096, 256);
    void* fixed_b = heap.alloc(8192, 512);
    SEPPIA_TEST_EQ(fixed_a, heap.base());
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(fixed_b) % 512, std::size_t{0});
    SEPPIA_TEST_CHECK(heap.mapped_bytes() >= 4096 + 8192);
    check_gpu_roundtrip(fixed_a, 4096, 0x91);
    check_gpu_roundtrip(fixed_b, 4096, 0x92);
    heap.release();
}

void test_heap_vmm_lifecycle() {
    if (!has_cuda_device() || !cuda::vmm_supported()) return;

    cuda::Heap heap;
    SEPPIA_TEST_CHECK(!heap.is_fallback());
    void* p1 = heap.alloc(4096, 256);
    SEPPIA_TEST_CHECK(p1 != nullptr);
    SEPPIA_TEST_CHECK(heap.base() != nullptr);
    const std::size_t gran = heap.granularity_bytes();
    SEPPIA_TEST_CHECK(gran > 0);
    SEPPIA_TEST_CHECK(heap.mapped_bytes() >= gran);
    check_gpu_roundtrip(p1, 4096, 0x99);

    heap.grow(gran * 3, gran);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), gran * 3);
    heap.shrink(gran);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), gran);
    heap.trim();
    SEPPIA_TEST_EQ(heap.mapped_bytes(), gran);
    check_gpu_roundtrip(p1, 4096, 0xAA);

    bool threw_bad_alloc = false;
    try {
        heap.grow(std::numeric_limits<std::size_t>::max());
    } catch (const std::bad_alloc&) {
        threw_bad_alloc = true;
    }
    SEPPIA_TEST_CHECK(threw_bad_alloc);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), gran);

    heap.release();
    SEPPIA_TEST_EQ(heap.base(), nullptr);
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(heap.used_bytes(), std::size_t{0});
}

}  // namespace

int main() {
    return seppia::test::run("core_cuda_memory", [] {
        test_try_pin_contract();
        test_pin_headroom_trim_retry();
        test_heap_reserve_policy();
        test_vmm_supported_probe();
        test_heap_fallback_slab_alloc();
        test_heap_fallback_contiguous_reserve();
        test_heap_vmm_lifecycle();
    });
}
