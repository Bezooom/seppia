#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/dma_batch.h"
#include "core/memory.h"
#include "core/perf.h"
#include "core/stream.h"
#include "kernels/blas/blas.h"
#include "seppia/memory_plan.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

class StartGate {
  public:
    explicit StartGate(int target) : target_(target) {}

    void arrive_and_wait() {
        std::unique_lock lk(mu_);
        if (++arrived_ >= target_) {
            cv_.notify_all();
            return;
        }
        cv_.wait(lk, [&] { return arrived_ >= target_; });
    }

  private:
    const int target_;
    int arrived_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
};

void test_prewarm_and_snapshot_concurrent(bool fast) {
    cuda::OwnedStream warm_stream = cuda::OwnedStream::create();
    kernels::blas::prewarm(0, warm_stream.get());
    cuda::sync_setup(warm_stream.get());

    VramScope vram;
    {
        constexpr int k_threads = 8;
        const int iters = fast ? 2 : 6;
        StartGate gate(k_threads);
        std::atomic<int> failures{0};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);

        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                cuda::OwnedStream st = cuda::OwnedStream::create();
                cuda::DeviceBuffer dx(std::size_t{16} * 16 * 2);
                cuda::DeviceBuffer dw(std::size_t{16} * 16 * 2);
                cuda::DeviceBuffer dy(std::size_t{16} * 16 * 4);
                cuda::DeviceBuffer ws(std::size_t{4} << 20);
                dx.zero_async(st.get());
                dw.zero_async(st.get());
                dy.zero_async(st.get());
                gate.arrive_and_wait();
                try {
                    for (int i = 0; i < iters; ++i) {
                        int before_dev = -1;
                        CUDA_CHECK(cudaGetDevice(&before_dev));
                        kernels::blas::prewarm(0, st.get());
                        kernels::blas::bf16_gemm(dx.data(), 16, dw.data(), 16, dy.data(), 16, true,
                                                 16, 16, 16, ws.data(), ws.bytes(), st.get());
                        const gpu::DeviceSnapshot snap = gpu::snapshot_device(0, 0, true);
                        if (snap.total_vram_bytes == 0 ||
                            snap.cuda_free_bytes > snap.total_vram_bytes ||
                            (snap.has_nvml_free && snap.nvml_free_bytes > snap.total_vram_bytes)) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        const std::size_t usable = vram::usable_bytes(0, 0, 0, 0);
                        if (usable > snap.total_vram_bytes) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        int after_dev = -1;
                        CUDA_CHECK(cudaGetDevice(&after_dev));
                        if (after_dev != before_dev) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    cuda::sync_setup(st.get());
                } catch (...) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& w : workers) w.join();
        SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);

        SEPPIA_TEST_THROWS((void)gpu::snapshot_device(-1, 0, true), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)gpu::snapshot_device(999, 0, true), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)vram::usable_bytes(999, 0, 0, 0), std::invalid_argument);
    }
    vram.check_clean("core_dma_batch_prewarm_snapshot");
}

void test_dma_batch_and_pinned_freshness() {
    GpuContext ctx;
    VramScope vram;
    {
        constexpr std::size_t k_ops_max = 129;
        constexpr std::size_t k_slot_bytes = 517;
        constexpr std::size_t k_stride = 528;
        const std::size_t total_bytes = k_ops_max * k_stride;

        auto pinned = cuda::try_pin(total_bytes);
        SEPPIA_TEST_CHECK(pinned.has_value());
        auto* h_ptr = reinterpret_cast<uint8_t*>(pinned->data());
        for (std::size_t i = 0; i < total_bytes; ++i) {
            h_ptr[i] = static_cast<uint8_t>((i * 41u + 13u) & 0xFFu);
        }

        void* d_host_ptr = pinned->device_ptr();
        pinned->unpin();
        SEPPIA_TEST_CHECK(pinned->device_ptr() == nullptr);
        SEPPIA_TEST_CHECK(pinned->pin(0, total_bytes));
        cuda::PinnedHost moved_ctor(std::move(*pinned));
        SEPPIA_TEST_CHECK(pinned->device_ptr() == nullptr);
        cuda::PinnedHost moved_assign;
        moved_assign = std::move(moved_ctor);
        SEPPIA_TEST_CHECK(moved_ctor.device_ptr() == nullptr);
        SEPPIA_TEST_CHECK(moved_assign.is_pinned());
        (void)d_host_ptr;

        cuda::DeviceBuffer d_dst(total_bytes);
        cuda::DmaBatch batch;

        for (std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{16},
                                  std::size_t{128}, std::size_t{129}}) {
            d_dst.zero_async(ctx.stream.get());
            std::vector<cuda::DmaCopy> ops(count);
            for (std::size_t i = 0; i < count; ++i) {
                ops[i] = cuda::DmaCopy{
                    static_cast<std::byte*>(d_dst.data()) + i * k_stride,
                    moved_assign.data() + i * k_stride,
                    k_slot_bytes,
                };
            }
            batch.copy_async(ops, ctx.stream.get());
            ctx.sync();
            if (count > 0) {
                std::vector<uint8_t> got(total_bytes, 0);
                CUDA_CHECK(cudaMemcpy(got.data(), d_dst.data(), total_bytes, cudaMemcpyDeviceToHost));
                const auto* src_bytes = reinterpret_cast<const uint8_t*>(moved_assign.data());
                for (std::size_t i = 0; i < count; ++i) {
                    SEPPIA_TEST_CHECK(std::memcmp(got.data() + i * k_stride,
                                                  src_bytes + i * k_stride, k_slot_bytes) == 0);
                }
            }
        }

        {
            std::vector<uint8_t> pageable(k_slot_bytes, 0x7A);
            const std::array<cuda::DmaCopy, 3> edge_ops{
                cuda::DmaCopy{nullptr, nullptr, 0},
                cuda::DmaCopy{d_dst.data(), nullptr, 0},
                cuda::DmaCopy{d_dst.data(), pageable.data(), k_slot_bytes},
            };
            d_dst.zero_async(ctx.stream.get());
            batch.copy_async(edge_ops, ctx.stream.get());
            ctx.sync();
            std::vector<uint8_t> got(k_slot_bytes, 0);
            CUDA_CHECK(cudaMemcpy(got.data(), d_dst.data(), k_slot_bytes, cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(got == pageable);

            const std::array<cuda::DmaCopy, 2> zero_only{
                cuda::DmaCopy{nullptr, nullptr, 0},
                cuda::DmaCopy{d_dst.data(), nullptr, 0},
            };
            batch.copy_async(zero_only, ctx.stream.get());
            ctx.sync();

            const cuda::DmaCopy bad_dst{nullptr, pageable.data(), 16};
            const cuda::DmaCopy bad_src{d_dst.data(), nullptr, 16};
            SEPPIA_TEST_THROWS(batch.copy_async(std::span(&bad_dst, 1), ctx.stream.get()),
                               std::invalid_argument);
            SEPPIA_TEST_THROWS(batch.copy_async(std::span(&bad_src, 1), ctx.stream.get()),
                               std::invalid_argument);
        }

        {
            perf::state().reset();
            cuda::DmaBatch fail_batch;
            fail_batch.force_batch_failure_for_test(true);
            const cuda::DmaCopy op{d_dst.data(), moved_assign.data(), k_slot_bytes};
            for (int r = 0; r < 10; ++r) {
                fail_batch.copy_async(std::span(&op, 1), ctx.stream.get());
            }
            ctx.sync();
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
            SEPPIA_TEST_CHECK(fail_batch.is_batch_disabled());
            SEPPIA_TEST_EQ(test::perf_engine_note_count("dma_batch_fallback"), std::size_t{1});
            perf::state().reset_request();
            SEPPIA_TEST_EQ(test::perf_engine_note_count("dma_batch_fallback"), std::size_t{1});
#else
            SEPPIA_TEST_EQ(test::perf_engine_note_count("dma_batch_fallback"), std::size_t{0});
#endif
        }

        {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            d_dst.zero_async(ctx.stream.get());
            ctx.sync();
            CUDA_CHECK(cudaStreamBeginCapture(ctx.stream.get(), cudaStreamCaptureModeThreadLocal));
            const cuda::DmaCopy op{d_dst.data(), moved_assign.data(), k_slot_bytes};
            batch.copy_async(std::span(&op, 1), ctx.stream.get());
            CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream.get()));
            ctx.sync();
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));

            std::vector<uint8_t> got(k_slot_bytes, 0);
            CUDA_CHECK(cudaMemcpy(got.data(), d_dst.data(), k_slot_bytes, cudaMemcpyDeviceToHost));
            SEPPIA_TEST_CHECK(std::memcmp(got.data(), moved_assign.data(), k_slot_bytes) == 0);
        }
    }
    vram.check_clean("core_dma_batch_ops");
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("core_dma_batch", [fast] {
        test_prewarm_and_snapshot_concurrent(fast);
        test_dma_batch_and_pinned_freshness();
    });
}
