#include "core/arena.h"
#include "core/convert.h"
#include "core/heap.h"
#include "l0_common.h"
#include "models/nemochonk/internal.h"
#include "models/nemochonk/load.h"
#include "nn/ctx.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace nc = seppia::models::nemochonk;

template <class T>
cuda::DeviceBuffer upload(const std::vector<T>& v) {
    cuda::DeviceBuffer buf(v.size() * sizeof(T));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(buf.data(), v.data(), buf.bytes(), cudaMemcpyHostToDevice));
    return buf;
}

void test_step_graph_key_and_io_fallback() {
    nc::StepGraphKey k1{};
    k1.bucket_rows = 1;
    k1.bucket_slots = 1;
    k1.head_kind = nc::StepHeadKind::dense_logits;
    k1.step_kind = nc::StepKind::linear_decode;
    k1.flags = static_cast<uint16_t>(nc::k_step_paged_kv);

    nc::StepGraphKey k2 = k1;
    SEPPIA_TEST_CHECK(k1 == k2);
    k2.flags |= static_cast<uint16_t>(nc::k_step_sparse_dsa);
    SEPPIA_TEST_CHECK(!(k1 == k2));
    k2 = k1;
    k2.step_kind = nc::StepKind::mtp_propose;
    k2.mtp_steps = 3;
    SEPPIA_TEST_CHECK(!(k1 == k2));

    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(1), 1);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(3), 4);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(8), 8);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(12), 16);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(20), 20);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(24), 24);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(32), 32);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(48), 48);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(50), 64);

    nc::StepIoBuffer buf;
    buf.allocate(false);
    SEPPIA_TEST_CHECK(buf.in_host() != nullptr && buf.out_host() != nullptr);
    buf.in_host()->tokens[0] = 42;
    SEPPIA_TEST_EQ(buf.in_host()->tokens[0], 42);

    nc::StepIoBuffer fb;
    fb.allocate(true);
    SEPPIA_TEST_CHECK(!fb.is_mapped);
    SEPPIA_TEST_CHECK(fb.in_host() != nullptr && fb.out_host() != nullptr);
    SEPPIA_TEST_CHECK(fb.in_mapped_dev() == nullptr);
    fb.in_host()->pos[0] = 123;
    SEPPIA_TEST_EQ(fb.in_host()->pos[0], 123);
}

void test_stacked_proj_group_equivalence(bool fast_mode, const GpuContext& gpu) {
    Rng rng(404);
    const gpu::Facts& facts = gpu.facts;
    const gpu::Paths& paths = gpu.paths;
    const Stream stream = gpu.stream.get();
    const int cols = 256;
    const std::array<int, 4> slice_rows{64, 128, 64, 32};
    std::vector<std::vector<uint16_t>> host_w(slice_rows.size());
    std::vector<cuda::DeviceBuffer> dev_w;
    std::vector<std::pair<weights::Dense, bool>> items;
    std::vector<std::vector<uint8_t>> dummy_scales(slice_rows.size());

    for (std::size_t i = 0; i < slice_rows.size(); ++i) {
        host_w[i].resize(static_cast<std::size_t>(slice_rows[i]) * cols);
        for (uint16_t& v : host_w[i]) v = seppia::f32_to_bf16(static_cast<float>(0.1 * rng.normal()));
        dev_w.push_back(upload(host_w[i]));
        weights::Dense d{dev_w.back().data(), nullptr, nullptr, nullptr, slice_rows[i], cols, 0,
                         weights::DenseFormat::bf16};
        items.emplace_back(d, i == 2);
    }

    cuda::Heap heap = cuda::Heap::make_fallback();
    const nc::StackedProjGroup grp =
        nc::build_stacked_proj_group(heap, items, dummy_scales, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    SEPPIA_TEST_EQ(grp.runs.size(), std::size_t{3});

    const std::vector<int> row_counts = fast_mode ? std::vector<int>{1, 4} : std::vector<int>{1, 4, 16};
    for (int rows : row_counts) {
        std::vector<uint16_t> host_x(static_cast<std::size_t>(rows) * cols);
        for (uint16_t& v : host_x) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
        auto d_x = upload(host_x);
        nn::Tensor<const __nv_bfloat16> tx{static_cast<const __nv_bfloat16*>(d_x.data()), rows,
                                           cols};

        std::array<__nv_bfloat16*, 4> outs{};
        nn::Ctx meas = nn::Ctx::measure();
        grp.forward(meas, tx, facts, paths, outs, 2);
        cuda::Arena arena(std::max<std::size_t>(meas.total_bytes(), 4096));
        nn::Ctx c = nn::Ctx::over(arena.data(), arena.capacity_bytes(), stream);
        grp.forward(c, tx, facts, paths, outs, 2);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        for (std::size_t s = 0; s < slice_rows.size(); ++s) {
            const int sr = slice_rows[s];
            std::vector<uint16_t> got(static_cast<std::size_t>(rows) * sr);
            const int row_stride = (rows > 1 && s < 2) ? (slice_rows[0] + slice_rows[1]) : sr;
            if (row_stride == sr) {
                CUDA_CHECK(cudaMemcpy(got.data(), outs[s], got.size() * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost));
            } else {
                CUDA_CHECK(cudaMemcpy2D(got.data(), static_cast<std::size_t>(sr) * sizeof(uint16_t),
                                        outs[s],
                                        static_cast<std::size_t>(row_stride) * sizeof(uint16_t),
                                        static_cast<std::size_t>(sr) * sizeof(uint16_t),
                                        static_cast<std::size_t>(rows), cudaMemcpyDeviceToHost));
            }

            for (int r = 0; r < rows; ++r) {
                for (int o = 0; o < sr; ++o) {
                    double acc = 0.0;
                    for (int k = 0; k < cols; ++k) {
                        acc += static_cast<double>(
                                   seppia::bf16_to_f32(host_x[static_cast<std::size_t>(r) * cols + k])) *
                               static_cast<double>(
                                   seppia::bf16_to_f32(host_w[s][static_cast<std::size_t>(o) * cols + k]));
                    }
                    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got[static_cast<std::size_t>(r) * sr + o]),
                                     static_cast<float>(acc), 5e-2f);
                }
            }
        }
    }
}

void test_stacked_proj_group_q8_0_equivalence(const GpuContext& gpu) {
    Rng rng(505);
    const gpu::Facts& facts = gpu.facts;
    const gpu::Paths& paths = gpu.paths;
    const Stream stream = gpu.stream.get();
    const int cols = 256;
    const int n_blks = cols / 32;
    const std::array<int, 3> slice_rows{32, 64, 16};
    std::vector<cuda::DeviceBuffer> dev_qs;
    std::vector<cuda::DeviceBuffer> dev_ds;
    std::vector<std::pair<weights::Dense, bool>> items;
    std::vector<std::vector<uint8_t>> dummy_scales(slice_rows.size());

    for (std::size_t i = 0; i < slice_rows.size(); ++i) {
        std::vector<int8_t> hq(static_cast<std::size_t>(slice_rows[i]) * cols);
        std::vector<uint16_t> hd(static_cast<std::size_t>(slice_rows[i]) * n_blks);
        for (int8_t& v : hq) v = static_cast<int8_t>(std::clamp(static_cast<int>(rng.normal() * 40.0), -127, 127));
        for (uint16_t& s : hd) s = seppia::f32_to_f16(0.01f * (1.0f + std::fabs(static_cast<float>(rng.normal()))));
        dev_qs.push_back(upload(hq));
        dev_ds.push_back(upload(hd));
        weights::Dense d{dev_qs.back().data(), dev_ds.back().data(), nullptr, nullptr,
                         slice_rows[i], cols, 0, weights::DenseFormat::q8_0};
        items.emplace_back(d, false);
    }

    cuda::Heap heap = cuda::Heap::make_fallback();
    const nc::StackedProjGroup grp =
        nc::build_stacked_proj_group(heap, items, dummy_scales, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    SEPPIA_TEST_EQ(grp.runs.size(), std::size_t{1});
    SEPPIA_TEST_EQ(grp.runs[0].rows, 112);

    std::vector<uint16_t> host_x(static_cast<std::size_t>(cols));
    for (uint16_t& v : host_x) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
    auto d_x = upload(host_x);
    nn::Tensor<const __nv_bfloat16> tx{static_cast<const __nv_bfloat16*>(d_x.data()), 1, cols};

    std::array<__nv_bfloat16*, 3> outs{};
    nn::Ctx meas = nn::Ctx::measure();
    grp.forward(meas, tx, facts, paths, outs, 0);
    cuda::Arena arena(std::max<std::size_t>(meas.total_bytes(), 4096));
    nn::Ctx c = nn::Ctx::over(arena.data(), arena.capacity_bytes(), stream);
    grp.forward(c, tx, facts, paths, outs, 0);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    for (std::size_t i = 0; i < slice_rows.size(); ++i) {
        const int sr = slice_rows[i];
        cuda::DeviceBuffer ref_dev(static_cast<std::size_t>(sr) * sizeof(uint16_t));
        nn::Linear lin{items[i].first, nullptr, &facts, &paths};
        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, tx, nn::Tensor<__nv_bfloat16>{static_cast<__nv_bfloat16*>(ref_dev.data()), 1, sr});
        cuda::Arena ra(std::max<std::size_t>(mc.total_bytes(), 4096));
        nn::Ctx rc = nn::Ctx::over(ra.data(), ra.capacity_bytes(), stream);
        lin.forward(rc, tx, nn::Tensor<__nv_bfloat16>{static_cast<__nv_bfloat16*>(ref_dev.data()), 1, sr});
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        std::vector<uint16_t> got(static_cast<std::size_t>(sr));
        std::vector<uint16_t> ref(static_cast<std::size_t>(sr));
        CUDA_CHECK(cudaMemcpy(got.data(), outs[i], got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref.data(), ref_dev.data(), ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int r = 0; r < sr; ++r) {
            SEPPIA_TEST_EQ(got[static_cast<std::size_t>(r)], ref[static_cast<std::size_t>(r)]);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("nemochonk_step_graph_and_mtp_rollback", [&] {
        GpuContext gpu;
        test_step_graph_key_and_io_fallback();
        test_stacked_proj_group_equivalence(fast_mode, gpu);
        test_stacked_proj_group_q8_0_equivalence(gpu);
    });
}
