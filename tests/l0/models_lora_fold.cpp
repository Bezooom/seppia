#include "core/arena.h"
#include "core/memory.h"
#include "core/convert.h"
#include "l0_common.h"
#include "lora/lora.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

std::vector<uint16_t> rand_bf16_bits(Rng& rng, std::size_t n, double scale = 0.5) {
    return to_bf16(randn(rng, n, scale));
}

std::vector<double> bits_to_f64(const std::vector<uint16_t>& v) {
    return to_f64(bf16_to_f32_vec(v));
}

void cpu_fold_lora(std::vector<double>& ref, int cols, const std::vector<uint16_t>& a,
                   const std::vector<uint16_t>& b, int rank, int out_rows, int row_offset,
                   float scale) {
    for (int r = 0; r < out_rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double acc = 0.0;
            for (int k = 0; k < rank; ++k) {
                acc += static_cast<double>(bf16_to_f32(b[static_cast<std::size_t>(r) * rank + k])) *
                       static_cast<double>(bf16_to_f32(a[static_cast<std::size_t>(k) * cols + c]));
            }
            const std::size_t idx = static_cast<std::size_t>(row_offset + r) * cols + c;
            ref[idx] += static_cast<double>(scale) * acc;
        }
    }
}

void cpu_fold_kron(std::vector<double>& ref, int cols, const std::vector<uint16_t>& w1,
                   const std::vector<uint16_t>& w2, int r1, int c1, int r2, int c2,
                   bool swap_halves, int row_offset, float scale) {
    const int eff_rows = r1 * r2;
    const int row_shift = swap_halves ? (eff_rows / 2) : 0;
    for (int r = 0; r < eff_rows; ++r) {
        const int src_row =
            r < eff_rows - row_shift ? (r + row_shift) : (r - (eff_rows - row_shift));
        for (int c = 0; c < cols; ++c) {
            const double v =
                static_cast<double>(bf16_to_f32(w1[static_cast<std::size_t>(src_row / r2) * c1 + c / c2])) *
                static_cast<double>(bf16_to_f32(w2[static_cast<std::size_t>(src_row % r2) * c2 + c % c2]));
            const std::size_t idx = static_cast<std::size_t>(row_offset + r) * cols + c;
            ref[idx] += static_cast<double>(scale) * v;
        }
    }
}

double check_err(const std::vector<float>& got, const std::vector<double>& ref, double rel_tol,
                 const char* label) {
    double max_err = 0.0;
    double peak = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
        peak = std::max(peak, std::fabs(ref[i]));
    }
    const double bound = std::max(1e-3, peak * rel_tol);
    std::printf("  %s: max_abs=%.4g bound=%.4g peak=%.4g\n", label, max_err, bound, peak);
    SEPPIA_TEST_CHECK(max_err <= bound);
    return max_err;
}

void test_lora_ranks(Rng& rng, const GpuContext& gpu, void* scratch, std::size_t scratch_bytes) {
    const int ranks[] = {1, 8, 37, 40};
    for (const int rank : ranks) {
        const int rows = 96;
        const int cols = 256;
        const float scale = 1.25f;
        const auto w_bf = rand_bf16_bits(rng, static_cast<std::size_t>(rows) * cols, 0.5);
        const auto w_f32 = randn(rng, static_cast<std::size_t>(rows) * cols, 0.5);
        const auto a = rand_bf16_bits(rng, static_cast<std::size_t>(rank) * cols, 0.25);
        const auto b = rand_bf16_bits(rng, static_cast<std::size_t>(rows) * rank, 0.25);

        std::vector<double> ref_bf = bits_to_f64(w_bf);
        std::vector<double> ref_f32(w_f32.begin(), w_f32.end());
        cpu_fold_lora(ref_bf, cols, a, b, rank, rows, 0, scale);
        cpu_fold_lora(ref_f32, cols, a, b, rank, rows, 0, scale);

        DeviceArray<uint16_t> dw_bf(w_bf);
        DeviceArray<float> dw_f32(w_f32);
        DeviceArray<uint16_t> da(a);
        DeviceArray<uint16_t> db(b);
        const lora::Factors f =
            lora::Factors::make_lora(da.get(), db.get(), rank, rows, scale, scale, 1.0f);

        lora::fold_bf16(dw_bf.get(), rows, cols, std::span<const lora::Factors>(&f, 1),
                        gpu.stream.get(), scratch, scratch_bytes);
        lora::fold_f32(dw_f32.get(), rows, cols, std::span<const lora::Factors>(&f, 1),
                       gpu.stream.get(), scratch, scratch_bytes);
        gpu.sync();

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "lora_bf16 r=%d", rank);
        check_err(bf16_download(dw_bf), ref_bf, 1.0 / 64.0, lbl);
        std::snprintf(lbl, sizeof(lbl), "lora_f32  r=%d", rank);
        check_err(dw_f32.download(), ref_f32, 1.0 / 64.0, lbl);
    }
}

void test_stacking_and_row_offset(Rng& rng, const GpuContext& gpu, void* scratch,
                                  std::size_t scratch_bytes) {
    const int rows = 128;
    const int cols = 256;
    const auto w_bf = rand_bf16_bits(rng, static_cast<std::size_t>(rows) * cols, 0.5);
    const auto a1 = rand_bf16_bits(rng, static_cast<std::size_t>(8) * cols, 0.25);
    const auto b1 = rand_bf16_bits(rng, static_cast<std::size_t>(48) * 8, 0.25);
    const auto a2 = rand_bf16_bits(rng, static_cast<std::size_t>(16) * cols, 0.25);
    const auto b2 = rand_bf16_bits(rng, static_cast<std::size_t>(48) * 16, 0.25);

    std::vector<double> ref = bits_to_f64(w_bf);
    cpu_fold_lora(ref, cols, a1, b1, 8, 48, 16, 0.75f);
    cpu_fold_lora(ref, cols, a2, b2, 16, 48, 64, -0.5f);

    DeviceArray<uint16_t> dw(w_bf);
    DeviceArray<uint16_t> da1(a1), db1(b1), da2(a2), db2(b2);
    const lora::Factors factors[2] = {
        lora::Factors::make_lora(da1.get(), db1.get(), 8, 48, 0.75f, 0.75f, 1.0f, 16),
        lora::Factors::make_lora(da2.get(), db2.get(), 16, 48, -0.5f, -0.5f, 1.0f, 64),
    };
    lora::fold_bf16(dw.get(), rows, cols, factors, gpu.stream.get(), scratch, scratch_bytes);
    gpu.sync();

    const std::vector<uint16_t> got_bits = dw.download();
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < cols; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
            SEPPIA_TEST_EQ(got_bits[idx], w_bf[idx]);
        }
    }
    for (int r = 112; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
            SEPPIA_TEST_EQ(got_bits[idx], w_bf[idx]);
        }
    }
    check_err(bf16_to_f32_vec(got_bits), ref, 1.0 / 64.0, "multi_factor_row_offset");
}

void test_kron_and_small_strip(Rng& rng, const GpuContext& gpu) {
    const int r1 = 6;
    const int c1 = 8;
    const int r2 = 8;
    const int c2 = 16;
    const int rows = r1 * r2;
    const int cols = c1 * c2;
    const float scale = 0.8f;

    const auto w_bf = rand_bf16_bits(rng, static_cast<std::size_t>(rows) * cols, 0.5);
    const auto w1 = rand_bf16_bits(rng, static_cast<std::size_t>(r1) * c1, 0.4);
    const auto w2 = rand_bf16_bits(rng, static_cast<std::size_t>(r2) * c2, 0.4);

    std::vector<double> ref = bits_to_f64(w_bf);
    cpu_fold_kron(ref, cols, w1, w2, r1, c1, r2, c2, true, 0, scale);

    DeviceArray<uint16_t> dw(w_bf), dw1(w1), dw2(w2);
    const lora::Factors f =
        lora::Factors::make_kron(dw1.get(), dw2.get(), r1, c1, r2, c2, true, scale, scale, 1.0f);

    cuda::Arena tiny_scratch(std::size_t{8} * static_cast<std::size_t>(cols) * sizeof(uint16_t));
    lora::fold_bf16(dw.get(), rows, cols, std::span<const lora::Factors>(&f, 1), gpu.stream.get(),
                    tiny_scratch.data(), tiny_scratch.capacity_bytes());
    gpu.sync();
    check_err(bf16_download(dw), ref, 1.0 / 64.0, "kron_swap_small_strip");
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("models_lora_fold", [] {
        GpuContext gpu;
        Rng rng(0x10a455ULL);
        cuda::Arena scratch(std::size_t{8} << 20);
        test_lora_ranks(rng, gpu, scratch.data(), scratch.capacity_bytes());
        test_stacking_and_row_offset(rng, gpu, scratch.data(), scratch.capacity_bytes());
        test_kron_and_small_strip(rng, gpu);
    });
}
