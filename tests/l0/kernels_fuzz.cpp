#include "l0_common.h"

#include "core/os.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "models/common/nvfp4_reorder.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace blas = seppia::kernels::blas;
namespace dense = seppia::kernels::dense;
namespace kq = seppia::kernels;

namespace {

constexpr uint64_t k_default_fuzz_seed = 0x5E991A01ULL;

uint64_t resolve_fuzz_seed() {
    const std::string env = os::env_var("SEPPIA_FUZZ_SEED");
    if (env.empty()) return k_default_fuzz_seed;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(env.c_str(), &end, 0);
    if (end == env.c_str() || *end != '\0' || parsed == 0) return k_default_fuzz_seed;
    return static_cast<uint64_t>(parsed);
}

DeviceArray<uint8_t> upload_scales(const std::vector<float>& row_scales) {
    std::vector<uint8_t> sb(row_scales.size() * sizeof(float));
    std::memcpy(sb.data(), row_scales.data(), sb.size());
    return DeviceArray<uint8_t>(sb);
}

struct SnappedDense {
    int rows = 0;
    int cols = 0;
    weights::DenseFormat fmt = weights::DenseFormat::bf16;
    std::vector<double> ref_vals;
    std::optional<DeviceArray<uint8_t>> data;
    std::optional<DeviceArray<uint8_t>> scales;

    weights::Dense desc() const noexcept {
        weights::Dense d{};
        d.data = data->get();
        d.scales = scales ? scales->get() : nullptr;
        d.rows = rows;
        d.cols = cols;
        d.format = fmt;
        return d;
    }

    double dot(int r, const float* x) const noexcept {
        double s = 0.0;
        const double* row = &ref_vals[static_cast<std::size_t>(r) * cols];
        for (int k = 0; k < cols; ++k) s += row[k] * static_cast<double>(x[k]);
        return s;
    }
};

SnappedDense make_snapped_dense(Rng& rng, int rows, int cols, weights::DenseFormat fmt) {
    SnappedDense m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    m.ref_vals.assign(static_cast<std::size_t>(rows) * cols, 0.0);

    if (fmt == weights::DenseFormat::int8) {
        std::vector<uint8_t> codes(static_cast<std::size_t>(rows) * cols, 0u);
        std::vector<float> row_scales(static_cast<std::size_t>(rows), 0.0f);
        for (int r = 0; r < rows; ++r) {
            row_scales[r] = static_cast<float>(0.015625 * (1 + (rng.next() % 4)));
            for (int k = 0; k < cols; k += 4) {
                int q[4] = {0, 0, 0, 0};
                for (int j = 0; j < 4; ++j) {
                    if ((rng.next() % 5) == 0) {
                        q[j] = static_cast<int>(rng.next() % 17) - 8;
                    }
                    m.ref_vals[static_cast<std::size_t>(r) * cols + k + j] =
                        static_cast<double>(q[j]) * static_cast<double>(row_scales[r]);
                }
                pack_int8_sm(q, &codes[static_cast<std::size_t>(r) * cols + k]);
            }
        }
        m.data.emplace(codes);
        m.scales = upload_scales(row_scales);
        return m;
    }

    if (fmt == weights::DenseFormat::fp8) {
        std::vector<uint8_t> codes(static_cast<std::size_t>(rows) * cols, 0u);
        std::vector<float> row_scales(static_cast<std::size_t>(rows), 0.0f);
        for (int r = 0; r < rows; ++r) {
            row_scales[r] = static_cast<float>(0.03125 * (1 + (rng.next() % 4)));
            for (int k = 0; k < cols; ++k) {
                uint8_t c = 0;
                if ((rng.next() % 5) == 0) {
                    const float grid_v = static_cast<float>(static_cast<int>(rng.next() % 9) - 4) * 0.5f;
                    c = f32_to_e4m3(grid_v);
                }
                codes[static_cast<std::size_t>(r) * cols + k] = c;
                m.ref_vals[static_cast<std::size_t>(r) * cols + k] =
                    static_cast<double>(fp8_e4m3_to_f32(c)) * static_cast<double>(row_scales[r]);
            }
        }
        m.data.emplace(codes);
        m.scales = upload_scales(row_scales);
        return m;
    }

    const weights::Storage st =
        (fmt == weights::DenseFormat::q4_k) ? weights::Storage::q4_k : weights::Storage::q6_k;
    const std::size_t row_bytes = weights::storage_bytes(st, static_cast<std::size_t>(cols)).value();
    std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * row_bytes, 0u);
    std::vector<float> tmp(static_cast<std::size_t>(cols), 0.0f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
        if (fmt == weights::DenseFormat::q4_k) {
            for (int b = 0; b < cols / 256; ++b) {
                kq::BlockQ4_K blk{};
                blk.d = f32_to_f16(0.03125f);
                blk.dmin = f32_to_f16(0.015625f);
                for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>((rng.next() % 3) == 0 ? (rng.next() & 0x3Fu) : 0u);
                for (uint8_t& q : blk.qs) q = static_cast<uint8_t>((rng.next() % 3) == 0 ? (rng.next() & 0xFFu) : 0u);
                std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
            }
        } else {
            for (int b = 0; b < cols / 256; ++b) {
                kq::BlockQ6_K blk{};
                blk.d = f32_to_f16(0.015625f);
                for (uint8_t& q : blk.ql) q = static_cast<uint8_t>((rng.next() % 3) == 0 ? (rng.next() & 0xFFu) : 0u);
                for (uint8_t& q : blk.qh) q = static_cast<uint8_t>((rng.next() % 3) == 0 ? (rng.next() & 0xFFu) : 0u);
                for (int8_t& sc : blk.scales) {
                    sc = static_cast<int8_t>((rng.next() % 2) == 0 ? (static_cast<int>(rng.next() % 25) - 12) : 0);
                }
                std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
            }
        }
        model::dequant_row_f32(st, rp, cols, tmp.data());
        for (int k = 0; k < cols; ++k) {
            m.ref_vals[static_cast<std::size_t>(r) * cols + k] = static_cast<double>(tmp[k]);
        }
    }
    m.data.emplace(raw);
    return m;
}

std::vector<float> make_snapped_sparse_x(Rng& rng, int m, int cols) {
    std::vector<float> x(static_cast<std::size_t>(m) * cols, 0.0f);
    for (float& v : x) {
        if ((rng.next() % 4) == 0) {
            const int q = static_cast<int>(rng.next() % 17) - 8;
            v = round_bf16_f32(static_cast<float>(q) * 0.25f);
        }
    }
    return x;
}

void run_quant_fuzz(const GpuContext& ctx, Rng& rng) {
    constexpr std::array<int, 10> k_m_pool = {1, 2, 3, 7, 8, 9, 15, 16, 31, 33};
    constexpr std::array<int, 6> k_n_pool = {16, 48, 80, 128, 192, 320};
    constexpr std::array<int, 4> k_k_pool = {256, 512, 768, 1024};

    std::vector<weights::DenseFormat> fmts = {
        weights::DenseFormat::q4_k,
        weights::DenseFormat::q6_k,
        weights::DenseFormat::int8,
    };
    if (ctx.facts.has_fp8) fmts.push_back(weights::DenseFormat::fp8);

    int cases_checked = 0;
    for (int trial = 0; trial < 36; ++trial) {
        const weights::DenseFormat fmt = fmts[static_cast<std::size_t>(trial) % fmts.size()];
        const int m = k_m_pool[static_cast<std::size_t>(rng.next()) % k_m_pool.size()];
        const int n = k_n_pool[static_cast<std::size_t>(rng.next()) % k_n_pool.size()];
        const int k = k_k_pool[static_cast<std::size_t>(rng.next()) % k_k_pool.size()];

        const SnappedDense w = make_snapped_dense(rng, n, k, fmt);
        const std::vector<float> x_host = make_snapped_sparse_x(rng, m, k);
        DeviceArray<uint16_t> x_dev(to_bf16(x_host));

        std::vector<double> ref(static_cast<std::size_t>(m) * n, 0.0);
        for (int mi = 0; mi < m; ++mi) {
            for (int r = 0; r < n; ++r) {
                ref[static_cast<std::size_t>(mi) * n + r] =
                    w.dot(r, &x_host[static_cast<std::size_t>(mi) * k]);
            }
        }

        SEPPIA_TEST_CHECK(rms(ref) > 0.05);

        auto check_out = [&](const std::vector<float>& got, double rel_bar, double abs_bar) {
            const double rl2 = rel_l2(got, ref);
            const double mabs = max_abs(got, ref);
            SEPPIA_TEST_CHECK(rl2 <= rel_bar || mabs <= abs_bar);
        };

        if (m <= dense::k_max_decode_m && dense::supports_gemv(w.desc(), m)) {
            DeviceArray<float> out_dev(static_cast<std::size_t>(m) * n);
            out_dev.poison_nan(ctx.stream.get());
            dense::gemv(x_dev.get(), m, k, w.desc(), out_dev.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            ctx.sync();
            const bool is_dp4a = (fmt == weights::DenseFormat::q4_k || fmt == weights::DenseFormat::q6_k);
            check_out(out_dev.download(), is_dp4a ? 0.04 : 0.015, is_dp4a ? 0.03 : 0.015);
            ++cases_checked;
        } else if (dense::supports_small_gemm_q8(w.desc(), m)) {
            const std::size_t ws_bytes = dense::small_gemm_q8_scratch_bytes(m, k);
            DeviceArray<uint8_t> ws_dev(ws_bytes);
            ws_dev.poison(0xFF, ctx.stream.get());
            DeviceArray<uint16_t> out_dev(static_cast<std::size_t>(m) * n);
            out_dev.poison_nan(ctx.stream.get());
            dense::small_gemm_bf16(x_dev.get(), m, k, w.desc(), out_dev.get(), ws_dev.get(),
                                   ws_dev.bytes(), false, ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();
            check_out(bf16_download(out_dev), 0.04, 0.03);
            ++cases_checked;
        } else {
            DeviceArray<uint16_t> deq_dev(static_cast<std::size_t>(n) * k);
            deq_dev.poison_nan(ctx.stream.get());
            dense::dequant_rows(w.desc(), deq_dev.get(), ctx.stream.get());
            DeviceArray<uint8_t> blas_ws(blas::k_default_workspace_bytes);
            DeviceArray<float> out_dev(static_cast<std::size_t>(m) * n);
            out_dev.poison_nan(ctx.stream.get());
            blas::bf16_gemm(x_dev.get(), k, deq_dev.get(), k, out_dev.get(), n, true, m, n, k,
                            blas_ws.get(), blas_ws.bytes(), ctx.stream.get(),
                            ctx.paths.prefill_gemm, ctx.facts.sms);
            ctx.sync();
            check_out(out_dev.download(), 0.02, 0.015);
            ++cases_checked;
        }
    }
    std::printf("PASS kernels_fuzz part A: %d snapped-grid sparse quant cases verified\n",
                cases_checked);
}

struct GemmShape {
    const char* tag;
    int m;
    int n;
    int k;
    bool y_f32;
};

void run_cublaslt_sweep(const GpuContext& ctx, Rng& rng) {
    constexpr std::array<GemmShape, 18> k_bf16_shapes = {{
        {"dflash2_head_m7", 7, 16384, 2304, true},
        {"dflash2_head_m15", 15, 16384, 2048, true},
        {"dflash2_sel_m7", 7, 256, 2304, false},
        {"dflash2_qkv_m8", 8, 3072, 2304, false},
        {"dflash2_mlp_m8", 8, 6144, 2304, false},
        {"inkling2_wproj_m64", 64, 8664, 2304, false},
        {"inkling2_wo_m128", 128, 2304, 3072, false},
        {"inkling2_router_m256", 256, 128, 2304, true},
        {"qwen4_qsa_qkv_m128", 128, 9216, 2048, false},
        {"qwen4_qsa_o_m128", 128, 2048, 4096, false},
        {"qwen4_gdn_qkvz_m64", 64, 12288, 2048, false},
        {"qwen4_gdn_out_m64", 64, 2048, 4096, false},
        {"qwen4_hc_down_m256", 256, 256, 8192, false},
        {"qwen4_hc_up_m256", 256, 8192, 256, false},
        {"qwen4_router_m128", 128, 256, 2048, true},
        {"mtp_eh_m16", 16, 2048, 4096, false},
        {"vision_qkv_m196", 196, 3456, 1152, false},
        {"vision_mlp_m256", 256, 4304, 1152, false},
    }};

    DeviceArray<uint8_t> ws(blas::k_default_workspace_bytes);
    int max_x_bf16 = 0;
    int max_w_bf16 = 0;
    int max_y_elems = 0;
    for (const GemmShape& s : k_bf16_shapes) {
        max_x_bf16 = std::max(max_x_bf16, s.m * s.k);
        max_w_bf16 = std::max(max_w_bf16, s.n * s.k);
        max_y_elems = std::max(max_y_elems, s.m * s.n);
    }

    const std::vector<float> x_host = randn_bf16(rng, static_cast<std::size_t>(max_x_bf16), 0.25);
    const std::vector<float> w_host = randn_bf16(rng, static_cast<std::size_t>(max_w_bf16), 0.125);
    DeviceArray<uint16_t> x_bf16(to_bf16(x_host));
    DeviceArray<uint16_t> w_bf16(to_bf16(w_host));
    DeviceArray<uint16_t> y_bf16(static_cast<std::size_t>(max_y_elems));
    DeviceArray<float> y_f32(static_cast<std::size_t>(max_y_elems));

    auto read_y_elem = [&](bool y_f32_flag, std::size_t idx) -> float {
        if (y_f32_flag) {
            float v = 0.0f;
            CUDA_CHECK(cudaMemcpy(&v, y_f32.get() + idx, sizeof(float), cudaMemcpyDeviceToHost));
            return v;
        }
        uint16_t u = 0;
        CUDA_CHECK(cudaMemcpy(&u, y_bf16.get() + idx, sizeof(uint16_t), cudaMemcpyDeviceToHost));
        return bf16_to_f32(u);
    };

    perf::state().reset();
    for (const GemmShape& s : k_bf16_shapes) {
        if (s.y_f32) y_f32.poison_nan(ctx.stream.get());
        else y_bf16.poison_nan(ctx.stream.get());
        blas::bf16_gemm(x_bf16.get(), s.k, w_bf16.get(), s.k,
                        s.y_f32 ? static_cast<void*>(y_f32.get()) : static_cast<void*>(y_bf16.get()),
                        s.n, s.y_f32, s.m, s.n, s.k, ws.get(), ws.bytes(), ctx.stream.get(),
                        ctx.paths.prefill_gemm, ctx.facts.sms);
        ctx.sync();
        const double tol = s.y_f32 ? 0.02 : 0.03;
        for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
            const float got_v = read_y_elem(s.y_f32, static_cast<std::size_t>(pos.first) * s.n + pos.second);
            double ref_v = 0.0;
            const std::size_t x_off = static_cast<std::size_t>(pos.first) * s.k;
            const std::size_t w_off = static_cast<std::size_t>(pos.second) * s.k;
            for (int k = 0; k < s.k; ++k) ref_v += static_cast<double>(x_host[x_off + k]) * w_host[w_off + k];
            SEPPIA_TEST_CHECK(std::isfinite(got_v));
            SEPPIA_TEST_CHECK(std::fabs(static_cast<double>(got_v) - ref_v) <= tol * std::fabs(ref_v) + tol);
        }
    }

    constexpr std::array<GemmShape, 4> k_quant_gemm_shapes = {{
        {"qwen4_prefill_256", 256, 2048, 2048, false},
        {"qwen4_prefill_128", 128, 4096, 2048, false},
        {"inkling2_prefill_256", 256, 2304, 2304, false},
        {"qwen4_hc_256", 256, 256, 8192, false},
    }};
    std::size_t max_qx = 0;
    std::size_t max_qw = 0;
    std::size_t max_qy = 0;
    for (const GemmShape& s : k_quant_gemm_shapes) {
        max_qx = std::max(max_qx, static_cast<std::size_t>(s.m) * s.k);
        max_qw = std::max(max_qw, static_cast<std::size_t>(s.n) * s.k);
        max_qy = std::max(max_qy, static_cast<std::size_t>(s.m) * s.n);
    }

    int fp8_checked = 0;
    int int8_checked = 0;
    if (ctx.facts.has_fp8) {
        std::vector<uint8_t> x_fp8_h(max_qx);
        std::vector<uint8_t> w_fp8_h(max_qw);
        for (uint8_t& c : x_fp8_h) c = f32_to_e4m3(static_cast<float>(rng.uniform(-1.0, 1.0)));
        for (uint8_t& c : w_fp8_h) c = f32_to_e4m3(static_cast<float>(rng.uniform(-0.5, 0.5)));
        DeviceArray<uint8_t> x_fp8(x_fp8_h);
        DeviceArray<uint8_t> w_fp8(w_fp8_h);
        for (const GemmShape& s : k_quant_gemm_shapes) {
            y_bf16.poison_nan(ctx.stream.get());
            const bool ok = blas::fp8_gemm(x_fp8.get(), s.k, w_fp8.get(), s.k, y_bf16.get(), s.n,
                                           false, s.m, s.n, s.k, true, ws.get(), ws.bytes(),
                                           ctx.stream.get(), ctx.paths.prefill_gemm, ctx.facts.sms);
            SEPPIA_TEST_CHECK(ok);
            ctx.sync();
            for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
                const float got_v = read_y_elem(false, static_cast<std::size_t>(pos.first) * s.n + pos.second);
                double ref_v = 0.0;
                const std::size_t x_off = static_cast<std::size_t>(pos.first) * s.k;
                const std::size_t w_off = static_cast<std::size_t>(pos.second) * s.k;
                for (int k = 0; k < s.k; ++k) {
                    ref_v += static_cast<double>(fp8_e4m3_to_f32(x_fp8_h[x_off + k])) *
                             static_cast<double>(fp8_e4m3_to_f32(w_fp8_h[w_off + k]));
                }
                SEPPIA_TEST_CHECK(std::isfinite(got_v));
                SEPPIA_TEST_CHECK(std::fabs(static_cast<double>(got_v) - ref_v) <=
                                  0.04 * std::fabs(ref_v) + 0.25);
            }
            ++fp8_checked;
        }
    }

    {
        std::vector<int8_t> x_i8_h(max_qx);
        std::vector<int8_t> w_i8_h(max_qw);
        for (int8_t& c : x_i8_h) c = static_cast<int8_t>(static_cast<int>(rng.next() % 17) - 8);
        for (int8_t& c : w_i8_h) c = static_cast<int8_t>(static_cast<int>(rng.next() % 17) - 8);
        DeviceArray<int8_t> x_i8(x_i8_h);
        DeviceArray<int8_t> w_i8(w_i8_h);
        DeviceArray<int32_t> y_i32(max_qy);
        for (const GemmShape& s : k_quant_gemm_shapes) {
            y_i32.poison(0xFF, ctx.stream.get());
            const bool ok = blas::int8_gemm(x_i8.get(), s.k, w_i8.get(), s.k, y_i32.get(), s.n,
                                            s.m, s.n, s.k, ws.get(), ws.bytes(), ctx.stream.get(),
                                            ctx.paths.prefill_gemm, ctx.facts.sms);
            SEPPIA_TEST_CHECK(ok);
            ctx.sync();
            for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
                int32_t sample_i32 = 0;
                const std::size_t y_idx = static_cast<std::size_t>(pos.first) * s.n + pos.second;
                CUDA_CHECK(cudaMemcpy(&sample_i32, y_i32.get() + y_idx, sizeof(int32_t),
                                      cudaMemcpyDeviceToHost));
                int32_t ref_v = 0;
                const std::size_t x_off = static_cast<std::size_t>(pos.first) * s.k;
                const std::size_t w_off = static_cast<std::size_t>(pos.second) * s.k;
                for (int k = 0; k < s.k; ++k) ref_v += static_cast<int32_t>(x_i8_h[x_off + k]) * w_i8_h[w_off + k];
                SEPPIA_TEST_EQ(sample_i32, ref_v);
            }
            ++int8_checked;
        }
    }

    SEPPIA_TEST_EQ(test::perf_note_count("uncached_lt"), std::size_t{0});
    std::printf("PASS kernels_fuzz part B: cuBLASLt sweep (bf16=%zu, fp8=%d, int8=%d, sm_%d%d)\n",
                k_bf16_shapes.size(), fp8_checked, int8_checked, ctx.facts.cc_major,
                ctx.facts.cc_minor);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    const uint64_t seed = resolve_fuzz_seed();
    std::printf("INFO kernels_fuzz: seed=0x%016llx (override with SEPPIA_FUZZ_SEED)\n",
                static_cast<unsigned long long>(seed));
    return seppia::test::run("kernels_fuzz", [seed] {
        GpuContext ctx;
        Rng rng(seed);
        run_quant_fuzz(ctx, rng);
        run_cublaslt_sweep(ctx, rng);
    });
}
