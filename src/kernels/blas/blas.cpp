#include "kernels/blas/blas.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/memory.h"
#include "core/perf.h"
#include "core/stream.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace seppia::kernels::blas {
namespace {

inline constexpr std::size_t k_max_cached_algos = 1024;
inline constexpr int k_pinned_algo_id = 21;
inline constexpr int k_pinned_min_k = 1024;
inline constexpr int k_fp8_heuristic_candidates = 16;

void check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLASLt ") + what + " failed with status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

cublasLtHandle_t handle(int device_id) {
    struct PerDeviceHandles {
        std::mutex mu;
        std::unordered_map<int, cublasLtHandle_t> map;
        ~PerDeviceHandles() noexcept {
            for (const auto& [dev, h] : map) {
                if (h != nullptr) {
                    cuda::NothrowDeviceGuard guard(dev);
                    (void)cublasLtDestroy(h);
                }
            }
        }
    };
    static PerDeviceHandles handles;
    std::lock_guard lock(handles.mu);
    if (auto it = handles.map.find(device_id); it != handles.map.end()) return it->second;
    cuda::DeviceGuard guard(device_id);
    cublasLtHandle_t created = nullptr;
    check(cublasLtCreate(&created), "cublasLtCreate");
    handles.map.emplace(device_id, created);
    return created;
}

struct Gemm {
    const void* w = nullptr;
    const void* x = nullptr;
    void* y = nullptr;
    const void* w_scales = nullptr;
    const void* x_scales = nullptr;
    int m = 0;
    int n = 0;
    int k = 0;
    cudaDataType ab_type = CUDA_R_16BF;
    cudaDataType cd_type = CUDA_R_16BF;
    cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
    int64_t ldw = 0;
    int64_t ldx = 0;
    int64_t ldy = 0;
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
    bool fast_accum = false;
    bool trans_w = true;
    bool mxfp8_vec32 = false;
    gpu::PrefillGemmPath gemm_path = gpu::PrefillGemmPath::heuristic;
    int sms = 0;
};

struct Int8Pin {
    uint32_t tile = 0;
    uint32_t stages = 0;
    bool valid = false;
};

int device_cc(int device) {
    thread_local int cache[16] = {};
    if (device >= 0 && device < 16 && cache[device] != 0) return cache[device];
    int major = 0;
    int minor = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    const int cc = major * 10 + minor;
    if (device >= 0 && device < 16) cache[device] = cc;
    return cc;
}

int64_t tile_grid_count(int m, int n, int tm, int tn) noexcept {
    return static_cast<int64_t>((m + tm - 1) / tm) * static_cast<int64_t>((n + tn - 1) / tn);
}

Int8Pin pick_sm86_int8_pin(const Gemm& g) noexcept {
    if (g.k < k_pinned_min_k || g.ab_type != CUDA_R_8I) return {};
    const int64_t half_sms = static_cast<int64_t>(g.sms / 2);
    if (g.m >= 256 && g.n >= 256 && (g.sms <= 0 || tile_grid_count(g.m, g.n, 128, 128) > half_sms)) {
        return {CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_64x5, true};
    }
    if (g.m >= 128 && g.n >= 128 && (g.sms <= 0 || tile_grid_count(g.m, g.n, 128, 64) > half_sms)) {
        return {CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_64x6, true};
    }
    if (g.m >= 128 && (g.sms <= 0 || tile_grid_count(g.m, g.n, 64, 64) >= half_sms)) {
        return {CUBLASLT_MATMUL_TILE_64x64, CUBLASLT_MATMUL_STAGES_128x5, true};
    }
    return {};
}

struct Descs {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t w = nullptr;
    cublasLtMatrixLayout_t x = nullptr;
    cublasLtMatrixLayout_t y = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    Descs() = default;
    Descs(const Descs&) = delete;
    Descs& operator=(const Descs&) = delete;

    Descs(Descs&& o) noexcept
        : op(std::exchange(o.op, nullptr)),
          w(std::exchange(o.w, nullptr)),
          x(std::exchange(o.x, nullptr)),
          y(std::exchange(o.y, nullptr)),
          pref(std::exchange(o.pref, nullptr)) {}

    Descs& operator=(Descs&& o) noexcept {
        if (this != &o) {
            reset();
            op = std::exchange(o.op, nullptr);
            w = std::exchange(o.w, nullptr);
            x = std::exchange(o.x, nullptr);
            y = std::exchange(o.y, nullptr);
            pref = std::exchange(o.pref, nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
        if (y != nullptr) cublasLtMatrixLayoutDestroy(y);
        if (x != nullptr) cublasLtMatrixLayoutDestroy(x);
        if (w != nullptr) cublasLtMatrixLayoutDestroy(w);
        if (op != nullptr) cublasLtMatmulDescDestroy(op);
        pref = nullptr;
        y = nullptr;
        x = nullptr;
        w = nullptr;
        op = nullptr;
    }

    ~Descs() { reset(); }
};

struct AlgoKey {
    int device = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    int64_t ldw = 0;
    int64_t ldx = 0;
    int64_t ldy = 0;
    int ab_type = 0;
    int cd_type = 0;
    int compute = 0;
    std::size_t workspace_bytes = 0;
    bool fast_accum = false;
    bool want_pinned = false;
    bool trans_w = true;
    bool mxfp8_vec32 = false;

    bool operator==(const AlgoKey&) const = default;
};

struct AlgoKeyHash {
    std::size_t operator()(const AlgoKey& a) const noexcept {
        std::size_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
        mix(static_cast<uint64_t>(a.device));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(a.m)) |
            (static_cast<uint64_t>(static_cast<uint32_t>(a.n)) << 32));
        mix(static_cast<uint64_t>(a.k));
        mix(static_cast<uint64_t>(a.ldw));
        mix(static_cast<uint64_t>(a.ldx));
        mix(static_cast<uint64_t>(a.ldy));
        mix((static_cast<uint64_t>(a.ab_type) << 16) | (static_cast<uint64_t>(a.cd_type) << 8) |
            static_cast<uint64_t>(a.compute));
        mix((static_cast<uint64_t>(a.mxfp8_vec32) << 3) | (static_cast<uint64_t>(a.fast_accum) << 2) |
            (static_cast<uint64_t>(a.want_pinned) << 1) | static_cast<uint64_t>(a.trans_w));
        mix(static_cast<uint64_t>(a.workspace_bytes));
        return h;
    }
};

struct CachedAlgo {
    bool found = false;
    bool used_pinned = false;
    cublasLtMatmulAlgo_t algo{};
    Descs descs{};
};

struct BatchedF32Key {
    int device = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    int batch_count = 0;
    int64_t lda = 0;
    int64_t ldb = 0;
    int64_t ldc = 0;
    int64_t stride_a = 0;
    int64_t stride_b = 0;
    int64_t stride_c = 0;
    std::size_t workspace_bytes = 0;
    bool trans_a = false;
    bool trans_b = false;
    bool beta_nonzero = false;
    bool allow_tf32 = false;

    bool operator==(const BatchedF32Key&) const = default;
};

struct BatchedF32KeyHash {
    std::size_t operator()(const BatchedF32Key& k) const noexcept {
        std::size_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
        mix(static_cast<uint64_t>(k.device));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(k.m)) |
            (static_cast<uint64_t>(static_cast<uint32_t>(k.n)) << 32));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(k.k)) |
            (static_cast<uint64_t>(static_cast<uint32_t>(k.batch_count)) << 32));
        mix(static_cast<uint64_t>(k.lda));
        mix(static_cast<uint64_t>(k.ldb));
        mix(static_cast<uint64_t>(k.ldc));
        mix(static_cast<uint64_t>(k.stride_a));
        mix(static_cast<uint64_t>(k.stride_b));
        mix(static_cast<uint64_t>(k.stride_c));
        mix(static_cast<uint64_t>(k.workspace_bytes));
        mix((static_cast<uint64_t>(k.trans_a) << 3) | (static_cast<uint64_t>(k.trans_b) << 2) |
            (static_cast<uint64_t>(k.beta_nonzero) << 1) | static_cast<uint64_t>(k.allow_tf32));
        return h;
    }
};

void build_batched_f32_descs(const BatchedF32Key& k, cublasComputeType_t compute, Descs& d) {
    check(cublasLtMatmulDescCreate(&d.op, compute, CUDA_R_32F), "BatchedDescCreate");
    const cublasOperation_t op_b = k.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_a = k.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)),
          "BatchedTRANSA");
    check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a)),
          "BatchedTRANSB");

    const int b_rows = k.trans_b ? k.k : k.n;
    const int b_cols = k.trans_b ? k.n : k.k;
    const int a_rows = k.trans_a ? k.m : k.k;
    const int a_cols = k.trans_a ? k.k : k.m;
    check(cublasLtMatrixLayoutCreate(&d.w, CUDA_R_32F, b_rows, b_cols, k.ldb), "BatchedLayoutB");
    check(cublasLtMatrixLayoutCreate(&d.x, CUDA_R_32F, a_rows, a_cols, k.lda), "BatchedLayoutA");
    check(cublasLtMatrixLayoutCreate(&d.y, CUDA_R_32F, k.n, k.m, k.ldc), "BatchedLayoutC");

    const int32_t bc = k.batch_count;
    check(cublasLtMatrixLayoutSetAttribute(d.w, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)),
          "BatchedCountB");
    check(cublasLtMatrixLayoutSetAttribute(d.x, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)),
          "BatchedCountA");
    check(cublasLtMatrixLayoutSetAttribute(d.y, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)),
          "BatchedCountC");
    check(cublasLtMatrixLayoutSetAttribute(d.w, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &k.stride_b, sizeof(k.stride_b)),
          "BatchedStrideB");
    check(cublasLtMatrixLayoutSetAttribute(d.x, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &k.stride_a, sizeof(k.stride_a)),
          "BatchedStrideA");
    check(cublasLtMatrixLayoutSetAttribute(d.y, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &k.stride_c, sizeof(k.stride_c)),
          "BatchedStrideC");
}

bool try_pinned_algo(cublasLtHandle_t h, const Descs& d, cublasComputeType_t compute,
                     cudaDataType scale_type, cudaDataType ab_type, cudaDataType cd_type,
                     uint32_t tile, uint32_t stages, std::size_t ws_bytes,
                     cublasLtMatmulAlgo_t& out_algo) {
    if (cublasLtMatmulAlgoInit(h, compute, scale_type, ab_type, ab_type, cd_type, cd_type,
                               k_pinned_algo_id, &out_algo) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    auto set = [&](cublasLtMatmulAlgoConfigAttributes_t attr, uint32_t val) {
        return cublasLtMatmulAlgoConfigSetAttribute(&out_algo, attr, &val, sizeof(val)) ==
               CUBLAS_STATUS_SUCCESS;
    };
    if (!set(CUBLASLT_ALGO_CONFIG_TILE_ID, tile) ||
        !set(CUBLASLT_ALGO_CONFIG_STAGES_ID, stages) ||
        !set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1) ||
        !set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_REDUCTION_SCHEME_NONE) ||
        !set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 0) ||
        !set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, 0)) {
        return false;
    }
    cublasLtMatmulHeuristicResult_t res{};
    return cublasLtMatmulAlgoCheck(h, d.op, d.w, d.x, d.y, d.y, &out_algo, &res) ==
               CUBLAS_STATUS_SUCCESS &&
           res.workspaceSize <= ws_bytes;
}

bool qualifies_for_pinned(const Gemm& g) noexcept {
    if (!g.trans_w || g.gemm_path != gpu::PrefillGemmPath::pinned_algo || g.k < k_pinned_min_k) {
        return false;
    }
    if (g.ab_type == CUDA_R_8F_E4M3) return g.m >= 128 && g.n >= 256;
    if (g.ab_type == CUDA_R_16BF && g.cd_type != CUDA_R_16BF) return false;
    return g.sms <= 0 || tile_grid_count(g.m, g.n, 128, 128) > static_cast<int64_t>(g.sms / 2);
}

void build_descs(const Gemm& g, Descs& d, int64_t ldw, int64_t ldx, int64_t ldy) {
    const cudaDataType scale_type = g.compute == CUBLAS_COMPUTE_32I ? CUDA_R_32I : CUDA_R_32F;
    check(cublasLtMatmulDescCreate(&d.op, g.compute, scale_type), "cublasLtMatmulDescCreate");
    const cublasOperation_t op_w = g.trans_w ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_x = CUBLAS_OP_N;
    check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_w, sizeof(op_w)), "TRANSA");
    check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_x, sizeof(op_x)), "TRANSB");
    if (g.mxfp8_vec32) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        const int32_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm,
                                             sizeof(sm)),
              "A_SCALE_MODE");
        check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm,
                                             sizeof(sm)),
              "B_SCALE_MODE");
        const void* ptr_a = g.w_scales;
        const void* ptr_b = g.x_scales;
        check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ptr_a,
                                             sizeof(ptr_a)),
              "A_SCALE_POINTER");
        check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ptr_b,
                                             sizeof(ptr_b)),
              "B_SCALE_POINTER");
#endif
    } else if (g.ab_type == CUDA_R_8F_E4M3) {
        const int8_t fa = g.fast_accum ? 1 : 0;
        check(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)),
              "FAST_ACCUM");
    }
    const int w_rows = g.trans_w ? g.k : g.n;
    const int w_cols = g.trans_w ? g.n : g.k;
    check(cublasLtMatrixLayoutCreate(&d.w, g.ab_type, w_rows, w_cols, ldw), "MatrixLayoutW");
    check(cublasLtMatrixLayoutCreate(&d.x, g.ab_type, g.k, g.m, ldx), "MatrixLayoutX");
    check(cublasLtMatrixLayoutCreate(&d.y, g.cd_type, g.n, g.m, ldy), "MatrixLayoutY");
}

bool pick_fp8_tile_candidate(const cublasLtMatmulHeuristicResult_t* picks, int found,
                             std::size_t ws_bytes, cublasLtMatmulAlgo_t& out_algo) {
    for (int i = 0; i < found; ++i) {
        if (picks[i].workspaceSize > ws_bytes) continue;
        uint32_t tile = 0;
        uint32_t stages = 0;
        std::size_t sz = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&picks[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                                 &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigGetAttribute(&picks[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                 &stages, sizeof(stages), &sz) == CUBLAS_STATUS_SUCCESS &&
            tile == CUBLASLT_MATMUL_TILE_128x128 && stages == CUBLASLT_MATMUL_STAGES_64x3) {
            out_algo = picks[i].algo;
            return true;
        }
    }
    return false;
}

CachedAlgo select_algo(int device, const Gemm& g, Descs& d, std::size_t ws_bytes, bool want_pinned,
                       const Int8Pin& sm86_pin) {
    CachedAlgo entry{};
    cublasLtHandle_t lt_handle = handle(device);
    if (want_pinned && g.ab_type == CUDA_R_16BF) {
        if (try_pinned_algo(lt_handle, d, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                            CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x5, ws_bytes,
                            entry.algo)) {
            entry.found = true;
            entry.used_pinned = true;
            return entry;
        }
        perf::state().prefill_gemm_pin.hit(false, "algo_check_rejected");
    } else if (want_pinned && g.ab_type == CUDA_R_8I) {
        const uint32_t tile =
            sm86_pin.valid ? sm86_pin.tile : static_cast<uint32_t>(CUBLASLT_MATMUL_TILE_128x128);
        const uint32_t stages =
            sm86_pin.valid ? sm86_pin.stages : static_cast<uint32_t>(CUBLASLT_MATMUL_STAGES_64x5);
        if (try_pinned_algo(lt_handle, d, CUBLAS_COMPUTE_32I, CUDA_R_32I, CUDA_R_8I, CUDA_R_32I,
                            tile, stages, ws_bytes, entry.algo)) {
            entry.found = true;
            entry.used_pinned = true;
            return entry;
        }
        perf::state().prefill_gemm_pin.hit(false, "algo_check_rejected");
    }

    check(cublasLtMatmulPreferenceCreate(&d.pref), "cublasLtMatmulPreferenceCreate");
    auto set_workspace = [&](std::size_t bytes) {
        check(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &bytes, sizeof(bytes)),
              "PREF_WORKSPACE");
    };
    auto set_reduction = [&](uint32_t mask) {
        check(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                   &mask, sizeof(mask)),
              "PREF_REDUCTION");
    };
    if (ws_bytes > 0) set_workspace(ws_bytes);
    const bool scan_fp8 = want_pinned && g.ab_type == CUDA_R_8F_E4M3;
    const int req_count = scan_fp8 ? k_fp8_heuristic_candidates : 1;
    cublasLtMatmulHeuristicResult_t picks[k_fp8_heuristic_candidates]{};
    int found = 0;
    auto query_heuristic = [&]() {
        found = 0;
        const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt_handle, d.op, d.w, d.x, d.y, d.y,
                                                                 d.pref, req_count, picks, &found);
        return st == CUBLAS_STATUS_SUCCESS && found > 0;
    };
    if (g.ab_type == CUDA_R_16BF) {
        set_reduction(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
    }
    entry.found = query_heuristic();
    if (!entry.found && g.ab_type == CUDA_R_16BF) {
        set_workspace(0);
        set_reduction(CUBLASLT_REDUCTION_SCHEME_NONE);
        entry.found = query_heuristic();
        if (!entry.found) {
            set_workspace(ws_bytes);
            set_reduction(CUBLASLT_REDUCTION_SCHEME_MASK);
            entry.found = query_heuristic();
            if (entry.found) {
                perf::state().note("cublaslt_reduction_fallback",
                                   "BF16 GEMM fell back to unrestricted cuBLASLt reduction scheme");
            }
        }
    }
    if (entry.found) {
        if (scan_fp8 && pick_fp8_tile_candidate(picks, found, ws_bytes, entry.algo)) {
            entry.used_pinned = true;
        } else {
            entry.algo = picks[0].algo;
        }
    }
    return entry;
}

bool run_gemm(const Gemm& g, Stream stream) {
    if (g.m == 0 || g.n == 0 || g.k == 0) return true;
    SEPPIA_CHECK(g.m >= 0 && g.n >= 0 && g.k >= 0, "blas::run_gemm: negative dims");
    SEPPIA_CHECK(g.w != nullptr && g.x != nullptr && g.y != nullptr,
                 "blas::run_gemm: null matrix pointer");

    const int64_t ldw = g.ldw > 0 ? g.ldw : (g.trans_w ? g.k : g.n);
    const int64_t ldx = g.ldx > 0 ? g.ldx : g.k;
    const int64_t ldy = g.ldy > 0 ? g.ldy : g.n;

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const int cc = device_cc(device);
    const Int8Pin sm86_pin = (cc == 86) ? pick_sm86_int8_pin(g) : Int8Pin{};
    const std::size_t ws_bytes = g.workspace != nullptr ? g.workspace_bytes : 0;
    const bool want_pinned =
        !g.mxfp8_vec32 && (cc < 120) && (qualifies_for_pinned(g) || sm86_pin.valid);
    const AlgoKey key{device,
                      g.m,
                      g.n,
                      g.k,
                      ldw,
                      ldx,
                      ldy,
                      static_cast<int>(g.ab_type),
                      static_cast<int>(g.cd_type),
                      static_cast<int>(g.compute),
                      ws_bytes,
                      g.fast_accum,
                      want_pinned,
                      g.trans_w,
                      g.mxfp8_vec32};

    thread_local std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> algo_cache;
    auto it = algo_cache.find(key);
    if (it == algo_cache.end()) {
        Descs built;
        build_descs(g, built, ldw, ldx, ldy);
        CachedAlgo entry = select_algo(device, g, built, ws_bytes, want_pinned, sm86_pin);
        if (entry.found) {
            if (built.pref != nullptr) {
                cublasLtMatmulPreferenceDestroy(built.pref);
                built.pref = nullptr;
            }
            entry.descs = std::move(built);
        }
        if (algo_cache.size() >= k_max_cached_algos) algo_cache.clear();
        it = algo_cache.emplace(key, std::move(entry)).first;
    }

    CachedAlgo& entry = it->second;
    if (!entry.found) return false;
    if (want_pinned && entry.used_pinned) perf::state().prefill_gemm_pin.hit(true);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (g.mxfp8_vec32) {
        const void* ptr_a = g.w_scales;
        const void* ptr_b = g.x_scales;
        check(cublasLtMatmulDescSetAttribute(entry.descs.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                             &ptr_a, sizeof(ptr_a)),
              "A_SCALE_POINTER");
        check(cublasLtMatmulDescSetAttribute(entry.descs.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                             &ptr_b, sizeof(ptr_b)),
              "B_SCALE_POINTER");
    }
#endif

    const float alpha_f = 1.0f;
    const float beta_f = 0.0f;
    const int32_t alpha_i = 1;
    const int32_t beta_i = 0;
    const bool is_i32 = (g.compute == CUBLAS_COMPUTE_32I);
    const void* alpha_ptr = is_i32 ? static_cast<const void*>(&alpha_i) : &alpha_f;
    const void* beta_ptr = is_i32 ? static_cast<const void*>(&beta_i) : &beta_f;

    check(cublasLtMatmul(handle(device), entry.descs.op, alpha_ptr, g.w, entry.descs.w, g.x,
                         entry.descs.x, beta_ptr, g.y, entry.descs.y, g.y, entry.descs.y,
                         &entry.algo, g.workspace, ws_bytes, stream),
          "cublasLtMatmul");
    return true;
}

}  // namespace

void prewarm(int device_id, Stream stream) {
    if (!cuda::has_driver()) throw std::runtime_error("blas::prewarm: NVIDIA CUDA driver not found");
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device_id < 0 || device_id >= count) {
        throw std::invalid_argument("blas::prewarm: device_id " + std::to_string(device_id) +
                                    " out of range [0, " + std::to_string(count) + ")");
    }
    static std::mutex prewarm_mu;
    static std::unordered_set<int> prewarmed;
    std::lock_guard lock(prewarm_mu);
    if (prewarmed.contains(device_id)) return;

    cuda::DeviceGuard guard(device_id);
    cuda::OwnedStream local_stream;
    Stream exec_stream = stream;
    if (exec_stream == nullptr) {
        local_stream = cuda::OwnedStream::create();
        exec_stream = local_stream.get();
    }
    constexpr int k_dim = 16;
    const std::size_t mat_bytes = static_cast<std::size_t>(k_dim) * k_dim * sizeof(uint16_t);
    cuda::DeviceBuffer x(mat_bytes);
    cuda::DeviceBuffer w(mat_bytes);
    cuda::DeviceBuffer y(mat_bytes);
    cuda::DeviceBuffer ws(std::size_t{1} << 20);
    x.zero_async(exec_stream);
    w.zero_async(exec_stream);
    y.zero_async(exec_stream);
    (void)try_bf16_gemm(x.data(), k_dim, w.data(), k_dim, y.data(), k_dim, false, k_dim, k_dim,
                        k_dim, ws.data(), ws.bytes(), exec_stream);
    cuda::sync_setup(exec_stream);
    prewarmed.insert(device_id);
}

bool try_bf16_gemm(const void* x, int ldx, const void* w, int ldw, void* y, int ldy, bool y_f32,
                   int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
                   bool trans_w, gpu::PrefillGemmPath path, int sms) {
    return run_gemm(Gemm{.w = w,
                         .x = x,
                         .y = y,
                         .m = m,
                         .n = n,
                         .k = k,
                         .ab_type = CUDA_R_16BF,
                         .cd_type = y_f32 ? CUDA_R_32F : CUDA_R_16BF,
                         .compute = CUBLAS_COMPUTE_32F,
                         .ldw = ldw,
                         .ldx = ldx,
                         .ldy = ldy,
                         .workspace = workspace,
                         .workspace_bytes = workspace_bytes,
                         .trans_w = trans_w,
                         .gemm_path = path,
                         .sms = sms},
                    stream);
}

void bf16_gemm(const void* x, int ldx, const void* w, int ldw, void* y, int ldy, bool y_f32,
               int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
               gpu::PrefillGemmPath path, int sms) {
    if (!try_bf16_gemm(x, ldx, w, ldw, y, ldy, y_f32, m, n, k, workspace, workspace_bytes, stream,
                       true, path, sms)) {
        throw std::runtime_error("blas::bf16_gemm: cuBLASLt has no algorithm for " +
                                 std::to_string(m) + " x " + std::to_string(n) + " x " +
                                 std::to_string(k));
    }
}

bool fp8_gemm(const void* x_fp8, int ldx, const void* w_fp8, int ldw, void* y, int ldy, bool y_f32,
              int m, int n, int k, bool fast_accum, void* workspace, std::size_t workspace_bytes,
              Stream stream, gpu::PrefillGemmPath path, int sms) {
    return run_gemm(Gemm{.w = w_fp8,
                         .x = x_fp8,
                         .y = y,
                         .m = m,
                         .n = n,
                         .k = k,
                         .ab_type = CUDA_R_8F_E4M3,
                         .cd_type = y_f32 ? CUDA_R_32F : CUDA_R_16BF,
                         .compute = CUBLAS_COMPUTE_32F,
                         .ldw = ldw,
                         .ldx = ldx,
                         .ldy = ldy,
                         .workspace = workspace,
                         .workspace_bytes = workspace_bytes,
                         .fast_accum = fast_accum,
                         .gemm_path = path,
                         .sms = sms},
                    stream);
}

bool int8_gemm(const void* x_i8, int ldx, const void* w_i8, int ldw, int32_t* y_i32, int ldy,
               int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
               gpu::PrefillGemmPath path, int sms) {
    return run_gemm(Gemm{.w = w_i8,
                         .x = x_i8,
                         .y = y_i32,
                         .m = m,
                         .n = n,
                         .k = k,
                         .ab_type = CUDA_R_8I,
                         .cd_type = CUDA_R_32I,
                         .compute = CUBLAS_COMPUTE_32I,
                         .ldw = ldw,
                         .ldx = ldx,
                         .ldy = ldy,
                         .workspace = workspace,
                         .workspace_bytes = workspace_bytes,
                         .gemm_path = path,
                         .sms = sms},
                    stream);
}

bool supports_mxfp8_gemm(int device_id) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    try {
        int dev = device_id;
        if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        static std::mutex probe_mu;
        static std::unordered_map<int, bool> probe_cache;
        {
            std::lock_guard lock(probe_mu);
            if (auto it = probe_cache.find(dev); it != probe_cache.end()) return it->second;
        }
        bool supported = false;
        if (device_cc(dev) >= 120) {
            cuda::DeviceGuard guard(dev);
            Descs d;
            constexpr int k_dim = 128;
            constexpr int k_mn = 16;
            alignas(16) static const uint8_t dummy_sc[64] = {};
            const void* ptr = dummy_sc;
            const cublasOperation_t op_t = CUBLAS_OP_T;
            const cublasOperation_t op_n = CUBLAS_OP_N;
            const int32_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            if (cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
                    CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t,
                                               sizeof(op_t)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n,
                                               sizeof(op_n)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm,
                                               sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm,
                                               sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ptr,
                                               sizeof(ptr)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ptr,
                                               sizeof(ptr)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&d.w, CUDA_R_8F_E4M3, k_dim, k_mn, k_dim) ==
                    CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&d.x, CUDA_R_8F_E4M3, k_dim, k_mn, k_dim) ==
                    CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&d.y, CUDA_R_16BF, k_mn, k_mn, k_mn) ==
                    CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulPreferenceCreate(&d.pref) == CUBLAS_STATUS_SUCCESS) {
                const std::size_t ws = k_default_workspace_bytes;
                (void)cublasLtMatmulPreferenceSetAttribute(
                    d.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
                cublasLtMatmulHeuristicResult_t res{};
                int found = 0;
                supported = (cublasLtMatmulAlgoGetHeuristic(handle(dev), d.op, d.w, d.x, d.y, d.y,
                                                            d.pref, 1, &res, &found) ==
                             CUBLAS_STATUS_SUCCESS) &&
                            found > 0;
            }
        }
        std::lock_guard lock(probe_mu);
        probe_cache[dev] = supported;
        return supported;
    } catch (...) {
        return false;
    }
#else
    (void)device_id;
    return false;
#endif
}

bool mxfp8_gemm(const void* x_fp8, const void* x_scales_swz, int ldx, const void* w_fp8,
                const void* w_scales_swz, int ldw, void* y_bf16, int ldy, int m, int n, int k,
                void* workspace, std::size_t workspace_bytes, Stream stream) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (x_scales_swz == nullptr || w_scales_swz == nullptr || (m % 16) != 0 || (n % 16) != 0 ||
        (k % 32) != 0) {
        return false;
    }
    return run_gemm(Gemm{.w = w_fp8,
                         .x = x_fp8,
                         .y = y_bf16,
                         .w_scales = w_scales_swz,
                         .x_scales = x_scales_swz,
                         .m = m,
                         .n = n,
                         .k = k,
                         .ab_type = CUDA_R_8F_E4M3,
                         .cd_type = CUDA_R_16BF,
                         .compute = CUBLAS_COMPUTE_32F,
                         .ldw = ldw,
                         .ldx = ldx,
                         .ldy = ldy,
                         .workspace = workspace,
                         .workspace_bytes = workspace_bytes,
                         .mxfp8_vec32 = true},
                    stream);
#else
    (void)x_fp8; (void)x_scales_swz; (void)ldx; (void)w_fp8; (void)w_scales_swz; (void)ldw;
    (void)y_bf16; (void)ldy; (void)m; (void)n; (void)k; (void)workspace; (void)workspace_bytes;
    (void)stream;
    return false;
#endif
}

void f32_gemm_strided_batched(const float* a, int lda, int64_t stride_a, bool trans_a,
                              const float* b, int ldb, int64_t stride_b, bool trans_b, float* c,
                              int ldc, int64_t stride_c, int m, int n, int k, int batch_count,
                              float alpha, float beta, bool allow_tf32, void* workspace,
                              std::size_t workspace_bytes, Stream stream) {
    if (m == 0 || n == 0 || k == 0 || batch_count == 0) return;
    SEPPIA_CHECK(m > 0 && n > 0 && k > 0 && batch_count > 0,
                 "blas::f32_gemm_strided_batched: invalid dims");
    SEPPIA_CHECK(a != nullptr && b != nullptr && c != nullptr,
                 "blas::f32_gemm_strided_batched: null matrix pointer");
    const int64_t eff_lda = lda > 0 ? lda : (trans_a ? m : k);
    const int64_t eff_ldb = ldb > 0 ? ldb : (trans_b ? k : n);
    const int64_t eff_ldc = ldc > 0 ? ldc : n;

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::size_t ws_bytes = workspace != nullptr ? workspace_bytes : 0;
    const BatchedF32Key key{device,   m,       n,        k,
                            batch_count, eff_lda, eff_ldb, eff_ldc,
                            stride_a, stride_b, stride_c, ws_bytes,
                            trans_a,  trans_b, beta != 0.0f, allow_tf32};

    thread_local std::unordered_map<BatchedF32Key, CachedAlgo, BatchedF32KeyHash> cache;
    auto it = cache.find(key);
    if (it == cache.end()) {
        CachedAlgo entry{};
        cublasLtHandle_t lt_handle = handle(device);
        auto try_build = [&](cublasComputeType_t compute, std::size_t max_ws) {
            Descs built;
            build_batched_f32_descs(key, compute, built);
            check(cublasLtMatmulPreferenceCreate(&built.pref), "BatchedPrefCreate");
            if (max_ws > 0) {
                check(cublasLtMatmulPreferenceSetAttribute(
                          built.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
                          sizeof(max_ws)),
                      "BatchedPrefWS");
            }
            cublasLtMatmulHeuristicResult_t pick{};
            int found = 0;
            const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
                lt_handle, built.op, built.w, built.x, built.y, built.y, built.pref, 1, &pick,
                &found);
            if (st == CUBLAS_STATUS_SUCCESS && found > 0) {
                cublasLtMatmulPreferenceDestroy(built.pref);
                built.pref = nullptr;
                entry.found = true;
                entry.algo = pick.algo;
                entry.descs = std::move(built);
                return true;
            }
            return false;
        };

        const cublasComputeType_t primary =
            allow_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
        if (!try_build(primary, ws_bytes) && ws_bytes > 0) {
            (void)try_build(primary, 0);
        }
        if (!entry.found && allow_tf32) {
            if (try_build(CUBLAS_COMPUTE_32F, ws_bytes) ||
                (ws_bytes > 0 && try_build(CUBLAS_COMPUTE_32F, 0))) {
                perf::state().note("cublaslt_tf32_fallback",
                                   "Batched F32 GEMM fell back from TF32 to FP32");
            }
        }
        if (cache.size() >= k_max_cached_algos) cache.clear();
        it = cache.emplace(key, std::move(entry)).first;
    }

    CachedAlgo& entry = it->second;
    SEPPIA_CHECK(entry.found, "blas::f32_gemm_strided_batched: cuBLASLt has no algorithm for " +
                                  std::to_string(m) + "x" + std::to_string(n) + "x" +
                                  std::to_string(k) + " batch=" + std::to_string(batch_count));
    check(cublasLtMatmul(handle(device), entry.descs.op, &alpha, b, entry.descs.w, a,
                         entry.descs.x, &beta, c, entry.descs.y, c, entry.descs.y, &entry.algo,
                         workspace, ws_bytes, stream),
          "cublasLtMatmul(f32_strided_batched)");
}

}  // namespace seppia::kernels::blas
