#pragma once

#include "core/cuda_check.h"
#include "core/graph.h"
#include "core/memory.h"
#include "core/stream.h"
#include "core/convert.h"
#include "core/math.h"
#include "seppia/gpu.h"
#include "test_support.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace seppia::test::l0 {

inline bool skip_without_gpu() noexcept {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        std::printf("SKIP: no CUDA GPU available (%s)\n", cudaGetErrorString(err));
        return true;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        (void)cudaGetLastError();
        std::printf("SKIP: cudaSetDevice(0) failed\n");
        return true;
    }
    return false;
}

template <class T>
class DeviceArray {
  public:
    DeviceArray() noexcept = default;
    explicit DeviceArray(std::size_t n)
        : buf_(std::max<std::size_t>(n * sizeof(T), 16)), count_(n) {
        if (n > 0) {
            CUDA_CHECK(cudaMemset(buf_.data(), 0, n * sizeof(T)));
            cuda::sync_setup(nullptr);
        }
    }
    explicit DeviceArray(std::span<const T> src)
        : buf_(std::max<std::size_t>(src.size() * sizeof(T), 16)), count_(src.size()) {
        if (!src.empty()) {
            CUDA_CHECK(cudaMemcpy(buf_.data(), src.data(), src.size() * sizeof(T),
                                  cudaMemcpyHostToDevice));
            cuda::sync_setup(nullptr);
        }
    }
    explicit DeviceArray(const std::vector<T>& src) : DeviceArray(std::span<const T>(src)) {}

    T* get() noexcept { return static_cast<T*>(buf_.data()); }
    const T* get() const noexcept { return static_cast<const T*>(buf_.data()); }
    std::size_t count() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }

    void zero(Stream stream = nullptr) {
        if (count_ > 0) CUDA_CHECK(cudaMemsetAsync(buf_.data(), 0, count_ * sizeof(T), stream));
    }

    void poison(uint8_t byte = 0xFF, Stream stream = nullptr) {
        if (count_ > 0) CUDA_CHECK(cudaMemsetAsync(buf_.data(), byte, count_ * sizeof(T), stream));
    }

    void poison_nan(Stream stream = nullptr) { poison(0xFF, stream); }

    void upload(std::span<const T> src) {
        SEPPIA_TEST_EQ(src.size(), count_);
        if (count_ > 0) {
            CUDA_CHECK(cudaMemcpy(buf_.data(), src.data(), count_ * sizeof(T),
                                  cudaMemcpyHostToDevice));
            cuda::sync_setup(nullptr);
        }
    }

    void upload(const std::vector<T>& src) { upload(std::span<const T>(src)); }

    std::vector<T> download() const {
        std::vector<T> out(count_);
        if (count_ > 0) {
            CUDA_CHECK(cudaMemcpy(out.data(), buf_.data(), count_ * sizeof(T),
                                  cudaMemcpyDeviceToHost));
        }
        return out;
    }

  private:
    cuda::DeviceBuffer buf_;
    std::size_t count_ = 0;
};

struct GpuContext {
    gpu::Facts facts{};
    gpu::Paths paths{};
    cuda::OwnedStream stream;

    GpuContext() {
        facts = gpu::read(0);
        paths = gpu::pick(facts, gpu::Preset::auto_pick).precision.paths;
        stream = cuda::OwnedStream::create();
    }

    void sync() const { cuda::sync_download(stream.get()); }
};

struct Rng {
    uint64_t state;
    bool has_spare = false;
    double spare = 0.0;

    explicit Rng(uint64_t seed = 1) noexcept : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    uint64_t next() noexcept {
        state = math::splitmix64(state);
        return state;
    }

    double uniform() noexcept {
        return static_cast<double>(next() >> 11) * 0x1.0p-53;
    }

    double uniform(double lo, double hi) noexcept { return lo + (hi - lo) * uniform(); }

    double normal() noexcept {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1 = 0.0;
        do {
            u1 = uniform();
        } while (u1 <= 1e-30);
        const double u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = 2.0 * 3.14159265358979323846 * u2;
        spare = r * std::sin(theta);
        has_spare = true;
        return r * std::cos(theta);
    }
};

struct LockGen {
    uint64_t s;
    explicit LockGen(uint64_t seed) noexcept : s(seed) {}

    uint64_t next() noexcept {
        s = math::splitmix64(s);
        return s;
    }

    float unit() noexcept {
        return static_cast<float>(static_cast<int32_t>(next() >> 40) - (1 << 23)) *
               (1.0f / static_cast<float>(1 << 23));
    }

    std::vector<float> vec(std::size_t n, float scale, float offset = 0.0f) {
        std::vector<float> v(n);
        for (float& x : v) x = unit() * scale + offset;
        return v;
    }

    std::vector<float> vec_bf16(std::size_t n, float scale, float offset = 0.0f) {
        std::vector<float> v = vec(n, scale, offset);
        for (float& x : v) x = bf16_to_f32(f32_to_bf16(x));
        return v;
    }

    std::vector<uint8_t> bytes(std::size_t n) {
        std::vector<uint8_t> v(n);
        for (std::size_t i = 0; i < n; i += 8) {
            const uint64_t r = next();
            std::memcpy(&v[i], &r, std::min<std::size_t>(8, n - i));
        }
        return v;
    }
};

inline double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu_f64(double x) noexcept { return x / (1.0 + std::exp(-x)); }

template <class T>
inline T softcap(T x, T c) noexcept {
    return std::tanh(x / c) * c;
}

inline double to_f64(float v) noexcept { return static_cast<double>(v); }
inline double to_f64(double v) noexcept { return v; }
inline double to_f64(__nv_bfloat16 v) noexcept { return static_cast<double>(__bfloat162float(v)); }
inline double to_f64(__half v) noexcept { return static_cast<double>(__half2float(v)); }

inline std::vector<double> to_f64(std::span<const float> v) {
    std::vector<double> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<double>(v[i]);
    return out;
}

template <class T>
inline double max_abs(const std::vector<T>& got, const std::vector<double>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = to_f64(got[i]);
        SEPPIA_TEST_CHECK(std::isfinite(g));
        worst = std::max(worst, std::fabs(g - ref[i]));
    }
    return worst;
}

template <class T>
inline double rel_l2(const std::vector<T>& got, const std::vector<double>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = to_f64(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

template <class T>
inline double cosine(const std::vector<T>& got, const std::vector<double>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double dot = 0.0;
    double ng = 0.0;
    double nr = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = to_f64(got[i]);
        const double r = ref[i];
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    return dot / std::sqrt(std::max(ng * nr, 1e-30));
}

inline double cosine_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    SEPPIA_TEST_EQ(a.size(), b.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = bf16_to_f32(a[i]);
        const double vb = bf16_to_f32(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    return dot / std::sqrt(std::max(na * nb, 1e-30));
}

inline double rms(const std::vector<double>& v) noexcept {
    double ss = 0.0;
    for (double x : v) ss += x * x;
    return std::sqrt(ss / static_cast<double>(std::max<std::size_t>(1, v.size())));
}

inline float round_bf16_f32(float x) noexcept { return bf16_to_f32(f32_to_bf16(x)); }
inline double rbf(double x) noexcept { return static_cast<double>(round_bf16_f32(static_cast<float>(x))); }

inline std::pair<double, double> bf16_tie_pair(double x) noexcept {
    const double r = rbf(x);
    const float xf = static_cast<float>(x);
    uint32_t u = 0;
    std::memcpy(&u, &xf, sizeof(u));
    if ((u & 0x7FFFFFFFu) >= 0x7F800000u) return {r, r};
    if (std::abs(static_cast<int>(u & 0xFFFFu) - 0x8000) > 16) return {r, r};
    const uint32_t lo_bits = u & 0xFFFF0000u;
    const uint32_t hi_bits = lo_bits + 0x00010000u;
    float a = 0.0f;
    float b = 0.0f;
    std::memcpy(&a, &lo_bits, sizeof(a));
    std::memcpy(&b, &hi_bits, sizeof(b));
    return a <= b ? std::pair<double, double>{a, b} : std::pair<double, double>{b, a};
}

inline std::vector<uint16_t> to_bf16(std::span<const float> v) {
    std::vector<uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
    return out;
}

inline std::vector<float> bf16_to_f32_vec(std::span<const uint16_t> v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

inline std::vector<float> bf16_download(const DeviceArray<uint16_t>& d) {
    const auto h = d.download();
    return bf16_to_f32_vec(h);
}

inline uint8_t f32_to_e4m3(float x) noexcept {
    static const std::vector<float> table = [] {
        std::vector<float> t(127);
        for (int c = 0; c < 127; ++c) t[c] = fp8_e4m3_to_f32(static_cast<uint8_t>(c));
        return t;
    }();
    const uint8_t sign = std::signbit(x) ? 0x80u : 0u;
    const float a = std::min(std::fabs(x), 448.0f);
    const int hi = static_cast<int>(std::lower_bound(table.begin(), table.end(), a) - table.begin());
    int best = std::min(hi, 126);
    if (hi > 0 && hi <= 126) {
        const float dl = a - table[hi - 1];
        const float dh = table[hi] - a;
        if (dl < dh || (dl == dh && ((hi - 1) & 1) == 0)) best = hi - 1;
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best));
}

inline std::vector<float> randn(Rng& r, std::size_t n, double scale, double offset = 0.0) {
    std::vector<float> v(n);
    for (float& x : v) x = static_cast<float>(offset + r.normal() * scale);
    return v;
}

inline std::vector<float> randn_bf16(Rng& r, std::size_t n, double scale) {
    std::vector<float> v = randn(r, n, scale);
    for (float& x : v) x = round_bf16_f32(x);
    return v;
}

struct OracleCheck {
    const char* what;
    double rel;
    double abs;
    double frac;

    bool operator()(const std::vector<float>& got, const std::vector<double>& ref,
                    const std::vector<double>* rounded = nullptr) const {
        SEPPIA_TEST_EQ(got.size(), ref.size());
        if (rounded) SEPPIA_TEST_EQ(rounded->size(), ref.size());
        double worst = 0.0;
        std::size_t bad = 0;
        std::size_t off = 0;
        std::size_t wi = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
            const double tol = rel * std::fabs(ref[i]) + abs;
            if (!(d <= tol)) ++bad;
            const double ratio = tol > 0.0 ? d / tol : (d > 0.0 ? 1e30 : 0.0);
            if (ratio > worst) {
                worst = ratio;
                wi = i;
            }
            if (rounded && static_cast<double>(got[i]) != (*rounded)[i]) ++off;
        }
        const double f = got.empty() ? 0.0 : static_cast<double>(off) / static_cast<double>(got.size());
        const bool ok = (bad == 0 && f <= frac);
        std::printf("%s %s: n=%zu worst err/tol=%.3f at %zu (got %.6g ref %.6g) out-of-tol=%zu off-rnd=%.4f\n",
                    ok ? "PASS" : "FAIL", what, got.size(), worst, wi,
                    got.empty() ? 0.0 : static_cast<double>(got[wi]),
                    got.empty() ? 0.0 : ref[wi], bad, f);
        return ok;
    }
};

struct Fnv64 {
    uint64_t h = math::k_fnv1a64_offset;

    template <class T>
    void add(const std::vector<T>& v) noexcept {
        if (!v.empty()) h = math::fnv1a64(v.data(), v.size() * sizeof(T), h);
    }

    template <class T>
    void add_val(const T& v) noexcept {
        h = math::fnv1a64(&v, sizeof(T), h);
    }
};


inline void pack_int8_sm(const int* q, uint8_t* out) noexcept {
    auto ms = [&](int m, int s) {
        return static_cast<uint8_t>(std::abs(q[m]) | (q[s] < 0 ? 0x80 : 0));
    };
    out[0] = ms(0, 2);
    out[1] = ms(3, 0);
    out[2] = ms(1, 3);
    out[3] = ms(2, 1);
}

inline std::vector<int> proj_segments(bool full, bool single_input) {
    const int begin[9] = {0, 3072, 6144, 6528, 6552, 7576, 8600, 8632, 8664};
    const int input[8] = {0, 0, 0, 0, 1, 2, 1, 2};
    std::vector<int> seg;
    for (int s = 0; s < (full ? 8 : 6); ++s) {
        seg.push_back(begin[s]);
        seg.push_back(begin[s + 1]);
        seg.push_back(single_input ? 0 : input[s]);
    }
    return seg;
}

inline void clip_rows(std::vector<double>& x, int rows, int n, double t) {
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = x[static_cast<std::size_t>(r) * n + i];
            ss += v * v;
        }
        const double f = std::min(1.0, t / (std::sqrt(ss) + 1e-6));
        for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(r) * n + i] *= f;
    }
}

template <class Fn>
inline double graph_avg_us(Stream stream, int iters, Fn&& fn) {
    for (int i = 0; i < iters; ++i) fn(i);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < iters; ++i) fn(i);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
}

template <class T, class CaptureFn, class PoisonFn>
inline void verify_graph_capture_parity(Stream stream, CaptureFn&& fn, DeviceArray<T>& out,
                                        PoisonFn&& poison_scratch) {
    out.poison_nan(stream);
    poison_scratch();
    fn();
    cuda::sync_download(stream);
    const std::vector<T> eager_ref = out.download();
    if constexpr (std::is_floating_point_v<T>) {
        for (T v : eager_ref) SEPPIA_TEST_CHECK(std::isfinite(v));
    }
    if (!eager_ref.empty()) {
        const auto bytes = std::as_bytes(std::span<const T>(eager_ref));
        SEPPIA_TEST_CHECK(
            std::any_of(bytes.begin(), bytes.end(), [](std::byte b) { return b != std::byte{0xFF}; }));
    }

    cuda::Graph graph;
    graph.capture(stream, [&] { fn(); });
    graph.instantiate(stream);

    for (int replay = 0; replay < 2; ++replay) {
        out.poison_nan(stream);
        poison_scratch();
        graph.launch(stream);
        cuda::sync_download(stream);
        const std::vector<T> graph_out = out.download();
        SEPPIA_TEST_EQ(graph_out.size(), eager_ref.size());
        SEPPIA_TEST_CHECK(graph_out.empty() ||
                          std::memcmp(graph_out.data(), eager_ref.data(),
                                      graph_out.size() * sizeof(T)) == 0);
    }
}

}  // namespace seppia::test::l0
