#include "models/nemochonk/load.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/uploader.h"
#include "kernels/dense/dense.h"
#include "lora/lora.h"
#include "models/common/exl3_load.h"
#include "models/common/qcache.h"
#include "models/common/weight_layout.h"
#include "models/nemochonk/load_host.h"
#include "models/nemochonk/names.h"
#include "models/nemochonk/probe.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

constexpr uint64_t k_fnv_offset = 14695981039346656037ULL;
constexpr uint64_t k_fnv_prime = 1099511628211ULL;

uint64_t hash_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= k_fnv_prime;
    return h;
}

std::size_t dense_data_bytes(const weights::Dense& w) noexcept {
    if (w.rows <= 0 || w.cols <= 0) return 0;
    const weights::FormatSpec sp = weights::dense_spec(w.format);
    if (sp.qk <= 0 || sp.block_bytes == 0) return 0;
    const std::size_t blocks_per_row = static_cast<std::size_t>(w.cols / sp.qk);
    return static_cast<std::size_t>(w.rows) * blocks_per_row * sp.block_bytes;
}

std::vector<float> read_tensor_f32(const checkpoint::Bundle& bundle, std::string_view name,
                                   std::size_t expected_elems) {
    const checkpoint::TensorInfo* ti = bundle.find(name);
    SEPPIA_CHECK(ti != nullptr, "nemochonk::load: missing tensor " + std::string(name));
    const std::size_t actual_elems = tensor_numel(*ti);
    SEPPIA_CHECK(actual_elems == expected_elems,
                 "nemochonk::load: unexpected numel for " + std::string(name));
    std::vector<std::byte> raw(ti->bytes);
    bundle.read_bytes(ti->name, raw.data(), raw.size());
    return seppia::decode_scalar_f32(ti->storage, raw.data(), raw.size(), actual_elems, name);
}

std::vector<uint16_t> read_tensor_bf16(const checkpoint::Bundle& bundle, std::string_view name,
                                       int rows, int cols) {
    const checkpoint::TensorInfo* ti = bundle.find(name);
    SEPPIA_CHECK(ti != nullptr, "nemochonk::load: missing tensor " + std::string(name));
    const std::size_t n =
        checked_mul_bytes(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols),
                          "bf16 tensor");
    std::vector<std::byte> raw(ti->bytes);
    bundle.read_bytes(ti->name, raw.data(), raw.size());
    std::vector<uint16_t> out(n);
    if (ti->storage == weights::Storage::bf16) {
        SEPPIA_CHECK(raw.size() == n * sizeof(uint16_t),
                     "nemochonk::load: byte size mismatch for " + std::string(name));
        std::memcpy(out.data(), raw.data(), raw.size());
        return out;
    }
    SEPPIA_CHECK(tensor_numel(*ti) == n, "nemochonk::load: numel mismatch for " + std::string(name));
    const std::vector<float> tmp =
        seppia::decode_scalar_f32(ti->storage, raw.data(), raw.size(), n, name);
    for (std::size_t i = 0; i < n; ++i) out[i] = seppia::f32_to_bf16(tmp[i]);
    return out;
}

float* upload_f32_vec(cuda::Heap& heap, std::span<const float> vals, Stream stream) {
    const std::size_t bytes = vals.size() * sizeof(float);
    auto* dst = static_cast<float*>(heap.alloc(bytes, model::k_align_bytes));
    CUDA_CHECK(cudaMemcpyAsync(dst, vals.data(), bytes, cudaMemcpyHostToDevice, stream));
    return dst;
}

void* upload_raw_bytes(cuda::Heap& heap, const void* src, std::size_t bytes, Stream stream) {
    void* dst = heap.alloc(bytes, model::k_align_bytes);
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
    return dst;
}

template <class Fn>
void parallel_for_chunks(int total, int max_threads, Fn&& fn) {
    if (total <= 0) return;
    const int n_threads = std::clamp(max_threads, 1, total);
    if (n_threads <= 1) {
        fn(0, total);
        return;
    }
    std::mutex err_mu;
    std::exception_ptr first_err;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(n_threads - 1));
    struct JoinGuard {
        std::vector<std::thread>& threads;
        ~JoinGuard() noexcept {
            for (std::thread& th : threads) {
                if (th.joinable()) th.join();
            }
        }
    } join_guard{workers};
    for (int t = 0; t < n_threads - 1; ++t) {
        const int beg = static_cast<int>((static_cast<int64_t>(total) * t) / n_threads);
        const int end = static_cast<int>((static_cast<int64_t>(total) * (t + 1)) / n_threads);
        workers.emplace_back([&, beg, end]() noexcept {
            try {
                fn(beg, end);
            } catch (...) {
                std::lock_guard lk(err_mu);
                if (!first_err) first_err = std::current_exception();
            }
        });
    }
    try {
        const int beg = static_cast<int>((static_cast<int64_t>(total) * (n_threads - 1)) / n_threads);
        fn(beg, total);
    } catch (...) {
        std::lock_guard lk(err_mu);
        if (!first_err) first_err = std::current_exception();
    }
    for (std::thread& th : workers) th.join();
    if (first_err) std::rethrow_exception(first_err);
}

struct RepackedMxfp4Owner {
    os::MappedFile file;
    std::filesystem::path unlink_on_close;

    ~RepackedMxfp4Owner() noexcept {
        file = os::MappedFile{};
        if (!unlink_on_close.empty()) {
            std::error_code ec;
            std::filesystem::remove(unlink_on_close, ec);
        }
    }
};

struct AlignedBufferDeleter {
    void operator()(std::byte* p) const noexcept { os::free_aligned(p); }
};

struct MmapAdviseEntry {
    const os::MappedFile* w13_mapped = nullptr;
    const std::byte* w13_base = nullptr;
    std::size_t w13_stride = 0;
    const os::MappedFile* w2_mapped = nullptr;
    const std::byte* w2_base = nullptr;
    std::size_t w2_stride = 0;
    int vram_slots = 0;
    int experts = 0;
};

void stream_tensor_to_dev(const checkpoint::Bundle& bundle, const checkpoint::TensorInfo& ti,
                          void* dst_dev, cuda::Uploader& uploader, Stream stream) {
    if (ti.mapped != nullptr) {
        cuda::UploadSlice slice{
            .file = ti.mapped,
            .file_offset_bytes = ti.file_offset,
            .size_bytes = ti.bytes,
            .dst_dev = dst_dev,
            .host_src = ti.data,
        };
        uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
        return;
    }
    std::vector<std::byte> raw(ti.bytes);
    bundle.read_bytes(ti.name, raw.data(), raw.size());
    CUDA_CHECK(cudaMemcpyAsync(dst_dev, raw.data(), raw.size(), cudaMemcpyHostToDevice, stream));
    cuda::sync_setup(stream);
}

struct LoaderContext {
    const RuntimeConfig& cfg;
    const ArchConfig& arch;
    const checkpoint::Bundle& bundle;
    bool is_gguf = false;
    bool use_qat_mxfp8 = false;
    bool use_online_mxfp8 = false;
    bool use_online_gdp_q8 = false;
    std::unordered_map<std::string, std::string> st_map;
    std::optional<lora::Stack> lora_stack;
    std::unordered_set<std::string> lora_applied;
    cuda::Uploader& uploader;
    Stream stream = nullptr;

    std::string resolve_key(std::string_view canonical) const {
        if (is_gguf) return std::string(canonical);
        const auto it = st_map.find(std::string(canonical));
        if (it == st_map.end()) return {};
        return it->second;
    }

    std::string resolve_exl3_stem(std::string_view canonical) const {
        if (is_gguf) return {};
        const std::string_view stem = lora::strip_weight_suffix(canonical);
        const std::string tr_key = resolve_key(std::string(stem) + ".trellis");
        if (tr_key.empty()) return {};
        constexpr std::string_view k_tr = ".trellis";
        if (tr_key.size() <= k_tr.size()) return {};
        return tr_key.substr(0, tr_key.size() - k_tr.size());
    }

    const checkpoint::TensorInfo* find_canonical(std::string_view canonical) const {
        const std::string raw = resolve_key(canonical);
        if (raw.empty()) return nullptr;
        return bundle.find(raw);
    }

    bool has_lora(std::string_view canonical) const noexcept {
        if (!lora_stack.has_value()) return false;
        const std::string_view stem = lora::strip_weight_suffix(canonical);
        return lora::has_entries(*lora_stack, lora::Apply::fold, stem);
    }

    void maybe_fold_lora_bf16(std::string_view canonical, void* w_bf16_dev, int rows, int cols) {
        if (!has_lora(canonical)) return;
        const std::string stem(lora::strip_weight_suffix(canonical));
        const std::size_t fbytes = lora::factor_bytes(*lora_stack, lora::Apply::fold, stem);
        cuda::DeviceBuffer fbuf(fbytes);
        const auto factors =
            lora::read_factors(*lora_stack, lora::Apply::fold, stem, fbuf.data(), stream);
        lora::fold_bf16(w_bf16_dev, rows, cols, factors, stream);
        cuda::sync_setup(stream);
        lora_applied.insert(stem);
    }

    weights::Dense finish_reordered_bf16_dev(cuda::Heap& heap, std::string_view canonical,
                                             void* bf16_dev, int rows, int cols, int gdp_heads,
                                             int gdp_head_dim) {
        const std::size_t elems =
            checked_mul_bytes(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols),
                              "quant dense elems");
        const std::size_t bf16_bytes =
            checked_mul_bytes(elems, sizeof(uint16_t), "quant dense bf16");
        maybe_fold_lora_bf16(canonical, bf16_dev, rows, cols);
        std::vector<uint16_t> bf16_host(elems);
        CUDA_CHECK(cudaMemcpyAsync(bf16_host.data(), bf16_dev, bf16_bytes, cudaMemcpyDeviceToHost,
                                   stream));
        cuda::sync_setup(stream);
        std::vector<uint16_t> reordered(elems);
        reorder_updates_bf16(bf16_host.data(), reordered.data(), gdp_heads, arch.num_householder,
                             gdp_head_dim, cols);
        void* dst = upload_raw_bytes(heap, reordered.data(), bf16_bytes, stream);
        cuda::sync_setup(stream);
        return weights::Dense{dst, nullptr, nullptr, nullptr, rows, cols, 0,
                              weights::DenseFormat::bf16};
    }

    weights::Dense finish_dequant_dense(cuda::Heap& heap, std::string_view canonical,
                                        const weights::Dense& src, int rows, int cols,
                                        bool reorder_gdp_updates, int gdp_heads, int gdp_head_dim) {
        const std::size_t elems =
            checked_mul_bytes(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols),
                              "quant dense elems");
        const std::size_t bf16_bytes =
            checked_mul_bytes(elems, sizeof(uint16_t), "quant dense bf16");
        if (!reorder_gdp_updates) {
            void* dst = heap.alloc(bf16_bytes, model::k_align_bytes);
            kernels::dense::dequant_rows(src, dst, stream);
            cuda::sync_setup(stream);
            maybe_fold_lora_bf16(canonical, dst, rows, cols);
            return weights::Dense{dst, nullptr, nullptr, nullptr, rows, cols, 0,
                                  weights::DenseFormat::bf16};
        }
        cuda::DeviceBuffer bf16_dev(bf16_bytes);
        kernels::dense::dequant_rows(src, bf16_dev.data(), stream);
        return finish_reordered_bf16_dev(heap, canonical, bf16_dev.data(), rows, cols, gdp_heads,
                                         gdp_head_dim);
    }

    weights::Dense load_dense(cuda::Heap& heap, std::string_view canonical, int rows, int cols,
                              bool is_gdp_block, bool gdp_lacks_gate_scales,
                              std::vector<uint8_t>* out_mxfp8_linear_scales = nullptr,
                              bool reorder_gdp_updates = false, int gdp_heads = 0,
                              int gdp_head_dim = 0, bool allow_online_mxfp8 = false) {
        if (out_mxfp8_linear_scales != nullptr) out_mxfp8_linear_scales->clear();
        const bool lora_hit = has_lora(canonical);

        if (!is_gguf) {
            const std::string exl3_stem = resolve_exl3_stem(canonical);
            if (!exl3_stem.empty() && model::has_exl3_module(bundle, exl3_stem)) {
                if (!lora_hit) {
                    auto alloc_gpu = [&](std::size_t bytes) -> void* {
                        return heap.alloc(bytes, model::k_align_bytes);
                    };
                    return model::exl3_load_dense(bundle, uploader, alloc_gpu, stream, exl3_stem,
                                                  rows, cols);
                }
                cuda::Heap tmp_exl3 = cuda::Heap::make_fallback();
                auto alloc_tmp = [&](std::size_t bytes) -> void* {
                    return tmp_exl3.alloc(bytes, model::k_align_bytes);
                };
                const weights::Dense exl3_w = model::exl3_load_dense(
                    bundle, uploader, alloc_tmp, stream, exl3_stem, rows, cols);
                return finish_dequant_dense(heap, canonical, exl3_w, rows, cols,
                                            reorder_gdp_updates, gdp_heads, gdp_head_dim);
            }
        }

        const std::string raw_name = resolve_key(canonical);
        SEPPIA_CHECK(!raw_name.empty(),
                     "nemochonk::load: missing dense weight " + std::string(canonical));
        const checkpoint::TensorInfo* ti = bundle.find(raw_name);
        SEPPIA_CHECK(ti != nullptr, "nemochonk::load: missing tensor " + raw_name);

        if (is_gguf) {
            if (const auto df = model::storage_to_dense(ti->storage); df.has_value()) {
                if (!lora_hit && !reorder_gdp_updates) {
                    if (*df == weights::DenseFormat::q8_0) {
                        SEPPIA_CHECK((cols % 32) == 0,
                                     "nemochonk::load: q8_0 requires cols % 32 == 0 for " +
                                         raw_name);
                        const std::size_t elems =
                            checked_mul_bytes(static_cast<std::size_t>(rows),
                                              static_cast<std::size_t>(cols), "q8_0 elems");
                        const std::size_t n_blk = elems / 32u;
                        SEPPIA_CHECK(ti->bytes == n_blk * 34u,
                                     "nemochonk::load: q8_0 byte size mismatch for " + raw_name);
                        cuda::DeviceBuffer raw_tmp(ti->bytes);
                        stream_tensor_to_dev(bundle, *ti, raw_tmp.data(), uploader, stream);
                        void* qs_dst = heap.alloc(elems, model::k_align_bytes);
                        void* ds_dst = heap.alloc(n_blk * sizeof(uint16_t), model::k_align_bytes);
                        kernels::dense::split_q8_0(raw_tmp.data(), n_blk, qs_dst, ds_dst, stream);
                        cuda::sync_setup(stream);
                        return weights::Dense{qs_dst, ds_dst, nullptr, nullptr, rows, cols, 0,
                                              weights::DenseFormat::q8_0};
                    }
                    void* dst = heap.alloc(ti->bytes, model::k_align_bytes);
                    stream_tensor_to_dev(bundle, *ti, dst, uploader, stream);
                    return weights::Dense{dst, nullptr, nullptr, nullptr, rows, cols, 0, *df};
                }
                if (*df != weights::DenseFormat::bf16) {
                    const auto expect_bytes = weights::storage_bytes(
                        ti->storage, static_cast<std::size_t>(cols),
                        static_cast<std::size_t>(rows));
                    SEPPIA_CHECK(expect_bytes.has_value() && ti->bytes == *expect_bytes,
                                 "nemochonk::load: quantized dense byte size mismatch for " +
                                     raw_name);
                    const std::size_t elems = checked_mul_bytes(
                        static_cast<std::size_t>(rows), static_cast<std::size_t>(cols),
                        "quant dense elems");
                    cuda::DeviceBuffer raw_tmp(ti->bytes);
                    stream_tensor_to_dev(bundle, *ti, raw_tmp.data(), uploader, stream);
                    cuda::DeviceBuffer split_tmp;
                    weights::Dense src{raw_tmp.data(), nullptr, nullptr, nullptr, rows, cols, 0,
                                       *df};
                    if (*df == weights::DenseFormat::q8_0) {
                        const std::size_t n_blk = elems / 32u;
                        const std::size_t qs_aligned = math::align_up(elems, std::size_t{256});
                        const std::size_t ds_bytes = n_blk * sizeof(uint16_t);
                        split_tmp = cuda::DeviceBuffer(qs_aligned + ds_bytes);
                        auto* qs_ptr = static_cast<std::byte*>(split_tmp.data());
                        std::byte* ds_ptr = qs_ptr + qs_aligned;
                        kernels::dense::split_q8_0(raw_tmp.data(), n_blk, qs_ptr, ds_ptr, stream);
                        src = weights::Dense{qs_ptr, ds_ptr, nullptr, nullptr, rows, cols, 0,
                                             weights::DenseFormat::q8_0};
                    }
                    return finish_dequant_dense(heap, canonical, src, rows, cols,
                                                reorder_gdp_updates, gdp_heads, gdp_head_dim);
                }
            }
        }

        const std::string scale_canon =
            std::string(lora::strip_weight_suffix(canonical)) + ".qscale";
        const checkpoint::TensorInfo* scale_ti = !is_gguf ? find_canonical(scale_canon) : nullptr;

        if (!is_gguf && ti->storage == weights::Storage::u8 && scale_ti != nullptr &&
            (scale_ti->storage == weights::Storage::u8 ||
             scale_ti->storage == weights::Storage::fp8_e8m0) &&
            (cols % 32) == 0) {
            const std::size_t expect_w =
                checked_mul_bytes(static_cast<std::size_t>(rows),
                                  static_cast<std::size_t>(cols / 2), "mxfp4 dense bytes");
            const std::size_t expect_s =
                checked_mul_bytes(static_cast<std::size_t>(rows),
                                  static_cast<std::size_t>(cols / 32), "mxfp4 dense scales");
            SEPPIA_CHECK(ti->bytes == expect_w && scale_ti->bytes == expect_s,
                         "nemochonk::load: mxfp4 dense size mismatch for " + raw_name);
            std::vector<uint8_t> raw_w(expect_w);
            std::vector<uint8_t> raw_s(expect_s);
            bundle.read_bytes(ti->name, raw_w.data(), raw_w.size());
            bundle.read_bytes(scale_ti->name, raw_s.data(), raw_s.size());
            std::vector<std::byte> packed(
                checked_mul_bytes(expect_s, std::size_t{17}, "mxfp4 dense packed"));
            repack_mxfp4_even_odd_to_split_half(raw_w.data(), raw_s.data(), packed.data(), rows,
                                                cols);
            if (!lora_hit && !reorder_gdp_updates) {
                void* dst = upload_raw_bytes(heap, packed.data(), packed.size(), stream);
                cuda::sync_setup(stream);
                return weights::Dense{dst, nullptr, nullptr, nullptr, rows, cols, 0,
                                      weights::DenseFormat::mxfp4};
            }
            cuda::DeviceBuffer raw_tmp(packed.size());
            CUDA_CHECK(cudaMemcpyAsync(raw_tmp.data(), packed.data(), packed.size(),
                                       cudaMemcpyHostToDevice, stream));
            const weights::Dense src{raw_tmp.data(), nullptr, nullptr, nullptr, rows, cols, 0,
                                     weights::DenseFormat::mxfp4};
            return finish_dequant_dense(heap, canonical, src, rows, cols, reorder_gdp_updates,
                                        gdp_heads, gdp_head_dim);
        }

        const bool bf16_excluded =
            is_bf16_excluded_from_mxfp8(canonical, is_gdp_block, gdp_lacks_gate_scales);

        if (!is_gguf && !lora_hit && use_qat_mxfp8 && !bf16_excluded && scale_ti != nullptr &&
            weights::is_float_storage(ti->storage) && (cols % 32) == 0 && !reorder_gdp_updates) {
            const std::size_t n_groups = static_cast<std::size_t>(rows) *
                                         static_cast<std::size_t>(cols / 32);
            const std::vector<float> qscale = read_tensor_f32(bundle, scale_ti->name, n_groups);
            const std::vector<uint16_t> w_bf16 = read_tensor_bf16(bundle, raw_name, rows, cols);
            std::vector<uint8_t> fp8_buf(static_cast<std::size_t>(rows) *
                                         static_cast<std::size_t>(cols));
            std::vector<uint8_t> e8m0_lin(n_groups);
            quantize_bf16_mxfp8(w_bf16.data(), qscale.data(), fp8_buf.data(), e8m0_lin.data(), rows,
                                cols);
            const std::size_t swz_bytes = kernels::dense::mxfp8_swizzled_scale_bytes(rows, cols);
            std::vector<uint8_t> e8m0_swz(swz_bytes);
            swizzle_mxfp8_scales_host(e8m0_lin.data(), e8m0_swz.data(), rows, cols);

            void* data_dev = upload_raw_bytes(heap, fp8_buf.data(), fp8_buf.size(), stream);
            void* lin_dev = upload_raw_bytes(heap, e8m0_lin.data(), e8m0_lin.size(), stream);
            void* swz_dev = upload_raw_bytes(heap, e8m0_swz.data(), e8m0_swz.size(), stream);
            cuda::sync_setup(stream);
            if (out_mxfp8_linear_scales != nullptr) *out_mxfp8_linear_scales = std::move(e8m0_lin);
            weights::Dense out{data_dev, lin_dev, nullptr, nullptr, rows, cols, 0,
                               weights::DenseFormat::mxfp8};
            out.swizzled_scales = swz_dev;
            return out;
        }

        std::vector<uint16_t> bf16_host;
        if (ti->storage == weights::Storage::fp8_e4m3 && scale_ti != nullptr) {
            const std::size_t elems =
                checked_mul_bytes(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols),
                                  "fp8 dense elems");
            SEPPIA_CHECK(ti->bytes == elems,
                         "nemochonk::load: fp8 dense size mismatch for " + raw_name);
            std::vector<uint8_t> fp8_raw(ti->bytes);
            bundle.read_bytes(ti->name, fp8_raw.data(), fp8_raw.size());
            bf16_host.resize(elems);
            const std::size_t scale_elems = tensor_numel(*scale_ti);
            const std::size_t n_groups = (cols % 32) == 0
                                             ? (static_cast<std::size_t>(rows) *
                                                static_cast<std::size_t>(cols / 32))
                                             : 0u;
            if (n_groups > 0 && scale_elems == n_groups) {
                const std::vector<float> qscale = read_tensor_f32(bundle, scale_ti->name, n_groups);
                dequant_f8_e4m3_to_bf16(fp8_raw.data(), qscale.data(), bf16_host.data(), rows,
                                        cols);
            } else if (scale_elems == 1u || scale_elems == static_cast<std::size_t>(rows)) {
                const std::vector<float> scales =
                    read_tensor_f32(bundle, scale_ti->name, scale_elems);
                for (int r = 0; r < rows; ++r) {
                    const float s = (scale_elems == 1u) ? scales[0]
                                                        : scales[static_cast<std::size_t>(r)];
                    SEPPIA_CHECK(std::isfinite(s),
                                 "nemochonk::load: non-finite fp8 scale for " + raw_name);
                    const std::size_t row_off =
                        static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
                    for (int c = 0; c < cols; ++c) {
                        const std::size_t idx = row_off + static_cast<std::size_t>(c);
                        bf16_host[idx] = seppia::f32_to_bf16(seppia::fp8_e4m3_to_f32(fp8_raw[idx]) * s);
                    }
                }
            } else {
                SEPPIA_CHECK(false,
                             "nemochonk::load: unsupported fp8 scale shape for " + scale_ti->name);
            }
        } else {
            bf16_host = read_tensor_bf16(bundle, raw_name, rows, cols);
        }

        if (reorder_gdp_updates && lora_hit) {
            const std::size_t bf16_bytes = bf16_host.size() * sizeof(uint16_t);
            cuda::DeviceBuffer bf16_dev(bf16_bytes);
            CUDA_CHECK(cudaMemcpyAsync(bf16_dev.data(), bf16_host.data(), bf16_bytes,
                                       cudaMemcpyHostToDevice, stream));
            return finish_reordered_bf16_dev(heap, canonical, bf16_dev.data(), rows, cols,
                                             gdp_heads, gdp_head_dim);
        }

        if (reorder_gdp_updates) {
            std::vector<uint16_t> reordered(bf16_host.size());
            reorder_updates_bf16(bf16_host.data(), reordered.data(), gdp_heads,
                                 arch.num_householder, gdp_head_dim, cols);
            bf16_host = std::move(reordered);
        }

        if (!is_gguf && !lora_hit && use_online_mxfp8 && (is_gdp_block || allow_online_mxfp8) &&
            (cols % 32) == 0) {
            const std::size_t n_groups =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
            std::vector<uint8_t> fp8_buf(static_cast<std::size_t>(rows) *
                                         static_cast<std::size_t>(cols));
            std::vector<uint8_t> e8m0_lin(n_groups);
            quantize_bf16_mxfp8(bf16_host.data(), nullptr, fp8_buf.data(), e8m0_lin.data(), rows,
                                cols);
            const std::size_t swz_bytes = kernels::dense::mxfp8_swizzled_scale_bytes(rows, cols);
            std::vector<uint8_t> e8m0_swz(swz_bytes);
            swizzle_mxfp8_scales_host(e8m0_lin.data(), e8m0_swz.data(), rows, cols);
            void* data_dev = upload_raw_bytes(heap, fp8_buf.data(), fp8_buf.size(), stream);
            void* lin_dev = upload_raw_bytes(heap, e8m0_lin.data(), e8m0_lin.size(), stream);
            void* swz_dev = upload_raw_bytes(heap, e8m0_swz.data(), e8m0_swz.size(), stream);
            cuda::sync_setup(stream);
            if (out_mxfp8_linear_scales != nullptr) *out_mxfp8_linear_scales = std::move(e8m0_lin);
            weights::Dense out{data_dev, lin_dev, nullptr, nullptr, rows, cols, 0,
                               weights::DenseFormat::mxfp8};
            out.swizzled_scales = swz_dev;
            return out;
        }

        if (!is_gguf && !lora_hit && use_online_gdp_q8 && is_gdp_block && (cols % 32) == 0) {
            const std::size_t elems =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
            const std::size_t n_groups = elems / 32u;
            std::vector<int8_t> qs(elems);
            std::vector<uint16_t> ds(n_groups);
            pack_bf16_to_q8_0_host(bf16_host.data(), qs.data(), ds.data(), rows, cols);
            void* qs_dev = upload_raw_bytes(heap, qs.data(), qs.size(), stream);
            void* ds_dev = upload_raw_bytes(heap, ds.data(), ds.size() * sizeof(uint16_t), stream);
            cuda::sync_setup(stream);
            return weights::Dense{qs_dev, ds_dev, nullptr, nullptr, rows, cols, 0,
                                  weights::DenseFormat::q8_0};
        }

        void* dst = upload_raw_bytes(heap, bf16_host.data(), bf16_host.size() * sizeof(uint16_t),
                                     stream);
        cuda::sync_setup(stream);
        maybe_fold_lora_bf16(canonical, dst, rows, cols);
        return weights::Dense{dst, nullptr, nullptr, nullptr, rows, cols, 0,
                              weights::DenseFormat::bf16};
    }

    float* load_wide_read(cuda::Heap& heap, std::string_view canonical) {
        const std::string raw_name = resolve_key(canonical);
        std::vector<float> vals = read_tensor_f32(bundle, raw_name, k_hc_count);
        if (!is_gguf) {
            std::vector<float> out(k_hc_count);
            wide_read_from_logit(vals.data(), out.data(), k_hc_count);
            vals = std::move(out);
        }
        float* dev = upload_f32_vec(heap, vals, stream);
        cuda::sync_setup(stream);
        return dev;
    }

    float* load_wide_write(cuda::Heap& heap, std::string_view canonical) {
        const std::string raw_name = resolve_key(canonical);
        std::vector<float> vals = read_tensor_f32(bundle, raw_name, k_hc_count);
        if (!is_gguf) {
            std::vector<float> out(k_hc_count);
            wide_write_from_logit(vals.data(), out.data(), k_hc_count);
            vals = std::move(out);
        }
        float* dev = upload_f32_vec(heap, vals, stream);
        cuda::sync_setup(stream);
        return dev;
    }

    float* load_wide_mix(cuda::Heap& heap, std::string_view canonical) {
        const std::string raw_name = resolve_key(canonical);
        std::array<float, k_hc_count> diag{};
        if (is_gguf) {
            const std::vector<float> mat = read_tensor_f32(bundle, raw_name, 9);
            wide_mix_from_gguf_matrix(mat.data(), diag.data());
        } else {
            const std::vector<float> logits = read_tensor_f32(bundle, raw_name, k_hc_count);
            wide_mix_from_retention_logit(logits.data(), diag.data(), k_hc_count,
                                          arch.wide_max_forget);
        }
        float* dev = upload_f32_vec(heap, diag, stream);
        cuda::sync_setup(stream);
        return dev;
    }

    float* load_norm_f32(cuda::Heap& heap, std::string_view canonical, int count) {
        const std::string raw_name = resolve_key(canonical);
        const std::vector<float> vals =
            read_tensor_f32(bundle, raw_name, static_cast<std::size_t>(count));
        float* dev = upload_f32_vec(heap, vals, stream);
        cuda::sync_setup(stream);
        return dev;
    }
};

std::optional<weights::Dense> load_lm_head_q6(LoaderContext& ctx, cuda::Heap& heap, int vocab,
                                              int hidden, Stream stream) {
    if (vocab <= 0 || hidden <= 0 || (hidden % 256) != 0) return std::nullopt;
    if (ctx.has_lora("output.weight")) return std::nullopt;
    if (!ctx.is_gguf && !ctx.resolve_exl3_stem("output.weight").empty()) return std::nullopt;

    const std::string raw_name = ctx.resolve_key("output.weight");
    if (raw_name.empty()) return std::nullopt;
    const checkpoint::TensorInfo* ti = ctx.bundle.find(raw_name);
    if (ti == nullptr) return std::nullopt;
    const bool is_supported_storage =
        ti->storage == weights::Storage::q8_0 || ti->storage == weights::Storage::bf16 ||
        ti->storage == weights::Storage::f16 || ti->storage == weights::Storage::f32;
    if (!is_supported_storage) return std::nullopt;

    const std::size_t row_q6_bytes = static_cast<std::size_t>(hidden / 256) * std::size_t{210};
    const std::size_t q6_total_bytes =
        checked_mul_bytes(static_cast<std::size_t>(vocab), row_q6_bytes, "lm_head q6_k");
    if (ti->bytes <= q6_total_bytes) return std::nullopt;

    const int n_threads = std::clamp(os::probe_cpu_topology().usable_physical_cores, 1, 16);
    auto* dst_dev = static_cast<std::byte*>(heap.alloc(q6_total_bytes, model::k_align_bytes));
    constexpr int k_chunk_rows = 4096;
    std::vector<std::byte> q6_chunk(static_cast<std::size_t>(k_chunk_rows) * row_q6_bytes);

    auto upload_q6_chunks = [&](auto&& pack_range) {
        for (int r0 = 0; r0 < vocab; r0 += k_chunk_rows) {
            const int cur = std::min(k_chunk_rows, vocab - r0);
            pack_range(r0, cur);
            const std::size_t chunk_bytes = static_cast<std::size_t>(cur) * row_q6_bytes;
            CUDA_CHECK(cudaMemcpyAsync(dst_dev + static_cast<std::size_t>(r0) * row_q6_bytes,
                                       q6_chunk.data(), chunk_bytes, cudaMemcpyHostToDevice,
                                       stream));
            cuda::sync_setup(stream);
        }
    };

    if (ti->storage == weights::Storage::q8_0) {
        const std::size_t row_q8_bytes = static_cast<std::size_t>(hidden / 32) * std::size_t{34};
        SEPPIA_CHECK(ti->bytes == static_cast<std::size_t>(vocab) * row_q8_bytes,
                     "nemochonk::load: q8_0 lm_head byte size mismatch");
        std::vector<std::byte> owned_raw;
        const std::byte* src_base = ti->data;
        if (src_base == nullptr) {
            owned_raw.resize(ti->bytes);
            ctx.bundle.read_bytes(ti->name, owned_raw.data(), owned_raw.size());
            src_base = owned_raw.data();
        }
        upload_q6_chunks([&](int r0, int cur) {
            const std::byte* chunk_src = src_base + static_cast<std::size_t>(r0) * row_q8_bytes;
            parallel_for_chunks(cur, n_threads, [&](int beg, int end) {
                pack_q8_0_to_q6_k_host(chunk_src + static_cast<std::size_t>(beg) * row_q8_bytes,
                                       q6_chunk.data() + static_cast<std::size_t>(beg) * row_q6_bytes,
                                       end - beg, hidden);
            });
        });
    } else if (ti->storage == weights::Storage::bf16) {
        const std::size_t row_bf16_bytes = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        SEPPIA_CHECK(ti->bytes == static_cast<std::size_t>(vocab) * row_bf16_bytes,
                     "nemochonk::load: bf16 lm_head byte size mismatch");
        std::vector<uint16_t> owned_bf16;
        std::vector<uint16_t> aligned_chunk;
        const uint16_t* src_base = nullptr;
        const bool aligned_mmap =
            ti->data != nullptr &&
            (reinterpret_cast<std::uintptr_t>(ti->data) % alignof(uint16_t)) == 0u;
        if (aligned_mmap) {
            src_base = reinterpret_cast<const uint16_t*>(ti->data);
        } else if (ti->data == nullptr) {
            owned_bf16 = read_tensor_bf16(ctx.bundle, raw_name, vocab, hidden);
            src_base = owned_bf16.data();
        } else {
            aligned_chunk.resize(static_cast<std::size_t>(k_chunk_rows) *
                                 static_cast<std::size_t>(hidden));
        }
        upload_q6_chunks([&](int r0, int cur) {
            const uint16_t* chunk_src = nullptr;
            if (src_base != nullptr) {
                chunk_src =
                    src_base + static_cast<std::size_t>(r0) * static_cast<std::size_t>(hidden);
            } else {
                std::memcpy(aligned_chunk.data(),
                            ti->data + static_cast<std::size_t>(r0) * row_bf16_bytes,
                            static_cast<std::size_t>(cur) * row_bf16_bytes);
                chunk_src = aligned_chunk.data();
            }
            parallel_for_chunks(cur, n_threads, [&](int beg, int end) {
                pack_bf16_to_q6_k_host(
                    chunk_src + static_cast<std::size_t>(beg) * static_cast<std::size_t>(hidden),
                    q6_chunk.data() + static_cast<std::size_t>(beg) * row_q6_bytes, end - beg,
                    hidden);
            });
        });
    } else {
        const std::size_t total_elems =
            checked_mul_bytes(static_cast<std::size_t>(vocab), static_cast<std::size_t>(hidden),
                              "lm_head f32 elems");
        const std::vector<float> f32_all = read_tensor_f32(ctx.bundle, raw_name, total_elems);
        upload_q6_chunks([&](int r0, int cur) {
            const float* chunk_src =
                f32_all.data() + static_cast<std::size_t>(r0) * static_cast<std::size_t>(hidden);
            parallel_for_chunks(cur, n_threads, [&](int beg, int end) {
                pack_f32_to_q6_k_host(
                    chunk_src + static_cast<std::size_t>(beg) * static_cast<std::size_t>(hidden),
                    q6_chunk.data() + static_cast<std::size_t>(beg) * row_q6_bytes, end - beg,
                    hidden);
            });
        });
    }

    if (ti->mapped != nullptr && ti->data != nullptr) {
        ti->mapped->advise_dontneed_range(ti->data, ti->bytes);
    }

    char msg[160];
    std::snprintf(msg, sizeof(msg), "nemochonk: lm_head quantized to Q6_K (%.1f MiB -> %.1f MiB)",
                  static_cast<double>(ti->bytes) / static_cast<double>(std::size_t{1} << 20),
                  static_cast<double>(q6_total_bytes) / static_cast<double>(std::size_t{1} << 20));
    log::info(msg);
    return weights::Dense{dst_dev, nullptr, nullptr, nullptr, vocab, hidden, 0,
                          weights::DenseFormat::q6_k};
}

std::shared_ptr<RepackedMxfp4Owner> open_or_build_repacked_mxfp4_mmap(
    const RuntimeConfig& cfg, const LoaderContext& ctx, const std::vector<int>& spilled_blocks,
    int num_experts, std::size_t w1_exp_bytes, std::size_t w2_exp_bytes,
    std::size_t& out_w2_plane_off, std::size_t& out_layer_stride) {
    constexpr std::size_t k_align = os::DirectWriter::k_align_bytes;
    const std::size_t w1_plane_bytes =
        checked_mul_bytes(static_cast<std::size_t>(num_experts), w1_exp_bytes, "repack w1 plane");
    const std::size_t w2_plane_bytes =
        checked_mul_bytes(static_cast<std::size_t>(num_experts), w2_exp_bytes, "repack w2 plane");
    const std::size_t w1_aligned = math::align_up(w1_plane_bytes, k_align);
    const std::size_t w2_aligned = math::align_up(w2_plane_bytes, k_align);
    const std::size_t layer_stride = w1_aligned + w2_aligned;
    const std::size_t total_file_bytes =
        sizeof(RepackedMxfp4Header) +
        checked_mul_bytes(spilled_blocks.size(), layer_stride, "repack total bytes");
    out_w2_plane_off = w1_aligned;
    out_layer_stride = layer_stride;

    uint64_t bhash = k_fnv_offset;
    for (int b : spilled_blocks) bhash = hash_mix(bhash, static_cast<uint64_t>(b));

    RepackedMxfp4Header hdr{};
    hdr.num_layers = static_cast<uint32_t>(spilled_blocks.size());
    hdr.experts = static_cast<uint32_t>(num_experts);
    hdr.fingerprint = qcache::fingerprint(cfg.model_path, cfg.extra_weights);
    hdr.blocks_hash = bhash;
    hdr.w1_stride_bytes = w1_exp_bytes;
    hdr.w2_stride_bytes = w2_exp_bytes;
    hdr.w2_plane_offset_bytes = w1_aligned;
    hdr.layer_stride_bytes = layer_stride;
    hdr.total_file_bytes = total_file_bytes;

    const qcache::Config qc = qcache::config();
    if (qc.enabled) {
        if (auto existing = find_repacked_mxfp4_cache(cfg.model_path, qc.dir, hdr)) {
            auto owner = std::make_shared<RepackedMxfp4Owner>();
            owner->file = std::move(*existing);
            char msg[192];
            std::snprintf(msg, sizeof(msg),
                          "nemochonk: repacked MXFP4 mmap cache hit (%.2f GiB)",
                          static_cast<double>(total_file_bytes) /
                              static_cast<double>(std::size_t{1} << 30));
            log::info(msg);
            return owner;
        }
    }

    const std::filesystem::path cache_dir =
        choose_repack_cache_dir(cfg.model_path, qc.dir, total_file_bytes);
    const std::filesystem::path final_path =
        cache_dir / repacked_mxfp4_cache_filename(hdr.fingerprint);

    const std::filesystem::path tmp_path = os::unique_temp_path(final_path);
    const std::size_t plane_buf_bytes = std::max(w1_aligned, w2_aligned);
    std::unique_ptr<std::byte, AlignedBufferDeleter> plane_buf(
        static_cast<std::byte*>(os::alloc_aligned(plane_buf_bytes, k_align)));
    const int n_threads = std::clamp(os::probe_cpu_topology().usable_physical_cores, 1, 16);

    char start_msg[224];
    std::snprintf(start_msg, sizeof(start_msg),
                  "nemochonk: building repacked MXFP4 mmap file (%.2f GiB, %zu layers)...",
                  static_cast<double>(total_file_bytes) /
                      static_cast<double>(std::size_t{1} << 30),
                  spilled_blocks.size());
    log::info(start_msg);

    struct TempFileGuard {
        std::filesystem::path path;
        ~TempFileGuard() noexcept {
            if (!path.empty()) {
                std::error_code ec;
                std::filesystem::remove(path, ec);
            }
        }
    } tmp_guard{tmp_path};

    {
        os::DirectWriter writer(tmp_path, total_file_bytes);
        writer.write_at(0, &hdr, sizeof(hdr));

        for (std::size_t si = 0; si < spilled_blocks.size(); ++si) {
            const int b = spilled_blocks[si];
            const std::string pfx = "blk." + std::to_string(b) + ".";
            const std::size_t layer_base = sizeof(RepackedMxfp4Header) + si * layer_stride;

            std::vector<const checkpoint::TensorInfo*> w1_tis(static_cast<std::size_t>(num_experts));
            std::vector<const checkpoint::TensorInfo*> s1_tis(static_cast<std::size_t>(num_experts));
            std::vector<const checkpoint::TensorInfo*> w2_tis(static_cast<std::size_t>(num_experts));
            std::vector<const checkpoint::TensorInfo*> s2_tis(static_cast<std::size_t>(num_experts));
            for (int e = 0; e < num_experts; ++e) {
                const std::string ep = pfx + "experts." + std::to_string(e) + ".";
                w1_tis[static_cast<std::size_t>(e)] = ctx.find_canonical(ep + "w1.weight");
                s1_tis[static_cast<std::size_t>(e)] = ctx.find_canonical(ep + "w1.weight_scale");
                w2_tis[static_cast<std::size_t>(e)] = ctx.find_canonical(ep + "w2.weight");
                s2_tis[static_cast<std::size_t>(e)] = ctx.find_canonical(ep + "w2.weight_scale");
                SEPPIA_CHECK(w1_tis[static_cast<std::size_t>(e)] &&
                                 s1_tis[static_cast<std::size_t>(e)] &&
                                 w2_tis[static_cast<std::size_t>(e)] &&
                                 s2_tis[static_cast<std::size_t>(e)],
                             "nemochonk::load: missing safetensors MXFP4 expert tensor");
            }

            auto repack_plane = [&](const std::vector<const checkpoint::TensorInfo*>& w_tis,
                                    const std::vector<const checkpoint::TensorInfo*>& s_tis,
                                    std::size_t exp_bytes, int rows, int cols,
                                    std::size_t aligned_bytes, std::size_t file_off) {
                parallel_for_chunks(num_experts, n_threads, [&](int beg, int end) {
                    std::vector<uint8_t> raw_w;
                    std::vector<uint8_t> raw_s;
                    for (int e = beg; e < end; ++e) {
                        const checkpoint::TensorInfo* wt = w_tis[static_cast<std::size_t>(e)];
                        const checkpoint::TensorInfo* st = s_tis[static_cast<std::size_t>(e)];
                        const uint8_t* w_ptr = nullptr;
                        const uint8_t* s_ptr = nullptr;
                        if (wt->data != nullptr && st->data != nullptr) {
                            w_ptr = reinterpret_cast<const uint8_t*>(wt->data);
                            s_ptr = reinterpret_cast<const uint8_t*>(st->data);
                        } else {
                            raw_w.resize(wt->bytes);
                            raw_s.resize(st->bytes);
                            ctx.bundle.read_bytes(wt->name, raw_w.data(), raw_w.size());
                            ctx.bundle.read_bytes(st->name, raw_s.data(), raw_s.size());
                            w_ptr = raw_w.data();
                            s_ptr = raw_s.data();
                        }
                        repack_mxfp4_even_odd_to_split_half(
                            w_ptr, s_ptr,
                            plane_buf.get() + static_cast<std::size_t>(e) * exp_bytes, rows, cols);
                    }
                });
                const std::size_t used = static_cast<std::size_t>(num_experts) * exp_bytes;
                if (aligned_bytes > used) {
                    std::memset(plane_buf.get() + used, 0, aligned_bytes - used);
                }
                writer.write_at(file_off, plane_buf.get(), aligned_bytes);
                writer.flush_range(file_off, aligned_bytes);
                for (int e = 0; e < num_experts; ++e) {
                    const checkpoint::TensorInfo* wt = w_tis[static_cast<std::size_t>(e)];
                    const checkpoint::TensorInfo* st = s_tis[static_cast<std::size_t>(e)];
                    if (wt->mapped != nullptr && wt->data != nullptr) {
                        wt->mapped->advise_dontneed_range(wt->data, wt->bytes);
                    }
                    if (st->mapped != nullptr && st->data != nullptr) {
                        st->mapped->advise_dontneed_range(st->data, st->bytes);
                    }
                }
            };

            repack_plane(w1_tis, s1_tis, w1_exp_bytes, ctx.arch.moe_inter_size,
                         ctx.arch.moe_latent_dim, w1_aligned, layer_base);
            repack_plane(w2_tis, s2_tis, w2_exp_bytes, ctx.arch.moe_latent_dim,
                         ctx.arch.moe_inter_size, w2_aligned, layer_base + w1_aligned);
        }

        writer.truncate_and_close(total_file_bytes);
    }

    auto owner = std::make_shared<RepackedMxfp4Owner>();
    if (qc.enabled) {
        os::atomic_replace(tmp_path, final_path, true);
        tmp_guard.path.clear();
        owner->file = os::MappedFile(final_path);
    } else {
        owner->unlink_on_close = tmp_path;
        tmp_guard.path.clear();
        owner->file = os::MappedFile(tmp_path);
    }
    SEPPIA_CHECK(validate_repacked_mxfp4_header(owner->file, hdr),
                 "nemochonk::load: repacked MXFP4 mmap validation failed");
    return owner;
}

std::optional<lora::Alias> resolve_lora_alias_cb(const void* ctx, std::string_view raw_key) {
    const auto* sched = static_cast<const Schedule*>(ctx);
    const std::string_view stripped = lora::strip_prefixes(raw_key);
    if (stripped.starts_with("blk.")) {
        return lora::Alias{.target_key = std::string(stripped), .row_offset = 0};
    }
    const std::string with_w = std::string(stripped) + ".weight";
    const auto mapped = map_safetensors_key(with_w, *sched);
    if (mapped.has_value() && !mapped->is_ignored && !mapped->canonical.empty()) {
        return lora::Alias{
            .target_key = std::string(lora::strip_weight_suffix(mapped->canonical)),
            .row_offset = 0,
        };
    }
    return std::nullopt;
}

std::vector<lora::Linear> build_lora_linear_table(const ArchConfig& arch) {
    std::vector<lora::Linear> out;
    const int d = arch.base.hidden;
    const int h = arch.base.gdn_k_heads;
    const int qk = arch.base.gdn_head_dim;
    const int vd = arch.gdp_v_head_dim;
    const int r = arch.num_householder;
    const int qh = arch.base.q_heads;
    const int hd = arch.base.head_dim;
    const int ih = arch.base.indexer_q_heads;
    const int id = arch.base.indexer_head_dim;

    for (int b = 0; b < arch.schedule.num_blocks(); ++b) {
        const BlockSpec& blk = arch.schedule.blocks[static_cast<std::size_t>(b)];
        const std::string pfx = "blk." + std::to_string(b) + ".";
        if (blk.mixer == MixerKind::gdp) {
            out.push_back({pfx + "attn_q", h * qk, d});
            out.push_back({pfx + "attn_k", r * h * qk, d});
            out.push_back({pfx + "attn_v", r * h * vd, d});
            out.push_back({pfx + "attn_gate", h * vd, d});
            out.push_back({pfx + "ssm_alpha", h, d});
            out.push_back({pfx + "ssm_beta", r * h, d});
            out.push_back({pfx + "attn_output", d, h * vd});
        } else {
            out.push_back({pfx + "attn_q", qh * hd, d});
            out.push_back({pfx + "attn_k", hd, d});
            out.push_back({pfx + "attn_v", hd, d});
            out.push_back({pfx + "attn_output", d, qh * hd});
            out.push_back({pfx + "indexer.attn_q_b", ih * id, d});
            out.push_back({pfx + "indexer.attn_k", id, d});
            out.push_back({pfx + "indexer.proj", ih, d});
        }
        if (blk.ffn == FfnKind::dense) {
            out.push_back({pfx + "ffn_up", arch.dense_inter_size, d});
            out.push_back({pfx + "ffn_down", d, arch.dense_inter_size});
        } else if (blk.ffn == FfnKind::moe) {
            out.push_back({pfx + "ffn_latent_down", arch.moe_latent_dim, d});
            out.push_back({pfx + "ffn_latent_up", d, arch.moe_latent_dim});
            out.push_back({pfx + "ffn_up_shexp", arch.moe_inter_size, d});
            out.push_back({pfx + "ffn_down_shexp", d, arch.moe_inter_size});
        }
    }
    return out;
}

}  // namespace

bool can_stack_same_storage(const weights::Dense& a, const weights::Dense& b) noexcept {
    if (a.data == nullptr || b.data == nullptr) return false;
    if (a.format != b.format || a.layout != b.layout || a.cols != b.cols) return false;
    if (a.layout != weights::DenseLayout::row_major || a.group_elems != 0 || b.group_elems != 0) {
        return false;
    }
    if (a.row_map != nullptr || b.row_map != nullptr || a.strip_map != nullptr ||
        b.strip_map != nullptr || a.zeros != nullptr || b.zeros != nullptr) {
        return false;
    }
    if (a.format == weights::DenseFormat::mxfp8 || a.format == weights::DenseFormat::q8_0) {
        return a.scales != nullptr && b.scales != nullptr && (a.cols % 32) == 0;
    }
    if (a.scales != nullptr || b.scales != nullptr) return false;
    const weights::FormatSpec sp = weights::dense_spec(a.format);
    return sp.qk > 0 && (a.cols % sp.qk) == 0 && sp.block_bytes > 0;
}

StackedProjGroup build_stacked_proj_group(
    cuda::Heap& heap, const std::vector<std::pair<weights::Dense, bool>>& items,
    const std::vector<std::vector<uint8_t>>& mxfp8_linear_scales, Stream stream) {
    StackedProjGroup grp{};
    const int n = static_cast<int>(items.size());
    grp.slices.resize(static_cast<std::size_t>(n));
    int global_row = 0;

    int i = 0;
    while (i < n) {
        int j = i + 1;
        if (!items[static_cast<std::size_t>(i)].second) {
            while (j < n && !items[static_cast<std::size_t>(j)].second &&
                   can_stack_same_storage(items[static_cast<std::size_t>(i)].first,
                                          items[static_cast<std::size_t>(j)].first)) {
                ++j;
            }
        }

        const int run_idx = static_cast<int>(grp.runs.size());
        grp.run_global_row_offset.push_back(global_row);

        if (j == i + 1) {
            weights::Dense w = items[static_cast<std::size_t>(i)].first;
            if (w.format == weights::DenseFormat::q8_0) {
                SEPPIA_CHECK(w.scales != nullptr,
                             "nemochonk::build_stacked_proj_group: q8_0 requires split scales");
                const std::size_t elems = static_cast<std::size_t>(w.rows) *
                                          static_cast<std::size_t>(w.cols);
                const std::size_t ds_bytes = (elems / 32) * sizeof(uint16_t);
                void* qs_dst = heap.alloc(elems, model::k_align_bytes);
                void* ds_dst = heap.alloc(ds_bytes, model::k_align_bytes);
                CUDA_CHECK(cudaMemcpyAsync(qs_dst, w.data, elems, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(
                    cudaMemcpyAsync(ds_dst, w.scales, ds_bytes, cudaMemcpyDeviceToDevice, stream));
                w.data = qs_dst;
                w.scales = ds_dst;
            } else {
                const std::size_t b = dense_data_bytes(w);
                if (b > 0 && w.data != nullptr) {
                    void* dst = heap.alloc(b, model::k_align_bytes);
                    CUDA_CHECK(cudaMemcpyAsync(dst, w.data, b, cudaMemcpyDeviceToDevice, stream));
                    w.data = dst;
                }
            }
            if (w.format == weights::DenseFormat::mxfp8) {
                const auto& ls = mxfp8_linear_scales[static_cast<std::size_t>(i)];
                if (!ls.empty()) {
                    const std::size_t swz_bytes =
                        kernels::dense::mxfp8_swizzled_scale_bytes(w.rows, w.cols);
                    std::vector<uint8_t> swz_all(swz_bytes);
                    swizzle_mxfp8_scales_host(ls.data(), swz_all.data(), w.rows, w.cols);
                    w.scales = upload_raw_bytes(heap, ls.data(), ls.size(), stream);
                    w.swizzled_scales = upload_raw_bytes(heap, swz_all.data(), swz_all.size(), stream);
                    cuda::sync_setup(stream);
                }
            }
            grp.runs.push_back(w);
            grp.slices[static_cast<std::size_t>(i)] = ProjSlice{
                .run_idx = run_idx,
                .row_offset_in_run = 0,
                .rows = w.rows,
                .global_row_offset = global_row,
            };
            global_row += w.rows;
        } else {
            const weights::Dense& w0 = items[static_cast<std::size_t>(i)].first;
            int total_run_rows = 0;
            std::size_t total_data_bytes = 0;
            for (int k = i; k < j; ++k) {
                const weights::Dense& wk = items[static_cast<std::size_t>(k)].first;
                grp.slices[static_cast<std::size_t>(k)] = ProjSlice{
                    .run_idx = run_idx,
                    .row_offset_in_run = total_run_rows,
                    .rows = wk.rows,
                    .global_row_offset = global_row + total_run_rows,
                };
                total_run_rows += wk.rows;
                total_data_bytes +=
                    (w0.format == weights::DenseFormat::q8_0)
                        ? (static_cast<std::size_t>(wk.rows) * static_cast<std::size_t>(wk.cols))
                        : dense_data_bytes(wk);
            }

            weights::Dense combined = w0;
            combined.rows = total_run_rows;
            combined.scales = nullptr;
            combined.swizzled_scales = nullptr;

            if (w0.format == weights::DenseFormat::q8_0) {
                const std::size_t total_ds_bytes = (total_data_bytes / 32u) * sizeof(uint16_t);
                auto* combined_qs =
                    static_cast<std::byte*>(heap.alloc(total_data_bytes, model::k_align_bytes));
                auto* combined_ds =
                    static_cast<std::byte*>(heap.alloc(total_ds_bytes, model::k_align_bytes));
                std::size_t qs_off = 0;
                std::size_t ds_off = 0;
                for (int k = i; k < j; ++k) {
                    const weights::Dense& wk = items[static_cast<std::size_t>(k)].first;
                    const std::size_t qs_b =
                        static_cast<std::size_t>(wk.rows) * static_cast<std::size_t>(wk.cols);
                    const std::size_t ds_b = (qs_b / 32u) * sizeof(uint16_t);
                    CUDA_CHECK(cudaMemcpyAsync(combined_qs + qs_off, wk.data, qs_b,
                                               cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(combined_ds + ds_off, wk.scales, ds_b,
                                               cudaMemcpyDeviceToDevice, stream));
                    qs_off += qs_b;
                    ds_off += ds_b;
                }
                combined.data = combined_qs;
                combined.scales = combined_ds;
            } else {
                auto* combined_data =
                    static_cast<std::byte*>(heap.alloc(total_data_bytes, model::k_align_bytes));
                std::size_t cur_off = 0;
                for (int k = i; k < j; ++k) {
                    const weights::Dense& wk = items[static_cast<std::size_t>(k)].first;
                    const std::size_t b = dense_data_bytes(wk);
                    CUDA_CHECK(cudaMemcpyAsync(combined_data + cur_off, wk.data, b,
                                               cudaMemcpyDeviceToDevice, stream));
                    cur_off += b;
                }
                combined.data = combined_data;
            }

            if (w0.format == weights::DenseFormat::mxfp8) {
                const int n_blks = w0.cols / 32;
                std::vector<uint8_t> lin_all(static_cast<std::size_t>(total_run_rows) *
                                             static_cast<std::size_t>(n_blks));
                std::size_t s_off = 0;
                for (int k = i; k < j; ++k) {
                    const auto& ls = mxfp8_linear_scales[static_cast<std::size_t>(k)];
                    std::memcpy(lin_all.data() + s_off, ls.data(), ls.size());
                    s_off += ls.size();
                }
                SEPPIA_CHECK(s_off == lin_all.size(),
                             "nemochonk::build_stacked_proj_group: mxfp8 scale size mismatch");
                const std::size_t swz_bytes =
                    kernels::dense::mxfp8_swizzled_scale_bytes(total_run_rows, w0.cols);
                std::vector<uint8_t> swz_all(swz_bytes);
                swizzle_mxfp8_scales_host(lin_all.data(), swz_all.data(), total_run_rows, w0.cols);
                combined.scales = upload_raw_bytes(heap, lin_all.data(), lin_all.size(), stream);
                combined.swizzled_scales =
                    upload_raw_bytes(heap, swz_all.data(), swz_all.size(), stream);
                cuda::sync_setup(stream);
            }

            grp.runs.push_back(combined);
            global_row += total_run_rows;
        }
        i = j;
    }

    grp.total_rows = global_row;
    return grp;
}

bool StackedProjGroup::any_run_uses_q8(int rows) const noexcept {
    if (rows <= 0 || rows > k_max_decode_m) return false;
    for (const weights::Dense& w : runs) {
        if (kernels::dense::can_prepare_q8_1(w, rows)) return true;
    }
    return false;
}

bool StackedProjGroup::any_run_needs_sum(int rows) const noexcept {
    if (rows <= 0 || rows > k_max_decode_m) return false;
    for (const weights::Dense& w : runs) {
        if (kernels::dense::can_prepare_q8_1(w, rows) && kernels::dense::q8_1_needs_sum(w.format)) {
            return true;
        }
    }
    return false;
}

void StackedProjGroup::forward(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                               const gpu::Facts& facts, const gpu::Paths& paths,
                               std::span<__nv_bfloat16*> out_slices,
                               int contiguous_prefix_slices,
                               const kernels::dense::Q8Scratch* q8_in) const {
    SEPPIA_CHECK(out_slices.size() == slices.size(),
                 "StackedProjGroup::forward: out_slices size mismatch");
    const int rows = x.rows;
    const bool have_q8 = (q8_in != nullptr && q8_in->qs != nullptr && q8_in->ds != nullptr &&
                          rows <= k_max_decode_m);
    if (rows == 1) {
        auto all_buf = c.alloc<__nv_bfloat16>(1, total_rows);
        for (std::size_t r = 0; r < runs.size(); ++r) {
            nn::Tensor<__nv_bfloat16> dst{all_buf.data + run_global_row_offset[r], 1, runs[r].rows};
            if (have_q8 && kernels::dense::can_prepare_q8_1(runs[r], 1)) {
                if (!c.is_measuring()) {
                    kernels::dense::gemv_bf16_prepared(x.data, 1, x.cols, runs[r], dst.data, *q8_in,
                                                       facts, paths, c.stream);
                }
            } else {
                nn::Linear lin{runs[r], nullptr, &facts, &paths};
                lin.forward(c, x, dst);
            }
        }
        for (std::size_t s = 0; s < slices.size(); ++s) {
            out_slices[s] = all_buf.data + slices[s].global_row_offset;
        }
        return;
    }

    std::vector<nn::Tensor<__nv_bfloat16>> run_outs(runs.size());
    for (std::size_t r = 0; r < runs.size(); ++r) {
        if (have_q8 && kernels::dense::can_prepare_q8_1(runs[r], rows)) {
            run_outs[r] = c.alloc<__nv_bfloat16>(rows, runs[r].rows);
            if (!c.is_measuring()) {
                kernels::dense::gemv_bf16_prepared(x.data, rows, x.cols, runs[r], run_outs[r].data,
                                                   *q8_in, facts, paths, c.stream);
            }
        } else {
            nn::Linear lin{runs[r], nullptr, &facts, &paths};
            run_outs[r] = lin(c, x);
        }
    }

    int prefix_cols = 0;
    for (int s = 0; s < contiguous_prefix_slices; ++s) {
        prefix_cols += slices[static_cast<std::size_t>(s)].rows;
    }

    if (contiguous_prefix_slices > 0) {
        bool already_contiguous = true;
        const int r0 = slices[0].run_idx;
        if (runs[static_cast<std::size_t>(r0)].rows != prefix_cols) {
            already_contiguous = false;
        } else {
            for (int s = 0; s < contiguous_prefix_slices; ++s) {
                if (slices[static_cast<std::size_t>(s)].run_idx != r0) {
                    already_contiguous = false;
                    break;
                }
            }
        }
        if (already_contiguous) {
            out_slices[0] = run_outs[static_cast<std::size_t>(r0)].data;
            for (int s = 1; s < contiguous_prefix_slices; ++s) {
                out_slices[static_cast<std::size_t>(s)] =
                    run_outs[static_cast<std::size_t>(r0)].data +
                    slices[static_cast<std::size_t>(s)].row_offset_in_run;
            }
        } else {
            auto prefix_buf = c.alloc<__nv_bfloat16>(rows, prefix_cols);
            int dst_col = 0;
            for (int s = 0; s < contiguous_prefix_slices; ++s) {
                const ProjSlice& sl = slices[static_cast<std::size_t>(s)];
                const auto& ro = run_outs[static_cast<std::size_t>(sl.run_idx)];
                if (!c.is_measuring()) {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        prefix_buf.data + dst_col,
                        static_cast<std::size_t>(prefix_cols) * sizeof(uint16_t),
                        ro.data + sl.row_offset_in_run,
                        static_cast<std::size_t>(ro.cols) * sizeof(uint16_t),
                        static_cast<std::size_t>(sl.rows) * sizeof(uint16_t),
                        static_cast<std::size_t>(rows), cudaMemcpyDeviceToDevice, c.stream));
                }
                dst_col += sl.rows;
            }
            out_slices[0] = prefix_buf.data;
            for (int s = 1; s < contiguous_prefix_slices; ++s) {
                out_slices[static_cast<std::size_t>(s)] =
                    prefix_buf.data + slices[static_cast<std::size_t>(s)].global_row_offset;
            }
        }
    }

    for (std::size_t s = static_cast<std::size_t>(contiguous_prefix_slices); s < slices.size();
         ++s) {
        const ProjSlice& sl = slices[s];
        const auto& ro = run_outs[static_cast<std::size_t>(sl.run_idx)];
        if (ro.cols == sl.rows && sl.row_offset_in_run == 0) {
            out_slices[s] = ro.data;
        } else {
            auto dst = c.alloc<__nv_bfloat16>(rows, sl.rows);
            if (!c.is_measuring()) {
                kernels_nc::strided_slice_rows_bf16(ro.data, ro.cols, dst.data,
                                                    sl.row_offset_in_run, sl.rows, rows, c.stream);
            }
            out_slices[s] = dst.data;
        }
    }
}

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& /*model*/,
                                      Stream stream) {
    auto w = std::make_unique<Weights>();
    w->arch = load_arch_config(cfg.model_path);
    const ArchConfig& arch = w->arch;
    const ModelConfig& m = arch.base;

    auto bundle_ptr = std::make_shared<checkpoint::Bundle>(cfg.model_path, cfg.extra_weights);
    const checkpoint::Bundle& bundle = *bundle_ptr;
    const bool is_gguf = bundle.gguf() != nullptr;

    bool use_qat_mxfp8 = false;
    bool use_online_mxfp8 = false;
    bool use_online_gdp_q8 = false;
    const weights::DenseFormat dense_pref = cfg.profile.precision.dense;
    if (cfg.facts.has_block_scaled_mma &&
        (dense_pref == weights::DenseFormat::mxfp8 || dense_pref == weights::DenseFormat::fp8)) {
        use_qat_mxfp8 = true;
        use_online_mxfp8 = (dense_pref == weights::DenseFormat::mxfp8);
    } else if (dense_pref == weights::DenseFormat::mxfp8) {
        perf::state().note("mxfp8_unsupported_arch",
                           "nemochonk: --quant dense=mxfp8 requires sm_120+; using bf16");
    } else if (dense_pref == weights::DenseFormat::q8_0 ||
               dense_pref == weights::DenseFormat::q6_k) {
        use_online_gdp_q8 = true;
    }

    cuda::Uploader uploader;
    LoaderContext ctx{
        .cfg = cfg,
        .arch = arch,
        .bundle = bundle,
        .is_gguf = is_gguf,
        .use_qat_mxfp8 = use_qat_mxfp8,
        .use_online_mxfp8 = use_online_mxfp8,
        .use_online_gdp_q8 = use_online_gdp_q8,
        .uploader = uploader,
        .stream = stream,
    };

    if (!is_gguf) {
        std::vector<std::string_view> all_names;
        for (std::string_view nm : bundle.names()) all_names.push_back(nm);
        ctx.st_map = build_safetensors_key_map(all_names, arch.schedule);
    }

    for (std::string_view nm : bundle.names()) {
        if (is_mtp_key(nm, arch.schedule.num_blocks())) {
            w->has_embedded_mtp = true;
            break;
        }
    }

    if (!cfg.loras.empty()) {
        std::vector<lora::File> lfiles;
        lfiles.reserve(cfg.loras.size());
        for (const auto& [p, sc] : cfg.loras) {
            lfiles.push_back(lora::File{.path = p, .strength = sc, .apply = lora::Apply::fold});
        }
        const auto linears = build_lora_linear_table(arch);
        lora::KeyPolicy kp{};
        kp.ctx = &arch.schedule;
        kp.alias = &resolve_lora_alias_cb;
        kp.expected_arch = "nemochonk";
        ctx.lora_stack = lora::open(lfiles, linears, kp);
        for (const std::string& tgt : lora::matched_targets(*ctx.lora_stack, lora::Apply::fold)) {
            if (tgt.find("_exps") != std::string::npos ||
                tgt.find(".experts.") != std::string::npos) {
                throw std::invalid_argument(
                    "nemochonk: routed-expert LoRA is not supported for non-gated experts");
            }
        }
    }

    const std::size_t reserve_bytes = cuda::choose_default_reserve_bytes(
        cfg.facts.vram_bytes > 0 ? cfg.facts.vram_bytes : (std::size_t{24} << 30));
    w->heap = cuda::vmm_supported() ? cuda::Heap{} : cuda::Heap::make_fallback();
    if (!w->heap.is_fallback()) w->heap.reserve(reserve_bytes);

    w->embed_residency = EmbedResidency::vram;
    w->embed_on_host = false;
    {
        const std::string emb_raw = ctx.resolve_key("token_embd.weight");
        const checkpoint::TensorInfo* emb_ti = bundle.find(emb_raw);
        SEPPIA_CHECK(emb_ti != nullptr, "nemochonk::load: missing token_embd.weight");
        if (cfg.profile.is_embed_host) {
            const std::size_t bf16_bytes =
                checked_mul_bytes(static_cast<std::size_t>(m.vocab_size),
                                  static_cast<std::size_t>(m.hidden) * sizeof(uint16_t),
                                  "host embed bf16");
            auto populate_host_bf16 = [&](void* dst_ptr) {
                if (emb_ti->storage == weights::Storage::bf16) {
                    bundle.read_bytes(emb_ti->name, dst_ptr, bf16_bytes);
                } else if (weights::is_float_storage(emb_ti->storage)) {
                    const auto bf16 = read_tensor_bf16(bundle, emb_raw, m.vocab_size, m.hidden);
                    std::memcpy(dst_ptr, bf16.data(), bf16_bytes);
                } else {
                    const auto df = model::storage_to_dense(emb_ti->storage);
                    SEPPIA_CHECK(df.has_value(), "nemochonk::load: unsupported embed storage");
                    const weights::FormatSpec sp = weights::dense_spec(*df);
                    SEPPIA_CHECK(sp.qk > 0 && sp.block_bytes > 0 && (m.hidden % sp.qk) == 0,
                                 "nemochonk::load: invalid quantized embed spec");
                    const std::size_t row_raw_bytes =
                        static_cast<std::size_t>(m.hidden / sp.qk) * sp.block_bytes;
                    std::vector<std::byte> all_raw(emb_ti->bytes);
                    bundle.read_bytes(emb_ti->name, all_raw.data(), all_raw.size());
                    constexpr int k_chunk_rows = 8192;
                    const std::size_t chunk_raw_max =
                        static_cast<std::size_t>(k_chunk_rows) * row_raw_bytes;
                    const std::size_t chunk_bf16_max =
                        static_cast<std::size_t>(k_chunk_rows) * static_cast<std::size_t>(m.hidden) *
                        sizeof(uint16_t);
                    cuda::DeviceBuffer raw_dev(chunk_raw_max);
                    cuda::DeviceBuffer split_dev(
                        *df == weights::DenseFormat::q8_0
                            ? math::align_up(static_cast<std::size_t>(k_chunk_rows) * m.hidden, 256) +
                                  math::align_up(
                                      (static_cast<std::size_t>(k_chunk_rows) * m.hidden / 32) *
                                          sizeof(uint16_t),
                                      256)
                            : 0);
                    cuda::DeviceBuffer bf16_dev(chunk_bf16_max);
                    auto* dst_host = static_cast<std::byte*>(dst_ptr);
                    for (int r0 = 0; r0 < m.vocab_size; r0 += k_chunk_rows) {
                        const int cur = std::min(k_chunk_rows, m.vocab_size - r0);
                        const std::size_t c_raw = static_cast<std::size_t>(cur) * row_raw_bytes;
                        const std::size_t c_bf16 = static_cast<std::size_t>(cur) *
                                                   static_cast<std::size_t>(m.hidden) *
                                                   sizeof(uint16_t);
                        CUDA_CHECK(cudaMemcpyAsync(
                            raw_dev.data(),
                            all_raw.data() + static_cast<std::size_t>(r0) * row_raw_bytes, c_raw,
                            cudaMemcpyHostToDevice, stream));
                        weights::Dense src{raw_dev.data(), nullptr, nullptr, nullptr, cur,
                                           m.hidden,       0,       *df};
                        if (*df == weights::DenseFormat::q8_0) {
                            const std::size_t elems =
                                static_cast<std::size_t>(cur) * static_cast<std::size_t>(m.hidden);
                            auto* sp_base = static_cast<std::byte*>(split_dev.data());
                            std::byte* ds_ptr = sp_base + math::align_up(elems, std::size_t{256});
                            kernels::dense::split_q8_0(raw_dev.data(), elems / 32, sp_base, ds_ptr,
                                                       stream);
                            src = weights::Dense{sp_base, ds_ptr, nullptr, nullptr, cur, m.hidden,
                                                 0, weights::DenseFormat::q8_0};
                        }
                        kernels::dense::dequant_rows(src, bf16_dev.data(), stream);
                        CUDA_CHECK(cudaMemcpyAsync(
                            dst_host + static_cast<std::size_t>(r0) *
                                           static_cast<std::size_t>(m.hidden) * sizeof(uint16_t),
                            bf16_dev.data(), c_bf16, cudaMemcpyDeviceToHost, stream));
                        cuda::sync_setup(stream);
                    }
                }
            };
            if (auto mapped = cuda::try_map(bf16_bytes)) {
                populate_host_bf16(mapped->data());
                w->embed_mapped = std::move(*mapped);
                w->embed_residency = EmbedResidency::mapped_host;
                w->embed = weights::Dense{w->embed_mapped.device_ptr(), nullptr, nullptr, nullptr,
                                          m.vocab_size, m.hidden, 0, weights::DenseFormat::bf16};
            } else if (auto pin = cuda::try_pin(bf16_bytes)) {
                populate_host_bf16(pin->data());
                if (void* dev_ptr = pin->device_ptr(); dev_ptr != nullptr) {
                    w->embed_pinned = std::move(*pin);
                    w->embed_residency = EmbedResidency::mapped_host;
                    w->embed = weights::Dense{dev_ptr, nullptr, nullptr, nullptr, m.vocab_size,
                                              m.hidden, 0, weights::DenseFormat::bf16};
                } else {
                    perf::state().note("embed_host_unmapped",
                                       "nemochonk: embedding fell back from UVA to pinned host staging");
                    w->embed_pinned = std::move(*pin);
                    w->embed_residency = EmbedResidency::pinned_host;
                    w->embed = weights::Dense{w->embed_pinned.data(), nullptr, nullptr, nullptr,
                                              m.vocab_size, m.hidden, 0, weights::DenseFormat::bf16};
                }
            } else {
                perf::state().note("embed_host_oom",
                                   "nemochonk: host embedding allocation failed; falling back to VRAM");
            }
            w->embed_on_host = embed_needs_host_stage(w->embed_residency);
        }
        if (w->embed_residency == EmbedResidency::vram) {
            w->embed = ctx.load_dense(w->heap, "token_embd.weight", m.vocab_size, m.hidden, false,
                                      true);
        }
    }

    const bool want_lm_head_q6 =
        cfg.memory_plan.lm_head_q6 ||
        (cfg.policy.head == weights::DenseFormat::q6_k && dense_pref != weights::DenseFormat::q6_k);
    if (want_lm_head_q6) {
        if (auto q6_head = load_lm_head_q6(ctx, w->heap, m.vocab_size, m.hidden, stream)) {
            w->lm_head = *q6_head;
        }
    }
    if (w->lm_head.data == nullptr) {
        w->lm_head = ctx.load_dense(w->heap, "output.weight", m.vocab_size, m.hidden, false, true,
                                    nullptr, false, 0, 0, use_online_mxfp8);
    }
    w->output_norm = ctx.load_norm_f32(w->heap, "output_norm.weight", m.hidden);
    w->hc_head_read = ctx.load_wide_read(w->heap, "hc_head_read.weight");

    const int n_blocks = arch.schedule.num_blocks();
    w->layers.resize(static_cast<std::size_t>(n_blocks));

    const int h_gdp = m.gdn_k_heads;
    const int qk_gdp = m.gdn_head_dim;
    const int v_gdp = arch.gdp_v_head_dim;
    const int r_gdp = arch.num_householder;
    const int ch_gdp = gdp_channels(h_gdp, qk_gdp, v_gdp, r_gdp);

    const MoeSpillSlotPlan spill_plan =
        resolve_moe_spill_slots(cfg.memory_plan, arch.schedule, m.experts, m.top_k);
    const bool spill_experts = spill_plan.is_spilled;
    bool have_cache_layer = false;

    bool use_hybrid_spill =
        spill_experts && cfg.memory_plan.resolved_spill_mode == SpillMode::hybrid;
    if (use_hybrid_spill) {
        for (int b = 0; b < n_blocks; ++b) {
            const BlockSpec& bs = arch.schedule.blocks[static_cast<std::size_t>(b)];
            if (bs.ffn != FfnKind::moe) continue;
            const std::size_t mi = static_cast<std::size_t>(bs.moe_index);
            if (spill_plan.layer_vram_slots[mi] >= m.experts) continue;
            if (spill_plan.layer_vram_slots[mi] <= 0) {
                use_hybrid_spill = false;
                break;
            }
            const std::string pfx = "blk." + std::to_string(b) + ".";
            if (is_gguf) {
                const auto* up_ti = bundle.find(pfx + "ffn_up_exps.weight");
                const auto* dn_ti = bundle.find(pfx + "ffn_down_exps.weight");
                if (up_ti == nullptr || dn_ti == nullptr ||
                    up_ti->storage != weights::Storage::mxfp4 ||
                    dn_ti->storage != weights::Storage::mxfp4) {
                    use_hybrid_spill = false;
                    break;
                }
            } else if (!ctx.resolve_exl3_stem(pfx + "experts.0.w1.weight").empty()) {
                use_hybrid_spill = false;
                break;
            }
        }
    }

    std::vector<SpillMoeLayerDesc> spill_descs;
    std::vector<int> spill_layer_blocks;
    std::vector<std::shared_ptr<const void>> spill_host_owners;
    std::vector<MmapAdviseEntry> mmap_advise_entries;
    bool noted_unpinned_host = false;

    const std::size_t st_w1_exp_bytes =
        static_cast<std::size_t>(arch.moe_inter_size) *
        static_cast<std::size_t>(arch.moe_latent_dim / 32) * 17u;
    const std::size_t st_w2_exp_bytes =
        static_cast<std::size_t>(arch.moe_latent_dim) *
        static_cast<std::size_t>(arch.moe_inter_size / 32) * 17u;

    std::vector<int> planned_spilled_blocks;
    std::size_t total_spilled_host_bytes = 0;
    std::size_t disjoint_off_gpu_bytes = 0;
    if (use_hybrid_spill) {
        for (int b = 0; b < n_blocks; ++b) {
            const BlockSpec& bs = arch.schedule.blocks[static_cast<std::size_t>(b)];
            if (bs.ffn != FfnKind::moe) continue;
            const std::size_t mi = static_cast<std::size_t>(bs.moe_index);
            if (spill_plan.layer_vram_slots[mi] >= m.experts) continue;
            planned_spilled_blocks.push_back(b);
            std::size_t layer_total = 0;
            std::size_t slab_bytes = 0;
            if (is_gguf) {
                const std::string pfx = "blk." + std::to_string(b) + ".";
                const auto* up_ti = bundle.find(pfx + "ffn_up_exps.weight");
                const auto* dn_ti = bundle.find(pfx + "ffn_down_exps.weight");
                if (up_ti != nullptr && dn_ti != nullptr) {
                    layer_total = up_ti->bytes + dn_ti->bytes;
                    slab_bytes = layer_total / static_cast<std::size_t>(m.experts);
                }
            } else {
                slab_bytes = st_w1_exp_bytes + st_w2_exp_bytes;
                layer_total = slab_bytes * static_cast<std::size_t>(m.experts);
            }
            const int vram_s = std::clamp(spill_plan.layer_vram_slots[mi], 1, m.experts - 1);
            total_spilled_host_bytes += layer_total;
            disjoint_off_gpu_bytes +=
                static_cast<std::size_t>(m.experts - vram_s) * slab_bytes;
        }
    }

    constexpr std::size_t k_host_ram_floor = std::size_t{2} << 30;
    const bool use_file_mmap_spill =
        use_hybrid_spill && !planned_spilled_blocks.empty() &&
        (cfg.memory_plan.expert_backing == gpu::ExpertBacking::file_mmap ||
         !os::has_ram_headroom(total_spilled_host_bytes, k_host_ram_floor) ||
         total_spilled_host_bytes > os::host_pin_limit_bytes());

    std::shared_ptr<RepackedMxfp4Owner> repacked_st_mmap;
    std::size_t repacked_w2_off = 0;
    std::size_t repacked_layer_stride = 0;
    std::size_t repacked_layer_cursor = 0;
    std::size_t spill_mmap_total_bytes = 0;
    if (use_file_mmap_spill && !is_gguf) {
        repacked_st_mmap = open_or_build_repacked_mxfp4_mmap(
            cfg, ctx, planned_spilled_blocks, m.experts, st_w1_exp_bytes, st_w2_exp_bytes,
            repacked_w2_off, repacked_layer_stride);
        spill_host_owners.push_back(repacked_st_mmap);
    }

    auto push_hybrid_spill_desc = [&](const LayerWeights& lw, const weights::Expert& exp,
                                      std::size_t w1_stride, std::size_t w2_stride,
                                      int clamped_slots, bool is_unpinned) {
        SpillMoeLayerDesc desc{};
        desc.layer = lw.block_idx;
        desc.vram_slots = clamped_slots;
        const std::size_t mi = static_cast<std::size_t>(lw.moe_index);
        desc.slot_weight = (mi < k_moe_miss_weights.size()) ? k_moe_miss_weights[mi] : 1.0f;
        desc.w13_stride_bytes = w1_stride;
        desc.w2_stride_bytes = w2_stride;
        desc.host_experts = exp;
        desc.is_host_unpinned = is_unpinned;
        desc.shape = kernels::MoeShape{
            .hidden = arch.moe_latent_dim,
            .inter = arch.moe_inter_size,
            .experts = m.experts,
            .top_k = m.top_k,
            .softcap_act = false,
            .swiglu_limit = 0.0f,
            .act = kernels::MoeAct::squared_relu_tanh,
            .act_clamp = arch.act_clamp,
        };
        spill_descs.push_back(desc);
        spill_layer_blocks.push_back(lw.block_idx);
    };

    auto register_hybrid_mmap_layer =
        [&](LayerWeights& lw, weights::Expert& exp, const os::MappedFile* w1_mapped,
            const std::byte* h_w1, std::size_t w1_stride, const os::MappedFile* w2_mapped,
            const std::byte* h_w2, std::size_t w2_stride, int layer_slots) {
            const std::size_t w1_total = w1_stride * static_cast<std::size_t>(m.experts);
            const std::size_t w2_total = w2_stride * static_cast<std::size_t>(m.experts);
            exp.w13 = const_cast<std::byte*>(h_w1);
            exp.w2 = const_cast<std::byte*>(h_w2);
            const int clamped_slots = std::clamp(layer_slots, 1, m.experts - 1);
            push_hybrid_spill_desc(lw, exp, w1_stride, w2_stride, clamped_slots, true);
            mmap_advise_entries.push_back(MmapAdviseEntry{
                .w13_mapped = w1_mapped,
                .w13_base = h_w1,
                .w13_stride = w1_stride,
                .w2_mapped = w2_mapped,
                .w2_base = h_w2,
                .w2_stride = w2_stride,
                .vram_slots = clamped_slots,
                .experts = m.experts,
            });
            w->moe_host_layers++;
            spill_mmap_total_bytes += w1_total + w2_total;
        };

    auto is_layer_elastic_full = [&](int block_idx) noexcept {
        for (const gpu::LayerExpertPlan& lp : cfg.memory_plan.expert_layers) {
            if (lp.layer == block_idx) {
                return lp.peer_vram_slots == 0 && lp.primary_vram_slots >= m.experts &&
                       lp.ram_slots > 0;
            }
        }
        return false;
    };

    auto init_spilled_expert_cache =
        [&](LayerWeights& lw, weights::Expert& exp, std::size_t w1_stride, std::size_t w2_stride,
            int layer_slots, int fetch_scratch_slots,
            const std::function<void(std::byte*, std::byte*)>& fill_host,
            bool force_gpu_cache = false) {
            const bool layer_use_hybrid = use_hybrid_spill && !force_gpu_cache;
            const std::size_t w1_total = w1_stride * static_cast<std::size_t>(m.experts);
            const std::size_t w2_total = w2_stride * static_cast<std::size_t>(m.experts);
            const std::size_t host_bytes = w1_total + w2_total;
            SEPPIA_CHECK(os::has_ram_headroom(host_bytes, k_host_ram_floor),
                         "nemochonk::load: insufficient host RAM headroom for spilled experts");
            auto pin = cuda::try_pin(host_bytes, k_host_ram_floor);
            cuda::PinnedHost host_buf;
            bool is_unpinned = false;
            if (pin.has_value()) {
                host_buf = std::move(*pin);
            } else if (layer_use_hybrid) {
                host_buf = cuda::PinnedHost::unpinned(host_bytes);
                is_unpinned = true;
                if (!noted_unpinned_host) {
                    noted_unpinned_host = true;
                    perf::state().note(
                        "spill_host_unpinned",
                        "nemochonk: host pin budget reached; using unpinned host RAM for hybrid experts");
                }
            } else {
                SEPPIA_CHECK(false,
                             "nemochonk::load: failed to pin host RAM for spilled experts");
            }
            auto* h_w1 = static_cast<std::byte*>(host_buf.data());
            auto* h_w2 = h_w1 + w1_total;
            fill_host(h_w1, h_w2);
            w->moe_pinned.push_back(std::move(host_buf));
            w->moe_host_layers++;
            w->moe_host_bytes += host_bytes;

            if (layer_use_hybrid) {
                exp.w13 = h_w1;
                exp.w2 = h_w2;
                push_hybrid_spill_desc(lw, exp, w1_stride, w2_stride,
                                       std::clamp(layer_slots, 1, m.experts - 1), is_unpinned);
                return;
            }

            const int max_lru = fetch_scratch_slots > 0
                                    ? std::max(0, m.experts - 1 - fetch_scratch_slots)
                                    : m.experts;
            const int clamped_slots = std::clamp(layer_slots, 0, max_lru);
            const std::size_t total_slots =
                static_cast<std::size_t>(fetch_scratch_slots + clamped_slots);
            auto make_plane = [&](std::size_t stride) -> std::byte* {
                MoeCachePlane mp{};
                mp.stride_bytes = stride;
                mp.fetch_scratch_slots = fetch_scratch_slots;
                mp.max_slots = clamped_slots;
                mp.heap = cuda::vmm_supported() ? cuda::Heap{} : cuda::Heap::make_fallback();
                const std::size_t bytes = total_slots * stride;
                mp.chunk_bytes =
                    std::max<std::size_t>(mp.heap.granularity_bytes(), std::size_t{2} << 20);
                if (!mp.heap.is_fallback()) {
                    mp.heap.reserve(bytes);
                    mp.heap.grow(bytes, mp.chunk_bytes);
                } else {
                    (void)mp.heap.alloc(bytes, model::k_align_bytes);
                }
                auto* dst = static_cast<std::byte*>(mp.heap.base());
                w->moe_cache_planes.push_back(std::move(mp));
                return dst;
            };
            std::byte* d_w1 = make_plane(w1_stride);
            std::byte* d_w2 = make_plane(w2_stride);
            const std::size_t tbytes =
                kernels::moe::cache::bytes(m.experts, clamped_slots, fetch_scratch_slots);
            void* tmem = w->heap.alloc(tbytes, model::k_align_bytes);
            lw.moe.cache =
                kernels::moe::cache::bind(tmem, m.experts, clamped_slots, fetch_scratch_slots);
            lw.moe.cache.plane_count = 2;
            lw.moe.cache.planes[0] = kernels::moe::cache::Plane{h_w1, d_w1, w1_stride};
            lw.moe.cache.planes[1] = kernels::moe::cache::Plane{h_w2, d_w2, w2_stride};
            kernels::moe::cache::seed(lw.moe.cache, static_cast<cudaStream_t>(stream));
            exp.w13 = d_w1;
            exp.w2 = d_w2;
            w->moe_cache_max_slots =
                have_cache_layer ? std::min(w->moe_cache_max_slots, clamped_slots) : clamped_slots;
            have_cache_layer = true;
            w->moe_cache_live_slots = w->moe_cache_max_slots;
            const int decode_m = cfg.enable_spec ? 8 : 1;
            const int min_live_floor =
                std::min(std::max(1, m.experts - 1), std::max(1, decode_m * std::max(1, m.top_k)));
            w->moe_cache_floor_slots = std::min(
                w->moe_cache_max_slots,
                fetch_scratch_slots > 0 ? 0 : std::max(spill_plan.floor_slots, min_live_floor));
            w->moe_cache_slot_bytes = w1_stride + w2_stride;
        };

    uint64_t h = k_fnv_offset;
    h = hash_mix(h, static_cast<uint64_t>(bundle.size()));
    h = hash_mix(h, lora::hash_files(h, cfg.loras));
    h = hash_mix(h, static_cast<uint64_t>(w->lm_head.format));
    h = hash_mix(h, static_cast<uint64_t>(dense_pref));
    h = hash_mix(h, static_cast<uint64_t>(use_qat_mxfp8 ? 1 : 0));
    h = hash_mix(h, static_cast<uint64_t>(use_online_mxfp8 ? 1 : 0));
    h = hash_mix(h, static_cast<uint64_t>(use_online_gdp_q8 ? 1 : 0));

    for (int b = 0; b < n_blocks; ++b) {
        const BlockSpec& bs = arch.schedule.blocks[static_cast<std::size_t>(b)];
        LayerWeights& lw = w->layers[static_cast<std::size_t>(b)];
        lw.block_idx = b;
        lw.mixer = bs.mixer;
        lw.ffn = bs.ffn;
        lw.gdp_index = bs.gdp_index;
        lw.dsa_index = bs.dsa_index;
        lw.moe_index = bs.moe_index;

        const std::string pfx = "blk." + std::to_string(b) + ".";
        lw.hc_attn.read = ctx.load_wide_read(w->heap, pfx + "hc_attn_read.weight");
        lw.hc_attn.write = ctx.load_wide_write(w->heap, pfx + "hc_attn_write.weight");
        lw.hc_attn.mix = ctx.load_wide_mix(w->heap, pfx + "hc_attn_mix.weight");
        lw.attn_norm = ctx.load_norm_f32(w->heap, pfx + "attn_norm.weight", m.hidden);

        if (bs.mixer == MixerKind::gdp) {
            const bool gdp_lacks_gate_scales =
                !ctx.find_canonical(pfx + "attn_gate.qscale") ||
                !ctx.find_canonical(pfx + "ssm_alpha.qscale") ||
                !ctx.find_canonical(pfx + "ssm_beta.qscale");

            cuda::Heap tmp_heap = cuda::Heap::make_fallback();
            std::vector<std::pair<weights::Dense, bool>> projs;
            std::vector<std::vector<uint8_t>> scales(6);
            projs.reserve(6);

            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "attn_q.weight", h_gdp * qk_gdp,
                                              m.hidden, true, gdp_lacks_gate_scales, &scales[0]),
                               ctx.has_lora(pfx + "attn_q.weight"));
            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "attn_k.weight",
                                              r_gdp * h_gdp * qk_gdp, m.hidden, true,
                                              gdp_lacks_gate_scales, &scales[1], !is_gguf, h_gdp,
                                              qk_gdp),
                               ctx.has_lora(pfx + "attn_k.weight"));
            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "attn_v.weight", r_gdp * h_gdp * v_gdp,
                                              m.hidden, true, gdp_lacks_gate_scales, &scales[2],
                                              !is_gguf, h_gdp, v_gdp),
                               ctx.has_lora(pfx + "attn_v.weight"));
            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "attn_gate.weight", h_gdp * v_gdp,
                                              m.hidden, true, gdp_lacks_gate_scales, &scales[3]),
                               ctx.has_lora(pfx + "attn_gate.weight"));
            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "ssm_alpha.weight", h_gdp, m.hidden,
                                              true, gdp_lacks_gate_scales, &scales[4]),
                               ctx.has_lora(pfx + "ssm_alpha.weight"));
            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "ssm_beta.weight", r_gdp * h_gdp,
                                              m.hidden, true, gdp_lacks_gate_scales, &scales[5],
                                              !is_gguf, h_gdp, 1),
                               ctx.has_lora(pfx + "ssm_beta.weight"));

            lw.gdp.in_proj =
                build_stacked_proj_group(w->heap, projs, scales, stream);
            lw.gdp.v_needs_runtime_reorder =
                (!is_gguf && projs[2].first.format == weights::DenseFormat::exl3 &&
                 (v_gdp % 128) != 0);
            cuda::sync_setup(stream);
            lw.gdp.wo = ctx.load_dense(w->heap, pfx + "attn_output.weight", m.hidden,
                                       h_gdp * v_gdp, true, gdp_lacks_gate_scales);

            if (is_gguf) {
                const checkpoint::TensorInfo* cti = bundle.find(pfx + "ssm_conv1d.weight");
                SEPPIA_CHECK(cti != nullptr, "nemochonk::load: missing ssm_conv1d.weight");
                SEPPIA_CHECK(cti->shape.size() >= 2 && cti->shape[0] == m.gdn_conv_k &&
                                 cti->shape[1] == ch_gdp,
                             "nemochonk::load: ssm_conv1d.weight dims must be {4, channels}");
                lw.gdp.conv_w = ctx.load_norm_f32(w->heap, pfx + "ssm_conv1d.weight",
                                                  ch_gdp * m.gdn_conv_k);
                lw.gdp.neg_exp_a = ctx.load_norm_f32(w->heap, pfx + "ssm_a.weight", h_gdp);
            } else {
                const auto q_c =
                    read_tensor_f32(bundle, ctx.resolve_key(pfx + "ssm_q_conv1d.weight"),
                                    static_cast<std::size_t>(h_gdp * qk_gdp * m.gdn_conv_k));
                const auto k_c = read_tensor_f32(
                    bundle, ctx.resolve_key(pfx + "ssm_k_conv1d.weight"),
                    static_cast<std::size_t>(r_gdp * h_gdp * qk_gdp * m.gdn_conv_k));
                const auto v_c = read_tensor_f32(
                    bundle, ctx.resolve_key(pfx + "ssm_v_conv1d.weight"),
                    static_cast<std::size_t>(r_gdp * h_gdp * v_gdp * m.gdn_conv_k));
                std::vector<float> cat_c(static_cast<std::size_t>(ch_gdp * m.gdn_conv_k));
                concat_gdp_conv1d_f32(q_c.data(), k_c.data(), v_c.data(), cat_c.data(), h_gdp,
                                      qk_gdp, v_gdp, r_gdp, m.gdn_conv_k);
                lw.gdp.conv_w = upload_f32_vec(w->heap, cat_c, stream);

                const auto a_log = read_tensor_f32(bundle, ctx.resolve_key(pfx + "ssm_a.weight"),
                                                   static_cast<std::size_t>(h_gdp));
                std::vector<float> neg_exp(static_cast<std::size_t>(h_gdp));
                gdp_neg_exp_a_log(a_log.data(), neg_exp.data(), h_gdp);
                lw.gdp.neg_exp_a = upload_f32_vec(w->heap, neg_exp, stream);
                cuda::sync_setup(stream);
            }

            lw.gdp.dt_bias = ctx.load_norm_f32(w->heap, pfx + "ssm_dt.bias", h_gdp);
            lw.gdp.o_norm = ctx.load_norm_f32(w->heap, pfx + "ssm_norm.weight", h_gdp * v_gdp);
            h = hash_mix(h, static_cast<uint64_t>(lw.gdp.wo.format));
        } else {
            cuda::Heap tmp_heap = cuda::Heap::make_fallback();
            std::vector<std::pair<weights::Dense, bool>> projs;
            std::vector<std::vector<uint8_t>> scales(5);
            projs.reserve(5);

            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "attn_q.weight",
                                              m.q_heads * m.head_dim, m.hidden, false, false,
                                              &scales[0]),
                               ctx.has_lora(pfx + "attn_q.weight"));
            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "attn_k.weight",
                                              m.kv_heads * m.head_dim, m.hidden, false, false,
                                              &scales[1]),
                               ctx.has_lora(pfx + "attn_k.weight"));
            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "attn_v.weight",
                                              m.kv_heads * m.head_dim, m.hidden, false, false,
                                              &scales[2]),
                               ctx.has_lora(pfx + "attn_v.weight"));
            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "indexer.attn_k.weight",
                                              m.indexer_head_dim, m.hidden, false, false,
                                              &scales[3]),
                               ctx.has_lora(pfx + "indexer.attn_k.weight"));
            projs.emplace_back(ctx.load_dense(tmp_heap, pfx + "indexer.proj.weight",
                                              m.indexer_q_heads, m.hidden, false, false,
                                              &scales[4]),
                               ctx.has_lora(pfx + "indexer.proj.weight"));

            lw.dsa.in_proj =
                build_stacked_proj_group(w->heap, projs, scales, stream);
            cuda::sync_setup(stream);
            lw.dsa.wo = ctx.load_dense(w->heap, pfx + "attn_output.weight", m.hidden,
                                       m.q_heads * m.head_dim, false, false);
            lw.dsa.idx_wq_b = ctx.load_dense(w->heap, pfx + "indexer.attn_q_b.weight",
                                             m.indexer_q_heads * m.indexer_head_dim, m.hidden,
                                             false, false);
            lw.dsa.idx_q_norm_w =
                ctx.load_norm_f32(w->heap, pfx + "indexer.q_norm.weight", m.hidden);
            lw.dsa.idx_q_norm_b =
                ctx.load_norm_f32(w->heap, pfx + "indexer.q_norm.bias", m.hidden);
            lw.dsa.idx_k_norm_w =
                ctx.load_norm_f32(w->heap, pfx + "indexer.k_norm.weight", m.indexer_head_dim);
            lw.dsa.idx_k_norm_b =
                ctx.load_norm_f32(w->heap, pfx + "indexer.k_norm.bias", m.indexer_head_dim);
            if (lw.dsa.wo.format == weights::DenseFormat::mxfp8) w->qat_mxfp8_active = true;
            h = hash_mix(h, static_cast<uint64_t>(lw.dsa.wo.format));
        }

        if (bs.ffn != FfnKind::none) {
            lw.hc_ffn.read = ctx.load_wide_read(w->heap, pfx + "hc_ffn_read.weight");
            lw.hc_ffn.write = ctx.load_wide_write(w->heap, pfx + "hc_ffn_write.weight");
            lw.hc_ffn.mix = ctx.load_wide_mix(w->heap, pfx + "hc_ffn_mix.weight");
            lw.ffn_norm = ctx.load_norm_f32(w->heap, pfx + "ffn_norm.weight", m.hidden);
        }

        if (bs.ffn == FfnKind::dense) {
            lw.dense_ffn.w1 = ctx.load_dense(w->heap, pfx + "ffn_up.weight", arch.dense_inter_size,
                                             m.hidden, false, false);
            lw.dense_ffn.w2 = ctx.load_dense(w->heap, pfx + "ffn_down.weight", m.hidden,
                                             arch.dense_inter_size, false, false);
            if (lw.dense_ffn.w1.format == weights::DenseFormat::mxfp8) w->qat_mxfp8_active = true;
            h = hash_mix(h, static_cast<uint64_t>(lw.dense_ffn.w1.format));
            h = hash_mix(h, static_cast<uint64_t>(lw.dense_ffn.w2.format));
        } else if (bs.ffn == FfnKind::moe) {
            lw.hc_moe_read = ctx.load_wide_read(w->heap, pfx + "hc_moe_read.weight");
            lw.ffn_pre_exp_norm =
                ctx.load_norm_f32(w->heap, pfx + "ffn_pre_exp_norm.weight", m.hidden);

            const weights::Dense router_d =
                ctx.load_dense(w->heap, pfx + "ffn_gate_inp.weight", m.experts, m.hidden, false,
                               true);
            SEPPIA_CHECK(router_d.format == weights::DenseFormat::bf16,
                         "nemochonk::load: router weight must be BF16");
            lw.moe.router_w = static_cast<const __nv_bfloat16*>(router_d.data);
            lw.moe.router_bias = ctx.load_norm_f32(w->heap, pfx + "exp_probs_b.bias", m.experts);

            lw.moe.latent_down = ctx.load_dense(w->heap, pfx + "ffn_latent_down.weight",
                                                arch.moe_latent_dim, m.hidden, false, true);
            lw.moe.latent_up = ctx.load_dense(w->heap, pfx + "ffn_latent_up.weight", m.hidden,
                                              arch.moe_latent_dim, false, true);
            lw.moe.routed_norm =
                ctx.load_norm_f32(w->heap, pfx + "ffn_routed_norm.weight", arch.moe_latent_dim);

            lw.moe.shared_w1 = ctx.load_dense(w->heap, pfx + "ffn_up_shexp.weight",
                                              arch.moe_inter_size, m.hidden, false, false);
            lw.moe.shared_w2 = ctx.load_dense(w->heap, pfx + "ffn_down_shexp.weight", m.hidden,
                                              arch.moe_inter_size, false, false);
            if (lw.moe.shared_w1.format == weights::DenseFormat::mxfp8) w->qat_mxfp8_active = true;
            h = hash_mix(h, static_cast<uint64_t>(lw.moe.shared_w1.format));
            h = hash_mix(h, static_cast<uint64_t>(lw.moe.shared_w2.format));

            weights::Expert exp{};
            exp.gate_up = kernels::GateUpLayout::nongated;

            if (is_gguf) {
                const checkpoint::TensorInfo* up_ti = bundle.find(pfx + "ffn_up_exps.weight");
                const checkpoint::TensorInfo* dn_ti = bundle.find(pfx + "ffn_down_exps.weight");
                SEPPIA_CHECK(up_ti != nullptr && dn_ti != nullptr,
                             "nemochonk::load: missing GGUF expert tensors");
                const auto ef1 = model::storage_to_expert(up_ti->storage);
                const auto ef2 = model::storage_to_expert(dn_ti->storage);
                SEPPIA_CHECK(ef1.has_value() && ef2.has_value(),
                             "nemochonk::load: unsupported GGUF expert format");
                exp.w13_format = *ef1;
                exp.w2_format = *ef2;

                const std::size_t moe_idx = static_cast<std::size_t>(bs.moe_index);
                const bool layer_elastic = is_layer_elastic_full(b);
                const bool layer_spilled =
                    spill_experts && spill_plan.layer_vram_slots[moe_idx] < m.experts;
                if (!layer_spilled && !layer_elastic) {
                    void* w1_dev = w->heap.alloc(up_ti->bytes, model::k_align_bytes);
                    void* w2_dev = w->heap.alloc(dn_ti->bytes, model::k_align_bytes);
                    stream_tensor_to_dev(bundle, *up_ti, w1_dev, ctx.uploader, stream);
                    stream_tensor_to_dev(bundle, *dn_ti, w2_dev, ctx.uploader, stream);
                    exp.w13 = w1_dev;
                    exp.w2 = w2_dev;
                } else {
                    const std::size_t w1_stride = up_ti->bytes / static_cast<std::size_t>(m.experts);
                    const std::size_t w2_stride = dn_ti->bytes / static_cast<std::size_t>(m.experts);
                    if (!layer_elastic && use_file_mmap_spill && up_ti->data != nullptr &&
                        dn_ti->data != nullptr) {
                        register_hybrid_mmap_layer(lw, exp, up_ti->mapped, up_ti->data, w1_stride,
                                                   dn_ti->mapped, dn_ti->data, w2_stride,
                                                   spill_plan.layer_vram_slots[moe_idx]);
                    } else {
                        init_spilled_expert_cache(
                            lw, exp, w1_stride, w2_stride,
                            layer_elastic ? m.experts : spill_plan.layer_vram_slots[moe_idx],
                            layer_elastic ? 0 : spill_plan.layer_fetch_scratch_slots[moe_idx],
                            [&](std::byte* h_w1, std::byte* h_w2) {
                                bundle.read_bytes(up_ti->name, h_w1, up_ti->bytes);
                                bundle.read_bytes(dn_ti->name, h_w2, dn_ti->bytes);
                            },
                            layer_elastic);
                    }
                }
            } else if (!ctx.resolve_exl3_stem(pfx + "experts.0.w1.weight").empty()) {
                if (spill_experts) {
                    perf::state().note("exl3_no_lru",
                                       "nemochonk: EXL3 MoE experts loaded resident (no GPU LRU)");
                }
                const std::string e0_w1 = ctx.resolve_exl3_stem(pfx + "experts.0.w1.weight");
                const std::size_t e0_pos = e0_w1.rfind("0.w1");
                SEPPIA_CHECK(e0_pos != std::string::npos,
                             "nemochonk::load: unexpected EXL3 expert stem " + e0_w1);
                const std::string exp_prefix = e0_w1.substr(0, e0_pos);
                auto alloc_gpu = [&](std::size_t bytes) -> void* {
                    return w->heap.alloc(bytes, model::k_align_bytes);
                };
                model::Exl3ExpertSlabRequest er{
                    .prefix = exp_prefix,
                    .gate_name = {},
                    .up_name = "w1",
                    .down_name = "w2",
                    .num_experts = m.experts,
                    .inter = arch.moe_inter_size,
                    .hidden = arch.moe_latent_dim,
                    .on_host = false,
                };
                exp = model::exl3_load_expert_slab(bundle, ctx.uploader, alloc_gpu, stream, er);
                exp.gate_up = kernels::GateUpLayout::nongated;
            } else {
                const std::size_t w1_exp_bytes =
                    static_cast<std::size_t>(arch.moe_inter_size) *
                    static_cast<std::size_t>(arch.moe_latent_dim / 32) * 17u;
                const std::size_t w2_exp_bytes =
                    static_cast<std::size_t>(arch.moe_latent_dim) *
                    static_cast<std::size_t>(arch.moe_inter_size / 32) * 17u;
                exp.w13_format = weights::ExpertFormat::mxfp4;
                exp.w2_format = weights::ExpertFormat::mxfp4;

                std::vector<uint8_t> raw_u8;
                std::vector<uint8_t> raw_sc;
                auto repack_expert = [&](int e, std::byte* dst_w1_e, std::byte* dst_w2_e) {
                    const std::string ep = pfx + "experts." + std::to_string(e) + ".";
                    const checkpoint::TensorInfo* w1_ti = ctx.find_canonical(ep + "w1.weight");
                    const checkpoint::TensorInfo* s1_ti = ctx.find_canonical(ep + "w1.weight_scale");
                    const checkpoint::TensorInfo* w2_ti = ctx.find_canonical(ep + "w2.weight");
                    const checkpoint::TensorInfo* s2_ti = ctx.find_canonical(ep + "w2.weight_scale");
                    SEPPIA_CHECK(w1_ti && s1_ti && w2_ti && s2_ti,
                                 "nemochonk::load: missing safetensors MXFP4 expert tensor");

                    raw_u8.resize(w1_ti->bytes);
                    raw_sc.resize(s1_ti->bytes);
                    bundle.read_bytes(w1_ti->name, raw_u8.data(), raw_u8.size());
                    bundle.read_bytes(s1_ti->name, raw_sc.data(), raw_sc.size());
                    repack_mxfp4_even_odd_to_split_half(raw_u8.data(), raw_sc.data(), dst_w1_e,
                                                        arch.moe_inter_size, arch.moe_latent_dim);

                    raw_u8.resize(w2_ti->bytes);
                    raw_sc.resize(s2_ti->bytes);
                    bundle.read_bytes(w2_ti->name, raw_u8.data(), raw_u8.size());
                    bundle.read_bytes(s2_ti->name, raw_sc.data(), raw_sc.size());
                    repack_mxfp4_even_odd_to_split_half(raw_u8.data(), raw_sc.data(), dst_w2_e,
                                                        arch.moe_latent_dim, arch.moe_inter_size);
                };

                const std::size_t moe_idx = static_cast<std::size_t>(bs.moe_index);
                const bool layer_elastic = is_layer_elastic_full(b);
                const bool layer_spilled =
                    spill_experts && spill_plan.layer_vram_slots[moe_idx] < m.experts;
                if (layer_spilled || layer_elastic) {
                    if (!layer_elastic && use_file_mmap_spill && repacked_st_mmap != nullptr) {
                        const std::size_t layer_base =
                            sizeof(RepackedMxfp4Header) +
                            repacked_layer_cursor * repacked_layer_stride;
                        ++repacked_layer_cursor;
                        const std::byte* base_ptr = repacked_st_mmap->file.data() + layer_base;
                        register_hybrid_mmap_layer(lw, exp, &repacked_st_mmap->file, base_ptr,
                                                   w1_exp_bytes, &repacked_st_mmap->file,
                                                   base_ptr + repacked_w2_off, w2_exp_bytes,
                                                   spill_plan.layer_vram_slots[moe_idx]);
                    } else {
                        init_spilled_expert_cache(
                            lw, exp, w1_exp_bytes, w2_exp_bytes,
                            layer_elastic ? m.experts : spill_plan.layer_vram_slots[moe_idx],
                            layer_elastic ? 0 : spill_plan.layer_fetch_scratch_slots[moe_idx],
                            [&](std::byte* h_w1, std::byte* h_w2) {
                                for (int e = 0; e < m.experts; ++e) {
                                    repack_expert(
                                        e, h_w1 + static_cast<std::size_t>(e) * w1_exp_bytes,
                                        h_w2 + static_cast<std::size_t>(e) * w2_exp_bytes);
                                }
                            },
                            layer_elastic);
                    }
                } else {
                    const std::size_t w1_total = w1_exp_bytes * static_cast<std::size_t>(m.experts);
                    const std::size_t w2_total = w2_exp_bytes * static_cast<std::size_t>(m.experts);
                    std::vector<std::byte> bounce_w1(w1_exp_bytes);
                    std::vector<std::byte> bounce_w2(w2_exp_bytes);
                    auto* dst_w1 =
                        static_cast<std::byte*>(w->heap.alloc(w1_total, model::k_align_bytes));
                    auto* dst_w2 =
                        static_cast<std::byte*>(w->heap.alloc(w2_total, model::k_align_bytes));
                    for (int e = 0; e < m.experts; ++e) {
                        repack_expert(e, bounce_w1.data(), bounce_w2.data());
                        CUDA_CHECK(cudaMemcpyAsync(
                            dst_w1 + static_cast<std::size_t>(e) * w1_exp_bytes, bounce_w1.data(),
                            w1_exp_bytes, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            dst_w2 + static_cast<std::size_t>(e) * w2_exp_bytes, bounce_w2.data(),
                            w2_exp_bytes, cudaMemcpyHostToDevice, stream));
                        if ((e & 15) == 15) cuda::sync_setup(stream);
                    }
                    cuda::sync_setup(stream);
                    exp.w13 = dst_w1;
                    exp.w2 = dst_w2;
                }
            }
            lw.moe.experts = exp;
            h = hash_mix(h, static_cast<uint64_t>(exp.w13_format));
            h = hash_mix(h, static_cast<uint64_t>(exp.w2_format));
        }
    }

    if (use_hybrid_spill && !spill_descs.empty()) {
        if (!mmap_advise_entries.empty() && is_gguf) {
            spill_host_owners.push_back(bundle_ptr);
        }
        SpillMoeConfig scfg{};
        scfg.device_id = cfg.memory_plan.cards.empty() ? 0 : cfg.memory_plan.cards[0].device_id;
        scfg.max_decode_rows = k_spill_max_decode_rows;
        scfg.is_wddm = os::k_is_windows;
        scfg.use_l2_prefetch = true;
        scfg.use_vmm = cfg.kv_grow && cuda::vmm_supported();
        scfg.layers = std::move(spill_descs);
        scfg.host_owners = std::move(spill_host_owners);
        w->spill_moe = SpillMoe::create(scfg, cfg.facts, stream);
        int total_vram_slots = 0;
        for (std::size_t si = 0; si < spill_layer_blocks.size(); ++si) {
            LayerWeights& lw = w->layers[static_cast<std::size_t>(spill_layer_blocks[si])];
            lw.moe.experts = w->spill_moe->layer_gpu_view(static_cast<int>(si));
            lw.moe.spill_index = static_cast<int>(si);
            total_vram_slots += w->spill_moe->live_slots(static_cast<int>(si));
        }

        if (!mmap_advise_entries.empty()) {
            auto advise_plane = [](const os::MappedFile* mf, const std::byte* base,
                                   std::size_t stride, int vram_slots, int experts, bool warm) {
                if (mf == nullptr || base == nullptr) return;
                const std::size_t vram_bytes = static_cast<std::size_t>(vram_slots) * stride;
                if (!warm) {
                    if (vram_bytes > 0) mf->advise_dontneed_range(base, vram_bytes);
                    return;
                }
                if (vram_slots < experts && mf->data() != nullptr) {
                    const std::size_t off =
                        static_cast<std::size_t>((base + vram_bytes) - mf->data());
                    const std::size_t rem =
                        static_cast<std::size_t>(experts - vram_slots) * stride;
                    mf->advise_willneed(off, rem);
                }
            };
            if (is_gguf) {
                std::unordered_set<const std::byte*> spilled_bases;
                spilled_bases.reserve(mmap_advise_entries.size() * 2u);
                for (const MmapAdviseEntry& e : mmap_advise_entries) {
                    spilled_bases.insert(e.w13_base);
                    spilled_bases.insert(e.w2_base);
                }
                for (const std::string_view name : bundle.names()) {
                    const checkpoint::TensorInfo* ti = bundle.find(name);
                    if (ti == nullptr || ti->mapped == nullptr || ti->data == nullptr ||
                        ti->bytes == 0) {
                        continue;
                    }
                    if (spilled_bases.contains(ti->data)) continue;
                    ti->mapped->advise_dontneed_range(ti->data, ti->bytes);
                }
            }
            for (const MmapAdviseEntry& e : mmap_advise_entries) {
                advise_plane(e.w13_mapped, e.w13_base, e.w13_stride, e.vram_slots, e.experts,
                             false);
                advise_plane(e.w2_mapped, e.w2_base, e.w2_stride, e.vram_slots, e.experts, false);
            }
            if (os::has_ram_headroom(disjoint_off_gpu_bytes, k_host_ram_floor)) {
                for (const MmapAdviseEntry& e : mmap_advise_entries) {
                    advise_plane(e.w13_mapped, e.w13_base, e.w13_stride, e.vram_slots, e.experts,
                                 true);
                    advise_plane(e.w2_mapped, e.w2_base, e.w2_stride, e.vram_slots, e.experts,
                                 true);
                }
            }
        }

        char msg[256];
        if (!mmap_advise_entries.empty()) {
            std::snprintf(
                msg, sizeof(msg),
                "nemochonk: spill-moe hybrid active (%zu layers, %d GPU slots, m_cross=%d, "
                "backing=file_mmap %.2f GiB, disjoint_off_gpu=%.2f GiB)",
                spill_layer_blocks.size(), total_vram_slots, w->spill_moe->crossover_tokens(),
                static_cast<double>(spill_mmap_total_bytes) /
                    static_cast<double>(std::size_t{1} << 30),
                static_cast<double>(disjoint_off_gpu_bytes) /
                    static_cast<double>(std::size_t{1} << 30));
        } else {
            std::snprintf(
                msg, sizeof(msg),
                "nemochonk: spill-moe hybrid active (%zu layers, %d GPU slots, m_cross=%d, "
                "backing=pinned_ram %.2f GiB)",
                spill_layer_blocks.size(), total_vram_slots, w->spill_moe->crossover_tokens(),
                static_cast<double>(w->moe_host_bytes) /
                    static_cast<double>(std::size_t{1} << 30));
        }
        log::info(msg);
    }

    if (ctx.lora_stack.has_value()) {
        lora::verify_all_applied(*ctx.lora_stack, lora::Apply::fold, ctx.lora_applied,
                                 "nemochonk::load_weights");
    }

    cuda::sync_setup(stream);
    if (!w->heap.is_fallback()) w->heap.trim();
    os::trim_working_set();

    w->resolved_policy = cfg.policy;
    w->resolved_policy.head = w->lm_head.format;
    w->resolved_policy.is_embed_host = w->embed_on_host;
    w->hash = h;

    if (spill_experts && w->spill_moe == nullptr) {
        perf::state().note("moe_cache",
                           "nemochonk: MoE experts spilling through GPU LRU cache");
    }

    return w;
}

}  // namespace seppia::models::nemochonk
