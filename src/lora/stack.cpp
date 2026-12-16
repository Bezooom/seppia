#include "lora/lora.h"
#include "lora/lora_internal.cuh"
#include "lora/stack_types.h"

#include "core/check.h"
#include "core/convert.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::lora {

using detail::BiasEntry;
using detail::Entry;
using detail::SourceFile;

namespace {

template <class T>
void swap_halves_vec(std::vector<T>& v, std::size_t rows, std::size_t cols, std::string_view name) {
    if ((rows & 1u) != 0) {
        throw std::runtime_error("lora: swap_row_halves requires even row count for " +
                                 std::string(name));
    }
    const auto half = static_cast<std::ptrdiff_t>((rows / 2) * cols);
    const auto total = static_cast<std::ptrdiff_t>(rows * cols);
    std::rotate(v.begin(), v.begin() + half, v.begin() + total);
}

std::vector<float> matmul_f32(const float* a, int m, int k, const float* b, int n,
                              bool trans_a = false) {
    std::vector<float> out(static_cast<std::size_t>(m) * static_cast<std::size_t>(n), 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                const double av = static_cast<double>(
                    trans_a ? a[static_cast<std::size_t>(p) * static_cast<std::size_t>(m) + i]
                            : a[static_cast<std::size_t>(i) * static_cast<std::size_t>(k) + p]);
                const double bv = static_cast<double>(
                    b[static_cast<std::size_t>(p) * static_cast<std::size_t>(n) + j]);
                acc += av * bv;
            }
            out[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + j] =
                static_cast<float>(acc);
        }
    }
    return out;
}

std::vector<uint16_t> to_bf16_padded(const std::vector<float>& src, int sr, int sc, int dr, int dc,
                                     bool swap_halves, std::string_view name) {
    std::vector<uint16_t> out(static_cast<std::size_t>(dr) * static_cast<std::size_t>(dc), 0u);
    for (int r = 0; r < sr; ++r) {
        for (int c = 0; c < sc; ++c) {
            out[static_cast<std::size_t>(r) * static_cast<std::size_t>(dc) + c] =
                f32_to_bf16(src[static_cast<std::size_t>(r) * static_cast<std::size_t>(sc) + c]);
        }
    }
    if (swap_halves) {
        swap_halves_vec(out, static_cast<std::size_t>(sr), static_cast<std::size_t>(dc), name);
    }
    return out;
}

struct PlannedItem {
    AdapterKind kind = AdapterKind::lora;
    int row_offset = 0;
    int out_rows = 0;
    int in_cols = 0;
    int pad_rank = 0;
    float scale = 0.0f;
    float alpha_scale = 1.0f;
    float strength = 1.0f;
    bool dora_input_axis = false;
    int dora_elems = 0;
    int r1 = 0;
    int c1 = 0;
    int r2 = 0;
    int c2 = 0;
    bool swap_kron_halves = false;
    int loha_r1 = 0;
    int loha_r2 = 0;
    const Entry* entry = nullptr;
};

std::vector<uint16_t> build_lora_a(const SourceFile& src, const Entry& e, int pad_rank) {
    if (e.t2.empty()) {
        return src.read_bf16_2d(e.t0, e.rank, e.in_cols, pad_rank, e.in_cols, false);
    }
    const auto a = src.read_f32(e.t0);
    const auto m = src.read_f32(e.t2);
    const auto eff = matmul_f32(m.data(), e.rank, e.rank_in, a.data(), e.in_cols, false);
    return to_bf16_padded(eff, e.rank, e.in_cols, pad_rank, e.in_cols, false, e.t0);
}

std::vector<uint16_t> build_kron_w1(const SourceFile& src, const Entry& e, bool swap_now) {
    if (!e.t0.empty()) return src.read_bf16_2d(e.t0, e.r1, e.c1, e.r1, e.c1, swap_now);
    const auto a = src.read_f32(e.t2);
    const auto b = src.read_f32(e.t3);
    const int k = static_cast<int>(src.st->require(e.t2).shape[1]);
    const auto prod = matmul_f32(a.data(), e.r1, k, b.data(), e.c1, false);
    return to_bf16_padded(prod, e.r1, e.c1, e.r1, e.c1, swap_now, e.t2);
}

std::vector<uint16_t> build_kron_w2(const SourceFile& src, const Entry& e) {
    if (!e.t1.empty()) return src.read_bf16_2d(e.t1, e.r2, e.c2, e.r2, e.c2, false);
    const auto a = src.read_f32(e.t4);
    const auto b = src.read_f32(e.t5);
    if (e.t6.empty()) {
        const int k = static_cast<int>(src.st->require(e.t4).shape[1]);
        const auto prod = matmul_f32(a.data(), e.r2, k, b.data(), e.c2, false);
        return to_bf16_padded(prod, e.r2, e.c2, e.r2, e.c2, false, e.t4);
    }
    const safetensors::TensorInfo& vt = src.st->require(e.t6);
    const int ra = static_cast<int>(vt.shape[0]);
    const int rb = static_cast<int>(vt.shape[1]);
    const auto t = src.read_f32(e.t6);
    const auto at = matmul_f32(a.data(), e.r2, ra, t.data(), rb, true);
    const auto prod = matmul_f32(at.data(), e.r2, rb, b.data(), e.c2, false);
    return to_bf16_padded(prod, e.r2, e.c2, e.r2, e.c2, false, e.t6);
}

std::vector<uint16_t> build_loha_wa(const SourceFile& src, const std::string& wa_name,
                                    const std::string& t_name, int out_rows, int rank,
                                    bool swap_halves) {
    if (t_name.empty()) {
        return src.read_bf16_2d(wa_name, out_rows, rank, out_rows, rank, swap_halves);
    }
    const safetensors::TensorInfo& vt = src.st->require(t_name);
    const auto wa = src.read_f32(wa_name);
    const auto t = src.read_f32(t_name);
    const auto eff = matmul_f32(wa.data(), out_rows, static_cast<int>(vt.shape[0]), t.data(),
                                static_cast<int>(vt.shape[1]), true);
    return to_bf16_padded(eff, out_rows, static_cast<int>(vt.shape[1]), out_rows,
                          static_cast<int>(vt.shape[1]), swap_halves, wa_name);
}

std::vector<float> build_dora(const SourceFile& src, const Entry& e) {
    std::vector<float> d = src.read_f32(e.dora_name);
    if (!e.dora_input_axis && e.swap_up_halves) {
        swap_halves_vec(d, static_cast<std::size_t>(e.out_rows), 1, e.dora_name);
    }
    return d;
}

std::size_t bf16_aligned_bytes(int64_t r, int64_t c) noexcept {
    return math::align_up(
        static_cast<std::size_t>(r) * static_cast<std::size_t>(c) * sizeof(uint16_t),
        detail::k_align_bytes);
}

}  // namespace

namespace detail {

const std::byte* SourceFile::raw_bf16_if_exact(std::string_view name, int dr, int dc,
                                               bool swap_halves) const {
    if (swap_halves) return nullptr;
    const std::size_t need =
        static_cast<std::size_t>(dr) * static_cast<std::size_t>(dc) * sizeof(uint16_t);
    if (gf) {
        const gguf::TensorInfo& t = gf->require(name);
        if (t.storage != weights::Storage::bf16 || t.bytes != need) return nullptr;
        if (t.ne.size() == 2 && t.ne[0] == dc && t.ne[1] == dr) return t.data;
        if (t.ne.size() == 3 && t.ne[0] == dc && t.ne[1] * t.ne[2] == static_cast<int64_t>(dr)) {
            return t.data;
        }
        if (t.ne.size() == 1 && dr == 1 && t.ne[0] == dc) return t.data;
        return nullptr;
    }
    const safetensors::TensorInfo& t = st->require(name);
    if (t.storage != weights::Storage::bf16 || t.bytes != need) return nullptr;
    if (t.shape.size() == 2 && t.shape[0] == dr && t.shape[1] == dc) return t.data;
    if (t.shape.size() == 3 && t.shape[0] * t.shape[1] == static_cast<int64_t>(dr) &&
        t.shape[2] == dc) {
        return t.data;
    }
    return nullptr;
}

std::vector<uint16_t> SourceFile::read_bf16_2d(std::string_view name, int sr, int sc, int dr,
                                               int dc, bool swap_halves) const {
    const auto sru = static_cast<std::size_t>(sr);
    const auto scu = static_cast<std::size_t>(sc);
    const auto dru = static_cast<std::size_t>(dr);
    const auto dcu = static_cast<std::size_t>(dc);
    std::vector<uint16_t> out(dru * dcu, 0u);

    const std::byte* raw_bf = nullptr;
    if (gf) {
        const gguf::TensorInfo& t = gf->require(name);
        if (t.storage == weights::Storage::bf16 && t.bytes == sru * scu * sizeof(uint16_t)) {
            raw_bf = t.data;
        }
    } else {
        const safetensors::TensorInfo& t = st->require(name);
        if (t.storage == weights::Storage::bf16 && t.bytes == sru * scu * sizeof(uint16_t)) {
            raw_bf = t.data;
        }
    }
    if (raw_bf != nullptr) {
        if (scu == dcu) {
            std::memcpy(out.data(), raw_bf, sru * scu * sizeof(uint16_t));
        } else {
            for (std::size_t r = 0; r < sru; ++r) {
                std::memcpy(out.data() + r * dcu, raw_bf + r * scu * sizeof(uint16_t),
                            scu * sizeof(uint16_t));
            }
        }
        if (swap_halves) swap_halves_vec(out, sru, dcu, name);
        return out;
    }
    return to_bf16_padded(read_f32(name), sr, sc, dr, dc, swap_halves, name);
}

}  // namespace detail

struct Stack::Impl {
    std::vector<Linear> linears;
    std::vector<SourceFile> sources;
    std::unordered_map<std::string, std::vector<Entry>> by_target;
    std::unordered_map<std::string, std::vector<BiasEntry>> bias_by_target;
};

Stack::Stack() : impl(std::make_unique<Impl>()) {}
Stack::~Stack() = default;
Stack::Stack(Stack&&) noexcept = default;
Stack& Stack::operator=(Stack&&) noexcept = default;

namespace {

std::vector<PlannedItem> plan_target(const Stack& stack, Apply apply, std::string_view key) {
    std::vector<PlannedItem> out;
    if (!stack.impl) return out;
    const std::string bare(strip_prefixes(key));
    const auto it = stack.impl->by_target.find(bare);
    if (it == stack.impl->by_target.end()) return out;

    for (const Entry& e : it->second) {
        if (stack.files[e.file_idx].apply != apply) continue;
        if (e.strength == 0.0f || (e.dora_name.empty() && e.scale == 0.0f)) continue;
        const int pad_r =
            (e.kind == AdapterKind::lora && (e.in_cols % 8) == 0)
                ? static_cast<int>(math::align_up(static_cast<std::size_t>(e.rank), std::size_t{8}))
                : e.rank;
        PlannedItem item{};
        item.kind = e.kind;
        item.row_offset = e.row_offset;
        item.out_rows = e.out_rows;
        item.in_cols = e.in_cols;
        item.pad_rank = pad_r;
        item.scale = e.scale;
        item.alpha_scale = e.alpha_scale;
        item.strength = e.strength;
        item.dora_input_axis = e.dora_input_axis;
        item.dora_elems = e.dora_elems;
        item.r1 = e.r1;
        item.c1 = e.c1;
        item.r2 = e.r2;
        item.c2 = e.c2;
        item.swap_kron_halves =
            (e.kind == AdapterKind::kron) && e.swap_up_halves && (e.r1 % 2 != 0);
        item.loha_r1 = e.loha_r1;
        item.loha_r2 = e.loha_r2;
        item.entry = &e;
        out.push_back(item);
    }
    return out;
}

template <class EmitBf16, class EmitRaw, class EmitF32>
std::vector<Factors> emit_planned(const Stack& stack, const std::vector<PlannedItem>& items,
                                  EmitBf16&& emit_bf16, EmitRaw&& emit_raw, EmitF32&& emit_f32) {
    auto emit_view = [&](const SourceFile& src, const std::string& name, int sr, int sc, int dr,
                         int dc, bool swap_halves) {
        if (const std::byte* raw = src.raw_bf16_if_exact(name, dr, dc, swap_halves)) {
            const std::size_t bytes =
                static_cast<std::size_t>(dr) * static_cast<std::size_t>(dc) * sizeof(uint16_t);
            return emit_raw(raw, bytes);
        }
        return emit_bf16(src.read_bf16_2d(name, sr, sc, dr, dc, swap_halves));
    };

    std::vector<Factors> out;
    out.reserve(items.size());
    for (const PlannedItem& p : items) {
        const Entry& e = *p.entry;
        const SourceFile& src = stack.impl->sources[e.file_idx];
        const float* dora_ptr = p.dora_elems > 0 ? emit_f32(build_dora(src, e)) : nullptr;
        switch (p.kind) {
            case AdapterKind::lora: {
                const uint16_t* a =
                    e.t2.empty() ? emit_view(src, e.t0, e.rank, p.in_cols, p.pad_rank, p.in_cols, false)
                                 : emit_bf16(build_lora_a(src, e, p.pad_rank));
                const uint16_t* b =
                    emit_view(src, e.t1, p.out_rows, e.rank, p.out_rows, p.pad_rank,
                              e.swap_up_halves);
                out.push_back(Factors::make_lora(a, b, p.pad_rank, p.out_rows, p.scale,
                                                 p.alpha_scale, p.strength, p.row_offset, dora_ptr,
                                                 p.dora_input_axis));
                break;
            }
            case AdapterKind::kron: {
                const bool swap_w1 = e.swap_up_halves && (e.r1 % 2 == 0);
                const uint16_t* w1 =
                    !e.t0.empty() ? emit_view(src, e.t0, e.r1, e.c1, e.r1, e.c1, swap_w1)
                                  : emit_bf16(build_kron_w1(src, e, swap_w1));
                const uint16_t* w2 =
                    !e.t1.empty() ? emit_view(src, e.t1, e.r2, e.c2, e.r2, e.c2, false)
                                  : emit_bf16(build_kron_w2(src, e));
                out.push_back(Factors::make_kron(w1, w2, e.r1, e.c1, e.r2, e.c2, p.swap_kron_halves,
                                                 p.scale, p.alpha_scale, p.strength, p.row_offset,
                                                 dora_ptr, p.dora_input_axis));
                break;
            }
            case AdapterKind::loha: {
                const uint16_t* w1_a =
                    e.t4.empty() ? emit_view(src, e.t0, p.out_rows, p.loha_r1, p.out_rows,
                                             p.loha_r1, e.swap_up_halves)
                                 : emit_bf16(build_loha_wa(src, e.t0, e.t4, p.out_rows, p.loha_r1,
                                                           e.swap_up_halves));
                const uint16_t* w1_b =
                    emit_view(src, e.t1, p.loha_r1, p.in_cols, p.loha_r1, p.in_cols, false);
                const uint16_t* w2_a =
                    e.t5.empty() ? emit_view(src, e.t2, p.out_rows, p.loha_r2, p.out_rows,
                                             p.loha_r2, e.swap_up_halves)
                                 : emit_bf16(build_loha_wa(src, e.t2, e.t5, p.out_rows, p.loha_r2,
                                                           e.swap_up_halves));
                const uint16_t* w2_b =
                    emit_view(src, e.t3, p.loha_r2, p.in_cols, p.loha_r2, p.in_cols, false);
                out.push_back(Factors::make_loha(w1_a, w1_b, w2_a, w2_b, p.loha_r1, p.loha_r2,
                                                 p.out_rows, p.scale, p.alpha_scale, p.strength,
                                                 p.row_offset, dora_ptr, p.dora_input_axis));
                break;
            }
            case AdapterKind::diff: {
                const uint16_t* delta = emit_view(src, e.t0, p.out_rows, p.in_cols, p.out_rows,
                                                  p.in_cols, e.swap_up_halves);
                out.push_back(Factors::make_diff(delta, p.out_rows, p.scale, p.strength,
                                                 p.row_offset, dora_ptr, p.dora_input_axis));
                break;
            }
        }
    }
    return out;
}

}  // namespace

Stack open(std::span<const File> files, std::span<const Linear> linears, KeyPolicy policy) {
    Stack stack;
    stack.files.assign(files.begin(), files.end());
    stack.stats.resize(files.size());
    stack.impl->linears.assign(linears.begin(), linears.end());
    stack.impl->sources.reserve(files.size());

    const auto by_key = detail::build_linear_index(stack.impl->linears);

    for (std::size_t file_idx = 0; file_idx < files.size(); ++file_idx) {
        const File& file = files[file_idx];
        if (!std::isfinite(file.strength)) {
            throw std::runtime_error(os::path_utf8(file.path) + ": non-finite LoRA strength");
        }
        detail::ParsedAdapter parsed = detail::parse_adapter_file(file_idx, file, by_key, policy);
        for (auto& [target, entry] : parsed.entries) {
            stack.impl->by_target[target].push_back(std::move(entry));
        }
        for (auto& [target, bias] : parsed.bias_entries) {
            stack.impl->bias_by_target[target].push_back(std::move(bias));
        }
        stack.impl->sources.push_back(std::move(parsed.source));
        stack.stats[file_idx] = std::move(parsed.stats);
        const FileStats& st = stack.stats[file_idx];
        if (st.matched_adapters > 0 && st.skipped_tensors > 0) {
            const uint64_t total_p = st.matched_params + st.skipped_params;
            const double pct =
                total_p > 0 ? (100.0 * static_cast<double>(st.skipped_params) /
                               static_cast<double>(total_p))
                            : 0.0;
            char msg[384];
            std::snprintf(msg, sizeof(msg),
                          "lora: %s: loaded %zu adapter(s); skipped %zu unmatched tensor(s) "
                          "(%.1f%% of params, e.g. %s)",
                          os::path_utf8(parsed.resolved_path.filename()).c_str(),
                          st.matched_adapters, st.skipped_tensors, pct,
                          detail::join_samples(st.skipped_samples).c_str());
            log::info(msg);
        }
    }
    return stack;
}

bool has_entries(const Stack& stack, Apply apply, std::string_view key) noexcept {
    if (!stack.impl) return false;
    const auto it = stack.impl->by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->by_target.end()) return false;
    for (const Entry& e : it->second) {
        if (stack.files[e.file_idx].apply != apply) continue;
        if (e.strength == 0.0f || (e.dora_name.empty() && e.scale == 0.0f)) continue;
        return true;
    }
    return false;
}

bool has_bias_entries(const Stack& stack, Apply apply, std::string_view key) noexcept {
    if (!stack.impl) return false;
    const auto it = stack.impl->bias_by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->bias_by_target.end()) return false;
    for (const BiasEntry& b : it->second) {
        if (stack.files[b.file_idx].apply == apply && b.strength != 0.0f) return true;
    }
    return false;
}

std::vector<std::string> matched_targets(const Stack& stack, Apply apply) {
    std::vector<std::string> out;
    if (!stack.impl) return out;
    for (const auto& [target, entries] : stack.impl->by_target) {
        for (const Entry& e : entries) {
            if (stack.files[e.file_idx].apply != apply) continue;
            if (e.strength == 0.0f || (e.dora_name.empty() && e.scale == 0.0f)) continue;
            out.push_back(target);
            break;
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

void verify_all_applied(const Stack& stack, Apply apply,
                        const std::unordered_set<std::string>& applied, std::string_view context) {
    const auto expected = matched_targets(stack, apply);
    std::string missed;
    int miss_count = 0;
    for (const std::string& t : expected) {
        if (applied.contains(t)) continue;
        if (miss_count++ < 8) missed += " " + t;
    }
    SEPPIA_CHECK(miss_count == 0, std::string(context) + ": " + std::to_string(miss_count) +
                                      " matched LoRA target(s) were not folded:" + missed);
}

std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key) {
    std::size_t bytes = 0;
    for (const PlannedItem& p : plan_target(stack, apply, key)) {
        if (p.dora_elems > 0) {
            bytes += math::align_up(static_cast<std::size_t>(p.dora_elems) * sizeof(float),
                                    detail::k_align_bytes);
        }
        switch (p.kind) {
            case AdapterKind::lora:
                bytes += bf16_aligned_bytes(p.pad_rank, p.in_cols) +
                         bf16_aligned_bytes(p.out_rows, p.pad_rank);
                break;
            case AdapterKind::kron:
                bytes += bf16_aligned_bytes(p.r1, p.c1) + bf16_aligned_bytes(p.r2, p.c2);
                break;
            case AdapterKind::loha:
                bytes += bf16_aligned_bytes(p.out_rows, p.loha_r1) +
                         bf16_aligned_bytes(p.loha_r1, p.in_cols) +
                         bf16_aligned_bytes(p.out_rows, p.loha_r2) +
                         bf16_aligned_bytes(p.loha_r2, p.in_cols);
                break;
            case AdapterKind::diff:
                bytes += bf16_aligned_bytes(p.out_rows, p.in_cols);
                break;
        }
    }
    return bytes;
}

std::vector<Factors> read_factors_host(const Stack& stack, Apply apply, std::string_view key,
                                       std::byte* host_dst, std::uintptr_t va_base) {
    const std::vector<PlannedItem> items = plan_target(stack, apply, key);
    if (items.empty()) return {};
    std::size_t off = 0;
    auto step = [&](std::size_t bytes) {
        const std::uintptr_t va = va_base + off;
        off += math::align_up(bytes, detail::k_align_bytes);
        return va;
    };
    return emit_planned(
        stack, items,
        [&](const std::vector<uint16_t>& vec) {
            const std::size_t bytes = vec.size() * sizeof(uint16_t);
            if (bytes > 0) std::memcpy(host_dst + off, vec.data(), bytes);
            return reinterpret_cast<const uint16_t*>(step(bytes));
        },
        [&](const std::byte* raw, std::size_t bytes) {
            if (bytes > 0) std::memcpy(host_dst + off, raw, bytes);
            return reinterpret_cast<const uint16_t*>(step(bytes));
        },
        [&](const std::vector<float>& vec) {
            const std::size_t bytes = vec.size() * sizeof(float);
            if (bytes > 0) std::memcpy(host_dst + off, vec.data(), bytes);
            return reinterpret_cast<const float*>(step(bytes));
        });
}

HostFactors read_host(const Stack& stack, Apply apply, std::string_view key) {
    HostFactors hf;
    const std::size_t bytes = factor_bytes(stack, apply, key);
    if (bytes == 0) return hf;
    hf.storage.resize(bytes);
    hf.items = read_factors_host(stack, apply, key, hf.storage.data(),
                                 reinterpret_cast<std::uintptr_t>(hf.storage.data()));
    return hf;
}

std::size_t moe_factor_bytes(const Stack& stack, Apply apply, std::string_view key) {
    if (!stack.impl) return 0;
    const auto it = stack.impl->by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->by_target.end()) return 0;
    std::size_t bytes = 0;
    for (const Entry& e : it->second) {
        if (stack.files[e.file_idx].apply != apply) continue;
        if (e.strength == 0.0f || e.scale == 0.0f) continue;
        SEPPIA_CHECK(e.a_experts > 0 && e.b_experts > 0 && e.kind == AdapterKind::lora,
                     "lora::moe_factor_bytes: target is not a 3-D batched MoE LoRA");
        bytes += bf16_aligned_bytes(e.a_experts * e.rank, e.in_cols);
        bytes += bf16_aligned_bytes(e.b_experts * e.out_rows, e.rank);
    }
    return bytes;
}

std::vector<MoeFactors> read_moe_factors_host(const Stack& stack, Apply apply, std::string_view key,
                                              std::byte* host_dst, std::uintptr_t va_base) {
    std::vector<MoeFactors> out;
    if (!stack.impl) return out;
    const auto it = stack.impl->by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->by_target.end()) return out;

    std::size_t off = 0;
    auto emit_tensor = [&](const SourceFile& src, const std::string& name, int rows,
                           int cols) -> const uint16_t* {
        const std::size_t bytes =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
        if (const std::byte* raw = src.raw_bf16_if_exact(name, rows, cols, false)) {
            if (bytes > 0) std::memcpy(host_dst + off, raw, bytes);
        } else {
            const std::vector<uint16_t> bf = src.read_bf16_2d(name, rows, cols, rows, cols, false);
            if (bytes > 0) std::memcpy(host_dst + off, bf.data(), bytes);
        }
        const std::uintptr_t va = va_base + off;
        off += math::align_up(bytes, detail::k_align_bytes);
        return reinterpret_cast<const uint16_t*>(va);
    };

    for (const Entry& e : it->second) {
        if (stack.files[e.file_idx].apply != apply) continue;
        if (e.strength == 0.0f || e.scale == 0.0f) continue;
        SEPPIA_CHECK(e.a_experts > 0 && e.b_experts > 0 && e.kind == AdapterKind::lora,
                     "lora::read_moe_factors_host: target is not a 3-D batched MoE LoRA");
        const SourceFile& src = stack.impl->sources[e.file_idx];
        const uint16_t* a = emit_tensor(src, e.t0, e.a_experts * e.rank, e.in_cols);
        const uint16_t* b = emit_tensor(src, e.t1, e.b_experts * e.out_rows, e.rank);
        out.push_back(MoeFactors{a, b, e.a_experts, e.b_experts, e.rank, e.out_rows, e.row_offset,
                                 e.scale});
    }
    return out;
}

void fold_bias(const Stack& stack, Apply apply, std::string_view key, std::span<float> host_bias) {
    if (!stack.impl) return;
    const auto it = stack.impl->bias_by_target.find(std::string(strip_prefixes(key)));
    if (it == stack.impl->bias_by_target.end()) return;
    for (const BiasEntry& b : it->second) {
        if (stack.files[b.file_idx].apply != apply || b.strength == 0.0f) continue;
        if (b.row_offset < 0 ||
            static_cast<std::size_t>(b.row_offset) + static_cast<std::size_t>(b.rows) >
                host_bias.size()) {
            throw std::out_of_range("lora fold_bias: diff_b slice exceeds host_bias");
        }
        std::vector<float> vals = stack.impl->sources[b.file_idx].read_f32(b.name);
        if (b.swap_halves) swap_halves_vec(vals, static_cast<std::size_t>(b.rows), 1, b.name);
        for (int i = 0; i < b.rows; ++i) {
            host_bias[static_cast<std::size_t>(b.row_offset + i)] +=
                b.strength * vals[static_cast<std::size_t>(i)];
        }
    }
}

uint64_t hash_files(uint64_t seed,
                    std::span<const std::pair<std::filesystem::path, float>> loras) noexcept {
    uint64_t h = seed;
    for (const auto& [lora_path, lora_scale] : loras) {
        h = math::fnv1a64(os::path_utf8(lora_path), h);
        h = math::fnv1a64(&lora_scale, sizeof(lora_scale), h);
        std::error_code ec;
        std::filesystem::path size_path = lora_path;
        if (std::filesystem::is_directory(lora_path, ec)) {
            size_path = lora_path / "adapter_model.safetensors";
        }
        const auto lora_file_bytes = std::filesystem::file_size(size_path, ec);
        h = math::hash_combine(h, ec ? 0u : static_cast<uint64_t>(lora_file_bytes));
    }
    return h;
}

}  // namespace seppia::lora
