#include "kernels/attn/attn.h"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::attn {

namespace detail {
void decode_m1(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void decode_tc(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void decode_lb(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void decode_seal(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void prefill_seal(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void pack_seal_kv_impl(const PackKv& args, Stream stream);
void seal_step_impl(const SealStep& args, Stream stream);
void pack_kv_impl(const PackKv& args, Stream stream);
void prefill_std(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void prefill_lb(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void prep_impl(const Prep& args, Stream stream);
void rel_logits_impl(const void* rel_bf16, const float* rel_proj, int tokens, void* out_bf16,
                     Stream stream);
void ring_gather_impl(const void* k_ring_bf16, const void* v_ring_bf16, const int64_t* ring_pos,
                      int pos0, int tokens, void* k_rows_bf16, void* v_rows_bf16, int* kpos,
                      int kpos_rows, Stream stream);
void ring_update_impl(const void* k_rows_bf16, const void* v_rows_bf16, int pos0, int tokens,
                      void* k_ring_bf16, void* v_ring_bf16, int64_t* ring_pos, Stream stream);
void key_tile_bounds_impl(const int* kpos, int kv_len, void* bounds_int4, Stream stream);
void decode_paged_impl(const DecodePaged& args, const gpu::Facts& facts, const gpu::Paths& paths,
                       Stream stream);
void commit_conv_kv_slots_impl(const CommitConvKvSlots& args, Stream stream);
void commit_sliding_slots_impl(const CommitSlidingSlots& args, Stream stream);
void commit_full_kv_slots_impl(const CommitFullKvSlots& args, Stream stream);
void pack_kv_paged_impl(const PackKvPaged& args, Stream stream);
void seal_commit_slots_impl(const SealCommitSlots& args, Stream stream);
void seal_step_slots_impl(const SealStepSlots& args, Stream stream);
}  // namespace detail

namespace {

constexpr std::size_t k_counter_bytes = 256;

constexpr std::size_t decode_scratch_bytes(int max_m, const Shape& shape) noexcept {
    const std::size_t pstr = static_cast<std::size_t>(shape.head_dim + 4);
    const std::size_t part = static_cast<std::size_t>(shape.kv_heads) * k_max_splits *
                             static_cast<std::size_t>(shape.gqa()) *
                             static_cast<std::size_t>(max_m) * pstr * sizeof(float);
    const std::size_t stage = static_cast<std::size_t>(shape.kv_heads) * 2 *
                              static_cast<std::size_t>(max_m) *
                              static_cast<std::size_t>(shape.head_dim) * sizeof(uint16_t);
    return math::align_up(part + stage, std::size_t{256});
}

const void* byte_offset(const void* p, std::size_t off) noexcept {
    return static_cast<const uint8_t*>(p) + off;
}

void* byte_offset(void* p, std::size_t off) noexcept {
    return static_cast<uint8_t*>(p) + off;
}

}  // namespace

WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths, int max_m,
                               int max_ctx_tokens, kv::Format format, const Shape& shape) {
    (void)facts;
    (void)paths;
    (void)format;
    SEPPIA_CHECK(max_m >= 1 && max_m <= k_max_decode_m, "attn::workspace_bytes: max_m must be in 1..8");
    SEPPIA_CHECK(max_ctx_tokens >= 0, "attn::workspace_bytes: max_ctx_tokens must be non-negative");
    SEPPIA_CHECK(shape.q_heads > 0 && shape.kv_heads > 0 && shape.head_dim > 0 &&
                     (shape.q_heads % shape.kv_heads) == 0,
                 "attn::workspace_bytes: invalid attention shape");
    return WorkspaceBytes{decode_scratch_bytes(max_m, shape), k_counter_bytes};
}

void decode(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.window == 0 || args.window == k_window,
                 "attn::decode: window must be 0 (full) or 1024 (sliding)");
    const bool full = (args.window == 0);
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_decode_m, "attn::decode: m must be in 1..8");
    SEPPIA_CHECK(args.proj && args.q_scale && args.r_scale && args.rel_proj && args.k_conv &&
                     args.v_conv && args.conv_k_state && args.conv_v_state && args.k_cache &&
                     args.v_cache && args.pos && args.out,
                 "attn::decode: null argument");
    SEPPIA_CHECK(full || args.format == kv::Format::bf16,
                 "attn::decode: sliding caches must be bf16");
    SEPPIA_CHECK(args.cache_rows >= 1 && args.cache_rows <= (int64_t{1} << 30),
                 "attn::decode: cache_rows must be in 1..2^30");
    if (!full) {
        SEPPIA_CHECK(args.cache_rows == k_window, "attn::decode: sliding cache_rows must be 1024");
        SEPPIA_CHECK(args.kpos != nullptr, "attn::decode: sliding layer requires kpos");
    }
    SEPPIA_CHECK(args.shape.q_heads == 24 && args.shape.kv_heads == 8 && args.shape.head_dim == 128,
                 "attn::decode: unsupported attention shape");
    const std::size_t need_scratch = decode_scratch_bytes(args.m, args.shape);
    SEPPIA_CHECK(args.workspace.scratch != nullptr && args.workspace.scratch_bytes >= need_scratch,
                 "attn::decode: workspace.scratch too small");
    SEPPIA_CHECK(args.workspace.counters != nullptr && args.workspace.counter_bytes >= k_counter_bytes,
                 "attn::decode: workspace.counters too small");

    if (full && kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.aux_cache && args.k_sink && args.v_sink && args.k_win && args.v_win,
                     "attn::decode: sealed format requires aux_cache, sink, and win buffers");
        detail::decode_seal(args, facts, paths, stream);
        return;
    }
    if (full && kv::is_low_bit(args.format)) {
        detail::decode_lb(args, facts, paths, stream);
        return;
    }
    if (args.m == 1) {
        detail::decode_m1(args, facts, paths, stream);
        return;
    }
    detail::decode_tc(args, facts, paths, stream);
}

void seal_step(const SealStep& args, Stream stream) {
    SEPPIA_CHECK(kv::is_sealed(args.format), "attn::seal_step: format must be sealed");
    SEPPIA_CHECK(args.pos != nullptr, "attn::seal_step: null pos");
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_decode_m, "attn::seal_step: m must be in 1..8");
    SEPPIA_CHECK(args.full_visits >= 1 && args.full_visits <= kv::k_max_full_visits,
                 "attn::seal_step: full_visits out of range");
    SEPPIA_CHECK(args.shape.kv_heads == 8 && args.shape.head_dim == 128,
                 "attn::seal_step: unsupported attention shape");
    for (int i = 0; i < args.full_visits; ++i) {
        SEPPIA_CHECK(args.k_cache[i] && args.v_cache[i] && args.aux_cache[i] &&
                         args.k_win[i] && args.v_win[i],
                     "attn::seal_step: null cache or win pointer");
    }
    detail::seal_step_impl(args, stream);
}

void pack_kv(const PackKv& args, Stream stream) {
    SEPPIA_CHECK(args.tokens >= 0, "attn::pack_kv: tokens must be non-negative");
    if (args.tokens == 0) return;
    SEPPIA_CHECK(args.pos0 >= 0, "attn::pack_kv: pos0 must be non-negative");
    SEPPIA_CHECK(args.k && args.v && args.k_cache && args.v_cache, "attn::pack_kv: null argument");
    if (kv::spec(args.format).aux_block_bytes > 0) {
        SEPPIA_CHECK(args.aux_cache != nullptr, "attn::pack_kv: aux_cache required for format");
    }
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink && args.v_sink && args.k_win && args.v_win,
                     "attn::pack_kv: sealed format requires sink and win buffers");
        detail::pack_seal_kv_impl(args, stream);
        return;
    }
    detail::pack_kv_impl(args, stream);
}

void pack_kv(const kv::CacheView& cache, int full_visit_idx, const void* k_bf16,
             const void* v_bf16, int tokens, int64_t pos0, Stream stream) {
    const int limit = cache.full_visits > 0 ? cache.full_visits : kv::k_max_full_visits;
    SEPPIA_CHECK(full_visit_idx >= 0 && full_visit_idx < limit &&
                     full_visit_idx < kv::k_max_full_visits,
                 "attn::pack_kv: full_visit_idx out of range");
    SEPPIA_CHECK(pos0 >= 0 && pos0 + tokens <= cache.capacity_tokens,
                 "attn::pack_kv: token range exceeds cache capacity");
    PackKv args{};
    args.format = cache.format;
    args.k = k_bf16;
    args.v = v_bf16;
    args.tokens = tokens;
    args.pos0 = pos0;
    args.k_cache = cache.k[full_visit_idx];
    args.v_cache = cache.v[full_visit_idx];
    args.aux_cache = cache.aux[full_visit_idx];
    args.k_sink = cache.k_sink[full_visit_idx];
    args.v_sink = cache.v_sink[full_visit_idx];
    args.k_win = cache.k_win[full_visit_idx];
    args.v_win = cache.v_win[full_visit_idx];
    pack_kv(args, stream);
}

void prefill(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.tokens > 0 && args.q && args.k && args.v && args.rel && args.proj && args.out,
                 "attn::prefill: invalid argument");
    SEPPIA_CHECK(args.proj_ld > 0, "attn::prefill: proj_ld must be positive");
    SEPPIA_CHECK(args.shape.q_heads == 24 && args.shape.kv_heads == 8 && args.shape.head_dim == 128,
                 "attn::prefill: unsupported attention shape");
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.window == 0, "attn::prefill: sealed KV is full-attention only");
        SEPPIA_CHECK(args.aux && args.k_sink && args.v_sink && args.k_win && args.v_win,
                     "attn::prefill: sealed format requires aux, sink, and win buffers");
        detail::prefill_seal(args, facts, paths, stream);
        return;
    }
    if (kv::is_low_bit(args.format)) {
        SEPPIA_CHECK(args.window == 0, "attn::prefill: low-bit KV is full-attention only");
        detail::prefill_lb(args, facts, paths, stream);
        return;
    }

    SEPPIA_CHECK(args.kv_len > 0, "attn::prefill: kv_len must be positive");
    const bool expl = (args.kpos != nullptr);
    if (expl) {
        SEPPIA_CHECK(args.bounds != nullptr, "attn::prefill: explicit keys require bounds");
        SEPPIA_CHECK((args.kv_len + k_prefill_key_tile - 1) / k_prefill_key_tile <= k_prefill_max_tiles,
                     "attn::prefill: explicit keys exceed k_prefill_max_tiles");
    }

    if (args.window > 0 && paths.sliding_prefill == gpu::SlidingPrefillPath::split_1024_l2 &&
        args.tokens > 1024) {
        for (int t0 = 0; t0 < args.tokens; t0 += 1024) {
            const int sub_t = std::min(1024, args.tokens - t0);
            Prefill sub = args;
            sub.q = byte_offset(args.q, static_cast<std::size_t>(t0) * static_cast<std::size_t>(args.shape.q_heads) * static_cast<std::size_t>(args.shape.head_dim) * sizeof(uint16_t));
            sub.rel = byte_offset(args.rel, static_cast<std::size_t>(t0) * static_cast<std::size_t>(args.shape.q_heads) * static_cast<std::size_t>(args.shape.rel_extent) * sizeof(uint16_t));
            sub.proj = byte_offset(args.proj, static_cast<std::size_t>(t0) * args.proj_ld * sizeof(uint16_t));
            sub.out = byte_offset(args.out, static_cast<std::size_t>(t0) * static_cast<std::size_t>(args.shape.q_heads) * static_cast<std::size_t>(args.shape.head_dim) * sizeof(uint16_t));
            sub.tokens = sub_t;
            sub.pos0 = args.pos0 + t0;
            detail::prefill_std(sub, facts, paths, stream);
        }
        return;
    }

    detail::prefill_std(args, facts, paths, stream);
}

void prep(const Prep& args, Stream stream) {
    SEPPIA_CHECK(args.tokens > 0 && args.proj_ld > 0 && args.proj && args.q_scale && args.r_scale &&
                     args.k_conv && args.v_conv && args.conv_k_state && args.conv_v_state &&
                     args.q_out && args.rel_out && args.k_out && args.v_out,
                 "attn::prep: invalid argument");
    detail::prep_impl(args, stream);
}

void rel_logits(const void* rel_bf16, const float* rel_proj, int tokens, void* out_bf16,
                Stream stream) {
    SEPPIA_CHECK(tokens > 0 && rel_bf16 && rel_proj && out_bf16,
                 "attn::rel_logits: invalid argument");
    detail::rel_logits_impl(rel_bf16, rel_proj, tokens, out_bf16, stream);
}

void ring_gather(const void* k_ring_bf16, const void* v_ring_bf16, const int64_t* ring_pos,
                 int pos0, int tokens, void* k_rows_bf16, void* v_rows_bf16, int* kpos,
                 int kpos_rows, Stream stream) {
    SEPPIA_CHECK(k_ring_bf16 && v_ring_bf16 && ring_pos && k_rows_bf16 && v_rows_bf16 && kpos &&
                     tokens > 0 && kpos_rows >= k_rel_extent + tokens,
                 "attn::ring_gather: invalid argument");
    detail::ring_gather_impl(k_ring_bf16, v_ring_bf16, ring_pos, pos0, tokens, k_rows_bf16,
                             v_rows_bf16, kpos, kpos_rows, stream);
}

void ring_update(const void* k_rows_bf16, const void* v_rows_bf16, int pos0, int tokens,
                 void* k_ring_bf16, void* v_ring_bf16, int64_t* ring_pos, Stream stream) {
    SEPPIA_CHECK(k_rows_bf16 && v_rows_bf16 && k_ring_bf16 && v_ring_bf16 && ring_pos && tokens >= 0,
                 "attn::ring_update: invalid argument");
    detail::ring_update_impl(k_rows_bf16, v_rows_bf16, pos0, tokens, k_ring_bf16, v_ring_bf16,
                             ring_pos, stream);
}

void key_tile_bounds(const int* kpos, int kv_len, void* bounds_int4, Stream stream) {
    SEPPIA_CHECK(kpos && bounds_int4 && kv_len >= 0, "attn::key_tile_bounds: invalid argument");
    detail::key_tile_bounds_impl(kpos, kv_len, bounds_int4, stream);
}

void decode_paged(const DecodePaged& args, const gpu::Facts& facts, const gpu::Paths& paths,
                  Stream stream) {
    detail::decode_paged_impl(args, facts, paths, stream);
}

void commit_conv_kv_slots(const CommitConvKvSlots& args, Stream stream) {
    detail::commit_conv_kv_slots_impl(args, stream);
}

void commit_sliding_slots(const CommitSlidingSlots& args, Stream stream) {
    detail::commit_sliding_slots_impl(args, stream);
}

void commit_full_kv_slots(const CommitFullKvSlots& args, Stream stream) {
    detail::commit_full_kv_slots_impl(args, stream);
}

void pack_kv_paged(const PackKvPaged& args, Stream stream) {
    detail::pack_kv_paged_impl(args, stream);
}

void seal_commit_slots(const SealCommitSlots& args, Stream stream) {
    detail::seal_commit_slots_impl(args, stream);
}

void seal_step_slots(const SealStepSlots& args, Stream stream) {
    detail::seal_step_slots_impl(args, stream);
}

}  // namespace seppia::kernels::attn
