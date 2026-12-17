#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/l2_window.h"
#include "core/perf.h"
#include "core/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "models/common/graph.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <variant>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace q4 = seppia::models::qwen4;
namespace q4k = seppia::models::qwen4::kernels_q4;

namespace {

bool test_step_graph_key_and_buckets(const GpuContext& ctx) {
    bool ok = true;
    constexpr std::size_t k_24g = std::size_t{24} << 30;
    constexpr std::size_t k_48g = std::size_t{48} << 30;
    ok &= (q4::pick_step_row_bucket(1, k_24g) == 1);
    ok &= (q4::pick_step_row_bucket(3, k_24g) == 4);
    ok &= (q4::pick_step_row_bucket(7, k_24g) == 8);
    ok &= (q4::pick_step_row_bucket(12, k_24g) == 16);
    ok &= (q4::pick_step_row_bucket(20, k_24g) == 20);
    ok &= (q4::pick_step_row_bucket(22, k_24g) == 24);
    ok &= (q4::pick_step_row_bucket(32, k_24g) == 32);
    ok &= (q4::pick_step_row_bucket(48, k_24g) == 48);
    ok &= (q4::pick_step_row_bucket(60, k_24g) == 64);
    ok &= (q4::pick_step_row_bucket(40, k_48g) == 48);
    ok &= (q4::pick_step_row_bucket(60, k_48g) == 64);

    model::GraphCache<q4::StepGraphKey, std::monostate, q4::k_step_graph_cache_cap> cache;
    DeviceArray<int64_t> d_pos(std::vector<int64_t>(2, 0));
    DeviceArray<q4k::SoloStepArgs> d_args(std::vector<q4k::SoloStepArgs>(1));

    const std::vector<q4::StepGraphKey> keys = {
        {1, q4::StepHeadKind::pruned_argmax, q4::StepKind::linear_decode, 0, 1},
        {1, q4::StepHeadKind::pruned_argmax, q4::StepKind::linear_decode, q4::k_step_flag_paged, 1},
        {8, q4::StepHeadKind::pruned_argmax, q4::StepKind::solo_drafter_mega, 0, 1},
        {8, q4::StepHeadKind::pruned_topk, q4::StepKind::solo_verify_only,
         static_cast<uint8_t>(q4::k_step_flag_cvec_steer | q4::k_step_flag_sparse_qsa), 1},
        {16, q4::StepHeadKind::pruned_argmax, q4::StepKind::batch_verify, q4::k_step_flag_paged, 4},
        {16, q4::StepHeadKind::pruned_argmax, q4::StepKind::batch_verify, q4::k_step_flag_paged, 8},
        {16, q4::StepHeadKind::pruned_argmax, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_sparse_qsa), 4},
        {20, q4::StepHeadKind::dense_logits, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_has_modifiers), 4},
        {20, q4::StepHeadKind::dense_logits, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_has_modifiers |
                              q4::k_step_flag_has_bitmask),
         4},
        {48, q4::StepHeadKind::pruned_argmax, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_draft_ctx_proj), 8},
    };
    for (const q4::StepGraphKey& k : keys) {
        const auto r0 = model::capture_or_replay(cache, k, ctx.stream.get(), [&] {
            q4k::apply_solo_step_args(d_args.get(), d_pos.get(), nullptr, 0, ctx.stream.get());
        });
        const auto r1 = model::capture_or_replay(cache, k, ctx.stream.get(), [&] {
            q4k::apply_solo_step_args(d_args.get(), d_pos.get(), nullptr, 0, ctx.stream.get());
        });
        ok &= (r0.status == model::GraphReplay::captured);
        ok &= (r1.status == model::GraphReplay::hit);
    }
    ok &= (cache.entries.size() == keys.size());
    cache.clear(ctx.stream.get());
    ok &= cache.entries.empty();
    ctx.sync();
    std::printf("%s step_graph_key_and_buckets\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool run_io_graph_loop(const GpuContext& ctx, bool force_fallback, bool& saw_fallback_note) {
    perf::state().reset();
    q4::StepIoBuffer io;
    io.allocate(force_fallback);
    if (force_fallback) {
        if (io.is_mapped) return false;
        const auto notes = perf::state().snapshot_notes();
        saw_fallback_note = false;
        for (const auto& [tag, cnt] : notes) {
            if (tag == "mapped_io_fallback" && cnt > 0) saw_fallback_note = true;
        }
        if (!saw_fallback_note) return false;
    }

    DeviceArray<q4::StepInDev> d_in(std::vector<q4::StepInDev>(1));
    DeviceArray<q4::StepOutDev> d_out(std::vector<q4::StepOutDev>(1));
    DeviceArray<int64_t> d_pos(std::vector<int64_t>(2, 0));
    cuda::Event ev_in_consumed = cuda::Event::create();
    cuda::OwnedStream bg_stream = cuda::OwnedStream::create();
    cuda::Event bg_fork = cuda::Event::create();
    cuda::Event bg_join = cuda::Event::create();
    model::GraphCache<q4::StepGraphKey, std::monostate, 4> cache;
    const q4::StepGraphKey key{1, q4::StepHeadKind::pruned_argmax, q4::StepKind::linear_decode, 0};

    bool ok = true;
    bool in_flight = false;
    for (int round = 0; round < 12; ++round) {
        if (in_flight) {
            cuda::sync_stage(ev_in_consumed);
            in_flight = false;
        }
        q4::StepInDev& in = *io.in_host();
        in = {};
        in.solo_args.verify_pos[0] = 1000 + round * 7;
        in.solo_args.verify_pos[1] = 2000 + round * 11;
        in.tokens[0] = 42 + round;

        if (!io.is_mapped) {
            CUDA_CHECK(cudaMemcpyAsync(d_in.get(), io.in_host(), sizeof(q4::StepInDev),
                                       cudaMemcpyHostToDevice, ctx.stream.get()));
            ev_in_consumed.record(ctx.stream.get());
        }

        const auto replay = model::capture_or_replay(cache, key, ctx.stream.get(), [&] {
            if (io.is_mapped) {
                CUDA_CHECK(cudaMemcpyAsync(d_in.get(), io.in_mapped_dev(), sizeof(q4::StepInDev),
                                           cudaMemcpyDefault, ctx.stream.get()));
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                CUDA_CHECK(cudaStreamIsCapturing(ctx.stream.get(), &cap));
                if (cap == cudaStreamCaptureStatusActive) {
                    CUDA_CHECK(cudaEventRecordWithFlags(ev_in_consumed.get(), ctx.stream.get(),
                                                        cudaEventRecordExternal));
                } else {
                    ev_in_consumed.record(ctx.stream.get());
                }
            }
            bg_fork.record(ctx.stream.get());
            bg_fork.wait(bg_stream.get());
            q4k::apply_solo_step_args(&d_in.get()->solo_args, d_pos.get(), nullptr, 0,
                                      bg_stream.get());
            bg_join.record(bg_stream.get());
            bg_join.wait(ctx.stream.get());
            CUDA_CHECK(cudaMemcpyAsync(d_out.get()->argmax_tokens, d_in.get()->tokens,
                                       sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                       ctx.stream.get()));
            if (io.is_mapped) {
                CUDA_CHECK(cudaMemcpyAsync(io.out_mapped_dev(), d_out.get(),
                                           sizeof(q4::StepOutDev), cudaMemcpyDefault,
                                           ctx.stream.get()));
            }
        });
        ok &= (replay.status != model::GraphReplay::fallback);
        if (!io.is_mapped) {
            CUDA_CHECK(cudaMemcpyAsync(io.out_host(), d_out.get(), sizeof(q4::StepOutDev),
                                       cudaMemcpyDeviceToHost, ctx.stream.get()));
        }
        in_flight = true;

        cuda::sync_download(ctx.stream.get());
        const auto pos_got = d_pos.download();
        ok &= (pos_got[0] == 1000 + round * 7);
        ok &= (pos_got[1] == 2000 + round * 11);
        ok &= (io.out_host()->argmax_tokens[0] == 42 + round);
    }

    if (in_flight) cuda::sync_stage(ev_in_consumed);
    {
        q4::Qwen4L2SuspendGuard suspend(ctx.stream.get(), nullptr, bg_stream.get());
        (void)suspend;
    }
    cache.clear(ctx.stream.get());
    cuda::clear_l2_access_window(bg_stream.get());
    cuda::drain_teardown(bg_stream.get());
    cuda::drain_teardown(ev_in_consumed);
    return ok;
}

bool test_mapped_and_fallback_io(const GpuContext& ctx) {
    bool dummy = false;
    bool ok_mapped = run_io_graph_loop(ctx, false, dummy);
    bool saw_note = false;
    bool ok_fallback = run_io_graph_loop(ctx, true, saw_note);
    const bool ok = ok_mapped && ok_fallback && saw_note;
    std::printf("%s mapped_and_fallback_io (mapped=%d fallback=%d note=%d)\n",
                ok ? "PASS" : "FAIL", ok_mapped ? 1 : 0, ok_fallback ? 1 : 0, saw_note ? 1 : 0);
    return ok;
}

bool test_mask_inactive_router_rows(const GpuContext& ctx) {
    constexpr int k_tokens = 20;
    constexpr int k_top_k = 8;
    constexpr int k_active = 13;
    std::vector<int32_t> h_idx(k_tokens * k_top_k);
    std::vector<float> h_wts(k_tokens * k_top_k);
    for (int i = 0; i < k_tokens * k_top_k; ++i) {
        h_idx[static_cast<std::size_t>(i)] = i % 256;
        h_wts[static_cast<std::size_t>(i)] = 0.125f;
    }
    DeviceArray<int32_t> d_idx(h_idx);
    DeviceArray<float> d_wts(h_wts);
    DeviceArray<int32_t> d_active(std::vector<int32_t>{k_active});

    q4k::mask_inactive_router_rows(d_idx.get(), d_wts.get(), k_tokens, k_top_k, d_active.get(),
                                   ctx.stream.get());
    ctx.sync();

    const auto got_idx = d_idx.download();
    const auto got_wts = d_wts.download();
    bool ok = true;
    for (int r = 0; r < k_tokens; ++r) {
        for (int k = 0; k < k_top_k; ++k) {
            const std::size_t off = static_cast<std::size_t>(r * k_top_k + k);
            if (r < k_active) {
                ok &= (got_idx[off] == h_idx[off]);
                ok &= (got_wts[off] == h_wts[off]);
            } else {
                ok &= (got_idx[off] == -1);
                ok &= (got_wts[off] == 0.0f);
            }
        }
    }
    std::printf("%s mask_inactive_router_rows\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_qsa_direct_kv_int8_parity(const GpuContext& ctx) {
    namespace attn = seppia::kernels::attn;
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_rot = 64;
    constexpr float k_eps = 1e-6f;
    constexpr float k_theta = 10000000.0f;
    constexpr int k_tokens = 8;
    constexpr int k_max_pages = 8;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};

    Rng rng(20261217ULL);
    auto h_qg = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_q_heads * 2 * k_d, 0.5);
    auto h_k = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_kv_heads * k_d, 0.5);
    auto h_v = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_kv_heads * k_d, 0.5);
    for (int t = 0; t < k_tokens; ++t) {
        for (int h = 0; h < k_kv_heads; ++h) {
            const std::size_t off = (static_cast<std::size_t>(t) * k_kv_heads + h) * k_d;
            h_k[off + ((t * 17 + h * 31) % k_d)] = (t & 1) ? -1000.0f : 1000.0f;
            h_v[off + ((t * 23 + h * 19) % k_d)] = (t & 1) ? 1000.0f : -1000.0f;
        }
    }
    const auto h_qw = randn(rng, k_d, 0.25, 1.0);
    const auto h_kw = randn(rng, k_d, 0.25, 1.0);
    DeviceArray<uint16_t> d_qg(to_bf16(h_qg)), d_k(to_bf16(h_k)), d_v(to_bf16(h_v));
    DeviceArray<float> d_qw(h_qw), d_kw(h_kw);
    DeviceArray<uint16_t> d_q_ref(static_cast<std::size_t>(k_tokens) * k_q_heads * k_d);
    DeviceArray<uint16_t> d_k_ref(static_cast<std::size_t>(k_tokens) * k_kv_heads * k_d);
    DeviceArray<uint16_t> d_v_ref(static_cast<std::size_t>(k_tokens) * k_kv_heads * k_d);
    DeviceArray<uint16_t> d_q_dir(static_cast<std::size_t>(k_tokens) * k_q_heads * k_d);

    const std::size_t k_pb = attn::gqa_k_bytes(kv::Format::int8, attn::k_kv_page_tokens, k_kv_heads, k_d);
    const std::size_t v_pb = attn::gqa_v_bytes(kv::Format::int8, attn::k_kv_page_tokens, k_kv_heads, k_d);
    const std::size_t a_pb = attn::gqa_aux_bytes(kv::Format::int8, attn::k_kv_page_tokens, k_kv_heads, k_d);
    const int64_t pos0 = 13;
    std::vector<int32_t> h_bt(k_max_pages, -1);
    for (int p = 0; p < k_max_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_max_pages - 1 - p;
    DeviceArray<int32_t> d_bt(h_bt);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});

    bool ok = true;
    for (bool paged : {false, true}) {
        DeviceArray<uint8_t> kc_ref(k_max_pages * k_pb), vc_ref(k_max_pages * v_pb),
            ac_ref(k_max_pages * a_pb);
        DeviceArray<uint8_t> kc_dir(k_max_pages * k_pb), vc_dir(k_max_pages * v_pb),
            ac_dir(k_max_pages * a_pb);
        kc_ref.zero(); vc_ref.zero(); ac_ref.zero();
        kc_dir.zero(); vc_dir.zero(); ac_dir.zero();

        q4k::qsa_qkv_prep_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_q_heads * 2 * k_d,
            reinterpret_cast<const __nv_bfloat16*>(d_k.get()), k_kv_heads * k_d,
            reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_heads * k_d, d_qw.get(),
            d_kw.get(), reinterpret_cast<__nv_bfloat16*>(d_q_ref.get()),
            reinterpret_cast<__nv_bfloat16*>(d_k_ref.get()),
            reinterpret_cast<__nv_bfloat16*>(d_v_ref.get()), k_tokens, k_q_heads, k_kv_heads, k_d,
            k_rot, k_eps, k_theta, 0, d_pos.get(), true, ctx.stream.get());
        attn::GqaPackKv pk{};
        pk.format = kv::Format::int8;
        pk.k = d_k_ref.get();
        pk.v = d_v_ref.get();
        pk.tokens = k_tokens;
        pk.pos_dev = d_pos.get();
        pk.k_cache = kc_ref.get();
        pk.v_cache = vc_ref.get();
        pk.aux_cache = ac_ref.get();
        pk.block_table = paged ? d_bt.get() : nullptr;
        pk.max_pages = paged ? k_max_pages : 0;
        pk.shape = shape;
        attn::gqa_pack_kv(pk, ctx.stream.get());

        q4k::QsaDirectKvStore store{};
        store.k_cache = kc_dir.get();
        store.v_cache = vc_dir.get();
        store.aux_cache = ac_dir.get();
        store.kv_fmt = kv::Format::int8;
        store.kv_pos_dev = d_pos.get();
        store.block_tables = paged ? d_bt.get() : nullptr;
        store.max_pages_per_slot = paged ? k_max_pages : 0;
        store.k_page_stride_bytes = static_cast<int64_t>(k_pb);
        store.v_page_stride_bytes = static_cast<int64_t>(v_pb);
        store.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
        q4k::qsa_qkv_prep_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_q_heads * 2 * k_d,
            reinterpret_cast<const __nv_bfloat16*>(d_k.get()), k_kv_heads * k_d,
            reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_heads * k_d, d_qw.get(),
            d_kw.get(), reinterpret_cast<__nv_bfloat16*>(d_q_dir.get()), nullptr, nullptr, k_tokens,
            k_q_heads, k_kv_heads, k_d, k_rot, k_eps, k_theta, 0, d_pos.get(), true,
            ctx.stream.get(), nullptr, &store);
        ctx.sync();

        ok &= (d_q_dir.download() == d_q_ref.download());
        ok &= (kc_dir.download() == kc_ref.download());
        ok &= (vc_dir.download() == vc_ref.download());
        ok &= (ac_dir.download() == ac_ref.download());
    }

    constexpr int k_slots = 4;
    constexpr int k_pages_per_slot = 4;
    constexpr int k_total_pages = k_slots * k_pages_per_slot;
    std::vector<kernels::SlotInput> h_slots(k_slots);
    h_slots[0] = {.slot_id = 0, .seq_tokens = 14, .draft_tokens = 2, .offset_rows = 0};
    h_slots[1] = {.slot_id = 1, .seq_tokens = 30, .draft_tokens = 1, .offset_rows = 3};
    h_slots[2] = {.slot_id = -1, .seq_tokens = 0, .draft_tokens = 0, .offset_rows = 5};
    h_slots[3] = {.slot_id = 3, .seq_tokens = 15, .draft_tokens = 2, .offset_rows = 5};
    DeviceArray<kernels::SlotInput> d_slots(h_slots);
    std::vector<int32_t> h_sbt(k_slots * k_pages_per_slot, -1);
    for (int s = 0; s < k_slots; ++s) {
        for (int p = 0; p < k_pages_per_slot; ++p) {
            h_sbt[static_cast<std::size_t>(s * k_pages_per_slot + p)] =
                k_total_pages - 1 - (s * k_pages_per_slot + p);
        }
    }
    DeviceArray<int32_t> d_sbt(h_sbt);
    DeviceArray<uint8_t> skc_ref(k_total_pages * k_pb), svc_ref(k_total_pages * v_pb),
        sac_ref(k_total_pages * a_pb);
    DeviceArray<uint8_t> skc_dir(k_total_pages * k_pb), svc_dir(k_total_pages * v_pb),
        sac_dir(k_total_pages * a_pb);
    skc_ref.zero(); svc_ref.zero(); sac_ref.zero();
    skc_dir.zero(); svc_dir.zero(); sac_dir.zero();
    d_q_ref.zero(); d_q_dir.zero(); d_k_ref.zero(); d_v_ref.zero();

    q4k::qsa_qkv_prep_slots_bf16(
        reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_q_heads * 2 * k_d,
        reinterpret_cast<const __nv_bfloat16*>(d_k.get()), k_kv_heads * k_d,
        reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_heads * k_d, d_qw.get(), d_kw.get(),
        reinterpret_cast<__nv_bfloat16*>(d_q_ref.get()),
        reinterpret_cast<__nv_bfloat16*>(d_k_ref.get()),
        reinterpret_cast<__nv_bfloat16*>(d_v_ref.get()), d_slots.get(), k_slots, k_tokens,
        k_q_heads, k_kv_heads, k_d, k_rot, k_eps, k_theta, true, ctx.stream.get());
    attn::GqaPackKvSlots pks{};
    pks.format = kv::Format::int8;
    pks.k = d_k_ref.get();
    pks.v = d_v_ref.get();
    pks.slots_dev = d_slots.get();
    pks.bucket_slots = k_slots;
    pks.max_rows = k_tokens;
    pks.block_tables = d_sbt.get();
    pks.max_pages_per_slot = k_pages_per_slot;
    pks.k_cache = skc_ref.get();
    pks.v_cache = svc_ref.get();
    pks.aux_cache = sac_ref.get();
    pks.k_page_stride_bytes = static_cast<int64_t>(k_pb);
    pks.v_page_stride_bytes = static_cast<int64_t>(v_pb);
    pks.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
    pks.shape = shape;
    attn::gqa_pack_kv_slots(pks, ctx.stream.get());

    q4k::QsaDirectKvStore sstore{};
    sstore.k_cache = skc_dir.get();
    sstore.v_cache = svc_dir.get();
    sstore.aux_cache = sac_dir.get();
    sstore.kv_fmt = kv::Format::int8;
    sstore.block_tables = d_sbt.get();
    sstore.max_pages_per_slot = k_pages_per_slot;
    sstore.k_page_stride_bytes = static_cast<int64_t>(k_pb);
    sstore.v_page_stride_bytes = static_cast<int64_t>(v_pb);
    sstore.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
    q4k::qsa_qkv_prep_slots_bf16(
        reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_q_heads * 2 * k_d,
        reinterpret_cast<const __nv_bfloat16*>(d_k.get()), k_kv_heads * k_d,
        reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_heads * k_d, d_qw.get(), d_kw.get(),
        reinterpret_cast<__nv_bfloat16*>(d_q_dir.get()), nullptr, nullptr, d_slots.get(), k_slots,
        k_tokens, k_q_heads, k_kv_heads, k_d, k_rot, k_eps, k_theta, true, ctx.stream.get(),
        &sstore);
    ctx.sync();

    ok &= (d_q_dir.download() == d_q_ref.download());
    ok &= (skc_dir.download() == skc_ref.download());
    ok &= (svc_dir.download() == svc_ref.download());
    ok &= (sac_dir.download() == sac_ref.download());
    std::printf("%s qsa_direct_kv_int8_parity (solo contig+paged + batch slots bit-exact)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    GpuContext ctx;
    bool ok = true;
    ok &= test_step_graph_key_and_buckets(ctx);
    ok &= test_mapped_and_fallback_io(ctx);
    ok &= test_mask_inactive_router_rows(ctx);
    ok &= test_qsa_direct_kv_int8_parity(ctx);
    return ok ? 0 : 1;
}
