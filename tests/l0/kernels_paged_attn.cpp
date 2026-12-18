#include "test_gpu_utils.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/gdn/gdn.h"
#include "seppia/kv.h"
#include "test_support.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test;
using namespace seppia::test::l0;
using seppia::kernels::SlotInput;
namespace attn = seppia::kernels::attn;
namespace gdn = seppia::kernels::gdn;

bool test_patch_block_tables(GpuContext& ctx) {
    constexpr int k_slots = 4;
    constexpr int k_max_pages = 16;
    std::vector<int32_t> bt(static_cast<std::size_t>(k_slots * k_max_pages), -1);
    bt[0 * k_max_pages + 0] = 7;
    bt[2 * k_max_pages + 0] = 3;
    DeviceArray<int32_t> d_bt(bt);

    std::vector<SlotInput> slots(k_slots);
    slots[0].slot_id = 0;
    slots[0].new_logical_page = 1;
    slots[0].new_page_id = 42;
    slots[1].slot_id = -1;
    slots[1].new_logical_page = 0;
    slots[1].new_page_id = 99;
    slots[2].slot_id = 2;
    slots[2].new_logical_page = 1;
    slots[2].new_page_id = 13;
    slots[3].slot_id = 3;
    slots[3].new_logical_page = -1;
    slots[3].new_page_id = 55;
    DeviceArray<SlotInput> d_slots(slots);

    attn::patch_block_tables(d_bt.get(), k_max_pages, d_slots.get(), k_slots, ctx.stream.get());
    ctx.sync();

    const auto got = d_bt.download();
    bool ok = true;
    ok &= (got[0 * k_max_pages + 0] == 7 && got[0 * k_max_pages + 1] == 42);
    ok &= (got[1 * k_max_pages + 0] == -1);
    ok &= (got[2 * k_max_pages + 0] == 3 && got[2 * k_max_pages + 1] == 13);
    ok &= (got[3 * k_max_pages + 0] == -1);
    std::printf("%s patch_block_tables\n", ok ? "PASS" : "FAIL");
    return ok;
}

std::vector<double> gqa_attention_oracle(const std::vector<float>& q_row,
                                         const std::vector<float>& k_seq,
                                         const std::vector<float>& v_seq,
                                         const std::vector<float>& gate_row, int q_heads,
                                         int kv_heads, int head_dim, int kv_len, float scale) {
    const int group = q_heads / kv_heads;
    std::vector<double> out(static_cast<std::size_t>(q_heads * head_dim), 0.0);
    for (int qh = 0; qh < q_heads; ++qh) {
        const int g = qh / group;
        std::vector<double> scores(static_cast<std::size_t>(kv_len), 0.0);
        double max_s = -1e30;
        for (int t = 0; t < kv_len; ++t) {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(q_row[static_cast<std::size_t>(qh * head_dim + d)]) *
                       static_cast<double>(
                           k_seq[static_cast<std::size_t>((t * kv_heads + g) * head_dim + d)]);
            }
            scores[static_cast<std::size_t>(t)] = dot * static_cast<double>(scale);
            max_s = std::max(max_s, scores[static_cast<std::size_t>(t)]);
        }
        double sum = 0.0;
        for (int t = 0; t < kv_len; ++t) {
            scores[static_cast<std::size_t>(t)] =
                std::exp(scores[static_cast<std::size_t>(t)] - max_s);
            sum += scores[static_cast<std::size_t>(t)];
        }
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int t = 0; t < kv_len; ++t) {
                acc += (scores[static_cast<std::size_t>(t)] / sum) *
                       static_cast<double>(
                           v_seq[static_cast<std::size_t>((t * kv_heads + g) * head_dim + d)]);
            }
            if (!gate_row.empty()) {
                const double gv =
                    static_cast<double>(gate_row[static_cast<std::size_t>(qh * head_dim + d)]);
                acc *= 1.0 / (1.0 + std::exp(-gv));
            }
            out[static_cast<std::size_t>(qh * head_dim + d)] = acc;
        }
    }
    return out;
}

struct GqaPageStrides {
    std::size_t k_bytes = 0;
    std::size_t v_bytes = 0;
    std::size_t aux_bytes = 16;
};

GqaPageStrides gqa_page_strides(kv::Format fmt, int kv_heads, int head_dim) {
    const std::size_t k_b = attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, kv_heads, head_dim);
    const std::size_t v_b = attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, kv_heads, head_dim);
    const std::size_t aux_b = attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, kv_heads, head_dim);
    return {k_b, v_b, std::max<std::size_t>(aux_b, 16u)};
}

bool test_gqa_paged_decode_and_prefill(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_slots = 4;
    constexpr int k_max_pages_per_slot = 8;
    constexpr int k_total_pages = 32;
    const std::array<int, k_slots> k_lens = {19, 37, 16, 48};
    const std::array<int, k_slots> k_drafts = {0, 2, 1, 0};

    attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));

    const bool is_seal = kv::is_sealed(fmt);
    const auto [k_page_bytes, v_page_bytes, aux_page_bytes] =
        gqa_page_strides(fmt, k_kv_heads, k_d);

    DeviceArray<uint8_t> d_k_cache(k_total_pages * k_page_bytes);
    DeviceArray<uint8_t> d_v_cache(k_total_pages * v_page_bytes);
    DeviceArray<uint8_t> d_aux_cache(k_total_pages * aux_page_bytes);

    const std::size_t sink_slot_bytes =
        static_cast<std::size_t>(k_kv_heads) * kv::k_seal_sink_tokens * k_d * sizeof(uint16_t);
    const std::size_t win_slot_bytes =
        static_cast<std::size_t>(k_kv_heads) * kv::k_seal_ring_tokens * k_d * sizeof(uint16_t);
    DeviceArray<uint8_t> d_k_sink(k_slots * sink_slot_bytes);
    DeviceArray<uint8_t> d_v_sink(k_slots * sink_slot_bytes);
    DeviceArray<uint8_t> d_k_win(k_slots * win_slot_bytes);
    DeviceArray<uint8_t> d_v_win(k_slots * win_slot_bytes);

    std::vector<int32_t> h_bt(k_slots * k_max_pages_per_slot, -1);
    int next_phys = k_total_pages - 1;
    std::vector<std::vector<float>> slot_k_all(k_slots);
    std::vector<std::vector<float>> slot_v_all(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        const int total_toks = k_lens[static_cast<std::size_t>(s)] + 1 +
                               k_drafts[static_cast<std::size_t>(s)];
        const int need_pages = math::ceil_div(total_toks, attn::k_kv_page_tokens);
        for (int p = 0; p < need_pages; ++p) {
            h_bt[static_cast<std::size_t>(s * k_max_pages_per_slot + p)] = next_phys--;
        }
        slot_k_all[static_cast<std::size_t>(s)] =
            randn_bf16(rng, static_cast<std::size_t>(total_toks * k_kv_heads * k_d), 0.35);
        slot_v_all[static_cast<std::size_t>(s)] =
            randn_bf16(rng, static_cast<std::size_t>(total_toks * k_kv_heads * k_d), 0.35);
    }
    DeviceArray<int32_t> d_bt(h_bt);

    for (int s = 0; s < k_slots; ++s) {
        const int pre_len = k_lens[static_cast<std::size_t>(s)];
        std::vector<float> k_pre(slot_k_all[static_cast<std::size_t>(s)].begin(),
                                 slot_k_all[static_cast<std::size_t>(s)].begin() +
                                     static_cast<std::ptrdiff_t>(pre_len * k_kv_heads * k_d));
        std::vector<float> v_pre(slot_v_all[static_cast<std::size_t>(s)].begin(),
                                 slot_v_all[static_cast<std::size_t>(s)].begin() +
                                     static_cast<std::ptrdiff_t>(pre_len * k_kv_heads * k_d));
        DeviceArray<uint16_t> d_kp(to_bf16(k_pre)), d_vp(to_bf16(v_pre));
        attn::GqaPackKvPaged pk{};
        pk.format = fmt;
        pk.k = d_kp.get();
        pk.v = d_vp.get();
        pk.tokens = pre_len;
        pk.pos0 = 0;
        pk.block_table = d_bt.get() + s * k_max_pages_per_slot;
        pk.max_pages = k_max_pages_per_slot;
        pk.k_cache = d_k_cache.get();
        pk.v_cache = d_v_cache.get();
        pk.aux_cache = d_aux_cache.get();
        pk.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
        pk.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
        pk.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
        pk.k_sink = d_k_sink.get() + static_cast<std::size_t>(s) * sink_slot_bytes;
        pk.v_sink = d_v_sink.get() + static_cast<std::size_t>(s) * sink_slot_bytes;
        pk.k_win = d_k_win.get() + static_cast<std::size_t>(s) * win_slot_bytes;
        pk.v_win = d_v_win.get() + static_cast<std::size_t>(s) * win_slot_bytes;
        pk.shape = shape;
        attn::gqa_pack_kv_paged(pk, ctx.stream.get());
    }

    int total_rows = 0;
    std::vector<SlotInput> h_slots(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        h_slots[static_cast<std::size_t>(s)].slot_id = s;
        h_slots[static_cast<std::size_t>(s)].seq_tokens = k_lens[static_cast<std::size_t>(s)];
        h_slots[static_cast<std::size_t>(s)].offset_rows = total_rows;
        h_slots[static_cast<std::size_t>(s)].draft_tokens = k_drafts[static_cast<std::size_t>(s)];
        total_rows += 1 + k_drafts[static_cast<std::size_t>(s)];
    }
    DeviceArray<SlotInput> d_slots(h_slots);

    std::vector<float> h_q = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_q_heads * k_d), 0.35);
    std::vector<float> h_gate = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_q_heads * k_d), 0.5);
    std::vector<float> h_k_new(static_cast<std::size_t>(total_rows * k_kv_heads * k_d));
    std::vector<float> h_v_new(static_cast<std::size_t>(total_rows * k_kv_heads * k_d));
    for (int s = 0; s < k_slots; ++s) {
        const int n = 1 + k_drafts[static_cast<std::size_t>(s)];
        const int off = h_slots[static_cast<std::size_t>(s)].offset_rows;
        const int pos0 = k_lens[static_cast<std::size_t>(s)];
        std::copy_n(slot_k_all[static_cast<std::size_t>(s)].data() + pos0 * k_kv_heads * k_d,
                    n * k_kv_heads * k_d, h_k_new.data() + off * k_kv_heads * k_d);
        std::copy_n(slot_v_all[static_cast<std::size_t>(s)].data() + pos0 * k_kv_heads * k_d,
                    n * k_kv_heads * k_d, h_v_new.data() + off * k_kv_heads * k_d);
    }

    DeviceArray<uint16_t> d_q(to_bf16(h_q)), d_gate(to_bf16(h_gate));
    DeviceArray<uint16_t> d_kn(to_bf16(h_k_new)), d_vn(to_bf16(h_v_new));
    DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(total_rows * 2 * k_kv_heads * k_d));
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(total_rows * k_q_heads * k_d));

    attn::GqaPackKvSlots pks{};
    pks.format = fmt;
    pks.k = d_kn.get();
    pks.v = d_vn.get();
    pks.slots_dev = d_slots.get();
    pks.bucket_slots = k_slots;
    pks.max_rows = total_rows;
    pks.block_tables = d_bt.get();
    pks.max_pages_per_slot = k_max_pages_per_slot;
    pks.k_cache = d_k_cache.get();
    pks.v_cache = d_v_cache.get();
    pks.aux_cache = d_aux_cache.get();
    pks.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
    pks.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
    pks.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
    pks.k_sink_base = d_k_sink.get();
    pks.v_sink_base = d_v_sink.get();
    pks.sink_slot_stride_bytes = static_cast<int64_t>(sink_slot_bytes);
    pks.k_win_base = d_k_win.get();
    pks.v_win_base = d_v_win.get();
    pks.win_slot_stride_bytes = static_cast<int64_t>(win_slot_bytes);
    pks.seal_kv_stash = is_seal ? d_stash.get() : nullptr;
    pks.shape = shape;
    attn::gqa_pack_kv_slots(pks, ctx.stream.get());

    const std::size_t sc_bytes = attn::gqa_decode_paged_scratch_bytes(total_rows, shape);
    DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(sc_bytes, 256u));

    attn::GqaDecodePaged dec{};
    dec.q = d_q.get();
    dec.gate = d_gate.get();
    dec.gate_head_stride = k_d;
    dec.gate_row_stride = k_q_heads * k_d;
    dec.format = fmt;
    dec.k_cache = d_k_cache.get();
    dec.v_cache = d_v_cache.get();
    dec.aux_cache = d_aux_cache.get();
    dec.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
    dec.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
    dec.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
    dec.k_sink_base = d_k_sink.get();
    dec.v_sink_base = d_v_sink.get();
    dec.sink_slot_stride_bytes = static_cast<int64_t>(sink_slot_bytes);
    dec.k_win_base = d_k_win.get();
    dec.v_win_base = d_v_win.get();
    dec.win_slot_stride_bytes = static_cast<int64_t>(win_slot_bytes);
    dec.seal_kv_stash = is_seal ? d_stash.get() : nullptr;
    dec.block_tables = d_bt.get();
    dec.max_pages_per_slot = k_max_pages_per_slot;
    dec.slots_dev = d_slots.get();
    dec.bucket_slots = k_slots;
    dec.max_rows = total_rows;
    dec.read_only_verify = is_seal;
    dec.scale = scale;
    dec.scratch = d_scratch.get();
    dec.scratch_bytes = sc_bytes;
    dec.out = d_out.get();
    dec.shape = shape;
    dec.sms = ctx.facts.sms;
    attn::gqa_decode_paged(dec, ctx.stream.get());
    ctx.sync();

    const auto got = bf16_download(d_out);
    std::vector<double> ref(static_cast<std::size_t>(total_rows * k_q_heads * k_d), 0.0);
    for (int s = 0; s < k_slots; ++s) {
        const int off = h_slots[static_cast<std::size_t>(s)].offset_rows;
        const int n = 1 + k_drafts[static_cast<std::size_t>(s)];
        for (int r = 0; r < n; ++r) {
            const int row = off + r;
            const int kv_len = k_lens[static_cast<std::size_t>(s)] + 1 + r;
            std::vector<float> qr(h_q.begin() + static_cast<std::ptrdiff_t>(row * k_q_heads * k_d),
                                  h_q.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_q_heads * k_d));
            std::vector<float> gr(
                h_gate.begin() + static_cast<std::ptrdiff_t>(row * k_q_heads * k_d),
                h_gate.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_q_heads * k_d));
            const auto row_ref = gqa_attention_oracle(
                qr, slot_k_all[static_cast<std::size_t>(s)], slot_v_all[static_cast<std::size_t>(s)],
                gr, k_q_heads, k_kv_heads, k_d, kv_len, scale);
            std::copy(row_ref.begin(), row_ref.end(),
                      ref.begin() + static_cast<std::ptrdiff_t>(row * k_q_heads * k_d));
        }
    }

    const double rel_tol =
        (fmt == kv::Format::bf16 || fmt == kv::Format::int8) ? 0.02 : (fmt == kv::Format::fp8 ? 0.05 : 0.15);
    const double abs_tol =
        (fmt == kv::Format::bf16 || fmt == kv::Format::int8) ? 0.01 : (fmt == kv::Format::fp8 ? 0.03 : 0.08);
    char label[64];
    std::snprintf(label, sizeof(label), "gqa_decode_paged[%s]", kv::name_of(fmt).data());
    bool ok = OracleCheck{label, rel_tol, abs_tol, 0.0}(got, ref);

    if (fmt == kv::Format::bf16 || fmt == kv::Format::int8 || fmt == kv::Format::fp8) {
        const int pre_toks = k_lens[0];
        std::vector<float> pq =
            randn_bf16(rng, static_cast<std::size_t>(pre_toks * k_q_heads * k_d), 0.35);
        DeviceArray<uint16_t> d_pq(to_bf16(pq));
        DeviceArray<uint16_t> d_pout(static_cast<std::size_t>(pre_toks * k_q_heads * k_d));
        const std::size_t psc = attn::gqa_prefill_scratch_bytes(fmt, pre_toks, shape);
        DeviceArray<uint8_t> d_psc(std::max<std::size_t>(psc, 256u));

        attn::GqaPrefill gp{};
        gp.q = d_pq.get();
        gp.format = fmt;
        gp.k_cache = d_k_cache.get();
        gp.v_cache = d_v_cache.get();
        gp.aux_cache = d_aux_cache.get();
        gp.tokens = pre_toks;
        gp.pos0 = 0;
        gp.kv_len = pre_toks;
        gp.scale = scale;
        gp.out = d_pout.get();
        gp.shape = shape;
        gp.scratch = d_psc.get();
        gp.scratch_bytes = psc;
        gp.block_table = d_bt.get();
        gp.max_pages = k_max_pages_per_slot;
        gp.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
        gp.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
        gp.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
        attn::gqa_prefill(gp, ctx.stream.get());
        ctx.sync();
        const auto got_pre = bf16_download(d_pout);
        std::vector<double> ref_pre(static_cast<std::size_t>(pre_toks * k_q_heads * k_d), 0.0);
        for (int t = 0; t < pre_toks; ++t) {
            std::vector<float> qr(pq.begin() + static_cast<std::ptrdiff_t>(t * k_q_heads * k_d),
                                  pq.begin() + static_cast<std::ptrdiff_t>((t + 1) * k_q_heads * k_d));
            const auto r = gqa_attention_oracle(qr, slot_k_all[0], slot_v_all[0], {}, k_q_heads,
                                                k_kv_heads, k_d, t + 1, scale);
            std::copy(r.begin(), r.end(), ref_pre.begin() + static_cast<std::ptrdiff_t>(t * k_q_heads * k_d));
        }
        char plabel[64];
        std::snprintf(plabel, sizeof(plabel), "gqa_prefill_paged[%s]", kv::name_of(fmt).data());
        ok &= OracleCheck{plabel, fmt == kv::Format::fp8 ? 0.05 : 0.02,
                          fmt == kv::Format::fp8 ? 0.03 : 0.01, 0.0}(got_pre, ref_pre);
    }

    if (is_seal) {
        DeviceArray<int32_t> d_acc(std::vector<int32_t>{1, 2, 2, 1});
        attn::GqaSealCommitSlots sc{};
        sc.layers = 1;
        sc.slots_dev = d_slots.get();
        sc.slot_accepted_dev = d_acc.get();
        sc.bucket_slots = k_slots;
        sc.seal_kv_stash[0] = d_stash.get();
        sc.k_sink_base[0] = d_k_sink.get();
        sc.v_sink_base[0] = d_v_sink.get();
        sc.sink_slot_stride_bytes = static_cast<int64_t>(sink_slot_bytes);
        sc.k_win_base[0] = d_k_win.get();
        sc.v_win_base[0] = d_v_win.get();
        sc.win_slot_stride_bytes = static_cast<int64_t>(win_slot_bytes);
        sc.shape = shape;
        attn::gqa_seal_commit_slots(sc, ctx.stream.get());

        attn::GqaSealStepSlots ss{};
        ss.format = fmt;
        ss.layers = 1;
        ss.slots_dev = d_slots.get();
        ss.slot_accepted_dev = d_acc.get();
        ss.bucket_slots = k_slots;
        ss.block_tables = d_bt.get();
        ss.max_pages_per_slot = k_max_pages_per_slot;
        ss.k_cache[0] = d_k_cache.get();
        ss.v_cache[0] = d_v_cache.get();
        ss.aux_cache[0] = d_aux_cache.get();
        ss.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
        ss.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
        ss.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
        ss.k_win_base[0] = d_k_win.get();
        ss.v_win_base[0] = d_v_win.get();
        ss.win_slot_stride_bytes = static_cast<int64_t>(win_slot_bytes);
        ss.shape = shape;
        attn::gqa_seal_step_slots(ss, ctx.stream.get());
        ctx.sync();
    }
    return ok;
}

bool test_gdn_slots_parity_and_deferred_commit(GpuContext& ctx, Rng& rng) {
    constexpr int k_slots = 4;
    constexpr int k_kh = 4;
    constexpr int k_vh = 8;
    constexpr int k_d = 128;
    constexpr int k_conv = 4;
    const gdn::Shape shape{k_kh, k_vh, k_d, k_conv, 1e-6f};
    const int k_ch = shape.qkv_dim();
    const std::array<int, k_slots> k_drafts = {0, 2, 1, 3};
    const std::array<int32_t, k_slots> k_acc = {1, 2, 2, 3};
    int total_rows = 0;
    std::vector<SlotInput> h_slots(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_slots[static_cast<std::size_t>(b)].slot_id = b;
        h_slots[static_cast<std::size_t>(b)].seq_tokens = 10 + b;
        h_slots[static_cast<std::size_t>(b)].offset_rows = total_rows;
        h_slots[static_cast<std::size_t>(b)].draft_tokens = k_drafts[static_cast<std::size_t>(b)];
        total_rows += 1 + k_drafts[static_cast<std::size_t>(b)];
    }

    const int64_t conv_stride = static_cast<int64_t>(shape.conv_state_elems());
    const int64_t rec_stride = static_cast<int64_t>(shape.recurrent_state_elems());

    const auto x_h = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_ch), 0.3);
    const auto cw_h = randn(rng, static_cast<std::size_t>(k_ch * k_conv), 0.25);
    const auto cstate0 = randn(rng, static_cast<std::size_t>(k_slots * conv_stride), 0.2);
    const auto rstate0 = randn(rng, static_cast<std::size_t>(k_slots * rec_stride), 0.15);
    const auto a_h = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_vh), 0.2);
    const auto b_h = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_vh), 0.2);
    const auto alog_h = randn(rng, static_cast<std::size_t>(k_vh), 0.1);
    const auto dt_h = randn(rng, static_cast<std::size_t>(k_vh), 0.1);
    const auto z_h = randn_bf16(rng, static_cast<std::size_t>(total_rows * k_vh * k_d), 0.3);
    const auto nw_h = randn(rng, static_cast<std::size_t>(k_d), 0.5);

    DeviceArray<uint16_t> d_x(to_bf16(x_h));
    DeviceArray<float> d_cw(cw_h), d_alog(alog_h), d_dt(dt_h), d_nw(nw_h);
    DeviceArray<uint16_t> d_a(to_bf16(a_h)), d_b(to_bf16(b_h)), d_z(to_bf16(z_h));
    DeviceArray<SlotInput> d_slots(h_slots);
    DeviceArray<int32_t> d_acc(std::vector<int32_t>(k_acc.begin(), k_acc.end()));

    DeviceArray<float> d_cstate_def(cstate0), d_rstate_def(rstate0);
    DeviceArray<uint16_t> d_qkv_def(static_cast<std::size_t>(total_rows * k_ch));
    DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(total_rows * k_ch));
    DeviceArray<uint16_t> d_out_def(static_cast<std::size_t>(total_rows * k_vh * k_d));
    DeviceArray<int32_t> d_cnt(static_cast<std::size_t>(k_slots * k_vh));

    gdn::conv1d_silu_deferred_slots(
        reinterpret_cast<const __nv_bfloat16*>(d_x.get()), k_ch, d_cw.get(), d_cstate_def.get(),
        conv_stride, reinterpret_cast<__nv_bfloat16*>(d_qkv_def.get()),
        reinterpret_cast<__nv_bfloat16*>(d_stash.get()), d_slots.get(), k_slots, k_ch, k_conv,
        ctx.stream.get());

    const int q_off = 0;
    const int k_off = k_kh * k_d;
    const int v_off = 2 * k_kh * k_d;
    const bool ran_def = gdn::recurrent_step_deferred_norm_gated_slots(
        shape, reinterpret_cast<const __nv_bfloat16*>(d_qkv_def.get()) + q_off,
        reinterpret_cast<const __nv_bfloat16*>(d_qkv_def.get()) + k_off,
        reinterpret_cast<const __nv_bfloat16*>(d_qkv_def.get()) + v_off, k_ch, k_ch, k_ch,
        reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_alog.get(), d_dt.get(), false,
        d_rstate_def.get(), rec_stride, reinterpret_cast<const __nv_bfloat16*>(d_z.get()),
        k_vh * k_d, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_def.get()), nullptr, nullptr,
        d_cnt.get(), d_slots.get(), k_slots, total_rows, ctx.stream.get(), k_vh);
    ctx.sync();
    SEPPIA_TEST_CHECK(!ran_def);

    const bool ro_ok = (d_cstate_def.download() == cstate0 && d_rstate_def.download() == rstate0);
    std::printf("%s gdn deferred_slots read-only state invariance\n", ro_ok ? "PASS" : "FAIL");

    gdn::CommitLayerDesc desc{};
    desc.qkv_conv = reinterpret_cast<const __nv_bfloat16*>(d_qkv_def.get());
    desc.conv_in = reinterpret_cast<const __nv_bfloat16*>(d_stash.get());
    desc.a = reinterpret_cast<const __nv_bfloat16*>(d_a.get());
    desc.b = reinterpret_cast<const __nv_bfloat16*>(d_b.get());
    desc.a_log = d_alog.get();
    desc.dt_bias = d_dt.get();
    desc.conv_state = d_cstate_def.get();
    desc.rec_state = d_rstate_def.get();
    desc.qkv_stride = k_ch;
    desc.ba_stride = k_vh;
    desc.a_is_neg_exp = false;
    desc.conv_slot_stride_elems = conv_stride;
    desc.rec_slot_stride_elems = rec_stride;
    DeviceArray<gdn::CommitLayerDesc> d_desc(std::vector<gdn::CommitLayerDesc>{desc});
    gdn::commit_all_layers_slots(shape, d_desc.get(), 1, d_slots.get(), d_acc.get(), k_slots,
                                 ctx.stream.get());

    DeviceArray<float> d_cstate_ref(cstate0), d_rstate_ref(rstate0);
    DeviceArray<uint16_t> d_qkv_ref(static_cast<std::size_t>(total_rows * k_ch));
    DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(total_rows * k_vh * k_d));
    for (int s = 0; s < k_slots; ++s) {
        const int row0 = h_slots[static_cast<std::size_t>(s)].offset_rows;
        const int keep = k_acc[static_cast<std::size_t>(s)];
        const int n_all = 1 + k_drafts[static_cast<std::size_t>(s)];
        DeviceArray<float> d_cs_tmp(std::vector<float>(
            cstate0.begin() + static_cast<std::ptrdiff_t>(s * conv_stride),
            cstate0.begin() + static_cast<std::ptrdiff_t>((s + 1) * conv_stride)));
        DeviceArray<float> d_rs_tmp(std::vector<float>(
            rstate0.begin() + static_cast<std::ptrdiff_t>(s * rec_stride),
            rstate0.begin() + static_cast<std::ptrdiff_t>((s + 1) * rec_stride)));
        gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()) +
                             static_cast<std::size_t>(row0 * k_ch),
                         d_cw.get(), d_cs_tmp.get(), d_cs_tmp.get(),
                         reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()) +
                             static_cast<std::size_t>(row0 * k_ch),
                         n_all, k_ch, k_conv, ctx.stream.get());
        gdn::recurrent_step_fused_norm_gated_q8(
            shape,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + q_off,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + k_off,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + v_off,
            k_ch, k_ch, k_ch,
            reinterpret_cast<const __nv_bfloat16*>(d_a.get()) + static_cast<std::size_t>(row0 * k_vh),
            reinterpret_cast<const __nv_bfloat16*>(d_b.get()) + static_cast<std::size_t>(row0 * k_vh),
            d_alog.get(), d_dt.get(), false, d_rs_tmp.get(), d_rs_tmp.get(),
            reinterpret_cast<const __nv_bfloat16*>(d_z.get()) +
                static_cast<std::size_t>(row0 * k_vh * k_d),
            k_vh * k_d, d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()) +
                static_cast<std::size_t>(row0 * k_vh * k_d),
            nullptr, nullptr, d_cnt.get(), n_all, ctx.stream.get(), nullptr, -1, -1, k_vh);

        gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()) +
                             static_cast<std::size_t>(row0 * k_ch),
                         d_cw.get(), d_cstate_ref.get() + s * conv_stride,
                         d_cstate_ref.get() + s * conv_stride,
                         reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()) +
                             static_cast<std::size_t>(row0 * k_ch),
                         keep, k_ch, k_conv, ctx.stream.get());
        gdn::recurrent_step_fused_norm_gated_q8(
            shape,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + q_off,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + k_off,
            reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get()) +
                static_cast<std::size_t>(row0 * k_ch) + v_off,
            k_ch, k_ch, k_ch,
            reinterpret_cast<const __nv_bfloat16*>(d_a.get()) + static_cast<std::size_t>(row0 * k_vh),
            reinterpret_cast<const __nv_bfloat16*>(d_b.get()) + static_cast<std::size_t>(row0 * k_vh),
            d_alog.get(), d_dt.get(), false, d_rstate_ref.get() + s * rec_stride,
            d_rstate_ref.get() + s * rec_stride,
            reinterpret_cast<const __nv_bfloat16*>(d_z.get()) +
                static_cast<std::size_t>(row0 * k_vh * k_d),
            k_vh * k_d, d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()) +
                static_cast<std::size_t>(row0 * k_vh * k_d),
            nullptr, nullptr, d_cnt.get(), keep, ctx.stream.get(), nullptr, -1, -1, k_vh);
    }
    ctx.sync();

    const bool c_match = (d_cstate_def.download() == d_cstate_ref.download());
    const auto r_def = d_rstate_def.download();
    const auto r_ref = d_rstate_ref.download();
    std::vector<double> r_ref_d(r_ref.begin(), r_ref.end());
    const bool r_match = OracleCheck{"gdn commit_all_layers_slots rec_state", 1e-4, 1e-4, 0.0}(
        r_def, r_ref_d);
    const auto out_def_f = bf16_download(d_out_def);
    const auto out_ref_f = bf16_download(d_out_ref);
    std::vector<double> out_ref_d(out_ref_f.begin(), out_ref_f.end());
    const bool out_match =
        OracleCheck{"gdn deferred_norm_gated_slots output", 2e-2, 2e-2, 0.0}(out_def_f, out_ref_d);
    std::printf("%s gdn commit_all_layers_slots conv_state bit-identity\n",
                c_match ? "PASS" : "FAIL");
    return ro_ok && c_match && r_match && out_match;
}

bool test_gqa_solo_paged_parity(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_pre_len = 397;
    constexpr int k_dec_m = 4;
    static_assert(kv::seal_boundary(k_pre_len + k_dec_m) > kv::seal_boundary(k_pre_len));
    constexpr int k_total = k_pre_len + k_dec_m;
    constexpr int k_max_pages = 32;
    constexpr int k_need_pages = (k_total + attn::k_kv_page_tokens - 1) / attn::k_kv_page_tokens;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    const bool is_seal = kv::is_sealed(fmt);

    const auto [k_page_bytes, v_page_bytes, aux_page_bytes] =
        gqa_page_strides(fmt, k_kv_heads, k_d);
    const std::size_t sink_bytes = attn::gqa_seal_sink_bytes(k_kv_heads, k_d);
    const std::size_t win_bytes = attn::gqa_seal_win_bytes(k_kv_heads, k_d);

    std::vector<int32_t> h_bt(k_max_pages, -1);
    for (int p = 0; p < k_need_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_max_pages - 1 - p;
    DeviceArray<int32_t> d_bt(h_bt);

    auto h_q_pre = randn_bf16(rng, static_cast<std::size_t>(k_pre_len * k_q_heads * k_d), 0.35);
    auto h_q_dec = randn_bf16(rng, static_cast<std::size_t>(k_dec_m * k_q_heads * k_d), 0.35);
    auto h_k_all = randn_bf16(rng, static_cast<std::size_t>(k_total * k_kv_heads * k_d), 0.35);
    auto h_v_all = randn_bf16(rng, static_cast<std::size_t>(k_total * k_kv_heads * k_d), 0.35);

    DeviceArray<uint16_t> d_q_pre(to_bf16(h_q_pre)), d_q_dec(to_bf16(h_q_dec));
    DeviceArray<uint16_t> d_k_all(to_bf16(h_k_all)), d_v_all(to_bf16(h_v_all));
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_pre_len});

    auto run_one = [&](const int32_t* bt, int max_p, bool paged_pack, std::vector<float>& out_pre,
                       std::vector<float>& out_dec) {
        DeviceArray<uint8_t> d_k(k_max_pages * k_page_bytes);
        DeviceArray<uint8_t> d_v(k_max_pages * v_page_bytes);
        DeviceArray<uint8_t> d_aux(k_max_pages * aux_page_bytes);
        DeviceArray<uint8_t> d_ks(sink_bytes), d_vs(sink_bytes), d_kw(win_bytes), d_vw(win_bytes);
        DeviceArray<uint16_t> d_pre_out(static_cast<std::size_t>(k_pre_len * k_q_heads * k_d));
        DeviceArray<uint16_t> d_dec_out(static_cast<std::size_t>(k_dec_m * k_q_heads * k_d));
        DeviceArray<uint8_t> d_dec_ws(std::max<std::size_t>(
            attn::gqa_decode_scratch_bytes(k_dec_m, shape), 256u));

        attn::GqaPackKv pk{};
        pk.format = fmt;
        pk.k = d_k_all.get();
        pk.v = d_v_all.get();
        pk.tokens = k_pre_len;
        pk.pos0 = 0;
        pk.k_cache = d_k.get();
        pk.v_cache = d_v.get();
        pk.aux_cache = d_aux.get();
        pk.k_sink = d_ks.get();
        pk.v_sink = d_vs.get();
        pk.k_win = d_kw.get();
        pk.v_win = d_vw.get();
        pk.block_table = bt;
        pk.max_pages = max_p;
        pk.shape = shape;
        if (paged_pack) {
            attn::gqa_pack_kv_paged(
                {.format = fmt, .k = pk.k, .v = pk.v, .tokens = k_pre_len, .pos0 = 0,
                 .block_table = bt, .max_pages = max_p, .k_cache = pk.k_cache,
                 .v_cache = pk.v_cache, .aux_cache = pk.aux_cache,
                 .k_page_stride_bytes = static_cast<int64_t>(k_page_bytes),
                 .v_page_stride_bytes = static_cast<int64_t>(v_page_bytes),
                 .aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes),
                 .k_sink = pk.k_sink, .v_sink = pk.v_sink, .k_win = pk.k_win, .v_win = pk.v_win,
                 .shape = shape},
                ctx.stream.get());
        } else {
            attn::gqa_pack_kv(pk, ctx.stream.get());
        }

        attn::GqaPrefill pre{};
        pre.q = d_q_pre.get();
        pre.format = fmt;
        pre.k_cache = d_k.get();
        pre.v_cache = d_v.get();
        pre.aux_cache = d_aux.get();
        pre.k_sink = d_ks.get();
        pre.v_sink = d_vs.get();
        pre.k_win = d_kw.get();
        pre.v_win = d_vw.get();
        pre.tokens = k_pre_len;
        pre.pos0 = 0;
        pre.kv_len = k_pre_len;
        pre.scale = scale;
        pre.out = d_pre_out.get();
        pre.shape = shape;
        pre.block_table = bt;
        pre.max_pages = max_p;
        attn::gqa_prefill(pre, ctx.stream.get());

        attn::GqaPackKv pk_dec = pk;
        pk_dec.k = d_k_all.get() + static_cast<std::size_t>(k_pre_len * k_kv_heads * k_d);
        pk_dec.v = d_v_all.get() + static_cast<std::size_t>(k_pre_len * k_kv_heads * k_d);
        pk_dec.tokens = k_dec_m;
        pk_dec.pos0 = 0;
        pk_dec.pos_dev = d_pos.get();
        attn::gqa_pack_kv(pk_dec, ctx.stream.get());

        if (is_seal) {
            attn::GqaSealStep st{};
            st.format = fmt;
            st.pos = d_pos.get();
            st.m = k_dec_m;
            st.layers = 1;
            st.k_cache[0] = d_k.get();
            st.v_cache[0] = d_v.get();
            st.aux_cache[0] = d_aux.get();
            st.k_win[0] = d_kw.get();
            st.v_win[0] = d_vw.get();
            st.block_table = bt;
            st.max_pages = max_p;
            st.shape = shape;
            attn::gqa_seal_step(st, ctx.stream.get());
        }

        attn::GqaDecode dec{};
        dec.q = d_q_dec.get();
        dec.m = k_dec_m;
        dec.format = fmt;
        dec.k_cache = d_k.get();
        dec.v_cache = d_v.get();
        dec.aux_cache = d_aux.get();
        dec.k_sink = d_ks.get();
        dec.v_sink = d_vs.get();
        dec.k_win = d_kw.get();
        dec.v_win = d_vw.get();
        dec.pos_dev = d_pos.get();
        dec.max_ctx_tokens = k_max_pages * attn::k_kv_page_tokens;
        dec.scale = scale;
        dec.scratch = d_dec_ws.get();
        dec.scratch_bytes = d_dec_ws.bytes();
        dec.out = d_dec_out.get();
        dec.block_table = bt;
        dec.max_pages = max_p;
        dec.shape = shape;
        attn::gqa_decode(dec, ctx.stream.get());
        ctx.sync();

        out_pre = bf16_download(d_pre_out);
        out_dec = bf16_download(d_dec_out);
    };

    std::vector<float> ref_pre, ref_dec, paged_pre, paged_dec, api_pre, api_dec;
    run_one(nullptr, 0, false, ref_pre, ref_dec);
    run_one(d_bt.get(), k_max_pages, false, paged_pre, paged_dec);
    run_one(d_bt.get(), k_max_pages, true, api_pre, api_dec);

    const std::vector<double> ref_pre_d(ref_pre.begin(), ref_pre.end());
    const std::vector<double> ref_dec_d(ref_dec.begin(), ref_dec.end());
    bool ok = true;
    ok &= OracleCheck{"gqa_solo_paged_prefill", 0.0, 0.0, 0.0}(paged_pre, ref_pre_d);
    ok &= OracleCheck{"gqa_solo_paged_decode", 0.0, 0.0, 0.0}(paged_dec, ref_dec_d);
    ok &= OracleCheck{"gqa_solo_paged_pack_prefill", 0.0, 0.0, 0.0}(api_pre, ref_pre_d);
    ok &= OracleCheck{"gqa_solo_paged_pack_decode", 0.0, 0.0, 0.0}(api_dec, ref_dec_d);
    return ok;
}

bool test_qsa_index_select_paged_tc_parity(GpuContext& ctx, Rng& rng) {
    constexpr int k_q_heads = 4;
    constexpr int k_hd = 128;
    constexpr int k_ratio = 4;
    constexpr int k_pages = 32;
    constexpr int k_seq = k_pages * attn::k_kv_page_tokens;
    constexpr int k_blocks = k_seq / k_ratio;
    constexpr int k_budget = 64;
    constexpr int k_top = k_budget / k_ratio;

    std::vector<int32_t> bt(k_pages);
    for (int p = 0; p < k_pages; ++p) bt[static_cast<std::size_t>(p)] = k_pages - 1 - p;
    DeviceArray<int32_t> d_bt(bt);

    const auto k_raw_h = randn_bf16(rng, static_cast<std::size_t>(k_seq * k_hd), 0.35);
    const auto k_nw_h = randn(rng, k_hd, 0.5);
    DeviceArray<uint16_t> d_kraw(to_bf16(k_raw_h));
    DeviceArray<float> d_knw(k_nw_h);
    DeviceArray<float> d_tail_ref(static_cast<std::size_t>(k_ratio * k_hd));
    DeviceArray<float> d_tail_pg(static_cast<std::size_t>(k_ratio * k_hd));
    DeviceArray<uint8_t> d_pool_ref(static_cast<std::size_t>(k_blocks * k_hd));
    DeviceArray<uint8_t> d_pool_pg(static_cast<std::size_t>(k_blocks * k_hd));
    d_tail_ref.zero();
    d_tail_pg.zero();
    d_pool_ref.zero();
    d_pool_pg.zero();

    attn::QsaIndexAppend app_ref{};
    app_ref.k_raw = d_kraw.get();
    app_ref.k_norm_weight = d_knw.get();
    app_ref.norm_eps = 1e-6f;
    app_ref.rotary_dim = 64;
    app_ref.rope_theta = 10000000.0f;
    app_ref.head_dim = k_hd;
    app_ref.compress_ratio = k_ratio;
    app_ref.tokens = k_seq;
    app_ref.pos0 = 0;
    app_ref.k_raw_tail = d_tail_ref.get();
    app_ref.k_pool_fp8 = d_pool_ref.get();
    attn::qsa_index_append(app_ref, ctx.stream.get());

    attn::QsaIndexAppendPaged app_pg{};
    app_pg.k_raw = d_kraw.get();
    app_pg.k_norm_weight = d_knw.get();
    app_pg.norm_eps = 1e-6f;
    app_pg.rotary_dim = 64;
    app_pg.rope_theta = 10000000.0f;
    app_pg.head_dim = k_hd;
    app_pg.compress_ratio = k_ratio;
    app_pg.tokens = k_seq;
    app_pg.pos0 = 0;
    app_pg.block_table = d_bt.get();
    app_pg.max_pages = k_pages;
    app_pg.k_raw_tail = d_tail_pg.get();
    app_pg.k_pool_fp8 = d_pool_pg.get();
    attn::qsa_index_append_paged(app_pg, ctx.stream.get());

    bool ok = true;
    for (int m : {1, 8, 64}) {
        const auto q_h = randn_bf16(rng, static_cast<std::size_t>(m * k_q_heads * k_hd), 0.35);
        DeviceArray<uint16_t> d_q(to_bf16(q_h));
        const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m, k_blocks);
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(ws_b, 256));
        DeviceArray<int32_t> d_sel_ref(static_cast<std::size_t>(m * k_top));
        DeviceArray<int32_t> d_sel_pg(static_cast<std::size_t>(m * k_top));

        auto run_sel = [&](const uint8_t* pool, const int32_t* bt_ptr, int max_p, int32_t* out) {
            attn::QsaIndexSelect sel{};
            sel.q_idx = d_q.get();
            sel.k_pool_fp8 = pool;
            sel.m = m;
            sel.q_heads = k_q_heads;
            sel.head_dim = k_hd;
            sel.compress_ratio = k_ratio;
            sel.budget_tokens = k_budget;
            sel.pos0 = k_seq - m;
            sel.max_blocks = k_blocks;
            sel.scratch = d_ws.get();
            sel.scratch_bytes = d_ws.bytes();
            sel.selected_blocks = out;
            sel.sort_output = true;
            sel.block_table = bt_ptr;
            sel.max_pages = max_p;
            attn::qsa_index_select(sel, ctx.stream.get());
        };
        run_sel(d_pool_ref.get(), nullptr, 0, d_sel_ref.get());
        run_sel(d_pool_pg.get(), d_bt.get(), k_pages, d_sel_pg.get());
        ctx.sync();
        const bool match = (d_sel_ref.download() == d_sel_pg.download());
        std::printf("%s qsa_index_select paged TC parity (m=%d)\n", match ? "PASS" : "FAIL", m);
        ok &= match;
    }
    return ok;
}

bool test_inkling2_decode_paged_smem_alignment(GpuContext& ctx, Rng& rng) {
    constexpr int k_q_heads = 24;
    constexpr int k_kv_heads = 8;
    constexpr int k_head_dim = 128;
    constexpr int k_kv_dim = k_kv_heads * k_head_dim;
    constexpr int k_rel_dim = 16;
    constexpr int k_rel_extent = 1024;
    constexpr int k_window = 1024;
    constexpr int k_proj_sliding = 8600;
    constexpr int k_proj_full = 8664;
    constexpr int k_page_tokens = 16;
    constexpr int k_pages_per_slot = 4;
    constexpr int k_slots = 2;
    constexpr int k_seq_len = 24;

    const auto rand_f32 = [&](std::size_t n, float scale) {
        std::vector<float> out(n);
        for (float& v : out) v = rng.uniform(-scale, scale);
        return out;
    };

    const DeviceArray<float> d_q_scale(rand_f32(static_cast<std::size_t>(k_q_heads) * k_head_dim, 0.5f));
    const DeviceArray<float> d_r_scale(rand_f32(static_cast<std::size_t>(k_q_heads) * k_rel_dim, 0.5f));
    const DeviceArray<float> d_rel_proj(rand_f32(static_cast<std::size_t>(k_rel_extent) * k_rel_dim, 0.1f));
    const DeviceArray<float> d_k_conv(rand_f32(static_cast<std::size_t>(4) * k_kv_dim, 0.25f));
    const DeviceArray<float> d_v_conv(rand_f32(static_cast<std::size_t>(4) * k_kv_dim, 0.25f));

    std::vector<SlotInput> h_slots(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_slots[static_cast<std::size_t>(b)].slot_id = b;
        h_slots[static_cast<std::size_t>(b)].seq_tokens = k_seq_len;
        h_slots[static_cast<std::size_t>(b)].offset_rows = b;
        h_slots[static_cast<std::size_t>(b)].draft_tokens = 0;
    }
    const DeviceArray<SlotInput> d_slots(h_slots);

    std::vector<int32_t> h_bt(static_cast<std::size_t>(k_slots) * k_pages_per_slot, 0);
    for (int b = 0; b < k_slots; ++b) {
        for (int p = 0; p < k_pages_per_slot; ++p) {
            h_bt[static_cast<std::size_t>(b) * k_pages_per_slot + static_cast<std::size_t>(p)] =
                b * k_pages_per_slot + p;
        }
    }
    const DeviceArray<int32_t> d_bt(h_bt);

    const auto check_finite = [](const std::vector<uint16_t>& out_bf16) {
        for (uint16_t bits : out_bf16) {
            if (!std::isfinite(bf16_to_f32(bits))) return false;
        }
        return true;
    };

    bool ok = true;
    gpu::Paths paths{};
    paths.pdl = gpu::PdlMode::off;

    {
        constexpr int k_rings = 2;
        const std::vector<float> h_proj =
            rand_f32(static_cast<std::size_t>(k_slots) * k_proj_sliding, 0.5f);
        const std::vector<float> h_ck =
            rand_f32(static_cast<std::size_t>(k_slots) * 3 * k_kv_dim, 0.2f);
        const std::vector<float> h_cv =
            rand_f32(static_cast<std::size_t>(k_slots) * 3 * k_kv_dim, 0.2f);
        const std::size_t ring_elems = static_cast<std::size_t>(k_window) * k_kv_dim;
        const std::size_t ring_slot_elems = static_cast<std::size_t>(k_rings) * ring_elems;
        const std::size_t kpos_slot_elems = static_cast<std::size_t>(k_rings) * k_window;
        std::vector<uint16_t> h_k_ring(static_cast<std::size_t>(k_slots) * ring_slot_elems, 0);
        std::vector<uint16_t> h_v_ring(static_cast<std::size_t>(k_slots) * ring_slot_elems, 0);
        std::vector<int64_t> h_kpos(static_cast<std::size_t>(k_slots) * kpos_slot_elems, -1);
        for (int b = 0; b < k_slots; ++b) {
            for (int t = 0; t < k_seq_len; ++t) {
                h_kpos[static_cast<std::size_t>(b) * kpos_slot_elems + static_cast<std::size_t>(t)] =
                    t;
                for (int d = 0; d < k_kv_dim; ++d) {
                    const std::size_t off = static_cast<std::size_t>(b) * ring_slot_elems +
                                            static_cast<std::size_t>(t) * k_kv_dim +
                                            static_cast<std::size_t>(d);
                    h_k_ring[off] = f32_to_bf16(rng.uniform(-0.3f, 0.3f));
                    h_v_ring[off] = f32_to_bf16(rng.uniform(-0.3f, 0.3f));
                }
            }
        }
        h_kpos[static_cast<std::size_t>(k_window) + static_cast<std::size_t>(k_seq_len)] = 77777;
        const DeviceArray<float> d_proj(h_proj);
        DeviceArray<float> d_ck(h_ck), d_cv(h_cv);
        DeviceArray<uint16_t> d_kr(h_k_ring), d_vr(h_v_ring);
        DeviceArray<int64_t> d_kpos(h_kpos);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_slots) * k_q_heads * k_head_dim);

        attn::DecodePaged dp{};
        dp.proj = d_proj.get();
        dp.slots_dev = d_slots.get();
        dp.bucket_slots = k_slots;
        dp.max_rows = k_slots;
        dp.q_scale = d_q_scale.get();
        dp.r_scale = d_r_scale.get();
        dp.rel_proj = d_rel_proj.get();
        dp.k_conv = d_k_conv.get();
        dp.v_conv = d_v_conv.get();
        dp.conv_k_state_base = d_ck.get();
        dp.conv_v_state_base = d_cv.get();
        dp.conv_slot_stride_elems = 3 * k_kv_dim;
        dp.k_cache = d_kr.get();
        dp.v_cache = d_vr.get();
        dp.ring_slot_stride_bytes = static_cast<int64_t>(ring_slot_elems * sizeof(uint16_t));
        dp.kpos_base = d_kpos.get();
        dp.format = kv::Format::bf16;
        dp.window = k_window;
        dp.log_scaling = false;
        dp.out = d_out.get();
        attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());
        ctx.sync();
        const auto got_kpos = d_kpos.download();
        const bool kpos_ok =
            got_kpos[static_cast<std::size_t>(k_seq_len)] == k_seq_len &&
            got_kpos[kpos_slot_elems + static_cast<std::size_t>(k_seq_len)] == k_seq_len &&
            got_kpos[static_cast<std::size_t>(k_window) + static_cast<std::size_t>(k_seq_len)] ==
                77777;
        const bool pass = check_finite(d_out.download()) && kpos_ok;
        std::printf("%s inkling2 decode_paged sliding bf16 (k_gqa=3 smem + multi-ring kpos)\n",
                    pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    for (kv::Format fmt :
         {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4}) {
        const std::vector<float> h_proj =
            rand_f32(static_cast<std::size_t>(k_slots) * k_proj_full, 0.5f);
        const std::vector<float> h_ck =
            rand_f32(static_cast<std::size_t>(k_slots) * 3 * k_kv_dim, 0.2f);
        const std::vector<float> h_cv =
            rand_f32(static_cast<std::size_t>(k_slots) * 3 * k_kv_dim, 0.2f);
        const int total_pages = k_slots * k_pages_per_slot;
        const std::size_t k_page_b = kv::k_bytes(fmt, k_page_tokens);
        const std::size_t v_page_b = kv::v_bytes(fmt, k_page_tokens);
        const std::size_t aux_page_b = kv::aux_bytes(fmt, k_page_tokens);
        DeviceArray<uint8_t> d_k(static_cast<std::size_t>(total_pages) * k_page_b);
        DeviceArray<uint8_t> d_v(static_cast<std::size_t>(total_pages) * v_page_b);
        DeviceArray<uint8_t> d_aux(std::max<std::size_t>(
            static_cast<std::size_t>(total_pages) * aux_page_b, 256));
        d_k.zero();
        d_v.zero();
        d_aux.zero();

        const bool is_sealed = kv::is_sealed(fmt);
        const std::size_t sink_slot_elems =
            static_cast<std::size_t>(k_kv_heads) * kv::k_seal_sink_tokens * k_head_dim;
        const std::size_t win_slot_elems =
            static_cast<std::size_t>(k_kv_heads) * kv::k_seal_ring_tokens * k_head_dim;
        DeviceArray<uint16_t> d_ksink(
            is_sealed ? static_cast<std::size_t>(k_slots) * sink_slot_elems : 1);
        DeviceArray<uint16_t> d_vsink(
            is_sealed ? static_cast<std::size_t>(k_slots) * sink_slot_elems : 1);
        DeviceArray<uint16_t> d_kwin(
            is_sealed ? static_cast<std::size_t>(k_slots) * win_slot_elems : 1);
        DeviceArray<uint16_t> d_vwin(
            is_sealed ? static_cast<std::size_t>(k_slots) * win_slot_elems : 1);
        d_ksink.zero();
        d_vsink.zero();
        d_kwin.zero();
        d_vwin.zero();

        const DeviceArray<float> d_proj(h_proj);
        DeviceArray<float> d_ck(h_ck), d_cv(h_cv);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_slots) * k_q_heads * k_head_dim);

        attn::DecodePaged dp{};
        dp.proj = d_proj.get();
        dp.slots_dev = d_slots.get();
        dp.bucket_slots = k_slots;
        dp.max_rows = k_slots;
        dp.q_scale = d_q_scale.get();
        dp.r_scale = d_r_scale.get();
        dp.rel_proj = d_rel_proj.get();
        dp.k_conv = d_k_conv.get();
        dp.v_conv = d_v_conv.get();
        dp.conv_k_state_base = d_ck.get();
        dp.conv_v_state_base = d_cv.get();
        dp.conv_slot_stride_elems = 3 * k_kv_dim;
        dp.k_cache = d_k.get();
        dp.v_cache = d_v.get();
        dp.aux_cache = aux_page_b > 0 ? d_aux.get() : nullptr;
        dp.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
        dp.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
        dp.aux_page_stride_bytes = static_cast<int64_t>(aux_page_b);
        dp.k_sink_base = is_sealed ? d_ksink.get() : nullptr;
        dp.v_sink_base = is_sealed ? d_vsink.get() : nullptr;
        dp.sink_slot_stride_bytes =
            is_sealed ? static_cast<int64_t>(sink_slot_elems * sizeof(uint16_t)) : 0;
        dp.k_win_base = is_sealed ? d_kwin.get() : nullptr;
        dp.v_win_base = is_sealed ? d_vwin.get() : nullptr;
        dp.win_slot_stride_bytes =
            is_sealed ? static_cast<int64_t>(win_slot_elems * sizeof(uint16_t)) : 0;
        dp.block_tables = d_bt.get();
        dp.max_pages_per_slot = k_pages_per_slot;
        dp.format = fmt;
        dp.window = 0;
        dp.log_scaling = true;
        dp.out = d_out.get();
        attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());
        ctx.sync();
        const bool pass = check_finite(d_out.download());
        std::printf("%s inkling2 decode_paged full %s (k_gqa=3 smem alignment)\n",
                    pass ? "PASS" : "FAIL", kv::name_of(fmt).data());
        ok &= pass;
    }

    return ok;
}

bool test_inkling2_decode_paged_multirow_and_lb_parity(GpuContext& ctx, Rng& rng) {
    constexpr int k_q_heads = 24;
    constexpr int k_kv_heads = 8;
    constexpr int k_head_dim = 128;
    constexpr int k_kv_dim = k_kv_heads * k_head_dim;
    constexpr int k_rel_dim = attn::k_rel_dim;
    constexpr int k_rel_extent = attn::k_rel_extent;
    constexpr int k_page_tokens = 16;
    constexpr int k_pre_len = 40;
    constexpr int k_rows_per_slot = 5;
    constexpr int k_slots = 2;
    constexpr int k_max_rows = k_slots * k_rows_per_slot;
    constexpr int k_pages_per_slot = 6;
    constexpr int k_total_pages = k_slots * k_pages_per_slot;

    const gpu::Paths paths = ctx.paths;
    const auto h_q_scale = randn(rng, static_cast<std::size_t>(k_q_heads * k_head_dim), 0.25);
    const auto h_r_scale = randn(rng, static_cast<std::size_t>(k_q_heads * k_rel_dim), 0.25);
    const auto h_rel_proj = randn(rng, static_cast<std::size_t>(k_rel_dim * k_rel_extent), 0.15);
    const auto h_k_conv_full = randn(rng, static_cast<std::size_t>(4 * k_kv_dim), 0.2);
    const auto h_v_conv_full = randn(rng, static_cast<std::size_t>(4 * k_kv_dim), 0.2);
    const auto h_ck_init = randn(rng, static_cast<std::size_t>(3 * k_kv_dim), 0.25);
    const auto h_cv_init = randn(rng, static_cast<std::size_t>(3 * k_kv_dim), 0.25);
    const auto h_k_pre = randn_bf16(rng, static_cast<std::size_t>(k_pre_len * k_kv_dim), 0.35);
    const auto h_v_pre = randn_bf16(rng, static_cast<std::size_t>(k_pre_len * k_kv_dim), 0.35);
    const auto h_proj_r1 = randn(
        rng, static_cast<std::size_t>(k_rows_per_slot * attn::k_proj_cols_full), 0.25);
    const auto h_proj_r2 = randn(
        rng, static_cast<std::size_t>(k_rows_per_slot * attn::k_proj_cols_full), 0.25);

    const DeviceArray<float> d_q_scale(h_q_scale), d_r_scale(h_r_scale), d_rel_proj(h_rel_proj);
    const DeviceArray<float> d_kc_full(h_k_conv_full), d_vc_full(h_v_conv_full);
    const DeviceArray<uint16_t> d_k_pre(to_bf16(h_k_pre)), d_v_pre(to_bf16(h_v_pre));

    std::vector<int32_t> h_bt(static_cast<std::size_t>(k_total_pages));
    for (int s = 0; s < k_slots; ++s) {
        for (int p = 0; p < k_pages_per_slot; ++p) {
            h_bt[static_cast<std::size_t>(s * k_pages_per_slot + p)] =
                k_total_pages - 1 - (s * k_pages_per_slot + p);
        }
    }
    const DeviceArray<int32_t> d_bt(h_bt);

    std::vector<float> h_proj_b_r1(
        static_cast<std::size_t>(k_max_rows * attn::k_proj_cols_full), 0.0f);
    std::vector<float> h_proj_b_r2(
        static_cast<std::size_t>(k_max_rows * attn::k_proj_cols_full), 0.0f);
    for (int s = 0; s < k_slots; ++s) {
        std::copy(h_proj_r1.begin(), h_proj_r1.end(),
                  h_proj_b_r1.begin() +
                      static_cast<std::ptrdiff_t>(s * k_rows_per_slot * attn::k_proj_cols_full));
        std::copy(h_proj_r2.begin(), h_proj_r2.end(),
                  h_proj_b_r2.begin() +
                      static_cast<std::ptrdiff_t>(s * k_rows_per_slot * attn::k_proj_cols_full));
    }
    const DeviceArray<float> d_proj_r1_solo(h_proj_r1), d_proj_r2_solo(h_proj_r2);
    const DeviceArray<float> d_proj_r1_batch(h_proj_b_r1), d_proj_r2_batch(h_proj_b_r2);

    const std::array<int32_t, k_slots> h_acc = {5, 5};
    const DeviceArray<int32_t> d_acc(std::vector<int32_t>(h_acc.begin(), h_acc.end()));

    std::vector<kernels::SlotInput> h_slots_r1(k_slots), h_slots_r2(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        h_slots_r1[static_cast<std::size_t>(s)] = kernels::SlotInput{
            .slot_id = s, .token_id = 1, .seq_tokens = k_pre_len,
            .new_page_id = -1, .new_logical_page = -1,
            .draft_tokens = k_rows_per_slot - 1, .offset_rows = s * k_rows_per_slot};
        h_slots_r2[static_cast<std::size_t>(s)] = kernels::SlotInput{
            .slot_id = s, .token_id = 1, .seq_tokens = k_pre_len + k_rows_per_slot,
            .new_page_id = -1, .new_logical_page = -1,
            .draft_tokens = k_rows_per_slot - 1, .offset_rows = s * k_rows_per_slot};
    }
    const DeviceArray<kernels::SlotInput> d_slots_r1(h_slots_r1), d_slots_r2(h_slots_r2);

    bool ok = true;
    const std::array<kv::Format, 4> fmts = {
        kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::k8v4};
    for (kv::Format fmt : fmts) {
        const std::size_t k_page_b = kv::k_bytes(fmt, k_page_tokens);
        const std::size_t v_page_b = kv::v_bytes(fmt, k_page_tokens);
        const int cap_toks = k_pages_per_slot * k_page_tokens;

        DeviceArray<uint8_t> d_k_solo(kv::k_bytes(fmt, cap_toks));
        DeviceArray<uint8_t> d_v_solo(kv::v_bytes(fmt, cap_toks));
        d_k_solo.zero();
        d_v_solo.zero();
        attn::PackKv pk{};
        pk.format = fmt;
        pk.k = d_k_pre.get();
        pk.v = d_v_pre.get();
        pk.tokens = k_pre_len;
        pk.pos0 = 0;
        pk.k_cache = d_k_solo.get();
        pk.v_cache = d_v_solo.get();
        attn::pack_kv(pk, ctx.stream.get());

        DeviceArray<float> d_ck_solo(h_ck_init), d_cv_solo(h_cv_init);
        const auto wb = attn::workspace_bytes(ctx.facts, paths, k_rows_per_slot, cap_toks, fmt);
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> d_ctrs(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
        d_ctrs.zero();
        DeviceArray<uint16_t> d_out_solo_r1(k_rows_per_slot * k_q_heads * k_head_dim);
        DeviceArray<uint16_t> d_out_solo_r2(k_rows_per_slot * k_q_heads * k_head_dim);

        auto run_solo_ref = [&](const float* proj_dev, int pos, uint16_t* out_dev) {
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos});
            attn::Decode dec{};
            dec.proj = proj_dev;
            dec.m = k_rows_per_slot;
            dec.q_scale = d_q_scale.get();
            dec.r_scale = d_r_scale.get();
            dec.rel_proj = d_rel_proj.get();
            dec.k_conv = d_kc_full.get();
            dec.v_conv = d_vc_full.get();
            dec.conv_k_state = d_ck_solo.get();
            dec.conv_v_state = d_cv_solo.get();
            dec.k_cache = d_k_solo.get();
            dec.v_cache = d_v_solo.get();
            dec.format = fmt;
            dec.cache_rows = cap_toks;
            dec.pos = d_pos.get();
            dec.window = 0;
            dec.log_scaling = true;
            dec.workspace = attn::Workspace{d_ws.get(), d_ws.bytes(), d_ctrs.get(), d_ctrs.bytes()};
            dec.out = out_dev;
            attn::decode(dec, ctx.facts, paths, ctx.stream.get());
            ctx.sync();
        };
        run_solo_ref(d_proj_r1_solo.get(), k_pre_len, d_out_solo_r1.get());
        run_solo_ref(d_proj_r2_solo.get(), k_pre_len + k_rows_per_slot, d_out_solo_r2.get());

        DeviceArray<uint8_t> d_k_pg(static_cast<std::size_t>(k_total_pages) * k_page_b);
        DeviceArray<uint8_t> d_v_pg(static_cast<std::size_t>(k_total_pages) * v_page_b);
        d_k_pg.zero();
        d_v_pg.zero();
        for (int s = 0; s < k_slots; ++s) {
            attn::PackKvPaged pkp{};
            pkp.format = fmt;
            pkp.k = d_k_pre.get();
            pkp.v = d_v_pre.get();
            pkp.tokens = k_pre_len;
            pkp.pos0 = 0;
            pkp.block_table = d_bt.get() + s * k_pages_per_slot;
            pkp.max_pages = k_pages_per_slot;
            pkp.k_cache = d_k_pg.get();
            pkp.v_cache = d_v_pg.get();
            pkp.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
            pkp.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
            attn::pack_kv_paged(pkp, ctx.stream.get());
        }

        std::vector<float> h_ck_slots(static_cast<std::size_t>(k_slots * 3 * k_kv_dim));
        std::vector<float> h_cv_slots(static_cast<std::size_t>(k_slots * 3 * k_kv_dim));
        for (int s = 0; s < k_slots; ++s) {
            std::copy(h_ck_init.begin(), h_ck_init.end(),
                      h_ck_slots.begin() + static_cast<std::ptrdiff_t>(s * 3 * k_kv_dim));
            std::copy(h_cv_init.begin(), h_cv_init.end(),
                      h_cv_slots.begin() + static_cast<std::ptrdiff_t>(s * 3 * k_kv_dim));
        }
        DeviceArray<float> d_ck_pg(h_ck_slots), d_cv_pg(h_cv_slots);
        DeviceArray<uint16_t> d_kv_stash(static_cast<std::size_t>(k_max_rows) * 2 * k_kv_dim);
        DeviceArray<float> d_ck_stash(static_cast<std::size_t>(k_max_rows) * k_kv_dim);
        DeviceArray<float> d_cv_stash(static_cast<std::size_t>(k_max_rows) * k_kv_dim);
        DeviceArray<uint16_t> d_out_pg_r1(static_cast<std::size_t>(k_max_rows) * k_q_heads * k_head_dim);
        DeviceArray<uint16_t> d_out_pg_r2(static_cast<std::size_t>(k_max_rows) * k_q_heads * k_head_dim);

        auto run_paged_round = [&](const float* proj_dev, const kernels::SlotInput* slots_dev,
                                   uint16_t* out_dev) {
            attn::DecodePaged dp{};
            dp.proj = proj_dev;
            dp.slots_dev = slots_dev;
            dp.bucket_slots = k_slots;
            dp.max_rows = k_max_rows;
            dp.q_scale = d_q_scale.get();
            dp.r_scale = d_r_scale.get();
            dp.rel_proj = d_rel_proj.get();
            dp.k_conv = d_kc_full.get();
            dp.v_conv = d_vc_full.get();
            dp.conv_k_state_base = d_ck_pg.get();
            dp.conv_v_state_base = d_cv_pg.get();
            dp.conv_slot_stride_elems = 3 * k_kv_dim;
            dp.k_cache = d_k_pg.get();
            dp.v_cache = d_v_pg.get();
            dp.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
            dp.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
            dp.kv_stash = d_kv_stash.get();
            dp.conv_k_stash = d_ck_stash.get();
            dp.conv_v_stash = d_cv_stash.get();
            dp.block_tables = d_bt.get();
            dp.max_pages_per_slot = k_pages_per_slot;
            dp.format = fmt;
            dp.window = 0;
            dp.log_scaling = true;
            dp.read_only_verify = true;
            dp.out = out_dev;
            attn::decode_paged(dp, ctx.facts, paths, ctx.stream.get());

            attn::CommitConvKvSlots ck{};
            ck.num_visits = 1;
            ck.max_rows = k_max_rows;
            ck.slots_dev = slots_dev;
            ck.slot_accepted_dev = d_acc.get();
            ck.bucket_slots = k_slots;
            ck.conv_k_stash_base = d_ck_stash.get();
            ck.conv_v_stash_base = d_cv_stash.get();
            ck.conv_k_state_base = d_ck_pg.get();
            ck.conv_v_state_base = d_cv_pg.get();
            ck.conv_slot_stride_elems = 3 * k_kv_dim;
            attn::commit_conv_kv_slots(ck, ctx.stream.get());

            attn::CommitFullKvSlots cf{};
            cf.format = fmt;
            cf.full_visits = 1;
            cf.max_rows = k_max_rows;
            cf.slots_dev = slots_dev;
            cf.slot_accepted_dev = d_acc.get();
            cf.bucket_slots = k_slots;
            cf.block_tables = d_bt.get();
            cf.max_pages_per_slot = k_pages_per_slot;
            cf.kv_stash_base = d_kv_stash.get();
            cf.k_cache[0] = d_k_pg.get();
            cf.v_cache[0] = d_v_pg.get();
            cf.k_page_stride_bytes = static_cast<int64_t>(k_page_b);
            cf.v_page_stride_bytes = static_cast<int64_t>(v_page_b);
            attn::commit_full_kv_slots(cf, ctx.stream.get());
            ctx.sync();
        };
        run_paged_round(d_proj_r1_batch.get(), d_slots_r1.get(), d_out_pg_r1.get());
        run_paged_round(d_proj_r2_batch.get(), d_slots_r2.get(), d_out_pg_r2.get());

        const auto ref1 = to_f64_vec(bf16_download(d_out_solo_r1));
        const auto ref2 = to_f64_vec(bf16_download(d_out_solo_r2));
        const auto got1 = bf16_download(d_out_pg_r1);
        const auto got2 = bf16_download(d_out_pg_r2);
        const std::size_t slot_elems = static_cast<std::size_t>(k_rows_per_slot) * k_q_heads * k_head_dim;
        double max_rel = 0.0;
        for (int s = 0; s < k_slots; ++s) {
            const std::size_t off = static_cast<std::size_t>(s) * slot_elems;
            const std::vector<float> s1(got1.begin() + static_cast<std::ptrdiff_t>(off),
                                        got1.begin() + static_cast<std::ptrdiff_t>(off + slot_elems));
            const std::vector<float> s2(got2.begin() + static_cast<std::ptrdiff_t>(off),
                                        got2.begin() + static_cast<std::ptrdiff_t>(off + slot_elems));
            max_rel = std::max(max_rel, rel_l2(s1, ref1));
            max_rel = std::max(max_rel, rel_l2(s2, ref2));
        }
        const bool pass = max_rel <= 2e-2;
        std::printf("%s inkling2 decode_paged 2-round multirow+commit %s rel_l2=%.5f\n",
                    pass ? "PASS" : "FAIL", kv::name_of(fmt).data(), max_rel);
        ok &= pass;
    }

    return ok;
}

bool test_gqa_solo_vs_batch_paged_parity(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_pre_len = 280;
    constexpr int k_slot_rows = 5;
    constexpr int k_slots = 4;
    constexpr int k_max_rows = k_slots * k_slot_rows;
    constexpr int k_max_pages = 32;
    const int total_toks = k_pre_len + k_slot_rows;
    const int need_pages = math::ceil_div(total_toks, attn::k_kv_page_tokens);
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    const auto [k_page_bytes, v_page_bytes, aux_page_bytes] =
        gqa_page_strides(fmt, k_kv_heads, k_d);
    const std::size_t sink_bytes = attn::gqa_seal_sink_bytes(k_kv_heads, k_d);
    const std::size_t win_bytes = attn::gqa_seal_win_bytes(k_kv_heads, k_d);

    auto h_k = randn_bf16(rng, static_cast<std::size_t>(total_toks * k_kv_heads * k_d), 0.35);
    auto h_v = randn_bf16(rng, static_cast<std::size_t>(total_toks * k_kv_heads * k_d), 0.35);
    auto h_q = randn_bf16(rng, static_cast<std::size_t>(k_slot_rows * k_q_heads * k_d), 0.35);
    auto h_g = randn_bf16(rng, static_cast<std::size_t>(k_slot_rows * k_q_heads * k_d), 0.5);

    DeviceArray<uint16_t> d_k_all(to_bf16(h_k)), d_v_all(to_bf16(h_v));
    DeviceArray<uint16_t> d_q_solo(to_bf16(h_q)), d_g_solo(to_bf16(h_g));
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_pre_len});

    DeviceArray<uint8_t> d_kc_solo(k_max_pages * k_page_bytes);
    DeviceArray<uint8_t> d_vc_solo(k_max_pages * v_page_bytes);
    DeviceArray<uint8_t> d_ac_solo(k_max_pages * aux_page_bytes);
    DeviceArray<uint8_t> d_ks_solo(sink_bytes), d_vs_solo(sink_bytes);
    DeviceArray<uint8_t> d_kw_solo(win_bytes), d_vw_solo(win_bytes);
    DeviceArray<uint16_t> d_out_solo(static_cast<std::size_t>(k_slot_rows * k_q_heads * k_d));
    DeviceArray<uint8_t> d_ws_solo(
        std::max<std::size_t>(attn::gqa_decode_scratch_bytes(k_slot_rows, shape), 256u));

    attn::GqaPackKv pk{};
    pk.format = fmt;
    pk.k = d_k_all.get();
    pk.v = d_v_all.get();
    pk.tokens = total_toks;
    pk.pos0 = 0;
    pk.k_cache = d_kc_solo.get();
    pk.v_cache = d_vc_solo.get();
    pk.aux_cache = d_ac_solo.get();
    pk.k_sink = d_ks_solo.get();
    pk.v_sink = d_vs_solo.get();
    pk.k_win = d_kw_solo.get();
    pk.v_win = d_vw_solo.get();
    pk.shape = shape;
    attn::gqa_pack_kv(pk, ctx.stream.get());

    attn::GqaDecode solo{};
    solo.q = d_q_solo.get();
    solo.gate = d_g_solo.get();
    solo.m = k_slot_rows;
    solo.format = fmt;
    solo.k_cache = d_kc_solo.get();
    solo.v_cache = d_vc_solo.get();
    solo.aux_cache = d_ac_solo.get();
    solo.k_sink = d_ks_solo.get();
    solo.v_sink = d_vs_solo.get();
    solo.k_win = d_kw_solo.get();
    solo.v_win = d_vw_solo.get();
    solo.pos_dev = d_pos.get();
    solo.max_ctx_tokens = k_max_pages * attn::k_kv_page_tokens;
    solo.scale = scale;
    solo.scratch = d_ws_solo.get();
    solo.scratch_bytes = d_ws_solo.bytes();
    solo.out = d_out_solo.get();
    solo.shape = shape;
    solo.sms = ctx.facts.sms;
    attn::gqa_decode(solo, ctx.stream.get());

    DeviceArray<uint8_t> d_kc_pg(k_slots * k_max_pages * k_page_bytes);
    DeviceArray<uint8_t> d_vc_pg(k_slots * k_max_pages * v_page_bytes);
    DeviceArray<uint8_t> d_ac_pg(k_slots * k_max_pages * aux_page_bytes);
    DeviceArray<uint8_t> d_ks_pg(k_slots * sink_bytes), d_vs_pg(k_slots * sink_bytes);
    DeviceArray<uint8_t> d_kw_pg(k_slots * win_bytes), d_vw_pg(k_slots * win_bytes);
    std::vector<int32_t> h_bt(k_slots * k_max_pages, -1);
    for (int s = 0; s < k_slots; ++s) {
        for (int p = 0; p < need_pages; ++p) {
            h_bt[static_cast<std::size_t>(s * k_max_pages + p)] = s * k_max_pages + (need_pages - 1 - p);
        }
    }
    DeviceArray<int32_t> d_bt(h_bt);
    for (int s = 0; s < k_slots; ++s) {
        attn::GqaPackKvPaged pkp{};
        pkp.format = fmt;
        pkp.k = d_k_all.get();
        pkp.v = d_v_all.get();
        pkp.tokens = k_pre_len;
        pkp.pos0 = 0;
        pkp.block_table = d_bt.get() + s * k_max_pages;
        pkp.max_pages = k_max_pages;
        pkp.k_cache = d_kc_pg.get();
        pkp.v_cache = d_vc_pg.get();
        pkp.aux_cache = d_ac_pg.get();
        pkp.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
        pkp.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
        pkp.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
        pkp.k_sink = d_ks_pg.get() + static_cast<std::size_t>(s) * sink_bytes;
        pkp.v_sink = d_vs_pg.get() + static_cast<std::size_t>(s) * sink_bytes;
        pkp.k_win = d_kw_pg.get() + static_cast<std::size_t>(s) * win_bytes;
        pkp.v_win = d_vw_pg.get() + static_cast<std::size_t>(s) * win_bytes;
        pkp.shape = shape;
        attn::gqa_pack_kv_paged(pkp, ctx.stream.get());
    }

    std::vector<SlotInput> h_slots(k_slots);
    std::vector<float> h_q_pg(static_cast<std::size_t>(k_max_rows * k_q_heads * k_d));
    std::vector<float> h_g_pg(static_cast<std::size_t>(k_max_rows * k_q_heads * k_d));
    std::vector<float> h_kn_pg(static_cast<std::size_t>(k_max_rows * k_kv_heads * k_d));
    std::vector<float> h_vn_pg(static_cast<std::size_t>(k_max_rows * k_kv_heads * k_d));
    for (int s = 0; s < k_slots; ++s) {
        h_slots[static_cast<std::size_t>(s)].slot_id = s;
        h_slots[static_cast<std::size_t>(s)].seq_tokens = k_pre_len;
        h_slots[static_cast<std::size_t>(s)].offset_rows = s * k_slot_rows;
        h_slots[static_cast<std::size_t>(s)].draft_tokens = k_slot_rows - 1;
        std::copy(h_q.begin(), h_q.end(),
                  h_q_pg.begin() + static_cast<std::ptrdiff_t>(s * k_slot_rows * k_q_heads * k_d));
        std::copy(h_g.begin(), h_g.end(),
                  h_g_pg.begin() + static_cast<std::ptrdiff_t>(s * k_slot_rows * k_q_heads * k_d));
        std::copy_n(h_k.data() + k_pre_len * k_kv_heads * k_d, k_slot_rows * k_kv_heads * k_d,
                    h_kn_pg.data() + s * k_slot_rows * k_kv_heads * k_d);
        std::copy_n(h_v.data() + k_pre_len * k_kv_heads * k_d, k_slot_rows * k_kv_heads * k_d,
                    h_vn_pg.data() + s * k_slot_rows * k_kv_heads * k_d);
    }
    DeviceArray<SlotInput> d_slots(h_slots);
    DeviceArray<uint16_t> d_q_pg(to_bf16(h_q_pg)), d_g_pg(to_bf16(h_g_pg));
    DeviceArray<uint16_t> d_kn_pg(to_bf16(h_kn_pg)), d_vn_pg(to_bf16(h_vn_pg));
    DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_max_rows * 2 * k_kv_heads * k_d));
    DeviceArray<uint16_t> d_out_pg(static_cast<std::size_t>(k_max_rows * k_q_heads * k_d));
    DeviceArray<uint8_t> d_ws_pg(
        std::max<std::size_t>(attn::gqa_decode_paged_scratch_bytes(k_max_rows, shape), 256u));

    attn::GqaPackKvSlots pks{};
    pks.format = fmt;
    pks.k = d_kn_pg.get();
    pks.v = d_vn_pg.get();
    pks.slots_dev = d_slots.get();
    pks.bucket_slots = k_slots;
    pks.max_rows = k_max_rows;
    pks.block_tables = d_bt.get();
    pks.max_pages_per_slot = k_max_pages;
    pks.k_cache = d_kc_pg.get();
    pks.v_cache = d_vc_pg.get();
    pks.aux_cache = d_ac_pg.get();
    pks.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
    pks.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
    pks.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
    pks.k_sink_base = d_ks_pg.get();
    pks.v_sink_base = d_vs_pg.get();
    pks.sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes);
    pks.k_win_base = d_kw_pg.get();
    pks.v_win_base = d_vw_pg.get();
    pks.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
    pks.seal_kv_stash = d_stash.get();
    pks.shape = shape;
    attn::gqa_pack_kv_slots(pks, ctx.stream.get());

    attn::GqaDecodePaged dec{};
    dec.q = d_q_pg.get();
    dec.gate = d_g_pg.get();
    dec.gate_head_stride = k_d;
    dec.gate_row_stride = k_q_heads * k_d;
    dec.format = fmt;
    dec.slots_dev = d_slots.get();
    dec.bucket_slots = k_slots;
    dec.max_rows = k_max_rows;
    dec.block_tables = d_bt.get();
    dec.max_pages_per_slot = k_max_pages;
    dec.k_cache = d_kc_pg.get();
    dec.v_cache = d_vc_pg.get();
    dec.aux_cache = d_ac_pg.get();
    dec.k_page_stride_bytes = static_cast<int64_t>(k_page_bytes);
    dec.v_page_stride_bytes = static_cast<int64_t>(v_page_bytes);
    dec.aux_page_stride_bytes = static_cast<int64_t>(aux_page_bytes);
    dec.k_sink_base = d_ks_pg.get();
    dec.v_sink_base = d_vs_pg.get();
    dec.sink_slot_stride_bytes = static_cast<int64_t>(sink_bytes);
    dec.k_win_base = d_kw_pg.get();
    dec.v_win_base = d_vw_pg.get();
    dec.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
    dec.seal_kv_stash = d_stash.get();
    dec.read_only_verify = true;
    dec.scale = scale;
    dec.scratch = d_ws_pg.get();
    dec.scratch_bytes = d_ws_pg.bytes();
    dec.out = d_out_pg.get();
    dec.shape = shape;
    dec.sms = ctx.facts.sms;
    attn::gqa_decode_paged(dec, ctx.stream.get());
    ctx.sync();

    const auto solo_out = bf16_download(d_out_solo);
    const auto pg_out = bf16_download(d_out_pg);
    const std::size_t slot_elems = static_cast<std::size_t>(k_slot_rows * k_q_heads * k_d);
    const std::vector<double> ref_d(solo_out.begin(), solo_out.end());
    std::vector<float> got0(pg_out.begin(), pg_out.begin() + static_cast<std::ptrdiff_t>(slot_elems));
    char label[96];
    std::snprintf(label, sizeof(label), "gqa_solo_vs_batch_paged[%s]", kv::name_of(fmt).data());
    return OracleCheck{label, 0.005, 0.004, 0.0}(got0, ref_d);
}

void bench_gqa_decode_paged_cold_l2(GpuContext& ctx, Rng& rng) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_slots = 4;
    constexpr int k_slot_rows = 5;
    constexpr int k_max_rows = k_slots * k_slot_rows;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));

    struct Case {
        kv::Format fmt;
        int ctx_len;
        bool sparse;
    };
    const Case cases[] = {
        {kv::Format::bf16, 256, false},
        {kv::Format::bf16, 1024, false},
        {kv::Format::bf16, 2048, false},
        {kv::Format::fp8, 2048, false},
        {kv::Format::int8, 2048, false},
        {kv::Format::seal2, 256, false},
        {kv::Format::seal2, 1024, false},
        {kv::Format::seal2, 2048, false},
        {kv::Format::seal2, 4096, true},
    };
    const int n_flush_bytes = 96 * 1024 * 1024;
    DeviceArray<uint8_t> d_flush(static_cast<std::size_t>(n_flush_bytes));
    d_flush.zero();

    for (const auto& c : cases) {
        const bool is_seal = kv::is_sealed(c.fmt);
        const int max_pages = math::ceil_div(c.ctx_len + k_slot_rows, attn::k_kv_page_tokens);
        const auto [k_pb, v_pb, a_pb] = gqa_page_strides(c.fmt, k_kv_heads, k_d);
        const std::size_t sink_b = attn::gqa_seal_sink_bytes(k_kv_heads, k_d);
        const std::size_t win_b = attn::gqa_seal_win_bytes(k_kv_heads, k_d);

        DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(k_slots * max_pages) * k_pb);
        DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(k_slots * max_pages) * v_pb);
        DeviceArray<uint8_t> d_ac(static_cast<std::size_t>(k_slots * max_pages) * a_pb);
        DeviceArray<uint8_t> d_ks(k_slots * sink_b), d_vs(k_slots * sink_b);
        DeviceArray<uint8_t> d_kw(k_slots * win_b), d_vw(k_slots * win_b);
        d_kc.zero();
        d_vc.zero();
        d_ac.zero();
        d_ks.zero();
        d_vs.zero();
        d_kw.zero();
        d_vw.zero();

        std::vector<int32_t> h_bt(static_cast<std::size_t>(k_slots * max_pages), 0);
        for (int s = 0; s < k_slots; ++s) {
            for (int p = 0; p < max_pages; ++p) {
                h_bt[static_cast<std::size_t>(s * max_pages + p)] = s * max_pages + p;
            }
        }
        DeviceArray<int32_t> d_bt(h_bt);

        std::vector<SlotInput> h_slots(k_slots);
        for (int s = 0; s < k_slots; ++s) {
            h_slots[static_cast<std::size_t>(s)].slot_id = s;
            h_slots[static_cast<std::size_t>(s)].seq_tokens = c.ctx_len;
            h_slots[static_cast<std::size_t>(s)].offset_rows = s * k_slot_rows;
            h_slots[static_cast<std::size_t>(s)].draft_tokens = k_slot_rows - 1;
        }
        DeviceArray<SlotInput> d_slots(h_slots);
        DeviceArray<uint16_t> d_q(to_bf16(
            randn_bf16(rng, static_cast<std::size_t>(k_max_rows * k_q_heads * k_d), 0.35)));
        DeviceArray<uint16_t> d_gate(to_bf16(
            randn_bf16(rng, static_cast<std::size_t>(k_max_rows * k_q_heads * k_d), 0.5)));
        DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_max_rows * 2 * k_kv_heads * k_d));
        d_stash.zero();
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_max_rows * k_q_heads * k_d));
        DeviceArray<uint8_t> d_ws(
            std::max<std::size_t>(attn::gqa_decode_paged_scratch_bytes(k_max_rows, shape), 256u));

        constexpr int k_top_blocks = 128;
        std::vector<int32_t> h_sel(static_cast<std::size_t>(k_max_rows * k_top_blocks), 0);
        for (int r = 0; r < k_max_rows; ++r) {
            for (int b = 0; b < k_top_blocks; ++b) {
                h_sel[static_cast<std::size_t>(r * k_top_blocks + b)] = b * 2;
            }
        }
        DeviceArray<int32_t> d_sel(h_sel);

        attn::GqaDecodePaged dec{};
        dec.q = d_q.get();
        dec.gate = d_gate.get();
        dec.gate_head_stride = k_d;
        dec.gate_row_stride = k_q_heads * k_d;
        dec.format = c.fmt;
        dec.slots_dev = d_slots.get();
        dec.bucket_slots = k_slots;
        dec.max_rows = k_max_rows;
        dec.block_tables = d_bt.get();
        dec.max_pages_per_slot = max_pages;
        dec.k_cache = d_kc.get();
        dec.v_cache = d_vc.get();
        dec.aux_cache = d_ac.get();
        dec.k_page_stride_bytes = static_cast<int64_t>(k_pb);
        dec.v_page_stride_bytes = static_cast<int64_t>(v_pb);
        dec.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
        dec.k_sink_base = d_ks.get();
        dec.v_sink_base = d_vs.get();
        dec.sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
        dec.k_win_base = d_kw.get();
        dec.v_win_base = d_vw.get();
        dec.win_slot_stride_bytes = static_cast<int64_t>(win_b);
        dec.seal_kv_stash = is_seal ? d_stash.get() : nullptr;
        dec.read_only_verify = true;
        dec.selected_blocks = c.sparse ? d_sel.get() : nullptr;
        dec.top_blocks = c.sparse ? k_top_blocks : 0;
        dec.compress_ratio = 16;
        dec.scale = scale;
        dec.scratch = d_ws.get();
        dec.scratch_bytes = d_ws.bytes();
        dec.out = d_out.get();
        dec.shape = shape;
        dec.sms = ctx.facts.sms;

        cudaStream_t cu = static_cast<cudaStream_t>(ctx.stream.get());
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cu, cudaStreamCaptureModeThreadLocal));
        attn::gqa_decode_paged(dec, ctx.stream.get());
        CUDA_CHECK(cudaStreamEndCapture(cu, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));

        for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(exec, cu));
        ctx.sync();

        cudaEvent_t ev0 = nullptr;
        cudaEvent_t ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        constexpr int k_iters = 40;
        double sum_ms = 0.0;
        for (int i = 0; i < k_iters; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_flush.get(), i & 0xFF, d_flush.bytes(), cu));
            CUDA_CHECK(cudaEventRecord(ev0, cu));
            CUDA_CHECK(cudaGraphLaunch(exec, cu));
            CUDA_CHECK(cudaEventRecord(ev1, cu));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            sum_ms += static_cast<double>(ms);
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaGraphExecDestroy(exec));

        const double us = (sum_ms * 1000.0) / k_iters;
        std::printf("BENCH gqa_decode_paged[%s%s] B=4 M=20 ctx=%4d: %.2f us/L\n",
                    kv::name_of(c.fmt).data(), c.sparse ? " sparse" : "", c.ctx_len, us);
    }
}

bool test_gqa_paged_tree_mask_and_compact(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_slots = 4;
    constexpr int k_nodes = 6;
    constexpr int k_total_rows = k_slots * k_nodes;
    constexpr int k_max_pages_per_slot = 8;
    constexpr int k_total_pages = 32;
    const std::array<int, k_slots> k_lens = {18, 33, 15, 42};

    attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    const bool sealed = kv::is_sealed(fmt);
    const auto strides = gqa_page_strides(fmt, k_kv_heads, k_d);
    const int64_t ks = static_cast<int64_t>(strides.k_bytes);
    const int64_t vs = static_cast<int64_t>(strides.v_bytes);
    const int64_t as = static_cast<int64_t>(strides.aux_bytes);
    const int64_t sink_stride = static_cast<int64_t>(attn::gqa_seal_sink_bytes(k_kv_heads, k_d));
    const int64_t win_stride = static_cast<int64_t>(attn::gqa_seal_win_bytes(k_kv_heads, k_d));

    DeviceArray<uint8_t> d_k(static_cast<std::size_t>(k_total_pages) * static_cast<std::size_t>(ks));
    DeviceArray<uint8_t> d_v(static_cast<std::size_t>(k_total_pages) * static_cast<std::size_t>(vs));
    DeviceArray<uint8_t> d_aux(static_cast<std::size_t>(k_total_pages) * static_cast<std::size_t>(as));
    DeviceArray<uint8_t> d_ksink(static_cast<std::size_t>(k_slots) * static_cast<std::size_t>(sink_stride));
    DeviceArray<uint8_t> d_vsink(static_cast<std::size_t>(k_slots) * static_cast<std::size_t>(sink_stride));
    DeviceArray<uint8_t> d_kwin(static_cast<std::size_t>(k_slots) * static_cast<std::size_t>(win_stride));
    DeviceArray<uint8_t> d_vwin(static_cast<std::size_t>(k_slots) * static_cast<std::size_t>(win_stride));
    DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_total_rows) * 2u * k_kv_heads * k_d);

    std::vector<int32_t> bt(static_cast<std::size_t>(k_slots * k_max_pages_per_slot), -1);
    int next_page = 0;
    std::vector<std::vector<float>> hist_k(k_slots), hist_v(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        const int need_p = (k_lens[static_cast<std::size_t>(s)] + k_nodes + 1 + 15) / 16;
        for (int p = 0; p < need_p; ++p) {
            bt[static_cast<std::size_t>(s * k_max_pages_per_slot + p)] = next_page++;
        }
        hist_k[static_cast<std::size_t>(s)] =
            randn_bf16(rng, static_cast<std::size_t>(k_lens[static_cast<std::size_t>(s)]) * k_kv_heads * k_d, 0.35);
        hist_v[static_cast<std::size_t>(s)] =
            randn_bf16(rng, static_cast<std::size_t>(k_lens[static_cast<std::size_t>(s)]) * k_kv_heads * k_d, 0.35);
    }
    DeviceArray<int32_t> d_bt(bt);
    for (int s = 0; s < k_slots; ++s) {
        DeviceArray<uint16_t> dk_s(to_bf16(hist_k[static_cast<std::size_t>(s)]));
        DeviceArray<uint16_t> dv_s(to_bf16(hist_v[static_cast<std::size_t>(s)]));
        attn::gqa_pack_kv_paged(
            {.format = fmt, .k = dk_s.get(), .v = dv_s.get(), .tokens = k_lens[static_cast<std::size_t>(s)],
             .pos0 = 0, .block_table = d_bt.get() + s * k_max_pages_per_slot,
             .max_pages = k_max_pages_per_slot, .k_cache = d_k.get(), .v_cache = d_v.get(),
             .aux_cache = d_aux.get(), .k_page_stride_bytes = ks, .v_page_stride_bytes = vs,
             .aux_page_stride_bytes = as,
             .k_sink = d_ksink.get() + s * sink_stride, .v_sink = d_vsink.get() + s * sink_stride,
             .k_win = d_kwin.get() + s * win_stride, .v_win = d_vwin.get() + s * win_stride,
             .shape = shape},
            ctx.stream.get());
    }

    std::vector<kernels::TreeSpec> h_trees(k_slots);
    std::vector<SlotInput> h_slots(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        kernels::TreeSpec ts{};
        ts.num_nodes = k_nodes;
        const std::array<int8_t, 6> par =
            (s % 2 == 0) ? std::array<int8_t, 6>{-1, 0, 1, 2, 1, 0}
                         : std::array<int8_t, 6>{-1, 0, 1, 0, 3, 3};
        for (int i = 0; i < k_nodes; ++i) {
            ts.parent[i] = par[static_cast<std::size_t>(i)];
            ts.depth[i] = (i == 0) ? 0 : static_cast<int8_t>(ts.depth[ts.parent[i]] + 1);
            ts.attn_mask[i] =
                (i == 0) ? uint8_t{1} : static_cast<uint8_t>(ts.attn_mask[ts.parent[i]] | (1u << i));
        }
        h_trees[static_cast<std::size_t>(s)] = ts;
        h_slots[static_cast<std::size_t>(s)] = SlotInput{
            .slot_id = s, .seq_tokens = k_lens[static_cast<std::size_t>(s)],
            .draft_tokens = k_nodes - 1, .offset_rows = s * k_nodes};
    }
    DeviceArray<kernels::TreeSpec> d_trees(h_trees);
    DeviceArray<SlotInput> d_slots(h_slots);

    const std::vector<float> q_f = randn_bf16(rng, static_cast<std::size_t>(k_total_rows) * k_q_heads * k_d, 0.4);
    const std::vector<float> k_f = randn_bf16(rng, static_cast<std::size_t>(k_total_rows) * k_kv_heads * k_d, 0.4);
    const std::vector<float> v_f = randn_bf16(rng, static_cast<std::size_t>(k_total_rows) * k_kv_heads * k_d, 0.4);
    DeviceArray<uint16_t> d_q(to_bf16(q_f)), d_k_in(to_bf16(k_f)), d_v_in(to_bf16(v_f));
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_total_rows) * k_q_heads * k_d);
    DeviceArray<uint8_t> d_ws(attn::gqa_decode_paged_scratch_bytes(k_total_rows, shape));

    attn::gqa_pack_kv_slots(
        {.format = fmt, .k = d_k_in.get(), .v = d_v_in.get(), .slots_dev = d_slots.get(),
         .bucket_slots = k_slots, .max_rows = k_total_rows, .block_tables = d_bt.get(),
         .max_pages_per_slot = k_max_pages_per_slot, .k_cache = d_k.get(), .v_cache = d_v.get(),
         .aux_cache = d_aux.get(), .k_page_stride_bytes = ks, .v_page_stride_bytes = vs,
         .aux_page_stride_bytes = as, .k_sink_base = d_ksink.get(),
         .v_sink_base = d_vsink.get(), .sink_slot_stride_bytes = sink_stride,
         .k_win_base = d_kwin.get(), .v_win_base = d_vwin.get(), .win_slot_stride_bytes = win_stride,
         .seal_kv_stash = sealed ? d_stash.get() : nullptr, .shape = shape},
        ctx.stream.get());
    attn::gqa_decode_paged(
        {.q = d_q.get(), .format = fmt, .k_cache = d_k.get(), .v_cache = d_v.get(),
         .aux_cache = d_aux.get(), .k_page_stride_bytes = ks, .v_page_stride_bytes = vs,
         .aux_page_stride_bytes = as, .k_sink_base = d_ksink.get(), .v_sink_base = d_vsink.get(),
         .sink_slot_stride_bytes = sink_stride, .k_win_base = d_kwin.get(), .v_win_base = d_vwin.get(),
         .win_slot_stride_bytes = win_stride, .seal_kv_stash = sealed ? d_stash.get() : nullptr,
         .block_tables = d_bt.get(), .max_pages_per_slot = k_max_pages_per_slot,
         .slots_dev = d_slots.get(), .slot_trees = d_trees.get(), .bucket_slots = k_slots,
         .max_rows = k_total_rows, .read_only_verify = true, .scale = scale, .scratch = d_ws.get(),
         .scratch_bytes = d_ws.bytes(), .out = d_out.get(), .shape = shape, .sms = ctx.facts.sms},
        ctx.stream.get());
    ctx.sync();

    const auto got = bf16_download(d_out);
    double max_err = 0.0;
    for (int s = 0; s < k_slots; ++s) {
        const auto& ts = h_trees[static_cast<std::size_t>(s)];
        for (int dt = 0; dt < k_nodes; ++dt) {
            std::vector<float> kv_k = hist_k[static_cast<std::size_t>(s)];
            std::vector<float> kv_v = hist_v[static_cast<std::size_t>(s)];
            int kv_len = k_lens[static_cast<std::size_t>(s)];
            for (int j = 0; j < k_nodes; ++j) {
                if (((ts.attn_mask[dt] >> j) & 1u) == 0u) continue;
                const std::size_t row = static_cast<std::size_t>(s * k_nodes + j);
                kv_k.insert(kv_k.end(), k_f.begin() + static_cast<std::ptrdiff_t>(row * k_kv_heads * k_d),
                            k_f.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_kv_heads * k_d));
                kv_v.insert(kv_v.end(), v_f.begin() + static_cast<std::ptrdiff_t>(row * k_kv_heads * k_d),
                            v_f.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_kv_heads * k_d));
                ++kv_len;
            }
            const std::size_t qrow = static_cast<std::size_t>(s * k_nodes + dt);
            const std::vector<float> q_row(
                q_f.begin() + static_cast<std::ptrdiff_t>(qrow * k_q_heads * k_d),
                q_f.begin() + static_cast<std::ptrdiff_t>((qrow + 1) * k_q_heads * k_d));
            const auto ref = gqa_attention_oracle(q_row, kv_k, kv_v, {}, k_q_heads, k_kv_heads, k_d,
                                                  kv_len, scale);
            for (int i = 0; i < k_q_heads * k_d; ++i) {
                max_err = std::max(max_err, std::fabs(static_cast<double>(got[qrow * k_q_heads * k_d + i]) -
                                                      ref[static_cast<std::size_t>(i)]));
            }
        }
    }

    std::vector<kernels::SlotTreeCommit> h_commits(k_slots);
    std::vector<int32_t> h_acc(k_slots, 3);
    for (int s = 0; s < k_slots; ++s) {
        h_commits[static_cast<std::size_t>(s)].count = 3;
        h_commits[static_cast<std::size_t>(s)].path[0] = 0;
        h_commits[static_cast<std::size_t>(s)].path[1] = (s % 2 == 0) ? 1 : 3;
        h_commits[static_cast<std::size_t>(s)].path[2] = (s % 2 == 0) ? 4 : 5;
    }
    DeviceArray<kernels::SlotTreeCommit> d_commits(h_commits);
    DeviceArray<int32_t> d_acc(h_acc);
    std::vector<uint8_t> pre_aux;
    if (fmt == kv::Format::int8 || fmt == kv::Format::fp8) pre_aux = d_aux.download();

    if (sealed) {
        attn::GqaSealCommitSlots sc{
            .layers = 1, .slots_dev = d_slots.get(), .slot_accepted_dev = d_acc.get(),
            .slot_commits_dev = d_commits.get(), .bucket_slots = k_slots,
            .sink_slot_stride_bytes = sink_stride, .win_slot_stride_bytes = win_stride,
            .shape = shape};
        sc.seal_kv_stash[0] = d_stash.get();
        sc.k_sink_base[0] = d_ksink.get();
        sc.v_sink_base[0] = d_vsink.get();
        sc.k_win_base[0] = d_kwin.get();
        sc.v_win_base[0] = d_vwin.get();
        attn::gqa_seal_commit_slots(sc, ctx.stream.get());
    } else {
        attn::GqaCompactKvSlots cmp{
            .format = fmt, .layers = 1, .slots_dev = d_slots.get(),
            .slot_commits_dev = d_commits.get(), .bucket_slots = k_slots,
            .block_tables = d_bt.get(), .max_pages_per_slot = k_max_pages_per_slot,
            .k_page_stride_bytes = ks, .v_page_stride_bytes = vs, .aux_page_stride_bytes = as,
            .shape = shape};
        cmp.k_cache[0] = d_k.get();
        cmp.v_cache[0] = d_v.get();
        cmp.aux_cache[0] = d_aux.get();
        attn::gqa_compact_kv_slots(cmp, ctx.stream.get());
    }
    bool aux_compact_ok = true;
    if (fmt == kv::Format::int8 || fmt == kv::Format::fp8) {
        ctx.sync();
        const auto post_aux = d_aux.download();
        const std::size_t aux_tok_b =
            static_cast<std::size_t>(k_kv_heads) *
            (fmt == kv::Format::fp8 ? attn::gqa_fp8_aux_token_bytes()
                                    : static_cast<std::size_t>(attn::gqa_i8_aux_token_bytes(k_d)));
        for (int s = 0; s < k_slots; ++s) {
            const int base_pos = k_lens[static_cast<std::size_t>(s)];
            for (int j = 0; j < 3; ++j) {
                const int dst_pos = base_pos + j;
                const int src_pos = base_pos + h_commits[static_cast<std::size_t>(s)].path[j];
                const int dst_pg = bt[static_cast<std::size_t>(s * k_max_pages_per_slot + (dst_pos / 16))];
                const int src_pg = bt[static_cast<std::size_t>(s * k_max_pages_per_slot + (src_pos / 16))];
                const std::size_t dst_off =
                    static_cast<std::size_t>(dst_pg) * static_cast<std::size_t>(as) +
                    static_cast<std::size_t>(dst_pos & 15) * aux_tok_b;
                const std::size_t src_off =
                    static_cast<std::size_t>(src_pg) * static_cast<std::size_t>(as) +
                    static_cast<std::size_t>(src_pos & 15) * aux_tok_b;
                if (!std::equal(post_aux.begin() + static_cast<std::ptrdiff_t>(dst_off),
                                post_aux.begin() + static_cast<std::ptrdiff_t>(dst_off + aux_tok_b),
                                pre_aux.begin() + static_cast<std::ptrdiff_t>(src_off))) {
                    aux_compact_ok = false;
                }
            }
        }
    }

    std::vector<SlotInput> h_next_slots(k_slots);
    for (int s = 0; s < k_slots; ++s) {
        h_next_slots[static_cast<std::size_t>(s)] = SlotInput{
            .slot_id = s, .seq_tokens = k_lens[static_cast<std::size_t>(s)] + 3,
            .draft_tokens = 0, .offset_rows = s};
    }
    DeviceArray<SlotInput> d_next_slots(h_next_slots);
    const std::vector<float> qn = randn_bf16(rng, static_cast<std::size_t>(k_slots) * k_q_heads * k_d, 0.4);
    const std::vector<float> kn = randn_bf16(rng, static_cast<std::size_t>(k_slots) * k_kv_heads * k_d, 0.4);
    const std::vector<float> vn = randn_bf16(rng, static_cast<std::size_t>(k_slots) * k_kv_heads * k_d, 0.4);
    DeviceArray<uint16_t> d_qn(to_bf16(qn)), d_kn(to_bf16(kn)), d_vn(to_bf16(vn));
    DeviceArray<uint16_t> d_outn(static_cast<std::size_t>(k_slots) * k_q_heads * k_d);
    attn::gqa_pack_kv_slots(
        {.format = fmt, .k = d_kn.get(), .v = d_vn.get(), .slots_dev = d_next_slots.get(),
         .bucket_slots = k_slots, .max_rows = k_slots, .block_tables = d_bt.get(),
         .max_pages_per_slot = k_max_pages_per_slot, .k_cache = d_k.get(), .v_cache = d_v.get(),
         .aux_cache = d_aux.get(), .k_page_stride_bytes = ks, .v_page_stride_bytes = vs,
         .aux_page_stride_bytes = as, .k_sink_base = d_ksink.get(),
         .v_sink_base = d_vsink.get(), .sink_slot_stride_bytes = sink_stride,
         .k_win_base = d_kwin.get(), .v_win_base = d_vwin.get(), .win_slot_stride_bytes = win_stride,
         .seal_kv_stash = nullptr, .shape = shape},
        ctx.stream.get());
    attn::gqa_decode_paged(
        {.q = d_qn.get(), .format = fmt, .k_cache = d_k.get(), .v_cache = d_v.get(),
         .aux_cache = d_aux.get(), .k_page_stride_bytes = ks, .v_page_stride_bytes = vs,
         .aux_page_stride_bytes = as, .k_sink_base = d_ksink.get(), .v_sink_base = d_vsink.get(),
         .sink_slot_stride_bytes = sink_stride, .k_win_base = d_kwin.get(), .v_win_base = d_vwin.get(),
         .win_slot_stride_bytes = win_stride, .seal_kv_stash = nullptr,
         .block_tables = d_bt.get(), .max_pages_per_slot = k_max_pages_per_slot,
         .slots_dev = d_next_slots.get(), .bucket_slots = k_slots, .max_rows = k_slots,
         .read_only_verify = false, .scale = scale, .scratch = d_ws.get(),
         .scratch_bytes = d_ws.bytes(), .out = d_outn.get(), .shape = shape, .sms = ctx.facts.sms},
        ctx.stream.get());
    ctx.sync();

    const auto gotn = bf16_download(d_outn);
    double compact_err = 0.0;
    for (int s = 0; s < k_slots; ++s) {
        std::vector<float> kv_k = hist_k[static_cast<std::size_t>(s)];
        std::vector<float> kv_v = hist_v[static_cast<std::size_t>(s)];
        for (int j = 0; j < 3; ++j) {
            const std::size_t row =
                static_cast<std::size_t>(s * k_nodes + h_commits[static_cast<std::size_t>(s)].path[j]);
            kv_k.insert(kv_k.end(), k_f.begin() + static_cast<std::ptrdiff_t>(row * k_kv_heads * k_d),
                        k_f.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_kv_heads * k_d));
            kv_v.insert(kv_v.end(), v_f.begin() + static_cast<std::ptrdiff_t>(row * k_kv_heads * k_d),
                        v_f.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_kv_heads * k_d));
        }
        const std::size_t s_sz = static_cast<std::size_t>(s);
        kv_k.insert(kv_k.end(), kn.begin() + static_cast<std::ptrdiff_t>(s_sz * k_kv_heads * k_d),
                    kn.begin() + static_cast<std::ptrdiff_t>((s_sz + 1) * k_kv_heads * k_d));
        kv_v.insert(kv_v.end(), vn.begin() + static_cast<std::ptrdiff_t>(s_sz * k_kv_heads * k_d),
                    vn.begin() + static_cast<std::ptrdiff_t>((s_sz + 1) * k_kv_heads * k_d));
        const std::vector<float> q_row(qn.begin() + static_cast<std::ptrdiff_t>(s_sz * k_q_heads * k_d),
                                       qn.begin() + static_cast<std::ptrdiff_t>((s_sz + 1) * k_q_heads * k_d));
        const auto ref = gqa_attention_oracle(q_row, kv_k, kv_v, {}, k_q_heads, k_kv_heads, k_d,
                                              k_lens[s_sz] + 4, scale);
        for (int i = 0; i < k_q_heads * k_d; ++i) {
            compact_err = std::max(compact_err,
                                   std::fabs(static_cast<double>(gotn[s_sz * k_q_heads * k_d + i]) -
                                             ref[static_cast<std::size_t>(i)]));
        }
    }

    const double tol = (fmt == kv::Format::bf16 || fmt == kv::Format::int8)
                           ? 1.5e-2
                           : (fmt == kv::Format::fp8 ? 3.5e-2 : 6.0e-2);
    const bool ok = (max_err < tol && compact_err < tol && aux_compact_ok);
    std::printf("%s gqa_paged_tree_mask_and_compact[%s] (tree_err=%.2e compact_err=%.2e aux_ok=%d)\n",
                ok ? "PASS" : "FAIL", kv::name_of(fmt).data(), max_err, compact_err,
                aux_compact_ok ? 1 : 0);
    return ok;
}

bool test_gqa_paged_fail_closed_unsupported(GpuContext& ctx) {
    constexpr attn::GqaShape shape{16, 2, 256};
    DeviceArray<uint16_t> d_buf(256 * 16);
    DeviceArray<uint8_t> d_cache(4096);
    DeviceArray<int32_t> d_bt(std::vector<int32_t>{0});
    DeviceArray<SlotInput> d_slot(std::vector<SlotInput>{{.slot_id = 0, .seq_tokens = 1}});
    DeviceArray<kernels::SlotTreeCommit> d_c(std::vector<kernels::SlotTreeCommit>{{.count = 1}});
    DeviceArray<uint8_t> d_ws(attn::gqa_decode_paged_scratch_bytes(1, shape));

    bool ok = true;
    const std::array<kv::Format, 5> unsupported = {
        kv::Format::k8v4, kv::Format::int4, kv::Format::fp4, kv::Format::tq4, kv::Format::tq3};
    for (kv::Format bad : unsupported) {
        auto expect_throw = [&](auto&& fn) {
            bool threw = false;
            try {
                fn();
            } catch (const std::exception&) {
                threw = true;
            }
            ok &= threw;
        };
        expect_throw([&] {
            attn::gqa_pack_kv_paged({.format = bad, .k = d_buf.get(), .v = d_buf.get(),
                                     .tokens = 1, .block_table = d_bt.get(), .max_pages = 1,
                                     .k_cache = d_cache.get(), .v_cache = d_cache.get(),
                                     .aux_cache = d_cache.get(), .shape = shape},
                                    ctx.stream.get());
        });
        expect_throw([&] {
            attn::gqa_pack_kv_slots({.format = bad, .k = d_buf.get(), .v = d_buf.get(),
                                     .slots_dev = d_slot.get(), .bucket_slots = 1, .max_rows = 1,
                                     .block_tables = d_bt.get(), .max_pages_per_slot = 1,
                                     .k_cache = d_cache.get(), .v_cache = d_cache.get(),
                                     .aux_cache = d_cache.get(), .shape = shape},
                                    ctx.stream.get());
        });
        expect_throw([&] {
            attn::gqa_decode_paged({.q = d_buf.get(), .format = bad, .k_cache = d_cache.get(),
                                    .v_cache = d_cache.get(), .aux_cache = d_cache.get(),
                                    .block_tables = d_bt.get(), .max_pages_per_slot = 1,
                                    .slots_dev = d_slot.get(), .bucket_slots = 1, .max_rows = 1,
                                    .scratch = d_ws.get(), .scratch_bytes = d_ws.bytes(),
                                    .out = d_buf.get(), .shape = shape},
                                   ctx.stream.get());
        });
        expect_throw([&] {
            attn::GqaCompactKvSlots cmp{.format = bad, .layers = 1, .slots_dev = d_slot.get(),
                                        .slot_commits_dev = d_c.get(), .bucket_slots = 1,
                                        .block_tables = d_bt.get(), .max_pages_per_slot = 1,
                                        .shape = shape};
            cmp.k_cache[0] = d_cache.get();
            cmp.v_cache[0] = d_cache.get();
            cmp.aux_cache[0] = d_cache.get();
            attn::gqa_compact_kv_slots(cmp, ctx.stream.get());
        });
    }
    std::printf("%s gqa_paged_fail_closed_unsupported (5 formats x 4 APIs)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_gqa_paged_seal_regime_sweep(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_max_tokens = 1005;
    constexpr int k_pages = 64;
    constexpr int k_sink_pages = kv::k_seal_sink_tokens / attn::k_kv_page_tokens;
    constexpr attn::GqaShape k_shape{16, 2, 256};
    const std::size_t k_bytes =
        static_cast<std::size_t>(k_shape.kv_heads) *
        static_cast<std::size_t>(attn::gqa_seal_k_block_bytes(fmt, k_shape.head_dim));
    const std::size_t v_bytes =
        static_cast<std::size_t>(k_shape.kv_heads) *
        static_cast<std::size_t>(attn::gqa_seal_v_block_bytes(fmt, k_shape.head_dim));
    const std::size_t aux_bytes =
        static_cast<std::size_t>(k_shape.kv_heads) *
        static_cast<std::size_t>(attn::gqa_seal_aux_block_bytes(k_shape.head_dim));
    const std::size_t sink_bytes = attn::gqa_seal_sink_bytes(k_shape.kv_heads, k_shape.head_dim);
    const std::size_t win_bytes = attn::gqa_seal_win_bytes(k_shape.kv_heads, k_shape.head_dim);
    const std::size_t tok_elems = static_cast<std::size_t>(k_shape.kv_heads) * k_shape.head_dim;

    std::vector<int32_t> pages(k_pages);
    for (int p = 0; p < k_pages; ++p) pages[static_cast<std::size_t>(p)] = k_pages - 1 - p;
    DeviceArray<int32_t> block_table(pages);
    const std::vector<uint16_t> h_k = to_bf16(randn_bf16(rng, k_max_tokens * tok_elems, 0.35));
    const std::vector<uint16_t> h_v = to_bf16(randn_bf16(rng, k_max_tokens * tok_elems, 0.35));
    DeviceArray<uint16_t> d_k(h_k), d_v(h_v);
    DeviceArray<uint8_t> cache_k(k_pages * k_bytes), cache_v(k_pages * v_bytes);
    DeviceArray<uint8_t> cache_aux(k_pages * aux_bytes);
    DeviceArray<uint8_t> sink_k(sink_bytes), sink_v(sink_bytes), win_k(win_bytes), win_v(win_bytes);

    const auto poison_cache = [&] {
        cache_k.poison(0xff, ctx.stream.get());
        cache_v.poison(0xff, ctx.stream.get());
        cache_aux.poison(0xff, ctx.stream.get());
    };
    const auto pack_ref = [&](int tokens) {
        poison_cache();
        attn::gqa_pack_kv({.format = fmt, .k = d_k.get(), .v = d_v.get(), .tokens = tokens,
                           .k_cache = cache_k.get(), .v_cache = cache_v.get(),
                           .aux_cache = cache_aux.get(), .k_sink = sink_k.get(),
                           .v_sink = sink_v.get(), .k_win = win_k.get(), .v_win = win_v.get(),
                           .block_table = block_table.get(), .max_pages = k_pages,
                           .shape = k_shape},
                          ctx.stream.get());
        ctx.sync();
    };
    const auto sink_pages_untouched = [&]() -> bool {
        ctx.sync();
        const auto gk = cache_k.download();
        const auto gv = cache_v.download();
        const auto ga = cache_aux.download();
        auto all_ff = [](const std::vector<uint8_t>& buf, int phys, std::size_t bytes) {
            const auto off = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(phys) * bytes);
            return std::all_of(buf.begin() + off, buf.begin() + off + static_cast<std::ptrdiff_t>(bytes),
                               [](uint8_t b) { return b == 0xffu; });
        };
        for (int p = 0; p < k_sink_pages; ++p) {
            const int phys = pages[static_cast<std::size_t>(p)];
            if (!all_ff(gk, phys, k_bytes) || !all_ff(gv, phys, v_bytes) ||
                !all_ff(ga, phys, aux_bytes)) {
                return false;
            }
        }
        return true;
    };
    const auto compare_pages = [&](const std::vector<uint8_t>& ref_k,
                                   const std::vector<uint8_t>& ref_v,
                                   const std::vector<uint8_t>& ref_aux, int first, int last) -> bool {
        ctx.sync();
        const auto got_k = cache_k.download();
        const auto got_v = cache_v.download();
        const auto got_aux = cache_aux.download();
        for (int p = first; p < last; ++p) {
            const auto phys = static_cast<std::size_t>(pages[static_cast<std::size_t>(p)]);
            auto eq = [phys](const auto& a, const auto& b, std::size_t bytes) {
                const auto off = static_cast<std::ptrdiff_t>(phys * bytes);
                return std::equal(a.begin() + off,
                                  a.begin() + off + static_cast<std::ptrdiff_t>(bytes),
                                  b.begin() + off);
            };
            if (!eq(ref_k, got_k, k_bytes) || !eq(ref_v, got_v, v_bytes) ||
                !eq(ref_aux, got_aux, aux_bytes)) {
                return false;
            }
        }
        return true;
    };

    bool ok = true;
    const std::array<std::vector<int>, 4> regimes{{
        {77},
        {293},
        {100, 213, 196},
        {93, 250, 300, 362},
    }};
    for (const auto& chunks : regimes) {
        int total = 0;
        for (int c : chunks) total += c;
        pack_ref(total);
        const auto ref_k = cache_k.download();
        const auto ref_v = cache_v.download();
        const auto ref_aux = cache_aux.download();

        poison_cache();
        int pos = 0;
        for (int c : chunks) {
            attn::gqa_pack_kv_paged({.format = fmt, .k = d_k.get() + pos * tok_elems,
                                     .v = d_v.get() + pos * tok_elems, .tokens = c, .pos0 = pos,
                                     .block_table = block_table.get(), .max_pages = k_pages,
                                     .k_cache = cache_k.get(), .v_cache = cache_v.get(),
                                     .aux_cache = cache_aux.get(), .k_sink = sink_k.get(),
                                     .v_sink = sink_v.get(), .k_win = win_k.get(),
                                     .v_win = win_v.get(), .shape = k_shape},
                                    ctx.stream.get());
            pos += c;
        }
        const int last = std::max(k_sink_pages, kv::seal_boundary(total) / attn::k_kv_page_tokens);
        ok &= sink_pages_untouched();
        ok &= compare_pages(ref_k, ref_v, ref_aux, k_sink_pages, last);
    }

    pack_ref(k_max_tokens);
    const auto full_ref_k = cache_k.download();
    const auto full_ref_v = cache_v.download();
    const auto full_ref_aux = cache_aux.download();

    auto run_step = [&](int seq_pos, int acc) {
        DeviceArray<SlotInput> slots(std::vector<SlotInput>{{.slot_id = 0, .seq_tokens = seq_pos}});
        DeviceArray<int32_t> accepted(std::vector<int32_t>{acc});
        attn::GqaSealStepSlots step{};
        step.format = fmt;
        step.layers = 1;
        step.slots_dev = slots.get();
        step.slot_accepted_dev = accepted.get();
        step.bucket_slots = 1;
        step.block_tables = block_table.get();
        step.max_pages_per_slot = k_pages;
        step.k_cache[0] = cache_k.get();
        step.v_cache[0] = cache_v.get();
        step.aux_cache[0] = cache_aux.get();
        step.k_page_stride_bytes = static_cast<int64_t>(k_bytes);
        step.v_page_stride_bytes = static_cast<int64_t>(v_bytes);
        step.aux_page_stride_bytes = static_cast<int64_t>(aux_bytes);
        step.k_win_base[0] = win_k.get();
        step.v_win_base[0] = win_v.get();
        step.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
        step.shape = k_shape;
        attn::gqa_seal_step_slots(step, ctx.stream.get());
    };

    poison_cache();
    run_step(15, 16);
    ok &= sink_pages_untouched();

    constexpr int k_step_tokens = 32;
    constexpr int k_step_pos = k_max_tokens - k_step_tokens;
    pack_ref(k_step_pos);
    poison_cache();
    run_step(k_step_pos, k_step_tokens);
    const int step_first = kv::seal_boundary(k_step_pos) / attn::k_kv_page_tokens;
    const int step_last = kv::seal_boundary(k_max_tokens) / attn::k_kv_page_tokens;
    ok &= sink_pages_untouched();
    ok &= (step_last - step_first == 2) &&
          compare_pages(full_ref_k, full_ref_v, full_ref_aux, step_first, step_last);

    constexpr int k_chunk1 = 512;
    constexpr int k_chunk2 = k_max_tokens - k_chunk1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_shape.head_dim));
    const std::size_t q_elems =
        static_cast<std::size_t>(k_chunk2) * k_shape.q_heads * k_shape.head_dim;
    DeviceArray<uint16_t> d_q(to_bf16(randn_bf16(rng, q_elems, 0.35)));
    DeviceArray<uint16_t> d_out_ref(q_elems), d_out_pg(q_elems);
    const std::size_t psc = attn::gqa_prefill_scratch_bytes(fmt, k_chunk2, k_shape);
    DeviceArray<uint8_t> d_psc(std::max<std::size_t>(psc, 256u));

    pack_ref(k_max_tokens);
    attn::GqaPrefill gp{};
    gp.q = d_q.get();
    gp.format = fmt;
    gp.k_cache = cache_k.get();
    gp.v_cache = cache_v.get();
    gp.aux_cache = cache_aux.get();
    gp.k_sink = sink_k.get();
    gp.v_sink = sink_v.get();
    gp.k_win = win_k.get();
    gp.v_win = win_v.get();
    gp.tokens = k_chunk2;
    gp.pos0 = k_chunk1;
    gp.kv_len = k_max_tokens;
    gp.scale = scale;
    gp.out = d_out_ref.get();
    gp.shape = k_shape;
    gp.scratch = d_psc.get();
    gp.scratch_bytes = psc;
    gp.block_table = block_table.get();
    gp.max_pages = k_pages;
    gp.k_page_stride_bytes = static_cast<int64_t>(k_bytes);
    gp.v_page_stride_bytes = static_cast<int64_t>(v_bytes);
    gp.aux_page_stride_bytes = static_cast<int64_t>(aux_bytes);
    attn::gqa_prefill(gp, ctx.stream.get());
    ctx.sync();
    const auto ref_pre = bf16_download(d_out_ref);

    poison_cache();
    for (const auto [p0, len] :
         std::array<std::pair<int, int>, 2>{{{0, k_chunk1}, {k_chunk1, k_chunk2}}}) {
        attn::gqa_pack_kv_paged({.format = fmt, .k = d_k.get() + p0 * tok_elems,
                                 .v = d_v.get() + p0 * tok_elems, .tokens = len, .pos0 = p0,
                                 .block_table = block_table.get(), .max_pages = k_pages,
                                 .k_cache = cache_k.get(), .v_cache = cache_v.get(),
                                 .aux_cache = cache_aux.get(), .k_sink = sink_k.get(),
                                 .v_sink = sink_v.get(), .k_win = win_k.get(),
                                 .v_win = win_v.get(), .shape = k_shape},
                                ctx.stream.get());
    }
    gp.out = d_out_pg.get();
    attn::gqa_prefill(gp, ctx.stream.get());
    ctx.sync();
    const auto pg_pre = bf16_download(d_out_pg);
    bool pre_ok = (ref_pre.size() == pg_pre.size());
    for (std::size_t i = 0; pre_ok && i < pg_pre.size(); ++i) {
        if (!std::isfinite(pg_pre[i]) || pg_pre[i] != ref_pre[i]) pre_ok = false;
    }
    ok &= pre_ok;
    std::printf("%s gqa_paged_seal_regime_sweep[%s]\n", ok ? "PASS" : "FAIL",
                kv::name_of(fmt).data());
    return ok;
}

bool test_inkling2_paged_seal_regime_sweep(GpuContext& ctx, Rng& rng, kv::Format fmt) {
    constexpr int k_max_tokens = 1005;
    constexpr int k_pages = 64;
    constexpr int k_sink_pages = kv::k_seal_sink_tokens / attn::k_kv_page_tokens;
    const ModelConfig cfg = ModelConfig::inkling2_mini();
    const attn::Shape shape{cfg.q_heads, cfg.kv_heads, cfg.head_dim};
    const kv::Spec sp = kv::spec(fmt, cfg.head_dim);
    const std::size_t k_bytes = static_cast<std::size_t>(cfg.kv_heads) * sp.k_block_bytes;
    const std::size_t v_bytes = static_cast<std::size_t>(cfg.kv_heads) * sp.v_block_bytes;
    const std::size_t aux_bytes = static_cast<std::size_t>(cfg.kv_heads) * sp.aux_block_bytes;
    const std::size_t sink_bytes = kv::seal_sink_visit_bytes(cfg);
    const std::size_t win_bytes = kv::seal_win_visit_bytes(cfg);
    const std::size_t tok_elems = static_cast<std::size_t>(cfg.kv_heads) * cfg.head_dim;

    std::vector<int32_t> pages(k_pages);
    for (int p = 0; p < k_pages; ++p) pages[static_cast<std::size_t>(p)] = k_pages - 1 - p;
    DeviceArray<int32_t> block_table(pages);
    DeviceArray<uint16_t> d_k(to_bf16(randn_bf16(rng, k_max_tokens * tok_elems, 0.35)));
    DeviceArray<uint16_t> d_v(to_bf16(randn_bf16(rng, k_max_tokens * tok_elems, 0.35)));
    DeviceArray<uint8_t> ref_ck(k_pages * k_bytes), ref_cv(k_pages * v_bytes),
        ref_ca(k_pages * aux_bytes);
    DeviceArray<uint8_t> pg_ck(k_pages * k_bytes), pg_cv(k_pages * v_bytes),
        pg_ca(k_pages * aux_bytes);
    DeviceArray<uint8_t> sink_k(sink_bytes), sink_v(sink_bytes), win_k(win_bytes), win_v(win_bytes);

    const auto poison_pg = [&] {
        pg_ck.poison(0xff, ctx.stream.get());
        pg_cv.poison(0xff, ctx.stream.get());
        pg_ca.poison(0xff, ctx.stream.get());
    };
    const auto pack_ref = [&](int tokens) {
        ref_ck.poison(0xff, ctx.stream.get());
        ref_cv.poison(0xff, ctx.stream.get());
        ref_ca.poison(0xff, ctx.stream.get());
        attn::pack_kv({.format = fmt, .k = d_k.get(), .v = d_v.get(), .tokens = tokens, .pos0 = 0,
                       .k_cache = ref_ck.get(), .v_cache = ref_cv.get(), .aux_cache = ref_ca.get(),
                       .k_sink = sink_k.get(), .v_sink = sink_v.get(), .k_win = win_k.get(),
                       .v_win = win_v.get(), .shape = shape},
                      ctx.stream.get());
        ctx.sync();
    };
    const auto sink_pages_untouched = [&]() -> bool {
        ctx.sync();
        const auto gk = pg_ck.download();
        const auto gv = pg_cv.download();
        const auto ga = pg_ca.download();
        auto all_ff = [](const std::vector<uint8_t>& buf, int phys, std::size_t bytes) {
            const auto off = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(phys) * bytes);
            return std::all_of(buf.begin() + off, buf.begin() + off + static_cast<std::ptrdiff_t>(bytes),
                               [](uint8_t b) { return b == 0xffu; });
        };
        for (int p = 0; p < k_sink_pages; ++p) {
            const int phys = pages[static_cast<std::size_t>(p)];
            if (!all_ff(gk, phys, k_bytes) || !all_ff(gv, phys, v_bytes) ||
                !all_ff(ga, phys, aux_bytes)) {
                return false;
            }
        }
        return true;
    };
    const auto compare_pages = [&](const std::vector<uint8_t>& rk, const std::vector<uint8_t>& rv,
                                   const std::vector<uint8_t>& ra, int first, int last) -> bool {
        ctx.sync();
        const auto gk = pg_ck.download();
        const auto gv = pg_cv.download();
        const auto ga = pg_ca.download();
        for (int p = first; p < last; ++p) {
            const auto phys = static_cast<std::size_t>(pages[static_cast<std::size_t>(p)]);
            auto eq = [p, phys](const auto& ref, const auto& got, std::size_t bytes) {
                const auto roff = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(p) * bytes);
                const auto goff = static_cast<std::ptrdiff_t>(phys * bytes);
                return std::equal(ref.begin() + roff,
                                  ref.begin() + roff + static_cast<std::ptrdiff_t>(bytes),
                                  got.begin() + goff);
            };
            if (!eq(rk, gk, k_bytes) || !eq(rv, gv, v_bytes) || !eq(ra, ga, aux_bytes)) {
                return false;
            }
        }
        return true;
    };

    bool ok = true;
    const std::array<std::vector<int>, 4> regimes{{
        {77},
        {293},
        {100, 213, 196},
        {93, 250, 300, 362},
    }};
    for (const auto& chunks : regimes) {
        int total = 0;
        for (int c : chunks) total += c;
        pack_ref(total);
        const auto rk = ref_ck.download();
        const auto rv = ref_cv.download();
        const auto ra = ref_ca.download();

        poison_pg();
        int pos = 0;
        for (int c : chunks) {
            attn::pack_kv_paged({.format = fmt, .k = d_k.get() + pos * tok_elems,
                                 .v = d_v.get() + pos * tok_elems, .tokens = c, .pos0 = pos,
                                 .block_table = block_table.get(), .max_pages = k_pages,
                                 .k_cache = pg_ck.get(), .v_cache = pg_cv.get(),
                                 .aux_cache = pg_ca.get(), .k_page_stride_bytes = static_cast<int64_t>(k_bytes),
                                 .v_page_stride_bytes = static_cast<int64_t>(v_bytes),
                                 .aux_page_stride_bytes = static_cast<int64_t>(aux_bytes),
                                 .k_sink = sink_k.get(), .v_sink = sink_v.get(),
                                 .k_win = win_k.get(), .v_win = win_v.get(), .shape = shape},
                                ctx.stream.get());
            pos += c;
        }
        const int last = std::max(k_sink_pages, kv::seal_boundary(total) / attn::k_kv_page_tokens);
        ok &= sink_pages_untouched();
        ok &= compare_pages(rk, rv, ra, k_sink_pages, last);
    }

    pack_ref(k_max_tokens);
    const auto full_rk = ref_ck.download();
    const auto full_rv = ref_cv.download();
    const auto full_ra = ref_ca.download();

    auto run_step = [&](int seq_pos, int acc) {
        DeviceArray<SlotInput> slots(std::vector<SlotInput>{{.slot_id = 0, .seq_tokens = seq_pos}});
        DeviceArray<int32_t> accepted(std::vector<int32_t>{acc});
        attn::SealStepSlots step{};
        step.format = fmt;
        step.full_visits = 1;
        step.slots_dev = slots.get();
        step.slot_accepted_dev = accepted.get();
        step.bucket_slots = 1;
        step.block_tables = block_table.get();
        step.max_pages_per_slot = k_pages;
        step.k_cache[0] = pg_ck.get();
        step.v_cache[0] = pg_cv.get();
        step.aux_cache[0] = pg_ca.get();
        step.k_page_stride_bytes = static_cast<int64_t>(k_bytes);
        step.v_page_stride_bytes = static_cast<int64_t>(v_bytes);
        step.aux_page_stride_bytes = static_cast<int64_t>(aux_bytes);
        step.k_win_base[0] = win_k.get();
        step.v_win_base[0] = win_v.get();
        step.win_slot_stride_bytes = static_cast<int64_t>(win_bytes);
        step.shape = shape;
        attn::seal_step_slots(step, ctx.stream.get());
    };

    poison_pg();
    run_step(15, 16);
    ok &= sink_pages_untouched();

    constexpr int k_step_tokens = 32;
    constexpr int k_step_pos = k_max_tokens - k_step_tokens;
    pack_ref(k_step_pos);
    poison_pg();
    run_step(k_step_pos, k_step_tokens);
    const int step_first = kv::seal_boundary(k_step_pos) / attn::k_kv_page_tokens;
    const int step_last = kv::seal_boundary(k_max_tokens) / attn::k_kv_page_tokens;
    ok &= sink_pages_untouched();
    ok &= (step_last - step_first == 2) &&
          compare_pages(full_rk, full_rv, full_ra, step_first, step_last);
    std::printf("%s inkling2_paged_seal_regime_sweep[%s]\n", ok ? "PASS" : "FAIL",
                kv::name_of(fmt).data());
    return ok;
}

bool test_gqa_paged_fp8_outliers(GpuContext& ctx, Rng& rng) {
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_d = 256;
    constexpr int k_ctx = 128;
    constexpr int k_max_pages = 10;
    const attn::GqaShape shape{k_q_heads, k_kv_heads, k_d};
    const float scale = 1.0f / std::sqrt(static_cast<float>(k_d));
    const std::size_t k_pb = attn::gqa_k_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_d);
    const std::size_t v_pb = attn::gqa_v_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_d);
    const std::size_t a_pb = attn::gqa_aux_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_d);

    auto h_k = randn_bf16(rng, static_cast<std::size_t>(k_ctx * k_kv_heads * k_d), 0.35);
    auto h_v = randn_bf16(rng, static_cast<std::size_t>(k_ctx * k_kv_heads * k_d), 0.35);
    for (int t = 0; t < k_ctx; ++t) {
        for (int h = 0; h < k_kv_heads; ++h) {
            const std::size_t base = static_cast<std::size_t>(t * k_kv_heads + h) * k_d;
            if ((t & 3) == 0) h_k[base + ((t * 11 + h * 17) % k_d)] = (t & 4) ? -1100.0f : 1100.0f;
            if ((t & 3) == 1) h_v[base + ((t * 13 + h * 19) % k_d)] = (t & 4) ? 1100.0f : -1100.0f;
        }
    }
    const auto h_q = randn_bf16(rng, static_cast<std::size_t>(k_q_heads * k_d), 0.25);
    std::vector<int32_t> h_bt(k_max_pages, -1);
    for (int p = 0; p < k_max_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_max_pages - 1 - p;

    DeviceArray<int32_t> d_bt(h_bt);
    DeviceArray<uint16_t> d_k(to_bf16(h_k)), d_v(to_bf16(h_v)), d_q(to_bf16(h_q));
    DeviceArray<uint8_t> d_kc(k_max_pages * k_pb), d_vc(k_max_pages * v_pb), d_ac(k_max_pages * a_pb);
    d_kc.zero(ctx.stream.get()); d_vc.zero(ctx.stream.get()); d_ac.zero(ctx.stream.get());

    attn::GqaPackKvPaged pk{};
    pk.format = kv::Format::fp8;
    pk.k = d_k.get();
    pk.v = d_v.get();
    pk.tokens = k_ctx;
    pk.pos0 = 0;
    pk.block_table = d_bt.get();
    pk.max_pages = k_max_pages;
    pk.k_cache = d_kc.get();
    pk.v_cache = d_vc.get();
    pk.aux_cache = d_ac.get();
    pk.k_page_stride_bytes = static_cast<int64_t>(k_pb);
    pk.v_page_stride_bytes = static_cast<int64_t>(v_pb);
    pk.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
    pk.shape = shape;
    attn::gqa_pack_kv_paged(pk, ctx.stream.get());

    DeviceArray<SlotInput> d_slots(std::vector<SlotInput>{{.slot_id = 0, .seq_tokens = k_ctx - 1, .draft_tokens = 0, .offset_rows = 0}});
    const std::size_t sc_bytes = attn::gqa_decode_paged_scratch_bytes(1, shape);
    DeviceArray<uint8_t> d_sc(std::max<std::size_t>(sc_bytes, 256u));
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_q_heads * k_d));
    attn::GqaDecodePaged dec{};
    dec.q = d_q.get();
    dec.format = kv::Format::fp8;
    dec.k_cache = d_kc.get();
    dec.v_cache = d_vc.get();
    dec.aux_cache = d_ac.get();
    dec.k_page_stride_bytes = static_cast<int64_t>(k_pb);
    dec.v_page_stride_bytes = static_cast<int64_t>(v_pb);
    dec.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
    dec.block_tables = d_bt.get();
    dec.max_pages_per_slot = k_max_pages;
    dec.slots_dev = d_slots.get();
    dec.bucket_slots = 1;
    dec.max_rows = 1;
    dec.scale = scale;
    dec.scratch = d_sc.get();
    dec.scratch_bytes = sc_bytes;
    dec.out = d_out.get();
    dec.shape = shape;
    dec.sms = ctx.facts.sms;
    attn::gqa_decode_paged(dec, ctx.stream.get());
    ctx.sync();

    const auto got = bf16_download(d_out);
    const auto ref = gqa_attention_oracle(h_q, h_k, h_v, {}, k_q_heads, k_kv_heads, k_d, k_ctx, scale);
    double num = 0.0, den = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = got[i], r = ref[i], d = g - r;
        num += d * d; den += r * r; dot += g * r; ng += g * g; nr += r * r;
    }
    const double rel = std::sqrt(num / std::max(den, 1e-18));
    const double cos = dot / std::max(std::sqrt(ng * nr), 1e-18);
    const bool ok = (cos > 0.999) && (rel < 0.03);
    std::printf("%s gqa_paged_fp8_outliers(+-1100): rel=%.5f cos=%.6f\n", ok ? "PASS" : "FAIL", rel, cos);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    bool run_bench = (std::getenv("SEPPIA_PAGED_ATTN_BENCH") != nullptr);
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
        if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    }
    return seppia::test::run("kernels_paged_attn", [run_bench, fast] {
        GpuContext ctx;
        Rng rng(20261216ULL);
        if (run_bench) {
            bench_gqa_decode_paged_cold_l2(ctx, rng);
            return;
        }
        bool ok = true;
        ok &= test_patch_block_tables(ctx);
        const std::vector<kv::Format> qwen4_formats =
            fast ? std::vector<kv::Format>{kv::Format::bf16}
                 : std::vector<kv::Format>{kv::Format::bf16, kv::Format::fp8, kv::Format::int8,
                                           kv::Format::seal4, kv::Format::seal42,
                                           kv::Format::seal3, kv::Format::seal2};
        for (kv::Format fmt : qwen4_formats) {
            ok &= test_gqa_paged_decode_and_prefill(ctx, rng, fmt);
        }
        if (!fast) {
            for (kv::Format fmt :
                 {kv::Format::seal2, kv::Format::seal42, kv::Format::seal3, kv::Format::seal4}) {
                ok &= test_gqa_paged_seal_regime_sweep(ctx, rng, fmt);
                ok &= test_inkling2_paged_seal_regime_sweep(ctx, rng, fmt);
            }
            for (kv::Format fmt : qwen4_formats) {
                ok &= test_gqa_solo_paged_parity(ctx, rng, fmt);
            }
        }
        for (kv::Format fmt : qwen4_formats) {
            ok &= test_gqa_solo_vs_batch_paged_parity(ctx, rng, fmt);
        }
        ok &= test_qsa_index_select_paged_tc_parity(ctx, rng);
        ok &= test_gdn_slots_parity_and_deferred_commit(ctx, rng);
        ok &= test_inkling2_decode_paged_smem_alignment(ctx, rng);
        ok &= test_inkling2_decode_paged_multirow_and_lb_parity(ctx, rng);
        for (kv::Format fmt : qwen4_formats) {
            ok &= test_gqa_paged_tree_mask_and_compact(ctx, rng, fmt);
        }
        ok &= test_gqa_paged_fp8_outliers(ctx, rng);
        ok &= test_gqa_paged_fail_closed_unsupported(ctx);
        SEPPIA_TEST_CHECK(ok);
    });
}
