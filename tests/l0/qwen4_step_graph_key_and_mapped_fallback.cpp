#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/l2_window.h"
#include "core/perf.h"
#include "core/stream.h"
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
    ok &= (q4::pick_step_row_bucket(48, k_24g) == 32);
    ok &= (q4::pick_step_row_bucket(40, k_48g) == 48);
    ok &= (q4::pick_step_row_bucket(60, k_48g) == 64);

    model::GraphCache<q4::StepGraphKey, std::monostate, q4::k_step_graph_cache_cap> cache;
    DeviceArray<int64_t> d_pos(std::vector<int64_t>(2, 0));
    DeviceArray<q4k::SoloStepArgs> d_args(std::vector<q4k::SoloStepArgs>(1));

    const std::vector<q4::StepGraphKey> keys = {
        {1, q4::StepHeadKind::pruned_argmax, q4::StepKind::linear_decode, 0},
        {1, q4::StepHeadKind::pruned_argmax, q4::StepKind::linear_decode, q4::k_step_flag_paged},
        {8, q4::StepHeadKind::pruned_argmax, q4::StepKind::solo_drafter_mega, 0},
        {8, q4::StepHeadKind::pruned_topk, q4::StepKind::solo_verify_only, q4::k_step_flag_cvec_steer},
        {16, q4::StepHeadKind::pruned_argmax, q4::StepKind::batch_verify, q4::k_step_flag_paged},
        {20, q4::StepHeadKind::dense_logits, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_has_modifiers)},
        {20, q4::StepHeadKind::dense_logits, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_has_modifiers |
                              q4::k_step_flag_has_bitmask)},
        {32, q4::StepHeadKind::dense_logits, q4::StepKind::batch_verify,
         static_cast<uint8_t>(q4::k_step_flag_paged | q4::k_step_flag_cvec_steer)},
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

}  // namespace

int main() {
    GpuContext ctx;
    bool ok = true;
    ok &= test_step_graph_key_and_buckets(ctx);
    ok &= test_mapped_and_fallback_io(ctx);
    ok &= test_mask_inactive_router_rows(ctx);
    return ok ? 0 : 1;
}
