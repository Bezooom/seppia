#include "kernels/dense/mix_device.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

template <int Ns, int Q, bool HasOutBf16, bool HasOutF32>
__device__ __forceinline__ void mix_prefill_one(const MixKernelArgs& a, int m,
                                                const float* const (&bp)[Ns > 1 ? Ns - 1 : 1],
                                                uint64_t pol_first, float* red2, float* red3) {
    constexpr bool k_skip = (Ns == 1 && Q == 1);
    constexpr int k_nv = Ns + Q * Ns;
    constexpr bool k_evict_out_f32 = HasOutF32 && (Q >= 3);
    const int t = static_cast<int>(threadIdx.x);
    const int ch = 4 * t;
    const std::size_t row = static_cast<std::size_t>(m) * k_h;

    float4 s[Ns];
#pragma unroll
    for (int i = 0; i < Ns - 1; ++i) {
        s[i] = u4_to_f4(l2::ld_stream_256b<l2::Evict::none>(bp[i] + row + ch, 0));
    }
    float4 nw = a.base ? u4_to_f4(l2::ld_stream_256b<l2::Evict::none>(a.base + row + ch, 0))
                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (a.write) {
        const float4 y =
            u4_to_f4(l2::ld_stream_256b<l2::Evict::first>(a.write + row + ch, pol_first));
        nw = a.base ? make_float4(nw.x + y.x, nw.y + y.y, nw.z + y.z, nw.w + y.w) : y;
    }
    if (a.partial) *reinterpret_cast<float4*>(a.partial + row + ch) = nw;

    if constexpr (k_skip) {
        if constexpr (HasOutF32) *reinterpret_cast<float4*>(a.out_f32 + row + ch) = nw;
        if constexpr (HasOutBf16) {
            float ss[1] = {sumsq4(nw)};
            mix_sum_part<k_ref_w>(ss, red3, 0);
            mix_sum_total<1>(ss, red3);
            const float rinv = rsqrtf(ss[0] / k_h + k_eps);
            const float4 g = __ldg(reinterpret_cast<const float4*>(a.norm_w + ch));
            const float4 n = scale4(nw, rinv);
            store_bf16x4(a.out_bf16 + row + ch,
                         make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w));
        }
        return;
    } else {
        s[Ns - 1] = nw;
        float p[k_nv];
#pragma unroll
        for (int i = 0; i < Ns; ++i) p[i] = dot4(s[i], s[i]);
#pragma unroll
        for (int j = 0; j < Q; ++j) {
            const float4 qj = __ldg(
                reinterpret_cast<const float4*>(a.queries + static_cast<std::size_t>(j) * k_h + ch));
#pragma unroll
            for (int i = 0; i < Ns; ++i) p[Ns + j * Ns + i] = dot4(qj, s[i]);
        }
        mix_sum_part<k_ref_w>(p, red2, 0);
        float v[k_nv];
        mix_sum_total<k_nv>(v, red2);

        float rinv[Ns];
#pragma unroll
        for (int i = 0; i < Ns; ++i) {
            rinv[i] = rsqrtf(v[i] / k_h + k_eps);
            s[i] = scale4(s[i], rinv[i]);
        }
        float4 mixed[HasOutBf16 ? Q : 1];
#pragma unroll
        for (int j = 0; j < Q; ++j) {
            float pr[Ns];
            softmax_weights<Ns>(v + Ns + j * Ns, rinv, pr);
            float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < Ns; ++i) {
                o = make_float4(o.x + pr[i] * s[i].x, o.y + pr[i] * s[i].y,
                                o.z + pr[i] * s[i].z, o.w + pr[i] * s[i].w);
            }
            if constexpr (HasOutBf16) mixed[j] = o;
            if constexpr (HasOutF32) {
                float* dst = a.out_f32 + static_cast<std::size_t>(j) * a.m * k_h + row + ch;
                if constexpr (!HasOutBf16 && k_evict_out_f32) {
                    const uint4 u = make_uint4(__float_as_uint(o.x), __float_as_uint(o.y),
                                               __float_as_uint(o.z), __float_as_uint(o.w));
                    l2::st16<l2::Evict::first>(dst, u, pol_first);
                } else {
                    *reinterpret_cast<float4*>(dst) = o;
                }
            }
        }
        if constexpr (HasOutBf16) {
            float ps[Q];
#pragma unroll
            for (int j = 0; j < Q; ++j) ps[j] = sumsq4(mixed[j]);
            mix_sum_part<k_ref_w>(ps, red3, 0);
            float ms[Q];
            mix_sum_total<Q>(ms, red3);
#pragma unroll
            for (int j = 0; j < Q; ++j) {
                const float r = rsqrtf(ms[j] / k_h + k_eps);
                const float4 g = __ldg(
                    reinterpret_cast<const float4*>(a.norm_w + static_cast<std::size_t>(j) * k_h + ch));
                const float4 n = scale4(mixed[j], r);
                store_bf16x4(
                    a.out_bf16 + static_cast<std::size_t>(j) * a.m * k_h + row + ch,
                    make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w));
            }
        }
    }
}

template <int Ns, int Q, bool HasOutBf16, bool HasOutF32>
__global__ void __launch_bounds__(k_mix_t_pf) mix_prefill_kernel(MixKernelArgs a) {
    constexpr bool k_skip = (Ns == 1 && Q == 1);
    constexpr int k_nv = Ns + Q * Ns;
    __shared__ float red2[k_skip ? 1 : k_ref_w * block_sum_slots<k_nv>()];
    __shared__ float red3[HasOutBf16 ? k_ref_w * block_sum_slots<Q>() : 1];
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const float* bp[Ns > 1 ? Ns - 1 : 1];
#pragma unroll
    for (int i = 0; i < Ns - 1; ++i) bp[i] = a.blocks[i];
    const int m = static_cast<int>(blockIdx.x);
    if (m < a.m) {
        mix_prefill_one<Ns, Q, HasOutBf16, HasOutF32>(a, m, bp, pol_first, red2, red3);
    }
}

template <int Ns, int Q>
__global__ void __launch_bounds__(k_mix_t_pf) mix_pair_prefill_kernel(MixKernelArgs a, MixKernelArgs b) {
    __shared__ float red2[k_ref_w * 32];
    __shared__ float red3[1];
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const float* bpa[Ns > 1 ? Ns - 1 : 1];
#pragma unroll
    for (int i = 0; i < Ns - 1; ++i) bpa[i] = a.blocks[i];
    const float* bpb[1] = {b.blocks[0]};
    const int idx = static_cast<int>(blockIdx.x);
    if (idx < a.m) {
        mix_prefill_one<Ns, Q, false, true>(a, idx, bpa, pol_first, red2, red3);
    } else if (idx < 2 * a.m) {
        mix_prefill_one<2, 4, false, true>(b, idx - a.m, bpb, pol_first, red2, red3);
    }
}

template <int Ns, int Q, bool HasCopies, bool HasEdit>
__global__ void __launch_bounds__(k_mix_t_dec) mix_kernel(MixKernelArgs a) {
    __shared__ float red1[HasEdit ? k_ref_w * block_sum_slots<2>() : 1];
    __shared__ float red2[k_ref_w * block_sum_slots<Ns + Q * Ns>()];
    __shared__ float red3[k_ref_w * block_sum_slots<Q>()];
    mix_token<k_mix_t_dec, Ns, Q, HasCopies, HasEdit, true, false, true>(
        a, static_cast<int>(blockIdx.x), red1, red2, red3);
}

template <int Ns, int Q>
__global__ void __launch_bounds__(k_mix_t_dec) mix_pair_kernel(MixKernelArgs a, MixKernelArgs b) {
    __shared__ float red1[k_ref_w * block_sum_slots<2>()];
    __shared__ float red2[k_ref_w * 32];
    __shared__ float red3[k_ref_w * k_max_mix_queries];
    if (static_cast<int>(blockIdx.x) < a.m) {
        mix_token<k_mix_t_dec, Ns, Q, false, true, false, false, true>(
            a, static_cast<int>(blockIdx.x), red1, red2, red3);
    } else {
        mix_token<k_mix_t_dec, 2, 4, false, true, false, false, true>(
            b, static_cast<int>(blockIdx.x) - a.m, red1, red2, red3);
    }
}

template <int Cl, int M, l2::Evict Evict>
__global__ void __launch_bounds__(k_l2_nt, 2)
router_fast_kernel(RouterL2Args rt, uint32_t* __restrict__ cnt_rt) {
    static_assert(Cl == 64 || Cl == 128);
    constexpr int k_rpc = k_experts / Cl;

    __shared__ float red[k_l2_nw * 32];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int col = t * 8;
    const int e0 = rank * k_rpc;
    const uint64_t wpol = l2::policy<Evict>();

    uint4 wv[k_rpc];
    prefetch_router_weights<k_rpc, Evict>(rt.w, e0, col, wpol, wv);

    pdl_wait_fenced(rt.zero_opaque);

    router_dot_finish<Cl, M, false>(rt, rank, rt.x, wv, red, cnt_rt, s_last, nullptr);
}

template <int Ns, int Cl, int M, l2::Evict Evict>
__global__ void __launch_bounds__(k_l2_nt, 1)
mix_router_local_kernel(MixKernelArgs ma, RouterL2Args rt, uint32_t* __restrict__ counters) {
    constexpr int k_rpc = k_experts / Cl;
    __shared__ __align__(16) __nv_bfloat16 sx[M][k_h];
    __shared__ union {
        MixSmem<block_sum_slots<Ns + Ns>(), block_sum_slots<1>()> mix;
        RouterSmem rt;
    } smem;

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int col = t * 8;
    const int e0 = rank * k_rpc;
    const uint64_t wpol = l2::policy<Evict>();
    uint32_t* cnt_rt = counters + mix_router_counter_slot<Cl>();

    uint4 wv[k_rpc];
    prefetch_router_weights<k_rpc, Evict>(rt.w, e0, col, wpol, wv);

#pragma unroll
    for (int m = 0; m < M; ++m) {
        if (m > 0) __syncthreads();
        mix_token<k_l2_nt, Ns, 1, false, false, true, false, false, true>(
            ma, m, smem.mix.red1, smem.mix.red2, smem.mix.red3, nullptr, 0, 1, rank == 0, sx[m],
            nullptr);
    }
    __syncthreads();

    router_dot_finish<Cl, M, false>(rt, rank, &sx[0][0], wv, smem.rt.red, cnt_rt, smem.rt.s_last,
                                    nullptr);
}

template <int Ns, int Cl, int M, bool HasCopies, l2::Evict Evict>
__global__ void __launch_bounds__(k_l2_nt, (Cl == 32 && M == 8) ? 1 : 2)
mix_router_kernel(MixKernelArgs ma, RouterL2Args rt, uint32_t* __restrict__ counters) {
    constexpr int k_rpc = k_experts / Cl;
    __shared__ union {
        MixSmem<block_sum_slots<Ns + Ns>(), block_sum_slots<1>()> mix;
        RouterSmem rt;
    } smem;

    const int bid = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    uint32_t* cnt_prod = counters + 32;
    uint32_t* cnt_rt = counters + mix_router_counter_slot<Cl>();

    if (bid < M) {
        mix_token<k_l2_nt, Ns, 1, HasCopies, false, true, false, false>(
            ma, bid, smem.mix.red1, smem.mix.red2, smem.mix.red3);
        release_prod_counter(cnt_prod);
        return;
    }

    const int rank = bid - M;
    const int col = t * 8;
    const int e0 = rank * k_rpc;
    const uint64_t wpol = l2::policy<Evict>();

    uint4 wv[k_rpc];
    prefetch_router_weights<k_rpc, Evict>(rt.w, e0, col, wpol, wv);

    wait_producers(cnt_prod, static_cast<uint32_t>(M));
    router_dot_finish<Cl, M, true>(rt, rank, rt.x, wv, smem.rt.red, cnt_rt, smem.rt.s_last, cnt_prod);
}

template <int Ns, int Q>
void launch_mix_ns_q(int m, const MixKernelArgs& a, bool use_pdl, Stream stream) {
    const bool has_copies = a.copies[0].dst != nullptr || a.copies[1].dst != nullptr;
    const bool has_edit = has_visit_edit(a.visit);
    if (m > k_max_decode_m && !has_copies && !has_edit && !a.new_bf16 && !a.out_copy) {
        dispatch_bool(a.out_bf16 != nullptr, [&](auto bf16_t) {
            dispatch_bool(a.out_f32 != nullptr, [&](auto f32_t) {
                launch_dense(mix_prefill_kernel<Ns, Q, decltype(bf16_t)::value, decltype(f32_t)::value>,
                             dim3(static_cast<unsigned>(m)), k_mix_t_pf, 0, 1, false, false, stream, a);
            });
        });
        return;
    }
    dispatch_bool(has_copies, [&](auto c_tag) {
        dispatch_bool(has_edit, [&](auto e_tag) {
            launch_dense(mix_kernel<Ns, Q, decltype(c_tag)::value, decltype(e_tag)::value>,
                         dim3(static_cast<unsigned>(m)), k_mix_t_dec, 0, 1, false, use_pdl, stream,
                         a);
        });
    });
}

template <int Ns>
void launch_pair_q(int q, int m, const MixKernelArgs& a, const MixKernelArgs& b, bool use_pdl,
                   Stream stream) {
    SEPPIA_CHECK(q == 1 || q == 3, "dense::mix_pair: primary queries_count must be 1 or 3");
    const bool pf = m > k_max_decode_m && !has_visit_edit(a.visit) && !has_visit_edit(b.visit) &&
                    !a.new_bf16 && !b.new_bf16 && !a.out_copy && !b.out_copy &&
                    !a.out_bf16 && !b.out_bf16 && a.out_f32 && b.out_f32;
    dispatch_bool(q == 1, [&](auto q1_c) {
        constexpr int k_q = decltype(q1_c)::value ? 1 : 3;
        if (pf) {
            launch_dense(mix_pair_prefill_kernel<Ns, k_q>, dim3(static_cast<unsigned>(2 * m)),
                         k_mix_t_pf, 0, 1, false, false, stream, a, b);
        } else {
            launch_dense(mix_pair_kernel<Ns, k_q>, dim3(static_cast<unsigned>(2 * m)), k_mix_t_dec,
                         0, 1, false, use_pdl, stream, a, b);
        }
    });
}

template <int Ns, int M, bool HasCopies, l2::Evict Evict>
void launch_mix_router_cl(int sms, const MixKernelArgs& ma, const RouterL2Args& rt,
                          uint32_t* counters, bool use_pdl, Stream stream) {
    auto go = [&](auto cl_c) {
        constexpr int k_cl = decltype(cl_c)::value;
        if constexpr (M <= 2 && !HasCopies) {
            launch_dense(mix_router_local_kernel<Ns, k_cl, M, Evict>,
                         dim3(static_cast<unsigned>(k_cl)), k_l2_nt, 0, 1, false, use_pdl, stream,
                         ma, rt, counters);
        } else {
            launch_dense(mix_router_kernel<Ns, k_cl, M, HasCopies, Evict>,
                         dim3(static_cast<unsigned>(M + k_cl)), k_l2_nt, 0, 1, false, use_pdl,
                         stream, ma, rt, counters);
        }
    };
    if constexpr (M <= 2 && !HasCopies) {
        (void)sms;
        go(std::integral_constant<int, 32>{});
    } else {
        if (sms >= 160) go(std::integral_constant<int, 128>{});
        else go(std::integral_constant<int, 32>{});
    }
}

template <int M, l2::Evict Evict>
void launch_mix_router_m(int ns, int sms, const MixKernelArgs& ma, const RouterL2Args& rt,
                         uint32_t* counters, bool use_pdl, Stream stream) {
    const bool has_copies = ma.copies[0].dst != nullptr || ma.copies[1].dst != nullptr;
    dispatch_bool(has_copies, [&](auto hc_c) {
        dispatch_ns(ns, "dense::mix_router: invalid nblocks", [&](auto ns_c) {
            launch_mix_router_cl<decltype(ns_c)::value, M, decltype(hc_c)::value, Evict>(
                sms, ma, rt, counters, use_pdl, stream);
        });
    });
}

template <int M, l2::Evict Evict>
void launch_router_fast_l2_impl(const RouterL2Args& rt, uint32_t* counters, int sms, bool use_pdl,
                                Stream stream) {
    auto go = [&](auto cl_c) {
        constexpr int k_cl = decltype(cl_c)::value;
        launch_dense(router_fast_kernel<k_cl, M, Evict>, dim3(static_cast<unsigned>(k_cl)), k_l2_nt,
                     0, 1, false, use_pdl, stream, rt, counters + router_counter_slot<k_cl>());
    };
    if (sms > k_experts) go(std::integral_constant<int, 128>{});
    else go(std::integral_constant<int, 64>{});
}

}  // namespace

namespace detail {

MixKernelArgs validate_mix_args(const Mix& p) {
    SEPPIA_CHECK(p.base || p.write, "dense::mix: requires base and/or write");
    SEPPIA_CHECK(p.m >= 1, "dense::mix: m must be >= 1");
    SEPPIA_CHECK(p.nblocks >= 0 && p.nblocks <= k_max_mix_blocks, "dense::mix: nblocks in 0..5");
    SEPPIA_CHECK(p.nblocks == 0 || p.blocks != nullptr, "dense::mix: blocks required");
    SEPPIA_CHECK(p.queries_count >= 1 && p.queries_count <= k_max_mix_queries,
                 "dense::mix: queries_count in 1..4");

    MixKernelArgs a{};
    a.blocks = p.nblocks > 0 ? p.blocks : nullptr;
    a.base = p.base;
    a.write = p.write;
    a.visit = p.visit;
    if (a.visit.has_ablation()) {
        SEPPIA_CHECK(a.visit.ablation_dir != nullptr && a.visit.ablation_params != nullptr,
                     "dense::mix: ablation requires ablation_dir and ablation_params");
        if (a.visit.ablation == edit::AblationKind::detected) {
            SEPPIA_CHECK(a.visit.ablation_detector != nullptr,
                         "dense::mix: detected ablation requires ablation_detector");
        }
    }
    a.partial = p.partial_out;
    const bool skip = (p.nblocks == 0 && p.queries_count == 1);
    a.queries = p.queries;
    SEPPIA_CHECK(skip || a.queries != nullptr, "dense::mix: queries required");
    a.out_f32 = p.out_f32;
    a.out_bf16 = static_cast<__nv_bfloat16*>(p.out_bf16);
    a.norm_w = a.out_bf16 ? p.norm_w : nullptr;
    SEPPIA_CHECK(!a.out_bf16 || a.norm_w != nullptr, "dense::mix: norm_w required with out_bf16");
    a.new_bf16 = static_cast<__nv_bfloat16*>(p.new_bf16);
    a.new_bf16_stride = p.new_bf16_stride;
    a.out_copy = static_cast<__nv_bfloat16*>(p.out_copy);
    a.out_copy_stride = p.out_copy_stride;
    SEPPIA_CHECK((a.new_bf16_stride % 4 == 0) && (a.out_copy_stride % 4 == 0),
                 "dense::mix: bf16 copy strides must be multiples of 4");
    SEPPIA_CHECK(!a.out_copy || (a.out_bf16 && p.queries_count == 1),
                 "dense::mix: out_copy requires out_bf16 and queries_count == 1");
    for (int c = 0; c < 2; ++c) {
        a.copies[c] = p.copies[c];
        SEPPIA_CHECK(!a.copies[c].dst ||
                         (a.copies[c].src && (a.copies[c].cols % 4 == 0) &&
                          (a.copies[c].src_stride % 4 == 0) && (a.copies[c].dst_stride % 4 == 0)),
                     "dense::mix: row copies require 16-byte alignment");
    }
    SEPPIA_CHECK(a.out_f32 || a.out_bf16 || a.partial || a.new_bf16, "dense::mix: no output");
    a.m = p.m;
    a.zero_opaque = 0u;
    return a;
}

void launch_router_fast_l2(const Router& args, int sms, bool use_pdl, bool use_l2, Stream stream) {
    const RouterL2Args rt = make_router_l2_args(args);
    uint32_t* counters = args.workspace.counters;
    dispatch_m(args.m, "dense::router: m must be in 1..8", [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            launch_router_fast_l2_impl<decltype(mc)::value, decltype(ev_c)::value>(
                rt, counters, sms, use_pdl, stream);
        });
    });
}

}  // namespace detail

void mix(const Mix& args, const gpu::Paths& paths, Stream stream) {
    const MixKernelArgs a = validate_mix_args(args);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    dispatch_ns(args.nblocks + 1, "dense::mix: invalid nblocks", [&](auto ns_c) {
        dispatch_m<1, 4>(args.queries_count, "dense::mix: queries_count must be in 1..4",
                         [&](auto q_c) {
                             launch_mix_ns_q<decltype(ns_c)::value, decltype(q_c)::value>(
                                 args.m, a, use_pdl, stream);
                         });
    });
}

void mix_pair(const Mix& primary, const Mix& msg, const gpu::Paths& paths, Stream stream) {
    const MixKernelArgs a = validate_mix_args(primary);
    const MixKernelArgs b = validate_mix_args(msg);
    SEPPIA_CHECK(msg.nblocks == 1 && msg.queries_count == 4,
                 "dense::mix_pair: msg must have nblocks == 1 and queries_count == 4");
    SEPPIA_CHECK(primary.m == msg.m, "dense::mix_pair: primary.m must equal msg.m");
    SEPPIA_CHECK(!a.copies[0].dst && !a.copies[1].dst && !b.copies[0].dst && !b.copies[1].dst,
                 "dense::mix_pair: row copies not allowed");
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    dispatch_ns(primary.nblocks + 1, "dense::mix_pair: primary nblocks must be in 1..4", [&](auto ns_c) {
        constexpr int k_ns = decltype(ns_c)::value;
        if constexpr (k_ns >= 2 && k_ns <= 5) launch_pair_q<k_ns>(primary.queries_count, primary.m, a, b, use_pdl, stream);
        else SEPPIA_CHECK(false, "dense::mix_pair: primary nblocks must be in 1..4");
    });
}

void mix_router(const Mix& mix_args, const Router& router_args, const gpu::Facts& facts,
                const gpu::Paths& paths, Stream stream) {
    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);
    const bool has_edit = mix_args.visit.has_ablation() || mix_args.visit.has_steer();
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && is_fast_m(mix_args.m) && !has_edit &&
        mix_args.m == router_args.m && mix_args.queries_count == 1 &&
        mix_args.out_bf16 != nullptr && mix_args.out_bf16 == router_args.x_bf16 &&
        facts.sms >= mix_args.m + 32 &&
        router_args.workspace.scratch != nullptr &&
        router_args.workspace.scratch_bytes >= router_logits_bytes(mix_args.m) &&
        router_args.workspace.counters != nullptr &&
        router_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix(mix_args, paths, stream);
        router(router_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(mix_args);
    const RouterL2Args rt = make_router_l2_args(router_args);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int ns = mix_args.nblocks + 1;
    uint32_t* counters = router_args.workspace.counters;
    dispatch_fast_m(mix_args.m, [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            launch_mix_router_m<decltype(mc)::value, decltype(ev_c)::value>(
                ns, facts.sms, ma, rt, counters, use_pdl, stream);
        });
    });
}

}  // namespace seppia::kernels::dense
