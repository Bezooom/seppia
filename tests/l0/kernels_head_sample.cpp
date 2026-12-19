#include "test_gpu_utils.h"

#include "kernels/head/head.h"
#include "models/common/sampler.h"
#include "models/common/spec/round.h"
#include "models/inkling2/arch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace head = seppia::kernels::head;

namespace {

constexpr int k_vocab = seppia::models::inkling2::k_vocab_unpadded;
constexpr int k_vocab_stride = seppia::models::inkling2::k_vocab_padded;

struct HeadWs {
    DeviceArray<uint8_t> scratch;
    DeviceArray<uint32_t> counters;

    explicit HeadWs(int max_m) {
        const head::WorkspaceBytes wb = head::workspace_bytes(max_m);
        scratch = DeviceArray<uint8_t>(wb.scratch_bytes);
        counters = DeviceArray<uint32_t>(wb.counter_bytes / sizeof(uint32_t));
    }

    head::Workspace view() {
        return {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    }
};

struct VerifyWs {
    DeviceArray<float> probs;
    DeviceArray<float> resid;

    VerifyWs(int max_m, int vocab)
        : probs(head::verify_probs_bytes(max_m, vocab) / sizeof(float)),
          resid(head::verify_resid_bytes(vocab) / sizeof(float)) {}

    head::VerifyScratch view() { return {probs.get(), resid.get(), nullptr, nullptr}; }
};

struct HistStats {
    double max_z = 0.0;
    int zero_leaks = 0;
};

HistStats hist_z_stats(const std::vector<long>& counts, int trials,
                       const std::vector<double>& ref_p) {
    HistStats st{};
    for (std::size_t i = 0; i < ref_p.size(); ++i) {
        if (ref_p[i] == 0.0 && counts[i] > 0) ++st.zero_leaks;
        if (ref_p[i] > 0.0 && trials > 0) {
            const double freq = static_cast<double>(counts[i]) / trials;
            const double sd = std::sqrt(ref_p[i] * (1.0 - ref_p[i]) / trials + 1e-12);
            st.max_z = std::max(st.max_z, std::fabs(freq - ref_p[i]) / sd);
        }
    }
    return st;
}

int32_t draw_categorical(Rng& rng, const std::vector<double>& probs) {
    double u = rng.uniform();
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (u < probs[i]) return static_cast<int32_t>(i);
        u -= probs[i];
    }
    return static_cast<int32_t>(probs.size() - 1);
}

int32_t draw_sparse(Rng& rng, const int32_t* ids, const float* probs, int k) {
    double u = rng.uniform();
    for (int i = 0; i < k; ++i) {
        if (u < static_cast<double>(probs[i])) return ids[i];
        u -= static_cast<double>(probs[i]);
    }
    return ids[0];
}

std::vector<double> probs_oracle(const float* logits, int n, const head::SamplingParams& p) {
    const float inv_t = 1.0f / p.temperature;
    std::vector<float> z(sz(n));
    for (int i = 0; i < n; ++i) {
        const float sc = p.softcap > 0.0f ? softcap(logits[i], p.softcap) : logits[i];
        z[sz(i)] = sc * inv_t;
    }
    float kth = -INFINITY;
    if (p.top_k > 0 && p.top_k < n) {
        std::vector<float> s(z);
        std::nth_element(s.begin(), s.begin() + (p.top_k - 1), s.end(), std::greater<float>());
        kth = s[sz(p.top_k - 1)];
    }
    double mx = -INFINITY;
    for (float v : z) mx = std::max(mx, static_cast<double>(v));
    std::vector<double> pr(sz(n), 0.0);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (z[sz(i)] >= kth) {
            pr[sz(i)] = std::exp(static_cast<double>(z[sz(i)]) - mx);
            sum += pr[sz(i)];
        }
    }
    for (double& v : pr) v /= sum;
    if (p.top_p < 1.0f) {
        std::vector<int> order(sz(n));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return z[sz(a)] > z[sz(b)]; });
        double cum = 0.0;
        float last = NAN;
        for (int i : order) {
            if (cum > p.top_p && z[sz(i)] != last) {
                pr[sz(i)] = 0.0;
                continue;
            }
            cum += pr[sz(i)];
            last = z[sz(i)];
        }
    }
    if (p.min_p > 0.0f) {
        const float min_z = p.min_p >= 1.0f
                                ? static_cast<float>(mx)
                                : std::min(static_cast<float>(mx) + std::log(p.min_p),
                                           static_cast<float>(mx));
        for (int i = 0; i < n; ++i) {
            if (z[sz(i)] < min_z) pr[sz(i)] = 0.0;
        }
    }
    double kept = 0.0;
    for (double v : pr) kept += v;
    if (kept > 0.0) {
        for (double& v : pr) v /= kept;
    }
    return pr;
}

bool test_argmax(const GpuContext& ctx, Rng& rng) {
    constexpr int rows = 9;
    std::vector<float> l(sz(rows, k_vocab_stride), -100.0f);
    for (int r = 0; r < rows; ++r) {
        for (int v = 0; v < k_vocab; ++v) l[sz(r, k_vocab_stride) + sz(v)] = static_cast<float>(rng.normal() * 2.0);
    }
    l[777] = 50.0f;
    l[123] = 50.0f;
    l[sz(1, k_vocab_stride) + sz(k_vocab - 1)] = 60.0f;
    l[sz(4, k_vocab_stride) + 999] = 40.0f;
    l[sz(4, k_vocab_stride) + 77] = 40.0f;

    DeviceArray<float> dl(l);
    DeviceArray<int32_t> out9(rows), out8(8);
    HeadWs hws(8);
    head::argmax(dl.get(), rows, k_vocab, k_vocab_stride, out9.get(), hws.view(), ctx.stream.get());
    head::argmax(dl.get(), 8, k_vocab, k_vocab_stride, out8.get(), hws.view(), ctx.stream.get());
    ctx.sync();

    const auto g9 = out9.download(), g8 = out8.download();
    bool ok = (g9[0] == 123 && g9[1] == k_vocab - 1 && g9[4] == 77);
    for (int r = 0; r < 8; ++r) ok &= (g8[sz(r)] == g9[sz(r)]);
    std::printf("%s argmax (float4 padded stride, fast vs single-CTA)\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_probs_and_softcap(const GpuContext& ctx, Rng& rng) {
    HeadWs hws(8);
    bool ok = true;
    const head::SamplingParams cases[] = {
        {.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .softcap = 0.0f},
        {.temperature = 0.8f, .top_k = 50, .top_p = 1.0f, .softcap = 0.0f},
        {.temperature = 1.0f, .top_k = 0, .top_p = 0.9f, .softcap = 30.0f},
        {.temperature = 0.7f, .top_k = 40, .top_p = 0.85f, .softcap = 30.0f},
    };
    for (const auto& p : cases) {
        std::vector<float> l = randn(rng, k_vocab, 4.0);
        for (int i = 0; i < 40; ++i) l[rng.next() % k_vocab] = static_cast<float>(12.0 + rng.normal() * 5.0);
        DeviceArray<float> dl(l), dp(k_vocab);
        head::sampling_probs(dl.get(), 1, k_vocab, k_vocab, p, dp.get(), hws.view(), ctx.stream.get());
        ctx.sync();
        const auto got = dp.download();
        const auto ref = probs_oracle(l.data(), k_vocab, p);
        double max_err = 0.0, sum = 0.0;
        std::size_t supp = 0;
        for (int i = 0; i < k_vocab; ++i) {
            max_err = std::max(max_err, std::fabs(got[sz(i)] - ref[sz(i)]));
            sum += got[sz(i)];
            supp += ((got[sz(i)] > 0.0f) != (ref[sz(i)] > 0.0));
        }
        const bool pass = (max_err < 1e-5 && std::fabs(sum - 1.0) < 1e-4 && supp == 0);
        std::printf("%s sampling_probs T=%.2f k=%d p=%.2f cap=%.1f: max_err=%.2e sum=%.6f supp=%zu\n",
                    pass ? "PASS" : "FAIL", p.temperature, p.top_k, p.top_p, p.softcap, max_err, sum, supp);
        ok &= pass;
    }
    return ok;
}

bool test_sample_seed_and_uniform(const GpuContext& ctx, Rng& rng) {
    HeadWs hws(8);
    DeviceArray<float> dl(randn(rng, sz(2, k_vocab_stride), 2.0));
    DeviceArray<int32_t> a(2), b(2), c(2), d(2), e(2);
    head::SamplerRng r1{7, 0}, r2{7, 0}, r3{7, 0}, ru{99, 5};
    const auto ws = hws.view();
    head::argmax(dl.get(), 2, k_vocab, k_vocab_stride, a.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.0f, 0, 1.0f, 30.0f}, r1, b.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {1.0f, 1, 1.0f, 30.0f}, r1, c.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.8f, 40, 0.9f, 30.0f}, r2, d.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.8f, 40, 0.9f, 30.0f}, r3, e.get(), ws, ctx.stream.get());

    constexpr int n_u = 50000;
    DeviceArray<float> du(n_u);
    head::uniform(n_u, ru, du.get(), ctx.stream.get());
    ctx.sync();
    const auto u = du.download();
    double mean = 0.0;
    bool in_range = true;
    for (float v : u) {
        mean += v / n_u;
        in_range &= (v >= 0.0f && v < 1.0f);
    }
    const bool ok = (a.download() == b.download() && a.download() == c.download() &&
                     d.download() == e.download() && r1.counter == 0 && r2.counter == 1 &&
                     ru.counter == 6 && in_range && std::fabs(mean - 0.5) < 0.006);
    std::printf("%s sample greedy/top-1/seed determinism & uniform (mean=%.4f)\n", ok ? "PASS" : "FAIL", mean);
    return ok;
}

bool test_verify_accept(const GpuContext& ctx, Rng& rng, bool fast) {
    constexpr int k_v = 16;
    HeadWs hws(8);
    VerifyWs vws(8, k_v);
    bool ok = true;

    auto run_1tok_trials = [&](const char* tag, int vocab, int full_trials, const DeviceArray<float>& dtgt,
                               const draft::Proposal& prop, const head::SamplingParams& sp,
                               head::SamplerRng sr, VerifyWs& vw, const std::vector<double>& p0,
                               double expect_acc, bool check_zero_leaks, auto&& draw_fn) {
        const int trials = fast ? 16 : full_trials;
        DeviceArray<int32_t> ddraft(1);
        DeviceArray<head::AcceptResult> dout(1);
        draft::Proposal p = prop;
        p.tokens_dev = ddraft.get();
        std::vector<long> counts(sz(vocab), 0);
        int acc_cnt = 0;
        for (int t = 0; t < trials; ++t) {
            const int32_t tok = draw_fn();
            ddraft.upload(std::vector<int32_t>{tok});
            head::verify_accept(dtgt.get(), 2, vocab, vocab, p, sp, sr, vw.view(), dout.get(),
                                hws.view(), ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[0];
            if (res.accepted == 1) { ++acc_cnt; ++counts[sz(tok)]; }
            else { ++counts[sz(res.next)]; }
        }
        const double acc_rate = static_cast<double>(acc_cnt) / trials;
        const double acc_sd = std::sqrt(expect_acc * (1.0 - expect_acc) / trials + 1e-12);
        const HistStats hs = hist_z_stats(counts, trials, p0);
        const bool pass = fast ? (!check_zero_leaks || hs.zero_leaks == 0)
                               : ((!check_zero_leaks || hs.zero_leaks == 0) &&
                                  std::fabs(acc_rate - expect_acc) <= 5.0 * acc_sd + 1e-9 && hs.max_z < 5.0);
        std::printf("%s %s: acc=%.4f (want %.4f) max_z=%.2f leak=%d\n", pass ? "PASS" : "FAIL",
                    tag, acc_rate, expect_acc, hs.max_z, hs.zero_leaks);
        ok &= pass;
    };

    {
        std::vector<float> tgt(4 * k_v, -10.0f);
        tgt[0 * k_v + 3] = 5.0f; tgt[1 * k_v + 7] = 5.0f; tgt[2 * k_v + 2] = 5.0f; tgt[3 * k_v + 9] = 5.0f;
        DeviceArray<float> dtgt(tgt), dlogits(std::vector<float>(3 * k_v, -10.0f));
        DeviceArray<int32_t> ddrafts(std::vector<int32_t>{3, 7, 11}), dcnt(std::vector<int32_t>{3});
        DeviceArray<head::AcceptResult> dout(1);
        head::SamplerRng sr{1, 0};
        for (draft::Mode mode : {draft::Mode::distribution, draft::Mode::greedy_only}) {
            draft::Proposal prop{};
            prop.mode = mode; prop.tokens_dev = ddrafts.get(); prop.count_dev = dcnt.get();
            prop.logits_dev = (mode == draft::Mode::distribution) ? dlogits.get() : nullptr;
            prop.logits_stride_elems = k_v; prop.max_tokens = 3;
            head::verify_accept(dtgt.get(), 4, k_v, k_v, prop, {0.0f, 0, 1.0f, 0.0f}, sr, vws.view(),
                                dout.get(), hws.view(), ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[0];
            ok &= (res.accepted == 2 && res.next == 2);
        }
    }

    {
        const int trials = fast ? 16 : 12000;
        constexpr int32_t d0 = 4;
        std::vector<double> p0(k_v), p1(k_v);
        double s0 = 0.0, s1 = 0.0;
        for (int i = 0; i < k_v; ++i) {
            p0[sz(i)] = (i == 5) ? 0.05 : (0.1 + 0.05 * (i % 4));
            p1[sz(i)] = 0.1 + 0.03 * i;
            s0 += p0[sz(i)]; s1 += p1[sz(i)];
        }
        std::vector<float> tgt(2 * k_v);
        for (int i = 0; i < k_v; ++i) {
            p0[sz(i)] /= s0; p1[sz(i)] /= s1;
            tgt[sz(i)] = static_cast<float>(std::log(p0[sz(i)]));
            tgt[sz(k_v + i)] = static_cast<float>(std::log(p1[sz(i)]));
        }
        DeviceArray<float> dtgt(tgt);
        DeviceArray<int32_t> ddrafts(std::vector<int32_t>{d0});
        DeviceArray<head::AcceptResult> dout(trials);
        draft::Proposal prop{};
        prop.mode = draft::Mode::greedy_only; prop.tokens_dev = ddrafts.get(); prop.max_tokens = 1;
        head::SamplerRng sr{4242, 0};
        for (int t = 0; t < trials; ++t) {
            head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, {1.0f, 0, 1.0f, 0.0f}, sr, vws.view(),
                                dout.get() + t, hws.view(), ctx.stream.get());
        }
        ctx.sync();
        const auto res = dout.download();
        std::vector<long> counts(k_v, 0);
        int acc_cnt = 0;
        for (int t = 0; t < trials; ++t) {
            if (res[sz(t)].accepted == 1) { ++counts[d0]; ++acc_cnt; }
            else { SEPPIA_TEST_CHECK(res[sz(t)].next != d0); ++counts[sz(res[sz(t)].next)]; }
        }
        const double acc_rate = static_cast<double>(acc_cnt) / trials;
        const double acc_sd = std::sqrt(p0[d0] * (1.0 - p0[d0]) / trials);
        const HistStats hs = hist_z_stats(counts, trials, p0);
        const bool pass = fast ? true
                               : (std::fabs(acc_rate - p0[d0]) <= 5.0 * acc_sd + 1e-9 && hs.max_z < 5.0);
        std::printf("%s verify_accept greedy_only point-mass T>0: acc=%.4f (want %.4f) max_z=%.2f\n",
                    pass ? "PASS" : "FAIL", acc_rate, p0[d0], hs.max_z);
        ok &= pass;
    }

    {
        const std::vector<float> tgt = randn(rng, 2 * k_v, 1.2), dlog = randn(rng, k_v, 1.2);
        const head::SamplingParams sp{0.9f, 0, 1.0f, 0.0f};
        const auto p0 = probs_oracle(tgt.data(), k_v, sp), q0 = probs_oracle(dlog.data(), k_v, sp);
        double expect_acc = 0.0;
        for (int i = 0; i < k_v; ++i) expect_acc += std::min(p0[sz(i)], q0[sz(i)]);
        DeviceArray<float> dtgt(tgt), ddlog(dlog);
        draft::Proposal prop{};
        prop.mode = draft::Mode::distribution; prop.logits_dev = ddlog.get();
        prop.logits_stride_elems = k_v; prop.max_tokens = 1;
        run_1tok_trials("verify_accept distribution T>0", k_v, 8000, dtgt, prop, sp, {777, 0},
                        vws, p0, expect_acc, false, [&] { return draw_categorical(rng, q0); });
    }

    {
        constexpr int k_sv = 4096, k_sk = 16, k_stride = head::k_max_sparse_topk;
        const head::SamplingParams sp{1.0f, 20, 0.95f, 0.0f};
        std::vector<float> tgt(2 * k_sv, -20.0f);
        const std::vector<int32_t> hot_ids = {
            5, 19, 102, 511, 1023, 1024, 1500, 2047, 2048, 2600,
            3071, 3072, 3500, 3900, 4000, 4095, 17, 888, 2222, 3333, 77, 1777
        };
        for (std::size_t i = 0; i < hot_ids.size(); ++i) {
            tgt[sz(hot_ids[i])] = 3.5f - 0.14f * static_cast<float>(i);
            tgt[sz(k_sv + hot_ids[i])] = 2.5f - 0.10f * static_cast<float>((i + 5) % hot_ids.size());
        }
        const auto p0 = probs_oracle(tgt.data(), k_sv, sp);
        std::vector<int32_t> s_ids(k_stride, -1);
        std::vector<float> s_probs(k_stride, 0.0f);
        double q_sum = 0.0;
        for (int k = 0; k < k_sk; ++k) {
            s_ids[sz(k)] = (k < 12) ? hot_ids[sz(k)] : (100 + k * 250);
            s_probs[sz(k)] = static_cast<float>(std::exp(2.2 - 0.18 * k));
            q_sum += s_probs[sz(k)];
        }
        std::vector<double> q_full(k_sv, 0.0);
        for (int k = 0; k < k_sk; ++k) {
            s_probs[sz(k)] = static_cast<float>(s_probs[sz(k)] / q_sum);
            q_full[sz(s_ids[sz(k)])] += s_probs[sz(k)];
        }
        double expect_acc = 0.0;
        for (int i = 0; i < k_sv; ++i) expect_acc += std::min(p0[sz(i)], q_full[sz(i)]);

        VerifyWs vws_sp(8, k_sv);
        DeviceArray<float> dtgt(tgt), ds_probs(s_probs);
        DeviceArray<int32_t> ds_ids(s_ids);
        draft::Proposal prop{};
        prop.mode = draft::Mode::greedy_only; prop.max_tokens = 1;
        prop.sparse_ids_dev = ds_ids.get(); prop.sparse_probs_dev = ds_probs.get();
        prop.sparse_stride_elems = k_stride; prop.sparse_k_elems = k_sk;
        run_1tok_trials("verify_accept sparse_distribution T=1.0 top_k=20 top_p=0.95", k_sv, 16000,
                        dtgt, prop, sp, {9911, 0}, vws_sp, p0, expect_acc, true,
                        [&] { return draw_sparse(rng, s_ids.data(), s_probs.data(), k_sk); });

        std::vector<float> tgt4(4 * k_sv, -20.0f), probs4(3 * k_stride, 0.0f);
        std::vector<int32_t> ids4(3 * k_stride, -1), drafts4(3, 0);
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 8; ++k) tgt4[sz(r, k_sv) + sz((r * 1024 + k * 71) % k_sv)] = 4.0f - 0.3f * k;
        }
        for (int r = 0; r < 3; ++r) {
            const auto pr = probs_oracle(tgt4.data() + sz(r, k_sv), k_sv, sp);
            int slot = 0;
            for (int i = 0; i < k_sv && slot < k_stride; ++i) {
                if (pr[sz(i)] > 0.0) {
                    ids4[sz(r, k_stride) + sz(slot)] = i;
                    probs4[sz(r, k_stride) + sz(slot)] = static_cast<float>(pr[sz(i)]);
                    ++slot;
                }
            }
            drafts4[sz(r)] = ids4[sz(r, k_stride)];
        }
        DeviceArray<float> dtgt4(tgt4), dprobs4(probs4);
        DeviceArray<int32_t> dids4(ids4), ddrafts4(drafts4);
        DeviceArray<head::AcceptResult> dout(1);
        draft::Proposal prop4{};
        prop4.mode = draft::Mode::greedy_only; prop4.tokens_dev = ddrafts4.get(); prop4.max_tokens = 3;
        prop4.sparse_ids_dev = dids4.get(); prop4.sparse_probs_dev = dprobs4.get();
        prop4.sparse_stride_elems = k_stride; prop4.sparse_k_elems = 8;
        head::SamplerRng sr4{9911, 0};
        head::verify_accept(dtgt4.get(), 4, k_sv, k_sv, prop4, sp, sr4, vws_sp.view(), dout.get(),
                            hws.view(), ctx.stream.get());
        ctx.sync();
        const auto res4 = dout.download()[0];
        const auto p3 = probs_oracle(tgt4.data() + sz(3, k_sv), k_sv, sp);
        const bool perf_ok = (res4.accepted == 3 && res4.next >= 0 && res4.next < k_sv && p3[sz(res4.next)] > 0.0);
        std::printf("%s verify_accept sparse exact-match 3/3 accept: acc=%d next=%d\n",
                    perf_ok ? "PASS" : "FAIL", res4.accepted, res4.next);
        ok &= perf_ok;
    }

    {
        constexpr int k_elems = 24, k_req = 12;
        const int trials = fast ? 16 : 8000;
        constexpr float k_top_p = 0.85f, k_temp = 0.9f;
        std::vector<int32_t> ids(k_elems);
        std::vector<float> logits(k_elems);
        for (int i = 0; i < k_elems; ++i) {
            ids[sz(i)] = 100 + ((i * 7) % k_elems) * 13;
            logits[sz(i)] = static_cast<float>(rng.normal() * 1.4);
        }
        std::vector<int> order(k_elems);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return logits[sz(a)] != logits[sz(b)] ? (logits[sz(a)] > logits[sz(b)]) : (ids[sz(a)] < ids[sz(b)]);
        });
        std::vector<double> ref_p(k_elems, 0.0);
        double z = 0.0, cdf = 0.0, z2 = 0.0;
        for (int r = 0; r < k_req; ++r) {
            ref_p[sz(r)] = std::exp((logits[sz(order[sz(r)])] - logits[sz(order[0])]) / k_temp);
            z += ref_p[sz(r)];
        }
        for (int r = 0; r < k_req; ++r) {
            ref_p[sz(r)] /= z;
            const bool keep = (r == 0) || (cdf < k_top_p);
            cdf += ref_p[sz(r)];
            if (!keep) ref_p[sz(r)] = 0.0;
            z2 += ref_p[sz(r)];
        }
        for (int r = 0; r < k_req; ++r) ref_p[sz(r)] /= z2;

        DeviceArray<int32_t> dids(ids), dout_tok(1), dsparse_ids(k_elems), dtopk(std::vector<int32_t>{k_req});
        DeviceArray<float> dlogits(logits), dsparse_probs(k_elems), dout_top_p(1),
            dtemp(std::vector<float>{k_temp}), dtopp(std::vector<float>{k_top_p});
        DeviceArray<uint64_t> dseed(1);
        std::vector<long> counts(k_elems, 0);
        bool prob_ok = true;
        for (int t = 0; t < trials; ++t) {
            dseed.upload(std::vector<uint64_t>{static_cast<uint64_t>(t + 1) * 1000003ULL});
            head::sample_sparse_topk(dids.get(), dlogits.get(), k_elems, dtemp.get(), dtopk.get(),
                                     dtopp.get(), dseed.get(), 0, dout_tok.get(), dsparse_ids.get(),
                                     dsparse_probs.get(), ctx.stream.get(), dout_top_p.get());
            ctx.sync();
            if (t == 0) {
                const auto g_ids = dsparse_ids.download();
                const auto g_p = dsparse_probs.download();
                prob_ok &= (std::fabs(dout_top_p.download()[0] - static_cast<float>(ref_p[0])) <= 1e-5f);
                for (int r = 0; r < k_elems; ++r) {
                    const int32_t want = (ref_p[sz(r)] > 0.0) ? ids[sz(order[sz(r)])] : -1;
                    prob_ok &= (g_ids[sz(r)] == want && std::fabs(g_p[sz(r)] - ref_p[sz(r)]) <= 1e-4);
                }
            }
            const int32_t tok = dout_tok.download()[0];
            int found = -1;
            for (int r = 0; r < k_elems; ++r) if (ids[sz(order[sz(r)])] == tok) { found = r; break; }
            if (found < 0 || ref_p[sz(found)] == 0.0) prob_ok = false; else ++counts[sz(found)];
        }
        const HistStats hs = hist_z_stats(counts, trials, ref_p);
        const bool pass = fast ? prob_ok : (prob_ok && hs.max_z < 5.0);
        std::printf("%s sample_sparse_topk T=0.9 top_k=12 top_p=0.85: prob_ok=%d max_z=%.2f\n",
                    pass ? "PASS" : "FAIL", int(prob_ok), hs.max_z);
        ok &= pass;
    }

    {
        constexpr int k_sv = 4096, k_sk = 16, k_sm = 3;
        const int trials = fast ? 16 : 16000;
        std::vector<float> t_logits(sz(k_sm, k_sv), -20.0f);
        const int32_t s0_ids[6] = {12, 513, 1025, 2049, 3073, 4090}, s1_ids[4] = {77, 1111, 2222, 3333};
        const float s0_t[6] = {2.4f, 2.1f, 1.5f, 1.0f, 0.4f, -0.2f},
                    s0_q[6] = {0.42f, 0.28f, 0.14f, 0.09f, 0.05f, 0.02f},
                    s1_t[4] = {2.2f, 1.4f, 0.9f, 0.1f};
        for (int i = 0; i < 6; ++i) t_logits[sz(s0_ids[i])] = s0_t[i];
        for (int i = 0; i < 4; ++i) t_logits[sz(k_sv + s1_ids[i])] = s1_t[i];
        t_logits[sz(2, k_sv) + 888] = 5.0f;

        const head::SamplingParams sp{1.0f, 20, 0.95f, 0.0f};
        const auto p0_ref = probs_oracle(t_logits.data(), k_sv, sp),
                   p1_ref = probs_oracle(t_logits.data() + k_sv, k_sv, sp);
        std::vector<int32_t> sp_ids(2 * k_sk, -1);
        std::vector<float> sp_probs(2 * k_sk, 0.0f);
        for (int i = 0; i < 6; ++i) { sp_ids[sz(i)] = s0_ids[i]; sp_probs[sz(i)] = s0_q[i]; }
        sp_ids[k_sk] = s1_ids[0]; sp_probs[k_sk] = 1.0f;

        DeviceArray<float> d_tlog(t_logits), d_sp_probs(sp_probs);
        DeviceArray<int32_t> d_sp_ids(sp_ids), d_draft(2);
        DeviceArray<head::AcceptResult> d_acc(1);
        HeadWs ws2(k_sm);
        VerifyWs vws2(k_sm, k_sv);
        draft::Proposal prop{};
        prop.mode = draft::Mode::greedy_only; prop.tokens_dev = d_draft.get();
        prop.max_tokens = 2; prop.host_count = 2;
        prop.sparse_ids_dev = d_sp_ids.get(); prop.sparse_probs_dev = d_sp_probs.get();
        prop.sparse_stride_elems = k_sk; prop.sparse_k_elems = k_sk;

        head::SamplerRng sr{77123ULL, 0ULL};
        std::vector<long> cnt0(k_sv, 0), cnt1(k_sv, 0);
        int s1_seen = 0, s1_acc = 0;
        for (int t = 0; t < trials; ++t) {
            const int32_t d0 = draw_sparse(rng, s0_ids, s0_q, 6);
            d_draft.upload(std::vector<int32_t>{d0, s1_ids[0]});
            head::verify_accept(d_tlog.get(), k_sm, k_sv, k_sv, prop, sp, sr, vws2.view(),
                                d_acc.get(), ws2.view(), ctx.stream.get());
            ctx.sync();
            const auto r = d_acc.download()[0];
            ++cnt0[sz(r.accepted >= 1 ? d0 : r.next)];
            if (r.accepted >= 1) {
                ++s1_seen; if (r.accepted >= 2) ++s1_acc;
                ++cnt1[sz(r.accepted >= 2 ? s1_ids[0] : r.next)];
            }
        }
        const HistStats hs0 = hist_z_stats(cnt0, trials, p0_ref), hs1 = hist_z_stats(cnt1, s1_seen, p1_ref);
        const double acc1 = static_cast<double>(s1_acc) / std::max(s1_seen, 1);
        const bool pass = fast ? (hs0.zero_leaks == 0 && hs1.zero_leaks == 0)
                               : (hs0.zero_leaks == 0 && hs1.zero_leaks == 0 && hs0.max_z < 4.5 &&
                                  hs1.max_z < 4.5 && std::fabs(acc1 - p1_ref[sz(s1_ids[0])]) < 0.025);
        std::printf("%s verify_accept mixed sparse+pointmass suffix T=1.0: max_z0=%.2f max_z1=%.2f s1_acc=%.4f(want %.4f) leak=%d\n",
                    pass ? "PASS" : "FAIL", hs0.max_z, hs1.max_z, acc1, p1_ref[sz(s1_ids[0])],
                    hs0.zero_leaks + hs1.zero_leaks);
        ok &= pass;
    }
    return ok;
}

bool test_bitmask_and_softcap(GpuContext& ctx, Rng& rng) {
    constexpr int k_rows = 4, k_bm_vocab = 1003, k_stride = 1024;
    const int words = head::bitmask_words(k_bm_vocab);
    const int bm_stride = head::bitmask_stride_words(k_bm_vocab);
    std::vector<float> h_logits(sz(k_rows, k_stride), 0.0f);
    std::vector<uint32_t> h_mask(sz(k_rows, bm_stride), 0u);
    auto allowed = [&](int r, int v) {
        return ((h_mask[sz(r, bm_stride) + sz(v >> 5)] >> (v & 31)) & 1u) != 0u;
    };

    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_bm_vocab; ++v) h_logits[sz(r, k_stride) + sz(v)] = 50.0f + static_cast<float>(rng.normal());
        if (r == 0) {
            std::fill_n(&h_mask[sz(r, bm_stride)], words, 0xFFFFFFFFu);
        } else {
            for (int id : {(r * 97) % k_bm_vocab, (r * 313 + 17) % k_bm_vocab, k_bm_vocab - 1}) {
                h_mask[sz(r, bm_stride) + sz(id >> 5)] |= (uint32_t{1} << (id & 31));
                h_logits[sz(r, k_stride) + sz(id)] = -5.0f;
            }
        }
    }

    DeviceArray<float> d_logits(h_logits), d_probs(sz(k_rows, k_bm_vocab));
    DeviceArray<uint32_t> d_mask(h_mask);
    head::apply_bitmask(d_logits.get(), d_mask.get(), k_rows, k_bm_vocab, k_stride, bm_stride,
                        ctx.stream.get());
    ctx.sync();

    const auto out_logits = d_logits.download();
    bool mask_exact = true;
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_bm_vocab; ++v) {
            const float got = out_logits[sz(r, k_stride) + sz(v)];
            const bool ok_v = allowed(r, v) ? (got == h_logits[sz(r, k_stride) + sz(v)])
                                            : (std::isinf(got) && got < 0.0f);
            mask_exact &= ok_v;
        }
    }
    std::printf("%s apply_bitmask exact values\n", mask_exact ? "PASS" : "FAIL");

    HeadWs hws(k_rows);
    const head::SamplingParams sp{0.8f, 32, 0.95f, 30.0f};
    head::sampling_probs(d_logits.get(), k_rows, k_bm_vocab, k_stride, sp, d_probs.get(),
                         hws.view(), ctx.stream.get());
    ctx.sync();
    const auto probs = d_probs.download();
    bool probs_ok = true;
    for (int r = 1; r < k_rows; ++r) {
        double sum_a = 0.0;
        for (int v = 0; v < k_bm_vocab; ++v) {
            const float p = probs[sz(r, k_bm_vocab) + sz(v)];
            if (!allowed(r, v) && p != 0.0f) probs_ok = false;
            if (allowed(r, v)) sum_a += p;
        }
        probs_ok &= (std::fabs(sum_a - 1.0) <= 1e-4);
    }
    std::printf("%s apply_bitmask + softcap sampling_probs\n", probs_ok ? "PASS" : "FAIL");

    DeviceArray<int32_t> d_sampled(k_rows);
    head::SamplerRng sr{4242, 0};
    bool sample_ok = true;
    for (int trial = 0; trial < 32; ++trial) {
        head::sample(d_logits.get(), k_rows, k_bm_vocab, k_stride, sp, sr, d_sampled.get(),
                     hws.view(), ctx.stream.get());
        ctx.sync();
        const auto got = d_sampled.download();
        for (int r = 1; r < k_rows; ++r) {
            const int32_t id = got[sz(r)];
            sample_ok &= (id >= 0 && id < k_bm_vocab && allowed(r, id));
        }
    }
    std::printf("%s apply_bitmask + softcap sample (32 trials)\n", sample_ok ? "PASS" : "FAIL");
    return mask_exact && probs_ok && sample_ok;
}

bool test_penalties_bias_and_counts(GpuContext& ctx, Rng& rng) {
    constexpr int k_rows = 4, k_v = 2048, k_stride = 2304;
    std::vector<float> h_orig(sz(k_rows, k_stride), 0.0f);
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_v; ++v) h_orig[sz(r, k_stride) + sz(v)] = static_cast<float>(rng.normal() * 4.0);
    }
    std::vector<uint32_t> h_counts(k_v, 0u);
    h_counts[7] = 1u;
    h_counts[42] = 3u;
    h_counts[1025] = 2u;
    const std::vector<int32_t> h_draft = {42, 99, 42};
    const std::vector<int32_t> inc_toks = {7, 42, 42, 42, 1025, 1025, 500}, dec_toks = {500, 500, 500};

    DeviceArray<uint32_t> d_counts(k_v);
    DeviceArray<int32_t> d_inc(inc_toks), d_dec(dec_toks), d_draft(h_draft);
    head::update_token_counts(d_counts.get(), d_inc.get(), static_cast<int>(inc_toks.size()), 1, k_v, ctx.stream.get());
    head::update_token_counts(d_counts.get(), d_dec.get(), static_cast<int>(dec_toks.size()), -1, k_v, ctx.stream.get());
    ctx.sync();
    const bool counts_ok = (d_counts.download() == h_counts);
    std::printf("%s update_token_counts inc/dec/clamp\n", counts_ok ? "PASS" : "FAIL");

    DeviceArray<float> d_logits(h_orig);
    const head::PenaltyParams pp{0.8f, 0.4f, 1.25f};
    const std::vector<int32_t> bias_ids = {0, 42, 777};
    const std::vector<float> bias_vals = {-100.0f, 3.5f, 100.0f};
    DeviceArray<int32_t> d_bids(bias_ids);
    DeviceArray<float> d_bvals(bias_vals);
    head::apply_penalties(d_logits.get(), d_counts.get(), d_draft.get(), k_rows, k_v, k_stride, pp, ctx.stream.get());
    head::apply_logit_bias(d_logits.get(), d_bids.get(), d_bvals.get(),
                           static_cast<int>(bias_ids.size()), k_rows, k_v, k_stride, ctx.stream.get());
    ctx.sync();
    const auto got_logits = d_logits.download();
    bool math_ok = true;
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_v; ++v) {
            float ref = h_orig[sz(r, k_stride) + sz(v)];
            int c = static_cast<int>(h_counts[sz(v)]);
            for (int j = 0; j < r; ++j) c += (h_draft[sz(j)] == v);
            if (c > 0) {
                ref = (ref > 0.0f ? ref / pp.repeat : ref * pp.repeat) - pp.frequency * c - pp.presence;
            }
            for (std::size_t bi = 0; bi < bias_ids.size(); ++bi) if (bias_ids[bi] == v) ref += bias_vals[bi];
            math_ok &= (std::fabs(got_logits[sz(r, k_stride) + sz(v)] - ref) <= 1e-5f);
        }
    }
    std::printf("%s apply_penalties + apply_logit_bias exact oracle\n", math_ok ? "PASS" : "FAIL");

    HeadWs hws(k_rows);
    DeviceArray<float> d_spec_logits(h_orig), d_spec_probs(sz(k_rows, k_v));
    const head::SamplingParams sp{0.9f, 0, 1.0f, 0.0f, 0.05f};
    head::apply_penalties(d_spec_logits.get(), d_counts.get(), d_draft.get(), k_rows, k_v, k_stride, pp, ctx.stream.get());
    head::sampling_probs(d_spec_logits.get(), k_rows, k_v, k_stride, sp, d_spec_probs.get(), hws.view(), ctx.stream.get());
    ctx.sync();
    const auto spec_probs = d_spec_probs.download();

    DeviceArray<uint32_t> d_seq_counts(h_counts);
    DeviceArray<float> d_row(k_v), d_row_probs(k_v);
    DeviceArray<int32_t> d_one_tok(1), d_one_arg(1);
    std::vector<int32_t> seq_argmax(k_rows, -1);
    bool equiv_ok = true;
    for (int r = 0; r < k_rows; ++r) {
        d_row.upload(std::span<const float>(&h_orig[sz(r, k_stride)], k_v));
        head::apply_penalties(d_row.get(), d_seq_counts.get(), nullptr, 1, k_v, k_v, pp, ctx.stream.get());
        head::sampling_probs(d_row.get(), 1, k_v, k_v, sp, d_row_probs.get(), hws.view(), ctx.stream.get());
        head::argmax(d_row.get(), 1, k_v, k_v, d_one_arg.get(), hws.view(), ctx.stream.get());
        ctx.sync();
        seq_argmax[sz(r)] = d_one_arg.download()[0];
        const auto seq_p = d_row_probs.download();
        for (int v = 0; v < k_v; ++v) {
            equiv_ok &= (std::fabs(spec_probs[sz(r, k_v) + sz(v)] - seq_p[sz(v)]) <= 1e-5f);
        }
        if (r < k_rows - 1) {
            d_one_tok.upload(std::vector<int32_t>{h_draft[sz(r)]});
            head::update_token_counts(d_seq_counts.get(), d_one_tok.get(), 1, 1, k_v, ctx.stream.get());
        }
    }
    draft::Proposal greedy_prop{};
    greedy_prop.mode = draft::Mode::greedy_only;
    greedy_prop.tokens_dev = d_draft.get();
    greedy_prop.max_tokens = k_rows - 1;
    greedy_prop.host_count = k_rows - 1;
    DeviceArray<head::AcceptResult> d_acc(1);
    head::SamplerRng vrng{1234ULL, 0ULL};
    head::verify_accept(d_spec_logits.get(), k_rows, k_v, k_stride, greedy_prop,
                        {0.0f, 0, 1.0f, 0.0f, 0.0f}, vrng, {}, d_acc.get(), hws.view(),
                        ctx.stream.get());
    ctx.sync();
    const auto got_acc = d_acc.download()[0];
    int ref_acc = 0;
    while (ref_acc < k_rows - 1 && seq_argmax[sz(ref_acc)] == h_draft[sz(ref_acc)]) ++ref_acc;
    equiv_ok &= (got_acc.accepted == ref_acc && got_acc.next == seq_argmax[sz(ref_acc)]);
    std::printf("%s spec m=4 vs sequential m=1 penalties+min_p+verify_accept equivalence\n",
                equiv_ok ? "PASS" : "FAIL");

    constexpr int k_mod_v = 256;
    DeviceArray<std::byte> d_pen(models::penalty_dev_bytes(k_mod_v));
    std::vector<std::byte> h_pen(models::penalty_host_bytes());
    models::PenaltyBuf pbuf{};
    models::bind_penalty_dev(d_pen.get(), k_mod_v, pbuf);
    models::bind_penalty_host(h_pen.data(), pbuf);
    const std::vector<int32_t> prompt_ids = {10, 10, 20};
    DeviceArray<float> d_src(std::vector<float>(k_mod_v, 2.0f)), d_dst(k_mod_v);

    struct ModCase {
        int rln;
        std::vector<int32_t> gen;
        std::array<std::pair<int, float>, 4> expect;
    };
    const ModCase mod_cases[] = {
        {0, {30, 30, 40}, {{{10, 2.0f}, {20, 2.0f}, {30, 0.0f}, {40, 0.5f}}}},
        {2, {30, 40, 50}, {{{10, 2.0f}, {30, 2.0f}, {40, 0.5f}, {50, 0.5f}}}},
        {-1, {10, 30}, {{{10, -0.5f}, {20, 0.5f}, {30, 0.5f}, {40, 2.0f}}}},
    };
    bool rln_ok = true;
    for (const auto& mc : mod_cases) {
        Sampling sp_cfg{};
        sp_cfg.presence_penalty = 1.0f;
        sp_cfg.frequency_penalty = 0.5f;
        sp_cfg.repeat_penalty = 1.0f;
        sp_cfg.repeat_last_n = mc.rln;
        models::LogitModifier mod;
        mod.begin(pbuf, sp_cfg, prompt_ids, ctx.stream.get());
        for (int32_t tok : mc.gen) { const int32_t one[1] = {tok}; mod.commit(one, ctx.stream.get()); }
        (void)mod.apply(d_src.get(), d_dst.get(), nullptr, 1, k_mod_v, ctx.stream.get());
        ctx.sync();
        const auto out = d_dst.download();
        for (const auto& [tok, want] : mc.expect) rln_ok &= (std::fabs(out[sz(tok)] - want) < 1e-5f);
    }
    std::printf("%s LogitModifier repeat_last_n={0, 2, -1} semantics\n", rln_ok ? "PASS" : "FAIL");
    return counts_ok && math_ok && equiv_ok && rln_ok;
}

bool test_min_p_sampling(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_v = 4096;
    const head::SamplingParams cases[] = {
        {0.8f, 0, 1.0f, 0.0f, 0.1f},
        {0.9f, 64, 0.95f, 0.0f, 0.05f},
        {1.0f, 0, 1.0f, 0.0f, 1.0f},
    };
    for (int rows : {2, 10}) {
        const std::vector<float> h_logits = randn(rng, sz(rows, k_v), 3.0);
        DeviceArray<float> d_logits(h_logits), d_probs(h_logits.size());
        DeviceArray<int32_t> d_out(rows);
        HeadWs hws(rows);
        for (const auto& sp : cases) {
            head::sampling_probs(d_logits.get(), rows, k_v, k_v, sp, d_probs.get(), hws.view(),
                                 ctx.stream.get());
            ctx.sync();
            const auto got_p = d_probs.download();
            double max_err = 0.0;
            for (int r = 0; r < rows; ++r) {
                const auto ref = probs_oracle(h_logits.data() + sz(r, k_v), k_v, sp);
                for (int v = 0; v < k_v; ++v) {
                    max_err = std::max(max_err, std::fabs(static_cast<double>(got_p[sz(r, k_v) + sz(v)]) - ref[sz(v)]));
                }
            }
            const bool p_ok = max_err < 1e-4;
            std::printf("%s min_p=%.2f top_k=%d top_p=%.2f rows=%d probs max_err=%.2e\n",
                        p_ok ? "PASS" : "FAIL", sp.min_p, sp.top_k, sp.top_p, rows, max_err);
            head::SamplerRng sr{777, 0};
            bool s_ok = true;
            for (int trial = 0; trial < 16; ++trial) {
                head::sample(d_logits.get(), rows, k_v, k_v, sp, sr, d_out.get(), hws.view(),
                             ctx.stream.get());
                ctx.sync();
                const auto toks = d_out.download();
                for (int r = 0; r < rows; ++r) {
                    const int32_t id = toks[sz(r)];
                    s_ok &= (id >= 0 && id < k_v && got_p[sz(r, k_v) + sz(id)] > 0.0f);
                }
            }
            std::printf("%s min_p=%.2f rows=%d sample support check\n", s_ok ? "PASS" : "FAIL",
                        sp.min_p, rows);
            ok &= (p_ok && s_ok);
        }
    }
    return ok;
}

bool test_topk_softcap(GpuContext& ctx) {
    constexpr int k_top_k = 4, k_batch = 256, k_rounds = 16, k_trials = k_batch * k_rounds;
    const std::vector<int32_t> base_ids = {101, 202, 303, 404};
    const std::vector<float> base_vals = {120.0f, 60.0f, 30.0f, 0.0f};
    std::vector<int32_t> h_ids(sz(k_batch, k_top_k));
    std::vector<float> h_vals(sz(k_batch, k_top_k));
    for (int r = 0; r < k_batch; ++r) {
        std::copy_n(base_ids.data(), k_top_k, &h_ids[sz(r, k_top_k)]);
        std::copy_n(base_vals.data(), k_top_k, &h_vals[sz(r, k_top_k)]);
    }
    DeviceArray<int32_t> d_ids(h_ids), d_out(k_batch);
    DeviceArray<float> d_vals(h_vals);

    const head::SamplingParams sp_cap{
        .temperature = 1.0f, .top_k = k_top_k, .top_p = 1.0f, .softcap = 30.0f, .min_p = 0.0f};
    const auto ref_p = probs_oracle(base_vals.data(), k_top_k, sp_cap);
    SEPPIA_TEST_CHECK(ref_p[0] > 0.3 && ref_p[0] < 0.75 && ref_p[1] > 0.15 && ref_p[1] < 0.5);

    std::array<int, k_top_k> counts{};
    head::SamplerRng sr{424242, 0};
    for (int rd = 0; rd < k_rounds; ++rd) {
        head::sample_topk(d_ids.get(), d_vals.get(), k_batch, k_top_k, sp_cap, sr, d_out.get(),
                          ctx.stream.get());
        ctx.sync();
        for (int32_t tok : d_out.download()) {
            const auto it = std::find(base_ids.begin(), base_ids.end(), tok);
            if (it == base_ids.end()) return false;
            ++counts[static_cast<std::size_t>(it - base_ids.begin())];
        }
    }
    double max_err = 0.0;
    for (int k = 0; k < k_top_k; ++k) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(counts[sz(k)]) / k_trials - ref_p[sz(k)]));
    }

    const head::SamplingParams sp_nc{
        .temperature = 1.0f, .top_k = k_top_k, .top_p = 1.0f, .softcap = 0.0f, .min_p = 0.0f};
    head::SamplerRng sr_nc{424242, 0};
    head::sample_topk(d_ids.get(), d_vals.get(), 64, k_top_k, sp_nc, sr_nc, d_out.get(),
                      ctx.stream.get());
    ctx.sync();
    const auto nc_toks = d_out.download();
    int nc_top0 = 0;
    for (int r = 0; r < 64; ++r) nc_top0 += (nc_toks[sz(r)] == base_ids[0]);
    const bool ok = (max_err <= 0.03 && nc_top0 == 64);
    std::printf("%s sample_topk softcap=30.0 distribution (max_err=%.4f, nocap_top0=%d/64)\n",
                ok ? "PASS" : "FAIL", max_err, nc_top0);
    return ok;
}

struct StubWideDrafter final : seppia::draft::Drafter {
    int avail_tokens = 0;
    draft::Kind kind() const noexcept override { return draft::Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 7; }
    uint64_t fingerprint_hash() const noexcept override { return 1; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int, Stream) override {}
    int wide_draft_tokens(std::span<int32_t> out_tokens, float temp) const noexcept override {
        if (temp > 0.0f) return 0;
        const int n = std::min(avail_tokens, static_cast<int>(out_tokens.size()));
        for (int i = 0; i < n; ++i) out_tokens[sz(i)] = 1000 + i;
        return n;
    }
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
};

bool test_wide_verify_policy() {
    bool ok = true;
    const models::WideVerifyPolicy pol{};
    for (const auto& [in, want] : std::array<std::pair<int, int>, 10>{
             {{0, 0}, {14, 0}, {15, 15}, {30, 15}, {31, 31}, {62, 31}, {63, 63}, {126, 63}, {127, 127}, {200, 127}}}) {
        ok &= (pol.bucket_draft_tokens(in) == want);
    }
    StubWideDrafter d{};
    std::array<int32_t, 127> buf{};
    int raw = -1;
    d.avail_tokens = 12;
    ok &= (pol.plan(d, buf, 128, 256, 256, 0.0f, nullptr, &raw) == 0 && raw == 12);
    d.avail_tokens = 70;
    ok &= (pol.plan(d, buf, 128, 256, 256, 0.0f, nullptr, &raw) == 63 && raw == 70 &&
           buf[0] == 1000 && buf[62] == 1062 && pol.plan(d, buf, 128, 256, 256, 0.0f, nullptr) == 63);
    ok &= (pol.plan(d, buf, 32, 256, 256, 0.7f, nullptr, &raw) == 31 && raw == 31);
    ok &= (pol.plan(d, buf, 128, 20, 256, 0.0f, nullptr, &raw) == 15 && raw == 19);
    ok &= (pol.plan(d, buf, 128, 256, 10, 0.0f, nullptr, &raw) == 0 && raw == 9 &&
           pol.plan(d, buf, 128, 256, 10, 0.0f, nullptr) == 0);
    models::WideVerifyPolicy greedy_only = pol;
    greedy_only.allow_sampled = false;
    ok &= (greedy_only.plan(d, buf, 128, 256, 256, 0.7f, nullptr, &raw) == 0 && raw == 0);

    const std::array<int32_t, 5> batch = {99, 10, 20, 30, 40};
    const std::array<int32_t, 5> hit_mm = {10, 20, 77, 40, 50}, hit_all = {10, 20, 30, 40, 88};
    int acc = 0;
    int32_t next_tok = -1;
    ok &= (models::match_wide_slice(hit_mm, batch, 0, acc, next_tok) && acc == 2 && next_tok == 77);
    acc = 0;
    next_tok = -1;
    ok &= (!models::match_wide_slice(hit_all, batch, 0, acc, next_tok) && acc == 4 && next_tok == 88);
    std::printf("%s WideVerifyPolicy bucketing & bounds\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_rejection_sampling_invariance(const GpuContext& ctx, Rng& rng, bool fast) {
    constexpr int k_v = 64;
    const int k_trials = fast ? 16 : 20000;
    const head::SamplingParams sp{
        .temperature = 0.85f, .top_k = 32, .top_p = 0.92f, .softcap = 0.0f, .min_p = 0.02f};
    std::vector<float> tgt_logits(2 * k_v);
    for (int i = 0; i < k_v; ++i) {
        const double base = (i < 16) ? (2.5 - 0.14 * i) : (-1.0 - 0.08 * (i - 16));
        tgt_logits[sz(i)] = static_cast<float>(base + rng.normal() * 0.25);
        tgt_logits[sz(k_v + i)] = static_cast<float>(rng.normal());
    }
    const auto target_p = probs_oracle(tgt_logits.data(), k_v, sp);

    std::vector<float> q_uniform(k_v, 0.0f), q_shifted(k_v, 0.0f), q_peaked_wrong(k_v, -4.0f);
    for (int i = 0; i < k_v; ++i) q_shifted[sz((i + 5) % k_v)] = tgt_logits[sz(i)];
    q_peaked_wrong[k_v - 1] = 4.0f;
    q_peaked_wrong[k_v - 2] = 3.0f;
    q_peaked_wrong[0] = 0.5f;

    HeadWs hws(8);
    VerifyWs vws(8, k_v);
    DeviceArray<float> dtgt(tgt_logits);
    const head::SamplingParams q_sp{
        .temperature = sp.temperature, .top_k = 0, .top_p = 1.0f, .softcap = 0.0f, .min_p = 0.0f};
    bool ok = true;
    uint64_t seed = 0x5E991A77ULL;
    for (const auto& [label, q_logits] : std::array<std::pair<const char*, std::vector<float>>, 3>{
             {{"uniform", q_uniform}, {"shifted", q_shifted}, {"peaked_wrong", q_peaked_wrong}}}) {
        const auto q_probs = probs_oracle(q_logits.data(), k_v, q_sp);
        std::vector<int32_t> draft_toks(k_trials);
        for (int t = 0; t < k_trials; ++t) draft_toks[sz(t)] = draw_categorical(rng, q_probs);

        DeviceArray<float> ddlog(q_logits);
        DeviceArray<int32_t> ddrafts(draft_toks);
        DeviceArray<head::AcceptResult> dout(k_trials);
        dout.poison(0xFF, ctx.stream.get());
        head::SamplerRng sr{seed++, 0};
        for (int t = 0; t < k_trials; ++t) {
            draft::Proposal prop{};
            prop.mode = draft::Mode::distribution;
            prop.tokens_dev = ddrafts.get() + t;
            prop.logits_dev = ddlog.get();
            prop.logits_stride_elems = k_v;
            prop.max_tokens = 1;
            head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, sp, sr, vws.view(), dout.get() + t,
                                hws.view(), ctx.stream.get());
        }
        ctx.sync();
        const auto res = dout.download();
        std::vector<long> counts(k_v, 0);
        for (int t = 0; t < k_trials; ++t) {
            const int32_t em = (res[sz(t)].accepted == 1) ? draft_toks[sz(t)] : res[sz(t)].next;
            SEPPIA_TEST_CHECK(em >= 0 && em < k_v && target_p[sz(em)] > 0.0);
            ++counts[sz(em)];
        }
        double l1_tv = 0.0, chi2 = 0.0, tail_exp = 0.0, tail_obs = 0.0;
        int active_bins = 0, support_bins = 0;
        for (int i = 0; i < k_v; ++i) {
            const double p = target_p[sz(i)], obs = static_cast<double>(counts[sz(i)]);
            l1_tv += 0.5 * std::fabs(obs / k_trials - p);
            if (p <= 0.0) continue;
            ++support_bins;
            const double exp_c = p * k_trials;
            if (exp_c >= 5.0) { chi2 += (obs - exp_c) * (obs - exp_c) / exp_c; ++active_bins; }
            else { tail_exp += exp_c; tail_obs += obs; }
        }
        if (tail_exp >= 5.0) { chi2 += (tail_obs - tail_exp) * (tail_obs - tail_exp) / tail_exp; ++active_bins; }
        const int df = std::max(1, active_bins - 1);
        const double chi2_lim = df + 4.0 * std::sqrt(2.0 * df);
        const double tv_lim = 0.5 * std::sqrt(static_cast<double>(support_bins) / k_trials) +
                              2.0 / std::sqrt(static_cast<double>(k_trials));
        const bool pass = fast ? true : (chi2 <= chi2_lim && l1_tv <= tv_lim);
        std::printf("%s rejection_sampling[%s] (N=%d V=%d supp=%d): TV=%.4f<=%.4f chi2=%.1f<=%.1f (df=%d)\n",
                    pass ? "PASS" : "FAIL", label, k_trials, k_v, support_bins, l1_tv, tv_lim, chi2, chi2_lim, df);
        ok &= pass;
    }
    return ok;
}

bool test_verify_accept_oob_draft_rejected(const GpuContext& ctx) {
    constexpr int k_v = 18, k_stride = 24, k_m = 4, k_sp_stride = head::k_max_sparse_topk;
    HeadWs hws(8);
    VerifyWs vws(8, k_v);
    std::vector<float> tgt(sz(k_m, k_stride), -INFINITY);
    tgt[0 * k_stride + 10] = 20.0f;
    tgt[1 * k_stride + 0] = 20.0f;
    tgt[1 * k_stride + 1] = 20.0f;
    tgt[2 * k_stride + 5] = 20.0f;
    tgt[3 * k_stride + 7] = 20.0f;
    std::vector<float> dlog(sz(k_m - 1, k_stride), -INFINITY);
    std::vector<int32_t> s_ids(sz(k_m - 1, k_sp_stride), -1);
    std::vector<float> s_probs(sz(k_m - 1, k_sp_stride), 0.0f);
    for (int r = 0; r < k_m - 1; ++r) {
        for (int c : {2, 10, k_v, k_v + 1}) dlog[sz(r, k_stride) + sz(c)] = 0.0f;
        s_ids[sz(r, k_sp_stride) + 0] = 10;
        s_probs[sz(r, k_sp_stride) + 0] = 0.5f;
        s_ids[sz(r, k_sp_stride) + 1] = k_v + 1;
        s_probs[sz(r, k_sp_stride) + 1] = 0.5f;
    }
    DeviceArray<float> dtgt(tgt), ddlog(dlog), ds_probs(s_probs);
    DeviceArray<int32_t> ds_ids(s_ids);
    bool ok = true;
    const head::SamplingParams sp{1.0f, 0, 1.0f, 0.0f};
    for (int32_t bad : {k_v, k_v + 1, -1}) {
        DeviceArray<int32_t> ddrafts(std::vector<int32_t>{bad, 10, 5});
        DeviceArray<head::AcceptResult> dout(1);
        for (int mode_idx = 0; mode_idx < 3; ++mode_idx) {
            draft::Proposal prop{};
            prop.tokens_dev = ddrafts.get();
            prop.max_tokens = k_m - 1;
            if (mode_idx == 0) {
                prop.mode = draft::Mode::distribution;
                prop.logits_dev = ddlog.get();
                prop.logits_stride_elems = k_stride;
            } else if (mode_idx == 1) {
                prop.mode = draft::Mode::greedy_only;
            } else {
                prop.mode = draft::Mode::distribution;
                prop.sparse_ids_dev = ds_ids.get();
                prop.sparse_probs_dev = ds_probs.get();
                prop.sparse_stride_elems = k_sp_stride;
                prop.sparse_k_elems = 2;
            }
            head::SamplerRng sr{1337, static_cast<uint64_t>(mode_idx * 10 + (bad + 2))};
            head::verify_accept(dtgt.get(), k_m, k_v, k_stride, prop, sp, sr, vws.view(),
                                dout.get(), hws.view(), ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[0];
            ok &= (res.accepted == 0 && res.next == 10);
        }
    }
    std::printf("%s verify_accept rejects OOB draft tokens (dist/greedy/sparse)\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_sample_slots_and_verify_coupled(GpuContext& ctx) {
    constexpr int k_v = 64;
    constexpr int k_slots = 4;
    HeadWs hws(16);

    std::vector<float> h_logits(sz(k_slots, k_v), 0.0f);
    h_logits[0 * k_v + 11] = 10.0f;
    h_logits[1 * k_v + 22] = std::numeric_limits<float>::quiet_NaN();
    h_logits[2 * k_v + 33] = 10.0f;
    h_logits[3 * k_v + 44] = 10.0f;

    std::vector<kernels::SlotInput> h_slots(k_slots);
    std::vector<head::SlotSampling> h_samp(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_slots[sz(b)].slot_id = b;
        h_slots[sz(b)].seq_tokens = 16;
        h_slots[sz(b)].offset_rows = b;
        h_slots[sz(b)].draft_tokens = 0;
        h_samp[sz(b)].params.temperature = 0.0f;
        h_samp[sz(b)].params.top_p = 1.0f;
        h_samp[sz(b)].rng_seed = 42;
        h_samp[sz(b)].rng_counter = static_cast<uint64_t>(b);
        h_samp[sz(b)].has_bitmask = true;
    }

    const int bm_stride = head::bitmask_stride_words(k_v);
    std::vector<uint32_t> h_bm(sz(k_slots, bm_stride), 0xFFFFFFFFu);
    h_bm[2 * bm_stride + 0] = 0u;
    h_bm[2 * bm_stride + 1] = 0u;

    DeviceArray<float> d_logits(h_logits);
    DeviceArray<kernels::SlotInput> d_slots(h_slots);
    DeviceArray<head::SlotSampling> d_samp(h_samp);
    DeviceArray<uint32_t> d_bm(h_bm);
    DeviceArray<int32_t> d_tok(k_slots), d_acc(k_slots);
    DeviceArray<kernels::SlotError> d_err(k_slots);

    head::sample_slots(d_logits.get(), k_slots, k_v, k_v, d_slots.get(), d_samp.get(), d_bm.get(),
                       bm_stride, d_tok.get(), d_acc.get(), d_err.get(), hws.view(),
                       ctx.stream.get());
    ctx.sync();

    const auto got_tok = d_tok.download();
    const auto got_err = d_err.download();
    bool ok = true;
    ok &= (got_tok[0] == 11 && got_err[0] == kernels::SlotError::none);
    ok &= (got_err[1] == kernels::SlotError::invalid_logits);
    ok &= (got_err[2] == kernels::SlotError::invalid_logits);
    ok &= (got_tok[3] == 44 && got_err[3] == kernels::SlotError::none);

    constexpr int k_rows = 7;
    std::vector<float> v_logits(sz(k_rows, k_v), 0.0f);
    v_logits[0 * k_v + 5] = 12.0f;
    v_logits[1 * k_v + 6] = 12.0f;
    v_logits[2 * k_v + 7] = 12.0f;
    v_logits[3 * k_v + 8] = 12.0f;
    v_logits[4 * k_v + 9] = 12.0f;
    v_logits[5 * k_v + 10] = 12.0f;
    v_logits[6 * k_v + 12] = 12.0f;

    std::vector<kernels::SlotInput> v_slots(2);
    v_slots[0].slot_id = 0;
    v_slots[0].seq_tokens = 32;
    v_slots[0].offset_rows = 0;
    v_slots[0].draft_tokens = 2;
    v_slots[1].slot_id = 1;
    v_slots[1].seq_tokens = 40;
    v_slots[1].offset_rows = 3;
    v_slots[1].draft_tokens = 3;

    std::vector<head::SlotSampling> v_samp(2);
    v_samp[0].params.temperature = 0.0f;
    v_samp[0].params.top_p = 1.0f;
    v_samp[1].params.temperature = 0.0f;
    v_samp[1].params.top_p = 1.0f;

    const std::vector<int32_t> h_draft = {5, 6, 8, 99, 10};
    DeviceArray<float> d_vlogits(v_logits);
    DeviceArray<kernels::SlotInput> d_vslots(v_slots);
    DeviceArray<head::SlotSampling> d_vsamp(v_samp);
    DeviceArray<int32_t> d_vdraft(h_draft), d_vtok(k_rows), d_vacc(2);
    DeviceArray<kernels::SlotError> d_verr(2);

    head::verify_coupled(d_vlogits.get(), 2, k_rows, k_v, k_v, d_vslots.get(), d_vsamp.get(),
                         d_vdraft.get(), nullptr, 0, d_vtok.get(), d_vacc.get(), d_verr.get(),
                         hws.view(), ctx.stream.get());
    ctx.sync();

    const auto vtok = d_vtok.download();
    const auto vacc = d_vacc.download();
    const auto verr = d_verr.download();
    ok &= (verr[0] == kernels::SlotError::none && vacc[0] == 3 && vtok[0] == 5 && vtok[1] == 6 &&
           vtok[2] == 7);
    ok &= (verr[1] == kernels::SlotError::none && vacc[1] == 2 && vtok[3] == 8 && vtok[4] == 9);
    std::printf("%s sample_slots (NaN/bitmask isolation) + verify_coupled\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_verify_coupled_argmax_and_topk_slots(GpuContext& ctx) {
    constexpr int k_v = 64;
    constexpr int k_top_k = 4;
    constexpr float k_softcap = 30.0f;
    HeadWs hws(16);

    bool ok = true;
    {
        constexpr int k_slots = 4;
        constexpr int k_rows = 9;
        std::vector<kernels::SlotInput> h_slots(k_slots);
        h_slots[0].slot_id = 0;
        h_slots[0].offset_rows = 0;
        h_slots[0].draft_tokens = 2;
        h_slots[1].slot_id = 1;
        h_slots[1].offset_rows = 3;
        h_slots[1].draft_tokens = 2;
        h_slots[2].slot_id = -1;
        h_slots[2].offset_rows = 6;
        h_slots[2].draft_tokens = 0;
        h_slots[3].slot_id = 3;
        h_slots[3].offset_rows = 7;
        h_slots[3].draft_tokens = 1;

        std::vector<head::SlotSampling> h_samp(k_slots);
        h_samp[3].forced_token_id = 41;

        const std::vector<int32_t> h_argmax = {5, 6, 7, 8, 9, 10, 0, 12, 13};
        const std::vector<int32_t> h_draft = {5, 6, 8, 99, 41};

        DeviceArray<int32_t> d_argmax(h_argmax), d_draft(h_draft), d_tok(k_rows), d_acc(k_slots);
        DeviceArray<kernels::SlotInput> d_slots(h_slots);
        DeviceArray<head::SlotSampling> d_samp(h_samp);
        DeviceArray<kernels::SlotError> d_err(k_slots);

        head::verify_coupled_argmax_slots(d_argmax.get(), k_slots, k_v, d_slots.get(), d_samp.get(),
                                          d_draft.get(), d_tok.get(), d_acc.get(), d_err.get(),
                                          ctx.stream.get());
        ctx.sync();

        const auto tok = d_tok.download();
        const auto acc = d_acc.download();
        const auto err = d_err.download();
        ok &= (err[0] == kernels::SlotError::none && acc[0] == 3 && tok[0] == 5 && tok[1] == 6 &&
               tok[2] == 7);
        ok &= (err[1] == kernels::SlotError::none && acc[1] == 2 && tok[3] == 8 && tok[4] == 9);
        ok &= (err[2] == kernels::SlotError::none && acc[2] == 0);
        ok &= (err[3] == kernels::SlotError::none && acc[3] == 2 && tok[7] == 41 && tok[8] == 13);

        std::vector<int32_t> bad_argmax = h_argmax;
        bad_argmax[3] = k_v + 5;
        DeviceArray<int32_t> d_bad_argmax(bad_argmax);
        head::verify_coupled_argmax_slots(d_bad_argmax.get(), k_slots, k_v, d_slots.get(),
                                          d_samp.get(), d_draft.get(), d_tok.get(), d_acc.get(),
                                          d_err.get(), ctx.stream.get());
        ctx.sync();
        const auto bad_err = d_err.download();
        const auto bad_acc = d_acc.download();
        ok &= (bad_err[0] == kernels::SlotError::none && bad_acc[0] == 3);
        ok &= (bad_err[1] == kernels::SlotError::invalid_logits && bad_acc[1] == 0);
        ok &= (bad_err[3] == kernels::SlotError::none && bad_acc[3] == 2);
    }

    {
        constexpr int k_slots = 3;
        constexpr int k_rows = 5;
        const std::array<std::array<int32_t, k_top_k>, k_rows> ids_ref = {{
            {10, 20, 30, 40},
            {11, 21, 31, 41},
            {12, 22, 32, 42},
            {13, 23, 33, 43},
            {14, 24, 34, 44},
        }};
        const std::array<std::array<float, k_top_k>, k_rows> raw_vals = {{
            {120.0f, 60.0f, 30.0f, 15.0f},
            {90.0f, 45.0f, 20.0f, 10.0f},
            {48.0f, 42.0f, 36.0f, 12.0f},
            {44.0f, 40.0f, 25.0f, 5.0f},
            {60.0f, 30.0f, 10.0f, 0.0f},
        }};

        std::vector<int32_t> h_topk_ids(sz(k_rows, k_top_k));
        std::vector<float> h_topk_vals(sz(k_rows, k_top_k));
        std::vector<float> h_dense_softcapped(sz(k_rows, k_v), -1e9f);
        for (int r = 0; r < k_rows; ++r) {
            for (int k = 0; k < k_top_k; ++k) {
                const int32_t id = ids_ref[sz(r)][sz(k)];
                const float raw = raw_vals[sz(r)][sz(k)];
                h_topk_ids[sz(r, k_top_k) + sz(k)] = id;
                h_topk_vals[sz(r, k_top_k) + sz(k)] = raw;
                h_dense_softcapped[sz(r, k_v) + sz(id)] =
                    std::tanh(raw / k_softcap) * k_softcap;
            }
        }

        std::vector<kernels::SlotInput> h_slots(k_slots);
        h_slots[0].slot_id = 0;
        h_slots[0].offset_rows = 0;
        h_slots[0].draft_tokens = 1;
        h_slots[1].slot_id = 1;
        h_slots[1].offset_rows = 2;
        h_slots[1].draft_tokens = 1;
        h_slots[2].slot_id = 2;
        h_slots[2].offset_rows = 4;
        h_slots[2].draft_tokens = 0;

        std::vector<head::SlotSampling> h_samp_topk(k_slots);
        h_samp_topk[0].params = {.temperature = 0.0f, .top_k = 1, .top_p = 1.0f, .softcap = k_softcap};
        h_samp_topk[1].params = {
            .temperature = 0.85f, .top_k = k_top_k, .top_p = 0.9f, .softcap = k_softcap, .min_p = 0.02f};
        h_samp_topk[1].rng_seed = 202607;
        h_samp_topk[1].rng_counter = 11;
        h_samp_topk[2].params = {
            .temperature = 1.0f, .top_k = k_top_k, .top_p = 1.0f, .softcap = k_softcap, .min_p = 0.0f};
        h_samp_topk[2].rng_seed = 202607;
        h_samp_topk[2].rng_counter = 29;

        std::vector<head::SlotSampling> h_samp_dense = h_samp_topk;
        for (auto& ss : h_samp_dense) ss.params.softcap = 0.0f;

        const std::vector<int32_t> h_draft = {10, 12};

        DeviceArray<int32_t> d_ids(h_topk_ids), d_draft(h_draft);
        DeviceArray<float> d_vals(h_topk_vals), d_dense(h_dense_softcapped);
        DeviceArray<kernels::SlotInput> d_slots(h_slots);
        DeviceArray<head::SlotSampling> d_samp_topk(h_samp_topk), d_samp_dense(h_samp_dense);
        DeviceArray<int32_t> d_tok_topk(k_rows), d_acc_topk(k_slots);
        DeviceArray<int32_t> d_tok_dense(k_rows), d_acc_dense(k_slots);
        DeviceArray<kernels::SlotError> d_err_topk(k_slots), d_err_dense(k_slots);

        head::verify_coupled_topk_slots(d_ids.get(), d_vals.get(), k_top_k, k_slots, k_v,
                                        d_slots.get(), d_samp_topk.get(), d_draft.get(),
                                        d_tok_topk.get(), d_acc_topk.get(), d_err_topk.get(),
                                        ctx.stream.get());
        head::verify_coupled(d_dense.get(), k_slots, k_rows, k_v, k_v, d_slots.get(),
                             d_samp_dense.get(), d_draft.get(), nullptr, 0, d_tok_dense.get(),
                             d_acc_dense.get(), d_err_dense.get(), hws.view(), ctx.stream.get());
        ctx.sync();

        const auto tok_topk = d_tok_topk.download();
        const auto acc_topk = d_acc_topk.download();
        const auto err_topk = d_err_topk.download();
        const auto tok_dense = d_tok_dense.download();
        const auto acc_dense = d_acc_dense.download();
        const auto err_dense = d_err_dense.download();
        for (int b = 0; b < k_slots; ++b) {
            ok &= (err_topk[sz(b)] == kernels::SlotError::none && err_dense[sz(b)] == kernels::SlotError::none);
            ok &= (acc_topk[sz(b)] == acc_dense[sz(b)]);
            for (int j = 0; j < acc_topk[sz(b)]; ++j) {
                const int row = h_slots[sz(b)].offset_rows + j;
                ok &= (tok_topk[sz(row)] == tok_dense[sz(row)]);
            }
        }
        ok &= (acc_topk[0] == 2 && tok_topk[0] == 10 && tok_topk[1] == 11);

        std::vector<float> nan_vals = h_topk_vals;
        nan_vals[sz(2, k_top_k)] = std::numeric_limits<float>::quiet_NaN();
        DeviceArray<float> d_nan_vals(nan_vals);
        head::verify_coupled_topk_slots(d_ids.get(), d_nan_vals.get(), k_top_k, k_slots, k_v,
                                        d_slots.get(), d_samp_topk.get(), d_draft.get(),
                                        d_tok_topk.get(), d_acc_topk.get(), d_err_topk.get(),
                                        ctx.stream.get());
        ctx.sync();
        const auto nan_err = d_err_topk.download();
        const auto nan_acc = d_acc_topk.download();
        ok &= (nan_err[0] == kernels::SlotError::none && nan_acc[0] == 2);
        ok &= (nan_err[1] == kernels::SlotError::invalid_logits && nan_acc[1] == 0);
        ok &= (nan_err[2] == kernels::SlotError::none && nan_acc[2] == 1);
    }

    std::printf("%s verify_coupled_argmax_slots + verify_coupled_topk_slots (softcap=30 parity)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_verify_coupled_slots_tree(GpuContext& ctx) {
    bool ok = true;
    constexpr int k_slots = 4;
    constexpr int k_nodes = 8;
    constexpr int k_rows = k_slots * k_nodes;
    constexpr int k_top_k = 8;
    constexpr int k_v = 128;

    std::vector<kernels::SlotInput> h_slots(k_slots);
    std::vector<kernels::TreeSpec> h_trees(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_slots[sz(b)] = kernels::SlotInput{
            .slot_id = b, .token_id = 1, .seq_tokens = 10, .draft_tokens = k_nodes - 1,
            .offset_rows = b * k_nodes};
        kernels::TreeSpec ts{};
        ts.num_nodes = k_nodes;
        const std::array<int8_t, 8> par = {-1, 0, 1, 2, 0, 4, 5, 4};
        for (int i = 0; i < k_nodes; ++i) {
            ts.parent[i] = par[sz(i)];
            ts.depth[i] = (i == 0) ? 0 : static_cast<int8_t>(ts.depth[ts.parent[i]] + 1);
            if (i > 0) ts.child_mask[ts.parent[i]] |= static_cast<uint8_t>(1u << i);
            ts.tokens[i] = 20 + b * 10 + i;
        }
        h_trees[sz(b)] = ts;
    }

    std::vector<int32_t> h_argmax(k_rows, 99);
    h_argmax[0 * k_nodes + 0] = h_trees[0].tokens[4];
    h_argmax[0 * k_nodes + 4] = h_trees[0].tokens[7];
    h_argmax[0 * k_nodes + 7] = 111;
    h_argmax[1 * k_nodes + 0] = h_trees[1].tokens[1];
    h_argmax[1 * k_nodes + 1] = h_trees[1].tokens[2];
    h_argmax[1 * k_nodes + 2] = h_trees[1].tokens[3];
    h_argmax[1 * k_nodes + 3] = 112;
    h_argmax[2 * k_nodes + 0] = 113;
    h_argmax[3 * k_nodes + 0] = h_trees[3].tokens[4];
    h_argmax[3 * k_nodes + 4] = h_trees[3].tokens[5];
    h_argmax[3 * k_nodes + 5] = h_trees[3].tokens[6];
    h_argmax[3 * k_nodes + 6] = 114;

    std::vector<head::SlotSampling> h_samp_g(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_samp_g[sz(b)].params.temperature = 0.0f;
        h_samp_g[sz(b)].params.top_k = 1;
    }

    DeviceArray<kernels::SlotInput> d_slots(h_slots);
    DeviceArray<kernels::TreeSpec> d_trees(h_trees);
    DeviceArray<head::SlotSampling> d_samp_g(h_samp_g);
    DeviceArray<int32_t> d_argmax(h_argmax), d_tok(k_rows), d_acc(k_slots);
    DeviceArray<kernels::SlotError> d_err(k_slots);
    DeviceArray<kernels::SlotTreeCommit> d_commits(k_slots);

    head::verify_coupled_argmax_slots(d_argmax.get(), k_slots, k_v, d_slots.get(), d_samp_g.get(),
                                      nullptr, d_tok.get(), d_acc.get(), d_err.get(),
                                      ctx.stream.get(), d_trees.get(), d_commits.get());
    ctx.sync();
    const auto tok_g = d_tok.download();
    const auto acc_g = d_acc.download();
    const auto com_g = d_commits.download();
    ok &= (acc_g[0] == 3 && com_g[0].count == 3 && com_g[0].path[0] == 0 && com_g[0].path[1] == 4 &&
           com_g[0].path[2] == 7 && tok_g[0] == h_trees[0].tokens[4] &&
           tok_g[1] == h_trees[0].tokens[7] && tok_g[2] == 111);
    ok &= (acc_g[1] == 4 && com_g[1].count == 4 && com_g[1].path[3] == 3 &&
           tok_g[k_nodes + 3] == 112);
    ok &= (acc_g[2] == 1 && com_g[2].count == 1 && com_g[2].path[0] == 0 &&
           tok_g[2 * k_nodes] == 113);
    ok &= (acc_g[3] == 4 && com_g[3].path[1] == 4 && com_g[3].path[2] == 5 &&
           com_g[3].path[3] == 6 && tok_g[3 * k_nodes + 3] == 114);

    HeadWs hws(k_rows);
    std::vector<int32_t> h_ids(k_rows * k_top_k, 0);
    std::vector<float> h_vals(k_rows * k_top_k, -100.0f);
    std::vector<float> h_dense(k_rows * k_v, -100.0f);
    for (int r = 0; r < k_rows; ++r) {
        const int b = r / k_nodes;
        for (int k = 0; k < k_top_k; ++k) {
            const int32_t id = (k == 0) ? h_trees[sz(b)].tokens[4]
                             : (k == 1) ? h_trees[sz(b)].tokens[1]
                             : (k == 2) ? h_trees[sz(b)].tokens[5]
                             : (k == 3) ? h_trees[sz(b)].tokens[7]
                                        : (5 + k);
            const float val = 2.0f - 0.15f * static_cast<float>(k) + 0.03f * static_cast<float>(r & 7);
            h_ids[sz(r * k_top_k + k)] = id;
            h_vals[sz(r * k_top_k + k)] = val;
            h_dense[sz(r * k_v + id)] = val;
        }
    }
    std::vector<head::SlotSampling> h_samp_s(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_samp_s[sz(b)].params.temperature = 0.85f;
        h_samp_s[sz(b)].params.top_k = k_top_k;
        h_samp_s[sz(b)].params.top_p = 0.95f;
        h_samp_s[sz(b)].rng_seed = 0x12345678ULL + static_cast<uint64_t>(b);
        h_samp_s[sz(b)].rng_counter = 77ULL;
        h_samp_s[sz(b)].has_gumbel_coupling = true;
    }
    DeviceArray<int32_t> d_ids(h_ids), d_tok_k(k_rows), d_acc_k(k_slots);
    DeviceArray<float> d_vals(h_vals), d_dense(h_dense);
    DeviceArray<head::SlotSampling> d_samp_s(h_samp_s);
    DeviceArray<kernels::SlotError> d_err_k(k_slots);
    DeviceArray<kernels::SlotTreeCommit> d_com_k(k_slots), d_com_d(k_slots);

    head::verify_coupled_topk_slots(d_ids.get(), d_vals.get(), k_top_k, k_slots, k_v, d_slots.get(),
                                    d_samp_s.get(), nullptr, d_tok_k.get(), d_acc_k.get(),
                                    d_err_k.get(), ctx.stream.get(), d_trees.get(), d_com_k.get());
    head::verify_coupled(d_dense.get(), k_slots, k_rows, k_v, k_v, d_slots.get(), d_samp_s.get(),
                         nullptr, nullptr, 0, d_tok.get(), d_acc.get(), d_err.get(), hws.view(),
                         ctx.stream.get(), d_trees.get(), d_com_d.get());
    ctx.sync();

    const auto tk = d_tok_k.download();
    const auto ak = d_acc_k.download();
    const auto ck = d_com_k.download();
    const auto td = d_tok.download();
    const auto ad = d_acc.download();
    const auto cd = d_com_d.download();
    for (int b = 0; b < k_slots; ++b) {
        ok &= (ak[sz(b)] == ad[sz(b)] && ak[sz(b)] >= 1 && ck[sz(b)].count == ak[sz(b)] &&
               cd[sz(b)].count == ad[sz(b)]);
        for (int j = 0; j < ak[sz(b)]; ++j) {
            ok &= (ck[sz(b)].path[j] == cd[sz(b)].path[j]);
            ok &= (tk[sz(b * k_nodes + j)] == td[sz(b * k_nodes + j)]);
        }
    }
    std::printf("%s verify_coupled_slots_tree (greedy + stochastic topk==dense parity)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_sample_slots_fast_65k_graph(const GpuContext& ctx) {
    constexpr int k_slots = 4;
    constexpr int k_v = 65536;
    std::vector<float> h_logits(static_cast<std::size_t>(k_slots) * k_v, -5.0f);
    h_logits[0 * k_v + 54321] = 7.5f;
    h_logits[1 * k_v + 12345] = 4.0f;
    h_logits[1 * k_v + 12346] = 3.9f;
    h_logits[2 * k_v + 9999] = std::numeric_limits<float>::quiet_NaN();
    h_logits[3 * k_v + 60000] = 9.0f;

    std::vector<kernels::SlotInput> h_slots(k_slots);
    std::vector<head::SlotSampling> h_samp(k_slots);
    for (int b = 0; b < k_slots; ++b) {
        h_slots[sz(b)].slot_id = b;
        h_slots[sz(b)].offset_rows = b;
        h_samp[sz(b)].rng_seed = 0x1234ULL + static_cast<uint64_t>(b);
        h_samp[sz(b)].rng_counter = 17ULL;
    }
    h_samp[0].params = {0.0f, 0, 1.0f, 0.0f};
    h_samp[1].params = {0.8f, 0, 1.0f, 0.0f};
    h_samp[2].params = {0.0f, 0, 1.0f, 0.0f};
    h_samp[3].params = {0.7f, 0, 0.5f, 0.0f};

    DeviceArray<float> d_logits(h_logits);
    DeviceArray<kernels::SlotInput> d_slots(h_slots);
    DeviceArray<head::SlotSampling> d_samp(h_samp);
    DeviceArray<int32_t> d_tok(k_slots);
    DeviceArray<int32_t> d_acc(k_slots);
    DeviceArray<kernels::SlotError> d_err(k_slots);
    HeadWs hws(k_slots);
    CUDA_CHECK(cudaMemsetAsync(hws.counters.get(), 0, hws.counters.bytes(), ctx.stream.get()));

    cuda::Graph graph;
    graph.capture(ctx.stream.get(), [&] {
        head::sample_slots(d_logits.get(), k_slots, k_v, k_v, d_slots.get(), d_samp.get(), nullptr,
                           0, d_tok.get(), d_acc.get(), d_err.get(), hws.view(), ctx.stream.get());
    });
    graph.instantiate(ctx.stream.get());

    bool ok = true;
    int32_t ref_tok1 = -1;
    for (int r = 0; r < 3; ++r) {
        graph.launch(ctx.stream.get());
        ctx.sync();
        const auto tok = d_tok.download();
        const auto acc = d_acc.download();
        const auto err = d_err.download();
        ok &= (tok[0] == 54321 && acc[0] == 1 && err[0] == kernels::SlotError::none);
        ok &= (acc[1] == 1 && err[1] == kernels::SlotError::none && tok[1] >= 0 && tok[1] < k_v);
        if (r == 0) ref_tok1 = tok[1];
        else ok &= (tok[1] == ref_tok1);
        ok &= (tok[2] == -1 && acc[2] == 0 && err[2] == kernels::SlotError::invalid_logits);
        ok &= (tok[3] == 60000 && acc[3] == 1 && err[3] == kernels::SlotError::none);
    }
    std::printf("%s sample_slots_fast_65k_graph\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    return seppia::test::run("kernels_head_sample", [fast] {
        GpuContext ctx;
        Rng rng(2026);
        bool ok = true;
        ok &= test_argmax(ctx, rng);
        ok &= test_probs_and_softcap(ctx, rng);
        ok &= test_sample_seed_and_uniform(ctx, rng);
        ok &= test_verify_accept(ctx, rng, fast);
        ok &= test_bitmask_and_softcap(ctx, rng);
        ok &= test_penalties_bias_and_counts(ctx, rng);
        ok &= test_min_p_sampling(ctx, rng);
        ok &= test_topk_softcap(ctx);
        ok &= test_wide_verify_policy();
        ok &= test_rejection_sampling_invariance(ctx, rng, fast);
        ok &= test_verify_accept_oob_draft_rejected(ctx);
        ok &= test_sample_slots_and_verify_coupled(ctx);
        ok &= test_verify_coupled_argmax_and_topk_slots(ctx);
        ok &= test_verify_coupled_slots_tree(ctx);
        ok &= test_sample_slots_fast_65k_graph(ctx);
        SEPPIA_TEST_CHECK(ok);
    });
}
