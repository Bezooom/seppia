#include "l0_common.h"

#include "kernels/head/head.h"
#include "models/common/spec_helpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>
#include "models/inkling2/arch.h"

using namespace seppia;
using namespace seppia::test::l0;
namespace head = seppia::kernels::head;

namespace {

constexpr int k_vocab = seppia::models::inkling2::k_vocab_unpadded;
constexpr int k_vocab_stride = seppia::models::inkling2::k_vocab_padded;

head::Workspace alloc_ws(int max_m, DeviceArray<uint8_t>& scratch, DeviceArray<uint32_t>& counters) {
    const head::WorkspaceBytes wb = head::workspace_bytes(max_m);
    scratch = DeviceArray<uint8_t>(wb.scratch_bytes);
    counters = DeviceArray<uint32_t>(wb.counter_bytes / sizeof(uint32_t));
    return head::Workspace{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
}

float apply_softcap(float x, float cap) noexcept {
    return cap > 0.0f ? softcap(x, cap) : x;
}

std::vector<double> probs_oracle(const std::vector<float>& logits, int n,
                                 const head::SamplingParams& p) {
    const float inv_t = 1.0f / p.temperature;
    std::vector<float> z(n);
    for (int i = 0; i < n; ++i) z[i] = apply_softcap(logits[i], p.softcap) * inv_t;

    float kth = -INFINITY;
    if (p.top_k > 0 && p.top_k < n) {
        std::vector<float> s(z);
        std::nth_element(s.begin(), s.begin() + (p.top_k - 1), s.end(), std::greater<float>());
        kth = s[p.top_k - 1];
    }
    double mx = -INFINITY;
    for (float v : z) mx = std::max(mx, static_cast<double>(v));
    std::vector<double> pr(n, 0.0);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (z[i] >= kth) {
            pr[i] = std::exp(static_cast<double>(z[i]) - mx);
            sum += pr[i];
        }
    }
    for (double& v : pr) v /= sum;
    if (p.top_p < 1.0f) {
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return z[a] > z[b]; });
        double cum = 0.0;
        float last = NAN;
        for (int i : order) {
            if (cum > p.top_p && z[i] != last) {
                pr[i] = 0.0;
                continue;
            }
            cum += pr[i];
            last = z[i];
        }
    }
    if (p.min_p > 0.0f) {
        const float min_z =
            p.min_p >= 1.0f ? static_cast<float>(mx)
                            : std::min(static_cast<float>(mx) + std::log(p.min_p),
                                       static_cast<float>(mx));
        for (int i = 0; i < n; ++i) {
            if (z[i] < min_z) pr[i] = 0.0;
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
    const int rows = 9;
    std::vector<float> l(static_cast<std::size_t>(rows) * k_vocab_stride, -100.0f);
    for (int r = 0; r < rows; ++r) {
        for (int v = 0; v < k_vocab; ++v) l[static_cast<std::size_t>(r) * k_vocab_stride + v] = static_cast<float>(rng.normal() * 2.0);
    }
    l[777] = 50.0f;
    l[123] = 50.0f;
    l[static_cast<std::size_t>(1) * k_vocab_stride + (k_vocab - 1)] = 60.0f;
    l[static_cast<std::size_t>(4) * k_vocab_stride + 999] = 40.0f;
    l[static_cast<std::size_t>(4) * k_vocab_stride + 77] = 40.0f;

    DeviceArray<float> dl(l);
    DeviceArray<int32_t> out9(rows), out8(8);
    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);

    head::argmax(dl.get(), rows, k_vocab, k_vocab_stride, out9.get(), ws, ctx.stream.get());
    head::argmax(dl.get(), 8, k_vocab, k_vocab_stride, out8.get(), ws, ctx.stream.get());
    ctx.sync();

    const auto g9 = out9.download();
    const auto g8 = out8.download();
    bool ok = (g9[0] == 123 && g9[1] == k_vocab - 1 && g9[4] == 77);
    for (int r = 0; r < 8; ++r) ok &= (g8[r] == g9[r]);
    std::printf("%s argmax (float4 padded stride, fast vs single-CTA)\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_probs_and_softcap(const GpuContext& ctx, Rng& rng) {
    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);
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
        head::sampling_probs(dl.get(), 1, k_vocab, k_vocab, p, dp.get(), ws, ctx.stream.get());
        ctx.sync();
        const auto got = dp.download();
        const auto ref = probs_oracle(l, k_vocab, p);
        double max_err = 0.0, sum = 0.0;
        std::size_t support_diff = 0;
        for (int i = 0; i < k_vocab; ++i) {
            max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
            sum += got[i];
            support_diff += ((got[i] > 0.0f) != (ref[i] > 0.0));
        }
        const bool pass = (max_err < 1e-5 && std::fabs(sum - 1.0) < 1e-4 && support_diff == 0);
        std::printf("%s sampling_probs T=%.2f k=%d p=%.2f cap=%.1f: max_err=%.2e sum=%.6f supp=%zu\n",
                    pass ? "PASS" : "FAIL", p.temperature, p.top_k, p.top_p, p.softcap, max_err, sum, support_diff);
        ok &= pass;
    }
    return ok;
}

bool test_sample_seed_and_uniform(const GpuContext& ctx, Rng& rng) {
    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);

    std::vector<float> l = randn(rng, static_cast<std::size_t>(2) * k_vocab_stride, 2.0);
    DeviceArray<float> dl(l);
    DeviceArray<int32_t> a(2), b(2), c(2), d(2), e(2);
    head::SamplerRng r1{7, 0}, r2{7, 0}, r3{7, 0};

    head::argmax(dl.get(), 2, k_vocab, k_vocab_stride, a.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.0f, 0, 1.0f, 30.0f}, r1, b.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {1.0f, 1, 1.0f, 30.0f}, r1, c.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.8f, 40, 0.9f, 30.0f}, r2, d.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.8f, 40, 0.9f, 30.0f}, r3, e.get(), ws, ctx.stream.get());

    const int n_u = 50000;
    DeviceArray<float> du(n_u);
    head::SamplerRng ru{99, 5};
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

bool test_verify_accept(const GpuContext& ctx, Rng& rng) {
    constexpr int k_v = 16;
    constexpr int k_m = 4;
    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);
    DeviceArray<float> probs_dev(head::verify_probs_bytes(8, k_v) / sizeof(float));
    DeviceArray<float> resid_dev(head::verify_resid_bytes(k_v) / sizeof(float));
    head::VerifyScratch vsc{probs_dev.get(), resid_dev.get(), nullptr, nullptr};

    bool ok = true;

    {
        std::vector<float> tgt(k_m * k_v, -10.0f);
        tgt[0 * k_v + 3] = 5.0f;
        tgt[1 * k_v + 7] = 5.0f;
        tgt[2 * k_v + 2] = 5.0f;
        tgt[3 * k_v + 9] = 5.0f;
        const std::vector<int32_t> drafts = {3, 7, 11};
        DeviceArray<float> dtgt(tgt), dlogits(std::vector<float>(3 * k_v, -10.0f));
        DeviceArray<int32_t> ddrafts(drafts), dcnt(std::vector<int32_t>{3});
        DeviceArray<head::AcceptResult> dout(1);
        head::SamplerRng sr{1, 0};

        for (draft::Mode mode : {draft::Mode::distribution, draft::Mode::greedy_only}) {
            draft::Proposal prop{};
            prop.mode = mode;
            prop.tokens_dev = ddrafts.get();
            prop.logits_dev = (mode == draft::Mode::distribution) ? dlogits.get() : nullptr;
            prop.count_dev = dcnt.get();
            prop.logits_stride_elems = k_v;
            prop.max_tokens = 3;
            head::verify_accept(dtgt.get(), k_m, k_v, k_v, prop, {0.0f, 0, 1.0f, 0.0f}, sr, vsc,
                                dout.get(), ws, ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[0];
            ok &= (res.accepted == 2 && res.next == 2);
        }
    }

    {
        const int trials = 12000;
        std::vector<double> target_p0(k_v), target_p1(k_v);
        double s0 = 0.0, s1 = 0.0;
        for (int i = 0; i < k_v; ++i) {
            target_p0[i] = (i == 5) ? 0.05 : (0.1 + 0.05 * (i % 4));
            target_p1[i] = 0.1 + 0.03 * i;
            s0 += target_p0[i];
            s1 += target_p1[i];
        }
        for (int i = 0; i < k_v; ++i) {
            target_p0[i] /= s0;
            target_p1[i] /= s1;
        }
        std::vector<float> tgt(2 * k_v);
        for (int i = 0; i < k_v; ++i) {
            tgt[i] = static_cast<float>(std::log(target_p0[i]));
            tgt[k_v + i] = static_cast<float>(std::log(target_p1[i]));
        }
        const int32_t d0 = 4;
        DeviceArray<float> dtgt(tgt);
        DeviceArray<int32_t> ddrafts(std::vector<int32_t>{d0});
        DeviceArray<head::AcceptResult> dout(trials);
        draft::Proposal prop{};
        prop.mode = draft::Mode::greedy_only;
        prop.tokens_dev = ddrafts.get();
        prop.logits_dev = nullptr;
        prop.max_tokens = 1;

        head::SamplerRng sr{4242, 0};
        for (int t = 0; t < trials; ++t) {
            head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, {1.0f, 0, 1.0f, 0.0f}, sr, vsc,
                                dout.get() + t, ws, ctx.stream.get());
        }
        ctx.sync();
        const auto res = dout.download();
        std::vector<long> counts0(k_v, 0);
        int acc_cnt = 0;
        for (int t = 0; t < trials; ++t) {
            if (res[t].accepted == 1) {
                ++counts0[d0];
                ++acc_cnt;
            } else {
                SEPPIA_TEST_CHECK(res[t].next != d0);
                ++counts0[res[t].next];
            }
        }
        const double acc_rate = static_cast<double>(acc_cnt) / trials;
        const double acc_sd = std::sqrt(target_p0[d0] * (1.0 - target_p0[d0]) / trials);
        ok &= (std::fabs(acc_rate - target_p0[d0]) <= 5.0 * acc_sd + 1e-9);
        double max_z = 0.0;
        for (int i = 0; i < k_v; ++i) {
            const double freq = static_cast<double>(counts0[i]) / trials;
            const double sd = std::sqrt(target_p0[i] * (1.0 - target_p0[i]) / trials + 1e-12);
            max_z = std::max(max_z, std::fabs(freq - target_p0[i]) / sd);
        }
        std::printf("%s verify_accept greedy_only point-mass T>0: acc=%.4f (want %.4f) max_z=%.2f\n",
                    (ok && max_z < 5.0) ? "PASS" : "FAIL", acc_rate, target_p0[d0], max_z);
        ok &= (max_z < 5.0);
    }

    {
        const int trials = 8000;
        std::vector<float> tgt(2 * k_v), dlog(k_v);
        for (int i = 0; i < k_v; ++i) {
            tgt[i] = static_cast<float>(rng.normal() * 1.2);
            tgt[k_v + i] = static_cast<float>(rng.normal() * 1.2);
            dlog[i] = static_cast<float>(rng.normal() * 1.2);
        }
        const auto p0 = probs_oracle(std::vector<float>(tgt.begin(), tgt.begin() + k_v), k_v, {0.9f, 0, 1.0f, 0.0f});
        const auto q0 = probs_oracle(dlog, k_v, {0.9f, 0, 1.0f, 0.0f});
        double expect_acc = 0.0;
        for (int i = 0; i < k_v; ++i) expect_acc += std::min(p0[i], q0[i]);

        DeviceArray<float> dtgt(tgt), ddlog(dlog);
        DeviceArray<int32_t> ddraft(1);
        DeviceArray<head::AcceptResult> dout(trials);
        draft::Proposal prop{};
        prop.mode = draft::Mode::distribution;
        prop.tokens_dev = ddraft.get();
        prop.logits_dev = ddlog.get();
        prop.logits_stride_elems = k_v;
        prop.max_tokens = 1;

        head::SamplerRng sr{777, 0};
        std::vector<long> counts(k_v, 0);
        int acc_cnt = 0;
        for (int t = 0; t < trials; ++t) {
            double u = rng.uniform();
            int32_t tok = 0;
            for (int i = 0; i < k_v; ++i) {
                if (u < q0[i]) { tok = i; break; }
                u -= q0[i];
            }
            ddraft.upload(std::vector<int32_t>{tok});
            head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, {0.9f, 0, 1.0f, 0.0f}, sr, vsc,
                                dout.get() + t, ws, ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[t];
            if (res.accepted == 1) {
                ++acc_cnt;
                ++counts[tok];
            } else {
                ++counts[res.next];
            }
        }
        const double acc_rate = static_cast<double>(acc_cnt) / trials;
        const double acc_sd = std::sqrt(expect_acc * (1.0 - expect_acc) / trials);
        double max_z = 0.0;
        for (int i = 0; i < k_v; ++i) {
            const double freq = static_cast<double>(counts[i]) / trials;
            const double sd = std::sqrt(p0[i] * (1.0 - p0[i]) / trials + 1e-12);
            max_z = std::max(max_z, std::fabs(freq - p0[i]) / sd);
        }
        const bool pass = (std::fabs(acc_rate - expect_acc) <= 5.0 * acc_sd + 1e-9 && max_z < 5.0);
        std::printf("%s verify_accept distribution T>0: acc=%.4f (want %.4f) max_z=%.2f\n",
                    pass ? "PASS" : "FAIL", acc_rate, expect_acc, max_z);
        ok &= pass;
    }

    {
        constexpr int k_sv = 4096;
        constexpr int k_sk = 16;
        constexpr int k_stride = head::k_max_sparse_topk;
        const int trials = 16000;
        const head::SamplingParams sp{1.0f, 20, 0.95f, 0.0f};

        std::vector<float> tgt(2 * k_sv, -20.0f);
        std::vector<int32_t> hot_ids = {
            5, 19, 102, 511, 1023, 1024, 1500, 2047, 2048, 2600,
            3071, 3072, 3500, 3900, 4000, 4095, 17, 888, 2222, 3333, 77, 1777
        };
        for (std::size_t i = 0; i < hot_ids.size(); ++i) {
            tgt[static_cast<std::size_t>(hot_ids[i])] = 3.5f - 0.14f * static_cast<float>(i);
            tgt[k_sv + static_cast<std::size_t>(hot_ids[i])] =
                2.5f - 0.10f * static_cast<float>((i + 5) % hot_ids.size());
        }
        const auto p0 = probs_oracle(std::vector<float>(tgt.begin(), tgt.begin() + k_sv), k_sv, sp);

        std::vector<int32_t> s_ids(k_stride, -1);
        std::vector<float> s_probs(k_stride, 0.0f);
        std::vector<double> q_full(k_sv, 0.0);
        double q_sum = 0.0;
        for (int k = 0; k < k_sk; ++k) {
            const int32_t id = (k < 12) ? hot_ids[static_cast<std::size_t>(k)]
                                        : (100 + k * 250);
            s_ids[static_cast<std::size_t>(k)] = id;
            const double w = std::exp(2.2 - 0.18 * k);
            q_full[static_cast<std::size_t>(id)] += w;
            q_sum += w;
        }
        for (int k = 0; k < k_sk; ++k) {
            const int32_t id = s_ids[static_cast<std::size_t>(k)];
            const float pr = static_cast<float>(q_full[static_cast<std::size_t>(id)] / q_sum);
            s_probs[static_cast<std::size_t>(k)] = pr;
        }
        double norm_fix = 0.0;
        for (int k = 0; k < k_sk; ++k) norm_fix += s_probs[static_cast<std::size_t>(k)];
        for (int k = 0; k < k_sk; ++k) {
            s_probs[static_cast<std::size_t>(k)] =
                static_cast<float>(s_probs[static_cast<std::size_t>(k)] / norm_fix);
        }
        std::fill(q_full.begin(), q_full.end(), 0.0);
        for (int k = 0; k < k_sk; ++k) {
            q_full[static_cast<std::size_t>(s_ids[static_cast<std::size_t>(k)])] +=
                s_probs[static_cast<std::size_t>(k)];
        }
        double expect_acc = 0.0;
        for (int i = 0; i < k_sv; ++i) expect_acc += std::min(p0[i], q_full[i]);

        DeviceArray<float> s_probs_ws(head::verify_probs_bytes(8, k_sv) / sizeof(float));
        DeviceArray<float> s_resid_ws(head::verify_resid_bytes(k_sv) / sizeof(float));
        DeviceArray<float> dtgt(tgt);
        DeviceArray<int32_t> ds_ids(s_ids);
        DeviceArray<float> ds_probs(s_probs);
        DeviceArray<int32_t> ddraft(1);
        DeviceArray<head::AcceptResult> dout(1);

        head::VerifyScratch vsc_sp{s_probs_ws.get(), s_resid_ws.get(), nullptr, nullptr};
        draft::Proposal prop{};
        prop.mode = draft::Mode::greedy_only;
        prop.tokens_dev = ddraft.get();
        prop.max_tokens = 1;
        prop.sparse_ids_dev = ds_ids.get();
        prop.sparse_probs_dev = ds_probs.get();
        prop.sparse_stride_elems = k_stride;
        prop.sparse_k_elems = k_sk;

        head::SamplerRng sr{9911, 0};
        std::vector<long> counts(k_sv, 0);
        int acc_cnt = 0;
        for (int t = 0; t < trials; ++t) {
            double u = rng.uniform();
            int32_t tok = s_ids[0];
            for (int k = 0; k < k_sk; ++k) {
                const double pk = s_probs[static_cast<std::size_t>(k)];
                if (u < pk) {
                    tok = s_ids[static_cast<std::size_t>(k)];
                    break;
                }
                u -= pk;
            }
            ddraft.upload(std::vector<int32_t>{tok});
            head::verify_accept(dtgt.get(), 2, k_sv, k_sv, prop, sp, sr, vsc_sp, dout.get(), ws,
                                ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[0];
            if (res.accepted == 1) {
                ++acc_cnt;
                ++counts[static_cast<std::size_t>(tok)];
            } else {
                ++counts[static_cast<std::size_t>(res.next)];
            }
        }
        const double acc_rate = static_cast<double>(acc_cnt) / trials;
        const double acc_sd = std::sqrt(expect_acc * (1.0 - expect_acc) / trials + 1e-12);
        double max_z = 0.0;
        bool zero_leak = false;
        for (int i = 0; i < k_sv; ++i) {
            if (p0[i] == 0.0 && counts[i] > 0) zero_leak = true;
            if (p0[i] > 0.0) {
                const double freq = static_cast<double>(counts[i]) / trials;
                const double sd = std::sqrt(p0[i] * (1.0 - p0[i]) / trials + 1e-12);
                max_z = std::max(max_z, std::fabs(freq - p0[i]) / sd);
            }
        }
        const bool pass = (!zero_leak && std::fabs(acc_rate - expect_acc) <= 5.0 * acc_sd + 1e-9 &&
                           max_z < 5.0);
        std::printf(
            "%s verify_accept sparse_distribution T=1.0 top_k=20 top_p=0.95: acc=%.4f (want %.4f) max_z=%.2f leak=%d\n",
            pass ? "PASS" : "FAIL", acc_rate, expect_acc, max_z, zero_leak ? 1 : 0);
        ok &= pass;

        std::vector<float> tgt4(4 * k_sv, -20.0f);
        std::vector<int32_t> ids4(3 * k_stride, -1);
        std::vector<float> probs4(3 * k_stride, 0.0f);
        std::vector<int32_t> drafts4(3, 0);
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 8; ++k) {
                const int32_t id = (r * 1024 + k * 71) % k_sv;
                tgt4[static_cast<std::size_t>(r) * k_sv + id] = 4.0f - 0.3f * k;
            }
        }
        for (int r = 0; r < 3; ++r) {
            const auto pr = probs_oracle(
                std::vector<float>(tgt4.begin() + r * k_sv, tgt4.begin() + (r + 1) * k_sv), k_sv,
                sp);
            int slot = 0;
            for (int i = 0; i < k_sv && slot < k_stride; ++i) {
                if (pr[i] > 0.0) {
                    ids4[static_cast<std::size_t>(r) * k_stride + slot] = i;
                    probs4[static_cast<std::size_t>(r) * k_stride + slot] =
                        static_cast<float>(pr[i]);
                    ++slot;
                }
            }
            drafts4[static_cast<std::size_t>(r)] = ids4[static_cast<std::size_t>(r) * k_stride];
        }
        DeviceArray<float> dtgt4(tgt4);
        DeviceArray<int32_t> dids4(ids4), ddrafts4(drafts4);
        DeviceArray<float> dprobs4(probs4);
        head::VerifyScratch vsc4{s_probs_ws.get(), s_resid_ws.get(), nullptr, nullptr};
        draft::Proposal prop4{};
        prop4.mode = draft::Mode::greedy_only;
        prop4.tokens_dev = ddrafts4.get();
        prop4.max_tokens = 3;
        prop4.sparse_ids_dev = dids4.get();
        prop4.sparse_probs_dev = dprobs4.get();
        prop4.sparse_stride_elems = k_stride;
        prop4.sparse_k_elems = 8;
        head::verify_accept(dtgt4.get(), 4, k_sv, k_sv, prop4, sp, sr, vsc4, dout.get(), ws,
                            ctx.stream.get());
        ctx.sync();
        const auto res4 = dout.download()[0];
        const auto p3 = probs_oracle(
            std::vector<float>(tgt4.begin() + 3 * k_sv, tgt4.begin() + 4 * k_sv), k_sv, sp);
        const bool perfect_ok = (res4.accepted == 3 && res4.next >= 0 && res4.next < k_sv &&
                                 p3[static_cast<std::size_t>(res4.next)] > 0.0);
        std::printf("%s verify_accept sparse exact-match 3/3 accept: acc=%d next=%d\n",
                    perfect_ok ? "PASS" : "FAIL", res4.accepted, res4.next);
        ok &= perfect_ok;
    }

    {
        constexpr int k_elems = 24;
        constexpr int k_req = 12;
        constexpr float k_top_p = 0.85f;
        constexpr float k_temp = 0.9f;
        std::vector<int32_t> ids(k_elems);
        std::vector<float> logits(k_elems);
        for (int i = 0; i < k_elems; ++i) {
            ids[static_cast<std::size_t>(i)] = 100 + ((i * 7) % k_elems) * 13;
            logits[static_cast<std::size_t>(i)] = static_cast<float>(rng.normal() * 1.4);
        }

        std::vector<int> order(k_elems);
        for (int i = 0; i < k_elems; ++i) order[static_cast<std::size_t>(i)] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (logits[a] != logits[b]) return logits[a] > logits[b];
            return ids[a] < ids[b];
        });
        const double max_v = logits[order[0]];
        std::vector<double> ref_p(k_elems, 0.0);
        double z = 0.0;
        for (int r = 0; r < k_req; ++r) {
            ref_p[r] = std::exp((logits[order[r]] - max_v) / k_temp);
            z += ref_p[r];
        }
        for (int r = 0; r < k_req; ++r) ref_p[r] /= z;
        double cdf = 0.0;
        double z2 = 0.0;
        for (int r = 0; r < k_req; ++r) {
            const bool keep = (r == 0) || (cdf < k_top_p);
            cdf += ref_p[r];
            if (!keep) ref_p[r] = 0.0;
            z2 += ref_p[r];
        }
        for (int r = 0; r < k_req; ++r) ref_p[r] /= z2;

        DeviceArray<int32_t> dids(ids), dout_tok(1), dsparse_ids(k_elems);
        DeviceArray<float> dlogits(logits), dsparse_probs(k_elems), dout_top_p(1);
        DeviceArray<float> dtemp(std::vector<float>{k_temp});
        DeviceArray<int32_t> dtopk(std::vector<int32_t>{k_req});
        DeviceArray<float> dtopp(std::vector<float>{k_top_p});
        DeviceArray<uint64_t> dseed(1);

        const int trials = 8000;
        std::vector<long> counts(k_elems, 0);
        bool prob_ok = true;
        for (int t = 0; t < trials; ++t) {
            dseed.upload(std::vector<uint64_t>{static_cast<uint64_t>(t + 1) * 1000003ULL});
            head::sample_sparse_topk(dids.get(), dlogits.get(), k_elems, dtemp.get(), dtopk.get(),
                                     dtopp.get(), dseed.get(), 0, dout_tok.get(),
                                     dsparse_ids.get(), dsparse_probs.get(), ctx.stream.get(),
                                     dout_top_p.get());
            ctx.sync();
            if (t == 0) {
                const auto g_ids = dsparse_ids.download();
                const auto g_p = dsparse_probs.download();
                if (std::fabs(dout_top_p.download()[0] - static_cast<float>(ref_p[0])) > 1e-5f) {
                    prob_ok = false;
                }
                for (int r = 0; r < k_elems; ++r) {
                    const int32_t want_id = (ref_p[r] > 0.0) ? ids[order[r]] : -1;
                    if (g_ids[r] != want_id || std::fabs(g_p[r] - ref_p[r]) > 1e-4) {
                        prob_ok = false;
                    }
                }
            }
            const int32_t tok = dout_tok.download()[0];
            int found = -1;
            for (int r = 0; r < k_elems; ++r) {
                if (ids[order[r]] == tok) {
                    found = r;
                    break;
                }
            }
            if (found < 0 || ref_p[found] == 0.0) {
                prob_ok = false;
            } else {
                ++counts[found];
            }
        }
        double max_z = 0.0;
        for (int r = 0; r < k_elems; ++r) {
            if (ref_p[r] > 0.0) {
                const double freq = static_cast<double>(counts[r]) / trials;
                const double sd = std::sqrt(ref_p[r] * (1.0 - ref_p[r]) / trials + 1e-12);
                max_z = std::max(max_z, std::fabs(freq - ref_p[r]) / sd);
            }
        }
        const bool pass = prob_ok && max_z < 5.0;
        std::printf("%s sample_sparse_topk T=0.9 top_k=12 top_p=0.85: prob_ok=%d max_z=%.2f\n",
                    pass ? "PASS" : "FAIL", prob_ok ? 1 : 0, max_z);
        ok &= pass;
    }

    {
        constexpr int k_sv = 4096;
        constexpr int k_sk = 16;
        constexpr int k_m = 3;
        std::vector<float> t_logits(static_cast<std::size_t>(k_m) * k_sv, -20.0f);
        const int32_t s0_ids[6] = {12, 513, 1025, 2049, 3073, 4090};
        const float s0_t[6] = {2.4f, 2.1f, 1.5f, 1.0f, 0.4f, -0.2f};
        const float s0_q[6] = {0.42f, 0.28f, 0.14f, 0.09f, 0.05f, 0.02f};
        for (int i = 0; i < 6; ++i) t_logits[s0_ids[i]] = s0_t[i];
        const int32_t s1_ids[4] = {77, 1111, 2222, 3333};
        const float s1_t[4] = {2.2f, 1.4f, 0.9f, 0.1f};
        for (int i = 0; i < 4; ++i) t_logits[k_sv + s1_ids[i]] = s1_t[i];
        t_logits[2 * k_sv + 888] = 5.0f;

        const head::SamplingParams sp{1.0f, 20, 0.95f, 0.0f};
        const std::vector<float> row0(t_logits.begin(), t_logits.begin() + k_sv);
        const std::vector<float> row1(t_logits.begin() + k_sv, t_logits.begin() + 2 * k_sv);
        std::vector<double> p0_ref = probs_oracle(row0, k_sv, sp);
        std::vector<double> p1_ref = probs_oracle(row1, k_sv, sp);

        std::vector<int32_t> sp_ids(2 * k_sk, -1);
        std::vector<float> sp_probs(2 * k_sk, 0.0f);
        for (int i = 0; i < 6; ++i) {
            sp_ids[i] = s0_ids[i];
            sp_probs[i] = s0_q[i];
        }
        sp_ids[k_sk] = s1_ids[0];
        sp_probs[k_sk] = 1.0f;

        DeviceArray<float> d_tlog(t_logits);
        DeviceArray<int32_t> d_sp_ids(sp_ids);
        DeviceArray<float> d_sp_probs(sp_probs);
        DeviceArray<int32_t> d_draft(2);
        DeviceArray<float> d_probs(static_cast<std::size_t>(k_m) * k_sv);
        DeviceArray<float> d_resid(k_sv);
        DeviceArray<head::AcceptResult> d_acc(1);
        DeviceArray<uint8_t> d_ws2;
        DeviceArray<uint32_t> d_cnt2;
        const head::Workspace ws2 = alloc_ws(k_m, d_ws2, d_cnt2);
        const head::VerifyScratch vsc2{d_probs.get(), d_resid.get(), nullptr, nullptr};

        draft::Proposal prop{};
        prop.mode = draft::Mode::greedy_only;
        prop.tokens_dev = d_draft.get();
        prop.max_tokens = 2;
        prop.host_count = 2;
        prop.sparse_ids_dev = d_sp_ids.get();
        prop.sparse_probs_dev = d_sp_probs.get();
        prop.sparse_stride_elems = k_sk;
        prop.sparse_k_elems = k_sk;

        head::SamplerRng sr{77123ULL, 0ULL};
        std::vector<int> cnt0(k_sv, 0);
        std::vector<int> cnt1(k_sv, 0);
        int s1_seen = 0;
        int s1_acc = 0;
        constexpr int trials = 16000;
        for (int t = 0; t < trials; ++t) {
            const double u = rng.uniform(0.0, 1.0);
            double cdf = 0.0;
            int32_t d0 = s0_ids[0];
            for (int i = 0; i < 6; ++i) {
                cdf += s0_q[i];
                if (u < cdf) {
                    d0 = s0_ids[i];
                    break;
                }
            }
            d_draft.upload(std::vector<int32_t>{d0, s1_ids[0]});
            head::verify_accept(d_tlog.get(), k_m, k_sv, k_sv, prop, sp, sr, vsc2, d_acc.get(),
                                ws2, ctx.stream.get());
            ctx.sync();
            const head::AcceptResult r = d_acc.download()[0];
            const int32_t em0 = (r.accepted >= 1) ? d0 : r.next;
            ++cnt0[em0];
            if (r.accepted >= 1) {
                ++s1_seen;
                const int32_t em1 = (r.accepted >= 2) ? s1_ids[0] : r.next;
                if (r.accepted >= 2) ++s1_acc;
                ++cnt1[em1];
            }
        }
        double max_z0 = 0.0;
        double max_z1 = 0.0;
        int leak = 0;
        for (int v = 0; v < k_sv; ++v) {
            if (p0_ref[v] == 0.0 && cnt0[v] > 0) ++leak;
            if (p0_ref[v] > 0.0) {
                const double f = static_cast<double>(cnt0[v]) / trials;
                const double sd = std::sqrt(p0_ref[v] * (1.0 - p0_ref[v]) / trials + 1e-12);
                max_z0 = std::max(max_z0, std::fabs(f - p0_ref[v]) / sd);
            }
            if (p1_ref[v] == 0.0 && cnt1[v] > 0) ++leak;
            if (p1_ref[v] > 0.0 && s1_seen > 0) {
                const double f = static_cast<double>(cnt1[v]) / s1_seen;
                const double sd = std::sqrt(p1_ref[v] * (1.0 - p1_ref[v]) / s1_seen + 1e-12);
                max_z1 = std::max(max_z1, std::fabs(f - p1_ref[v]) / sd);
            }
        }
        const double acc1 = static_cast<double>(s1_acc) / std::max(s1_seen, 1);
        const bool pass = (leak == 0 && max_z0 < 4.5 && max_z1 < 4.5 &&
                           std::fabs(acc1 - p1_ref[s1_ids[0]]) < 0.025);
        std::printf(
            "%s verify_accept mixed sparse+pointmass suffix T=1.0: max_z0=%.2f max_z1=%.2f "
            "s1_acc=%.4f(want %.4f) leak=%d\n",
            pass ? "PASS" : "FAIL", max_z0, max_z1, acc1, p1_ref[s1_ids[0]], leak);
        ok &= pass;
    }

    return ok;
}

bool test_bitmask_and_softcap(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_rows = 4;
    constexpr int k_bm_vocab = 1003;
    constexpr int k_stride = 1024;
    const int words = head::bitmask_words(k_bm_vocab);
    const int bm_stride = head::bitmask_stride_words(k_bm_vocab);

    std::vector<float> h_logits(static_cast<std::size_t>(k_rows) * k_stride, 0.0f);
    std::vector<uint32_t> h_mask(static_cast<std::size_t>(k_rows) * bm_stride, 0u);

    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_bm_vocab; ++v) {
            h_logits[static_cast<std::size_t>(r) * k_stride + v] =
                50.0f + static_cast<float>(rng.normal());
        }
        if (r == 0) {
            for (int w = 0; w < words; ++w) {
                h_mask[static_cast<std::size_t>(r) * bm_stride + w] = 0xFFFFFFFFu;
            }
        } else {
            const int a0 = (r * 97) % k_bm_vocab;
            const int a1 = (r * 313 + 17) % k_bm_vocab;
            const int a2 = k_bm_vocab - 1;
            for (int id : {a0, a1, a2}) {
                h_mask[static_cast<std::size_t>(r) * bm_stride + (id >> 5)] |=
                    (uint32_t{1} << (id & 31));
                h_logits[static_cast<std::size_t>(r) * k_stride + id] = -5.0f;
            }
        }
    }

    DeviceArray<float> d_logits(h_logits.size());
    DeviceArray<uint32_t> d_mask(h_mask.size());
    d_logits.upload(h_logits);
    d_mask.upload(h_mask);

    head::apply_bitmask(d_logits.get(), d_mask.get(), k_rows, k_bm_vocab, k_stride, bm_stride,
                        ctx.stream.get());
    ctx.sync();

    const std::vector<float> out_logits = d_logits.download();
    bool mask_exact = true;
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_bm_vocab; ++v) {
            const uint32_t w = h_mask[static_cast<std::size_t>(r) * bm_stride + (v >> 5)];
            const bool allow = ((w >> (v & 31)) & 1u) != 0u;
            const float got = out_logits[static_cast<std::size_t>(r) * k_stride + v];
            const float orig = h_logits[static_cast<std::size_t>(r) * k_stride + v];
            if (allow) {
                if (got != orig) mask_exact = false;
            } else {
                if (!(std::isinf(got) && got < 0.0f)) mask_exact = false;
            }
        }
    }
    std::printf("%s apply_bitmask exact values\n", mask_exact ? "PASS" : "FAIL");
    ok &= mask_exact;

    DeviceArray<uint8_t> d_ws;
    DeviceArray<uint32_t> d_cnt;
    const head::Workspace ws = alloc_ws(k_rows, d_ws, d_cnt);

    DeviceArray<float> d_probs(static_cast<std::size_t>(k_rows) * k_bm_vocab);
    const head::SamplingParams sp{0.8f, 32, 0.95f, 30.0f};
    head::sampling_probs(d_logits.get(), k_rows, k_bm_vocab, k_stride, sp, d_probs.get(), ws,
                         ctx.stream.get());
    ctx.sync();
    const std::vector<float> probs = d_probs.download();

    bool probs_ok = true;
    for (int r = 1; r < k_rows; ++r) {
        double sum_allowed = 0.0;
        for (int v = 0; v < k_bm_vocab; ++v) {
            const uint32_t w = h_mask[static_cast<std::size_t>(r) * bm_stride + (v >> 5)];
            const bool allow = ((w >> (v & 31)) & 1u) != 0u;
            const float p = probs[static_cast<std::size_t>(r) * k_bm_vocab + v];
            if (!allow && p != 0.0f) probs_ok = false;
            if (allow) sum_allowed += p;
        }
        if (std::fabs(sum_allowed - 1.0) > 1e-4) probs_ok = false;
    }
    std::printf("%s apply_bitmask + softcap sampling_probs\n", probs_ok ? "PASS" : "FAIL");
    ok &= probs_ok;

    DeviceArray<int32_t> d_sampled(k_rows);
    head::SamplerRng sr{4242, 0};
    bool sample_ok = true;
    for (int trial = 0; trial < 32; ++trial) {
        head::sample(d_logits.get(), k_rows, k_bm_vocab, k_stride, sp, sr, d_sampled.get(), ws,
                     ctx.stream.get());
        ctx.sync();
        const std::vector<int32_t> got = d_sampled.download();
        for (int r = 1; r < k_rows; ++r) {
            const int32_t id = got[static_cast<std::size_t>(r)];
            if (id < 0 || id >= k_bm_vocab) {
                sample_ok = false;
                continue;
            }
            const uint32_t w = h_mask[static_cast<std::size_t>(r) * bm_stride + (id >> 5)];
            if (((w >> (id & 31)) & 1u) == 0u) sample_ok = false;
        }
    }
    std::printf("%s apply_bitmask + softcap sample (32 trials)\n", sample_ok ? "PASS" : "FAIL");
    ok &= sample_ok;
    return ok;
}

bool test_penalties_bias_and_counts(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_rows = 4;
    constexpr int k_v = 2048;
    constexpr int k_stride = 2304;

    std::vector<float> h_orig(static_cast<std::size_t>(k_rows) * k_stride, 0.0f);
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_v; ++v) {
            h_orig[static_cast<std::size_t>(r) * k_stride + v] =
                static_cast<float>(rng.normal()) * 4.0f;
        }
    }
    std::vector<uint32_t> h_counts(k_v, 0u);
    h_counts[7] = 1u;
    h_counts[42] = 3u;
    h_counts[1025] = 2u;
    std::vector<int32_t> h_draft = {42, 99, 42};

    DeviceArray<uint32_t> d_counts(k_v);
    d_counts.zero();
    std::vector<int32_t> inc_toks = {7, 42, 42, 42, 1025, 1025, 500};
    std::vector<int32_t> dec_toks = {500, 500, 500};
    DeviceArray<int32_t> d_inc(inc_toks.size());
    DeviceArray<int32_t> d_dec(dec_toks.size());
    d_inc.upload(inc_toks);
    d_dec.upload(dec_toks);
    head::update_token_counts(d_counts.get(), d_inc.get(), static_cast<int>(inc_toks.size()), 1,
                              k_v, ctx.stream.get());
    head::update_token_counts(d_counts.get(), d_dec.get(), static_cast<int>(dec_toks.size()), -1,
                              k_v, ctx.stream.get());
    ctx.sync();
    const std::vector<uint32_t> got_counts = d_counts.download();
    const bool counts_ok = (got_counts == h_counts);
    std::printf("%s update_token_counts inc/dec/clamp\n", counts_ok ? "PASS" : "FAIL");
    ok &= counts_ok;

    DeviceArray<float> d_logits(h_orig.size());
    DeviceArray<int32_t> d_draft(h_draft.size());
    d_logits.upload(h_orig);
    d_draft.upload(h_draft);

    const head::PenaltyParams pp{0.8f, 0.4f, 1.25f};
    head::apply_penalties(d_logits.get(), d_counts.get(), d_draft.get(), k_rows, k_v, k_stride, pp,
                          ctx.stream.get());

    const std::vector<int32_t> bias_ids = {0, 42, 777};
    const std::vector<float> bias_vals = {-100.0f, 3.5f, 100.0f};
    DeviceArray<int32_t> d_bids(bias_ids.size());
    DeviceArray<float> d_bvals(bias_vals.size());
    d_bids.upload(bias_ids);
    d_bvals.upload(bias_vals);
    head::apply_logit_bias(d_logits.get(), d_bids.get(), d_bvals.get(),
                           static_cast<int>(bias_ids.size()), k_rows, k_v, k_stride,
                           ctx.stream.get());
    ctx.sync();

    const std::vector<float> got_logits = d_logits.download();
    bool math_ok = true;
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_v; ++v) {
            float ref = h_orig[static_cast<std::size_t>(r) * k_stride + v];
            int c = static_cast<int>(h_counts[static_cast<std::size_t>(v)]);
            for (int j = 0; j < r; ++j) {
                if (h_draft[static_cast<std::size_t>(j)] == v) ++c;
            }
            if (c > 0) {
                ref = ref > 0.0f ? (ref / pp.repeat) : (ref * pp.repeat);
                ref -= pp.frequency * static_cast<float>(c);
                ref -= pp.presence;
            }
            for (std::size_t bi = 0; bi < bias_ids.size(); ++bi) {
                if (bias_ids[bi] == v) ref += bias_vals[bi];
            }
            const float got = got_logits[static_cast<std::size_t>(r) * k_stride + v];
            if (std::fabs(got - ref) > 1e-5f) math_ok = false;
        }
    }
    std::printf("%s apply_penalties + apply_logit_bias exact oracle\n", math_ok ? "PASS" : "FAIL");
    ok &= math_ok;

    DeviceArray<uint8_t> d_ws;
    DeviceArray<uint32_t> d_cnt;
    const head::Workspace ws = alloc_ws(k_rows, d_ws, d_cnt);
    DeviceArray<float> d_spec_logits(h_orig.size());
    d_spec_logits.upload(h_orig);
    head::apply_penalties(d_spec_logits.get(), d_counts.get(), d_draft.get(), k_rows, k_v, k_stride,
                          pp, ctx.stream.get());
    DeviceArray<float> d_spec_probs(static_cast<std::size_t>(k_rows) * k_v);
    const head::SamplingParams sp{0.9f, 0, 1.0f, 0.0f, 0.05f};
    head::sampling_probs(d_spec_logits.get(), k_rows, k_v, k_stride, sp, d_spec_probs.get(), ws,
                         ctx.stream.get());
    ctx.sync();
    const std::vector<float> spec_probs = d_spec_probs.download();

    DeviceArray<uint32_t> d_seq_counts(k_v);
    d_seq_counts.upload(h_counts);
    DeviceArray<float> d_row(k_v);
    DeviceArray<float> d_row_probs(k_v);
    DeviceArray<int32_t> d_one_tok(1);
    std::vector<int32_t> seq_argmax(k_rows, -1);
    DeviceArray<int32_t> d_one_arg(1);
    bool equiv_ok = true;
    for (int r = 0; r < k_rows; ++r) {
        std::vector<float> row(h_orig.begin() + static_cast<std::ptrdiff_t>(r) * k_stride,
                               h_orig.begin() + static_cast<std::ptrdiff_t>(r) * k_stride + k_v);
        d_row.upload(row);
        head::apply_penalties(d_row.get(), d_seq_counts.get(), nullptr, 1, k_v, k_v, pp,
                              ctx.stream.get());
        head::sampling_probs(d_row.get(), 1, k_v, k_v, sp, d_row_probs.get(), ws, ctx.stream.get());
        head::argmax(d_row.get(), 1, k_v, k_v, d_one_arg.get(), ws, ctx.stream.get());
        ctx.sync();
        seq_argmax[static_cast<std::size_t>(r)] = d_one_arg.download()[0];
        const std::vector<float> seq_p = d_row_probs.download();
        for (int v = 0; v < k_v; ++v) {
            const float diff = std::fabs(spec_probs[static_cast<std::size_t>(r) * k_v + v] -
                                         seq_p[static_cast<std::size_t>(v)]);
            if (diff > 1e-5f) equiv_ok = false;
        }
        if (r < k_rows - 1) {
            const std::vector<int32_t> one = {h_draft[static_cast<std::size_t>(r)]};
            d_one_tok.upload(one);
            head::update_token_counts(d_seq_counts.get(), d_one_tok.get(), 1, 1, k_v,
                                      ctx.stream.get());
        }
    }

    draft::Proposal greedy_prop{};
    greedy_prop.mode = draft::Mode::greedy_only;
    greedy_prop.tokens_dev = d_draft.get();
    greedy_prop.max_tokens = k_rows - 1;
    greedy_prop.host_count = k_rows - 1;
    DeviceArray<head::AcceptResult> d_acc(1);
    head::SamplerRng vrng{1234ULL, 0ULL};
    const head::SamplingParams greedy_sp{0.0f, 0, 1.0f, 0.0f, 0.0f};
    const head::VerifyScratch vsc{};
    head::verify_accept(d_spec_logits.get(), k_rows, k_v, k_stride, greedy_prop, greedy_sp, vrng,
                        vsc, d_acc.get(), ws, ctx.stream.get());
    ctx.sync();
    const head::AcceptResult got_acc = d_acc.download()[0];
    int ref_acc = 0;
    while (ref_acc < k_rows - 1 &&
           seq_argmax[static_cast<std::size_t>(ref_acc)] == h_draft[static_cast<std::size_t>(ref_acc)]) {
        ++ref_acc;
    }
    const int32_t ref_next = seq_argmax[static_cast<std::size_t>(ref_acc)];
    if (got_acc.accepted != ref_acc || got_acc.next != ref_next) equiv_ok = false;

    std::printf("%s spec m=4 vs sequential m=1 penalties+min_p+verify_accept equivalence\n",
                equiv_ok ? "PASS" : "FAIL");
    ok &= equiv_ok;

    constexpr int k_mod_v = 256;
    DeviceArray<std::byte> d_pen(models::penalty_dev_bytes(k_mod_v));
    std::vector<std::byte> h_pen(models::penalty_host_bytes());
    models::PenaltyBuf pbuf{};
    models::bind_penalty_dev(d_pen.get(), k_mod_v, pbuf);
    models::bind_penalty_host(h_pen.data(), pbuf);

    const std::vector<int32_t> prompt_ids = {10, 10, 20};
    const std::vector<float> base_logits(k_mod_v, 2.0f);
    DeviceArray<float> d_src(k_mod_v);
    DeviceArray<float> d_dst(k_mod_v);
    d_src.upload(base_logits);

    auto run_modifier_case = [&](int repeat_last_n, std::initializer_list<int32_t> gen_toks) {
        Sampling sp_cfg{};
        sp_cfg.presence_penalty = 1.0f;
        sp_cfg.frequency_penalty = 0.5f;
        sp_cfg.repeat_penalty = 1.0f;
        sp_cfg.repeat_last_n = repeat_last_n;
        models::LogitModifier mod;
        mod.begin(pbuf, sp_cfg, prompt_ids, ctx.stream.get());
        for (int32_t tok : gen_toks) {
            const int32_t one[1] = {tok};
            mod.commit(one, ctx.stream.get());
        }
        (void)mod.apply(d_src.get(), d_dst.get(), nullptr, 1, k_mod_v, ctx.stream.get());
        ctx.sync();
        return d_dst.download();
    };

    bool rln_ok = true;
    const std::vector<float> out_zero = run_modifier_case(0, {30, 30, 40});
    rln_ok &= std::fabs(out_zero[10] - 2.0f) < 1e-5f;
    rln_ok &= std::fabs(out_zero[20] - 2.0f) < 1e-5f;
    rln_ok &= std::fabs(out_zero[30] - (2.0f - 1.0f - 0.5f * 2.0f)) < 1e-5f;
    rln_ok &= std::fabs(out_zero[40] - (2.0f - 1.0f - 0.5f * 1.0f)) < 1e-5f;

    const std::vector<float> out_win2 = run_modifier_case(2, {30, 40, 50});
    rln_ok &= std::fabs(out_win2[10] - 2.0f) < 1e-5f;
    rln_ok &= std::fabs(out_win2[30] - 2.0f) < 1e-5f;
    rln_ok &= std::fabs(out_win2[40] - (2.0f - 1.0f - 0.5f * 1.0f)) < 1e-5f;
    rln_ok &= std::fabs(out_win2[50] - (2.0f - 1.0f - 0.5f * 1.0f)) < 1e-5f;

    const std::vector<float> out_all = run_modifier_case(-1, {10, 30});
    rln_ok &= std::fabs(out_all[10] - (2.0f - 1.0f - 0.5f * 3.0f)) < 1e-5f;
    rln_ok &= std::fabs(out_all[20] - (2.0f - 1.0f - 0.5f * 1.0f)) < 1e-5f;
    rln_ok &= std::fabs(out_all[30] - (2.0f - 1.0f - 0.5f * 1.0f)) < 1e-5f;
    rln_ok &= std::fabs(out_all[40] - 2.0f) < 1e-5f;

    std::printf("%s LogitModifier repeat_last_n={0, 2, -1} semantics\n", rln_ok ? "PASS" : "FAIL");
    ok &= rln_ok;
    return ok;
}

bool test_min_p_sampling(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    for (int rows : {2, 10}) {
        constexpr int k_v = 4096;
        std::vector<float> h_logits(static_cast<std::size_t>(rows) * k_v);
        for (float& x : h_logits) x = static_cast<float>(rng.normal()) * 3.0f;

        DeviceArray<float> d_logits(h_logits.size());
        d_logits.upload(h_logits);
        DeviceArray<uint8_t> d_ws;
        DeviceArray<uint32_t> d_cnt;
        const head::Workspace ws = alloc_ws(rows, d_ws, d_cnt);
        DeviceArray<float> d_probs(h_logits.size());
        DeviceArray<int32_t> d_out(rows);

        for (const head::SamplingParams sp :
             {head::SamplingParams{0.8f, 0, 1.0f, 0.0f, 0.1f},
              head::SamplingParams{0.9f, 64, 0.95f, 0.0f, 0.05f},
              head::SamplingParams{1.0f, 0, 1.0f, 0.0f, 1.0f}}) {
            head::sampling_probs(d_logits.get(), rows, k_v, k_v, sp, d_probs.get(), ws,
                                 ctx.stream.get());
            ctx.sync();
            const std::vector<float> got_p = d_probs.download();

            double max_err = 0.0;
            for (int r = 0; r < rows; ++r) {
                std::vector<float> row(h_logits.begin() + static_cast<std::ptrdiff_t>(r) * k_v,
                                       h_logits.begin() + static_cast<std::ptrdiff_t>(r + 1) * k_v);
                const std::vector<double> ref = probs_oracle(row, k_v, sp);
                for (int v = 0; v < k_v; ++v) {
                    max_err = std::max(
                        max_err,
                        std::fabs(static_cast<double>(got_p[static_cast<std::size_t>(r) * k_v + v]) -
                                  ref[static_cast<std::size_t>(v)]));
                }
            }
            const bool p_ok = max_err < 1e-4;
            std::printf("%s min_p=%.2f top_k=%d top_p=%.2f rows=%d probs max_err=%.2e\n",
                        p_ok ? "PASS" : "FAIL", sp.min_p, sp.top_k, sp.top_p, rows, max_err);
            ok &= p_ok;

            head::SamplerRng sr{777, 0};
            bool s_ok = true;
            for (int trial = 0; trial < 16; ++trial) {
                head::sample(d_logits.get(), rows, k_v, k_v, sp, sr, d_out.get(), ws,
                             ctx.stream.get());
                ctx.sync();
                const std::vector<int32_t> toks = d_out.download();
                for (int r = 0; r < rows; ++r) {
                    const int32_t id = toks[static_cast<std::size_t>(r)];
                    if (id < 0 || id >= k_v ||
                        got_p[static_cast<std::size_t>(r) * k_v + id] <= 0.0f) {
                        s_ok = false;
                    }
                }
            }
            std::printf("%s min_p=%.2f rows=%d sample support check\n", s_ok ? "PASS" : "FAIL",
                        sp.min_p, rows);
            ok &= s_ok;
        }
    }
    return ok;
}

bool test_topk_softcap(GpuContext& ctx) {
    constexpr int k_top_k = 4;
    constexpr int k_batch = 256;
    constexpr int k_rounds = 16;
    constexpr int k_trials = k_batch * k_rounds;
    const std::vector<int32_t> base_ids = {101, 202, 303, 404};
    const std::vector<float> base_vals = {120.0f, 60.0f, 30.0f, 0.0f};
    std::vector<int32_t> h_ids(static_cast<std::size_t>(k_batch) * k_top_k);
    std::vector<float> h_vals(static_cast<std::size_t>(k_batch) * k_top_k);
    for (int r = 0; r < k_batch; ++r) {
        for (int k = 0; k < k_top_k; ++k) {
            h_ids[static_cast<std::size_t>(r) * k_top_k + static_cast<std::size_t>(k)] =
                base_ids[static_cast<std::size_t>(k)];
            h_vals[static_cast<std::size_t>(r) * k_top_k + static_cast<std::size_t>(k)] =
                base_vals[static_cast<std::size_t>(k)];
        }
    }
    DeviceArray<int32_t> d_ids(h_ids);
    DeviceArray<float> d_vals(h_vals);
    DeviceArray<int32_t> d_out(k_batch);

    const head::SamplingParams sp_cap{
        .temperature = 1.0f, .top_k = k_top_k, .top_p = 1.0f, .softcap = 30.0f, .min_p = 0.0f};
    const std::vector<double> ref_p = probs_oracle(base_vals, k_top_k, sp_cap);
    SEPPIA_TEST_CHECK(ref_p[0] > 0.3 && ref_p[0] < 0.75);
    SEPPIA_TEST_CHECK(ref_p[1] > 0.15 && ref_p[1] < 0.5);

    std::vector<int> counts(k_top_k, 0);
    head::SamplerRng sr{424242, 0};
    for (int rd = 0; rd < k_rounds; ++rd) {
        head::sample_topk(d_ids.get(), d_vals.get(), k_batch, k_top_k, sp_cap, sr, d_out.get(),
                          ctx.stream.get());
        ctx.sync();
        const auto toks = d_out.download();
        for (int r = 0; r < k_batch; ++r) {
            const int32_t tok = toks[static_cast<std::size_t>(r)];
            int slot = -1;
            for (int k = 0; k < k_top_k; ++k) {
                if (base_ids[static_cast<std::size_t>(k)] == tok) slot = k;
            }
            if (slot < 0) return false;
            ++counts[static_cast<std::size_t>(slot)];
        }
    }

    bool ok = true;
    double max_err = 0.0;
    for (int k = 0; k < k_top_k; ++k) {
        const double emp = static_cast<double>(counts[static_cast<std::size_t>(k)]) / k_trials;
        const double err = std::fabs(emp - ref_p[static_cast<std::size_t>(k)]);
        max_err = std::max(max_err, err);
        if (err > 0.03) ok = false;
    }

    const head::SamplingParams sp_nocap{
        .temperature = 1.0f, .top_k = k_top_k, .top_p = 1.0f, .softcap = 0.0f, .min_p = 0.0f};
    head::SamplerRng sr_nc{424242, 0};
    head::sample_topk(d_ids.get(), d_vals.get(), 64, k_top_k, sp_nocap, sr_nc, d_out.get(),
                      ctx.stream.get());
    ctx.sync();
    const auto nocap_toks = d_out.download();
    int nocap_top0 = 0;
    for (int r = 0; r < 64; ++r) {
        if (nocap_toks[static_cast<std::size_t>(r)] == base_ids[0]) ++nocap_top0;
    }
    if (nocap_top0 != 64) ok = false;

    std::printf("%s sample_topk softcap=30.0 distribution (max_err=%.4f, nocap_top0=%d/64)\n",
                ok ? "PASS" : "FAIL", max_err, nocap_top0);
    return ok;
}

struct StubWideDrafter final : seppia::draft::Drafter {
    int avail_tokens = 0;

    seppia::draft::Kind kind() const noexcept override { return seppia::draft::Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 7; }
    uint64_t fingerprint_hash() const noexcept override { return 1; }
    seppia::draft::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(seppia::Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, seppia::Stream) override {}
    seppia::draft::Proposal propose(int32_t, int, float, uint64_t, seppia::Stream) override {
        return {};
    }
    seppia::draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                                    float, uint64_t, seppia::Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      seppia::Stream) override {}
    int wide_draft_tokens(std::span<int32_t> out_tokens, float temp) const noexcept override {
        if (temp > 0.0f) return 0;
        const int n = std::min(avail_tokens, static_cast<int>(out_tokens.size()));
        for (int i = 0; i < n; ++i) out_tokens[static_cast<std::size_t>(i)] = 1000 + i;
        return n;
    }
    void save_checkpoint(seppia::Stream) override {}
    void restore_checkpoint(seppia::Stream) override {}
    std::vector<seppia::ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<seppia::DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, seppia::Stream) override { return true; }
};

bool test_wide_verify_policy() {
    bool ok = true;
    const models::WideVerifyPolicy pol{};
    ok &= pol.bucket_draft_tokens(0) == 0;
    ok &= pol.bucket_draft_tokens(14) == 0;
    ok &= pol.bucket_draft_tokens(15) == 15;
    ok &= pol.bucket_draft_tokens(30) == 15;
    ok &= pol.bucket_draft_tokens(31) == 31;
    ok &= pol.bucket_draft_tokens(62) == 31;
    ok &= pol.bucket_draft_tokens(63) == 63;
    ok &= pol.bucket_draft_tokens(126) == 63;
    ok &= pol.bucket_draft_tokens(127) == 127;
    ok &= pol.bucket_draft_tokens(200) == 127;

    StubWideDrafter d{};
    std::array<int32_t, 127> buf{};
    int raw = -1;

    d.avail_tokens = 12;
    ok &= pol.plan(d, buf, 128, 256, 256, 0.0f, nullptr, &raw) == 0;
    ok &= raw == 12;

    d.avail_tokens = 70;
    ok &= pol.plan(d, buf, 128, 256, 256, 0.0f, nullptr, &raw) == 63;
    ok &= raw == 70 && buf[0] == 1000 && buf[62] == 1062;
    ok &= pol.plan(d, buf, 128, 256, 256, 0.0f, nullptr) == 63;

    ok &= pol.plan(d, buf, 32, 256, 256, 0.7f, nullptr, &raw) == 31;
    ok &= raw == 31;

    ok &= pol.plan(d, buf, 128, 20, 256, 0.0f, nullptr, &raw) == 15;
    ok &= raw == 19;

    ok &= pol.plan(d, buf, 128, 256, 10, 0.0f, nullptr, &raw) == 0;
    ok &= raw == 9;
    ok &= pol.plan(d, buf, 128, 256, 10, 0.0f, nullptr) == 0;

    models::WideVerifyPolicy greedy_only = pol;
    greedy_only.allow_sampled = false;
    ok &= greedy_only.plan(d, buf, 128, 256, 256, 0.7f, nullptr, &raw) == 0;
    ok &= raw == 0;

    const std::array<int32_t, 5> batch = {99, 10, 20, 30, 40};
    const std::array<int32_t, 5> hit_mismatch = {10, 20, 77, 40, 50};
    int acc = 0;
    int32_t next_tok = -1;
    ok &= models::match_wide_slice(hit_mismatch, batch, 0, acc, next_tok);
    ok &= acc == 2 && next_tok == 77;
    const std::array<int32_t, 5> hit_all = {10, 20, 30, 40, 88};
    acc = 0;
    next_tok = -1;
    ok &= !models::match_wide_slice(hit_all, batch, 0, acc, next_tok);
    ok &= acc == 4 && next_tok == 88;

    std::printf("%s WideVerifyPolicy bucketing & bounds\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_rejection_sampling_invariance(const GpuContext& ctx, Rng& rng) {
    constexpr int k_v = 64;
    constexpr int k_trials = 20000;
    const head::SamplingParams sp{
        .temperature = 0.85f,
        .top_k = 32,
        .top_p = 0.92f,
        .softcap = 0.0f,
        .min_p = 0.02f,
    };

    std::vector<float> tgt_logits(static_cast<std::size_t>(2) * k_v);
    for (int i = 0; i < k_v; ++i) {
        const double base = (i < 16) ? (2.5 - 0.14 * i) : (-1.0 - 0.08 * (i - 16));
        tgt_logits[static_cast<std::size_t>(i)] = static_cast<float>(base + rng.normal() * 0.25);
        tgt_logits[static_cast<std::size_t>(k_v + i)] = static_cast<float>(rng.normal());
    }
    const std::vector<double> target_p =
        probs_oracle(std::vector<float>(tgt_logits.begin(), tgt_logits.begin() + k_v), k_v, sp);

    std::vector<float> q_uniform(k_v, 0.0f);
    std::vector<float> q_shifted(k_v, 0.0f);
    std::vector<float> q_peaked_wrong(k_v, -4.0f);
    for (int i = 0; i < k_v; ++i) {
        q_shifted[static_cast<std::size_t>((i + 5) % k_v)] = tgt_logits[static_cast<std::size_t>(i)];
    }
    q_peaked_wrong[k_v - 1] = 4.0f;
    q_peaked_wrong[k_v - 2] = 3.0f;
    q_peaked_wrong[0] = 0.5f;

    const std::array<std::pair<const char*, std::vector<float>>, 3> adversaries = {{
        {"uniform", q_uniform},
        {"shifted", q_shifted},
        {"peaked_wrong", q_peaked_wrong},
    }};

    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);
    DeviceArray<float> probs_dev(head::verify_probs_bytes(8, k_v) / sizeof(float));
    DeviceArray<float> resid_dev(head::verify_resid_bytes(k_v) / sizeof(float));
    const head::VerifyScratch vsc{probs_dev.get(), resid_dev.get(), nullptr, nullptr};
    DeviceArray<float> dtgt(tgt_logits);

    const head::SamplingParams q_sp{
        .temperature = sp.temperature,
        .top_k = 0,
        .top_p = 1.0f,
        .softcap = 0.0f,
        .min_p = 0.0f,
    };

    bool ok = true;
    uint64_t rng_seed = 0x5E991A77ULL;
    for (const auto& [label, q_logits] : adversaries) {
        const std::vector<double> q_probs = probs_oracle(q_logits, k_v, q_sp);
        std::vector<int32_t> draft_toks(k_trials);
        for (int t = 0; t < k_trials; ++t) {
            double u = rng.uniform();
            int32_t tok = k_v - 1;
            for (int i = 0; i < k_v; ++i) {
                if (u < q_probs[static_cast<std::size_t>(i)]) {
                    tok = i;
                    break;
                }
                u -= q_probs[static_cast<std::size_t>(i)];
            }
            draft_toks[static_cast<std::size_t>(t)] = tok;
        }

        DeviceArray<float> ddlog(q_logits);
        DeviceArray<int32_t> ddrafts(draft_toks);
        DeviceArray<head::AcceptResult> dout(k_trials);
        dout.poison(0xFF, ctx.stream.get());

        head::SamplerRng sr{rng_seed++, 0};
        for (int t = 0; t < k_trials; ++t) {
            draft::Proposal prop{};
            prop.mode = draft::Mode::distribution;
            prop.tokens_dev = ddrafts.get() + t;
            prop.logits_dev = ddlog.get();
            prop.logits_stride_elems = k_v;
            prop.max_tokens = 1;
            head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, sp, sr, vsc, dout.get() + t, ws,
                                ctx.stream.get());
        }
        ctx.sync();

        const auto res = dout.download();
        std::vector<long> counts(k_v, 0);
        for (int t = 0; t < k_trials; ++t) {
            const int32_t emitted = (res[static_cast<std::size_t>(t)].accepted == 1)
                                        ? draft_toks[static_cast<std::size_t>(t)]
                                        : res[static_cast<std::size_t>(t)].next;
            SEPPIA_TEST_CHECK(emitted >= 0 && emitted < k_v);
            SEPPIA_TEST_CHECK(target_p[static_cast<std::size_t>(emitted)] > 0.0);
            ++counts[static_cast<std::size_t>(emitted)];
        }

        double l1_tv = 0.0;
        double chi2 = 0.0;
        double tail_exp = 0.0;
        double tail_obs = 0.0;
        int active_bins = 0;
        int support_bins = 0;
        for (int i = 0; i < k_v; ++i) {
            const double p = target_p[static_cast<std::size_t>(i)];
            const double obs = static_cast<double>(counts[static_cast<std::size_t>(i)]);
            l1_tv += 0.5 * std::fabs(obs / static_cast<double>(k_trials) - p);
            if (p <= 0.0) continue;
            ++support_bins;
            const double exp_c = p * static_cast<double>(k_trials);
            if (exp_c >= 5.0) {
                const double d = obs - exp_c;
                chi2 += (d * d) / exp_c;
                ++active_bins;
            } else {
                tail_exp += exp_c;
                tail_obs += obs;
            }
        }
        if (tail_exp >= 5.0) {
            const double d = tail_obs - tail_exp;
            chi2 += (d * d) / tail_exp;
            ++active_bins;
        }
        const int df = std::max(1, active_bins - 1);
        const double chi2_limit = static_cast<double>(df) + 4.0 * std::sqrt(2.0 * static_cast<double>(df));
        const double tv_limit = 0.5 * std::sqrt(static_cast<double>(support_bins) / static_cast<double>(k_trials)) +
                                2.0 / std::sqrt(static_cast<double>(k_trials));
        const bool pass = (chi2 <= chi2_limit && l1_tv <= tv_limit);
        std::printf("%s rejection_sampling[%s] (N=%d V=%d supp=%d): TV=%.4f<=%.4f chi2=%.1f<=%.1f (df=%d)\n",
                    pass ? "PASS" : "FAIL", label, k_trials, k_v, support_bins, l1_tv, tv_limit,
                    chi2, chi2_limit, df);
        ok &= pass;
    }
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_head_sample", [] {
        GpuContext ctx;
        Rng rng(2026);
        bool ok = true;
        ok &= test_argmax(ctx, rng);
        ok &= test_probs_and_softcap(ctx, rng);
        ok &= test_sample_seed_and_uniform(ctx, rng);
        ok &= test_verify_accept(ctx, rng);
        ok &= test_bitmask_and_softcap(ctx, rng);
        ok &= test_penalties_bias_and_counts(ctx, rng);
        ok &= test_min_p_sampling(ctx, rng);
        ok &= test_topk_softcap(ctx);
        ok &= test_wide_verify_policy();
        ok &= test_rejection_sampling_invariance(ctx, rng);
        SEPPIA_TEST_CHECK(ok);
    });
}
