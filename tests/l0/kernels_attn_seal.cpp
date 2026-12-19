#include "kernels/attn/attn.h"
#include "l0_common.h"
#include "models/inkling2/arch.h"
#include "seppia/kv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace seppia::test {
void launch_seal_lut_table(uint16_t* out_dev, cudaStream_t stream);
void launch_seal_viterbi_b2_80(const float* z_dev, uint32_t* out_dev, int num_vecs,
                               cudaStream_t stream);
void launch_seal_viterbi_b2_128(const float* z_dev, uint32_t* out_dev, int num_vecs,
                                cudaStream_t stream);
}  // namespace seppia::test

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

constexpr int k_hq = seppia::models::inkling2::k_q_heads;
constexpr int k_hkv = seppia::models::inkling2::k_kv_heads;
constexpr int k_gqa = attn::k_gqa;
constexpr int k_d = seppia::models::inkling2::k_head_dim;
constexpr int k_rd = attn::k_rel_dim;
constexpr int k_re = attn::k_rel_extent;
constexpr int k_cols = attn::k_proj_cols_full;
constexpr int k_p = kv::k_seal_sink_tokens;
constexpr int k_w_ring = kv::k_seal_ring_tokens;
constexpr int k_blk = kv::k_seal_block_tokens;
constexpr uint64_t k_sign_lo = 0x2638575833613CF3ULL;
constexpr uint64_t k_sign_hi = 0x1D8EB24658C92DBFULL;

constexpr std::array<uint16_t, 64> k_cptc10_tab64 = {
    0x46C0u, 0x4600u, 0x45A0u, 0x4560u, 0x4520u, 0x44E0u, 0x44C0u, 0x44A0u,
    0x4480u, 0x4460u, 0x4440u, 0x4420u, 0x43E0u, 0x43A0u, 0x4380u, 0x4340u,
    0x4300u, 0x42E0u, 0x42A0u, 0x4280u, 0x4260u, 0x4220u, 0x4200u, 0x41C0u,
    0x41A0u, 0x4180u, 0x4160u, 0x4140u, 0x4100u, 0x40E0u, 0x40C0u, 0x40A0u,
    0x4080u, 0x4040u, 0x4020u, 0x4000u, 0x3FA0u, 0x3F60u, 0x3F20u, 0x3EC0u,
    0x3E80u, 0x3E40u, 0x3DE0u, 0x3DA0u, 0x3D60u, 0x3D20u, 0x3CE0u, 0x3C80u,
    0x3C40u, 0x3C00u, 0x3B80u, 0x3B00u, 0x3A40u, 0x39C0u, 0x3940u, 0x38C0u,
    0x3800u, 0x3700u, 0x3600u, 0x3500u, 0x3300u, 0x3100u, 0x2C00u, 0x0000u,
};

double cptc10_lut(uint32_t w) noexcept {
    const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
    const uint32_t h = x0 + x1;
    const uint16_t bits = (h < 64u) ? k_cptc10_tab64[h]
                                    : static_cast<uint16_t>(k_cptc10_tab64[126u - h] | 0x8000u);
    return static_cast<double>(f16_to_f32(bits));
}

double seal_sign(int d) noexcept {
    const uint64_t m = (d < 64) ? k_sign_lo : k_sign_hi;
    return ((m >> (d & 63)) & 1ULL) ? 1.0 : -1.0;
}

void fwht128_cpu(std::array<double, k_d>& x) noexcept {
    for (int len = 1; len < k_d; len <<= 1) {
        for (int i = 0; i < k_d; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

std::array<double, k_d> rotate_seal_cpu(const std::array<double, k_d>& in) noexcept {
    const double s = 1.0 / std::sqrt(static_cast<double>(k_d));
    std::array<double, k_d> x{};
    for (int d = 0; d < k_d; ++d) x[d] = in[d] * seal_sign(d) * s;
    fwht128_cpu(x);
    return x;
}

std::array<double, k_d> unrotate_seal_cpu(const std::array<double, k_d>& in) noexcept {
    const double s = 1.0 / std::sqrt(static_cast<double>(k_d));
    std::array<double, k_d> x = in;
    fwht128_cpu(x);
    for (int d = 0; d < k_d; ++d) x[d] *= seal_sign(d) * s;
    return x;
}

int bits_of(kv::Format fmt, bool is_val) noexcept {
    switch (fmt) {
        case kv::Format::seal4:  return 4;
        case kv::Format::seal42: return is_val ? 2 : 4;
        case kv::Format::seal3:  return 3;
        case kv::Format::seal2:  return 2;
        default: return 0;
    }
}

std::array<double, k_d> decode_sealed_row(const std::vector<uint8_t>& cache,
                                          const std::vector<uint8_t>& aux, int b, bool is_val,
                                          int bi, int g, int slot) {
    const std::size_t blk_bytes = static_cast<std::size_t>(b * 256 + 32);
    const uint8_t* blk = cache.data() + (static_cast<std::size_t>(bi) * k_hkv + g) * blk_bytes;
    const uint8_t* ab = aux.data() + (static_cast<std::size_t>(bi) * k_hkv + g) * 144;

    uint16_t a_bits = 0;
    std::memcpy(&a_bits, blk + b * 256 + 2 * slot, 2);
    const double a = static_cast<double>(bf16_to_f32(a_bits));

    uint16_t m_bits = 0;
    std::memcpy(&m_bits, ab + 128 + (is_val ? 2 : 0), 2);
    const double m = static_cast<double>(bf16_to_f32(m_bits));
    const uint8_t* u_ptr = ab + (is_val ? 64 : 0);

    std::vector<uint32_t> words(4 * b, 0u);
    std::memcpy(words.data(), blk + slot * b * 16, static_cast<std::size_t>(4 * b) * 4);
    const int nbits = 128 * b;

    std::array<double, k_d> out{};
    for (int d = 0; d < k_d; ++d) {
        uint32_t w = 0u;
        for (int i = 0; i < 10; ++i) {
            const int bit = (b * d + i) % nbits;
            w |= ((words[bit >> 5] >> (bit & 31)) & 1u) << i;
        }
        const int u = (u_ptr[d >> 1] >> (4 * (d & 1))) & 0xF;
        out[d] = a * cptc10_lut(w) + m * static_cast<double>(u - 8);
    }
    return out;
}

std::array<double, k_d> read_3region_row(const std::vector<uint8_t>& cache,
                                         const std::vector<uint8_t>& aux,
                                         const std::vector<uint16_t>& sink,
                                         const std::vector<uint16_t>& win, kv::Format fmt,
                                         bool is_val, int n_total, int g, int pos) {
    const int m_cut = kv::seal_boundary(n_total);
    std::array<double, k_d> out{};
    if (pos < k_p) {
        const std::size_t off = (static_cast<std::size_t>(g) * k_p + pos) * k_d;
        for (int d = 0; d < k_d; ++d) out[d] = static_cast<double>(bf16_to_f32(sink[off + d]));
        return out;
    }
    if (pos < m_cut) {
        return decode_sealed_row(cache, aux, bits_of(fmt, is_val), is_val, pos / k_blk, g,
                                 pos % k_blk);
    }
    const int rslot = (pos - k_p) & (k_w_ring - 1);
    const std::size_t off = (static_cast<std::size_t>(g) * k_w_ring + rslot) * k_d;
    for (int d = 0; d < k_d; ++d) out[d] = static_cast<double>(bf16_to_f32(win[off + d]));
    return out;
}

void pack_sealed_chunk(const GpuContext& ctx, kv::Format fmt, const void* k_in, const void* v_in,
                       int tokens, int pos0, void* k_cache, void* v_cache, void* aux_cache,
                       void* k_sink, void* v_sink, void* k_win, void* v_win) {
    attn::PackKv pk{};
    pk.format = fmt;
    pk.k = k_in;
    pk.v = v_in;
    pk.tokens = tokens;
    pk.pos0 = pos0;
    pk.k_cache = k_cache;
    pk.v_cache = v_cache;
    pk.aux_cache = aux_cache;
    pk.k_sink = k_sink;
    pk.v_sink = v_sink;
    pk.k_win = k_win;
    pk.v_win = v_win;
    attn::pack_kv(pk, ctx.stream.get());
}

bool test_pack_and_seal_step(const GpuContext& ctx, Rng& rng) {
    const int total = 600;
    const int chunk0 = 237;
    const int chunk1 = total - chunk0;
    std::vector<float> kh(static_cast<std::size_t>(total) * k_hkv * k_d);
    std::vector<float> vh(static_cast<std::size_t>(total) * k_hkv * k_d);
    for (int t = 0; t < total; ++t) {
        for (int g = 0; g < k_hkv; ++g) {
            for (int d = 0; d < k_d; ++d) {
                const double mu_k = 1.2 * std::sin(0.11 * d + g);
                const double mu_v = 0.5 * std::cos(0.07 * d + g);
                const std::size_t idx = (static_cast<std::size_t>(t) * k_hkv + g) * k_d + d;
                kh[idx] = round_bf16_f32(static_cast<float>(mu_k + 0.4 * rng.normal()));
                vh[idx] = round_bf16_f32(static_cast<float>(mu_v + 0.6 * rng.normal()));
            }
        }
    }
    const std::vector<uint16_t> k_bf16 = to_bf16(kh);
    const std::vector<uint16_t> v_bf16 = to_bf16(vh);

    double prev_k_mse = 0.0;
    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        const kv::Spec sp = kv::spec(fmt);
        const std::size_t nblks = kv::blocks(fmt, total);
        DeviceArray<uint8_t> dk(nblks * k_hkv * sp.k_block_bytes);
        DeviceArray<uint8_t> dv(nblks * k_hkv * sp.v_block_bytes);
        DeviceArray<uint8_t> da(nblks * k_hkv * sp.aux_block_bytes);
        DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
        DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
        DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
        DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);

        const std::size_t c0_elems = static_cast<std::size_t>(chunk0) * k_hkv * k_d;
        DeviceArray<uint16_t> dk0(std::span<const uint16_t>(k_bf16.data(), c0_elems));
        DeviceArray<uint16_t> dv0(std::span<const uint16_t>(v_bf16.data(), c0_elems));
        DeviceArray<uint16_t> dk1(std::span<const uint16_t>(k_bf16.data() + c0_elems,
                                                            k_bf16.size() - c0_elems));
        DeviceArray<uint16_t> dv1(std::span<const uint16_t>(v_bf16.data() + c0_elems,
                                                            v_bf16.size() - c0_elems));

        pack_sealed_chunk(ctx, fmt, dk0.get(), dv0.get(), chunk0, 0, dk.get(), dv.get(), da.get(),
                          dks.get(), dvs.get(), dkw.get(), dvw.get());
        pack_sealed_chunk(ctx, fmt, dk1.get(), dv1.get(), chunk1, chunk0, dk.get(), dv.get(),
                          da.get(), dks.get(), dvs.get(), dkw.get(), dvw.get());
        ctx.sync();

        const auto hk = dk.download();
        const auto hv = dv.download();
        const auto ha = da.download();

        double k_mse = 0.0;
        double v_mse = 0.0;
        std::size_t cnt = 0;
        for (int t = k_p; t < (total / k_blk) * k_blk; ++t) {
            for (int g = 0; g < k_hkv; ++g) {
                std::array<double, k_d> rk{}, rv{};
                for (int d = 0; d < k_d; ++d) {
                    const std::size_t idx = (static_cast<std::size_t>(t) * k_hkv + g) * k_d + d;
                    rk[d] = kh[idx];
                    rv[d] = vh[idx];
                }
                const auto exp_k = rotate_seal_cpu(rk);
                const auto exp_v = rotate_seal_cpu(rv);
                const auto got_k = decode_sealed_row(hk, ha, bits_of(fmt, false), false, t / k_blk, g, t % k_blk);
                const auto got_v = decode_sealed_row(hv, ha, bits_of(fmt, true), true, t / k_blk, g, t % k_blk);
                for (int d = 0; d < k_d; ++d) {
                    k_mse += (got_k[d] - exp_k[d]) * (got_k[d] - exp_k[d]);
                    v_mse += (got_v[d] - exp_v[d]) * (got_v[d] - exp_v[d]);
                    ++cnt;
                }
            }
        }
        k_mse /= static_cast<double>(cnt);
        v_mse /= static_cast<double>(cnt);
        std::printf("PASS pack_seal %s: k_mse=%.6f v_mse=%.6f\n",
                    std::string(kv::name_of(fmt)).c_str(), k_mse, v_mse);
        if (fmt == kv::Format::seal4) {
            SEPPIA_TEST_CHECK(k_mse < 0.005 && v_mse < 0.01);
        } else if (fmt == kv::Format::seal42) {
            SEPPIA_TEST_CHECK(std::fabs(k_mse - prev_k_mse) < 1e-9);
            SEPPIA_TEST_CHECK(v_mse < 0.08);
        } else if (fmt == kv::Format::seal3) {
            SEPPIA_TEST_CHECK(k_mse > prev_k_mse && k_mse < 0.02);
        } else {
            SEPPIA_TEST_CHECK(k_mse > prev_k_mse && k_mse < 0.06);
        }
        prev_k_mse = k_mse;

        DeviceArray<uint8_t> dk_step(nblks * k_hkv * sp.k_block_bytes);
        DeviceArray<uint8_t> dv_step(nblks * k_hkv * sp.v_block_bytes);
        DeviceArray<uint8_t> da_step(nblks * k_hkv * sp.aux_block_bytes);
        DeviceArray<int64_t> dpos(1);
        for (int s = 0; s < 16; s += 4) {
            const int64_t p0_step = 384 + kv::k_seal_distance_tokens + s;
            dpos.upload(std::vector<int64_t>{p0_step});
            attn::SealStep ss{};
            ss.format = fmt;
            ss.pos = dpos.get();
            ss.m = 4;
            for (int fi = 0; fi < seppia::models::inkling2::k_full_visits; ++fi) {
                ss.k_cache[fi] = dk_step.get();
                ss.v_cache[fi] = dv_step.get();
                ss.aux_cache[fi] = da_step.get();
                ss.k_win[fi] = dkw.get();
                ss.v_win[fi] = dvw.get();
            }
            attn::seal_step(ss, ctx.stream.get());
            ctx.sync();
        }
        const auto hks_step = dk_step.download();
        const auto hvs_step = dv_step.download();
        const auto has_step = da_step.download();
        const int bi = 24;
        const std::size_t k_off = static_cast<std::size_t>(bi) * k_hkv * sp.k_block_bytes;
        const std::size_t v_off = static_cast<std::size_t>(bi) * k_hkv * sp.v_block_bytes;
        const std::size_t a_off = static_cast<std::size_t>(bi) * k_hkv * sp.aux_block_bytes;
        SEPPIA_TEST_CHECK(std::memcmp(hk.data() + k_off, hks_step.data() + k_off,
                                      k_hkv * sp.k_block_bytes) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(hv.data() + v_off, hvs_step.data() + v_off,
                                      k_hkv * sp.v_block_bytes) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(ha.data() + a_off, has_step.data() + a_off,
                                      k_hkv * sp.aux_block_bytes) == 0);
    }
    return true;
}

bool test_compact_seal(const GpuContext& ctx) {
    DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    std::vector<uint16_t> hks(dks.count()), hvs(dvs.count()), hkw(dkw.count()), hvw(dvw.count());
    for (std::size_t i = 0; i < hks.size(); ++i) {
        hks[i] = static_cast<uint16_t>((i * 17 + 3) & 0xFFFFu);
        hvs[i] = static_cast<uint16_t>((i * 31 + 5) & 0xFFFFu);
    }
    for (std::size_t i = 0; i < hkw.size(); ++i) {
        hkw[i] = static_cast<uint16_t>((i * 23 + 7) & 0xFFFFu);
        hvw[i] = static_cast<uint16_t>((i * 29 + 11) & 0xFFFFu);
    }
    dks.upload(hks);
    dvs.upload(hvs);
    dkw.upload(hkw);
    dvw.upload(hvw);

    DeviceArray<uint8_t> dummy(16);
    attn::CompactKv ck{};
    ck.format = kv::Format::seal2;
    ck.window = 0;
    ck.pos0 = 124;
    ck.m = 8;
    ck.path_len = 4;
    ck.path[0] = 0;
    ck.path[1] = 2;
    ck.path[2] = 5;
    ck.path[3] = 7;
    ck.k_cache = dummy.get();
    ck.v_cache = dummy.get();
    ck.k_sink = dks.get();
    ck.v_sink = dvs.get();
    ck.k_win = dkw.get();
    ck.v_win = dvw.get();
    attn::compact_kv(ck, ctx.stream.get());
    ctx.sync();

    const auto got_ks = dks.download();
    const auto got_vs = dvs.download();
    const auto got_kw = dkw.download();
    const auto got_vw = dvw.download();
    auto read_orig = [&](const std::vector<uint16_t>& s, const std::vector<uint16_t>& w, int g,
                         int pos, int d) {
        if (pos < k_p) return s[(static_cast<std::size_t>(g) * k_p + pos) * k_d + d];
        return w[(static_cast<std::size_t>(g) * k_w_ring + ((pos - k_p) & (k_w_ring - 1))) * k_d + d];
    };
    for (int k = 0; k < 4; ++k) {
        const int src_p = 124 + ck.path[k];
        const int dst_p = 124 + k;
        for (int g = 0; g < k_hkv; ++g) {
            for (int d = 0; d < k_d; ++d) {
                SEPPIA_TEST_EQ(read_orig(got_ks, got_kw, g, dst_p, d),
                               read_orig(hks, hkw, g, src_p, d));
                SEPPIA_TEST_EQ(read_orig(got_vs, got_vw, g, dst_p, d),
                               read_orig(hvs, hvw, g, src_p, d));
            }
        }
    }
    std::printf("PASS compact_seal straddle pos0=124 path=[0,2,5,7]\n");
    return true;
}

bool run_decode_case(const GpuContext& ctx, Rng& rng, kv::Format fmt, int p0, int m, bool tree) {
    const int cap = p0 + m + 32;
    const kv::Spec sp = kv::spec(fmt);
    const std::size_t nblks = kv::blocks(fmt, cap);
    DeviceArray<uint8_t> dk(nblks * k_hkv * sp.k_block_bytes);
    DeviceArray<uint8_t> dv(nblks * k_hkv * sp.v_block_bytes);
    DeviceArray<uint8_t> da(nblks * k_hkv * sp.aux_block_bytes);
    DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);

    if (p0 > 0) {
        std::vector<float> kh = randn_bf16(rng, static_cast<std::size_t>(p0) * k_hkv * k_d, 0.5);
        std::vector<float> vh = randn_bf16(rng, static_cast<std::size_t>(p0) * k_hkv * k_d, 0.5);
        DeviceArray<uint16_t> dk_in(to_bf16(kh));
        DeviceArray<uint16_t> dv_in(to_bf16(vh));
        pack_sealed_chunk(ctx, fmt, dk_in.get(), dv_in.get(), p0, 0, dk.get(), dv.get(), da.get(),
                          dks.get(), dvs.get(), dkw.get(), dvw.get());
        ctx.sync();
    }

    const auto hk_before = dk.download();
    const auto hv_before = dv.download();
    const auto ha_before = da.download();
    const auto hks_before = dks.download();
    const auto hvs_before = dvs.download();
    const auto hkw_before = dkw.download();
    const auto hvw_before = dvw.download();

    const std::vector<float> proj = randn(rng, static_cast<std::size_t>(m) * k_cols, 0.4);
    const std::vector<float> q_scale = randn(rng, k_hq * k_d, 0.3, 1.0);
    const std::vector<float> r_scale = randn(rng, k_hq * k_rd, 0.3, 1.0);
    const std::vector<float> rel_proj = randn(rng, k_rd * k_re, 0.2);
    const std::vector<float> k_conv = randn(rng, 4 * k_hkv * k_d, 0.2);
    const std::vector<float> v_conv = randn(rng, 4 * k_hkv * k_d, 0.2);
    const std::vector<float> conv_k = randn(rng, 3 * k_hkv * k_d, 0.3);
    const std::vector<float> conv_v = randn(rng, 3 * k_hkv * k_d, 0.3);

    std::vector<uint8_t> tmask(m, 0u);
    std::vector<int8_t> pdelta(m, 0);
    if (tree) {
        const uint8_t pat[8] = {0x01, 0x03, 0x05, 0x0B, 0x13, 0x25, 0x4B, 0x85};
        const int8_t del[8] = {0, 1, 1, 2, 2, 2, 3, 2};
        for (int i = 0; i < m; ++i) {
            tmask[i] = pat[i];
            pdelta[i] = del[i];
        }
    }

    DeviceArray<float> d_proj(proj), d_qs(q_scale), d_rs(r_scale), d_rp(rel_proj);
    DeviceArray<float> d_kc(k_conv), d_vc(v_conv), d_ck(conv_k), d_cv(conv_v);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{p0});
    DeviceArray<uint8_t> d_tmask(tmask);
    DeviceArray<int8_t> d_pdelta(pdelta);
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(m) * k_hq * k_d);

    const attn::WorkspaceBytes wb = attn::workspace_bytes(ctx.facts, ctx.paths, m, cap, fmt);
    DeviceArray<uint8_t> d_ws(wb.scratch_bytes);
    DeviceArray<uint32_t> d_cnt(wb.counter_bytes / sizeof(uint32_t));

    attn::Decode dec{};
    dec.proj = d_proj.get();
    dec.m = m;
    dec.q_scale = d_qs.get();
    dec.r_scale = d_rs.get();
    dec.rel_proj = d_rp.get();
    dec.k_conv = d_kc.get();
    dec.v_conv = d_vc.get();
    dec.conv_k_state = d_ck.get();
    dec.conv_v_state = d_cv.get();
    dec.k_cache = dk.get();
    dec.v_cache = dv.get();
    dec.aux_cache = da.get();
    dec.k_sink = dks.get();
    dec.v_sink = dvs.get();
    dec.k_win = dkw.get();
    dec.v_win = dvw.get();
    dec.format = fmt;
    dec.cache_rows = cap;
    dec.pos = d_pos.get();
    dec.window = 0;
    dec.log_scaling = true;
    dec.tree_mask = tree ? d_tmask.get() : nullptr;
    dec.pos_delta = tree ? d_pdelta.get() : nullptr;
    dec.workspace = attn::Workspace{d_ws.get(), wb.scratch_bytes, d_cnt.get(), wb.counter_bytes};
    dec.out = d_out.get();

    attn::decode(dec, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const std::vector<float> got = bf16_download(d_out);
    const auto hks_after = dks.download();
    const auto hvs_after = dvs.download();
    const auto hkw_after = dkw.download();
    const auto hvw_after = dvw.download();

    std::vector<double> ref(got.size(), 0.0);
    auto tau_of = [&](int pos) {
        return 1.0 + 0.1 * std::log(std::max(static_cast<double>(pos + 1) / 8192.0, 1.0));
    };
    for (int g = 0; g < k_hkv; ++g) {
        std::vector<std::array<double, k_d>> k_all(p0 + m), v_all(p0 + m);
        for (int t = 0; t < p0; ++t) {
            k_all[t] = read_3region_row(hk_before, ha_before, hks_before, hkw_before, fmt, false,
                                        p0, g, t);
            v_all[t] = read_3region_row(hv_before, ha_before, hvs_before, hvw_before, fmt, true,
                                        p0, g, t);
        }
        for (int i = 0; i < m; ++i) {
            const int pos = p0 + i;
            if (pos < k_p) {
                const std::size_t off = (static_cast<std::size_t>(g) * k_p + pos) * k_d;
                for (int d = 0; d < k_d; ++d) {
                    k_all[pos][d] = bf16_to_f32(hks_after[off + d]);
                    v_all[pos][d] = bf16_to_f32(hvs_after[off + d]);
                }
            } else {
                const int rslot = (pos - k_p) & (k_w_ring - 1);
                const std::size_t off = (static_cast<std::size_t>(g) * k_w_ring + rslot) * k_d;
                for (int d = 0; d < k_d; ++d) {
                    k_all[pos][d] = bf16_to_f32(hkw_after[off + d]);
                    v_all[pos][d] = bf16_to_f32(hvw_after[off + d]);
                }
            }
        }
        for (int ti = 0; ti < m; ++ti) {
            const int qpos = p0 + (tree ? static_cast<int>(pdelta[ti]) : ti);
            const double tau = tau_of(qpos);
            for (int hq_l = 0; hq_l < k_gqa; ++hq_l) {
                const int hq = g * k_gqa + hq_l;
                std::array<double, k_d> qv{};
                double ss = 0.0;
                for (int d = 0; d < k_d; ++d) {
                    const double v = static_cast<double>(proj[static_cast<std::size_t>(ti) * k_cols + hq * k_d + d]) *
                                     q_scale[hq * k_d + d];
                    qv[d] = v;
                    ss += v * v;
                }
                const double cf = std::min(1.0, 22.627416997969522 / (std::sqrt(ss) + 1e-6));
                for (int d = 0; d < k_d; ++d) {
                    qv[d] = round_bf16_f32(static_cast<float>(round_bf16_f32(static_cast<float>(qv[d] * cf)) * tau));
                }
                const auto qrot = rotate_seal_cpu(qv);

                std::array<double, k_rd> rv{};
                double rss = 0.0;
                for (int k = 0; k < k_rd; ++k) {
                    const double v = static_cast<double>(proj[static_cast<std::size_t>(ti) * k_cols + 6144 + hq * k_rd + k]) *
                                     r_scale[hq * k_rd + k];
                    rv[k] = v;
                    rss += v * v;
                }
                const double rcf = std::min(1.0, 8.0 / (std::sqrt(rss) + 1e-6));
                for (int k = 0; k < k_rd; ++k) {
                    rv[k] = round_bf16_f32(static_cast<float>(round_bf16_f32(static_cast<float>(rv[k] * rcf)) * tau));
                }

                const double sink_logit = proj[static_cast<std::size_t>(ti) * k_cols + 6528 + hq];
                double mx = sink_logit;
                std::vector<double> scores(p0 + m, -1e30);
                for (int j = 0; j < p0 + m; ++j) {
                    int dist = 0;
                    bool ok_j = false;
                    if (j < p0) {
                        dist = qpos - j;
                        ok_j = true;
                    } else {
                        const int ji = j - p0;
                        if (tree) {
                            dist = static_cast<int>(pdelta[ti]) - static_cast<int>(pdelta[ji]);
                            ok_j = (((tmask[ti] >> ji) & 1u) != 0u) && dist >= 0;
                        } else {
                            dist = ti - ji;
                            ok_j = (ji <= ti);
                        }
                    }
                    if (!ok_j) continue;
                    double dot = 0.0;
                    for (int d = 0; d < k_d; ++d) dot += qrot[d] * k_all[j][d];
                    double sc = dot / std::sqrt(static_cast<double>(k_d));
                    if (dist < k_re) {
                        double rb = 0.0;
                        for (int k = 0; k < k_rd; ++k) rb += rv[k] * rel_proj[k * k_re + dist];
                        sc += round_bf16_f32(static_cast<float>(rb));
                    }
                    scores[j] = sc;
                    mx = std::max(mx, sc);
                }
                double den = std::exp(sink_logit - mx);
                std::array<double, k_d> acc{};
                for (int j = 0; j < p0 + m; ++j) {
                    if (scores[j] < -1e20) continue;
                    const double w = std::exp(scores[j] - mx);
                    den += w;
                    for (int d = 0; d < k_d; ++d) acc[d] += w * v_all[j][d];
                }
                for (int d = 0; d < k_d; ++d) acc[d] /= den;
                const auto out_rot = unrotate_seal_cpu(acc);
                for (int d = 0; d < k_d; ++d) {
                    const double gl = proj[static_cast<std::size_t>(ti) * k_cols + 3072 + hq * k_d + d];
                    const double sig = 1.0 / (1.0 + std::exp(-gl));
                    ref[(static_cast<std::size_t>(ti) * k_hq + hq) * k_d + d] =
                        round_bf16_f32(static_cast<float>(out_rot[d])) * sig;
                }
            }
        }
    }

    char label[128];
    std::snprintf(label, sizeof(label), "decode_seal %s p0=%d m=%d tree=%d",
                  std::string(kv::name_of(fmt)).c_str(), p0, m, tree ? 1 : 0);
    OracleCheck chk{label, 0.025, 0.02, 1.0};
    return chk(got, ref);
}

bool run_prefill_case(const GpuContext& ctx, Rng& rng, kv::Format fmt, int pos0, int t_len,
                      bool fused_rel) {
    const int n_total = pos0 + t_len;
    const kv::Spec sp = kv::spec(fmt);
    const std::size_t nblks = kv::blocks(fmt, n_total);
    DeviceArray<uint8_t> dk(nblks * k_hkv * sp.k_block_bytes);
    DeviceArray<uint8_t> dv(nblks * k_hkv * sp.v_block_bytes);
    DeviceArray<uint8_t> da(nblks * k_hkv * sp.aux_block_bytes);
    DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);

    const std::vector<float> kh = randn_bf16(rng, static_cast<std::size_t>(n_total) * k_hkv * k_d, 0.5);
    const std::vector<float> vh = randn_bf16(rng, static_cast<std::size_t>(n_total) * k_hkv * k_d, 0.5);
    const std::vector<uint16_t> k_bf16 = to_bf16(kh);
    const std::vector<uint16_t> v_bf16 = to_bf16(vh);

    if (pos0 > 0) {
        const std::size_t n0 = static_cast<std::size_t>(pos0) * k_hkv * k_d;
        DeviceArray<uint16_t> dk0(std::span<const uint16_t>(k_bf16.data(), n0));
        DeviceArray<uint16_t> dv0(std::span<const uint16_t>(v_bf16.data(), n0));
        pack_sealed_chunk(ctx, fmt, dk0.get(), dv0.get(), pos0, 0, dk.get(), dv.get(), da.get(),
                          dks.get(), dvs.get(), dkw.get(), dvw.get());
    }
    {
        const std::size_t off = static_cast<std::size_t>(pos0) * k_hkv * k_d;
        const std::size_t n1 = static_cast<std::size_t>(t_len) * k_hkv * k_d;
        DeviceArray<uint16_t> dk1(std::span<const uint16_t>(k_bf16.data() + off, n1));
        DeviceArray<uint16_t> dv1(std::span<const uint16_t>(v_bf16.data() + off, n1));
        pack_sealed_chunk(ctx, fmt, dk1.get(), dv1.get(), t_len, pos0, dk.get(), dv.get(), da.get(),
                          dks.get(), dvs.get(), dkw.get(), dvw.get());
        ctx.sync();
    }

    const auto hk = dk.download();
    const auto hv = dv.download();
    const auto ha = da.download();
    const auto hks = dks.download();
    const auto hvs = dvs.download();
    const auto hkw = dkw.download();
    const auto hvw = dvw.download();

    const std::vector<float> qh = randn_bf16(rng, static_cast<std::size_t>(t_len) * k_hq * k_d, 0.5);
    const std::vector<float> rel16 = randn_bf16(rng, static_cast<std::size_t>(t_len) * k_hq * k_rd, 0.4);
    const std::vector<float> rel_proj = randn(rng, k_rd * k_re, 0.2);
    const std::vector<float> proj_f = randn_bf16(rng, static_cast<std::size_t>(t_len) * k_cols, 0.4);

    DeviceArray<uint16_t> dq(to_bf16(qh));
    DeviceArray<uint16_t> drel16(to_bf16(rel16));
    DeviceArray<uint16_t> drel_full(static_cast<std::size_t>(t_len) * k_hq * k_re);
    DeviceArray<float> drp(rel_proj);
    DeviceArray<uint16_t> dproj(to_bf16(proj_f));
    DeviceArray<uint16_t> dout(static_cast<std::size_t>(t_len) * k_hq * k_d);

    if (!fused_rel) {
        attn::rel_logits(drel16.get(), drp.get(), t_len, drel_full.get(), ctx.stream.get());
    }
    attn::Prefill pf{};
    pf.q = dq.get();
    pf.k = dk.get();
    pf.v = dv.get();
    pf.aux = da.get();
    pf.k_sink = dks.get();
    pf.v_sink = dvs.get();
    pf.k_win = dkw.get();
    pf.v_win = dvw.get();
    pf.rel_proj = fused_rel ? drp.get() : nullptr;
    pf.format = fmt;
    pf.kv_len = n_total;
    pf.tokens = t_len;
    pf.pos0 = pos0;
    pf.window = 0;
    pf.rel = fused_rel ? drel16.get() : drel_full.get();
    pf.proj = dproj.get();
    pf.proj_ld = k_cols;
    pf.out = dout.get();
    attn::prefill(pf, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const std::vector<float> got = bf16_download(dout);
    std::vector<double> ref(got.size(), 0.0);
    for (int g = 0; g < k_hkv; ++g) {
        std::vector<std::array<double, k_d>> k_all(n_total), v_all(n_total);
        for (int t = 0; t < n_total; ++t) {
            k_all[t] = read_3region_row(hk, ha, hks, hkw, fmt, false, n_total, g, t);
            v_all[t] = read_3region_row(hv, ha, hvs, hvw, fmt, true, n_total, g, t);
        }
        for (int ti = 0; ti < t_len; ++ti) {
            const int qpos = pos0 + ti;
            for (int hq_l = 0; hq_l < k_gqa; ++hq_l) {
                const int hq = g * k_gqa + hq_l;
                std::array<double, k_d> qv{};
                for (int d = 0; d < k_d; ++d) {
                    qv[d] = qh[(static_cast<std::size_t>(ti) * k_hq + hq) * k_d + d];
                }
                const auto qrot = rotate_seal_cpu(qv);
                const double sink_logit = proj_f[static_cast<std::size_t>(ti) * k_cols + 6528 + hq];
                double mx = sink_logit;
                std::vector<double> scores(qpos + 1, -1e30);
                for (int j = 0; j <= qpos; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < k_d; ++d) dot += qrot[d] * k_all[j][d];
                    double sc = dot / std::sqrt(static_cast<double>(k_d));
                    const int dist = qpos - j;
                    if (dist < k_re) {
                        double rb = 0.0;
                        for (int k = 0; k < k_rd; ++k) {
                            const double r = rel16[(static_cast<std::size_t>(ti) * k_hq + hq) * k_rd + k];
                            rb += r * round_bf16_f32(rel_proj[k * k_re + dist]);
                        }
                        sc += round_bf16_f32(static_cast<float>(rb));
                    }
                    scores[j] = sc;
                    mx = std::max(mx, sc);
                }
                double den = std::exp(sink_logit - mx);
                std::array<double, k_d> acc{};
                for (int j = 0; j <= qpos; ++j) {
                    const double w = std::exp(scores[j] - mx);
                    den += w;
                    for (int d = 0; d < k_d; ++d) acc[d] += w * v_all[j][d];
                }
                for (int d = 0; d < k_d; ++d) acc[d] /= den;
                const auto out_rot = unrotate_seal_cpu(acc);
                for (int d = 0; d < k_d; ++d) {
                    const double gl = proj_f[static_cast<std::size_t>(ti) * k_cols + 3072 + hq * k_d + d];
                    const double sig = 1.0 / (1.0 + std::exp(-gl));
                    ref[(static_cast<std::size_t>(ti) * k_hq + hq) * k_d + d] =
                        round_bf16_f32(static_cast<float>(out_rot[d])) * sig;
                }
            }
        }
    }

    char label[128];
    std::snprintf(label, sizeof(label), "prefill_seal %s pos0=%d len=%d fused=%d",
                  std::string(kv::name_of(fmt)).c_str(), pos0, t_len, fused_rel ? 1 : 0);
    OracleCheck chk{label, 0.025, 0.02, 1.0};
    return chk(got, ref);
}

void ref_seal_viterbi_b2(const float z[128], uint32_t out_words[8]) {
    constexpr int k_ns = 256;
    constexpr int k_pad = 12;
    float cb[1024];
    for (uint32_t w = 0; w < 1024u; ++w) cb[w] = static_cast<float>(cptc10_lut(w));

    float cur[k_ns]{};
    float nxt[k_ns]{};
    uint8_t bp_warm[k_pad][k_ns]{};
    uint8_t bp_main[128][k_ns]{};

    auto dp_step = [&](float zd, uint8_t* bp_row) {
        for (int sp = 0; sp < k_ns; ++sp) {
            const int base = (sp << 2) & 255;
            float best_c = std::numeric_limits<float>::infinity();
            uint8_t best_p = 0u;
            for (int p = 0; p < 4; ++p) {
                const float d = zd - cb[(sp << 2) | p];
                const float cand = std::fmaf(d, d, cur[base + p]);
                if (p == 0 || cand < best_c) {
                    best_c = cand;
                    best_p = static_cast<uint8_t>(p);
                }
            }
            nxt[sp] = best_c;
            if (bp_row != nullptr) bp_row[sp] = best_p;
        }
        std::memcpy(cur, nxt, sizeof(cur));
    };

    for (int s = 0; s < k_ns; ++s) cur[s] = 0.0f;
    for (int d = 128 - k_pad; d < 128; ++d) dp_step(z[d], nullptr);
    for (int d = 0; d < k_pad; ++d) dp_step(z[d], bp_warm[d]);

    float best_end = 1e30f;
    int best_s = 0;
    for (int s = 0; s < k_ns; ++s) {
        if (cur[s] < best_end) {
            best_end = cur[s];
            best_s = s;
        }
    }
    int s_init = best_s;
    for (int step = k_pad - 1; step >= 0; --step) {
        const int p = bp_warm[step][s_init];
        s_init = ((s_init << 2) | p) & 255;
    }

    for (int s = 0; s < k_ns; ++s) cur[s] = (s == s_init) ? 0.0f : 1e30f;
    for (int d = 0; d < 128; ++d) dp_step(z[d], bp_main[d]);

    for (int wi = 0; wi < 8; ++wi) out_words[wi] = 0u;
    int s = s_init;
    for (int d = 127; d >= 0; --d) {
        const uint32_t p = bp_main[d][s];
        const int bit = 2 * d;
        out_words[bit >> 5] |= (p << (bit & 31));
        s = ((s << 2) | static_cast<int>(p)) & 255;
    }
}

bool test_seal_viterbi_b2_parity(GpuContext& ctx) {
    Rng rng(0x5EA1B2C0DEC2026ULL);
    constexpr int k_vecs = 96;
    std::vector<float> h_z(static_cast<std::size_t>(k_vecs) * 128u, 0.0f);
    auto vec_ptr = [&](int v) -> float* { return h_z.data() + static_cast<std::size_t>(v) * 128u; };
    auto cb_f32 = [](uint32_t w) { return static_cast<float>(cptc10_lut(w)); };
    auto next_uni = [&]() { return static_cast<float>(rng.uniform(-1.0, 1.0)); };

    for (int d = 0; d < 128; ++d) {
        vec_ptr(0)[d] = 0.0f;
        vec_ptr(1)[d] = -0.0f;
        vec_ptr(2)[d] = 1.0f;
        vec_ptr(3)[d] = -1.0f;
    }
    for (int d = 0; d < 128; ++d) {
        const uint32_t base = static_cast<uint32_t>((d & 255) << 2);
        const float c0 = cb_f32(base | 0u);
        const float c1 = cb_f32(base | 1u);
        const float c2 = cb_f32(base | 2u);
        const float c3 = cb_f32(base | 3u);
        vec_ptr(4)[d] = 0.5f * (c0 + c1);
        vec_ptr(5)[d] = 0.5f * (c2 + c3);
        vec_ptr(6)[d] = 0.5f * (c0 + c2);
        vec_ptr(7)[d] = 0.5f * (c1 + c3);
        vec_ptr(8)[d] = cb_f32(static_cast<uint32_t>(d * 7) & 1023u);
        vec_ptr(9)[d] = (d & 1) ? c0 : -c0;
        vec_ptr(10)[d] = 0.5f * (cb_f32(0u) + cb_f32(1u));
        vec_ptr(11)[d] = 0.5f * (cb_f32(2u) + cb_f32(3u));
    }
    const float mags[8] = {1e-6f, -1e-3f, 12.0f, -100.0f, 1e4f, -1e6f, 1e11f, -1e11f};
    for (int i = 0; i < 8; ++i) {
        for (int d = 0; d < 128; ++d) {
            vec_ptr(12 + i)[d] = ((d % 3) == 0) ? mags[i] : (((d % 3) == 1) ? -mags[i] : 0.0f);
        }
    }
    const int bdims[8] = {0, 11, 12, 79, 80, 115, 116, 127};
    for (int i = 0; i < 8; ++i) {
        vec_ptr(20 + i)[bdims[i]] = (i & 1) ? -6.5f : 6.5f;
        vec_ptr(20 + i)[(bdims[i] + 1) & 127] = (i & 1) ? 3.25f : -3.25f;
    }
    for (int d = 0; d < 128; ++d) {
        vec_ptr(28)[d] = (d < 80) ? (next_uni() * 2.5f) : 0.0f;
        vec_ptr(29)[d] = (d >= 80) ? (next_uni() * 2.5f) : 0.0f;
        vec_ptr(30)[d] = (d >= 116 || d < 12) ? (next_uni() * 4.0f) : 0.0f;
        vec_ptr(31)[d] = (static_cast<float>(d) - 63.5f) * 0.125f;
    }
    const float scales[8] = {0.01f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 12.0f, 50.0f};
    for (int v = 32; v < k_vecs; ++v) {
        const float sc = scales[(v - 32) & 7];
        const bool gauss = ((v & 8) == 0);
        for (int d = 0; d < 128; ++d) {
            vec_ptr(v)[d] = (gauss ? static_cast<float>(rng.normal()) : next_uni()) * sc;
        }
    }

    std::vector<uint32_t> h_ref(static_cast<std::size_t>(k_vecs) * 8u, 0u);
    for (int v = 0; v < k_vecs; ++v) {
        ref_seal_viterbi_b2(vec_ptr(v), h_ref.data() + static_cast<std::size_t>(v) * 8u);
    }

    DeviceArray<float> d_z(h_z);
    DeviceArray<uint32_t> d_out80(h_ref.size());
    DeviceArray<uint32_t> d_out128(h_ref.size());
    CUDA_CHECK(cudaMemsetAsync(d_out80.get(), 0xA5, d_out80.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(d_out128.get(), 0x5A, d_out128.bytes(), ctx.stream.get()));

    seppia::test::launch_seal_viterbi_b2_80(d_z.get(), d_out80.get(), k_vecs, ctx.stream.get());
    seppia::test::launch_seal_viterbi_b2_128(d_z.get(), d_out128.get(), k_vecs, ctx.stream.get());
    ctx.sync();

    const std::vector<uint32_t> h_80 = d_out80.download();
    const std::vector<uint32_t> h_128 = d_out128.download();

    auto verify_exact = [&](const char* label, const std::vector<uint32_t>& got) -> bool {
        int bad_words = 0;
        int first_v = -1;
        int first_w = -1;
        for (int v = 0; v < k_vecs; ++v) {
            for (int w = 0; w < 8; ++w) {
                const std::size_t idx =
                    static_cast<std::size_t>(v) * 8u + static_cast<std::size_t>(w);
                if (got[idx] != h_ref[idx]) {
                    if (first_v < 0) {
                        first_v = v;
                        first_w = w;
                    }
                    ++bad_words;
                }
            }
        }
        if (bad_words == 0) {
            std::printf("PASS  %-48s vecs=%d words=%d byte_diffs=0\n", label, k_vecs, k_vecs * 8);
            return true;
        }
        const std::size_t idx =
            static_cast<std::size_t>(first_v) * 8u + static_cast<std::size_t>(first_w);
        std::printf("FAIL  %-48s bad_words=%d/%d first=(v=%d,w=%d got=0x%08x ref=0x%08x)\n",
                    label, bad_words, k_vecs * 8, first_v, first_w, got[idx], h_ref[idx]);
        return false;
    };

    bool ok = true;
    ok &= verify_exact("seal_viterbi_warp_b2<80> exact vs scalar", h_80);
    ok &= verify_exact("seal_viterbi_warp_b2<128> exact vs scalar", h_128);
    return ok;
}

bool test_seal_lut_exact(GpuContext& ctx) {
    DeviceArray<uint16_t> d_out(1024);
    seppia::test::launch_seal_lut_table(d_out.get(), ctx.stream.get());
    ctx.sync();
    const auto got = d_out.download();
    int bad = 0;
    for (uint32_t w = 0; w < 1024u; ++w) {
        const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
        const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
        const uint32_t h = x0 + x1;
        const uint16_t exp = (h < 64u) ? k_cptc10_tab64[h]
                                       : static_cast<uint16_t>(k_cptc10_tab64[126u - h] | 0x8000u);
        if (got[w] != exp) ++bad;
    }
    if (bad == 0) {
        std::printf("PASS  %-48s entries=1024 diffs=0\n", "read_seal_lut exact vs cptc10_f16");
        return true;
    }
    std::printf("FAIL  %-48s bad=%d/1024\n", "read_seal_lut exact vs cptc10_f16", bad);
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    return seppia::test::run("kernels_attn_seal", [fast] {
        GpuContext ctx;
        Rng rng(261202036ULL);
        bool ok = true;
        ok &= test_seal_lut_exact(ctx);
        ok &= test_seal_viterbi_b2_parity(ctx);
        ok &= test_pack_and_seal_step(ctx, rng);
        ok &= test_compact_seal(ctx);

        for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
            ok &= run_decode_case(ctx, rng, fmt, 50, 1, false);
            ok &= run_decode_case(ctx, rng, fmt, 500, 4, true);
            ok &= run_prefill_case(ctx, rng, fmt, 0, 500, true);
            ok &= run_prefill_case(ctx, rng, fmt, 517, 153, false);
            if (!fast) {
                ok &= run_decode_case(ctx, rng, fmt, 300, 1, false);
                ok &= run_decode_case(ctx, rng, fmt, 500, 1, false);
                ok &= run_decode_case(ctx, rng, fmt, 1500, 1, false);
                ok &= run_decode_case(ctx, rng, fmt, 500, 2, false);
                ok &= run_decode_case(ctx, rng, fmt, 1500, 8, true);
                ok &= run_prefill_case(ctx, rng, fmt, 517, 153, true);
                ok &= run_prefill_case(ctx, rng, fmt, 1200, 160, true);
            }
        }
        SEPPIA_TEST_CHECK(ok);
    });
}
