#include "edit/edit.h"
#include "gguf_writer.h"
#include "test_support.h"

#include "core/convert.h"
#include "core/math.h"
#include "core/safetensors.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::span<const std::byte> as_bytes(const std::vector<float>& v) {
    return {reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(float)};
}

std::span<const std::byte> as_bytes(const std::vector<uint16_t>& v) {
    return {reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(uint16_t)};
}

struct GgufTensorSpec {
    std::string name;
    uint32_t ggml_type = 0;
    std::vector<int64_t> ne;
    std::vector<std::byte> bytes;
};

void write_cvec_gguf(const std::filesystem::path& path, const std::vector<GgufTensorSpec>& tensors,
                     bool add_metadata = false) {
    seppia::test::GgufWriter w;
    w.header(tensors.size(), add_metadata ? 2 : 0);
    if (add_metadata) {
        w.kv_str("general.type", "controlvector");
        w.kv_u32("controlvector.layer_count", 40);
    }
    uint64_t rel_off = 0;
    for (const GgufTensorSpec& t : tensors) {
        w.str(t.name);
        w.pod<uint32_t>(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) w.pod<uint64_t>(static_cast<uint64_t>(d));
        w.pod<uint32_t>(t.ggml_type);
        w.pod<uint64_t>(rel_off);
        rel_off = seppia::math::align_up(rel_off + t.bytes.size(), std::size_t{32});
    }
    w.pad_to(32);
    for (const GgufTensorSpec& t : tensors) {
        w.raw(t.bytes.data(), t.bytes.size());
        w.pad_to(32);
    }
    w.write_to(path);
}

GgufTensorSpec make_f32_tensor(std::string name, const std::vector<float>& vals,
                               std::vector<int64_t> ne = {}) {
    if (ne.empty()) ne.push_back(static_cast<int64_t>(vals.size()));
    std::vector<std::byte> raw(vals.size() * sizeof(float));
    std::memcpy(raw.data(), vals.data(), raw.size());
    return GgufTensorSpec{std::move(name), 0, std::move(ne), std::move(raw)};
}

GgufTensorSpec make_f16_tensor(std::string name, const std::vector<float>& vals) {
    std::vector<uint16_t> enc(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) enc[i] = seppia::f32_to_f16(vals[i]);
    std::vector<std::byte> raw(enc.size() * sizeof(uint16_t));
    std::memcpy(raw.data(), enc.data(), raw.size());
    return GgufTensorSpec{std::move(name), 1, {static_cast<int64_t>(vals.size())}, std::move(raw)};
}

GgufTensorSpec make_bf16_tensor(std::string name, const std::vector<float>& vals) {
    std::vector<uint16_t> enc(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) enc[i] = seppia::f32_to_bf16(vals[i]);
    std::vector<std::byte> raw(enc.size() * sizeof(uint16_t));
    std::memcpy(raw.data(), enc.data(), raw.size());
    return GgufTensorSpec{std::move(name), 30, {static_cast<int64_t>(vals.size())}, std::move(raw)};
}

void test_gguf_control_vectors(const seppia::test::TempDir& tmp) {
    using namespace seppia;
    using namespace seppia::edit;

    ModelConfig cfg{};
    cfg.hidden = 16;
    cfg.num_layers = 6;
    cfg.num_visits = 6;
    const std::size_t h = static_cast<std::size_t>(cfg.hidden);

    const auto cvec_a = tmp.child("cvec_a.gguf");
    {
        std::vector<float> v1(h, 0.0f);
        v1[0] = 1.5f;
        v1[5] = -2.0f;
        std::vector<float> v3(h, 0.0f);
        v3[2] = 4.0f;
        std::vector<float> v5(h, 0.0f);
        v5[15] = 0.5f;
        std::vector<float> v6(h, 9.0f);
        write_cvec_gguf(cvec_a,
                        {
                            make_f32_tensor("direction.1", v1),
                            make_f16_tensor("direction.3", v3),
                            make_bf16_tensor("direction.5", v5),
                            make_f32_tensor("direction.6", v6),
                        },
                        false);
    }

    const auto cvec_b = tmp.child("cvec_b.gguf");
    {
        std::vector<float> v3(h, 0.0f);
        v3[2] = 1.0f;
        v3[7] = -3.0f;
        std::vector<float> v4(h, 0.0f);
        v4[1] = 2.0f;
        write_cvec_gguf(cvec_b,
                        {
                            make_f32_tensor("direction.3", v3),
                            make_f32_tensor("direction.4", v4),
                        },
                        true);
    }

    {
        Settings s{};
        s.control_vectors = {{cvec_a, 2.0f}};
        const ParsedPlan p = parse(s, cfg);
        SEPPIA_TEST_CHECK(p.kind == Kind::steer);
        SEPPIA_TEST_CHECK(p.hash != 0);
        SEPPIA_TEST_EQ(p.mlp.size(), std::size_t{6});
        SEPPIA_TEST_CHECK(!p.mlp[0].has_steer());
        SEPPIA_TEST_CHECK(p.mlp[1].has_steer());
        SEPPIA_TEST_CHECK(!p.mlp[2].has_steer());
        SEPPIA_TEST_CHECK(p.mlp[3].has_steer());
        SEPPIA_TEST_CHECK(!p.mlp[4].has_steer());
        SEPPIA_TEST_CHECK(p.mlp[5].has_steer());
        for (const VisitOffsets& vo : p.attn) SEPPIA_TEST_CHECK(!vo.is_active());

        SEPPIA_TEST_NEAR(p.mlp[1].steer_alpha, 1.0f, 1e-6f);
        SEPPIA_TEST_CHECK(p.mlp[1].steer_vec_off % 16 == 0);
        const auto* d1 = reinterpret_cast<const float*>(p.blob.data() + p.mlp[1].steer_vec_off);
        SEPPIA_TEST_NEAR(d1[0], 3.0f, 1e-6f);
        SEPPIA_TEST_NEAR(d1[5], -4.0f, 1e-6f);

        const auto* d3 = reinterpret_cast<const float*>(p.blob.data() + p.mlp[3].steer_vec_off);
        SEPPIA_TEST_NEAR(d3[2], 8.0f, 1e-3f);

        const auto* d5 = reinterpret_cast<const float*>(p.blob.data() + p.mlp[5].steer_vec_off);
        SEPPIA_TEST_NEAR(d5[15], 1.0f, 1e-3f);

        Settings s_neg{};
        s_neg.control_vectors = {{cvec_a, -2.0f}};
        const ParsedPlan p_neg = parse(s_neg, cfg);
        SEPPIA_TEST_CHECK(p_neg.hash != 0 && p_neg.hash != p.hash);

        Settings s_steer_gguf{};
        s_steer_gguf.steer_path = cvec_a;
        s_steer_gguf.steer_scale = 2.0f;
        const ParsedPlan p_sg = parse(s_steer_gguf, cfg);
        SEPPIA_TEST_CHECK(p_sg.kind == Kind::steer);
        SEPPIA_TEST_EQ(p_sg.hash, p.hash);
    }

    {
        Settings s{};
        s.control_vectors = {{cvec_a, 0.5f}, {cvec_b, -2.0f}};
        const ParsedPlan p = parse(s, cfg);
        SEPPIA_TEST_CHECK(p.kind == Kind::steer);
        SEPPIA_TEST_CHECK(p.mlp[1].has_steer());
        SEPPIA_TEST_CHECK(p.mlp[3].has_steer());
        SEPPIA_TEST_CHECK(p.mlp[4].has_steer());
        SEPPIA_TEST_CHECK(p.mlp[5].has_steer());

        const auto* d3 = reinterpret_cast<const float*>(p.blob.data() + p.mlp[3].steer_vec_off);
        SEPPIA_TEST_NEAR(d3[2], 0.0f, 1e-5f);
        SEPPIA_TEST_NEAR(d3[7], 6.0f, 1e-5f);
        const auto* d4 = reinterpret_cast<const float*>(p.blob.data() + p.mlp[4].steer_vec_off);
        SEPPIA_TEST_NEAR(d4[1], -4.0f, 1e-5f);

        Settings s_rev{};
        s_rev.control_vectors = {{cvec_b, -2.0f}, {cvec_a, 0.5f}};
        const ParsedPlan p_rev = parse(s_rev, cfg);
        SEPPIA_TEST_EQ(p_rev.hash, p.hash);
    }

    {
        Settings s_cancel{};
        s_cancel.control_vectors = {{cvec_a, 1.25f}, {cvec_a, -1.25f}};
        const ParsedPlan p_cancel = parse(s_cancel, cfg);
        SEPPIA_TEST_CHECK(p_cancel.kind == Kind::none);
        SEPPIA_TEST_EQ(p_cancel.hash, uint64_t{0});
        SEPPIA_TEST_CHECK(p_cancel.blob.empty());
    }

    {
        Settings s_rng{};
        s_rng.control_vectors = {{cvec_a, 1.0f}};
        s_rng.control_layer_start = 2;
        s_rng.control_layer_end = 4;
        const ParsedPlan p_rng = parse(s_rng, cfg);
        SEPPIA_TEST_CHECK(p_rng.kind == Kind::steer);
        SEPPIA_TEST_CHECK(!p_rng.mlp[1].has_steer());
        SEPPIA_TEST_CHECK(p_rng.mlp[3].has_steer());
        SEPPIA_TEST_CHECK(!p_rng.mlp[5].has_steer());

        Settings s_full{};
        s_full.control_vectors = {{cvec_a, 1.0f}};
        const ParsedPlan p_full = parse(s_full, cfg);
        SEPPIA_TEST_CHECK(p_rng.hash != p_full.hash);

        Settings s_clamp{};
        s_clamp.control_vectors = {{cvec_a, 1.0f}};
        s_clamp.control_layer_start = 0;
        s_clamp.control_layer_end = 999;
        const ParsedPlan p_clamp = parse(s_clamp, cfg);
        SEPPIA_TEST_EQ(p_clamp.hash, p_full.hash);

        Settings s_above{};
        s_above.control_vectors = {{cvec_a, 1.0f}};
        s_above.control_layer_start = 10;
        s_above.control_layer_end = 20;
        const ParsedPlan p_above = parse(s_above, cfg);
        SEPPIA_TEST_CHECK(p_above.kind == Kind::none);
        SEPPIA_TEST_EQ(p_above.hash, uint64_t{0});

        Settings s_inv{};
        s_inv.control_vectors = {{cvec_a, 1.0f}};
        s_inv.control_layer_start = 4;
        s_inv.control_layer_end = 2;
        SEPPIA_TEST_THROWS(parse(s_inv, cfg), std::invalid_argument);
    }

    {
        const auto bad_dim = tmp.child("bad_dim.gguf");
        write_cvec_gguf(bad_dim, {make_f32_tensor("direction.1", std::vector<float>(8, 1.0f))});
        Settings s{};
        s.control_vectors = {{bad_dim, 1.0f}};
        SEPPIA_TEST_THROWS(parse(s, cfg), std::runtime_error);
    }
    {
        const auto bad_2d = tmp.child("bad_2d.gguf");
        write_cvec_gguf(bad_2d, {make_f32_tensor("direction.1", std::vector<float>(16, 1.0f), {4, 4})});
        Settings s{};
        s.control_vectors = {{bad_2d, 1.0f}};
        SEPPIA_TEST_THROWS(parse(s, cfg), std::runtime_error);
    }
    {
        const auto bad_empty = tmp.child("no_dirs.gguf");
        write_cvec_gguf(bad_empty, {make_f32_tensor("other.tensor", std::vector<float>(16, 1.0f))});
        Settings s{};
        s.control_vectors = {{bad_empty, 1.0f}};
        SEPPIA_TEST_THROWS(parse(s, cfg), std::runtime_error);
    }
    {
        const auto bad_name = tmp.child("bad_name.gguf");
        write_cvec_gguf(bad_name, {make_f32_tensor("direction.foo", std::vector<float>(16, 1.0f))});
        Settings s{};
        s.control_vectors = {{bad_name, 1.0f}};
        SEPPIA_TEST_THROWS(parse(s, cfg), std::runtime_error);
    }
    {
        const auto bad_nan = tmp.child("bad_nan.gguf");
        std::vector<float> vals(h, 0.0f);
        vals[3] = std::numeric_limits<float>::quiet_NaN();
        write_cvec_gguf(bad_nan, {make_f32_tensor("direction.1", vals)});
        Settings s{};
        s.control_vectors = {{bad_nan, 1.0f}};
        SEPPIA_TEST_THROWS(parse(s, cfg), std::runtime_error);
    }
}

}  // namespace

int main() {
    return seppia::test::run("edit_parser", [] {
    using namespace seppia;
    using namespace seppia::edit;

    test::TempDir tmp("seppia_edit_parser_test");
    constexpr ModelConfig k_ink = ModelConfig::inkling2_mini();
    constexpr std::size_t k_v = static_cast<std::size_t>(k_ink.effective_visits());
    constexpr std::size_t k_h = static_cast<std::size_t>(k_ink.hidden);

    {
        const ParsedPlan p = parse(Settings{});
        SEPPIA_TEST_CHECK(p.kind == Kind::none);
        SEPPIA_TEST_CHECK(p.hash == 0);
        SEPPIA_TEST_CHECK(p.blob.empty());

        Plan a{};
        a.kind = Kind::steer;
        a.attn.resize(1);
        a.attn[0].steer_alpha = 1.0f;
        Plan b = std::move(a);
        SEPPIA_TEST_CHECK(!a.is_active() && b.is_active() && a.attn.empty() &&
                          a.attn_at(0).steer_alpha == 0.0f && b.attn_at(0).steer_alpha == 1.0f);
    }

    const std::filesystem::path plain_path = tmp.path() / "plain.safetensors";
    {
        std::vector<float> attn_dirs(k_v * k_h, 0.0f);
        std::vector<float> mlp_dirs(k_v * k_h, 0.0f);
        attn_dirs[0] = 3.0f;
        attn_dirs[1] = 4.0f;
        std::vector<float> attn_w(k_v, 0.0f);
        std::vector<float> mlp_w(k_v, 0.0f);
        attn_w[0] = 0.75f;

        std::vector<safetensors::WriteTensor> tensors = {
            {"attn_dirs", weights::Storage::f32, {k_ink.effective_visits(), k_ink.hidden}, as_bytes(attn_dirs)},
            {"mlp_dirs", weights::Storage::f32, {k_ink.effective_visits(), k_ink.hidden}, as_bytes(mlp_dirs)},
            {"attn_w", weights::Storage::f32, {k_ink.effective_visits()}, as_bytes(attn_w)},
            {"mlp_w", weights::Storage::f32, {k_ink.effective_visits()}, as_bytes(mlp_w)},
        };
        safetensors::write_file(plain_path, tensors);

        Settings s{};
        s.ablation_path = plain_path;
        const ParsedPlan p = parse(s);
        SEPPIA_TEST_CHECK(p.kind == Kind::ablation);
        SEPPIA_TEST_CHECK(p.hash != 0);
        SEPPIA_TEST_CHECK(p.attn[0].ablation == AblationKind::plain);
        SEPPIA_TEST_CHECK(!p.attn[1].is_active());
        SEPPIA_TEST_CHECK(p.attn[0].ablation_params_off % 16 == 0);
        SEPPIA_TEST_CHECK(p.attn[0].ablation_dir_off % 16 == 0);
        SEPPIA_TEST_CHECK(p.attn[0].ablation_detector_off == k_no_offset);

        const auto* params =
            reinterpret_cast<const float*>(p.blob.data() + p.attn[0].ablation_params_off);
        SEPPIA_TEST_CHECK(std::fabs(params[0] - 0.75f) < 1e-6f);
        SEPPIA_TEST_CHECK(params[1] == 0.0f);
        SEPPIA_TEST_CHECK(params[2] == -std::numeric_limits<float>::max());
        SEPPIA_TEST_CHECK(params[3] == 0.0f);

        const auto* dir = reinterpret_cast<const float*>(p.blob.data() + p.attn[0].ablation_dir_off);
        SEPPIA_TEST_CHECK(std::fabs(dir[0] - 0.6f) < 1e-6f);
        SEPPIA_TEST_CHECK(std::fabs(dir[1] - 0.8f) < 1e-6f);
    }

    const std::filesystem::path det_path = tmp.path() / "detected.safetensors";
    {
        std::vector<float> dirs(k_v * k_h, 0.0f);
        dirs[2 * k_h + 0] = 2.0f;
        std::vector<float> det(k_v * k_h, 0.0f);
        det[2 * k_h + 0] = 5.0f;
        std::vector<float> weight(k_v, 0.0f);
        std::vector<float> offset(k_v, 0.0f);
        std::vector<float> thresh(k_v, 0.0f);
        weight[2] = 1.25f;
        offset[2] = 0.5f;
        thresh[2] = 0.25f;
        std::vector<float> gate = {1.0f};
        std::vector<float> zeros_v(k_v, 0.0f);

        std::vector<safetensors::WriteTensor> tensors = {
            {"attn_dirs", weights::Storage::f32, {k_ink.effective_visits(), k_ink.hidden}, as_bytes(dirs)},
            {"mlp_dirs", weights::Storage::f32, {k_ink.effective_visits(), k_ink.hidden}, as_bytes(dirs)},
            {"attn_weight", weights::Storage::f32, {k_ink.effective_visits()}, as_bytes(weight)},
            {"mlp_weight", weights::Storage::f32, {k_ink.effective_visits()}, as_bytes(zeros_v)},
            {"attn_offset", weights::Storage::f32, {k_ink.effective_visits()}, as_bytes(offset)},
            {"mlp_offset", weights::Storage::f32, {k_ink.effective_visits()}, as_bytes(zeros_v)},
            {"attn_det", weights::Storage::f32, {k_ink.effective_visits(), k_ink.hidden}, as_bytes(det)},
            {"mlp_det", weights::Storage::f32, {k_ink.effective_visits(), k_ink.hidden}, as_bytes(det)},
            {"attn_threshold", weights::Storage::f32, {k_ink.effective_visits()}, as_bytes(thresh)},
            {"mlp_threshold", weights::Storage::f32, {k_ink.effective_visits()}, as_bytes(zeros_v)},
            {"gate", weights::Storage::f32, {1}, as_bytes(gate)},
        };
        safetensors::write_file(det_path, tensors);

        Settings s{};
        s.ablation_path = det_path;
        const ParsedPlan p = parse(s);
        SEPPIA_TEST_CHECK(p.kind == Kind::ablation);
        SEPPIA_TEST_CHECK(p.attn[2].ablation == AblationKind::detected);
        SEPPIA_TEST_CHECK(p.attn[2].ablation_detector_off != k_no_offset);
        SEPPIA_TEST_CHECK(p.attn[2].ablation_detector_off % 16 == 0);

        const auto* params =
            reinterpret_cast<const float*>(p.blob.data() + p.attn[2].ablation_params_off);
        SEPPIA_TEST_CHECK(std::fabs(params[0] - 1.25f) < 1e-6f);
        SEPPIA_TEST_CHECK(std::fabs(params[1] - 0.5f) < 1e-6f);
        SEPPIA_TEST_CHECK(params[2] == 0.0f);
        SEPPIA_TEST_CHECK(std::fabs(params[3] - 0.25f) < 1e-6f);

        const auto* det_ptr =
            reinterpret_cast<const float*>(p.blob.data() + p.attn[2].ablation_detector_off);
        SEPPIA_TEST_CHECK(std::fabs(det_ptr[0] - 5.0f) < 1e-6f);
    }

    const std::filesystem::path steer_path = tmp.path() / "steer.safetensors";
    {
        std::vector<uint16_t> mlp_vecs(k_v * k_h, f32_to_bf16(0.0f));
        mlp_vecs[10 * k_h + 3] = f32_to_bf16(2.5f);
        std::vector<float> mlp_alpha(k_v, 0.0f);
        mlp_alpha[10] = 0.4f;

        std::vector<safetensors::WriteTensor> tensors = {
            {"mlp_vecs", weights::Storage::bf16, {k_ink.effective_visits(), k_ink.hidden}, as_bytes(mlp_vecs)},
            {"mlp_alpha", weights::Storage::f32, {k_ink.effective_visits()}, as_bytes(mlp_alpha)},
        };
        safetensors::write_file(steer_path, tensors);

        Settings s_zero{};
        s_zero.steer_path = steer_path;
        s_zero.steer_scale = 0.0f;
        const ParsedPlan p_zero = parse(s_zero);
        SEPPIA_TEST_CHECK(p_zero.kind == Kind::none);
        SEPPIA_TEST_CHECK(p_zero.hash == 0);
        SEPPIA_TEST_CHECK(p_zero.blob.empty());
        SEPPIA_TEST_CHECK(p_zero.mlp[10].steer_vec_off == k_no_offset);

        Settings s_active{};
        s_active.steer_path = steer_path;
        s_active.steer_scale = 2.0f;
        const ParsedPlan p_steer = parse(s_active);
        SEPPIA_TEST_CHECK(p_steer.kind == Kind::steer);
        SEPPIA_TEST_CHECK(p_steer.mlp[10].has_steer());
        SEPPIA_TEST_CHECK(p_steer.mlp[10].steer_vec_off % 16 == 0);
        SEPPIA_TEST_CHECK(std::fabs(p_steer.mlp[10].steer_alpha - 0.8f) < 1e-6f);
        const auto* vec = reinterpret_cast<const float*>(p_steer.blob.data() + p_steer.mlp[10].steer_vec_off);
        SEPPIA_TEST_CHECK(std::fabs(vec[3] - 2.5f) < 1e-6f);

        Settings s_combo{};
        s_combo.ablation_path = plain_path;
        s_combo.steer_path = steer_path;
        s_combo.steer_scale = 2.0f;
        const ParsedPlan p_combo1 = parse(s_combo);
        const ParsedPlan p_combo2 = parse(s_combo);
        SEPPIA_TEST_CHECK(p_combo1.kind == Kind::combined);
        SEPPIA_TEST_CHECK(p_combo1.hash == p_combo2.hash);
        SEPPIA_TEST_CHECK(p_combo1.hash != p_steer.hash);
    }

    test_gguf_control_vectors(tmp);

    });
}
