#include "cli/args.h"
#include "serve/auth.h"
#include "cli/doctor.h"
#include "cli/models_preset.h"
#include "cli/opencode.h"
#include "cli/warm.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/options.h"
#include "inkling2_chat_fixture.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;

gpu::Facts make_gpu(const char* name, int maj, int min, int sms, std::size_t vram_gb,
                    bool fp8, bool pdl = false, bool graph_cond = false, bool blk_mma = false) {
    gpu::Facts f{};
    std::strncpy(f.name.data(), name, f.name.size() - 1);
    f.cc_major = maj;
    f.cc_minor = min;
    f.sms = sms;
    f.vram_bytes = vram_gb << 30;
    f.has_fp8 = fp8;
    f.has_pdl = pdl;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = graph_cond;
    f.has_block_scaled_mma = blk_mma;
    return f;
}

gpu::Facts make_4090_facts() { return make_gpu("NVIDIA GeForce RTX 4090", 8, 9, 128, 24, true); }
gpu::Facts make_3090_facts() { return make_gpu("NVIDIA GeForce RTX 3090", 8, 6, 82, 24, false); }
gpu::Facts make_5090_facts() { return make_gpu("NVIDIA GeForce RTX 5090", 12, 0, 170, 32, true, true, true, true); }

void parse_argv_with(cli::ArgParser& ap, const std::vector<const char*>& args) {
    std::vector<std::string> storage(args.begin(), args.end());
    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (std::string& s : storage) argv.push_back(s.data());
    ap.parse_or_throw(static_cast<int>(argv.size()), argv.data());
}

Options parse_engine_args(const std::vector<const char*>& args) {
    cli::ArgParser ap("seppia", "test");
    cli::EngineFlags flags{};
    cli::add_engine_flags(ap, flags);
    parse_argv_with(ap, args);
    return cli::build_engine_options(ap, flags);
}

void test_ctx_and_budget_parsers() {
    struct CtxCase { const char* s; gpu::CtxMode mode; int tokens; };
    for (const CtxCase& tc : {CtxCase{"auto", gpu::CtxMode::auto_fit, 512000},
                              {"auto:131072", gpu::CtxMode::auto_fit, 131072},
                              {"65536", gpu::CtxMode::fixed, 65536}}) {
        const auto c = parse_ctx_limit(tc.s);
        SEPPIA_TEST_CHECK(c.mode == tc.mode);
        SEPPIA_TEST_EQ(c.tokens, tc.tokens);
    }
    for (const char* bad : {"0", "-16", "auto:0", "bogus"}) {
        SEPPIA_TEST_THROWS(parse_ctx_limit(bad), std::invalid_argument);
    }

    tier::Settings t{};
    struct HostCase { const char* s; tier::HostMode mode; std::optional<std::size_t> bytes; };
    for (const HostCase& tc : {
             HostCase{"off", tier::HostMode::disabled, std::size_t{0}},
             {"auto", tier::HostMode::auto_size, std::nullopt},
             {"16G", tier::HostMode::fixed_bytes, std::size_t{16} << 30},
             {"0", tier::HostMode::disabled, std::nullopt},
         }) {
        parse_host_budget(tc.s, t);
        SEPPIA_TEST_CHECK(t.host_mode == tc.mode);
        if (tc.bytes) SEPPIA_TEST_EQ(t.host_budget_bytes, *tc.bytes);
    }
    SEPPIA_TEST_THROWS(parse_host_budget("not-a-size", t), std::invalid_argument);
}

void test_env_parsing() {
    test::ScopedEnv e_model("SEPPIA_MODEL", "/tmp/inkling-test");
    test::ScopedEnv e_vp("SEPPIA_VISION_PATH", "/tmp/mmproj.gguf");
    test::ScopedEnv e_dev("SEPPIA_DEVICE", "1");
    test::ScopedEnv e_prof("SEPPIA_PROFILE", "4090");
    test::ScopedEnv e_dense("SEPPIA_DENSE", "int8");
    test::ScopedEnv e_kv("SEPPIA_KV", "k8v4");
    test::ScopedEnv e_ctx("SEPPIA_CTX", "auto:262144");
    test::ScopedEnv e_chunk("SEPPIA_PREFILL_CHUNK", "1024");
    test::ScopedEnv e_draft("SEPPIA_DRAFTER", "dspark");
    test::ScopedEnv e_conf("SEPPIA_MIN_CONFIDENCE", "0.75");
    test::ScopedEnv e_embed("SEPPIA_EMBED_HOST", "true");
    test::ScopedEnv e_vis("SEPPIA_VISION", "false");
    test::ScopedEnv e_steer("SEPPIA_STEER_SCALE", "1.5");
    test::ScopedEnv e_host("SEPPIA_KV_HOST_BUDGET", "8G");
    test::ScopedEnv e_ddir("SEPPIA_KV_DISK_DIR", "/tmp/kv-disk");
    test::ScopedEnv e_db("SEPPIA_KV_DISK_BUDGET", "64G");
    test::ScopedEnv e_park("SEPPIA_MIN_PARK_TOKENS", "512");
    test::ScopedEnv e_graphs("SEPPIA_CUDA_GRAPHS", "0");
    test::ScopedEnv e_cb("SEPPIA_DFLASH2_HOST_CODEBOOKS", nullptr);
    test::ScopedEnv e_suf("SEPPIA_DFLASH2_SUFFIX", nullptr);

    const Options opt = options_from_env();
    SEPPIA_TEST_EQ(opt.model_path.string(), std::string("/tmp/inkling-test"));
    SEPPIA_TEST_CHECK(opt.vision_path == std::filesystem::path("/tmp/mmproj.gguf"));
    SEPPIA_TEST_EQ(opt.device_index, 1);
    SEPPIA_TEST_CHECK(opt.preset == gpu::Preset::rtx_4090);
    SEPPIA_TEST_CHECK(opt.overrides.dense == weights::DenseFormat::int8);
    SEPPIA_TEST_CHECK(opt.overrides.kv == kv::Format::k8v4);
    SEPPIA_TEST_CHECK(opt.overrides.ctx.has_value() && opt.overrides.ctx->mode == gpu::CtxMode::auto_fit);
    SEPPIA_TEST_EQ(opt.overrides.ctx->tokens, 262144);
    SEPPIA_TEST_EQ(opt.overrides.prefill_chunk_tokens.value_or(0), 1024);
    SEPPIA_TEST_CHECK(opt.overrides.drafter == draft::Kind::dspark);
    SEPPIA_TEST_NEAR(opt.drafter.min_confidence, 0.75, 1e-6);
    SEPPIA_TEST_CHECK(opt.overrides.is_embed_host == true &&
                      opt.overrides.vision_mode == gpu::VisionMode::off);
    SEPPIA_TEST_NEAR(opt.edit.steer_scale, 1.5, 1e-6);
    SEPPIA_TEST_CHECK(opt.tier.host_mode == tier::HostMode::fixed_bytes);
    SEPPIA_TEST_EQ(opt.tier.host_budget_bytes, std::size_t{8} << 30);
    SEPPIA_TEST_CHECK(opt.tier.disk_dir == std::filesystem::path("/tmp/kv-disk"));
    SEPPIA_TEST_EQ(opt.tier.disk_budget_bytes.value_or(0), std::size_t{64} << 30);
    SEPPIA_TEST_EQ(opt.tier.min_park_tokens, 512);
    SEPPIA_TEST_CHECK(!opt.use_cuda_graphs && !opt.drafter.host_codebooks.has_value() && opt.drafter.has_dflash2_suffix);

    for (const std::pair<const char*, std::optional<bool>> tc :
         {std::pair{"0", std::optional<bool>{false}}, {"1", std::optional<bool>{true}}, {"auto", std::nullopt}}) {
        test::ScopedEnv g("SEPPIA_DFLASH2_HOST_CODEBOOKS", tc.first);
        Options base;
        base.drafter.host_codebooks = true;
        SEPPIA_TEST_CHECK(options_from_env(base).drafter.host_codebooks == tc.second);
    }
    for (const std::pair<const char*, bool> tc : {std::pair{"0", false}, {"1", true}}) {
        test::ScopedEnv g("SEPPIA_DFLASH2_SUFFIX", tc.first);
        SEPPIA_TEST_EQ(options_from_env().drafter.has_dflash2_suffix, tc.second);
    }
    for (const std::pair<const char*, const char*> bad : {
             std::pair{"SEPPIA_DFLASH2_HOST_CODEBOOKS", "bogus"},
             {"SEPPIA_DFLASH2_SUFFIX", "bogus"},
             {"SEPPIA_PROFILE", "bogus"},
         }) {
        test::ScopedEnv g(bad.first, bad.second);
        SEPPIA_TEST_THROWS(options_from_env(), std::invalid_argument);
    }
}

void test_validation_and_resolve() {
    for (const std::function<void(Options&)>& mutate : std::vector<std::function<void(Options&)>>{
             [](Options& o) { o.device_index = -1; },
             [](Options& o) { o.drafter.min_confidence = 1.5f; },
             [](Options& o) { o.drafter.max_tokens = 0; },
             [](Options& o) { o.tier.host_mode = tier::HostMode::fixed_bytes; o.tier.host_budget_bytes = 0; },
             [](Options& o) { o.edit.steer_scale = std::numeric_limits<float>::quiet_NaN(); },
         }) {
        Options bad;
        mutate(bad);
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }

    const gpu::Facts f4090 = make_4090_facts();
    const gpu::Facts f3090 = make_3090_facts();
    const gpu::Facts f5090 = make_5090_facts();

    {
        Options opt;
        opt.preset = gpu::Preset::none;
        const ResolvedOptions res = resolve_options(opt, f4090);
        SEPPIA_TEST_CHECK(res.profile.vision_mode == gpu::VisionMode::resident &&
                          res.profile.precision.dense == weights::DenseFormat::bf16 &&
                          res.profile.precision.kv == kv::Format::fp8);
    }
    {
        Options opt;
        opt.preset = gpu::Preset::none;
        opt.overrides.vision_mode = gpu::VisionMode::off;
        const ResolvedOptions res = resolve_options(opt, f3090);
        SEPPIA_TEST_CHECK(res.profile.vision_mode == gpu::VisionMode::off &&
                          res.profile.precision.kv == kv::Format::int8);
    }
    {
        Options opt;
        opt.preset = gpu::Preset::auto_pick;
        const ResolvedOptions res = resolve_options(opt, f5090);
        SEPPIA_TEST_CHECK(res.profile.vision_mode == gpu::VisionMode::resident &&
                          res.profile.precision.dense == weights::DenseFormat::fp8 &&
                          res.profile.precision.kv == kv::Format::fp8 &&
                          res.weight_policy.wproj[0] == weights::DenseFormat::fp8);
    }
}

void test_cli_quant_flags() {
    {
        const Options opt = parse_engine_args(
            {"seppia", "model", "--quant", "dense=int8", "--quant", "kv=k8v4", "--quant", "vision=fp8"});
        SEPPIA_TEST_CHECK(opt.overrides.dense == weights::DenseFormat::int8 &&
                          opt.overrides.kv == kv::Format::k8v4 &&
                          opt.overrides.vision == gpu::VisionFormat::fp8);
    }
    {
        const Options opt = parse_engine_args({"seppia", "model", "--quant=dense=bf16,kv=fp8,vision=bf16"});
        SEPPIA_TEST_CHECK(opt.overrides.dense == weights::DenseFormat::bf16 &&
                          opt.overrides.dense_repack == gpu::DenseRepackMode::native &&
                          opt.overrides.kv == kv::Format::fp8 &&
                          opt.overrides.vision == gpu::VisionFormat::bf16);
    }
    {
        const Options opt_mx = parse_engine_args({"seppia", "model", "--quant", "vision=mxfp8"});
        SEPPIA_TEST_CHECK(opt_mx.overrides.vision == gpu::VisionFormat::mxfp8);
        const Options opt_nv4 = parse_engine_args({"seppia", "model", "--quant", "vision=nvfp4"});
        SEPPIA_TEST_CHECK(opt_nv4.overrides.vision == gpu::VisionFormat::nvfp4);
    }
    {
        const Options opt_def = parse_engine_args({"seppia", "model"});
        SEPPIA_TEST_CHECK(!opt_def.overrides.dense.has_value() &&
                          opt_def.overrides.dense_repack == gpu::DenseRepackMode::auto_pick);

        const Options opt_native = parse_engine_args({"seppia", "model", "--quant", "dense=native"});
        SEPPIA_TEST_CHECK(!opt_native.overrides.dense.has_value() &&
                          opt_native.overrides.dense_repack == gpu::DenseRepackMode::native);

        const Options opt_fp8 = parse_engine_args({"seppia", "model", "--quant", "dense=fp8"});
        SEPPIA_TEST_CHECK(opt_fp8.overrides.dense == weights::DenseFormat::fp8 &&
                          opt_fp8.overrides.dense_repack == gpu::DenseRepackMode::fp8);

        const Options opt_auto =
            parse_engine_args({"seppia", "model", "--quant", "dense=fp8", "--quant", "dense=auto"});
        SEPPIA_TEST_CHECK(!opt_auto.overrides.dense.has_value() &&
                          opt_auto.overrides.dense_repack == gpu::DenseRepackMode::auto_pick);

        const gpu::Facts f5090 = make_5090_facts();
        SEPPIA_TEST_CHECK(build_plan_request(resolve_options(opt_native, f5090), false).dense_repack ==
                          gpu::DenseRepackMode::native);
        SEPPIA_TEST_CHECK(build_plan_request(resolve_options(opt_fp8, f5090), false).dense_repack ==
                          gpu::DenseRepackMode::fp8);
        SEPPIA_TEST_CHECK(build_plan_request(resolve_options(opt_auto, f5090), false).dense_repack ==
                          gpu::DenseRepackMode::auto_pick);
    }
    {
        SEPPIA_TEST_CHECK(parse_engine_args({"seppia", "model", "--quant", "kv=tq4"}).overrides.kv == kv::Format::tq4);
        SEPPIA_TEST_CHECK(parse_engine_args({"seppia", "model", "--quant", "kv=tq3"}).overrides.kv == kv::Format::tq3);
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags flags{};
        cli::add_engine_flags(ap, flags);
        const std::string h = ap.help();
        SEPPIA_TEST_CHECK(h.find("tq4") != std::string::npos && h.find("tq3") != std::string::npos);
    }
    {
        const gpu::Facts f3090 = make_3090_facts();
        const gpu::Facts f4090 = make_4090_facts();
        for (const auto& args : std::vector<std::vector<const char*>>{
                 {"seppia", "model"}, {"seppia", "model", "--quant", "vision=auto"}}) {
            const Options o = parse_engine_args(args);
            SEPPIA_TEST_CHECK(resolve_options(o, f4090).profile.precision.vision == gpu::VisionFormat::auto_pick);
            SEPPIA_TEST_CHECK(resolve_options(o, f3090).profile.precision.vision == gpu::VisionFormat::auto_pick);
        }
        SEPPIA_TEST_CHECK(gpu::pick(f4090, gpu::Preset::auto_pick).precision.vision == gpu::VisionFormat::auto_pick);
        SEPPIA_TEST_THROWS((void)resolve_options(parse_engine_args({"seppia", "model", "--quant", "vision=fp8"}), f3090),
                           std::invalid_argument);
    }
    {
        const Options opt_mtp = parse_engine_args({"seppia", "model", "--drafter", "mtp"});
        SEPPIA_TEST_CHECK(opt_mtp.overrides.drafter == draft::Kind::mtp);
        validate_options(opt_mtp);
        test::TempDir df_tmp("seppia_test_dflash2_path");
        const std::string df_dir = df_tmp.path().string();
        const Options opt_df =
            parse_engine_args({"seppia", "model", "--drafter", "dflash2", "--drafter-path", df_dir.c_str()});
        SEPPIA_TEST_CHECK(opt_df.overrides.drafter == draft::Kind::dflash2 &&
                          opt_df.drafter.weights_path == df_tmp.path() &&
                          !opt_df.drafter.min_confidence_explicit && !opt_df.drafter.max_tokens_explicit &&
                          opt_df.drafter.max_tokens == 7);
        const Options opt_d4 = parse_engine_args(
            {"seppia", "model", "--quant", "draft=int4", "--min-confidence", "0.35", "--draft-tokens", "4"});
        SEPPIA_TEST_CHECK(opt_d4.overrides.draft == weights::DenseFormat::int4 &&
                          opt_d4.drafter.min_confidence_explicit && opt_d4.drafter.max_tokens_explicit &&
                          opt_d4.drafter.max_tokens == 4);
        SEPPIA_TEST_NEAR(opt_d4.drafter.min_confidence, 0.35f, 1e-6);
        validate_options(opt_d4);
        const Options opt_mc0 = parse_engine_args({"seppia", "model", "--min-confidence", "0"});
        SEPPIA_TEST_CHECK(opt_mc0.drafter.min_confidence_explicit);
        SEPPIA_TEST_NEAR(opt_mc0.drafter.min_confidence, 0.0f, 1e-6);

        const Options opt_suf =
            parse_engine_args({"seppia", "model", "--drafter", "suffix", "--suffix-corpus", "/tmp/corpus.bin"});
        SEPPIA_TEST_CHECK(opt_suf.overrides.drafter == draft::Kind::suffix &&
                          opt_suf.drafter.suffix_corpus_path == std::filesystem::path("/tmp/corpus.bin"));
        const Options opt_hyb = parse_engine_args({"seppia", "model", "--drafter", "hybrid",
                                                   "--suffix-corpus", "/tmp/c2.bin", "--draft-shortlist", "/tmp/sl.bin"});
        SEPPIA_TEST_CHECK(opt_hyb.overrides.drafter == draft::Kind::hybrid &&
                          opt_hyb.drafter.suffix_corpus_path == std::filesystem::path("/tmp/c2.bin") &&
                          opt_hyb.drafter.shortlist_path == std::filesystem::path("/tmp/sl.bin"));
    }
    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--draft-tokens", "0"},
             {"seppia", "model", "--draft-tokens", "17"},
             {"seppia", "model", "--quant", "draft=fp8"},
             {"seppia", "model", "--drafter", "ngram"},
             {"seppia", "model", "--dense", "int8"},
             {"seppia", "model", "--kv", "k8v4"},
             {"seppia", "model", "--quant", "bad=fp8"},
             {"seppia", "model", "--quant", "vision=q4_0"},
             {"seppia", "model", "--quant", "dense"},
         }) {
        SEPPIA_TEST_THROWS((void)parse_engine_args(bad), std::exception);
    }
}

void test_arg_parser() {
    auto parse = [](std::initializer_list<const char*> args) {
        return parse_engine_args(std::vector<const char*>(args));
    };
    auto error_of = [&](std::initializer_list<const char*> args) -> std::string {
        try {
            (void)parse(args);
        } catch (const std::exception& e) {
            return e.what();
        }
        return {};
    };

    {
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags flags{};
        cli::add_engine_flags(ap, flags);
        const std::string common = ap.help();
        const std::string all = ap.help(true);
        for (const char* s : {"--kv-disk ", "--vision", "--help-all", "advanced options hidden"}) {
            SEPPIA_TEST_CHECK(common.find(s) != std::string::npos);
        }
        for (const char* s : {"--steer-scale", "--no-cuda-graphs", "--mmproj"}) {
            SEPPIA_TEST_CHECK(common.find(s) == std::string::npos);
        }
        for (const char* name : {"--profile", "--prefill-chunk", "--min-confidence", "--draft-tokens",
                                 "--draft-shortlist", "--ple-path", "--lora", "--layer-policy",
                                 "--quant-override-dir", "--ablate", "--steer", "--steer-scale",
                                 "--min-park-tokens", "--qcache-dir", "--no-qcache", "--no-cuda-graphs"}) {
            SEPPIA_TEST_CHECK(common.find(std::string(name) + " ") == std::string::npos &&
                              all.find(name) != std::string::npos);
        }
        SEPPIA_TEST_CHECK(all.find("advanced options hidden") == std::string::npos);
        bool saw_all = false;
        try {
            parse_argv_with(ap, {"seppia", "--help-all"});
        } catch (const cli::HelpRequested& h) {
            saw_all = h.all;
        }
        SEPPIA_TEST_CHECK(saw_all);
    }
    {
        SEPPIA_TEST_CHECK(error_of({"seppia", "model", "--kv-disk-dri", "/tmp/kv"}).find("did you mean --kv-disk-dir") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(error_of({"seppia", "model", "--suffix-corpse", "/tmp/c.bin"}).find("did you mean --suffix-corpus") !=
                          std::string::npos);
        for (const auto& bad : std::vector<std::vector<const char*>>{
                 {"seppia", "model", "--suffix", "/tmp/c.bin"},
                 {"seppia", "model", "--drafter-p", "/tmp/d"},
                 {"seppia", "model", "-x"},
             }) {
            SEPPIA_TEST_THROWS((void)parse_engine_args(bad), cli::ArgError);
        }
    }
    {
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision"}).overrides.vision_mode ==
                          gpu::VisionMode::resident);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision", "on"}).overrides.vision_mode ==
                          gpu::VisionMode::resident);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision", "resident"}).overrides.vision_mode ==
                          gpu::VisionMode::resident);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision", "dynamic"}).overrides.vision_mode ==
                          gpu::VisionMode::dynamic);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision", "off"}).overrides.vision_mode ==
                          gpu::VisionMode::off);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--no-vision"}).overrides.vision_mode ==
                          gpu::VisionMode::off);
        SEPPIA_TEST_CHECK(!parse({"seppia", "model", "--vision", "auto"}).overrides.vision_mode.has_value());
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision=/m/mmproj-f16.gguf"}).vision_path ==
                          std::filesystem::path("/m/mmproj-f16.gguf"));
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--vision-path", "/m/side"}).vision_path ==
                          std::filesystem::path("/m/side"));
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--mmproj=/m/mmproj.gguf"}).vision_path ==
                          std::filesystem::path("/m/mmproj.gguf"));
        const Options bare = parse({"seppia", "--vision", "model"});
        SEPPIA_TEST_CHECK(bare.overrides.vision_mode == gpu::VisionMode::resident &&
                          bare.model_path == std::filesystem::path("model"));
    }
    {
        const Options d0 = parse({"seppia", "model", "--draft-experts", "0"});
        SEPPIA_TEST_EQ(d0.drafter.max_active_experts, 0);
        validate_options(d0);
        const Options d32 = parse({"seppia", "model", "--draft-experts", "32"});
        SEPPIA_TEST_EQ(d32.drafter.max_active_experts, 32);
        validate_options(d32);
        for (int bad_e : {-1, 2, 129}) {
            Options bad;
            bad.drafter.max_active_experts = bad_e;
            SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
        }
        const Options nps = parse({"seppia", "model", "--no-prompt-skip"});
        SEPPIA_TEST_CHECK(!nps.allow_prompt_skip);
        test::TempDir ptmp("seppia_test_draft_profile");
        const auto good_p = ptmp.path() / "good.json";
        {
            std::ofstream out(good_p);
            out << "[0, 1, 2, 3]";
        }
        Options ok_p;
        ok_p.drafter.max_active_experts = 4;
        ok_p.drafter.expert_profile_path = good_p;
        validate_options(ok_p);
        Options missing_p;
        missing_p.drafter.expert_profile_path = ptmp.path() / "missing.json";
        SEPPIA_TEST_THROWS(validate_options(missing_p), std::invalid_argument);
        const auto corrupt_p = ptmp.path() / "corrupt.json";
        {
            std::ofstream out(corrupt_p);
            out << "[0, \"bad\"]";
        }
        Options bad_corrupt;
        bad_corrupt.drafter.expert_profile_path = corrupt_p;
        SEPPIA_TEST_THROWS(validate_options(bad_corrupt), std::invalid_argument);
        const auto dupe_p = ptmp.path() / "dupe.json";
        {
            std::ofstream out(dupe_p);
            out << "[1, 2, 1]";
        }
        Options bad_dupe;
        bad_dupe.drafter.expert_profile_path = dupe_p;
        SEPPIA_TEST_THROWS(validate_options(bad_dupe), std::invalid_argument);
        const auto oob_p = ptmp.path() / "oob.json";
        {
            std::ofstream out(oob_p);
            out << "[0, 1, 128]";
        }
        Options bad_oob;
        bad_oob.drafter.expert_profile_path = oob_p;
        SEPPIA_TEST_THROWS(validate_options(bad_oob), std::invalid_argument);
    }
    {
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--embed-host"}).overrides.is_embed_host == true);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--embed-host", "off"}).overrides.is_embed_host == false);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--no-embed-host"}).overrides.is_embed_host == false);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--embed-host=on"}).overrides.is_embed_host == true);
        SEPPIA_TEST_CHECK(!parse({"seppia", "model", "--embed-host", "auto"}).overrides.is_embed_host.has_value());
        SEPPIA_TEST_THROWS((void)parse({"seppia", "model", "--embed-host=maybe"}), std::invalid_argument);
    }
    {
        const Options legacy = parse({"seppia", "model", "--kv-disk-dir", "/tmp/kv"});
        SEPPIA_TEST_CHECK(legacy.tier.disk_dir == std::filesystem::path("/tmp/kv") &&
                          legacy.tier.disk_budget_bytes == tier::k_default_disk_budget_bytes);
        SEPPIA_TEST_CHECK(parse({"seppia", "model", "--kv-disk", "/tmp/kv", "--kv-disk-budget", "2gb"})
                              .tier.disk_budget_bytes == (std::size_t{2} << 30));
        {
            test::ScopedEnv g("SEPPIA_KV_DISK_DIR", "/tmp/seppia-kv-env");
            SEPPIA_TEST_CHECK(parse({"seppia", "model", "--kv-disk", "auto"}).tier.disk_dir ==
                              std::filesystem::path("/tmp/seppia-kv-env"));
            SEPPIA_TEST_CHECK(!parse({"seppia", "model", "--kv-disk", "off"}).tier.disk_dir.has_value());
        }
        SEPPIA_TEST_CHECK(cli::default_kv_disk_dir().filename() == "kv");
    }
    {
        const Options lo = parse({"seppia", "model", "--lora", "/tmp/a.gguf", "--lora", "D:\\l\\b.gguf:0.5",
                                  "--lora", "C:\\l\\c.gguf", "--lora", "/tmp/peft_dir:-0.25"});
        const std::pair<const char*, float> want[] = {
            {"/tmp/a.gguf", 1.0f}, {"D:\\l\\b.gguf", 0.5f}, {"C:\\l\\c.gguf", 1.0f}, {"/tmp/peft_dir", -0.25f}};
        SEPPIA_TEST_EQ(lo.loras.size(), std::size_t{4});
        for (std::size_t i = 0; i < 4; ++i) {
            SEPPIA_TEST_CHECK(lo.loras[i].path == std::filesystem::path(want[i].first));
            SEPPIA_TEST_NEAR(lo.loras[i].strength, want[i].second, 1e-6f);
        }
        SEPPIA_TEST_THROWS((void)parse({"seppia", "model", "--lora", "/tmp/a.gguf:nan"}), std::invalid_argument);
    }
    {
        SEPPIA_TEST_CHECK(!parse({"seppia", "model", "--drafter", "auto"}).overrides.drafter.has_value());
        SEPPIA_TEST_CHECK(error_of({"seppia", "model", "--drafter", "none", "--suffix-corpus", "/tmp/c.bin"})
                              .find("--suffix-corpus needs a drafter") != std::string::npos);
        const Options df = parse({"seppia", "model", "--drafter", "dflash2", "--suffix-corpus", "/tmp/c.bin"});
        SEPPIA_TEST_CHECK(df.overrides.drafter == draft::Kind::dflash2 &&
                          df.drafter.suffix_corpus_path == std::filesystem::path("/tmp/c.bin"));
    }
    {
        std::string out;
        cli::ArgParser ap("seppia suffix-build", "test");
        ap.option("--out", "PATH", "output", &out, {}, true);
        ap.alias("-o", "--out");
        parse_argv_with(ap, {"seppia", "-o", "/tmp/out.bin"});
        SEPPIA_TEST_CHECK(out == "/tmp/out.bin" && ap.given("--out"));
    }
}

void test_warm_prefix() {
    const text::ChatFormat fmt = test::make_inkling2_chat_format(
        "{%- if tools -%}[tools]{{ tools | tojson }}[/tools]{%- endif -%}"
        "{%- for m in messages -%}[{{ m.role }}]{{ m.content }}[/]{%- endfor -%}");
    using Json = cli::warm::Json;

    const cli::warm::Plan build = cli::warm::preset("opencode");
    const cli::warm::Plan plan = cli::warm::preset("opencode-plan");
    SEPPIA_TEST_EQ(build.tools.size(), std::size_t{12});
    SEPPIA_TEST_EQ(plan.tools.size(), std::size_t{10});
    std::vector<std::string> names;
    for (const Json& t : build.tools) names.push_back(t["function"]["name"].get<std::string>());
    for (const char* want : {"bash", "read", "write", "edit", "glob", "grep", "list", "webfetch",
                             "todowrite", "todoread", "question", "task"}) {
        SEPPIA_TEST_CHECK(std::find(names.begin(), names.end(), want) != names.end());
    }
    SEPPIA_TEST_CHECK(build.messages[0]["content"].get<std::string>().starts_with("You are opencode"));

    const std::vector<int32_t> ids = cli::warm::prefix(fmt, build);
    const std::string warmed = fmt.decode(ids);
    SEPPIA_TEST_CHECK(warmed.starts_with("[tools]") &&
                      warmed.find(std::string(cli::opencode::system_prompt())) != std::string::npos);

    const std::string system = build.messages[0]["content"].get<std::string>();
    for (const Json& msgs : {
             Json::array({Json{{"role", "system"}, {"content", system}}, Json{{"role", "user"}, {"content", "hi"}}}),
             Json::array({Json{{"role", "system"}, {"content", system + "\nHere is some useful information"}},
                          Json{{"role", "user"}, {"content", "fix the bug"}}}),
         }) {
        const auto turn1 = fmt.render(msgs, build.tools, text::ChatOptions{}).ids;
        SEPPIA_TEST_CHECK(ids.size() < turn1.size() && std::equal(ids.begin(), ids.end(), turn1.begin()));
    }
    SEPPIA_TEST_CHECK(cli::warm::digest(ids) == cli::warm::digest(cli::warm::prefix(fmt, build)));
    SEPPIA_TEST_CHECK(cli::warm::digest(ids) != cli::warm::digest(cli::warm::prefix(fmt, plan)));
    SEPPIA_TEST_THROWS((void)cli::warm::prefix(fmt, cli::warm::preset("none")), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::warm::preset("cursor"), std::invalid_argument);

    test::TempDir warm_tmp("seppia_warm_messages");
    const auto file = warm_tmp.child("messages.json");
    test::write_text_file(
        file,
        R"({"messages":[{"role":"system","content":"You are a careful agent."},)"
        R"({"role":"user","content":"read main.cpp"},{"role":"assistant","content":"ok"}],)"
        R"("tools":[{"type":"function","function":{"name":"read","parameters":{}}}]})");
    const std::string custom_text = fmt.decode(cli::warm::prefix(fmt, cli::warm::load(file)));
    SEPPIA_TEST_CHECK(custom_text.find("[assistant]ok[/]") != std::string::npos && custom_text.ends_with("[user]"));
}

void test_vram_budget_and_moe_host() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    for (const std::pair<const char*, std::size_t> tc : {
             std::pair{"auto", std::size_t{0}}, {"off", std::size_t{0}}, {"0", std::size_t{0}},
             {"8gb", 8 * k_gib}, {"12gb", 12 * k_gib}, {"16GiB", 16 * k_gib},
             {"24gb", 24 * k_gib}, {"12288mb", 12288 * k_mib},
         }) {
        SEPPIA_TEST_EQ(parse_vram_budget("--vram-budget", tc.first), tc.second);
    }
    for (const char* bad : {"", "12", "2048gb"}) {
        SEPPIA_TEST_THROWS((void)parse_vram_budget("--vram-budget", bad), std::invalid_argument);
    }

    SEPPIA_TEST_CHECK(!parse_moe_host("--moe-host-mb", "auto").has_value());
    for (const std::pair<const char*, std::size_t> tc : {
             std::pair{"off", std::size_t{0}}, {"0", std::size_t{0}}, {"4096", 4096 * k_mib}, {"6gb", 6 * k_gib}}) {
        SEPPIA_TEST_EQ(parse_moe_host("--moe-host-mb", tc.first).value(), tc.second);
    }
    SEPPIA_TEST_THROWS((void)parse_moe_host("--moe-host-mb", "bogus"), std::invalid_argument);

    for (const std::pair<const char*, std::size_t> tc : {
             std::pair{"0", std::size_t{0}}, {"512", 512 * k_mib}, {"2048", 2048 * k_mib},
             {"1gb", 1 * k_gib}}) {
        SEPPIA_TEST_EQ(parse_vram_reserve("--vram-reserve-mib", tc.first), tc.second);
    }
    for (const char* bad : {"", "-1", "abc", "2048gb"}) {
        SEPPIA_TEST_THROWS((void)parse_vram_reserve("--vram-reserve-mib", bad), std::invalid_argument);
    }

    SEPPIA_TEST_CHECK(parse_peer_gpus("--peer-gpus", "1,2") == (std::vector<int>{1, 2}));
    SEPPIA_TEST_CHECK(parse_peer_gpus("--peer-gpus", " 3 ") == (std::vector<int>{3}));
    for (const char* bad : {"", "1,1", "-1", "0,abc", "1,"}) {
        SEPPIA_TEST_THROWS((void)parse_peer_gpus("--peer-gpus", bad), std::invalid_argument);
    }

    const auto r0 = parse_plan_reclaim("--plan-reclaim-mib", "0:1024");
    SEPPIA_TEST_EQ(r0.first, 0);
    SEPPIA_TEST_EQ(r0.second, 1024 * k_mib);
    const auto r1 = parse_plan_reclaim("--plan-reclaim-mib", "2:2048");
    SEPPIA_TEST_EQ(r1.first, 2);
    SEPPIA_TEST_EQ(r1.second, 2048 * k_mib);
    for (const char* bad : {"", "1024", "-1:512", "0:", ":512", "1:abc", "1:2:3"}) {
        SEPPIA_TEST_THROWS((void)parse_plan_reclaim("--plan-reclaim-mib", bad), std::invalid_argument);
    }

    {
        test::ScopedEnv g1("SEPPIA_VRAM_BUDGET", "12gb");
        test::ScopedEnv g2("SEPPIA_MOE_HOST_MB", "4096");
        test::ScopedEnv g3("SEPPIA_VRAM_RESERVE_MIB", "768");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_EQ(env_opt.vram_budget_bytes, 12 * k_gib);
        SEPPIA_TEST_CHECK(env_opt.moe_host_bytes == 4096 * k_mib);
        SEPPIA_TEST_CHECK(env_opt.vram_reserve_bytes == 768 * k_mib);
    }

    {
        Options bad_peer;
        bad_peer.device_index = 0;
        bad_peer.peer_gpu_ids = {0};
        SEPPIA_TEST_THROWS(validate_options(bad_peer), std::invalid_argument);
        bad_peer.peer_gpu_ids = {1, 1};
        SEPPIA_TEST_THROWS(validate_options(bad_peer), std::invalid_argument);
        bad_peer.peer_gpu_ids = {-1};
        SEPPIA_TEST_THROWS(validate_options(bad_peer), std::invalid_argument);
    }

    {
        cli::EngineFlags flags;
        cli::ArgParser ap("seppia test", "test");
        cli::add_engine_flags(ap, flags);
        SEPPIA_TEST_CHECK(ap.help(false).find("--vram-budget") != std::string::npos &&
                          ap.help(false).find("--gpu-plan") != std::string::npos &&
                          ap.help(false).find("--moe-host-mb") == std::string::npos &&
                          ap.help(true).find("--moe-host-mb") != std::string::npos &&
                          ap.help(true).find("--vram-reserve-mib") != std::string::npos &&
                          ap.help(true).find("--peer-gpus") != std::string::npos &&
                          ap.help(true).find("--plan-reclaim-mib") != std::string::npos);
        parse_argv_with(ap, {"seppia", "model", "--vram-budget", "16gb", "--moe-host-mb", "6144",
                             "--vram-reserve-mib", "512", "--peer-gpus", "1,2",
                             "--plan-reclaim-mib", "0:1024", "--plan-reclaim-mib", "1:512",
                             "--gpu-plan"});
        SEPPIA_TEST_CHECK(flags.gpu_plan);
        const Options parsed = cli::build_engine_options(ap, flags);
        SEPPIA_TEST_EQ(parsed.vram_budget_bytes, 16 * k_gib);
        SEPPIA_TEST_CHECK(parsed.moe_host_bytes == 6144 * k_mib);
        SEPPIA_TEST_CHECK(parsed.vram_reserve_bytes == 512 * k_mib);
        SEPPIA_TEST_CHECK(parsed.peer_gpu_ids == (std::vector<int>{1, 2}));
        SEPPIA_TEST_EQ(parsed.plan_reclaim_bytes.size(), std::size_t{2});
        SEPPIA_TEST_EQ(parsed.plan_reclaim_bytes[0].first, 0);
        SEPPIA_TEST_EQ(parsed.plan_reclaim_bytes[0].second, 1024 * k_mib);
        SEPPIA_TEST_EQ(parsed.plan_reclaim_bytes[1].first, 1);
        SEPPIA_TEST_EQ(parsed.plan_reclaim_bytes[1].second, 512 * k_mib);
    }
}

void test_doctor_build_info() {
    const cli::BuildInfo on = cli::BuildInfo::from(13040, true);
    SEPPIA_TEST_CHECK(on.cuda_toolkit == "13.4" && on.l2_hints && on.l2_hints_reason.empty() && on.l2_status() == "on");
    const auto j_on = on.to_json();
    SEPPIA_TEST_CHECK(j_on["cuda_toolkit"] == "13.4" && j_on["l2_hints"] == true && !j_on.contains("l2_hints_reason"));

    const cli::BuildInfo off = cli::BuildInfo::from(12080, false);
    SEPPIA_TEST_CHECK(off.cuda_toolkit == "12.8" && !off.l2_hints &&
                      off.l2_hints_reason == "built with CUDA 12.8, needs 13.4+" &&
                      off.l2_status() == "off (built with CUDA 12.8, needs 13.4+)");
    const auto j_off = off.to_json();
    SEPPIA_TEST_CHECK(j_off["cuda_toolkit"] == "12.8" && j_off["l2_hints"] == false &&
                      j_off["l2_hints_reason"] == "built with CUDA 12.8, needs 13.4+");

    const cli::BuildInfo dis = cli::BuildInfo::from(13040, false);
    SEPPIA_TEST_CHECK(dis.l2_hints_reason == "disabled at build time (SEPPIA_L2_HINTS=0)" &&
                      dis.to_json()["l2_hints_reason"] == "disabled at build time (SEPPIA_L2_HINTS=0)");
}

void test_doctor_report_and_format() {
    cli::DoctorReport r{};
    r.version = "0.1.0";
    r.build = cli::BuildInfo::from(13040, true);
    r.cuda_ok = true;
    r.device = 0;
    r.gpu_name = "RTX 4090";
    r.cc = 89;
    r.sms = 128;
    r.support_status = "supported";
    r.vram_free_bytes = std::uint64_t{20} << 30;
    r.vram_total_bytes = std::uint64_t{24} << 30;
    r.driver_version = 13040;
    r.runtime_version = 13040;
    r.has_fp8 = true;
    r.has_l2_evict_first = true;
    r.l2_bytes = std::uint64_t{72} << 20;
    r.mem_bw_gbps = 1008;
    r.ram_total_bytes = std::uint64_t{64} << 30;
    r.ram_avail_bytes = std::uint64_t{48} << 30;
    r.caches.push_back({
        .key = "kv_disk", .label = "kv disk", .dir = std::filesystem::path("/tmp/seppia\"cache\\kv"),
        .exists = true, .writable = true, .total_bytes = std::uint64_t{2} << 30,
        .free_bytes = std::uint64_t{100} << 30,
        .files = {{"slot_a.kv", std::uint64_t{1} << 30}, {"slot_b.kv", std::uint64_t{1} << 30}},
    });
    r.history.opencode_dir = std::filesystem::path("/tmp/opencode");
    r.history.has_opencode_db = true;
    r.history.sqlite_ok = true;
    r.history.claude_dir = std::filesystem::path("/tmp/claude");
    r.history.has_claude = false;
    SEPPIA_TEST_CHECK(r.is_healthy());

    {
        cli::DoctorReport no_gpu = r;
        no_gpu.cuda_ok = false;
        no_gpu.gpu_error = "no CUDA device";
        SEPPIA_TEST_CHECK(!no_gpu.is_healthy());
        const auto j = cli::to_json(no_gpu);
        SEPPIA_TEST_CHECK(j["ok"] == false && j["gpu"]["ok"] == false && j["gpu"]["error"] == "no CUDA device");
        SEPPIA_TEST_CHECK(cli::format_doctor_text(no_gpu, false).find("not detected (no CUDA device)") != std::string::npos);
    }
    {
        cli::DoctorReport bad = r;
        bad.model.requested = true;
        bad.model.exists = false;
        bad.model.ok = false;
        bad.model.requested_path = std::filesystem::path("/no/such/model");
        bad.model.error = "not found";
        SEPPIA_TEST_CHECK(!bad.is_healthy());
        const auto j = cli::to_json(bad);
        SEPPIA_TEST_CHECK(j["ok"] == false && j["model"]["ok"] == false && j["model"]["exists"] == false);
        SEPPIA_TEST_CHECK(cli::format_doctor_text(bad, false).find("/no/such/model (not found)") != std::string::npos);
    }
    r.model.requested = true;
    r.model.exists = true;
    r.model.ok = true;
    r.model.is_gguf = false;
    r.model.resolved_path = std::filesystem::path("/models/Inkling-2-Mini");
    r.model.family = "inkling2";
    r.model.has_config = true;
    r.model.has_tokenizer = true;
    r.model.tokenizer = "tokenizer.json";
    r.model.chat_template = "chat_template.jinja";
    r.model.has_mtp = true;
    r.model.mtp = "mtp.safetensors";
    r.model.dflash2_path = std::filesystem::path("/models/Inkling-2-Mini-DFlash2");
    SEPPIA_TEST_CHECK(r.is_healthy());

    const auto reparsed = nlohmann::json::parse(cli::to_json(r).dump());
    SEPPIA_TEST_CHECK(reparsed["ok"] == true && reparsed["version"] == "0.1.0" &&
                      reparsed["build"]["cuda_toolkit"] == "13.4" && reparsed["build"]["l2_hints"] == true &&
                      reparsed["gpu"]["ok"] == true && reparsed["gpu"]["name"] == "RTX 4090" &&
                      reparsed["gpu"]["cc"] == 89 && reparsed["gpu"]["support"] == "supported" &&
                      reparsed["gpu"]["vram_free_mb"] == (std::uint64_t{20} << 10) &&
                      reparsed["gpu"]["vram_total_mb"] == (std::uint64_t{24} << 10) &&
                      reparsed["gpu"]["vram_free_bytes"] == (std::uint64_t{20} << 30) &&
                      reparsed["gpu"]["vram_total_bytes"] == (std::uint64_t{24} << 30) &&
                      reparsed["gpu"]["cuda_driver"] == "13.4" && reparsed["gpu"]["cuda_runtime"] == "13.4" &&
                      reparsed["gpu"]["fp8"] == true && reparsed["gpu"]["pdl"] == false &&
                      reparsed["gpu"]["mem_bw_gbps"] == 1008 &&
                      reparsed["host"]["ram_total_mb"] == (std::uint64_t{64} << 10) &&
                      reparsed["host"]["ram_avail_mb"] == (std::uint64_t{48} << 10) &&
                      reparsed["model"]["ok"] == true && reparsed["model"]["family"] == "inkling2" &&
                      reparsed["caches"]["kv_disk"]["dir"] == "/tmp/seppia\"cache\\kv" &&
                      reparsed["caches"]["kv_disk"]["writable"] == true &&
                      reparsed["caches"]["kv_disk"]["free_bytes"] == (std::uint64_t{100} << 30) &&
                      reparsed["history"]["opencode"]["db"] == true &&
                      reparsed["history"]["claude"]["exists"] == false);

    const std::string plain = cli::format_doctor_text(r, false);
    for (const char* s : {
             "  .:=#  sfumato - seppia doctor  v0.1.0\n",
             "RTX 4090 (sm_89) | 20.0 GB / 24.0 GB free | supported",
             "CUDA 13.4 | l2_hints=on | driver 13.4",
             "48.0 GB / 64.0 GB free RAM",
             "writable | 2 files (2.0 GB) | 100.0 GB free [slot_a.kv, slot_b.kv]",
             "opencode=ok (db) | claude=none",
         }) {
        SEPPIA_TEST_CHECK(plain.find(s) != std::string::npos);
    }
    SEPPIA_TEST_CHECK(plain.find('\x1b') == std::string::npos);

    const std::string colour = cli::format_doctor_text(r, true);
    for (std::string_view s : {std::string_view(cli::palette::sfumato_mark),
                               std::string_view("sfumato \xc2\xb7 seppia doctor"),
                               std::string_view(" \xc2\xb7 "),
                               std::string_view(cli::palette::bone100)}) {
        SEPPIA_TEST_CHECK(colour.find(s) != std::string::npos);
    }
}

void test_perf_state_and_graph_stats() {
    perf::State ps{};
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.spec_graph.format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.mega_graph.format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.wide_suffix.format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.batch_tree.format(), std::string("N/A"));
    SEPPIA_TEST_EQ(ps.l2_hints.format(), std::string("N/A"));

    {
        const std::string na_line = ps.format_summary(perf::Summary{});
        SEPPIA_TEST_CHECK(na_line.find("mega_graph=N/A wide_suffix=N/A batch_tree=N/A") !=
                          std::string::npos);
    }

    ps.l2_hints.hit(true);
    ps.prefill_gemm_pin.hit(true);
    ps.sliding_l2_split.hit(false, "whole chunk", false);
    ps.moe_mma.hit(false, "bf16 dequant MMA", false);
    ps.decode_graph.hit(true);
    ps.spec_graph.hit(false, "disabled by config", false);
    for (int i = 0; i < 3; ++i) ps.record_mega_graph(true);
    ps.record_wide_suffix(false, "short_context", false);
    ps.record_batch_tree(false, "capture_failed", true);
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.spec_graph.format(), std::string("OFF(disabled by config)"));
    SEPPIA_TEST_EQ(ps.mega_graph.format(), std::string("ON(replays=3)"));
    SEPPIA_TEST_EQ(ps.wide_suffix.format(), std::string("OFF(short_context)"));
    SEPPIA_TEST_EQ(ps.batch_tree.format(), std::string("OFF(capture_failed)"));

    ps.decode_graph.record_capture();
    for (int i = 0; i < 12; ++i) ps.decode_graph.record_replay();
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("ON(replays=12)"));
    ps.decode_graph.record_off("capture_error", true);
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("ON(replays=12,partial=capture_error)"));
    ps.note("logprobs_no_spec", "bypassing spec");
    const std::string warns = ps.format_warnings();
    SEPPIA_TEST_CHECK(warns.find("decode_graph=OFF(capture_error)") != std::string::npos &&
                      warns.find("batch_tree=OFF(capture_failed)") != std::string::npos &&
                      warns.find("wide_suffix=OFF") == std::string::npos &&
                      warns.find("logprobs_no_spec(x1: bypassing spec)") != std::string::npos);

    const std::string active_line = ps.format_summary(perf::Summary{});
    SEPPIA_TEST_CHECK(
        active_line.find("mega_graph=ON(replays=3) wide_suffix=OFF(short_context) "
                         "batch_tree=OFF(capture_failed)") != std::string::npos);

    ps.reset_request();
    SEPPIA_TEST_EQ(ps.decode_graph.replays.load(), 0);
    SEPPIA_TEST_EQ(ps.decode_graph.captures.load(), 0);
    SEPPIA_TEST_EQ(ps.mega_graph.replays.load(), 0);
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.spec_graph.format(), std::string("OFF(disabled by config)"));
    SEPPIA_TEST_EQ(ps.mega_graph.format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.wide_suffix.format(), std::string("OFF(short_context)"));
    SEPPIA_TEST_EQ(ps.batch_tree.format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.l2_hints.format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.prefill_gemm_pin.format(), std::string("ON"));
    SEPPIA_TEST_EQ(ps.sliding_l2_split.format(), std::string("OFF(whole chunk)"));
    SEPPIA_TEST_EQ(ps.moe_mma.format(), std::string("OFF(bf16 dequant MMA)"));
    SEPPIA_TEST_CHECK(ps.format_warnings().empty());

    {
        perf::state().reset();
        perf::EnginePerf ep;
        perf::RequestScope sc(&ep);
        perf::state().record_mega_graph(true);
        perf::state().record_mega_graph(true);
        perf::state().record_wide_suffix(false, "disabled", false);
        const std::string scoped_line = perf::format_summary(sc, perf::Summary{});
        SEPPIA_TEST_CHECK(
            scoped_line.find("mega_graph=ON(replays=2) wide_suffix=OFF(disabled) batch_tree=N/A") !=
            std::string::npos);
        perf::state().record_batch_tree(false, "tree_fallback", true);
        SEPPIA_TEST_CHECK(perf::format_warnings(sc).find("batch_tree=OFF(tree_fallback)") !=
                          std::string::npos);
        perf::state().reset();
    }

    const std::string long_reason(640, 'x');
    ps.sliding_l2_split.reset();
    ps.sliding_l2_split.hit(false, long_reason, false);
    perf::Summary sum{};
    sum.kv_format = "k8v4"; sum.reuse_mode = "extend"; sum.prompt_tokens = 128; sum.reused_tokens = 64;
    sum.generated_tokens = 32; sum.prefill_s = 0.05; sum.decode_s = 0.25; sum.ttft_s = 0.05;
    sum.vram_used_bytes = std::size_t{12} << 30; sum.vram_total_bytes = std::size_t{24} << 30;
    const std::string line = ps.format_summary(sum);
    SEPPIA_TEST_CHECK(line.size() > 700 && line.find(long_reason) != std::string::npos &&
                      line.find("vram=12.00/24.00GiB") != std::string::npos);

    log::clear_recent();
    log::set_console_echo(false);
    perf::set_console_echo(false);
    ps.note("hud_warn_probe", "pageable_stage");
    ps.emit(sum);
    perf::set_console_echo(true);
    log::set_console_echo(true);
    const auto entries = log::recent(16);
    SEPPIA_TEST_CHECK(std::any_of(entries.begin(), entries.end(), [](const log::Entry& e) {
        return e.level == "warn" && e.message.find("[seppia:perf:warn]") != std::string::npos &&
               e.message.find("hud_warn_probe") != std::string::npos;
    }));

    ps.reset();
    std::vector<std::thread> workers;
    std::exception_ptr thread_err;
    std::mutex err_mu;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t] {
            try {
                for (int i = 0; i < 200; ++i) {
                    ps.decode_graph.record_replay();
                    ps.l2_hints.hit(true);
                    if ((i & 31) == 0) ps.note(t % 2 == 0 ? "tag_a" : "tag_b", "reason");
                    (void)ps.decode_graph.format();
                    (void)ps.format_warnings();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!thread_err) thread_err = std::current_exception();
            }
        });
    }
    for (std::thread& w : workers) w.join();
    if (thread_err) std::rethrow_exception(thread_err);
    SEPPIA_TEST_EQ(ps.decode_graph.replays.load(), 800);
    SEPPIA_TEST_EQ(ps.decode_graph.format(), std::string("ON(replays=800)"));
}

void test_cli_flag_fixes_and_subcommands() {
    const gpu::Facts f4090 = make_4090_facts();
    const gpu::Facts f3090 = make_3090_facts();

    {
        test::TempDir tmp("seppia_test_vision_dir");
        const std::string dir_str = tmp.path().string();
        test::ScopedEnv e_vis_off("SEPPIA_VISION", "off");
        const Options vp = parse_engine_args({"seppia", "model", "--vision-path", dir_str.c_str()});
        SEPPIA_TEST_CHECK(vp.vision_path == tmp.path() &&
                          vp.overrides.vision_mode == gpu::VisionMode::resident &&
                          resolve_options(vp, f4090).profile.vision_mode == gpu::VisionMode::resident &&
                          resolve_options(vp, f3090).profile.vision_mode == gpu::VisionMode::resident);
        const Options vp_gguf = parse_engine_args({"seppia", "model", "--vision=/m/mmproj.gguf"});
        SEPPIA_TEST_CHECK(vp_gguf.vision_path == std::filesystem::path("/m/mmproj.gguf") &&
                          vp_gguf.overrides.vision_mode == gpu::VisionMode::resident &&
                          resolve_options(vp_gguf, f4090).profile.vision_mode == gpu::VisionMode::resident);
    }
    {
        test::ScopedEnv e_draft("SEPPIA_DRAFTER", "dspark");
        SEPPIA_TEST_CHECK(!parse_engine_args({"seppia", "model", "--drafter", "auto"}).overrides.drafter.has_value());
    }
    {
        test::ScopedEnv e1("SEPPIA_DRAFTER", "auto"), e2("SEPPIA_VISION", "auto"), e3("SEPPIA_EMBED_HOST", "auto"),
            e4("SEPPIA_DRAFT_TOKENS", "5"), e5("SEPPIA_KV_DISK_DIR", "auto");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_CHECK(!env_opt.overrides.drafter.has_value() &&
                          !env_opt.overrides.vision_mode.has_value() &&
                          !env_opt.overrides.is_embed_host.has_value() && env_opt.drafter.max_tokens_explicit &&
                          env_opt.drafter.max_tokens == 5 && env_opt.tier.disk_dir.has_value() &&
                          env_opt.tier.disk_dir->filename().string() == "kv" &&
                          cli::default_kv_disk_dir().filename().string() == "kv");
    }
    {
        test::ScopedEnv e_kvd("SEPPIA_KV_DISK_DIR", "off");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_CHECK(!env_opt.tier.disk_dir.has_value() && !env_opt.tier.disk_budget_bytes.has_value() &&
                          cli::default_kv_disk_dir().filename().string() == "kv");
    }
    {
        SEPPIA_TEST_THROWS(
            (void)parse_engine_args({"seppia", "model", "--profile", "none", "--suffix-corpus", "/tmp/c.bin"}),
            std::invalid_argument);
        Options prog;
        prog.preset = gpu::Preset::none;
        prog.drafter.suffix_corpus_path = "/tmp/c.bin";
        SEPPIA_TEST_THROWS((void)resolve_options(prog, f4090), std::invalid_argument);
        const Options ok = parse_engine_args(
            {"seppia", "model", "--profile", "none", "--drafter", "suffix", "--suffix-corpus", "/tmp/c.bin"});
        SEPPIA_TEST_CHECK(resolve_options(ok, f4090).profile.drafter == draft::Kind::suffix);
    }
    {
        test::ScopedEnv e_q6("SEPPIA_LM_HEAD_Q6", "");
        const Options def = parse_engine_args({"seppia", "model"});
        SEPPIA_TEST_CHECK(!def.lm_head_q6);
        SEPPIA_TEST_CHECK(!build_plan_request(resolve_options(def, f4090), false).lm_head_q6);

        const Options on = parse_engine_args({"seppia", "model", "--lm-head-q6"});
        SEPPIA_TEST_CHECK(on.lm_head_q6);
        const ResolvedOptions on_res = resolve_options(on, f4090);
        SEPPIA_TEST_CHECK(on_res.weight_policy.head == weights::DenseFormat::q6_k);
        SEPPIA_TEST_CHECK(build_plan_request(on_res, false).lm_head_q6);

        const Options off = parse_engine_args({"seppia", "model", "--lm-head-q6", "--no-lm-head-q6"});
        SEPPIA_TEST_CHECK(!off.lm_head_q6);
        SEPPIA_TEST_CHECK(!build_plan_request(resolve_options(off, f4090), false).lm_head_q6);

        const Options override_bf16 =
            parse_engine_args({"seppia", "model", "--lm-head-q6", "--layer-policy", "head:bf16"});
        const ResolvedOptions ov_res = resolve_options(override_bf16, f4090);
        SEPPIA_TEST_CHECK(ov_res.weight_policy.head == weights::DenseFormat::bf16);
        SEPPIA_TEST_CHECK(!build_plan_request(ov_res, false).lm_head_q6);
    }
    {
        test::ScopedEnv e_kvd("SEPPIA_KV_DISK_DIR", "");
        SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--kv-disk-budget", "4gb"}), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--kv-disk", "off", "--kv-disk-budget", "4gb"}),
                           std::invalid_argument);
    }
    {
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags ef{};
        cli::add_engine_flags(ap, ef);
        const std::string h = ap.help();
        SEPPIA_TEST_CHECK(h.find("--no-vision") != std::string::npos &&
                          h.find("--no-kv-grow") != std::string::npos &&
                          h.find("--mmproj") == std::string::npos &&
                          h.find("dense={auto,native,bf16,fp8,mxfp8,int8,int4}") != std::string::npos &&
                          h.find("q4_0") == std::string::npos);

        cli::ArgParser ap_sb("seppia suffix-build", "test");
        std::string out;
        bool no_tools = false;
        ap_sb.option("--out", "PATH", "output", &out, {}, true);
        ap_sb.alias("-o", "--out");
        ap_sb.flag("--include-tools", "include", nullptr);
        ap_sb.flag("--no-tools", "drop", &no_tools);
        ap_sb.exclusive({"--include-tools", "--no-tools"});
        SEPPIA_TEST_CHECK(ap_sb.help().find("-o, --out PATH") != std::string::npos);
        parse_argv_with(ap_sb, {"seppia", "-o", "/tmp/x.bin", "--include-tools"});
        SEPPIA_TEST_CHECK(ap_sb.given("--include-tools") && !no_tools);
    }

    auto parse_serve = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia serve", "test");
        cli::ServeFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        cli::check_flags(ap, f, 4096);
        return f;
    };
    (void)parse_serve({"seppia", "model", "--cors-origin", "https://example.com", "--max-model-len", "0"});
    {
        cli::ArgParser ap("seppia serve", "test");
        cli::ServeFlags f{};
        cli::add_flags(ap, f);
        f.cors_origin = std::string("https://a") + '\0' + "b";
        SEPPIA_TEST_THROWS(cli::check_flags(ap, f, 4096), std::invalid_argument);
    }
    const std::string def_note{text::k_default_thinking_close_note};
    const std::string def_loop_note{text::k_default_thinking_loop_note};
    struct ServeGuardCase {
        std::vector<const char*> args;
        int expect_reserve;
        int expect_guard;
        std::string expect_note;
        std::string expect_loop_note;
    };
    for (const ServeGuardCase& tc : {
             ServeGuardCase{{"seppia", "model"}, 512, 32, def_note, def_loop_note},
             {{"seppia", "--thinking-loop-guard", "model"}, 512, 32, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-answer-reserve", "512", "--thinking-loop-guard", "on"},
              512, 32, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-answer-reserve", "0", "--thinking-loop-guard", "off"},
              0, 0, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-loop-guard", "0"}, 512, 0, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-loop-guard", "8"}, 512, 8, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-loop-guard=64"}, 512, 64, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-loop-guard", "128"}, 512, 128, def_note, def_loop_note},
             {{"seppia", "model", "--thinking-close-note", "Stop now."},
              512, 32, "Stop now.", def_loop_note},
             {{"seppia", "model", "--thinking-close-note="}, 512, 32, "", def_loop_note},
             {{"seppia", "model", "--thinking-close-note", ""}, 512, 32, "", def_loop_note},
             {{"seppia", "model", "--thinking-loop-note", "Loop stop."},
              512, 32, def_note, "Loop stop."},
             {{"seppia", "model", "--thinking-loop-note="}, 512, 32, def_note, ""},
             {{"seppia", "model", "--thinking-loop-note", ""}, 512, 32, def_note, ""},
         }) {
        const cli::ServeFlags f = parse_serve(tc.args);
        SEPPIA_TEST_EQ(f.engine.model, std::string("model"));
        SEPPIA_TEST_EQ(f.thinking_answer_reserve_tokens, tc.expect_reserve);
        SEPPIA_TEST_EQ(cli::parse_thinking_loop_guard(f.thinking_loop_guard_opt), tc.expect_guard);
        SEPPIA_TEST_EQ(f.thinking_close_note, tc.expect_note);
        SEPPIA_TEST_EQ(f.thinking_loop_note, tc.expect_loop_note);
    }
    for (const auto& tc : {
             std::pair<std::vector<const char*>, std::pair<std::string, int>>{
                 {"seppia", "model"}, {"", 0}},
             {{"seppia", "model", "--default-effort", "low", "--thinking-max-tokens", "1536"},
              {"low", 1536}},
             {{"seppia", "model", "--default-effort", "none", "--thinking-max-tokens", "0"},
              {"none", 0}},
             {{"seppia", "model", "--default-effort", "off"}, {"off", 0}},
             {{"seppia", "model", "--default-effort", "medium"}, {"medium", 0}},
             {{"seppia", "model", "--default-effort", "high"}, {"high", 0}},
             {{"seppia", "model", "--default-effort", "xhigh"}, {"xhigh", 0}},
             {{"seppia", "model", "--default-effort", "max"}, {"max", 0}},
         }) {
        const cli::ServeFlags f = parse_serve(tc.first);
        SEPPIA_TEST_EQ(f.default_effort, tc.second.first);
        SEPPIA_TEST_EQ(f.thinking_max_tokens, tc.second.second);
    }
    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--cors-origin", "*\r\nX-Injected: 1"},
             {"seppia", "model", "--cors-origin", "https://a\nb"},
             {"seppia", "model", "--max-model-len", "-1"},
             {"seppia", "model", "--default-effort", ""},
             {"seppia", "model", "--default-effort", "bogus"},
             {"seppia", "model", "--default-effort", "0.5"},
             {"seppia", "model", "--thinking-max-tokens", "-1"},
             {"seppia", "model", "--thinking-max-tokens", "bogus"},
             {"seppia", "model", "--thinking-answer-reserve", "-1"},
             {"seppia", "model", "--thinking-answer-reserve", "bogus"},
             {"seppia", "model", "--thinking-loop-guard", "-1"},
             {"seppia", "model", "--thinking-loop-guard", "7"},
             {"seppia", "model", "--thinking-loop-guard", "129"},
             {"seppia", "model", "--thinking-loop-guard=7"},
             {"seppia", "model", "--thinking-loop-guard=129"},
             {"seppia", "model", "--thinking-loop-guard=bogus"},
             {"seppia", "model", "--thinking-loop-guard", "bogus"},
             {"seppia", "model", "--thinking-close-note"},
             {"seppia", "model", "--thinking-loop-note"},
         }) {
        SEPPIA_TEST_THROWS((void)parse_serve(bad), std::invalid_argument);
    }

    auto run_bench = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia bench", "test");
        cli::BenchFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        cli::check_flags(f);
    };
    run_bench({"seppia", "model", "--tokens", "64", "--runs", "1", "--repeat-long", "1", "--limit", "0", "--temperature", "0.7"});
    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--tokens", "0"}, {"seppia", "model", "--runs", "0"},
             {"seppia", "model", "--repeat-long", "0"}, {"seppia", "model", "--limit", "-1"},
             {"seppia", "model", "--temperature", "-0.1"}, {"seppia", "model", "--temperature", "2.5"},
         }) {
        SEPPIA_TEST_THROWS(run_bench(bad), std::invalid_argument);
    }

    auto run_validate = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia validate", "test");
        cli::ValidateFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        cli::check_flags(ap, f);
    };
    run_validate({"seppia", "model", "--decode-steps", "0", "--max-gap-rate", "0.5", "--min-top1", "0.95"});
    for (const auto& conflict : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--record-logits", "a", "--compare-logits", "b"},
             {"seppia", "model", "--generate", "--path", "16"},
             {"seppia", "model", "--gen-tokens", "8", "--verify-path", "f.json"},
         }) {
        SEPPIA_TEST_THROWS(run_validate(conflict), cli::ArgError);
    }
    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"seppia", "model", "--decode-steps", "-1"}, {"seppia", "model", "--gen-tokens", "0"},
             {"seppia", "model", "--path", "0"}, {"seppia", "model", "--temperature", "2.5"},
             {"seppia", "model", "--tie-margin", "-0.1"}, {"seppia", "model", "--max-gap-rate", "-0.5"},
             {"seppia", "model", "--max-gap-rate", "nan"}, {"seppia", "model", "--max-kl", "-0.1"},
             {"seppia", "model", "--max-mean-kl", "-0.1"}, {"seppia", "model", "--min-top1", "1.1"},
         }) {
        SEPPIA_TEST_THROWS(run_validate(bad), std::invalid_argument);
    }

    auto run_doctor = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia doctor", "test");
        cli::DoctorFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        cli::check_flags(f);
    };
    run_doctor({"seppia", "--device", "0"});
    SEPPIA_TEST_THROWS(run_doctor({"seppia", "--device", "-1"}), std::invalid_argument);

    auto run_warmup = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia warmup", "test");
        cli::WarmupFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        const Options opt = cli::build_engine_options(ap, f.engine, true);
        cli::check_flags(ap, f, opt);
        return opt;
    };
    {
        cli::ArgParser ap("seppia warmup", "test");
        cli::WarmupFlags f{};
        cli::add_flags(ap, f);
        SEPPIA_TEST_CHECK(ap.help().find("opencode-build") != std::string::npos);
    }
    {
        test::ScopedEnv e_model("SEPPIA_MODEL", "/tmp/env-model");
        SEPPIA_TEST_EQ(run_warmup({"seppia", "--dry-run"}).model_path.string(), std::string("/tmp/env-model"));
    }
    {
        test::ScopedEnv e_kvd("SEPPIA_KV_DISK_DIR", "");
        const Options opt = run_warmup({"seppia", "model", "--kv-disk-budget", "32gb"});
        SEPPIA_TEST_CHECK(opt.tier.disk_dir.has_value() && opt.tier.disk_dir->filename().string() == "kv" &&
                          opt.tier.disk_budget_bytes == (std::size_t{32} << 30));
    }
    SEPPIA_TEST_THROWS((void)run_warmup({"seppia", "model", "--preset", "opencode", "--messages", "req.json"}), cli::ArgError);
    SEPPIA_TEST_THROWS((void)run_warmup({"seppia", "model", "--kv-disk", "off"}), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)run_warmup({"seppia", "model", "--kv-disk", "off", "--kv-disk-budget", "32gb"}),
                       std::invalid_argument);
}

void test_control_vector_cli_and_env() {
    struct CvCase { const char* raw; const char* path; float scale; };
    for (const CvCase& tc : {
             CvCase{"/tmp/v.gguf", "/tmp/v.gguf", 1.0f},
             {"/tmp/v.gguf:-1.5", "/tmp/v.gguf", -1.5f},
             {R"(C:\models\v.gguf)", R"(C:\models\v.gguf)", 1.0f},
             {R"(C:\models\v.gguf:0.75)", R"(C:\models\v.gguf)", 0.75f},
             {R"(C:\models\v.gguf:-2.25)", R"(C:\models\v.gguf)", -2.25f},
             {"/tmp/dir:v1/vec.gguf", "/tmp/dir:v1/vec.gguf", 1.0f},
             {"/tmp/dir:v1/vec.gguf:0.5", "/tmp/dir:v1/vec.gguf", 0.5f},
         }) {
        const auto item = parse_control_vector_item("--control-vector", tc.raw);
        SEPPIA_TEST_EQ(item.path.string(), std::string(tc.path));
        SEPPIA_TEST_NEAR(item.scale, tc.scale, 1e-6f);
    }
    for (const char* bad : {"/tmp/v.gguf:abc", ":1.0", ""}) {
        SEPPIA_TEST_THROWS(parse_control_vector_item("--control-vector", bad), std::invalid_argument);
    }
    SEPPIA_TEST_THROWS(parse_control_vector_item("--control-vector-scaled", "/tmp/v.gguf", true), std::invalid_argument);

    for (const std::tuple<const char*, int, int> tc : {std::tuple{"5:30", 5, 30}, {"-1:-1", -1, -1}}) {
        const auto [s, e] = parse_control_layer_range("--control-vector-layer-range", std::get<0>(tc));
        SEPPIA_TEST_EQ(s, std::get<1>(tc));
        SEPPIA_TEST_EQ(e, std::get<2>(tc));
    }
    for (const char* bad : {"20:10", "10", "1:2:3"}) {
        SEPPIA_TEST_THROWS(parse_control_layer_range("--control-vector-layer-range", bad), std::invalid_argument);
    }
    {
        test::ScopedEnv e_cv("SEPPIA_CONTROL_VECTOR", R"(C:\a.gguf:0.5,/tmp/b.gguf:-1.0)");
        test::ScopedEnv e_lr("SEPPIA_CONTROL_VECTOR_LAYER_RANGE", "10:25");
        const Options opt = options_from_env();
        SEPPIA_TEST_EQ(opt.edit.control_vectors.size(), std::size_t{2});
        SEPPIA_TEST_EQ(opt.edit.control_vectors[0].path.string(), std::string(R"(C:\a.gguf)"));
        SEPPIA_TEST_NEAR(opt.edit.control_vectors[0].scale, 0.5f, 1e-6f);
        SEPPIA_TEST_EQ(opt.edit.control_vectors[1].path.string(), std::string("/tmp/b.gguf"));
        SEPPIA_TEST_NEAR(opt.edit.control_vectors[1].scale, -1.0f, 1e-6f);
        SEPPIA_TEST_EQ(opt.edit.control_layer_start, 10);
        SEPPIA_TEST_EQ(opt.edit.control_layer_end, 25);
    }
    {
        cli::ArgParser ap("seppia serve", "test");
        cli::ServeFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, {"seppia", "/tmp/qwen4.gguf", "--control-vector", "/tmp/a.gguf:1.5,/tmp/b.gguf",
                             "--control-vector-scaled", R"(C:\vecs\c.gguf:-0.75)", "--control-vector-layer-range", "8:32"});
        const Options opt = cli::build_engine_options(ap, f.engine);
        const std::pair<const char*, float> want[] = {
            {"/tmp/a.gguf", 1.5f}, {"/tmp/b.gguf", 1.0f}, {R"(C:\vecs\c.gguf)", -0.75f}};
        SEPPIA_TEST_EQ(opt.edit.control_vectors.size(), std::size_t{3});
        for (std::size_t i = 0; i < 3; ++i) {
            SEPPIA_TEST_EQ(opt.edit.control_vectors[i].path.string(), std::string(want[i].first));
            SEPPIA_TEST_NEAR(opt.edit.control_vectors[i].scale, want[i].second, 1e-6f);
        }
        SEPPIA_TEST_EQ(opt.edit.control_layer_start, 8);
        SEPPIA_TEST_EQ(opt.edit.control_layer_end, 32);
    }
}

void test_ple_io_and_cache_cli_and_env() {
    for (const std::pair<const char*, PleIoPreference> tc : {
             std::pair{"auto", PleIoPreference::auto_pick}, {"DIRECT", PleIoPreference::direct},
             {"mmap", PleIoPreference::mmap}, {"ram", PleIoPreference::ram}}) {
        SEPPIA_TEST_CHECK(parse_ple_io("--ple-io", tc.first) == tc.second);
    }
    for (const char* bad : {"bogus", ""}) {
        SEPPIA_TEST_THROWS(parse_ple_io("--ple-io", bad), std::invalid_argument);
    }
    SEPPIA_TEST_CHECK(!parse_ple_cache("--ple-cache", "auto").has_value());
    for (const std::pair<const char*, std::size_t> tc : {
             std::pair{"off", std::size_t{0}}, {"none", std::size_t{0}}, {"0", std::size_t{0}},
             {"512", std::size_t{512} << 20}, {"512mb", std::size_t{512} << 20},
             {"1gb", std::size_t{1} << 30}, {"2gb", std::size_t{2} << 30}}) {
        SEPPIA_TEST_EQ(parse_ple_cache("--ple-cache", tc.first).value(), tc.second);
    }
    for (const char* bad : {"bogus", ""}) {
        SEPPIA_TEST_THROWS(parse_ple_cache("--ple-cache", bad), std::invalid_argument);
    }
    {
        test::ScopedEnv e_io("SEPPIA_PLE_IO", "direct"), e_cache("SEPPIA_PLE_CACHE", "1gb");
        const Options env_opt = options_from_env();
        SEPPIA_TEST_CHECK(env_opt.ple_io == PleIoPreference::direct && env_opt.ple_cache_bytes == (std::size_t{1} << 30));
        const Options cli_opt = parse_engine_args({"seppia", "model"});
        SEPPIA_TEST_CHECK(cli_opt.ple_io == PleIoPreference::direct && cli_opt.ple_cache_bytes == (std::size_t{1} << 30));
        const Options cli_ov = parse_engine_args({"seppia", "model", "--ple-io", "mmap", "--ple-cache", "off"});
        SEPPIA_TEST_CHECK(cli_ov.ple_io == PleIoPreference::mmap && cli_ov.ple_cache_bytes == std::size_t{0});
    }
    {
        test::ScopedEnv e_io("SEPPIA_PLE_IO", "ram"), e_cache("SEPPIA_PLE_CACHE", "0");
        const Options cli_auto = parse_engine_args({"seppia", "model", "--ple-io", "direct", "--ple-cache", "auto"});
        SEPPIA_TEST_CHECK(cli_auto.ple_io == PleIoPreference::direct && !cli_auto.ple_cache_bytes.has_value());
    }
    SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--ple-io", "invalid"}), cli::ArgError);
    SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--ple-cache", "invalid"}), std::invalid_argument);
}

void test_extra_weights_and_verify_pack_cli() {
    test::TempDir tmp("seppia_extra_opts");
    const auto e1 = tmp.child("extra1.gguf");
    const auto e2 = tmp.child("extra2.safetensors");
    test::write_text_file(e1, "stub1");
    test::write_text_file(e2, "stub2");

    const Options def = parse_engine_args({"seppia", "model"});
    SEPPIA_TEST_CHECK(def.extra_weights.empty());
    SEPPIA_TEST_CHECK(!def.verify_pack);

    const std::string s1 = os::path_utf8(e1);
    const std::string s2 = os::path_utf8(e2);
    const Options parsed = parse_engine_args(
        {"seppia", "model", "--extra-weights", s1.c_str(), "--extra-weights", s2.c_str(),
         "--verify-pack"});
    SEPPIA_TEST_EQ(parsed.extra_weights.size(), std::size_t{2});
    SEPPIA_TEST_EQ(parsed.extra_weights[0], e1);
    SEPPIA_TEST_EQ(parsed.extra_weights[1], e2);
    SEPPIA_TEST_CHECK(parsed.verify_pack);

    const std::string missing = os::path_utf8(tmp.child("does_not_exist.gguf"));
    SEPPIA_TEST_THROWS(
        (void)parse_engine_args({"seppia", "model", "--extra-weights", missing.c_str()}),
        std::invalid_argument);
}

void test_serve_cli_flags_and_listen_parse() {
    const auto [h1, p1] = cli::parse_listen_addr("127.0.0.1:8003");
    SEPPIA_TEST_EQ(h1, std::string("127.0.0.1"));
    SEPPIA_TEST_EQ(p1, 8003);

    const auto [h2, p2] = cli::parse_listen_addr("[::1]:9000");
    SEPPIA_TEST_EQ(h2, std::string("::1"));
    SEPPIA_TEST_EQ(p2, 9000);

    SEPPIA_TEST_THROWS((void)cli::parse_listen_addr("bad-no-port"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_listen_addr("127.0.0.1:99999"), std::invalid_argument);

    cli::ServeFlags sf;
    cli::ArgParser ap("seppia serve", "test serve");
    cli::add_flags(ap, sf);
    parse_argv_with(ap, {"seppia", "model-a", "--listen", "0.0.0.0:8080", "--admin-port", "9090",
                         "--max-loaded-models", "2", "--model-cache", "4gb", "--queue-timeout-s",
                         "15", "--drain-timeout-s", "10", "--max-connections", "1024", "--zdr"});
    SEPPIA_TEST_EQ(sf.listen, std::string("0.0.0.0:8080"));
    SEPPIA_TEST_EQ(sf.admin_port, 9090);
    SEPPIA_TEST_EQ(sf.max_loaded_models, 2);
    SEPPIA_TEST_EQ(sf.model_cache, std::string("4gb"));
    SEPPIA_TEST_EQ(sf.queue_timeout_s, 15.0);
    SEPPIA_TEST_EQ(sf.drain_timeout_s, 10.0);
    SEPPIA_TEST_EQ(sf.max_connections, 1024);
    SEPPIA_TEST_CHECK(sf.zdr);

    {
        cli::ServeFlags sf2;
        cli::ArgParser ap2("seppia serve", "test r9 flags");
        cli::add_flags(ap2, sf2);
        parse_argv_with(ap2, {"seppia", "model-a", "--admin-api-key", "adm-secret",
                              "--stats-history", "512", "--log-format", "json", "--lang", "ja",
                              "--rpm-limit", "120", "--tpm-limit", "50000",
                              "--unsafe-admin-no-auth"});
        cli::check_flags(ap2, sf2, 4096);
        SEPPIA_TEST_EQ(sf2.admin_api_key, std::string("adm-secret"));
        SEPPIA_TEST_EQ(sf2.stats_history, 512);
        SEPPIA_TEST_EQ(sf2.log_format, std::string("json"));
        SEPPIA_TEST_EQ(sf2.lang, std::string("ja"));
        SEPPIA_TEST_EQ(sf2.rpm_limit, 120);
        SEPPIA_TEST_EQ(sf2.tpm_limit, 50000);
        SEPPIA_TEST_CHECK(sf2.unsafe_admin_no_auth);
    }
    {
        cli::ServeFlags bad;
        cli::ArgParser apb("seppia serve", "bad lang");
        cli::add_flags(apb, bad);
        parse_argv_with(apb, {"seppia", "model-a", "--lang", "xx-INVALID"});
        SEPPIA_TEST_THROWS(cli::check_flags(apb, bad, 4096), std::invalid_argument);
    }
    {
        cli::ServeFlags bad;
        cli::ArgParser apb("seppia serve", "bad history");
        cli::add_flags(apb, bad);
        parse_argv_with(apb, {"seppia", "model-a", "--stats-history", "9999"});
        SEPPIA_TEST_THROWS(cli::check_flags(apb, bad, 4096), std::invalid_argument);
    }
    SEPPIA_TEST_CHECK(serve::is_loopback_host("127.0.0.1"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("127.255.255.254"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("localhost"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("::1"));
    SEPPIA_TEST_CHECK(serve::is_loopback_host("[::1]"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host("127.999.0.1"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host("127..1"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host("127.0.0.1.2"));
    SEPPIA_TEST_CHECK(!serve::is_loopback_host("0.0.0.0"));
}

void test_r3_batching_cli_flags() {
    const Options o1 = parse_engine_args({"seppia", "model", "--max-batch", "16",
                                          "--cache-isolation", "tenant", "--itl-target-ms", "45",
                                          "--no-multi-slot-spec"});
    SEPPIA_TEST_EQ(o1.max_batch_slots, 16);
    SEPPIA_TEST_CHECK(o1.cache_isolation == tier::CacheIsolation::tenant);
    SEPPIA_TEST_EQ(o1.itl_target_ms, 45);
    SEPPIA_TEST_CHECK(!o1.use_multi_slot_spec);

    SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--cache-isolation", "invalid"}),
                       std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_engine_args({"seppia", "model", "--max-batch", "0"}),
                       std::invalid_argument);
}

void test_tela_cli_ux_and_safety() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    auto err_engine = [](const std::vector<const char*>& args) -> std::string {
        try {
            (void)parse_engine_args(args);
        } catch (const std::exception& e) {
            return e.what();
        }
        return {};
    };
    auto parse_serve = [](const std::vector<const char*>& args) {
        cli::ArgParser ap("seppia serve", "test");
        cli::ServeFlags f{};
        cli::add_flags(ap, f);
        parse_argv_with(ap, args);
        cli::check_flags(ap, f, 4096);
        return f;
    };

    {
        const Options q1 = parse_engine_args(
            {"seppia", "model", "--quant", "drafter=int4,exl3-dense=q8_0"});
        SEPPIA_TEST_CHECK(q1.overrides.draft == weights::DenseFormat::int4 &&
                          q1.overrides.exl3_dense == weights::Exl3DenseMode::q8_0);
        const Options q2 = parse_engine_args(
            {"seppia", "model", "--quant", "draft=bf16,exl3_dense=native"});
        SEPPIA_TEST_CHECK(q2.overrides.draft == weights::DenseFormat::bf16 &&
                          q2.overrides.exl3_dense == weights::Exl3DenseMode::native);
        const std::string bad_dq = err_engine({"seppia", "model", "--quant", "drafter=fp8"});
        SEPPIA_TEST_CHECK(bad_dq.find("--quant") != std::string::npos &&
                          bad_dq.find("overrides.draft") == std::string::npos);

        test::ScopedEnv e_q("SEPPIA_QUANT", "dense=int8,kv=k8v4,drafter=int4,exl3-dense=q8_0");
        const Options eq = options_from_env();
        SEPPIA_TEST_CHECK(eq.overrides.dense == weights::DenseFormat::int8 &&
                          eq.overrides.kv == kv::Format::k8v4 &&
                          eq.overrides.draft == weights::DenseFormat::int4 &&
                          eq.overrides.exl3_dense == weights::Exl3DenseMode::q8_0);

        const Options u_norm =
            parse_engine_args({"seppia", "model", "--vram_budget", "16gb", "--max_batch", "8",
                               "--drafter-tokens", "5", "--drafter-min-confidence", "0.5"});
        SEPPIA_TEST_EQ(u_norm.vram_budget_bytes, 16 * k_gib);
        SEPPIA_TEST_EQ(u_norm.max_batch_slots, 8);
        SEPPIA_TEST_EQ(u_norm.drafter.max_tokens, 5);
        SEPPIA_TEST_NEAR(u_norm.drafter.min_confidence, 0.5f, 1e-6f);
    }

    {
        for (const auto& bad : std::vector<std::vector<const char*>>{
                 {"seppia", "model", "--kv-host-budget", "4096"},
                 {"seppia", "model", "--kv-disk", "/tmp/kv", "--kv-disk-budget", "4096"},
                 {"seppia", "model", "--vram-reserve", "512"},
                 {"seppia", "model", "--moe-host-budget", "4096"},
                 {"seppia", "model", "--plan-reclaim", "0:1024"},
                 {"seppia", "model", "--vram-reserve", "512M", "--vram-reserve-mib", "512"},
                 {"seppia", "model", "--moe-host-budget", "4G", "--moe-host-mb", "4096"},
                 {"seppia", "model", "--plan-reclaim", "0:1G", "--plan-reclaim-mib", "0:1024"},
             }) {
            SEPPIA_TEST_THROWS((void)parse_engine_args(bad), std::exception);
        }
        {
            test::ScopedEnv e_bad_hb("SEPPIA_KV_HOST_BUDGET", "4096");
            SEPPIA_TEST_THROWS((void)options_from_env(), std::invalid_argument);
        }
        {
            test::ScopedEnv e_bad_db("SEPPIA_KV_DISK_BUDGET", "4096");
            SEPPIA_TEST_THROWS((void)options_from_env(), std::invalid_argument);
        }
        SEPPIA_TEST_THROWS((void)parse_serve({"seppia", "model", "--model-cache", "4096"}),
                           std::invalid_argument);
        const cli::ServeFlags mc_ok = parse_serve({"seppia", "model", "--model-cache", "4G"});
        SEPPIA_TEST_EQ(cli::parse_model_cache_bytes(mc_ok.model_cache), 4 * k_gib);
        SEPPIA_TEST_EQ(cli::parse_model_cache_bytes("off"), std::size_t{0});

        const Options ok_b = parse_engine_args(
            {"seppia", "model", "--kv-host-budget", "4G", "--kv-disk", "/tmp/kv",
             "--kv-disk-budget", "16G", "--vram-reserve", "512M", "--moe-host-budget", "6G",
             "--plan-reclaim", "0:2G"});
        SEPPIA_TEST_EQ(ok_b.tier.host_budget_bytes, 4 * k_gib);
        SEPPIA_TEST_EQ(ok_b.tier.disk_budget_bytes.value_or(0), 16 * k_gib);
        SEPPIA_TEST_EQ(ok_b.vram_reserve_bytes.value_or(0), 512 * k_mib);
        SEPPIA_TEST_EQ(ok_b.moe_host_bytes.value_or(0), 6 * k_gib);
        SEPPIA_TEST_EQ(ok_b.plan_reclaim_bytes.size(), std::size_t{1});
        SEPPIA_TEST_EQ(ok_b.plan_reclaim_bytes[0].second, 2 * k_gib);
    }

    {
        const Options vg = parse_engine_args({"seppia", "--vision", "/path/to/model.gguf"});
        SEPPIA_TEST_CHECK(vg.overrides.vision_mode == gpu::VisionMode::resident &&
                          vg.model_path == std::filesystem::path("/path/to/model.gguf") &&
                          !vg.vision_path.has_value());

        test::TempDir mdir("seppia_test_vision_model_dir");
        const std::string mdir_s = mdir.path().string();
        const Options vd = parse_engine_args({"seppia", "--vision", mdir_s.c_str()});
        SEPPIA_TEST_CHECK(vd.overrides.vision_mode == gpu::VisionMode::resident &&
                          vd.model_path == mdir.path() && !vd.vision_path.has_value());

        const Options vt = parse_engine_args({"seppia", "--vision", "true", "/path/to/model.gguf"});
        SEPPIA_TEST_CHECK(vt.overrides.vision_mode == gpu::VisionMode::resident &&
                          vt.model_path == std::filesystem::path("/path/to/model.gguf"));
        const Options vf = parse_engine_args({"seppia", "--vision", "0", "/path/to/model.gguf"});
        SEPPIA_TEST_CHECK(vf.overrides.vision_mode == gpu::VisionMode::off &&
                          vf.model_path == std::filesystem::path("/path/to/model.gguf"));
        const Options vdp = parse_engine_args(
            {"seppia", "model", "--vision", "dynamic", "--vision-path", "/m/mmproj.gguf"});
        SEPPIA_TEST_CHECK(vdp.overrides.vision_mode == gpu::VisionMode::dynamic &&
                          vdp.vision_path == std::filesystem::path("/m/mmproj.gguf"));
        SEPPIA_TEST_THROWS(
            (void)parse_engine_args({"seppia", "model", "--vision", "off", "--vision-path", "/m/mmproj.gguf"}),
            cli::ArgError);
    }

    {
        test::ScopedEnv e_cg("SEPPIA_CUDA_GRAPHS", "0");
        test::ScopedEnv e_ps("SEPPIA_PROMPT_SKIP", "0");
        test::ScopedEnv e_ms("SEPPIA_MULTI_SLOT_SPEC", "0");
        const Options re_on = parse_engine_args(
            {"seppia", "model", "--cuda-graphs", "on", "--prompt-skip", "1",
             "--multi-slot-spec", "true", "--kv-grow", "0", "--embed-host", "1"});
        SEPPIA_TEST_CHECK(re_on.use_cuda_graphs && re_on.allow_prompt_skip &&
                          re_on.use_multi_slot_spec && !re_on.kv_grow &&
                          re_on.overrides.is_embed_host == true);

        const cli::ServeFlags sf_t = parse_serve(
            {"seppia", "model", "--structured-outputs", "false", "--banner", "0",
             "--thinking-loop-guard", "false"});
        SEPPIA_TEST_CHECK(!cli::parse_toggle_bool("--structured-outputs", sf_t.structured_outputs_opt) &&
                          !cli::parse_toggle_bool("--banner", sf_t.banner) &&
                          cli::parse_thinking_loop_guard(sf_t.thinking_loop_guard_opt) == 0);
        const cli::ServeFlags sf_hp = parse_serve({"seppia", "model", "--host", "0.0.0.0", "--port", "8080"});
        SEPPIA_TEST_EQ(sf_hp.host, std::string("0.0.0.0"));
        SEPPIA_TEST_EQ(sf_hp.port, 8080);
        for (const auto& conflict : std::vector<std::vector<const char*>>{
                 {"seppia", "model", "--listen", "0.0.0.0:8080", "--host", "127.0.0.1"},
                 {"seppia", "model", "--listen", "0.0.0.0:8080", "--port", "8003"},
                 {"seppia", "model", "--api-key", "k1", "--api-key-file", "/tmp/k"},
                 {"seppia", "model", "--model", "m1=/tmp/m1"},
             }) {
            SEPPIA_TEST_THROWS((void)parse_serve(conflict), std::invalid_argument);
        }
    }

    {
        test::TempDir df_dir("seppia_test_drafter_none");
        const std::string df_s = df_dir.path().string();
        const std::string err_none =
            err_engine({"seppia", "model", "--drafter", "none", "--drafter-path", df_s.c_str()});
        SEPPIA_TEST_CHECK(err_none.find("--drafter-path") != std::string::npos &&
                          err_none.find("--drafter none") != std::string::npos);
        const std::string err_missing = err_engine(
            {"seppia", "model", "--drafter-path", "/nonexistent/seppia/dflash2_weights"});
        SEPPIA_TEST_CHECK(err_missing.find("--drafter-path does not exist") != std::string::npos);

        auto val_err = [](auto mut) -> std::string {
            Options o;
            mut(o);
            try {
                validate_options(o);
            } catch (const std::invalid_argument& e) {
                return e.what();
            }
            return {};
        };
        SEPPIA_TEST_CHECK(val_err([](Options& o) { o.device_index = -1; }).find("--device") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(val_err([](Options& o) { o.max_batch_slots = 99; }).find("--max-batch") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(
            val_err([](Options& o) { o.overrides.draft = weights::DenseFormat::fp8; })
                .find("--quant drafter=") != std::string::npos);
        SEPPIA_TEST_CHECK(
            val_err([](Options& o) { o.drafter.min_confidence = 2.0f; }).find("--min-confidence") !=
            std::string::npos);
        SEPPIA_TEST_CHECK(
            val_err([](Options& o) { o.tier.min_park_tokens = -1; }).find("--min-park-tokens") !=
            std::string::npos);
    }
}


void test_models_preset() {
    const cli::PresetFile file = cli::parse_preset_ini(
        "version = 1\n"
        "; comment\n"
        "[*]\n"
        "ctx = 8192\n"
        "quant = kv=k8v4\n"
        "temperature = 0.3\n"
        "load-on-startup = big-model\n"
        "cache-isolation = tenant\n"
        "\n"
        "[fast]\n"
        "model = /m/a\n"
        "ctx = 4096\n"
        "spec = true\n"
        "cards = 1\n"
        "[big]\n"
        "model = /m/b\n"
        "id = big-model\n"
        "drafter = none\n"
        "ple = /m/ngram\n"
        "drafter-tokens = 5\n"
        "cuda_graphs = off\n"
        "top-p = 0.8\n"
        "temperature = 0.6\n");
    SEPPIA_TEST_EQ(file.models.size(), std::size_t{2});

    const auto resolve = [&](std::initializer_list<const char*> cli_args) {
        cli::ServeFlags sf;
        cli::ArgParser ap("seppia serve", "t");
        cli::add_flags(ap, sf);
        std::vector<const char*> av{"seppia"};
        av.insert(av.end(), cli_args.begin(), cli_args.end());
        ap.parse_or_throw(static_cast<int>(av.size()), const_cast<char**>(av.data()));
        return cli::resolve_preset(file, ap);
    };
    const auto has = [](const cli::PresetModel& m, const std::string& tok) {
        return std::find(m.tokens.begin(), m.tokens.end(), tok) != m.tokens.end();
    };

    const cli::PresetPlan plan = resolve({"--models-preset", "x.ini"});
    SEPPIA_TEST_EQ(plan.load_on_startup, std::string("big-model"));
    SEPPIA_TEST_CHECK(plan.cache_isolation == tier::CacheIsolation::tenant);
    auto m = plan.models;
    SEPPIA_TEST_EQ(m.size(), std::size_t{2});
    SEPPIA_TEST_EQ(m[0].id, std::string("fast"));
    SEPPIA_TEST_EQ(m[1].id, std::string("big-model"));
    SEPPIA_TEST_CHECK(has(m[0], "--ctx=4096") && !has(m[0], "--ctx=8192"));
    SEPPIA_TEST_CHECK(has(m[1], "--ctx=8192"));
    SEPPIA_TEST_CHECK(has(m[0], "--quant=kv=k8v4") && has(m[0], "--spec"));
    SEPPIA_TEST_CHECK(has(m[1], "--drafter=none") && has(m[1], "--cuda-graphs=off"));
    SEPPIA_TEST_CHECK(has(m[1], "--ple-path=/m/ngram") && has(m[1], "--draft-tokens=5"));
    SEPPIA_TEST_EQ(m[0].cards, (std::vector<int>{1}));
    SEPPIA_TEST_CHECK(has(m[0], "--temperature=0.3") && has(m[0], "--cache-isolation=tenant"));
    SEPPIA_TEST_CHECK(has(m[1], "--temperature=0.6") && !has(m[1], "--temperature=0.3"));
    SEPPIA_TEST_CHECK(has(m[1], "--top-p=0.8") && !has(m[0], "--top-p=0.8"));

    m = resolve({"--temperature", "1.0", "--cache-isolation", "off"}).models;
    SEPPIA_TEST_CHECK(!has(m[0], "--temperature=0.3") && !has(m[1], "--temperature=0.6"));
    SEPPIA_TEST_CHECK(!has(m[0], "--cache-isolation=tenant") && has(m[1], "--top-p=0.8"));

    m = resolve({"--ctx", "2048", "--drafter", "dspark"}).models;
    SEPPIA_TEST_CHECK(!has(m[0], "--ctx=4096") && !has(m[1], "--ctx=8192"));
    SEPPIA_TEST_CHECK(!has(m[1], "--drafter=none") && !has(m[0], "--spec"));

    m = resolve({"--quant", "dense=q4"}).models;
    SEPPIA_TEST_CHECK(has(m[0], "--quant=kv=k8v4") && has(m[1], "--quant=kv=k8v4"));
    SEPPIA_TEST_CHECK(has(m[0], "--ctx=4096"));

    m = resolve({"--ple", "/cli/ngram"}).models;
    SEPPIA_TEST_CHECK(!has(m[1], "--ple-path=/m/ngram"));

    {
        cli::ServeFlags sf;
        cli::ArgParser ap("seppia serve", "t");
        cli::add_flags(ap, sf);
        const cli::PresetPlan lazy = cli::resolve_preset(cli::parse_preset_ini("[a]\nmodel=/m\n"), ap);
        SEPPIA_TEST_CHECK(lazy.load_on_startup.empty() && !lazy.cache_isolation.has_value());
    }

    const auto bad = [](const char* text) {
        const cli::PresetFile f = cli::parse_preset_ini(text);
        cli::ServeFlags sf;
        cli::ArgParser ap("seppia serve", "t");
        cli::add_flags(ap, sf);
        (void)cli::resolve_preset(f, ap);
    };
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nport=9\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nnonsense=1\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nqcache=on\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nno-prompt-skip=true\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nctx=1\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[*]\nmodel=/m\n[a]\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nspec=maybe\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nload-on-startup=a\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\ncache-isolation=tenant\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\ncards=1\ndevice=0\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[*]\nload-on-startup=nope\n[a]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[*]\ncache-isolation=bogus\n[a]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nid=x\nalias=y\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m/1\n[b]\nmodel=/m/2\nid=a\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m/1\nid=dup\n[b]\nmodel=/m/2\nalias=dup\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\ncards=0,1\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\ncards=-1\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\ndefault-effort=low\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS(bad("[a]\nmodel=/m\nthinking-max-tokens=512\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini(""), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a]\n[a]\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a[b]]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a]b]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a\x01" "b]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a\tb]\nmodel=/m\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a]\njunk\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("x=1\n[a]\n"), std::invalid_argument);

    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini(std::string("[a]\nmodel=/m/abc") + '\0' + "def\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[*]\nctx=1\n[a]\nmodel=/m\n[*]\n"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)cli::parse_preset_ini("[a]\nmodel=/m\nversion=1\n"), std::invalid_argument);
    const cli::PresetFile bom = cli::parse_preset_ini("\xEF\xBB\xBFversion = 1\r\n[a]\r\nmodel = /m\r\n");
    SEPPIA_TEST_EQ(bom.models.size(), std::size_t{1});
    SEPPIA_TEST_EQ(bom.models[0].entries[0].value, std::string("/m"));

    {
        cli::ServeFlags sf;
        cli::ArgParser ap("seppia serve", "t");
        cli::add_flags(ap, sf);
        const cli::PresetFile pf = cli::parse_preset_ini(
            "[*]\n"
            "cache-isolation = TENANT\n"
            "spec = true\n"
            "spec = false\n"
            "[a]\n"
            "model = /m/caf\xC3\xA9.gguf\n"
            "spec = true\n"
            "spec = false\n"
            "[b]\n"
            "model = /m/b.gguf\n"
            "spec = false\n"
            "spec = true\n");
        const cli::PresetPlan toggle_plan = cli::resolve_preset(pf, ap);
        SEPPIA_TEST_CHECK(toggle_plan.cache_isolation == tier::CacheIsolation::tenant);
        SEPPIA_TEST_CHECK(has(toggle_plan.models[0], "--cache-isolation=tenant"));
        SEPPIA_TEST_CHECK(!has(toggle_plan.models[0], "--cache-isolation=TENANT"));
        SEPPIA_TEST_CHECK(!has(toggle_plan.models[0], "--spec"));
        SEPPIA_TEST_CHECK(has(toggle_plan.models[1], "--spec"));
        const auto specs = cli::build_preset_specs(toggle_plan, ap, {}, false);
        SEPPIA_TEST_EQ(specs.size(), std::size_t{2});
        SEPPIA_TEST_CHECK(specs[0].engine_options.cache_isolation == tier::CacheIsolation::tenant);
        SEPPIA_TEST_EQ(specs[0].engine_options.model_path, os::path_from_utf8("/m/caf\xC3\xA9.gguf"));
        SEPPIA_TEST_CHECK(!specs[0].engine_options.overrides.drafter.has_value());
        SEPPIA_TEST_CHECK(specs[1].engine_options.overrides.drafter.has_value());
    }

    {
        test::TempDir tmp("seppia_preset_cap");
        const auto small_p = tmp.child("ok.ini");
        {
            std::ofstream ofs(small_p, std::ios::binary);
            ofs << "[a]\nmodel = /m/a\n";
        }
        const cli::PresetFile ok_pf = cli::load_preset_file(small_p);
        SEPPIA_TEST_EQ(ok_pf.models.size(), std::size_t{1});

        const auto big_p = tmp.child("huge.gguf");
        {
            std::ofstream ofs(big_p, std::ios::binary);
            ofs.seekp(static_cast<std::streamoff>(4u * 1024u * 1024u));
            ofs.put('\n');
        }
        SEPPIA_TEST_THROWS((void)cli::load_preset_file(big_p), std::invalid_argument);
    }

    {
        const cli::PresetFile pf = cli::parse_preset_ini(
            "[*]\nctx = 4096\n[a]\nmodel = /nonexistent/a.gguf\ntemperature = 0.3\ncards = 1\n"
            "[b]\nmodel = /nonexistent/b.gguf\ntemperature = 0.6\ntop-k = 40\n");
        const auto specs_for = [&](std::initializer_list<const char*> cli_args, bool zdr = false) {
            cli::ServeFlags sf;
            cli::ArgParser ap("seppia serve", "t");
            cli::add_flags(ap, sf);
            std::vector<const char*> av{"seppia"};
            av.insert(av.end(), cli_args.begin(), cli_args.end());
            ap.parse_or_throw(static_cast<int>(av.size()), const_cast<char**>(av.data()));
            std::vector<std::string> tokens;
            for (const char* a : cli_args) tokens.emplace_back(a);
            return cli::build_preset_specs(cli::resolve_preset(pf, ap), ap, tokens, zdr);
        };
        auto specs = specs_for({"--models-preset", "x.ini"});
        SEPPIA_TEST_EQ(specs.size(), std::size_t{2});
        SEPPIA_TEST_CHECK(std::abs(specs[0].sampling_defaults.temperature - 0.3f) < 1e-6f);
        SEPPIA_TEST_CHECK(std::abs(specs[1].sampling_defaults.temperature - 0.6f) < 1e-6f);
        SEPPIA_TEST_CHECK(!specs[0].sampling_defaults.top_k.has_value());
        SEPPIA_TEST_EQ(specs[1].sampling_defaults.top_k.value_or(0), 40);
        SEPPIA_TEST_EQ(specs[0].device_indices, (std::vector<int>{1}));
        SEPPIA_TEST_EQ(specs[0].engine_options.device_index, 1);
        SEPPIA_TEST_EQ(specs[1].device_indices, (std::vector<int>{0}));

        specs = specs_for({"--models-preset", "x.ini", "--temperature", "1.0", "--device", "0"});
        SEPPIA_TEST_CHECK(std::abs(specs[0].sampling_defaults.temperature - 1.0f) < 1e-6f);
        SEPPIA_TEST_CHECK(std::abs(specs[1].sampling_defaults.temperature - 1.0f) < 1e-6f);
        SEPPIA_TEST_EQ(specs[0].device_indices, (std::vector<int>{0}));

        specs = specs_for({"--models-preset", "x.ini"}, true);
        SEPPIA_TEST_CHECK(specs[0].engine_options.cache_isolation == tier::CacheIsolation::off);
        SEPPIA_TEST_CHECK(specs[0].engine_options.tier.host_mode == tier::HostMode::disabled);
    }

    char a0[] = "seppia", a1[] = "--models-preset=f.ini", a2[] = "--ctx", a3[] = "1k", a4[] = "--models-preset",
         a5[] = "g.ini";
    char* av[] = {a0, a1, a2, a3, a4, a5};
    SEPPIA_TEST_EQ(cli::strip_catalog_args(6, av), (std::vector<std::string>{"--ctx", "1k"}));
}

}  // namespace

int main() {
    return seppia::test::run("engine_options", [] {
        test_ctx_and_budget_parsers();
        test_env_parsing();
        test_validation_and_resolve();
        test_cli_quant_flags();
        test_arg_parser();
        test_warm_prefix();
        test_vram_budget_and_moe_host();
        test_doctor_build_info();
        test_doctor_report_and_format();
        test_perf_state_and_graph_stats();
        test_cli_flag_fixes_and_subcommands();
        test_control_vector_cli_and_env();
        test_ple_io_and_cache_cli_and_env();
        test_extra_weights_and_verify_pack_cli();
        test_serve_cli_flags_and_listen_parse();
        test_r3_batching_cli_flags();
        test_tela_cli_ux_and_safety();
        test_models_preset();
    });
}
