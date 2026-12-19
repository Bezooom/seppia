#include "cli/args.h"
#include "cli/banner.h"
#include "cli/commands.h"
#include "cli/hud.h"
#include "cli/models_preset.h"
#include "cli/sampling_defaults.h"
#include "cli/sfumato_ui.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "image/image.h"
#include "models/common/registry.h"
#include "seppia/engine.h"
#include "serve/auth.h"
#include "serve/http.h"
#include "serve/i18n.h"
#include "serve/router.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::cli {
namespace {

constexpr auto k_log_levels = std::to_array<std::pair<std::string_view, log::Level>>({
    {"trace", log::Level::trace},
    {"debug", log::Level::debug},
    {"info", log::Level::info},
    {"warn", log::Level::warn},
    {"warning", log::Level::warn},
    {"error", log::Level::error},
    {"off", log::Level::off},
});

std::string resolve_key_source(const ArgParser& ap, std::string_view flag_name,
                               std::string_view file_flag, std::string_view inline_val,
                               std::string_view file_val, const char* env_name,
                               std::string& err_out) {
    const bool has_inline = ap.given(flag_name);
    const bool has_file = ap.given(file_flag);
    if (has_inline && has_file) {
        err_out = "pass " + std::string(flag_name) + " or " + std::string(file_flag) + ", not both";
        return {};
    }
    std::string key(inline_val);
    if (has_file) {
        try {
            key = os::read_text(os::path_from_utf8(file_val));
        } catch (const std::exception& e) {
            err_out = "cannot read " + std::string(file_flag) + ": " + e.what();
            return {};
        }
    }
    if (!has_inline && !has_file) key = env::str(env_name);
    key = std::string(parse::trim_ascii(key));
    if ((has_inline || has_file) && key.empty()) {
        err_out = std::string(flag_name) + " is empty";
        return {};
    }
    if (key.find_first_of("\r\n") != std::string::npos) {
        err_out = std::string(flag_name) + " must not contain a newline";
        return {};
    }
    return key;
}

std::string resolve_cli_lang(const ArgParser& ap, const ServeFlags& f) {
    std::string raw = f.lang;
    if (!ap.given("--lang")) {
        if (const std::string env_lang = env::str("SEPPIA_LANG"); !env_lang.empty()) {
            raw = env_lang;
        }
    }
    if (parse::ascii_lower(parse::trim_ascii(raw)) == "auto") {
        std::string sys = env::str("LC_ALL");
        if (sys.empty()) sys = env::str("LANG");
        const std::size_t dot = sys.find('.');
        if (dot != std::string::npos) sys.resize(dot);
        std::replace(sys.begin(), sys.end(), '_', '-');
        const std::string_view m = serve::match_locale(sys);
        return m.empty() ? std::string("en") : std::string(m);
    }
    const std::string_view m = serve::match_locale(raw);
    return m.empty() ? std::string("en") : std::string(m);
}

serve::ModelSpec parse_model_cli_spec(std::string_view raw, const Options& base_opts,
                                      int max_model_len, const Sampling& sampling_defaults) {
    const std::size_t eq = raw.find('=');
    if (eq == std::string_view::npos || eq == 0 || eq + 1 >= raw.size()) {
        throw std::invalid_argument("--model expects ID=PATH[:cards=0]");
    }
    serve::ModelSpec spec;
    spec.id = std::string(parse::trim_ascii(raw.substr(0, eq)));
    std::string_view rest = parse::trim_ascii(raw.substr(eq + 1));
    spec.engine_options = base_opts;
    spec.device_indices = {base_opts.device_index};
    spec.max_model_len = max_model_len;
    spec.sampling_defaults = sampling_defaults;

    const std::size_t cards_pos = rest.rfind(":cards=");
    if (cards_pos != std::string_view::npos) {
        const std::string_view cards_sv = rest.substr(cards_pos + 7);
        rest = rest.substr(0, cards_pos);
        spec.device_indices.clear();
        for (const std::string_view item : parse::split(cards_sv, ',')) {
            spec.device_indices.push_back(parse::number<int>("--model", raw, parse::trim_ascii(item)));
        }
    }
    if (rest.empty()) throw std::invalid_argument("--model path must not be empty");
    spec.engine_options.model_path = os::path_from_utf8(rest);
    if (!spec.device_indices.empty()) spec.engine_options.device_index = spec.device_indices[0];
    return spec;
}

std::vector<serve::ModelSpec> load_models_config_file(const std::string& path_str,
                                                      const Options& base_opts,
                                                      int max_model_len,
                                                      const Sampling& sampling_defaults) {
    const std::string content = os::read_text(os::path_from_utf8(path_str));
    const auto doc = nlohmann::json::parse(content);
    const nlohmann::json& arr = doc.is_object() && doc.contains("models") ? doc.at("models") : doc;
    if (!arr.is_array() || arr.empty()) {
        throw std::invalid_argument("--models-config must be a non-empty JSON array or {models:[...]}");
    }
    std::vector<serve::ModelSpec> specs;
    for (const auto& entry : arr) {
        if (!entry.is_object()) throw std::invalid_argument("--models-config entry must be an object");
        serve::ModelSpec spec;
        spec.id = entry.at("id").get<std::string>();
        spec.engine_options = base_opts;
        spec.engine_options.model_path = os::path_from_utf8(entry.at("path").get<std::string>());
        spec.max_model_len = entry.value("max_model_len", max_model_len);
        spec.sampling_defaults = sampling_defaults;
        spec.device_indices = {base_opts.device_index};
        if (entry.contains("cards") && entry.at("cards").is_array()) {
            spec.device_indices.clear();
            for (const auto& d : entry.at("cards")) spec.device_indices.push_back(d.get<int>());
        } else if (entry.contains("device")) {
            spec.device_indices = {entry.at("device").get<int>()};
        }
        if (!spec.device_indices.empty()) spec.engine_options.device_index = spec.device_indices[0];
        specs.push_back(std::move(spec));
    }
    return specs;
}

}  // namespace

int serve(int argc, char** argv) {
    ServeFlags f;
    ArgParser ap("seppia serve", "OpenAI-compatible HTTP/SSE server and offline seppia chat UI.");
    add_flags(ap, f);
    ap.parse(argc, argv);

    int thinking_loop_ngram_tokens = 0;
    try {
        check_flags(ap, f, image::k_max_tokens);
        thinking_loop_ngram_tokens = parse_thinking_loop_guard(f.thinking_loop_guard_opt);
    } catch (const std::invalid_argument& e) {
        std::cerr << "seppia serve: error: " << e.what() << "\n";
        return 2;
    }
    const bool structured_outputs_enabled =
        parse_toggle_bool("--structured-outputs", f.structured_outputs_opt);
    bool show_banner = parse_toggle_bool("--banner", f.banner);
    if (!ap.given("--banner")) {
        if (const auto env_banner = env::flag("SEPPIA_BANNER"); env_banner.has_value()) {
            show_banner = *env_banner;
        }
    }

    try {
        const std::string lower = parse::ascii_lower(parse::trim_ascii(f.log_level));
        log::init(parse::named("--log-level", f.log_level, k_log_levels, lower));
    } catch (const std::invalid_argument&) {
        std::cerr << "seppia serve: error: unknown --log-level '" << f.log_level << "'\n";
        return 2;
    }
    const std::string lf = parse::ascii_lower(parse::trim_ascii(f.log_format));
    log::set_format(lf == "json" ? log::Format::json : log::Format::text);
    log::set_zdr(f.zdr);

    std::string key_err;
    const std::string api_key = resolve_key_source(
        ap, "--api-key", "--api-key-file", f.api_key, f.api_key_file, "SEPPIA_API_KEY", key_err);
    if (!key_err.empty()) {
        std::cerr << "seppia serve: error: " << key_err << "\n";
        return 2;
    }
    const std::string admin_api_key = resolve_key_source(
        ap, "--admin-api-key", "--admin-api-key-file", f.admin_api_key, f.admin_api_key_file,
        "SEPPIA_ADMIN_API_KEY", key_err);
    if (!key_err.empty()) {
        std::cerr << "seppia serve: error: " << key_err << "\n";
        return 2;
    }
    if (f.admin_port > 0 && !serve::is_loopback_host(f.admin_host) && admin_api_key.empty() &&
        !f.unsafe_admin_no_auth) {
        std::cerr << "seppia serve: error: refusing to bind --admin-host " << f.admin_host
                  << " without --admin-api-key (pass --unsafe-admin-no-auth to override)\n";
        return 2;
    }
    const std::string resolved_lang = resolve_cli_lang(ap, f);

    if (!f.listen.empty()) {
        std::tie(f.host, f.port) = parse_listen_addr(f.listen);
    } else if (const std::string env_listen = env::str("SEPPIA_LISTEN");
               !env_listen.empty() && !ap.given("--host") && !ap.given("--port")) {
        std::tie(f.host, f.port) = parse_listen_addr(env_listen);
    }
    if (!ap.given("--cors-origin")) {
        if (const std::string env_cors = env::str("SEPPIA_CORS_ORIGIN"); !env_cors.empty()) {
            f.cors_origin = env_cors;
        }
    }

    try {
        Options base_options = build_engine_options(ap, f.engine);
        if (f.zdr) apply_zdr(base_options);

        const bool has_catalog_args = !f.engine.model.empty() || !f.models.empty() || !f.models_config.empty();
        if (f.models_preset.empty() && !ap.given("--models-preset") && !has_catalog_args) {
            f.models_preset = env::str("SEPPIA_MODELS_PRESET");
        }
        const bool use_preset = !f.models_preset.empty();
        if (use_preset && has_catalog_args) {
            std::cerr << "seppia serve: error: --models-preset cannot be combined with a positional MODEL, "
                         "--model, or --models-config\n";
            return 2;
        }
        std::optional<PresetPlan> preset_plan;
        if (use_preset) {
            preset_plan = resolve_preset(load_preset_file(os::path_from_utf8(f.models_preset)), ap);
            if (preset_plan->cache_isolation.has_value() && !ap.given("--cache-isolation") && !f.zdr) {
                base_options.cache_isolation = *preset_plan->cache_isolation;
            }
        }
        const bool lazy_start = use_preset && preset_plan->load_on_startup.empty();
        const bool multi_model_cli = use_preset || !f.models.empty() || !f.models_config.empty();
        if (!multi_model_cli && base_options.model_path.empty()) {
            std::cerr << ap.usage()
                      << "seppia serve: error: MODEL path or --model/--models-config/--models-preset is required\n";
            return 2;
        }
        if (f.engine.gpu_plan) return run_gpu_plan_dry_run(base_options, false);

        const auto t_start = std::chrono::steady_clock::now();
        const ResolvedSampling resolved = resolve_sampling(ap, f, base_options);
        const sampling::Defaults& model_sampling = resolved.model;
        const Sampling& default_sampling = resolved.values;
        const bool cli_sampling = resolved.cli;

        std::vector<serve::ModelSpec> specs;
        if (use_preset) {
            specs = build_preset_specs(*preset_plan, ap, strip_catalog_args(argc, argv), f.zdr);
            const auto startup = std::find_if(specs.begin(), specs.end(), [&](const serve::ModelSpec& m) {
                return m.id == preset_plan->load_on_startup;
            });
            if (startup != specs.end()) std::rotate(specs.begin(), startup, startup + 1);
        } else {
            if (!f.models_config.empty()) {
                specs = load_models_config_file(f.models_config, base_options, f.max_model_len,
                                                default_sampling);
            }
            for (const std::string& raw : f.models) {
                specs.push_back(parse_model_cli_spec(raw, base_options, f.max_model_len, default_sampling));
            }
        }

        serve::RouterOptions router_opts;
        router_opts.max_loaded_models = f.max_loaded_models;
        router_opts.max_queue_per_model = f.max_queue;
        router_opts.queue_timeout_s = f.queue_timeout_s;
        if (!f.model_cache.empty()) {
            router_opts.ram_park_budget_bytes = parse_model_cache_bytes(f.model_cache);
        }

        auto factory = [](const serve::ModelSpec& spec) -> serve::LoadedModel {
            text::ChatFormat fmt = models::load_chat_format(spec.engine_options.model_path);
            std::unique_ptr<Engine> eng = open_engine(spec.engine_options);
            return serve::LoadedModel{std::move(eng), std::move(fmt)};
        };

        std::unique_ptr<serve::ModelRouter> router;
        LiveStats initial_stats{};
        image::GridSpec vision_grid{};
        bool has_vision = false;

        if (!multi_model_cli) {
            const text::ChatFormat fmt = models::load_chat_format(base_options.model_path);
            std::unique_ptr<Engine> engine;
            {
                const std::string load_label =
                    !f.model_id.empty() ? f.model_id : base_options.model_path.stem().string();
                LoadProgressHud loader(show_banner && os::is_tty_stdout(), load_label);
                engine = open_engine(base_options);
            }
            initial_stats = engine->live_stats();
            vision_grid = engine->vision_grid();
            has_vision = engine->has_vision();

            serve::ModelSpec spec;
            spec.id = f.model_id.empty() ? std::string(engine->model_id()) : f.model_id;
            spec.engine_options = base_options;
            spec.device_indices = {base_options.device_index};
            spec.max_model_len = f.max_model_len;
            spec.sampling_defaults = default_sampling;
            specs.push_back(std::move(spec));

            router = std::make_unique<serve::ModelRouter>(specs, router_opts, factory);
            router->adopt_loaded(specs[0].id, std::move(engine), fmt);
        } else if (!lazy_start) {
            router = std::make_unique<serve::ModelRouter>(specs, router_opts, factory);
            const serve::RouterResult lr = router->load(specs[0].id);
            if (!lr.ok()) throw std::runtime_error("failed to load initial model: " + lr.detail);
            if (auto snap = router->find(specs[0].id); snap && snap->live) {
                initial_stats = *snap->live;
                vision_grid = snap->vision_grid;
                has_vision = snap->has_vision;
            }
        } else {
            router = std::make_unique<serve::ModelRouter>(specs, router_opts, factory);
        }

        serve::ServerOptions srv_opts;
        srv_opts.max_queue = f.max_queue;
        srv_opts.structured_outputs = structured_outputs_enabled;
        srv_opts.default_effort = serve::normalize_default_effort(f.default_effort);
        srv_opts.thinking_max_tokens = f.thinking_max_tokens;
        srv_opts.thinking_answer_reserve_tokens = f.thinking_answer_reserve_tokens;
        srv_opts.thinking_loop_ngram_tokens = thinking_loop_ngram_tokens;
        srv_opts.thinking_close_note = f.thinking_close_note;
        srv_opts.thinking_loop_note = f.thinking_loop_note;
        srv_opts.api_key = api_key;
        srv_opts.admin_api_key = admin_api_key;
        srv_opts.cache_isolation = base_options.cache_isolation;
        const std::string cors_trimmed(parse::trim_ascii(f.cors_origin));
        srv_opts.cors_origin =
            parse::ascii_lower(cors_trimmed) == "off" ? std::string{} : cors_trimmed;
        srv_opts.max_model_len = f.max_model_len;
        srv_opts.model_id = specs[0].id;
        srv_opts.sampling = use_preset ? specs[0].sampling_defaults : default_sampling;
        srv_opts.lazy_models = lazy_start;
        srv_opts.images.enabled = has_vision || use_preset;
        srv_opts.images.limits.max_tokens = f.image_max_tokens;
        srv_opts.images.limits.tile_px = vision_grid.tile_px;
        srv_opts.images.limits.grid = vision_grid;
        srv_opts.images.max_images = f.max_images;
        srv_opts.images.max_total_tokens = f.max_image_tokens;
        srv_opts.zdr = f.zdr;
        srv_opts.admin_host = f.admin_host;
        srv_opts.admin_port = f.admin_port;
        srv_opts.separate_admin_listener = (f.admin_port > 0);
        srv_opts.stats_history_capacity = static_cast<std::size_t>(f.stats_history);
        if (!f.lora_dir.empty()) srv_opts.lora_dir = os::path_from_utf8(f.lora_dir);
        srv_opts.default_lang = resolved_lang;
        srv_opts.rpm_limit = f.rpm_limit;
        srv_opts.tpm_limit = f.tpm_limit;
        srv_opts.http.max_connections = f.max_connections;
        srv_opts.initially_ready = true;

        serve::Server server(*router, srv_opts);
        if (!server.bind(f.host, f.port)) {
            log::error("cannot bind " + f.host + ":" + std::to_string(f.port));
            return 1;
        }

        os::SignalWaiter signals;

        if (!server.model_id().empty()) initial_stats.model_id = server.model_id();
        if (initial_stats.ready_s <= 0.0) {
            initial_stats.ready_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        }
        const std::string url = "http://" + f.host + ":" + std::to_string(server.port());
        const bool use_hud = f.hud && os::is_tty_stdout();
        if (show_banner && !use_hud && !lazy_start) print_banner(initial_stats, url, has_colour());

        Hud panel;
        if (f.hud && !os::is_tty_stdout()) {
            log::warn("--hud needs a terminal; falling back to per-request log lines");
        } else if (f.hud) {
            serve::ModelRouter* router_ptr = router.get();
            const std::string key_mode = api_key.empty() ? "none" : "required";
            const bool schema_on = structured_outputs_enabled;
            const std::string hud_model_id = server.model_id();
            panel.start(
                [router_ptr, url, key_mode, schema_on, hud_model_id, resolved_lang](HudState& st) {
                    if (auto snap = router_ptr->find(hud_model_id); snap && snap->live) {
                        st.stats = *snap->live;
                    }
                    if (!hud_model_id.empty()) st.stats.model_id = hud_model_id;
                    st.tel = serve::telemetry::sample();
                    st.url = url;
                    st.key_mode = key_mode;
                    st.structured_outputs = schema_on;
                    st.lang = resolved_lang;
                },
                8);
        }

        if (api_key.empty() && !serve::is_loopback_host(f.host)) {
            log::warn("listening on " + f.host +
                      " with no --api-key: anyone able to reach this port can submit prompts "
                      "and spend this GPU");
        } else if (!api_key.empty()) {
            log::info("API key required on protected API/admin routes");
        }
        if (lazy_start) {
            log::info("seppia serve: no model loaded; each of " + std::to_string(specs.size()) +
                      " models loads on its first request url=" + url);
        } else {
            log::info("seppia serve: ready model=" + server.model_id() + " url=" + url +
                      " ready_s=" + std::to_string(initial_stats.ready_s));
        }
        if (use_preset) {
            for (const serve::ModelSpec& spec : specs) {
                log::info("sampling defaults [" + spec.id + "]: " + sampling::describe(spec.sampling_defaults));
            }
        } else {
            log::info("sampling defaults (" + std::string(sampling::label(model_sampling.origin)) +
                      (cli_sampling ? " + CLI flags" : "") + "): " +
                      sampling::describe(srv_opts.sampling));
        }

        bool listened = true;
        std::thread listener([&] {
            try {
                listened = server.listen();
            } catch (...) {
                listened = false;
            }
            signals.trigger();
        });

        (void)signals.wait(-1);
        server.begin_drain(f.drain_timeout_s);
        if (listener.joinable()) listener.join();
        panel.stop();

        if (!listened) {
            log::error("listen failed on " + f.host + ":" + std::to_string(server.port()));
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        log::error(e.what());
        return 1;
    }
}

}  // namespace seppia::cli
