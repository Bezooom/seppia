#include "cli/args.h"
#include "cli/banner.h"
#include "cli/commands.h"
#include "cli/hud.h"
#include "cli/sampling_defaults.h"
#include "cli/sfumato_ui.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "image/image.h"
#include "models/common/registry.h"
#include "seppia/engine.h"
#include "serve/http.h"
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

bool is_loopback_host(std::string_view host) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(host));
    if (lower == "localhost" || lower == "::1" || lower == "[::1]") return true;
    if (!lower.starts_with("127.")) return false;
    return std::all_of(lower.begin(), lower.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || c == '.';
    });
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
    const std::string so_lower = parse::ascii_lower(parse::trim_ascii(f.structured_outputs_opt));

    try {
        const std::string lower = parse::ascii_lower(parse::trim_ascii(f.log_level));
        log::init(parse::named("--log-level", f.log_level, k_log_levels, lower));
    } catch (const std::invalid_argument&) {
        std::cerr << "seppia serve: error: unknown --log-level '" << f.log_level << "'\n";
        return 2;
    }

    const bool key_inline = ap.given("--api-key");
    const bool key_from_file = ap.given("--api-key-file");
    if (key_inline && key_from_file) {
        std::cerr << "seppia serve: error: pass --api-key or --api-key-file, not both\n";
        return 2;
    }
    std::string api_key = f.api_key;
    if (key_from_file) {
        try {
            api_key = os::read_text(os::path_from_utf8(f.api_key_file));
        } catch (const std::exception& e) {
            std::cerr << "seppia serve: error: cannot read --api-key-file: " << e.what() << "\n";
            return 2;
        }
    }
    if (!key_inline && !key_from_file) api_key = env::str("SEPPIA_API_KEY");
    api_key = std::string{parse::trim_ascii(api_key)};
    if ((key_inline || key_from_file) && api_key.empty()) {
        std::cerr << "seppia serve: error: the API key is empty\n";
        return 2;
    }
    if (api_key.find_first_of("\r\n") != std::string::npos) {
        std::cerr << "seppia serve: error: the API key must not contain a newline\n";
        return 2;
    }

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
        if (f.zdr) {
            base_options.tier.disk_dir.reset();
            base_options.tier.disk_budget_bytes.reset();
        }

        const bool multi_model_cli = !f.models.empty() || !f.models_config.empty();
        if (!multi_model_cli && base_options.model_path.empty()) {
            std::cerr << ap.usage() << "seppia serve: error: MODEL path or --model/--models-config is required\n";
            return 2;
        }
        if (f.engine.gpu_plan) return run_gpu_plan_dry_run(base_options, false);

        const auto t_start = std::chrono::steady_clock::now();
        sampling::Defaults model_sampling{};
        if (!base_options.model_path.empty()) {
            model_sampling = sampling::load(base_options.model_path);
        }
        Sampling default_sampling = model_sampling.values;
        if (ap.given("--temperature")) default_sampling.temperature = static_cast<float>(f.temperature);
        if (ap.given("--top-p")) default_sampling.top_p = static_cast<float>(f.top_p);
        if (ap.given("--top-k")) {
            default_sampling.top_k = f.top_k > 0 ? std::optional<int>(f.top_k) : std::nullopt;
        }
        if (ap.given("--min-p")) default_sampling.min_p = static_cast<float>(f.min_p);
        if (ap.given("--presence-penalty")) {
            default_sampling.presence_penalty = static_cast<float>(f.presence_penalty);
        }
        if (ap.given("--frequency-penalty")) {
            default_sampling.frequency_penalty = static_cast<float>(f.frequency_penalty);
        }
        if (ap.given("--repeat-penalty")) {
            default_sampling.repeat_penalty = static_cast<float>(f.repeat_penalty);
        }
        if (ap.given("--repeat-last-n")) default_sampling.repeat_last_n = f.repeat_last_n;
        const bool cli_sampling = ap.given("--temperature") || ap.given("--top-p") || ap.given("--top-k") ||
                                  ap.given("--min-p") || ap.given("--presence-penalty") ||
                                  ap.given("--frequency-penalty") || ap.given("--repeat-penalty") ||
                                  ap.given("--repeat-last-n");

        std::vector<serve::ModelSpec> specs;
        if (!f.models_config.empty()) {
            specs = load_models_config_file(f.models_config, base_options, f.max_model_len,
                                            default_sampling);
        }
        for (const std::string& raw : f.models) {
            specs.push_back(parse_model_cli_spec(raw, base_options, f.max_model_len, default_sampling));
        }

        serve::RouterOptions router_opts;
        router_opts.max_loaded_models = f.max_loaded_models;
        router_opts.max_queue_per_model = f.max_queue;
        router_opts.queue_timeout_s = f.queue_timeout_s;
        if (!f.model_cache.empty()) {
            router_opts.ram_park_budget_bytes = parse::bytes("--model-cache", f.model_cache);
        }

        auto factory = [](const serve::ModelSpec& spec) -> serve::LoadedModel {
            text::ChatFormat fmt = models::load_chat_format(spec.engine_options.model_path);
            std::unique_ptr<Engine> eng = open_engine(spec.engine_options);
            return serve::LoadedModel{std::move(eng), std::move(fmt)};
        };

        std::unique_ptr<serve::ModelRouter> router;
        LiveStats initial_stats{};
        int tile_px = 40;
        bool has_vision = false;

        if (!multi_model_cli) {
            const text::ChatFormat fmt = models::load_chat_format(base_options.model_path);
            std::unique_ptr<Engine> engine;
            {
                const std::string load_label =
                    !f.model_id.empty() ? f.model_id : base_options.model_path.stem().string();
                LoadProgressHud loader(!f.no_banner && os::is_tty_stdout(), load_label);
                engine = open_engine(base_options);
            }
            initial_stats = engine->live_stats();
            tile_px = engine->vision_tile_px();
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
        } else {
            router = std::make_unique<serve::ModelRouter>(specs, router_opts, factory);
            const serve::RouterResult lr = router->load(specs[0].id);
            if (!lr.ok()) throw std::runtime_error("failed to load initial model: " + lr.detail);
            if (auto snap = router->find(specs[0].id); snap && snap->live) {
                initial_stats = *snap->live;
                has_vision = snap->has_vision;
            }
        }

        serve::ServerOptions srv_opts;
        srv_opts.max_queue = f.max_queue;
        srv_opts.structured_outputs = (so_lower == "on");
        srv_opts.thinking_answer_reserve_tokens = f.thinking_answer_reserve_tokens;
        srv_opts.thinking_loop_ngram_tokens = thinking_loop_ngram_tokens;
        srv_opts.thinking_close_note = f.thinking_close_note;
        srv_opts.thinking_loop_note = f.thinking_loop_note;
        srv_opts.api_key = api_key;
        const std::string cors_trimmed(parse::trim_ascii(f.cors_origin));
        srv_opts.cors_origin =
            parse::ascii_lower(cors_trimmed) == "off" ? std::string{} : cors_trimmed;
        srv_opts.max_model_len = f.max_model_len;
        srv_opts.model_id = specs[0].id;
        srv_opts.sampling = default_sampling;
        srv_opts.images.enabled = has_vision;
        srv_opts.images.limits.max_tokens = f.image_max_tokens;
        srv_opts.images.limits.tile_px = tile_px;
        srv_opts.images.max_images = f.max_images;
        srv_opts.images.max_total_tokens = f.max_image_tokens;
        srv_opts.zdr = f.zdr;
        srv_opts.admin_host = f.admin_host;
        srv_opts.admin_port = f.admin_port;
        srv_opts.separate_admin_listener = (f.admin_port > 0);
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
        if (!f.no_banner && !use_hud) print_banner(initial_stats, url, has_colour());

        Hud panel;
        if (f.hud && !os::is_tty_stdout()) {
            log::warn("--hud needs a terminal; falling back to per-request log lines");
        } else if (f.hud) {
            serve::ModelRouter* router_ptr = router.get();
            const std::string key_mode = api_key.empty() ? "none" : "required";
            const bool schema_on = (so_lower == "on");
            const std::string hud_model_id = server.model_id();
            panel.start(
                [router_ptr, url, key_mode, schema_on, hud_model_id](HudState& st) {
                    if (auto snap = router_ptr->find(hud_model_id); snap && snap->live) {
                        st.stats = *snap->live;
                    }
                    if (!hud_model_id.empty()) st.stats.model_id = hud_model_id;
                    st.tel = serve::telemetry::sample();
                    st.url = url;
                    st.key_mode = key_mode;
                    st.structured_outputs = schema_on;
                },
                8);
        }

        if (api_key.empty() && !is_loopback_host(f.host)) {
            log::warn("listening on " + f.host +
                      " with no --api-key: anyone able to reach this port can submit prompts "
                      "and spend this GPU");
        } else if (!api_key.empty()) {
            log::info("API key required on protected API/admin routes");
        }
        log::info("seppia serve: ready model=" + server.model_id() + " url=" + url +
                  " ready_s=" + std::to_string(initial_stats.ready_s));
        log::info("sampling defaults (" + std::string(sampling::label(model_sampling.origin)) +
                  (cli_sampling ? " + CLI flags" : "") + "): " +
                  sampling::describe(srv_opts.sampling));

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
