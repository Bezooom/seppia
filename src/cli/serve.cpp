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
#include "seppia/engine.h"
#include "serve/http.h"
#include "models/common/registry.h"
#include "text/chat.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <algorithm>
#include <string_view>
#include <thread>
#include <utility>

namespace seppia::cli {
namespace {

#ifdef _WIN32
HANDLE g_stop_event = nullptr;

void on_signal(int) noexcept {
    if (g_stop_event != nullptr) SetEvent(g_stop_event);
}
#else
int g_stop_pipe[2] = {-1, -1};

void on_signal(int) noexcept {
    const char c = 's';
    if (g_stop_pipe[1] >= 0) (void)!::write(g_stop_pipe[1], &c, 1);
}
#endif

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
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif

    const bool key_inline = ap.given("--api-key");
    const bool key_from_file = ap.given("--api-key-file");
    if (key_inline && key_from_file) {
        std::cerr << "seppia serve: error: pass --api-key or --api-key-file, not both\n";
        return 2;
    }
    std::string api_key = f.api_key;
    if (key_from_file) {
        try {
            api_key = os::read_text(f.api_key_file);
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

    try {
        const Options options = build_engine_options(ap, f.engine);
        if (options.model_path.empty()) {
            std::cerr << ap.usage() << "seppia serve: error: MODEL path is required\n";
            return 2;
        }
        if (f.engine.gpu_plan) return run_gpu_plan_dry_run(options, false);

        const auto t_start = std::chrono::steady_clock::now();
        const text::ChatFormat fmt = models::load_chat_format(options.model_path);
        std::unique_ptr<Engine> engine;
        {
            const std::string load_label =
                !f.model_id.empty() ? f.model_id : options.model_path.stem().string();
            LoadProgressHud loader(!f.no_banner && os::is_tty_stdout(), load_label);
            engine = open_engine(options);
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
        srv_opts.model_id = f.model_id;
        const sampling::Defaults model_sampling = sampling::load(options.model_path);
        srv_opts.sampling = model_sampling.values;
        if (ap.given("--temperature")) srv_opts.sampling.temperature = static_cast<float>(f.temperature);
        if (ap.given("--top-p")) srv_opts.sampling.top_p = static_cast<float>(f.top_p);
        if (ap.given("--top-k")) {
            srv_opts.sampling.top_k = f.top_k > 0 ? std::optional<int>(f.top_k) : std::nullopt;
        }
        if (ap.given("--min-p")) srv_opts.sampling.min_p = static_cast<float>(f.min_p);
        if (ap.given("--presence-penalty")) {
            srv_opts.sampling.presence_penalty = static_cast<float>(f.presence_penalty);
        }
        if (ap.given("--frequency-penalty")) {
            srv_opts.sampling.frequency_penalty = static_cast<float>(f.frequency_penalty);
        }
        if (ap.given("--repeat-penalty")) {
            srv_opts.sampling.repeat_penalty = static_cast<float>(f.repeat_penalty);
        }
        if (ap.given("--repeat-last-n")) srv_opts.sampling.repeat_last_n = f.repeat_last_n;
        const bool cli_sampling = ap.given("--temperature") || ap.given("--top-p") || ap.given("--top-k") ||
                                  ap.given("--min-p") || ap.given("--presence-penalty") ||
                                  ap.given("--frequency-penalty") || ap.given("--repeat-penalty") ||
                                  ap.given("--repeat-last-n");
        srv_opts.images.enabled = engine->has_vision();
        srv_opts.images.limits.max_tokens = f.image_max_tokens;
        srv_opts.images.limits.tile_px = engine->vision_tile_px();
        srv_opts.images.max_images = f.max_images;
        srv_opts.images.max_total_tokens = f.max_image_tokens;

        serve::Server server(*engine, fmt, srv_opts);
        if (!server.bind(f.host, f.port)) {
            log::error("cannot bind " + f.host + ":" + std::to_string(f.port));
            return 1;
        }
#ifdef _WIN32
        g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (g_stop_event == nullptr) throw std::runtime_error("CreateEventW() failed");
#else
        if (::pipe(g_stop_pipe) != 0) throw std::runtime_error("pipe() failed");
#endif
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);

        LiveStats stats = engine->live_stats();
        if (!server.model_id().empty()) stats.model_id = server.model_id();
        if (stats.ready_s <= 0.0) {
            stats.ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        }
        const std::string url = "http://" + f.host + ":" + std::to_string(server.port());
        const bool use_hud = f.hud && os::is_tty_stdout();
        if (!f.no_banner && !use_hud) print_banner(stats, url, has_colour());

        Hud panel;
        if (f.hud && !os::is_tty_stdout()) {
            log::warn("--hud needs a terminal; falling back to per-request log lines");
        } else if (f.hud) {
            Engine* engine_ptr = engine.get();
            const std::string key_mode = api_key.empty() ? "none" : "required";
            const bool schema_on = (so_lower == "on");
            const std::string hud_model_id = f.model_id;
            panel.start(
                [engine_ptr, url, key_mode, schema_on, hud_model_id](HudState& st) {
                    st.stats = engine_ptr->live_stats();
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
            log::info("API key required on /v1/* routes");
        }
        log::info("sampling defaults (" + std::string(sampling::label(model_sampling.origin)) +
                  (cli_sampling ? " + CLI flags" : "") + "): " + sampling::describe(srv_opts.sampling));

        bool listened = true;
        std::thread listener([&] {
            listened = server.listen();
            on_signal(0);
        });

#ifdef _WIN32
        (void)WaitForSingleObject(g_stop_event, INFINITE);
        server.stop();
        listener.join();
        CloseHandle(g_stop_event);
        g_stop_event = nullptr;
#else
        char ch = 0;
        while (::read(g_stop_pipe[0], &ch, 1) < 0 && errno == EINTR) {
        }
        server.stop();
        listener.join();
        ::close(g_stop_pipe[0]);
        ::close(g_stop_pipe[1]);
        g_stop_pipe[0] = g_stop_pipe[1] = -1;
#endif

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

}
