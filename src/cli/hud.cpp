#include "cli/hud.h"

#include "cli/sfumato_ui.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "seppia/draft.h"
#include "seppia/kv.h"
#include "serve/i18n.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>

namespace seppia::cli {
namespace {

constexpr int k_bar_width = 24;
constexpr std::size_t k_history = 64;
constexpr std::size_t k_pending_cap = 32;
constexpr std::size_t k_message_rows = 4;

std::string_view field(std::string_view fields, std::string_view key) {
    std::size_t at = 0;
    while (at < fields.size()) {
        const std::size_t eq = fields.find('=', at);
        if (eq == std::string_view::npos) return {};
        const std::string_view name = fields.substr(at, eq - at);
        std::size_t end = fields.find(' ', eq + 1);
        if (end == std::string_view::npos) end = fields.size();
        if (name == key) return fields.substr(eq + 1, end - eq - 1);
        at = end + 1;
    }
    return {};
}

std::string_view field_tail(std::string_view fields, std::string_view key) {
    std::size_t at = 0;
    while (at < fields.size()) {
        const std::size_t eq = fields.find('=', at);
        if (eq == std::string_view::npos) return {};
        const std::string_view name = fields.substr(at, eq - at);
        if (name == key) return fields.substr(eq + 1);
        const std::size_t sp = fields.find(' ', eq + 1);
        if (sp == std::string_view::npos) return {};
        at = sp + 1;
    }
    return {};
}

double field_f64(std::string_view fields, std::string_view key) {
    const std::string_view raw = field(fields, key);
    if (raw.empty()) return 0.0;
    try {
        return std::stod(std::string(raw));
    } catch (...) {
        return 0.0;
    }
}

int field_int(std::string_view fields, std::string_view key) {
    const std::string_view raw = field(fields, key);
    if (raw.empty()) return 0;
    int out = 0;
    const auto res = std::from_chars(raw.data(), raw.data() + raw.size(), out);
    return res.ec == std::errc() ? out : 0;
}

float ratio_f32(double value, double total) {
    if (total <= 0.0) return 0.0f;
    return static_cast<float>(std::clamp(value / total, 0.0, 1.0));
}

void tint(std::string& out, bool color, std::string_view code, std::string_view text) {
    if (color) out += code;
    out += text;
    if (color) out += palette::reset;
}

void append_sep(std::string& out, bool color) {
    if (color) {
        out += ' ';
        out += palette::smoke600;
        out += "\xc2\xb7";
        out += palette::reset;
        out += ' ';
    } else {
        out += " | ";
    }
}

void append_line(std::string& out, std::string_view line, int term_cols) {
    if (term_cols > 0) {
        out += clip_ansi(line, term_cols);
    } else {
        out += line;
    }
    out += '\n';
}

std::string_view finish_tint(std::string_view finish) {
    if (finish == "stop" || finish == "tool_calls" || finish == "end_turn") return palette::ok;
    if (finish == "length") return palette::warn;
    return palette::err;
}

std::string format_header_line(const HudState& state, bool color) {
    const LiveStats& s = state.stats;
    std::string line = " ";
    line += color ? std::string(palette::sfumato_mark) : std::string(".:=#");
    line += ' ';
    tint(line, color, palette::bone_bold, "seppia");
    line += "  ";
    tint(line, color, palette::bone100, s.model_id);
    append_sep(line, color);
    tint(line, color, palette::smoke300, short_gpu_name(s.gpu_name));
    if (!state.url.empty()) {
        append_sep(line, color);
        tint(line, color, palette::smoke300, state.url);
    }
    return line;
}

std::string format_vram_line(const HudState& state, bool color) {
    const LiveStats& s = state.stats;
    const serve::telemetry::GpuMetrics& g = state.tel.gpu;
    char buf[160];
    std::string line = " ";
    tint(line, color, palette::smoke500, "vram     ");
    line += ' ';
    line += sfumato_bar(ratio_f32(static_cast<double>(s.vram_used_bytes),
                                  static_cast<double>(s.vram_total_bytes)),
                        k_bar_width, color);
    line += "   ";
    std::snprintf(buf, sizeof(buf), "%s / %s GB",
                  gib_number(static_cast<double>(s.vram_used_bytes)).c_str(),
                  gib_number(static_cast<double>(s.vram_total_bytes)).c_str());
    tint(line, color, palette::bone100, buf);
    append_sep(line, color);
    std::snprintf(buf, sizeof(buf), "util %d%%", g.util_pct.value_or(0));
    tint(line, color, palette::smoke400, buf);
    append_sep(line, color);
    std::snprintf(buf, sizeof(buf), "%.0f/%.0f W", g.power_w.value_or(0.0),
                  g.power_limit_w.value_or(0.0));
    tint(line, color, palette::smoke400, buf);
    append_sep(line, color);
    std::snprintf(buf, sizeof(buf), color ? "%d \xc2\xb0" "C" : "%d C", g.temp_c.value_or(0));
    tint(line, color, palette::smoke400, buf);
    return line;
}

std::string format_ram_line(const HudState& state, bool color) {
    const serve::telemetry::SystemMetrics& sys = state.tel.system;
    char buf[160];
    std::string line = " ";
    tint(line, color, palette::smoke500, "ram      ");
    line += ' ';
    line += sfumato_bar(ratio_f32(static_cast<double>(sys.ram_used_bytes),
                                  static_cast<double>(sys.ram_total_bytes)),
                        k_bar_width, color);
    line += "   ";
    std::snprintf(buf, sizeof(buf), "%s / %s GB",
                  gib_number(static_cast<double>(sys.ram_used_bytes)).c_str(),
                  gib_number(static_cast<double>(sys.ram_total_bytes)).c_str());
    tint(line, color, palette::bone100, buf);
    append_sep(line, color);
    std::snprintf(buf, sizeof(buf), "cpu %.0f%%", sys.cpu_pct.value_or(0.0));
    tint(line, color, palette::smoke400, buf);
    append_sep(line, color);
    std::snprintf(buf, sizeof(buf), "swap %s GB",
                  gib_number(static_cast<double>(sys.swap_used_bytes)).c_str());
    tint(line, color, palette::smoke400, buf);
    return line;
}

std::string format_ctx_line(const HudState& state, bool color) {
    const LiveStats& s = state.stats;
    std::string line = " ";
    tint(line, color, palette::smoke500, "ctx      ");
    line += ' ';
    line += sfumato_bar(ratio_f32(static_cast<double>(s.used_ctx_tokens),
                                  static_cast<double>(std::max(s.max_ctx_tokens, 1))),
                        k_bar_width, color);
    line += "   ";
    tint(line, color, palette::bone100,
         format_commas(s.used_ctx_tokens) + " / " + format_commas(s.max_ctx_tokens) + " tok");
    append_sep(line, color);
    tint(line, color, palette::smoke400, "kv " + std::string(kv::name_of(s.kv_format)));
    const std::string prec = strip_kv_token(s.precision_name);
    if (!prec.empty()) {
        append_sep(line, color);
        tint(line, color, palette::smoke400, prec);
    }
    return line;
}

std::string format_draft_line(const HudState& state, bool color) {
    const LiveStats& s = state.stats;
    char up_buf[32];
    std::snprintf(up_buf, sizeof(up_buf), "up %.0fs", s.ready_s);
    std::string line = " ";
    tint(line, color, palette::smoke500, "draft    ");
    line += ' ';
    tint(line, color, palette::bone100, draft::name_of(s.drafter));
    append_sep(line, color);
    tint(line, color, palette::smoke400, "key " + state.key_mode);
    append_sep(line, color);
    tint(line, color, palette::smoke400,
         state.structured_outputs ? std::string_view("schema on") : std::string_view("schema off"));
    append_sep(line, color);
    tint(line, color, palette::smoke400, up_buf);
    return line;
}

std::string format_status_line(const HudState& state, bool color) {
    const serve::HudLabels& lbl = serve::hud_labels(state.lang);
    char buf[128];
    std::string line = " ";
    line += color ? std::string(palette::sfumato_mark) : std::string(".:=#");
    line += ' ';

    if (!state.in_flight.active) {
        std::string idle_pad(lbl.idle);
        if (idle_pad.size() < 10) idle_pad.append(10 - idle_pad.size(), ' ');
        else idle_pad += ' ';
        tint(line, color, palette::smoke500, idle_pad);
        tint(line, color, palette::smoke500, lbl.waiting);
        return line;
    }

    const HudInFlight& f = state.in_flight;
    if (!f.prefilled) {
        std::string pre_pad(lbl.prefill);
        if (pre_pad.size() < 10) pre_pad.append(10 - pre_pad.size(), ' ');
        else pre_pad += ' ';
        tint(line, color, palette::bone100, pre_pad);
        const bool has_exact = f.prefill_total > 0;
        const bool has_est = !has_exact && f.rate_tok_s > 0.0 && f.prompt_tokens > 0;
        double frac = 0.0;
        if (has_exact) {
            frac = std::clamp(static_cast<double>(f.prefill_done) /
                                  static_cast<double>(f.prefill_total),
                              0.0, 1.0);
            line += sfumato_bar(static_cast<float>(frac), k_bar_width, color);
        } else if (has_est) {
            frac = std::clamp((f.elapsed_s * f.rate_tok_s) /
                                  static_cast<double>(f.prompt_tokens),
                              0.0, 0.99);
            line += sfumato_bar(static_cast<float>(frac), k_bar_width, color);
        } else {
            line += sfumato_wave_bar(f.elapsed_s, k_bar_width, color);
        }
        line += "   ";
        if (has_exact) {
            tint(line, color, palette::smoke300,
                 format_commas(f.prefill_done) + " / " + format_commas(f.prefill_total) +
                     " tok");
        } else if (f.reused_tokens > 0) {
            tint(line, color, palette::smoke300,
                 std::string(lbl.cache) + " " + format_commas(f.reused_tokens) + " / " +
                     format_commas(f.prompt_tokens));
        } else {
            tint(line, color, palette::smoke300, format_commas(f.prompt_tokens) + " tok");
        }
        if (has_exact || has_est) {
            append_sep(line, color);
            std::snprintf(buf, sizeof(buf), has_exact ? "%.0f%%" : "~%.0f%% est", 100.0 * frac);
            tint(line, color, has_exact ? palette::bone100 : palette::smoke400, buf);
        }
        append_sep(line, color);
        std::snprintf(buf, sizeof(buf), "%.1f s", f.elapsed_s);
        tint(line, color, palette::bone100, buf);
        return line;
    }

    const double decode_s = std::max(f.elapsed_s - f.prefill_s, 0.001);
    const double tok_s = static_cast<double>(f.generated_tokens) / decode_s;
    std::string dec_pad(lbl.decode);
    if (dec_pad.size() < 10) dec_pad.append(10 - dec_pad.size(), ' ');
    else dec_pad += ' ';
    tint(line, color, palette::bone100, dec_pad);
    std::snprintf(buf, sizeof(buf), "%d tok", f.generated_tokens);
    tint(line, color, palette::bone100, buf);
    append_sep(line, color);
    std::snprintf(buf, sizeof(buf), "%.0f tok/s", tok_s);
    tint(line, color, palette::bone100, buf);
    append_sep(line, color);
    std::snprintf(buf, sizeof(buf), "%.1f s", f.elapsed_s);
    tint(line, color, palette::smoke400, buf);
    if (f.reused_tokens > 0) {
        append_sep(line, color);
        tint(line, color, palette::smoke500,
             std::string(lbl.cache) + " " + format_commas(f.reused_tokens) + " / " +
                 format_commas(f.prompt_tokens));
    }
    return line;
}

std::string format_request_line(const HudRequest& r, bool color) {
    char tbuf[32];
    char pbuf[64];
    char dbuf[96];
    std::snprintf(tbuf, sizeof(tbuf), " %-13s", r.time.c_str());
    std::snprintf(pbuf, sizeof(pbuf), " %7d %9d", r.prompt_tokens, r.prefilled_tokens);
    std::snprintf(dbuf, sizeof(dbuf), " %7d %8.1f %7.2f %6.2f  ", r.completion_tokens, r.tok_s,
                  r.accept, r.ttft_s);
    std::string line;
    tint(line, color, palette::smoke400, tbuf);
    tint(line, color, palette::smoke300, pbuf);
    tint(line, color, palette::bone100, dbuf);
    tint(line, color, finish_tint(r.finish), r.finish);
    return line;
}

std::string format_message_line(const HudMessage& m, bool color) {
    std::string line = " ";
    tint(line, color, palette::smoke600, m.time);
    line += "  ";
    const std::string body = m.text.size() > 92 ? m.text.substr(0, 89) + "..." : m.text;
    std::string_view code = palette::smoke500;
    if (m.level == "error") code = palette::err;
    else if (m.level == "warn") code = palette::warn;
    tint(line, color, code, body);
    return line;
}

std::string format_footer_line(const HudState& state, bool color) {
    const serve::HudLabels& lbl = serve::hud_labels(state.lang);
    const double pct = state.total > 0 ? 100.0 * static_cast<double>(state.truncated) /
                                             static_cast<double>(state.total)
                                       : 0.0;
    char buf[160];
    std::string line = " ";
    std::snprintf(buf, sizeof(buf), "%zu %.*s", state.total, static_cast<int>(lbl.requests.size()),
                  lbl.requests.data());
    tint(line, color, palette::smoke400, buf);
    append_sep(line, color);
    std::snprintf(buf, sizeof(buf), "%.*s %.0f tok/s", static_cast<int>(lbl.median.size()),
                  lbl.median.data(), state.median_tok_s);
    tint(line, color, palette::smoke400, buf);
    append_sep(line, color);
    std::snprintf(buf, sizeof(buf), "%.*s %zu (%.0f%%)", static_cast<int>(lbl.truncated.size()),
                  lbl.truncated.data(), state.truncated, pct);
    tint(line, color, state.truncated > 0 ? palette::warn : palette::smoke500, buf);
    append_sep(line, color);
    std::snprintf(buf, sizeof(buf), "%.*s %zu", static_cast<int>(lbl.cancelled.size()),
                  lbl.cancelled.data(), state.cancelled);
    tint(line, color, state.cancelled > 0 ? palette::err : palette::smoke500, buf);
    return line;
}

}

std::string format_hud(const HudState& state, bool color, std::size_t rows, int term_cols) {
    std::string out;
    out.reserve(2048);

    append_line(out, format_header_line(state, color), term_cols);
    append_line(out, format_vram_line(state, color), term_cols);
    append_line(out, format_ram_line(state, color), term_cols);
    append_line(out, format_ctx_line(state, color), term_cols);
    append_line(out, format_draft_line(state, color), term_cols);
    out += '\n';
    append_line(out, format_status_line(state, color), term_cols);
    out += '\n';

    std::string tbl_hdr;
    const serve::HudLabels& lbl = serve::hud_labels(state.lang);
    if (state.lang.empty() || state.lang == "en") {
        tint(tbl_hdr, color, palette::smoke500,
             " time           prompt   prefill     out    tok/s  accept   ttft  finish");
    } else {
        std::string row = " " + std::string(lbl.time) + "   " + std::string(lbl.prompt) + "   " +
                          std::string(lbl.prefill) + "   " + std::string(lbl.out) + "   tok/s   " +
                          std::string(lbl.accept) + "   " + std::string(lbl.ttft) + "   " +
                          std::string(lbl.finish);
        tint(tbl_hdr, color, palette::smoke500, row);
    }
    append_line(out, tbl_hdr, term_cols);

    const std::size_t shown = std::min(rows, state.recent.size());
    for (std::size_t i = state.recent.size() - shown; i < state.recent.size(); ++i) {
        append_line(out, format_request_line(state.recent[i], color), term_cols);
    }
    for (std::size_t i = shown; i < rows; ++i) out += '\n';

    const std::size_t msg_shown = std::min(state.messages.size(), k_message_rows);
    for (std::size_t mi = state.messages.size() - msg_shown; mi < state.messages.size(); ++mi) {
        append_line(out, format_message_line(state.messages[mi], color), term_cols);
    }
    for (std::size_t mi = msg_shown; mi < k_message_rows; ++mi) out += '\n';

    append_line(out, format_footer_line(state, color), term_cols);
    return out;
}

void HudTracker::note_accept(double accept) { last_accept_ = accept; }

void HudTracker::reset_in_flight() {
    state_.in_flight = HudInFlight{};
    state_.in_flight.rate_tok_s = rate_tok_s_;
}

void HudTracker::tick(double elapsed_s) {
    if (state_.in_flight.active) state_.in_flight.elapsed_s = elapsed_s;
}

void HudTracker::feed(std::string_view word, std::string_view fields) {
    if (word == "start") {
        reset_in_flight();
        state_.in_flight.active = true;
        state_.in_flight.prompt_tokens = field_int(fields, "prompt");
        prefill_mark_s_ = 0.0;
        return;
    }

    if (word == "prefill") {
        if (!state_.in_flight.active) return;
        state_.in_flight.prefill_done = field_int(fields, "done");
        state_.in_flight.prefill_total = field_int(fields, "total");
        return;
    }
    if (word == "prefilled") {
        state_.in_flight.prefilled = true;
        state_.in_flight.reused_tokens = field_int(fields, "reused");
        state_.in_flight.prefill_s = state_.in_flight.elapsed_s;
        prefill_mark_s_ = state_.in_flight.elapsed_s;
        return;
    }

    if (word == "decode") {
        state_.in_flight.generated_tokens = field_int(fields, "generated");
        return;
    }

    if (word == "cancel") {
        ++state_.cancelled;
        reset_in_flight();
        return;
    }

    if (word == "request") {
        Pending p;
        p.reused = field_int(fields, "reused");
        p.prefilled = field_int(fields, "prefilled");
        p.prefill_s = field_f64(fields, "prefill_s");
        if (p.prefilled > 0 && p.prefill_s > 0.05) {
            const double rate = static_cast<double>(p.prefilled) / p.prefill_s;
            rate_tok_s_ = rate_tok_s_ > 0.0 ? 0.5 * rate_tok_s_ + 0.5 * rate : rate;
            state_.in_flight.rate_tok_s = rate_tok_s_;
        }

        const std::string id(field(fields, "id"));
        for (std::size_t i = state_.recent.size(); i-- > 0;) {
            if (state_.recent[i].id != id) continue;
            state_.recent[i].reused_tokens = p.reused;
            state_.recent[i].prefilled_tokens = p.prefilled;
            state_.recent[i].prefill_s = p.prefill_s;
            return;
        }
        if (pending_.size() >= k_pending_cap) pending_.clear();
        pending_[id] = p;
        return;
    }

    if (word != "chat") return;

    HudRequest r;
    r.id = std::string(field(fields, "id"));
    r.time = os::local_time_hms_ms();
    r.prompt_tokens = field_int(fields, "prompt");
    r.completion_tokens = field_int(fields, "completion");
    r.tok_s = field_f64(fields, "tok_s");
    r.ttft_s = field_f64(fields, "ttft_s");
    const std::string_view finish = field(fields, "finish");
    r.finish = finish.empty() ? "none" : std::string(finish);
    r.accept = last_accept_;

    const auto it = pending_.find(r.id);
    if (it != pending_.end()) {
        r.reused_tokens = it->second.reused;
        r.prefilled_tokens = it->second.prefilled;
        r.prefill_s = it->second.prefill_s;
        pending_.erase(it);
    }

    ++state_.total;
    if (r.finish == "length") ++state_.truncated;
    if (r.tok_s > 0.0) {
        speeds_.push_back(r.tok_s);
        std::vector<double> sorted = speeds_;
        std::sort(sorted.begin(), sorted.end());
        state_.median_tok_s = sorted[sorted.size() / 2];
    }
    state_.recent.push_back(std::move(r));
    if (state_.recent.size() > k_history) state_.recent.erase(state_.recent.begin());
    reset_in_flight();
}

struct LoadProgressHud::Impl {
    std::string default_label;
    std::string label;
    int done = 0;
    int total = 0;
    bool color = false;
    bool painted = false;
    std::atomic<bool> stop_flag{false};
    std::mutex mu;
    std::condition_variable cv;
    std::thread painter;
    std::chrono::steady_clock::time_point stage_start = std::chrono::steady_clock::now();

    void note_progress(std::string_view word, std::string_view fields) {
        if (word != "load") return;
        std::lock_guard<std::mutex> lk(mu);
        const int next_done = field_int(fields, "done");
        const int next_total = field_int(fields, "total");
        const std::string_view raw_label = field_tail(fields, "label");
        std::string next_label =
            (raw_label.empty() || raw_label == "weights")
                ? (default_label.empty() ? std::string(raw_label) : default_label)
                : std::string(raw_label);
        if (next_label != label || (next_total > 0) != (total > 0)) {
            stage_start = std::chrono::steady_clock::now();
        }
        done = next_done;
        total = next_total;
        label = std::move(next_label);
        cv.notify_one();
    }

    void paint() {
        int cur_done = 0;
        int cur_total = 0;
        std::string cur_label;
        double elapsed_s = 0.0;
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_done = done;
            cur_total = total;
            cur_label = label.empty() ? default_label : label;
            elapsed_s = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - stage_start)
                            .count();
        }
        std::string line = format_load_line(cur_done, cur_total, elapsed_s, cur_label, color);
        const int cols = os::terminal_cols();
        if (cols > 0) line = clip_ansi(line, cols);

        std::string out;
        if (!painted && color) out += "\x1b[?25l";
        out += '\r';
        out += line;
        out += "\x1b[K";
        painted = true;
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fflush(stdout);
    }
};

LoadProgressHud::LoadProgressHud(bool enabled, std::string default_label) {
    if (!enabled) return;
    impl_ = std::make_unique<Impl>();
    impl_->default_label = std::move(default_label);
    impl_->label = impl_->default_label;
    impl_->color = has_colour();

    Impl* impl = impl_.get();
    log::set_sink([impl](std::string_view word, std::string_view fields) {
        impl->note_progress(word, fields);
    });
    log::set_console_echo(false);
    perf::set_console_echo(false);
    impl_->painter = std::thread([impl] {
        while (!impl->stop_flag.load()) {
            impl->paint();
            std::unique_lock<std::mutex> lk(impl->mu);
            impl->cv.wait_for(lk, std::chrono::milliseconds(100));
        }
    });
}

LoadProgressHud::~LoadProgressHud() { stop(); }

void LoadProgressHud::stop() {
    if (!impl_ || !impl_->painter.joinable()) return;
    impl_->stop_flag.store(true);
    impl_->cv.notify_all();
    impl_->painter.join();
    log::set_sink(nullptr);
    log::set_console_echo(true);
    perf::set_console_echo(true);
    if (impl_->painted) {
        const std::string_view clear = impl_->color ? "\r\x1b[K\x1b[?25h" : "\r\x1b[K";
        std::fwrite(clear.data(), 1, clear.size(), stdout);
        std::fflush(stdout);
        impl_->painted = false;
    }
}

struct Hud::Impl {
    Refresh refresh;
    std::size_t rows = 8;
    std::size_t painted = 0;
    bool color = true;
    std::atomic<bool> stop_flag{false};
    std::thread painter;
    std::mutex mu;
    std::condition_variable cv;
    HudTracker tracker;
    std::chrono::steady_clock::time_point started{};

    void note_perf(const perf::Summary& s) {
        std::lock_guard<std::mutex> lk(mu);
        tracker.note_accept(s.spec_rounds > 0
                                ? static_cast<double>(s.spec_accepted_tokens + s.spec_rounds) /
                                      static_cast<double>(s.spec_rounds)
                                : 0.0);
    }

    void note_log(std::string_view word, std::string_view fields) {
        std::lock_guard<std::mutex> lk(mu);
        if (word == "start") started = std::chrono::steady_clock::now();
        if (word == "prefill" || word == "prefilled" || word == "decode") {
            tracker.tick(std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                             .count());
        }
        tracker.feed(word, fields);
        cv.notify_one();
    }

    static bool is_structured(std::string_view message) {
        for (const std::string_view w : {"start ", "request ", "chat ", "cancel "}) {
            if (message.starts_with(w)) return true;
        }
        return false;
    }

    void collect_messages() {
        std::vector<HudMessage> picked;
        for (const log::Entry& e : log::recent(128)) {
            if (e.level == "info" && is_structured(e.message)) continue;
            picked.push_back({e.time, e.level, e.message});
        }
        if (picked.size() > k_message_rows) {
            picked.erase(picked.begin(),
                         picked.end() - static_cast<std::ptrdiff_t>(k_message_rows));
        }
        tracker.state().messages = std::move(picked);
    }

    bool paint() {
        HudState snapshot;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (refresh) refresh(tracker.state());
            collect_messages();
            if (tracker.state().in_flight.active) {
                tracker.tick(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                        .count());
            }
            snapshot = tracker.state();
        }
        const std::string frame = format_hud(snapshot, color, rows, os::terminal_cols());

        std::string out;
        if (painted > 0) {
            char up[32];
            std::snprintf(up, sizeof(up), "\x1b[%zuA\r", painted);
            out += up;
        } else if (color) {
            out += "\x1b[?25l";
        }
        std::size_t lines = 0;
        std::size_t start_at = 0;
        for (std::size_t i = 0; i < frame.size(); ++i) {
            if (frame[i] != '\n') continue;
            out.append(frame, start_at, i - start_at);
            out += "\x1b[K\n";
            ++lines;
            start_at = i + 1;
        }
        painted = lines;
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fflush(stdout);
        return snapshot.in_flight.active && !snapshot.in_flight.prefilled;
    }
};

Hud::Hud() : impl_(std::make_unique<Impl>()) {}

Hud::~Hud() { stop(); }

void Hud::start(Refresh refresh, std::size_t rows) {
    impl_->refresh = std::move(refresh);
    impl_->rows = rows;
    impl_->color = has_colour();

    Impl* impl = impl_.get();
    log::set_sink([impl](std::string_view word, std::string_view fields) {
        impl->note_log(word, fields);
    });
    log::set_console_echo(false);
    perf::set_sink([impl](const perf::Summary& s) { impl->note_perf(s); });
    perf::set_console_echo(false);

    impl_->painter = std::thread([impl] {
        while (!impl->stop_flag.load()) {
            const bool fast = impl->paint();
            std::unique_lock<std::mutex> lk(impl->mu);
            impl->cv.wait_for(lk, std::chrono::milliseconds(fast ? 100 : 500));
        }
    });
}

void Hud::stop() {
    if (!impl_ || !impl_->painter.joinable()) return;
    impl_->stop_flag.store(true);
    impl_->cv.notify_all();
    impl_->painter.join();
    log::set_sink(nullptr);
    log::set_console_echo(true);
    perf::set_sink(nullptr);
    perf::set_console_echo(true);
    if (impl_->painted > 0 && impl_->color) {
        constexpr std::string_view k_show_cursor = "\x1b[?25h";
        std::fwrite(k_show_cursor.data(), 1, k_show_cursor.size(), stdout);
        std::fflush(stdout);
    }
}

}
