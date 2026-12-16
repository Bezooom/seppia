#include "cli/banner.h"
#include "cli/hud.h"
#include "cli/sfumato_ui.h"
#include "core/log.h"
#include "seppia/draft.h"
#include "test_support.h"

#include <string>
#include <string_view>

namespace {

using namespace seppia;

int visible_cols(std::string_view text) {
    int cols = 0;
    for (std::size_t i = 0; i < text.size();) {
        if (text[i] == '\x1b' && i + 1 < text.size() && text[i + 1] == '[') {
            i += 2;
            while (i < text.size() && !(text[i] >= '@' && text[i] <= '~')) ++i;
            if (i < text.size()) ++i;
            continue;
        }
        const unsigned char lead = static_cast<unsigned char>(text[i]);
        std::size_t len = 1;
        if ((lead & 0xE0) == 0xC0) len = 2;
        else if ((lead & 0xF0) == 0xE0) len = 3;
        else if ((lead & 0xF8) == 0xF0) len = 4;
        i += std::min(len, text.size() - i);
        ++cols;
    }
    return cols;
}

cli::HudState make_state() {
    cli::HudState st;
    st.stats.model_id = "qwen4-35b-a3b";
    st.stats.gpu_name = "NVIDIA GeForce RTX 4090";
    st.stats.gpu_cc = 89;
    st.stats.vram_used_bytes = std::size_t{20} << 30;
    st.stats.vram_total_bytes = std::size_t{24} << 30;
    st.stats.used_ctx_tokens = 12480;
    st.stats.max_ctx_tokens = 196608;
    st.stats.kv_format = kv::Format::seal2;
    st.stats.precision_name = "int8 / iq4_xs";
    st.stats.drafter = draft::Kind::dflash2;
    st.stats.ready_s = 12.4;
    st.tel.gpu.util_pct = 62;
    st.tel.gpu.power_w = 287.0;
    st.tel.gpu.power_limit_w = 450.0;
    st.tel.gpu.temp_c = 64;
    st.tel.system.ram_used_bytes = std::size_t{28} << 30;
    st.tel.system.ram_total_bytes = std::size_t{64} << 30;
    st.tel.system.cpu_pct = 14.0;
    st.url = "http://0.0.0.0:8080";
    st.key_mode = "required";
    return st;
}

bool is_pure_ascii(std::string_view text) {
    for (const char c : text) {
        if (static_cast<unsigned char>(c) >= 0x80) return false;
    }
    return true;
}

void test_sfumato_bar_and_wave() {
    const std::string empty_ascii = cli::sfumato_bar(0.0f, 16, false);
    SEPPIA_TEST_EQ(empty_ascii, std::string(16, '.'));

    const std::string full_ascii = cli::sfumato_bar(1.0f, 16, false);
    SEPPIA_TEST_EQ(full_ascii, std::string(16, '#'));

    const std::string mid_ascii = cli::sfumato_bar(0.5f, 24, false);
    SEPPIA_TEST_EQ(visible_cols(mid_ascii), 24);
    SEPPIA_TEST_CHECK(mid_ascii.find('#') != std::string::npos);
    SEPPIA_TEST_CHECK(mid_ascii.find('.') != std::string::npos);

    const std::string mid_col = cli::sfumato_bar(0.5f, 24, true);
    SEPPIA_TEST_EQ(visible_cols(mid_col), 24);
    SEPPIA_TEST_CHECK(mid_col.find("\x1b[") != std::string::npos);
    SEPPIA_TEST_CHECK(mid_col.find("\xe2\x96\x88") != std::string::npos);
    SEPPIA_TEST_CHECK(mid_col.find("\xc2\xb7") != std::string::npos);

    SEPPIA_TEST_EQ(cli::sfumato_bar(-2.0f, 8, false), std::string(8, '.'));
    SEPPIA_TEST_EQ(cli::sfumato_bar(5.0f, 8, false), std::string(8, '#'));
    SEPPIA_TEST_EQ(cli::sfumato_bar(0.5f, 0, true), std::string{});

    const std::string w0 = cli::sfumato_wave_bar(0.0, 24, true);
    const std::string w1 = cli::sfumato_wave_bar(0.8, 24, true);
    SEPPIA_TEST_EQ(visible_cols(w0), 24);
    SEPPIA_TEST_EQ(visible_cols(w1), 24);
    SEPPIA_TEST_CHECK(w0 != w1);
    SEPPIA_TEST_EQ(visible_cols(cli::sfumato_wave_bar(0.5, 24, false)), 24);
}

void test_bayer_and_clip_ansi() {
    for (int r = 0; r < cli::k_mark_rows + 1; ++r) {
        SEPPIA_TEST_EQ(visible_cols(cli::bayer_row(r, true)), 15);
        SEPPIA_TEST_EQ(visible_cols(cli::bayer_row(r, false)), 15);
        SEPPIA_TEST_CHECK(cli::bayer_row(r, false).find("\x1b[") == std::string::npos);
    }

    const std::string colored =
        std::string(cli::palette::sfumato_mark) + " " + std::string(cli::palette::bone100) +
        "hello world" + std::string(cli::palette::reset);
    const std::string clipped = cli::clip_ansi(colored, 8);
    SEPPIA_TEST_EQ(visible_cols(clipped), 8);
    SEPPIA_TEST_CHECK(clipped.ends_with(cli::palette::reset));

    const std::string unclipped = cli::clip_ansi(colored, 80);
    SEPPIA_TEST_EQ(visible_cols(unclipped), visible_cols(colored));
    SEPPIA_TEST_EQ(cli::clip_ansi(colored, 0), std::string{});
}

void test_plain_output_is_pure_ascii() {
    SEPPIA_TEST_CHECK(is_pure_ascii(cli::sfumato_bar(0.5f, 24, false)));
    SEPPIA_TEST_CHECK(is_pure_ascii(cli::sfumato_wave_bar(0.4, 24, false)));
    for (int r = 0; r < cli::k_mark_rows; ++r) {
        SEPPIA_TEST_CHECK(is_pure_ascii(cli::bayer_row(r, false)));
    }
    SEPPIA_TEST_CHECK(is_pure_ascii(cli::format_load_line(28, 40, 1.8, "qwen4-35b-a3b", false, 24)));

    LiveStats stats{};
    stats.model_id = "qwen4-35b-a3b";
    stats.gpu_name = "NVIDIA GeForce RTX 4090";
    stats.vram_total_bytes = std::size_t{24} << 30;
    stats.max_ctx_tokens = 196608;
    stats.kv_format = kv::Format::seal2;
    stats.dense_summary = "int8 / iq4_xs";
    stats.drafter = draft::Kind::dflash2;
    SEPPIA_TEST_CHECK(is_pure_ascii(cli::format_banner(stats, "http://127.0.0.1:8080", false)));
    SEPPIA_TEST_CHECK(is_pure_ascii(cli::format_hud(make_state(), false, 4)));
}

void test_format_load_line() {
    const std::string mid_col =
        cli::format_load_line(28, 40, 1.8, "qwen4-35b-a3b", true, 24);
    SEPPIA_TEST_CHECK(mid_col.find("loading") != std::string::npos);
    SEPPIA_TEST_CHECK(mid_col.find("28/40") != std::string::npos);
    SEPPIA_TEST_CHECK(mid_col.find("layers") != std::string::npos);
    SEPPIA_TEST_CHECK(mid_col.find("1.8 s") != std::string::npos);
    SEPPIA_TEST_CHECK(mid_col.find("/ ~2.6 s") != std::string::npos);
    SEPPIA_TEST_CHECK(mid_col.find("qwen4-35b-a3b") != std::string::npos);
    SEPPIA_TEST_CHECK(mid_col.find("\x1b[") != std::string::npos);

    const std::string done_plain =
        cli::format_load_line(40, 40, 2.6, "qwen4-35b-a3b", false, 24);
    SEPPIA_TEST_CHECK(done_plain.find("\x1b[") == std::string::npos);
    SEPPIA_TEST_CHECK(done_plain.find("40/40 layers") != std::string::npos);
    SEPPIA_TEST_CHECK(done_plain.find("~") == std::string::npos);

    const std::string wave_col =
        cli::format_load_line(0, 0, 0.7, "dflash2 drafter", true, 24);
    SEPPIA_TEST_CHECK(wave_col.find("loading") != std::string::npos);
    SEPPIA_TEST_CHECK(wave_col.find("layers") == std::string::npos);
    SEPPIA_TEST_CHECK(wave_col.find("0.7 s") != std::string::npos);
    SEPPIA_TEST_CHECK(wave_col.find("dflash2 drafter") != std::string::npos);
}

void test_format_banner() {
    LiveStats stats{};
    stats.model_id = "qwen4-35b-a3b";
    stats.gpu_name = "NVIDIA GeForce RTX 4090";
    stats.gpu_cc = 89;
    stats.vram_total_bytes = std::size_t{24} << 30;
    stats.max_ctx_tokens = 196608;
    stats.kv_format = kv::Format::seal2;
    stats.dense_summary = "int8 / iq4_xs";
    stats.drafter = draft::Kind::dflash2;
    stats.ready_s = 2.6;

    const std::string col = cli::format_banner(stats, "http://127.0.0.1:8080", true);
    SEPPIA_TEST_CHECK(col.find("\x1b[") != std::string::npos);
    SEPPIA_TEST_CHECK(col.find("sfumato \xc2\xb7 seppia v") != std::string::npos);
    SEPPIA_TEST_CHECK(col.find("ready in 2.6 s") != std::string::npos);
    SEPPIA_TEST_CHECK(col.find("INT8 / IQ4_XS") != std::string::npos);
    SEPPIA_TEST_CHECK(col.find("kv seal2") != std::string::npos);
    SEPPIA_TEST_CHECK(col.find("RTX 4090 (sm_89, 24.0 GB)") != std::string::npos);
    SEPPIA_TEST_CHECK(col.find("196,608 tok") != std::string::npos);
    SEPPIA_TEST_CHECK(col.find("DFlash2 drafter") != std::string::npos);
    SEPPIA_TEST_CHECK(col.find("http://127.0.0.1:8080") != std::string::npos);
    SEPPIA_TEST_CHECK(col.find("BUSL-1.1 (free < $1M)") != std::string::npos);
    SEPPIA_TEST_CHECK(col.find("enterprise@scrapegraphai.com") != std::string::npos);

    const std::string ascii = cli::format_banner(stats, "http://127.0.0.1:8080", false);
    SEPPIA_TEST_CHECK(ascii.find("\x1b[") == std::string::npos);
    SEPPIA_TEST_CHECK(ascii.find("sfumato - seppia v") != std::string::npos);
    SEPPIA_TEST_CHECK(ascii.find(". : = +###") != std::string::npos);
    SEPPIA_TEST_CHECK(ascii.find("BUSL-1.1 (free < $1M) | enterprise@scrapegraphai.com") != std::string::npos);

    stats.dense_summary = "super_long_quantization_summary_exceeding_twenty_four_cells";
    const std::string elided = cli::format_banner(stats, "http://127.0.0.1:8080", false);
    SEPPIA_TEST_CHECK(elided.find("...") != std::string::npos);
}

void test_layout_and_fields() {
    cli::HudState st = make_state();
    st.recent.push_back(
        {"id-1", "10:42:07.100", 84210, 83960, 250, 360, 0.31, 412.3, 0.16, 2.85, "stop"});
    st.total = 1;
    st.median_tok_s = 412.3;

    const std::string plain = cli::format_hud(st, false, 4);

    SEPPIA_TEST_CHECK(plain.find("qwen4-35b-a3b") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("RTX 4090") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("http://0.0.0.0:8080") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("20.0 / 24.0 GB") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("util 62%") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("287/450 W") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("12,480 / 196,608 tok") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("kv seal2") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("dflash2") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("key required") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("412.3") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("250") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("idle") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("waiting for request") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("stop") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("1 requests") != std::string::npos);

    SEPPIA_TEST_CHECK(plain.find("\x1b[") == std::string::npos);
    const std::string colored = cli::format_hud(st, true, 4);
    SEPPIA_TEST_CHECK(colored.find("\x1b[") != std::string::npos);
    SEPPIA_TEST_CHECK(colored.find(cli::palette::sfumato_mark) != std::string::npos);

    const std::string clipped = cli::format_hud(st, true, 4, 60);
    std::size_t pos = 0;
    while (pos < clipped.size()) {
        const std::size_t nl = clipped.find('\n', pos);
        const std::size_t end = nl == std::string::npos ? clipped.size() : nl;
        SEPPIA_TEST_CHECK(visible_cols(std::string_view(clipped).substr(pos, end - pos)) <= 60);
        pos = end + 1;
    }
}

void test_row_count_is_stable() {
    cli::HudState st = make_state();
    const auto count_lines = [](const std::string& s) {
        std::size_t n = 0;
        for (const char c : s) n += (c == '\n');
        return n;
    };

    const std::size_t empty_lines = count_lines(cli::format_hud(st, false, 6));
    for (int i = 0; i < 20; ++i) {
        st.recent.push_back(
            {"id-n", "10:42:07.100", 1498, 1400, 98, 360, 0.3, 400.0, 0.16, 2.5, "stop"});
    }
    SEPPIA_TEST_EQ(count_lines(cli::format_hud(st, false, 6)), empty_lines);
    SEPPIA_TEST_EQ(count_lines(cli::format_hud(st, false, 12)), empty_lines + 6);
}

void test_truncation_is_surfaced() {
    cli::HudState st = make_state();
    st.total = 66;
    st.truncated = 3;
    st.median_tok_s = 398.0;
    const std::string plain = cli::format_hud(st, false, 2);
    SEPPIA_TEST_CHECK(plain.find("66 requests") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("truncated 3 (5%)") != std::string::npos);

    const std::string colored = cli::format_hud(st, true, 2);
    st.truncated = 0;
    SEPPIA_TEST_CHECK(colored != cli::format_hud(st, true, 2));
}

void test_in_flight_replaces_idle() {
    cli::HudState st = make_state();
    SEPPIA_TEST_CHECK(cli::format_hud(st, false, 2).find("idle") != std::string::npos);

    st.in_flight.active = true;
    st.in_flight.prompt_tokens = 84210;
    st.in_flight.reused_tokens = 80000;
    st.in_flight.elapsed_s = 1.2;
    const std::string prefill_cold = cli::format_hud(st, false, 2);
    SEPPIA_TEST_CHECK(prefill_cold.find("idle") == std::string::npos);
    SEPPIA_TEST_CHECK(prefill_cold.find("prefill") != std::string::npos);
    SEPPIA_TEST_CHECK(prefill_cold.find("cache 80,000 / 84,210") != std::string::npos);
    SEPPIA_TEST_CHECK(prefill_cold.find("1.2 s") != std::string::npos);

    cli::HudState est = st;
    est.in_flight.rate_tok_s = 10000.0;
    est.in_flight.elapsed_s = 4.2;
    const std::string with_bar = cli::format_hud(est, false, 2);
    SEPPIA_TEST_CHECK(with_bar.find("est") != std::string::npos);
    SEPPIA_TEST_CHECK(with_bar.find('#') != std::string::npos);

    est.in_flight.elapsed_s = 9999.0;
    SEPPIA_TEST_CHECK(cli::format_hud(est, false, 2).find("100%") == std::string::npos);

    st.in_flight.prefilled = true;
    st.in_flight.reused_tokens = 84000;
    st.in_flight.generated_tokens = 128;
    st.in_flight.elapsed_s = 3.5;
    st.in_flight.prefill_s = 1.5;
    const std::string decode = cli::format_hud(st, false, 2);
    SEPPIA_TEST_CHECK(decode.find(".:=# prefill") == std::string::npos);
    SEPPIA_TEST_CHECK(decode.find("decode") != std::string::npos);
    SEPPIA_TEST_CHECK(decode.find("128 tok") != std::string::npos);
    SEPPIA_TEST_CHECK(decode.find("64 tok/s") != std::string::npos);
    SEPPIA_TEST_CHECK(decode.find("cache 84,000 / 84,210") != std::string::npos);
}

void test_messages_are_shown_and_tinted() {
    cli::HudState st = make_state();
    st.messages.push_back({"10:42:01.000", "info", "listening on 0.0.0.0:8080"});
    st.messages.push_back({"10:42:09.500", "error", "this server does not take images"});

    const std::string plain = cli::format_hud(st, false, 2);
    SEPPIA_TEST_CHECK(plain.find("listening on 0.0.0.0:8080") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("does not take images") != std::string::npos);

    cli::HudState quiet = make_state();
    SEPPIA_TEST_CHECK(cli::format_hud(st, true, 2) != cli::format_hud(quiet, true, 2));

    const auto count_lines = [](const std::string& text) {
        std::size_t n = 0;
        for (const char c : text) n += (c == '\n');
        return n;
    };
    SEPPIA_TEST_EQ(count_lines(cli::format_hud(st, false, 3)),
                   count_lines(cli::format_hud(quiet, false, 3)));

    cli::HudState many = make_state();
    for (int i = 0; i < 12; ++i) many.messages.push_back({"10:42:01.000", "warn", "noise"});
    SEPPIA_TEST_EQ(count_lines(cli::format_hud(many, false, 3)),
                   count_lines(cli::format_hud(quiet, false, 3)));
}

void test_missing_telemetry_is_not_fatal() {
    cli::HudState st;
    st.url = "http://127.0.0.1:8080";
    const std::string plain = cli::format_hud(st, false, 3);
    SEPPIA_TEST_CHECK(!plain.empty());
    SEPPIA_TEST_CHECK(plain.find("0 requests") != std::string::npos);
}

void test_load_progress_is_sink_only() {
    log::clear_recent();
    int seen_done = 0;
    log::set_sink([&](std::string_view word, std::string_view fields) {
        if (word == "load" && fields.find("done=12") != std::string_view::npos) seen_done = 12;
    });
    log::progress("load", "done=12 total=40 label=weights");
    log::set_sink(nullptr);
    SEPPIA_TEST_EQ(seen_done, 12);
    SEPPIA_TEST_EQ(log::recent(16).size(), std::size_t{0});

    cli::LoadProgressHud disabled(false, "qwen4-35b-a3b");
    disabled.stop();
}

std::string line_with(std::string_view text, std::string_view needle) {
    const std::size_t at = text.find(needle);
    if (at == std::string_view::npos) return {};
    const std::size_t prev = text.rfind('\n', at);
    const std::size_t begin = prev == std::string_view::npos ? 0 : prev + 1;
    std::size_t stop = text.find('\n', at);
    if (stop == std::string_view::npos) stop = text.size();
    return std::string(text.substr(begin, stop - begin));
}

void test_prefill_progress_is_exact() {
    cli::HudTracker t;
    t.feed("start", "id=p1 prompt=100000");
    t.tick(0.5);

    t.feed("prefill", "done=0 total=100000");
    SEPPIA_TEST_EQ(t.state().in_flight.prefill_total, 100000);
    SEPPIA_TEST_EQ(t.state().in_flight.prefill_done, 0);

    t.feed("prefill", "done=25000 total=100000");
    SEPPIA_TEST_EQ(t.state().in_flight.prefill_done, 25000);

    cli::HudState& st = t.state();
    st.url = "http://127.0.0.1:8080";
    const std::string quarter = cli::format_hud(st, false, 2);
    SEPPIA_TEST_CHECK(quarter.find("25%") != std::string::npos);
    SEPPIA_TEST_CHECK(quarter.find("% est") == std::string::npos);
    SEPPIA_TEST_CHECK(quarter.find("~") == std::string::npos);
    SEPPIA_TEST_CHECK(quarter.find("25,000 / 100,000 tok") != std::string::npos);

    t.feed("prefill", "done=100000 total=100000");
    SEPPIA_TEST_CHECK(cli::format_hud(st, false, 2).find("100%") != std::string::npos);

    t.feed("prefilled", "id=p1 reused=0");
    t.feed("decode", "id=p1 generated=4");
    SEPPIA_TEST_CHECK(cli::format_hud(st, false, 2).find("decode") != std::string::npos);

    t.feed("prefill", "done=10 total=20");
    SEPPIA_TEST_EQ(t.state().in_flight.prefill_done, 10);

    t.feed("request", "id=p1 prompt=100000 out=4 finish=stop");
    t.feed("chat", "id=p1 reused=0 prefilled=100000 prefill_s=9.000");
    SEPPIA_TEST_EQ(t.state().in_flight.prefill_total, 0);

    cli::HudTracker idle;
    idle.feed("prefill", "done=5 total=10");
    SEPPIA_TEST_EQ(idle.state().in_flight.prefill_total, 0);
    SEPPIA_TEST_CHECK(!idle.state().in_flight.active);
}

void test_prefill_falls_back_without_progress() {
    cli::HudTracker t;
    t.feed("start", "id=w1 prompt=50000");
    t.tick(1.0);
    cli::HudState& st = t.state();
    st.url = "http://127.0.0.1:8080";
    const std::string row = line_with(cli::format_hud(st, false, 2), "prefill");
    SEPPIA_TEST_CHECK(!row.empty());
    SEPPIA_TEST_CHECK(row.find('%') == std::string::npos);
    SEPPIA_TEST_CHECK(row.find('~') == std::string::npos);
}

void test_events_arrive_out_of_order() {
    cli::HudTracker t;
    t.feed("start", "id=abc prompt=105466");
    SEPPIA_TEST_CHECK(t.state().in_flight.active);
    SEPPIA_TEST_EQ(t.state().in_flight.prompt_tokens, 105466);

    t.feed("prefilled", "id=abc reused=0");
    SEPPIA_TEST_CHECK(t.state().in_flight.prefilled);
    t.feed("decode", "id=abc generated=128");
    SEPPIA_TEST_EQ(t.state().in_flight.generated_tokens, 128);

    t.feed("chat",
           "id=abc prompt=105466 completion=675 finish=tool_calls ttft_s=10.800 tok_s=305.6");
    SEPPIA_TEST_EQ(t.state().recent.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(!t.state().in_flight.active);
    SEPPIA_TEST_EQ(t.state().recent[0].prefilled_tokens, 0);

    t.feed("request", "id=abc reuse=none reused=0 prefilled=105466 prefill_s=10.800");
    SEPPIA_TEST_EQ(t.state().recent[0].prefilled_tokens, 105466);
    SEPPIA_TEST_EQ(t.state().total, std::size_t{1});

    t.feed("start", "id=xyz prompt=2000");
    t.feed("request", "id=xyz reuse=extend reused=1900 prefilled=100 prefill_s=0.020");
    t.feed("chat", "id=xyz prompt=2000 completion=40 finish=stop ttft_s=0.05 tok_s=300.0");
    SEPPIA_TEST_EQ(t.state().recent[1].prefilled_tokens, 100);
    SEPPIA_TEST_EQ(t.state().recent[1].reused_tokens, 1900);

    SEPPIA_TEST_CHECK(t.state().in_flight.rate_tok_s > 0.0);

    t.feed("cancel", "id=xyz");
    SEPPIA_TEST_EQ(t.state().cancelled, std::size_t{1});
}

void test_localized_hud_labels() {
    cli::HudState st = make_state();
    st.lang = "ja";
    const std::string ja_out = cli::format_hud(st, false, 4, 0);
    SEPPIA_TEST_CHECK(ja_out.find("VRAM") != std::string::npos || ja_out.find("vram") != std::string::npos);
    SEPPIA_TEST_CHECK(ja_out.find("tok/s") != std::string::npos);
    SEPPIA_TEST_CHECK(!is_pure_ascii(ja_out));

    st.lang = "fr";
    const std::string fr_out = cli::format_hud(st, false, 4, 0);
    SEPPIA_TEST_CHECK(fr_out.find("inactif") != std::string::npos || fr_out.find("attente") != std::string::npos);
}

}

int main() {
    return seppia::test::run("cli_hud", [] {
        test_sfumato_bar_and_wave();
        test_bayer_and_clip_ansi();
        test_plain_output_is_pure_ascii();
        test_format_load_line();
        test_format_banner();
        test_layout_and_fields();
        test_row_count_is_stable();
        test_truncation_is_surfaced();
        test_in_flight_replaces_idle();
        test_messages_are_shown_and_tinted();
        test_missing_telemetry_is_not_fatal();
        test_load_progress_is_sink_only();
        test_prefill_progress_is_exact();
        test_prefill_falls_back_without_progress();
        test_events_arrive_out_of_order();
        test_localized_hud_labels();
    });
}
