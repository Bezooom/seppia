#include "core/perf.h"
#include "models/common/spec_helpers.h"
#include "models/nemochonk/prompt.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "inkling2_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace seppia::text;
using namespace seppia::models::inkling2;

bool bit_allowed(const std::vector<uint32_t>& words, int32_t id) {
    return (words[static_cast<std::size_t>(id >> 5)] & (uint32_t{1} << (id & 31))) != 0u;
}

bool accept_sequence(seppia::TokenConstraint& c, const Tokenizer& tok, std::string_view text) {
    const std::vector<int32_t> ids = tok.encode(text, true);
    for (const int32_t id : ids) {
        if (!c.try_accept(id)) return false;
    }
    return true;
}

void test_json_object_and_leading_whitespace() {
    const ChatFormat fmt = seppia::test::make_qwen4_chat_format();
    GrammarEngine engine(fmt);
    const auto prefill = fmt.no_thinking_prefill();

    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_object;
    auto c = engine.create_constraint(rf, prefill);
    SEPPIA_TEST_CHECK(c != nullptr);
    SEPPIA_TEST_CHECK(c->is_active());

    const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32);
    std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
    SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));

    const int32_t lbrace = fmt.tokenizer().encode("{", false)[0];
    const int32_t digit4 = fmt.tokenizer().encode("4", false)[0];
    const int32_t letter_s = fmt.tokenizer().encode("S", false)[0];
    const int32_t nl = fmt.tokenizer().encode("\n", false)[0];
    SEPPIA_TEST_CHECK(bit_allowed(mask, lbrace));
    SEPPIA_TEST_CHECK(bit_allowed(mask, nl));
    SEPPIA_TEST_CHECK(!bit_allowed(mask, digit4));
    SEPPIA_TEST_CHECK(!bit_allowed(mask, letter_s));

    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "\n\n{\"a\": 1, \"b\": [true]}<|im_end|>"));
    SEPPIA_TEST_CHECK(!c->is_active());
    SEPPIA_TEST_CHECK(!c->try_accept(lbrace));
}

void test_issue37_schema_and_special_exclusion() {
    const ChatFormat fmt = seppia::test::make_qwen4_chat_format();
    GrammarEngine engine(fmt);
    const auto prefill = fmt.no_thinking_prefill();

    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_schema;
    rf.is_strict = true;
    rf.schema_json = R"({
        "type": "object",
        "properties": {
            "occasion": {
                "type": "array",
                "items": {"type": "string", "enum": ["party", "festival", "wedding", "birthday"]},
                "minItems": 1,
                "maxItems": 3
            }
        },
        "required": ["occasion"],
        "additionalProperties": false
    })";

    auto c = engine.create_constraint(rf, prefill);
    SEPPIA_TEST_CHECK(c->is_active());

    const int mark = c->checkpoint();
    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "\n\n{\"occasion\": [\"party\", \"wedding\"]}<|im_end|>"));
    c->rollback_to(mark);
    SEPPIA_TEST_CHECK(c->is_active());

    SEPPIA_TEST_CHECK(!accept_sequence(*c, fmt.tokenizer(), "{\"occasion\": []}<|im_end|>"));
    c->rollback_to(mark);

    SEPPIA_TEST_CHECK(!accept_sequence(*c, fmt.tokenizer(), "{\"occasion\": [\"astronaut\"]}<|im_end|>"));
    c->rollback_to(mark);

    SEPPIA_TEST_CHECK(!accept_sequence(
        *c, fmt.tokenizer(), "{\"occasion\": [\"party\", \"festival\", \"wedding\", \"birthday\"]}<|im_end|>"));
    c->rollback_to(mark);

    SEPPIA_TEST_CHECK(!accept_sequence(*c, fmt.tokenizer(), "{\"occasion\": [\"party\"], \"extra\": 1}<|im_end|>"));
    c->rollback_to(mark);

    ResponseFormat str_rf{};
    str_rf.kind = ResponseFormatKind::json_schema;
    str_rf.is_strict = true;
    str_rf.schema_json = R"({"type":"object","properties":{"msg":{"type":"string"}},"required":["msg"],"additionalProperties":false})";
    auto sc = engine.create_constraint(str_rf, prefill);
    SEPPIA_TEST_CHECK(accept_sequence(*sc, fmt.tokenizer(), "{\"msg\":\"hello"));
    const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32) + 2;
    std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0xFFFFFFFFu);
    SEPPIA_TEST_CHECK(sc->fill_bitmask(mask.data(), words));

    const auto think_open = fmt.tokenizer().token_id("<think>");
    const auto think_close = fmt.tokenizer().token_id("</think>");
    const auto tool_open = fmt.tokenizer().token_id("<tool_call>");
    SEPPIA_TEST_CHECK(think_open.has_value() && !bit_allowed(mask, *think_open));
    SEPPIA_TEST_CHECK(think_close.has_value() && !bit_allowed(mask, *think_close));
    SEPPIA_TEST_CHECK(tool_open.has_value() && !bit_allowed(mask, *tool_open));
    SEPPIA_TEST_EQ(mask[static_cast<std::size_t>(words - 1)], 0u);
    SEPPIA_TEST_EQ(mask[static_cast<std::size_t>(words - 2)], 0u);
}

void test_think_trigger_and_rollback() {
    const ChatFormat fmt = seppia::test::make_qwen4_chat_format();
    GrammarEngine engine(fmt);
    const int32_t think_start = *fmt.tokenizer().token_id("<think>");
    const int32_t think_end = *fmt.tokenizer().token_id("</think>");

    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_object;
    auto c = engine.create_constraint(rf, std::vector<int32_t>{think_start});
    SEPPIA_TEST_CHECK(!c->is_active());

    const int dormant_mark = c->checkpoint();
    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "Let me think about this..."));
    SEPPIA_TEST_CHECK(!c->is_active());

    c->accept(think_end);
    SEPPIA_TEST_CHECK(c->is_active());
    const int active_mark = c->checkpoint();

    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "\n{\"k\":"));
    SEPPIA_TEST_CHECK(!accept_sequence(*c, fmt.tokenizer(), "not_json"));

    c->rollback_to(active_mark);
    SEPPIA_TEST_CHECK(c->is_active());
    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "{\"ok\":true}<|im_end|>"));

    c->rollback_to(dormant_mark);
    SEPPIA_TEST_CHECK(!c->is_active());
    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "Still thinking</think>{\"x\":2}<|im_end|>"));
    SEPPIA_TEST_CHECK(!c->is_active());
}

void test_inkling_trigger_and_soft_stop() {
    const ChatFormat fmt = seppia::test::make_inkling2_chat_format("{{ messages[0].content }}");
    GrammarEngine engine(fmt);

    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_object;
    auto c = engine.create_constraint(rf, {});
    SEPPIA_TEST_CHECK(!c->is_active());

    SEPPIA_TEST_CHECK(accept_sequence(
        *c, fmt.tokenizer(), "<|message_model|><|content_thinking|>reasoning<|end_message|><|message_model|>"));
    SEPPIA_TEST_CHECK(!c->is_active());

    c->accept(*fmt.tokenizer().token_id(k_content_text));
    SEPPIA_TEST_CHECK(c->is_active());

    SEPPIA_TEST_CHECK(accept_sequence(*c, fmt.tokenizer(), "{\"n\":7}<|end_message|>"));
    SEPPIA_TEST_CHECK(c->is_active());

    const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32);
    std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
    SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));
    const int32_t end_sampling = *fmt.tokenizer().token_id(k_end_sampling);
    const int32_t lbrace = fmt.tokenizer().encode("{", false)[0];
    SEPPIA_TEST_CHECK(bit_allowed(mask, end_sampling));
    SEPPIA_TEST_CHECK(!bit_allowed(mask, lbrace));

    const int mark = c->checkpoint();
    SEPPIA_TEST_CHECK(!c->try_accept(lbrace));
    SEPPIA_TEST_CHECK(c->try_accept(end_sampling));
    SEPPIA_TEST_CHECK(!c->is_active());
    c->rollback_to(mark);
    SEPPIA_TEST_CHECK(c->is_active());
}

void test_invalid_schema_throws() {
    const ChatFormat fmt = seppia::test::make_qwen4_chat_format();
    GrammarEngine engine(fmt);
    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_schema;
    rf.schema_json = "{not valid json";

    bool threw = false;
    try {
        (void)engine.create_constraint(rf, {});
    } catch (const GrammarError&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
}

std::size_t thinking_loop_cut_note_count() {
    std::lock_guard<std::mutex> lk(seppia::perf::state().notes_mu);
    const auto it = seppia::perf::state().notes.find("thinking_loop_cut");
    return it == seppia::perf::state().notes.end() ? std::size_t{0} : it->second.count;
}

bool finish_and_check_loop_cut(seppia::TokenConstraint& c) {
    seppia::perf::state().reset_request();
    c.commit();
    const std::size_t first = thinking_loop_cut_note_count();
    c.commit();
    SEPPIA_TEST_EQ(thinking_loop_cut_note_count(), first);
    const std::string warns = seppia::perf::state().format_warnings();
    const bool has_warn = warns.find("thinking_loop_cut") != std::string::npos;
    SEPPIA_TEST_EQ(has_warn, first == std::size_t{1});
    return first == std::size_t{1};
}

ChatFormat make_non_thinking_format() {
    constexpr std::array<std::string_view, 2> k_specials = {"<|eos|>", "<|pad|>"};
    ChatDialect d{};
    d.name = "plain";
    d.framing = ChatFraming::inline_tags;
    d.probe_token = "<|eos|>";
    d.required_stops = {"<|eos|>"};
    d.grammar_hard_stops = {"<|eos|>"};
    return seppia::test::make_chat_format(k_specials, "{{ messages[0].content }}", d);
}

std::vector<int32_t> pick_plain_tokens(const ChatFormat& fmt, std::size_t count) {
    const Tokenizer& tok = fmt.tokenizer();
    const ChatFormat::GrammarSpec spec = fmt.grammar_spec();
    std::vector<int32_t> out;
    out.reserve(count);
    for (int32_t id = 0; id < static_cast<int32_t>(tok.vocab_size()) && out.size() < count; ++id) {
        if (tok.is_special(id) || tok.is_added(id)) continue;
        if (spec.think_open_token.has_value() && id == *spec.think_open_token) continue;
        if (spec.think_close_token.has_value() && id == *spec.think_close_token) continue;
        if (spec.trigger_token.has_value() && id == *spec.trigger_token) continue;
        out.push_back(id);
    }
    SEPPIA_TEST_CHECK(out.size() == count);
    return out;
}

void test_thinking_guard_budget_and_loop_exact() {
    const ChatFormat fmt = seppia::test::make_qwen4_chat_format();
    GrammarEngine engine(fmt);
    const int32_t think_open = *fmt.tokenizer().token_id("<think>");
    const int32_t think_close = *fmt.tokenizer().token_id("</think>");
    const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32);
    std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
    const std::vector<int32_t> pool = pick_plain_tokens(fmt, 32);
    const std::vector<int32_t> open_prefill = {think_open};

    const auto raw_guard = [](int budget, int ngram) {
        return ThinkingGuardOptions{budget, ngram, 0, "", ""};
    };

    {
        auto c = engine.wrap_thinking_guard(raw_guard(4, 0), open_prefill, nullptr);
        SEPPIA_TEST_CHECK(c != nullptr && !c->is_active());
        SEPPIA_TEST_EQ(c->remaining_before_forced_close(), 4);
        for (int i = 0; i < 3; ++i) {
            SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
            SEPPIA_TEST_CHECK(!c->is_active());
            SEPPIA_TEST_EQ(c->remaining_before_forced_close(), 3 - i);
        }
        SEPPIA_TEST_CHECK(c->try_accept(pool[3]));
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_EQ(c->remaining_before_forced_close(), -1);
        SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bit_allowed(mask, think_close));
        SEPPIA_TEST_CHECK(!bit_allowed(mask, pool[0]));
        SEPPIA_TEST_CHECK(!c->try_accept(pool[0]));
        SEPPIA_TEST_CHECK(c->try_accept(think_close));
        SEPPIA_TEST_CHECK(!c->is_active());
        SEPPIA_TEST_EQ(c->remaining_before_forced_close(), -1);
        SEPPIA_TEST_CHECK(!finish_and_check_loop_cut(*c));
    }

    {
        constexpr int k_n = 8;
        auto c = engine.wrap_thinking_guard(raw_guard(0, k_n), open_prefill, nullptr);
        SEPPIA_TEST_CHECK(c != nullptr && !c->is_active());
        for (int i = 0; i < k_n; ++i) {
            SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
            SEPPIA_TEST_CHECK(!c->is_active());
        }
        for (int i = 0; i < k_n - 1; ++i) {
            SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
            SEPPIA_TEST_CHECK(!c->is_active());
        }
        SEPPIA_TEST_CHECK(c->try_accept(pool[k_n - 1]));
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bit_allowed(mask, think_close));
        SEPPIA_TEST_CHECK(!bit_allowed(mask, pool[0]));
        SEPPIA_TEST_CHECK(c->try_accept(think_close));
        SEPPIA_TEST_CHECK(!c->is_active());
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*c));
    }

    {
        constexpr int k_n = 8;
        auto c0 = engine.wrap_thinking_guard(raw_guard(0, k_n), open_prefill, nullptr);
        for (int i = 0; i < k_n; ++i) SEPPIA_TEST_CHECK(c0->try_accept(pool[static_cast<std::size_t>(i)]));
        SEPPIA_TEST_CHECK(c0->try_accept(pool[20]));
        for (int i = 1; i < k_n; ++i) SEPPIA_TEST_CHECK(c0->try_accept(pool[static_cast<std::size_t>(i)]));
        SEPPIA_TEST_CHECK(!c0->is_active());
        SEPPIA_TEST_CHECK(!finish_and_check_loop_cut(*c0));

        auto c1 = engine.wrap_thinking_guard(raw_guard(0, k_n), open_prefill, nullptr);
        for (int i = 0; i < k_n; ++i) SEPPIA_TEST_CHECK(c1->try_accept(pool[static_cast<std::size_t>(i)]));
        for (int i = 0; i < k_n - 1; ++i) SEPPIA_TEST_CHECK(c1->try_accept(pool[static_cast<std::size_t>(i)]));
        SEPPIA_TEST_CHECK(c1->try_accept(pool[21]));
        SEPPIA_TEST_CHECK(!c1->is_active());
        SEPPIA_TEST_CHECK(!finish_and_check_loop_cut(*c1));
    }

    {
        constexpr int k_n = 8;
        auto c = engine.wrap_thinking_guard(raw_guard(0, k_n), open_prefill, nullptr);
        for (int i = 0; i < k_n; ++i) {
            SEPPIA_TEST_CHECK(c->try_accept(pool[0]));
            SEPPIA_TEST_CHECK(!c->is_active());
        }
        SEPPIA_TEST_CHECK(c->try_accept(pool[0]));
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*c));
    }

    {
        constexpr int k_n = 8;
        const auto run_distance = [&](int distance) -> bool {
            auto c = engine.wrap_thinking_guard(raw_guard(0, k_n), open_prefill, nullptr);
            auto emit_filler = [&](int count, int seed_offset) {
                for (int i = 0; i < count; ++i) {
                    const int blk = (i + seed_offset) / 4;
                    const int lane = (i + seed_offset) % 4;
                    const int32_t tok =
                        lane == 0 ? pool[24]
                        : lane == 1 ? pool[static_cast<std::size_t>(8 + (blk & 15))]
                        : lane == 2 ? pool[static_cast<std::size_t>(8 + ((blk >> 4) & 15))]
                                    : pool[static_cast<std::size_t>(8 + ((blk >> 8) & 15))];
                    SEPPIA_TEST_CHECK(c->try_accept(tok));
                    SEPPIA_TEST_CHECK(!c->is_active());
                }
            };
            for (int i = 0; i < k_n; ++i) {
                SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
            }
            const int mid_pos = distance / 2;
            emit_filler(mid_pos - k_n, 0);
            for (int i = 0; i < k_n; ++i) {
                SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
                SEPPIA_TEST_CHECK(!c->is_active());
            }
            emit_filler(distance - mid_pos - k_n, mid_pos);
            for (int i = 0; i < k_n - 1; ++i) {
                SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
                SEPPIA_TEST_CHECK(!c->is_active());
            }
            SEPPIA_TEST_CHECK(c->try_accept(pool[k_n - 1]));
            return c->is_active() && finish_and_check_loop_cut(*c);
        };
        SEPPIA_TEST_CHECK(run_distance(2048));
        SEPPIA_TEST_CHECK(!run_distance(2049));
    }

    {
        auto c_budget_first =
            engine.wrap_thinking_guard(raw_guard(5, 8), open_prefill, nullptr);
        for (int i = 0; i < 5; ++i) {
            SEPPIA_TEST_CHECK(c_budget_first->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        SEPPIA_TEST_CHECK(c_budget_first->is_active());
        SEPPIA_TEST_CHECK(!finish_and_check_loop_cut(*c_budget_first));

        auto c_loop_first =
            engine.wrap_thinking_guard(raw_guard(100, 8), open_prefill, nullptr);
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < 8; ++i) {
                SEPPIA_TEST_CHECK(c_loop_first->try_accept(pool[static_cast<std::size_t>(i)]));
            }
        }
        SEPPIA_TEST_CHECK(c_loop_first->is_active());
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*c_loop_first));
    }

    SEPPIA_TEST_THROWS(
        (void)engine.wrap_thinking_guard(ThinkingGuardOptions{0, 7}, open_prefill, nullptr),
        std::runtime_error);
    SEPPIA_TEST_THROWS(
        (void)engine.wrap_thinking_guard(ThinkingGuardOptions{0, 129}, open_prefill, nullptr),
        std::runtime_error);
}

void test_thinking_guard_rollback_and_zero_false_latch() {
    seppia::perf::state().reset();
    const ChatFormat fmt = seppia::test::make_qwen4_chat_format();
    GrammarEngine engine(fmt);
    const int32_t think_open = *fmt.tokenizer().token_id("<think>");
    const int32_t think_close = *fmt.tokenizer().token_id("</think>");
    const std::vector<int32_t> pool = pick_plain_tokens(fmt, 24);

    constexpr int k_n = 8;
    auto c = engine.wrap_thinking_guard(ThinkingGuardOptions{64, k_n, 0, "", ""}, {}, nullptr);
    SEPPIA_TEST_CHECK(c != nullptr && !c->is_active());

    const int waiting_mark = c->checkpoint();
    SEPPIA_TEST_CHECK(c->try_accept(pool[15]));
    SEPPIA_TEST_CHECK(c->try_accept(think_open));
    for (int i = 0; i < 4; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
    c->rollback_to(waiting_mark);
    SEPPIA_TEST_CHECK(!c->is_active());

    SEPPIA_TEST_CHECK(c->try_accept(think_open));
    for (int i = 0; i < 5; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
    const int before_n_mark = c->checkpoint();
    for (int i = 5; i < k_n; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
    for (int i = 0; i < k_n - 1; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
    const int pre_trigger_mark = c->checkpoint();
    SEPPIA_TEST_CHECK(!c->is_active());

    SEPPIA_TEST_CHECK(c->try_accept(pool[k_n - 1]));
    SEPPIA_TEST_CHECK(c->is_active());
    SEPPIA_TEST_CHECK(c->try_accept(think_close));
    SEPPIA_TEST_CHECK(!c->is_active());
    SEPPIA_TEST_EQ(thinking_loop_cut_note_count(), std::size_t{0});

    c->rollback_to(pre_trigger_mark);
    SEPPIA_TEST_CHECK(!c->is_active());
    SEPPIA_TEST_EQ(thinking_loop_cut_note_count(), std::size_t{0});

    SEPPIA_TEST_CHECK(c->try_accept(pool[20]));
    SEPPIA_TEST_CHECK(!c->is_active());
    SEPPIA_TEST_CHECK(!finish_and_check_loop_cut(*c));

    c->rollback_to(before_n_mark);
    SEPPIA_TEST_CHECK(!c->is_active());
    for (int i = 5; i < k_n; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
    for (int i = 0; i < k_n; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
    SEPPIA_TEST_CHECK(c->is_active());
    SEPPIA_TEST_EQ(thinking_loop_cut_note_count(), std::size_t{0});
    SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*c));
    seppia::perf::state().reset();
}

void test_thinking_guard_composition_and_non_thinking_noop() {
    const nlohmann::ordered_json tools = nlohmann::ordered_json::parse(R"([
        {"type":"function","function":{"name":"read","parameters":{
            "type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}
    ])");
    ResponseFormat rf{};
    rf.kind = ResponseFormatKind::json_schema;
    rf.is_strict = true;
    rf.schema_json =
        R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})";

    {
        const ChatFormat qfmt = seppia::test::make_qwen4_chat_format();
        GrammarEngine engine(qfmt);
        const int32_t think_open = *qfmt.tokenizer().token_id("<think>");
        const int32_t think_close = *qfmt.tokenizer().token_id("</think>");
        const std::vector<int32_t> pool = pick_plain_tokens(qfmt, 12);

        auto closed = engine.wrap_thinking_guard(
            ThinkingGuardOptions{8, 8}, qfmt.no_thinking_prefill(), nullptr);
        SEPPIA_TEST_CHECK(closed == nullptr);

        auto json_inner = engine.create_constraint(rf, std::vector<int32_t>{think_open});
        auto q_json = engine.wrap_thinking_guard(
            ThinkingGuardOptions{0, 8, 0, "", ""}, std::vector<int32_t>{think_open}, std::move(json_inner));
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < 8; ++i) SEPPIA_TEST_CHECK(q_json->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        SEPPIA_TEST_CHECK(q_json->is_active());
        SEPPIA_TEST_CHECK(!q_json->try_accept(pool[0]));
        SEPPIA_TEST_CHECK(q_json->try_accept(think_close));
        SEPPIA_TEST_CHECK(q_json->is_active());
        SEPPIA_TEST_CHECK(accept_sequence(*q_json, qfmt.tokenizer(), "{\"ok\":true}<|im_end|>"));
        SEPPIA_TEST_CHECK(!q_json->is_active());
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*q_json));

        ToolChoice tc{ToolChoiceKind::required, ""};
        auto tool_inner = engine.create_tool_constraint(
            tc, tools, false, true, std::vector<int32_t>{think_open});
        auto q_tool = engine.wrap_thinking_guard(
            ThinkingGuardOptions{0, 8, 0, "", ""}, std::vector<int32_t>{think_open}, std::move(tool_inner));
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < 8; ++i) SEPPIA_TEST_CHECK(q_tool->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        SEPPIA_TEST_CHECK(q_tool->is_active());
        SEPPIA_TEST_CHECK(q_tool->try_accept(think_close));
        SEPPIA_TEST_CHECK(q_tool->is_active());
        SEPPIA_TEST_CHECK(accept_sequence(
            *q_tool, qfmt.tokenizer(),
            "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call><|im_end|>"));
        SEPPIA_TEST_CHECK(!q_tool->is_active());
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*q_tool));
    }

    {
        const ChatFormat ifmt = seppia::test::make_inkling2_test_format();
        GrammarEngine engine(ifmt);
        const int32_t msg_model = *ifmt.tokenizer().token_id(k_message_model);
        const int32_t think_open = *ifmt.tokenizer().token_id(k_content_thinking);
        const int32_t think_close = *ifmt.tokenizer().token_id(k_end_message);
        const std::vector<int32_t> pool = pick_plain_tokens(ifmt, 12);

        auto closed = engine.wrap_thinking_guard(
            ThinkingGuardOptions{8, 8}, ifmt.no_thinking_prefill(), nullptr);
        SEPPIA_TEST_CHECK(closed == nullptr);

        auto prefilled_think = engine.wrap_thinking_guard(
            ThinkingGuardOptions{0, 8, 0, "", ""}, std::vector<int32_t>{msg_model, think_open}, nullptr);
        SEPPIA_TEST_CHECK(prefilled_think != nullptr && !prefilled_think->is_active());
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < 8; ++i) {
                SEPPIA_TEST_CHECK(prefilled_think->try_accept(pool[static_cast<std::size_t>(i)]));
            }
        }
        SEPPIA_TEST_CHECK(prefilled_think->is_active());
        SEPPIA_TEST_CHECK(prefilled_think->try_accept(think_close));
        SEPPIA_TEST_CHECK(!prefilled_think->is_active());
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*prefilled_think));

        auto json_inner = engine.create_constraint(rf, {});
        auto i_json = engine.wrap_thinking_guard(
            ThinkingGuardOptions{0, 8, 0, "", ""}, {}, std::move(json_inner));
        SEPPIA_TEST_CHECK(i_json->try_accept(msg_model));
        SEPPIA_TEST_CHECK(i_json->try_accept(think_open));
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < 8; ++i) SEPPIA_TEST_CHECK(i_json->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        SEPPIA_TEST_CHECK(i_json->is_active());
        SEPPIA_TEST_CHECK(!i_json->try_accept(pool[0]));
        SEPPIA_TEST_CHECK(i_json->try_accept(think_close));
        SEPPIA_TEST_CHECK(accept_sequence(
            *i_json, ifmt.tokenizer(),
            std::string(k_message_model) + std::string(k_content_text) + "{\"ok\":true}" +
                std::string(k_end_message) + std::string(k_end_sampling)));
        SEPPIA_TEST_CHECK(!i_json->is_active());
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*i_json));

        ToolChoice tc{ToolChoiceKind::named, "read"};
        auto tool_inner = engine.create_tool_constraint(tc, tools, false, true, {});
        auto i_tool = engine.wrap_thinking_guard(
            ThinkingGuardOptions{0, 8, 0, "", ""}, {}, std::move(tool_inner));
        SEPPIA_TEST_CHECK(i_tool->try_accept(msg_model));
        SEPPIA_TEST_CHECK(i_tool->try_accept(think_open));
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < 8; ++i) SEPPIA_TEST_CHECK(i_tool->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        SEPPIA_TEST_CHECK(i_tool->is_active());
        SEPPIA_TEST_CHECK(i_tool->try_accept(think_close));
        SEPPIA_TEST_CHECK(accept_sequence(
            *i_tool, ifmt.tokenizer(),
            std::string(k_message_model) + std::string(k_content_invoke_tool_json) +
                R"({"name":"read","args":{"path":"x"}})" + std::string(k_end_message) +
                std::string(k_end_sampling)));
        SEPPIA_TEST_CHECK(!i_tool->is_active());
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*i_tool));
    }

    {
        const ChatFormat plain_fmt = make_non_thinking_format();
        GrammarEngine engine(plain_fmt);
        auto none = engine.wrap_thinking_guard(ThinkingGuardOptions{16, 16}, {}, nullptr);
        SEPPIA_TEST_CHECK(none == nullptr);
        auto inner = engine.create_constraint(rf, {});
        auto wrapped = engine.wrap_thinking_guard(ThinkingGuardOptions{16, 16}, {}, inner);
        SEPPIA_TEST_CHECK(wrapped.get() == inner.get());
        SEPPIA_TEST_CHECK(!finish_and_check_loop_cut(*wrapped));
    }
    seppia::perf::state().reset();
}

void test_thinking_guard_close_note_and_rollback() {
    SEPPIA_TEST_CHECK(k_default_thinking_close_note.empty());
    constexpr std::string_view k_custom_close_note = "I have thought enough; I will act now.";
    const auto run_format_suite = [&](const ChatFormat& fmt,
                                      const std::vector<int32_t>& open_prefill,
                                      int32_t think_close) {
        GrammarEngine engine(fmt);
        const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32);
        std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
        const std::vector<int32_t> pool = pick_plain_tokens(fmt, 12);
        std::vector<int32_t> expected =
            fmt.tokenizer().encode("\n\n" + std::string(k_custom_close_note), false);
        expected.push_back(think_close);
        SEPPIA_TEST_CHECK(expected.size() > 2);

        const auto pick_decoy = [&](int32_t target) -> int32_t {
            for (const int32_t id : pool) {
                if (id != target && id != think_close) return id;
            }
            return pool[0];
        };

        auto c = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 4, .close_note = std::string(k_custom_close_note)},
            open_prefill, nullptr);
        SEPPIA_TEST_CHECK(c != nullptr && !c->is_active());
        for (int i = 0; i < 3; ++i) {
            SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
            SEPPIA_TEST_CHECK(!c->is_active());
        }
        const int pre_trigger_mark = c->checkpoint();
        SEPPIA_TEST_CHECK(c->try_accept(pool[3]));
        SEPPIA_TEST_CHECK(c->is_active());

        for (std::size_t i = 0; i < expected.size(); ++i) {
            SEPPIA_TEST_CHECK(c->is_active());
            SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));
            const int32_t want = expected[i];
            const int32_t decoy = pick_decoy(want);
            SEPPIA_TEST_CHECK(bit_allowed(mask, want));
            SEPPIA_TEST_CHECK(!bit_allowed(mask, decoy));
            SEPPIA_TEST_CHECK(!c->try_accept(decoy));
            if (i + 1 < expected.size()) {
                SEPPIA_TEST_CHECK(!bit_allowed(mask, think_close));
                SEPPIA_TEST_CHECK(!c->try_accept(think_close));
            }
            SEPPIA_TEST_CHECK(c->try_accept(want));
        }
        SEPPIA_TEST_CHECK(!c->is_active());
        SEPPIA_TEST_CHECK(!c->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(c->try_accept(pool[0]));

        c->rollback_to(pre_trigger_mark);
        SEPPIA_TEST_CHECK(!c->is_active());
        SEPPIA_TEST_CHECK(c->try_accept(pool[3]));
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_CHECK(c->try_accept(expected[0]));
        SEPPIA_TEST_CHECK(c->try_accept(expected[1]));
        const int mid_note_mark = c->checkpoint();
        for (std::size_t i = 2; i < expected.size(); ++i) {
            SEPPIA_TEST_CHECK(c->try_accept(expected[i]));
        }
        SEPPIA_TEST_CHECK(!c->is_active());
        SEPPIA_TEST_CHECK(c->try_accept(pool[1]));

        c->rollback_to(mid_note_mark);
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bit_allowed(mask, expected[2]));
        SEPPIA_TEST_CHECK(!bit_allowed(mask, expected[0]));
        SEPPIA_TEST_CHECK(!bit_allowed(mask, expected[1]));
        SEPPIA_TEST_CHECK(!c->try_accept(expected[0]));
        for (std::size_t i = 2; i < expected.size(); ++i) {
            SEPPIA_TEST_CHECK(c->try_accept(expected[i]));
        }
        SEPPIA_TEST_CHECK(!c->is_active());
        SEPPIA_TEST_CHECK(c->try_accept(pool[2]));

        auto raw = engine.wrap_thinking_guard(ThinkingGuardOptions{.budget_tokens = 3},
                                              open_prefill, nullptr);
        for (int i = 0; i < 3; ++i) SEPPIA_TEST_CHECK(raw->try_accept(pool[static_cast<std::size_t>(i)]));
        SEPPIA_TEST_CHECK(raw->is_active());
        SEPPIA_TEST_EQ(raw->pending_forced_tokens().size(), std::size_t{1});
        SEPPIA_TEST_EQ(raw->pending_forced_tokens()[0], think_close);
        SEPPIA_TEST_CHECK(raw->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bit_allowed(mask, think_close));
        SEPPIA_TEST_CHECK(!bit_allowed(mask, expected[0]));
        SEPPIA_TEST_CHECK(raw->try_accept(think_close));
        SEPPIA_TEST_CHECK(!raw->is_active());

        const int seq_len = static_cast<int>(expected.size());
        auto tight = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 4,
                                 .max_new_tokens = 4 + seq_len - 1,
                                 .close_note = std::string(k_custom_close_note)},
            open_prefill, nullptr);
        for (int i = 0; i < 4; ++i) SEPPIA_TEST_CHECK(tight->try_accept(pool[static_cast<std::size_t>(i)]));
        const int tight_close_mark = tight->checkpoint();
        SEPPIA_TEST_CHECK(tight->is_active());
        SEPPIA_TEST_CHECK(tight->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bit_allowed(mask, think_close));
        SEPPIA_TEST_CHECK(!bit_allowed(mask, expected[0]));
        SEPPIA_TEST_CHECK(tight->try_accept(think_close));
        SEPPIA_TEST_CHECK(!tight->is_active());
        tight->rollback_to(tight_close_mark);
        SEPPIA_TEST_CHECK(tight->is_active());
        SEPPIA_TEST_CHECK(tight->try_accept(think_close));
        SEPPIA_TEST_CHECK(!tight->is_active());

        auto exact = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 4,
                                 .max_new_tokens = 4 + seq_len,
                                 .close_note = std::string(k_custom_close_note)},
            open_prefill, nullptr);
        for (int i = 0; i < 4; ++i) SEPPIA_TEST_CHECK(exact->try_accept(pool[static_cast<std::size_t>(i)]));
        for (const int32_t id : expected) SEPPIA_TEST_CHECK(exact->try_accept(id));
        SEPPIA_TEST_CHECK(!exact->is_active());

        std::vector<int32_t> loop_expected =
            fmt.tokenizer().encode("\n\n" + std::string(k_default_thinking_loop_note), false);
        loop_expected.push_back(think_close);
        SEPPIA_TEST_CHECK(loop_expected.size() > 2 && loop_expected != expected);

        std::size_t diff_idx = 0;
        while (diff_idx < loop_expected.size() && diff_idx < expected.size() &&
               loop_expected[diff_idx] == expected[diff_idx]) {
            ++diff_idx;
        }
        SEPPIA_TEST_CHECK(diff_idx > 0 && diff_idx < loop_expected.size() &&
                          diff_idx < expected.size());

        auto both = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 16,
                                 .loop_ngram_tokens = 8,
                                 .close_note = std::string(k_custom_close_note)},
            open_prefill, nullptr);
        for (int i = 0; i < 8; ++i) SEPPIA_TEST_CHECK(both->try_accept(pool[static_cast<std::size_t>(i)]));
        for (int i = 0; i < 7; ++i) SEPPIA_TEST_CHECK(both->try_accept(pool[static_cast<std::size_t>(i)]));
        const int before_16th = both->checkpoint();
        SEPPIA_TEST_CHECK(both->try_accept(pool[7]));
        SEPPIA_TEST_CHECK(both->is_active());
        for (std::size_t i = 0; i < diff_idx; ++i) {
            SEPPIA_TEST_CHECK(both->try_accept(loop_expected[i]));
        }
        const int mid_loop_mark = both->checkpoint();
        for (std::size_t i = diff_idx; i < loop_expected.size(); ++i) {
            SEPPIA_TEST_CHECK(both->try_accept(loop_expected[i]));
        }
        SEPPIA_TEST_CHECK(!both->is_active());

        both->rollback_to(mid_loop_mark);
        SEPPIA_TEST_CHECK(both->is_active());
        SEPPIA_TEST_CHECK(both->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bit_allowed(mask, loop_expected[diff_idx]));
        SEPPIA_TEST_CHECK(!bit_allowed(mask, expected[diff_idx]));
        for (std::size_t i = diff_idx; i < loop_expected.size(); ++i) {
            SEPPIA_TEST_CHECK(both->try_accept(loop_expected[i]));
        }
        SEPPIA_TEST_CHECK(!both->is_active());

        both->rollback_to(before_16th);
        SEPPIA_TEST_CHECK(!both->is_active());
        SEPPIA_TEST_CHECK(both->try_accept(pool[10]));
        SEPPIA_TEST_CHECK(both->is_active());
        for (const int32_t id : expected) SEPPIA_TEST_CHECK(both->try_accept(id));
        SEPPIA_TEST_CHECK(!both->is_active());
        SEPPIA_TEST_CHECK(!finish_and_check_loop_cut(*both));

        auto raw_loop = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.loop_ngram_tokens = 8, .loop_note = ""}, open_prefill, nullptr);
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < 8; ++i) {
                SEPPIA_TEST_CHECK(raw_loop->try_accept(pool[static_cast<std::size_t>(i)]));
            }
        }
        SEPPIA_TEST_CHECK(raw_loop->is_active());
        SEPPIA_TEST_CHECK(raw_loop->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bit_allowed(mask, think_close));
        SEPPIA_TEST_CHECK(raw_loop->try_accept(think_close));
        SEPPIA_TEST_CHECK(!raw_loop->is_active());
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*raw_loop));

        auto spaced_loop = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.loop_ngram_tokens = 8, .loop_note = ""}, open_prefill, nullptr);
        for (int i = 0; i < 8; ++i) {
            SEPPIA_TEST_CHECK(spaced_loop->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        for (int i = 0; i < 4; ++i) {
            SEPPIA_TEST_CHECK(spaced_loop->try_accept(pool[static_cast<std::size_t>(8 + i)]));
        }
        for (int i = 0; i < 8; ++i) {
            SEPPIA_TEST_CHECK(spaced_loop->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        SEPPIA_TEST_CHECK(!spaced_loop->is_active());
        for (int i = 0; i < 4; ++i) {
            SEPPIA_TEST_CHECK(spaced_loop->try_accept(pool[static_cast<std::size_t>(8 + i)]));
        }
        for (int i = 0; i < 8; ++i) {
            SEPPIA_TEST_CHECK(spaced_loop->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        SEPPIA_TEST_CHECK(spaced_loop->is_active());
        SEPPIA_TEST_CHECK(spaced_loop->try_accept(think_close));
        SEPPIA_TEST_CHECK(!spaced_loop->is_active());
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*spaced_loop));
    };

    {
        const ChatFormat qfmt = seppia::test::make_qwen4_chat_format();
        const int32_t q_open = *qfmt.tokenizer().token_id("<think>");
        const int32_t q_close = *qfmt.tokenizer().token_id("</think>");
        run_format_suite(qfmt, {q_open}, q_close);

        GrammarEngine engine(qfmt);
        ResponseFormat rf{};
        rf.kind = ResponseFormatKind::json_schema;
        rf.is_strict = true;
        rf.schema_json =
            R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})";
        auto json_inner = engine.create_constraint(rf, std::vector<int32_t>{q_open});
        auto wrapped = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 3, .close_note = std::string(k_custom_close_note)},
            std::vector<int32_t>{q_open}, std::move(json_inner));
        const std::vector<int32_t> pool = pick_plain_tokens(qfmt, 6);
        for (int i = 0; i < 3; ++i) SEPPIA_TEST_CHECK(wrapped->try_accept(pool[static_cast<std::size_t>(i)]));
        std::vector<int32_t> seq =
            qfmt.tokenizer().encode("\n\n" + std::string(k_custom_close_note), false);
        seq.push_back(q_close);
        SEPPIA_TEST_CHECK(wrapped->try_accept(seq[0]));
        const int mark = wrapped->checkpoint();
        for (std::size_t i = 1; i < seq.size(); ++i) SEPPIA_TEST_CHECK(wrapped->try_accept(seq[i]));
        SEPPIA_TEST_CHECK(wrapped->is_active());
        wrapped->rollback_to(mark);
        for (std::size_t i = 1; i < seq.size(); ++i) SEPPIA_TEST_CHECK(wrapped->try_accept(seq[i]));
        SEPPIA_TEST_CHECK(wrapped->is_active());
        SEPPIA_TEST_CHECK(accept_sequence(*wrapped, qfmt.tokenizer(), "{\"ok\":true}<|im_end|>"));
        SEPPIA_TEST_CHECK(!wrapped->is_active());

        auto def_json_inner = engine.create_constraint(rf, std::vector<int32_t>{q_open});
        auto def_wrapped = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 3}, std::vector<int32_t>{q_open},
            std::move(def_json_inner));
        for (int i = 0; i < 3; ++i) {
            SEPPIA_TEST_CHECK(def_wrapped->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        SEPPIA_TEST_EQ(def_wrapped->pending_forced_tokens().size(), std::size_t{1});
        SEPPIA_TEST_EQ(def_wrapped->pending_forced_tokens()[0], q_close);
        SEPPIA_TEST_CHECK(def_wrapped->try_accept(q_close));
        SEPPIA_TEST_CHECK(def_wrapped->is_active());
        SEPPIA_TEST_CHECK(accept_sequence(*def_wrapped, qfmt.tokenizer(), "{\"ok\":true}<|im_end|>"));
        SEPPIA_TEST_CHECK(!def_wrapped->is_active());
    }

    {
        const ChatFormat ifmt = seppia::test::make_inkling2_test_format();
        const int32_t i_model = *ifmt.tokenizer().token_id(k_message_model);
        const int32_t i_open = *ifmt.tokenizer().token_id(k_content_thinking);
        const int32_t i_close = *ifmt.tokenizer().token_id(k_end_message);
        run_format_suite(ifmt, {i_model, i_open}, i_close);
    }
}

void test_thinking_guard_mid_round_and_forced_tokens() {
    const ChatFormat qfmt = seppia::test::make_qwen4_chat_format();
    const int32_t q_open = *qfmt.tokenizer().token_id("<think>");
    const int32_t q_close = *qfmt.tokenizer().token_id("</think>");
    GrammarEngine engine(qfmt);
    const std::vector<int32_t> pool = pick_plain_tokens(qfmt, 8);

    auto c = engine.wrap_thinking_guard(
        ThinkingGuardOptions{.budget_tokens = 100}, std::vector<int32_t>{q_open}, nullptr);
    SEPPIA_TEST_CHECK(!c->is_active());
    SEPPIA_TEST_CHECK(!c->may_activate_mid_round());
    SEPPIA_TEST_CHECK(c->pending_forced_tokens().empty());

    for (int i = 0; i < 36; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[0]));
    SEPPIA_TEST_CHECK(c->may_activate_mid_round());
    SEPPIA_TEST_CHECK(!c->is_active());

    for (int i = 0; i < 61; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[0]));
    SEPPIA_TEST_CHECK(!c->is_active());
    const std::array<int32_t, 5> draft = {pool[1], pool[2], pool[3], pool[4], pool[5]};
    const int clipped = seppia::models::clip_constrained_draft(c.get(), draft);
    SEPPIA_TEST_EQ(clipped, 2);
    SEPPIA_TEST_CHECK(!c->is_active());

    SEPPIA_TEST_CHECK(c->try_accept(pool[1]));
    SEPPIA_TEST_CHECK(c->try_accept(pool[2]));
    SEPPIA_TEST_CHECK(!c->is_active());
    SEPPIA_TEST_CHECK(c->try_accept(pool[3]));
    SEPPIA_TEST_CHECK(c->is_active());

    const auto forced = c->pending_forced_tokens();
    SEPPIA_TEST_EQ(forced.size(), std::size_t{1});
    SEPPIA_TEST_EQ(forced[0], q_close);
    const std::vector<int32_t> forced_copy(forced.begin(), forced.end());
    for (int32_t tok : forced_copy) SEPPIA_TEST_CHECK(c->try_accept(tok));
    SEPPIA_TEST_CHECK(!c->is_active());
    SEPPIA_TEST_CHECK(c->pending_forced_tokens().empty());

    auto loop_c = engine.wrap_thinking_guard(
        ThinkingGuardOptions{.budget_tokens = 1536, .loop_ngram_tokens = 16},
        std::vector<int32_t>{q_open}, nullptr);
    SEPPIA_TEST_CHECK(!loop_c->is_active());
    SEPPIA_TEST_CHECK(!loop_c->may_activate_within(64));
    SEPPIA_TEST_CHECK(!loop_c->may_activate_mid_round());
    const std::vector<int32_t> wide_pool = pick_plain_tokens(qfmt, 64);
    uint32_t lcg = 0x12345678u;
    for (int i = 0; i < 1471; ++i) {
        lcg = lcg * 1664525u + 1013904223u;
        const int32_t tok = wide_pool[static_cast<std::size_t>((lcg >> 26) & 63u)];
        SEPPIA_TEST_CHECK(loop_c->try_accept(tok));
        SEPPIA_TEST_CHECK(!loop_c->is_active());
    }
    SEPPIA_TEST_CHECK(!loop_c->may_activate_within(64));
    SEPPIA_TEST_CHECK(loop_c->try_accept(wide_pool[0]));
    SEPPIA_TEST_CHECK(loop_c->may_activate_within(64));
    SEPPIA_TEST_CHECK(loop_c->may_activate_mid_round());
}

struct StubWideDrafter final : seppia::draft::Drafter {
    int avail_tokens = 64;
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
    int wide_draft_tokens(std::span<int32_t> out_tokens, float) const noexcept override {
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

void test_thinking_guard_solo_gate_boundaries() {
    const ChatFormat qfmt = seppia::test::make_qwen4_chat_format();
    const int32_t q_open = *qfmt.tokenizer().token_id("<think>");
    const int32_t q_close = *qfmt.tokenizer().token_id("</think>");
    GrammarEngine engine(qfmt);
    const std::vector<int32_t> pool = pick_plain_tokens(qfmt, 32);

    constexpr int k_tree_m = 8;
    constexpr int k_evict_m = 5;
    constexpr int k_min_wide = 15;
    constexpr int k_cascade = 16;
    const seppia::models::WideVerifyPolicy wide_pol{
        .max_decode_m = k_tree_m,
        .min_wide_draft_tokens = k_min_wide,
        .max_wide_draft_tokens = 63,
        .allow_sampled = true,
    };
    StubWideDrafter drafter{};
    std::array<int32_t, 64> wide_buf{};

    {
        auto c = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 40, .loop_ngram_tokens = 32},
            std::vector<int32_t>{q_open}, nullptr);
        SEPPIA_TEST_CHECK(c != nullptr && !c->is_active());

        const auto g0 =
            seppia::models::eval_solo_constraint_gate(c.get(), 256, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_EQ(g0.rem_force, 40);
        SEPPIA_TEST_EQ(g0.rem_spec, 40);
        SEPPIA_TEST_CHECK(!g0.constrain_round && g0.allow_mega && g0.allow_wide && g0.allow_cascade);
        const int wk40 = wide_pol.plan(drafter, wide_buf, 64, 4096, g0.rem_spec, 0.0f, c.get());
        SEPPIA_TEST_EQ(wk40, 31);
        SEPPIA_TEST_CHECK(wk40 + 1 <= g0.rem_force);

        for (int i = 0; i < 24; ++i) {
            SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i % 24)]));
        }
        const auto g16 =
            seppia::models::eval_solo_constraint_gate(c.get(), 232, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_EQ(g16.rem_force, 16);
        SEPPIA_TEST_CHECK(g16.allow_wide && g16.allow_mega && g16.allow_cascade);
        const int wk16 = wide_pol.plan(drafter, wide_buf, 64, 4096, g16.rem_spec, 0.0f, c.get());
        SEPPIA_TEST_EQ(wk16, 15);
        SEPPIA_TEST_CHECK(wk16 + 1 <= g16.rem_force);

        SEPPIA_TEST_CHECK(c->try_accept(pool[25]));
        const auto g15 =
            seppia::models::eval_solo_constraint_gate(c.get(), 231, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_EQ(g15.rem_force, 15);
        SEPPIA_TEST_CHECK(!g15.allow_wide && !g15.allow_cascade && g15.allow_mega);

        for (int i = 0; i < 7; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
        const auto g8 =
            seppia::models::eval_solo_constraint_gate(c.get(), 224, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_EQ(g8.rem_force, 8);
        SEPPIA_TEST_CHECK(!g8.allow_wide && g8.allow_mega);

        SEPPIA_TEST_CHECK(c->try_accept(pool[26]));
        const auto g7_m8 =
            seppia::models::eval_solo_constraint_gate(c.get(), 223, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_EQ(g7_m8.rem_force, 7);
        SEPPIA_TEST_CHECK(!g7_m8.allow_wide && !g7_m8.allow_mega && g7_m8.may_activate_mega);
        const auto g7_m5 =
            seppia::models::eval_solo_constraint_gate(c.get(), 223, k_evict_m, k_min_wide, k_cascade);
        SEPPIA_TEST_CHECK(!g7_m5.allow_wide && g7_m5.allow_mega);

        for (int i = 0; i < 3; ++i) {
            SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(27 + i)]));
        }
        const auto g4_m5 =
            seppia::models::eval_solo_constraint_gate(c.get(), 220, k_evict_m, k_min_wide, k_cascade);
        SEPPIA_TEST_EQ(g4_m5.rem_force, 4);
        SEPPIA_TEST_CHECK(!g4_m5.allow_mega && g4_m5.may_activate_mega);

        for (int i = 0; i < 4; ++i) {
            SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(10 + i)]));
        }
        SEPPIA_TEST_CHECK(c->is_active());
        const auto g_act =
            seppia::models::eval_solo_constraint_gate(c.get(), 216, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_CHECK(g_act.constrain_round && !g_act.allow_mega && !g_act.allow_wide &&
                          !g_act.allow_cascade);
        const auto forced = c->pending_forced_tokens();
        SEPPIA_TEST_EQ(forced.size(), std::size_t{1});
        SEPPIA_TEST_EQ(forced[0], q_close);
        SEPPIA_TEST_CHECK(c->try_accept(q_close));
        SEPPIA_TEST_CHECK(!c->is_active() && c->pending_forced_tokens().empty());

        const auto g_ans =
            seppia::models::eval_solo_constraint_gate(c.get(), 215, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_EQ(g_ans.rem_force, -1);
        SEPPIA_TEST_CHECK(!g_ans.constrain_round && g_ans.allow_mega && g_ans.allow_wide &&
                          g_ans.allow_cascade);
    }

    {
        ResponseFormat rf{};
        rf.kind = ResponseFormatKind::json_schema;
        rf.is_strict = true;
        rf.schema_json =
            R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})";
        auto active_json = engine.create_constraint(rf, qfmt.no_thinking_prefill());
        const auto ga = seppia::models::eval_solo_constraint_gate(
            active_json.get(), 256, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_CHECK(ga.constrain_round && !ga.allow_mega && !ga.allow_wide &&
                          !ga.allow_cascade);

        auto dormant_json = engine.create_constraint(rf, std::vector<int32_t>{q_open});
        const auto gd = seppia::models::eval_solo_constraint_gate(
            dormant_json.get(), 256, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_CHECK(!gd.constrain_round && !gd.allow_mega && !gd.allow_wide &&
                          !gd.allow_cascade);

        auto wrapped_json = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 200, .loop_ngram_tokens = 32},
            std::vector<int32_t>{q_open}, std::move(dormant_json));
        const auto gw = seppia::models::eval_solo_constraint_gate(
            wrapped_json.get(), 256, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_CHECK(!gw.constrain_round && !gw.allow_mega && !gw.allow_wide &&
                          !gw.allow_cascade);
    }

    {
        auto loop_only = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 0, .loop_ngram_tokens = 8, .max_new_tokens = 256},
            std::vector<int32_t>{q_open}, nullptr);
        SEPPIA_TEST_CHECK(loop_only != nullptr && !loop_only->is_active());
        const auto g_pre = seppia::models::eval_solo_constraint_gate(
            loop_only.get(), 256, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_EQ(g_pre.rem_force, -1);
        SEPPIA_TEST_CHECK(g_pre.allow_mega && g_pre.allow_wide && g_pre.allow_cascade);

        seppia::perf::state().reset_request();
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < 8; ++i) {
                SEPPIA_TEST_CHECK(loop_only->try_accept(pool[static_cast<std::size_t>(i)]));
            }
        }
        SEPPIA_TEST_CHECK(loop_only->is_active());
        const auto g_loop = seppia::models::eval_solo_constraint_gate(
            loop_only.get(), 240, k_tree_m, k_min_wide, k_cascade);
        SEPPIA_TEST_CHECK(g_loop.constrain_round && !g_loop.allow_mega && !g_loop.allow_wide);
        SEPPIA_TEST_CHECK(!loop_only->pending_forced_tokens().empty() &&
                          loop_only->pending_forced_tokens().back() == q_close);
        SEPPIA_TEST_CHECK(finish_and_check_loop_cut(*loop_only));
    }
    seppia::perf::state().reset();
}

struct LoopWideDrafter final : seppia::draft::Drafter {
    std::vector<int32_t> pattern;
    seppia::draft::Kind kind() const noexcept override { return seppia::draft::Kind::suffix; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 7; }
    uint64_t fingerprint_hash() const noexcept override { return 2; }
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
    int wide_draft_tokens(std::span<int32_t> out_tokens, float) const noexcept override {
        const int n = std::min(static_cast<int>(pattern.size()), static_cast<int>(out_tokens.size()));
        for (int i = 0; i < n; ++i) {
            out_tokens[static_cast<std::size_t>(i)] = pattern[static_cast<std::size_t>(i)];
        }
        return n;
    }
    void save_checkpoint(seppia::Stream) override {}
    void restore_checkpoint(seppia::Stream) override {}
    std::vector<seppia::ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<seppia::DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, seppia::Stream) override { return true; }
};

void test_thinking_guard_spec_round_forcing_close() {
    const ChatFormat qfmt = seppia::test::make_qwen4_chat_format();
    const int32_t q_open = *qfmt.tokenizer().token_id("<think>");
    const int32_t q_close = *qfmt.tokenizer().token_id("</think>");
    GrammarEngine engine(qfmt);
    const std::vector<int32_t> pool = pick_plain_tokens(qfmt, 16);
    const int vocab_words = static_cast<int>((qfmt.tokenizer().vocab_size() + 31u) / 32u);
    std::vector<uint32_t> bm(static_cast<std::size_t>(vocab_words), 0u);
    const std::array<int32_t, 0> no_stops{};

    {
        auto c = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 256,
                                 .loop_ngram_tokens = 8,
                                 .max_new_tokens = 256,
                                 .close_note = "\nClosing thought.\n"},
            std::vector<int32_t>{q_open}, nullptr);
        SEPPIA_TEST_CHECK(c != nullptr && !c->is_active());
        for (int i = 0; i < 8; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
        c->commit();
        SEPPIA_TEST_CHECK(!c->is_active());

        std::vector<int32_t> wide_committed;
        for (int i = 0; i < 8; ++i) wide_committed.push_back(pool[static_cast<std::size_t>(i)]);
        for (int i = 0; i < 6; ++i) wide_committed.push_back(pool[static_cast<std::size_t>(i + 8)]);
        const auto rc = seppia::models::commit_spec_round_tokens(
            wide_committed, 240, no_stops, c.get(), false);
        SEPPIA_TEST_EQ(rc.emit_tokens, 8);
        SEPPIA_TEST_EQ(rc.round_tokens, 8);
        SEPPIA_TEST_CHECK(rc.constraint_truncated && !rc.hit_stop);
        SEPPIA_TEST_CHECK(c->is_active());
        const auto forced = c->pending_forced_tokens();
        SEPPIA_TEST_CHECK(!forced.empty() && forced.back() == q_close);

        std::vector<int32_t> forced_emitted;
        while (c->is_active()) {
            SEPPIA_TEST_CHECK(c->fill_bitmask(bm.data(), vocab_words));
            int32_t allowed = -1;
            int allowed_count = 0;
            for (int32_t tid = 0; tid < static_cast<int32_t>(qfmt.tokenizer().vocab_size()); ++tid) {
                if ((bm[static_cast<std::size_t>(tid >> 5)] & (uint32_t{1} << (tid & 31))) != 0u) {
                    allowed = tid;
                    ++allowed_count;
                }
            }
            SEPPIA_TEST_EQ(allowed_count, 1);
            const std::array<int32_t, 1> step_tok{allowed};
            const auto frc = seppia::models::commit_spec_round_tokens(
                step_tok, 200, no_stops, c.get(), false);
            SEPPIA_TEST_EQ(frc.emit_tokens, 1);
            SEPPIA_TEST_CHECK(!frc.constraint_truncated);
            forced_emitted.push_back(allowed);
        }
        SEPPIA_TEST_CHECK(!forced_emitted.empty() && forced_emitted.back() == q_close);
        SEPPIA_TEST_CHECK(c->pending_forced_tokens().empty());

        const std::array<int32_t, 4> answer_round{pool[10], pool[11], pool[12], pool[13]};
        const auto arc = seppia::models::commit_spec_round_tokens(
            answer_round, 150, no_stops, c.get(), false);
        SEPPIA_TEST_EQ(arc.emit_tokens, 4);
        SEPPIA_TEST_EQ(arc.round_tokens, 4);
        SEPPIA_TEST_CHECK(!arc.constraint_truncated && !arc.hit_stop);
    }

    {
        auto c = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 5,
                                 .loop_ngram_tokens = 0,
                                 .max_new_tokens = 64,
                                 .close_note = "\nTime limit.\n"},
            std::vector<int32_t>{q_open}, nullptr);
        const std::array<int32_t, 8> multi{pool[0], pool[1], pool[2], pool[3],
                                           pool[4], pool[5], pool[6], pool[7]};
        const auto rc = seppia::models::commit_spec_round_tokens(
            multi, 64, no_stops, c.get(), false);
        SEPPIA_TEST_EQ(rc.emit_tokens, 5);
        SEPPIA_TEST_EQ(rc.round_tokens, 5);
        SEPPIA_TEST_CHECK(rc.constraint_truncated && c->is_active());
        const auto pending = c->pending_forced_tokens();
        SEPPIA_TEST_CHECK(!pending.empty() && pending.back() == q_close);
    }

    {
        auto c = engine.wrap_thinking_guard(
            ThinkingGuardOptions{.budget_tokens = 256, .loop_ngram_tokens = 8, .max_new_tokens = 256},
            std::vector<int32_t>{q_open}, nullptr);
        for (int i = 0; i < 8; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
        LoopWideDrafter loop_drafter{};
        for (int rep = 0; rep < 4; ++rep) {
            for (int i = 0; i < 8; ++i) loop_drafter.pattern.push_back(pool[static_cast<std::size_t>(i)]);
        }
        const seppia::models::WideVerifyPolicy wide_pol{
            .max_decode_m = 8, .min_wide_draft_tokens = 15, .max_wide_draft_tokens = 63,
            .allow_sampled = true};
        std::array<int32_t, 64> wide_buf{};
        int raw_clipped = 0;
        const int bucket = wide_pol.plan(loop_drafter, wide_buf, 64, 4096, 200, 0.0f, c.get(),
                                         &raw_clipped);
        SEPPIA_TEST_EQ(raw_clipped, 7);
        SEPPIA_TEST_EQ(bucket, 0);
        SEPPIA_TEST_CHECK(!c->is_active());
    }

    {
        ResponseFormat rf{};
        rf.kind = ResponseFormatKind::json_schema;
        rf.is_strict = true;
        rf.schema_json =
            R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})";
        auto json_c = engine.create_constraint(rf, qfmt.no_thinking_prefill());
        SEPPIA_TEST_CHECK(json_c != nullptr && json_c->is_active());
        const int32_t brace = qfmt.tokenizer().encode("{", false)[0];
        int32_t bad_tok = -1;
        for (int32_t p : pool) {
            const int mark = json_c->checkpoint();
            const bool brace_ok = json_c->try_accept(brace);
            SEPPIA_TEST_CHECK(brace_ok);
            const bool valid_after_brace = json_c->try_accept(p);
            json_c->rollback_to(mark);
            if (!valid_after_brace) {
                bad_tok = p;
                break;
            }
        }
        SEPPIA_TEST_CHECK(bad_tok >= 0);
        const std::array<int32_t, 2> step_with_bad_bonus{brace, bad_tok};
        const auto rc = seppia::models::commit_spec_round_tokens(
            step_with_bad_bonus, 64, no_stops, json_c.get(), false);
        SEPPIA_TEST_EQ(rc.emit_tokens, 1);
        SEPPIA_TEST_EQ(rc.round_tokens, 1);
        SEPPIA_TEST_CHECK(rc.constraint_truncated && !rc.hit_stop);
    }
    seppia::perf::state().reset();
}

void test_control_token_json_and_optional_think() {
    seppia::test::TempDir tmp("seppia_nc_gram");
    nlohmann::json tj;
    tj["config"] = {
        {"pattern", "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s+"},
        {"num_vocab_tokens", 131072},
        {"default_vocab_size", 1024},
        {"default_num_special_tokens", 1000},
        {"version", "v15"},
    };
    tj["special_tokens"] = nlohmann::json::array({
        {{"rank", 0}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", 1}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", 2}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", 3}, {"token_str", "[INST]"}, {"is_control", true}},
        {{"rank", 4}, {"token_str", "[/INST]"}, {"is_control", true}},
        {{"rank", 5}, {"token_str", "[TOOL_CALLS]"}, {"is_control", true}},
        {{"rank", 6}, {"token_str", "[CALL_ID]"}, {"is_control", true}},
        {{"rank", 7}, {"token_str", "[ARGS]"}, {"is_control", true}},
        {{"rank", 34}, {"token_str", "[THINK]"}, {"is_control", true}},
        {{"rank", 35}, {"token_str", "[/THINK]"}, {"is_control", true}},
    });
    auto& vocab = tj["vocab"];
    vocab = nlohmann::json::array();
    auto b64_byte = [](uint8_t b) -> std::string {
        static constexpr char k_t[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out(4, '=');
        out[0] = k_t[(b >> 2) & 0x3F];
        out[1] = k_t[(b & 0x03) << 4];
        return out;
    };
    for (int i = 0; i < 256; ++i) {
        vocab.push_back({{"rank", i}, {"token_bytes", b64_byte(static_cast<uint8_t>(i))}});
    }
    {
        std::ofstream ofs(tmp.child("tekken.json"));
        ofs << tj.dump();
    }

    const Tokenizer tok = Tokenizer::load(tmp.path());
    const ChatDialect& dial = seppia::models::nemochonk::chat_dialect();
    const ChatFormat fmt =
        ChatFormat::from_parts(tok, std::string(dial.fallback_template), dial);
    GrammarEngine engine(fmt);

    const nlohmann::ordered_json tools = nlohmann::ordered_json::parse(
        R"([{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}])");
    ToolChoice tc{ToolChoiceKind::named, "read"};

    {
        auto c = engine.create_tool_constraint(tc, tools, false, true, {});
        SEPPIA_TEST_CHECK(c != nullptr);
        SEPPIA_TEST_CHECK(accept_sequence(
            *c, fmt.tokenizer(),
            "[TOOL_CALLS]read[CALL_ID]abc123456[ARGS]{\"path\":\"/tmp/x\"}</s>"));
        SEPPIA_TEST_CHECK(!c->is_active());
    }
    {
        auto c = engine.create_tool_constraint(tc, tools, false, true, {});
        SEPPIA_TEST_CHECK(c != nullptr);
        SEPPIA_TEST_CHECK(accept_sequence(
            *c, fmt.tokenizer(),
            "[THINK]planning[/THINK][TOOL_CALLS]read[CALL_ID]abc123456[ARGS]{\"path\":\"a\"}</s>"));
        SEPPIA_TEST_CHECK(!c->is_active());
    }
}

}  // namespace

int main() {
    return seppia::test::run("text_grammar", [] {
        test_json_object_and_leading_whitespace();
        test_issue37_schema_and_special_exclusion();
        test_think_trigger_and_rollback();
        test_inkling_trigger_and_soft_stop();
        test_invalid_schema_throws();
        test_thinking_guard_budget_and_loop_exact();
        test_thinking_guard_rollback_and_zero_false_latch();
        test_thinking_guard_composition_and_non_thinking_noop();
        test_thinking_guard_close_note_and_rollback();
        test_thinking_guard_mid_round_and_forced_tokens();
        test_thinking_guard_solo_gate_boundaries();
        test_thinking_guard_spec_round_forcing_close();
        test_control_token_json_and_optional_think();
    });
}
