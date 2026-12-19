#pragma once

#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::gguf {
class File;
}

namespace seppia::text {

inline constexpr std::string_view k_effort_levels[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};

enum class ChatFraming : uint8_t {
    structured_header = 0,
    inline_tags,
};

enum class EffortPolicy : uint8_t {
    passthrough = 0,
    quantized_four_tier,
    three_tier_lhm,
};

enum class ToolFraming : uint8_t {
    structured_channel = 0,
    inline_xml = 1,
    control_token_json = 2,
};

struct TagToolSpec {
    std::string_view invoke_open;
    std::string_view invoke_name_close;
    std::string_view invoke_close;
    std::string_view param_open;
    std::string_view param_name_close;
    std::string_view param_close;
    std::string_view param_string_true_attr;
    std::string_view param_string_false_attr;

    constexpr bool active() const noexcept {
        return !invoke_open.empty() && !invoke_name_close.empty() && !invoke_close.empty() &&
               !param_open.empty() && !param_name_close.empty() && !param_close.empty();
    }
};

static_assert(std::is_trivially_copyable_v<TagToolSpec>);
static_assert(!std::is_polymorphic_v<TagToolSpec>);

struct ChatDialect {
    std::string_view name;
    ChatFraming framing = ChatFraming::structured_header;
    EffortPolicy effort_policy = EffortPolicy::passthrough;

    bool strip_generation_tags = false;
    bool require_template = false;
    bool add_generation_prompt = false;
    bool normalize_content_parts = false;
    bool trim_stream_text = false;
    bool strip_leading_newline_after_think = false;

    std::string_view probe_token;
    std::string_view probe_token_alt;

    std::string_view turn_open;
    std::string_view turn_close;
    std::string_view text_channel;
    std::string_view thinking_channel;
    std::string_view tool_json_channel;
    std::string_view tool_text_channel;
    std::string_view tool_error_channel;

    std::string_view think_open;
    std::string_view think_close;
    std::string_view tool_open;
    std::string_view tool_close;

    std::array<std::string_view, 5> required_stops{};
    std::array<std::string_view, 2> optional_stops{};
    std::array<std::string_view, 2> grammar_hard_stops{};

    std::string_view image_placeholder;
    int32_t fallback_image_placeholder_id = -1;
    std::string_view fallback_template{};
    std::array<std::string_view, 2> required_template_tokens{};
    TagToolSpec tag_tools{};
    ToolFraming tool_framing = ToolFraming::structured_channel;
    std::string_view tool_args_sep{};
    std::string_view tool_call_id_sep{};
};

static_assert(std::is_trivially_copyable_v<ChatDialect>);
static_assert(!std::is_polymorphic_v<ChatDialect>);

struct ChatError : std::runtime_error {
    std::string param;
    explicit ChatError(const std::string& message, std::string param_name = "messages")
        : std::runtime_error(message), param(std::move(param_name)) {}
};

struct ChatOptions {
    nlohmann::ordered_json reasoning_effort;
    nlohmann::ordered_json enable_thinking = true;
    nlohmann::ordered_json template_kwargs = nlohmann::ordered_json::object();
    bool force_tool_call = false;
};

struct StreamOptions {
    std::vector<std::string> stop;
    std::function<std::string()> id_factory;
    bool accumulate = true;
    bool parse_think_tags = false;
    bool parallel_tool_calls = true;
    nlohmann::ordered_json tools;
};

struct RenderedPrompt {
    std::vector<int32_t> ids;
    std::string text;
    std::vector<int32_t> prefill_ids;
    int gen_prompt_tokens = 0;
};

struct ToolCallDelta {
    int index = 0;
    std::optional<std::string> id;
    std::optional<std::string> name;
    std::string arguments;
    bool operator==(const ToolCallDelta&) const = default;
};

struct Delta {
    std::string reasoning_content;
    std::string content;
    std::optional<ToolCallDelta> tool_call;
    bool operator==(const Delta&) const = default;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;
    bool operator==(const ToolCall&) const = default;
};

struct Completion {
    std::string reasoning_content;
    std::string content;
    std::vector<ToolCall> tool_calls;
    std::optional<std::string> finish_reason;
    std::optional<std::string> stop_sequence;
    int reasoning_tokens = 0;
};

std::vector<Delta> merge_deltas(const std::vector<Delta>& deltas);
nlohmann::ordered_json normalize_effort(const nlohmann::ordered_json& effort);

namespace detail {
struct FormatData;
}

class StreamParser {
  public:
    void feed(int32_t token, std::vector<Delta>& out);
    std::vector<Delta> feed(int32_t token);
    void finish(std::vector<Delta>& out);
    std::vector<Delta> finish();

    bool finished() const noexcept {
        return saw_stop_token_ || stopped_by_string_ || stopped_by_tool_limit_ ||
               finish_reason_.has_value();
    }
    Completion result() const;
    int num_tokens() const noexcept { return num_tokens_; }
    int reasoning_tokens() const noexcept { return reasoning_tokens_; }
    const std::optional<std::string>& finish_reason() const noexcept { return finish_reason_; }
    const std::optional<std::string>& stop_sequence() const noexcept { return matched_stop_; }
    std::size_t pending_utf8_bytes() const noexcept { return pending_utf8_.size(); }
    std::size_t held_stop_bytes() const noexcept { return hold_.size(); }
    std::size_t pending_tag_bytes() const noexcept { return tag_buf_.size(); }

  private:
    friend class ChatFormat;
    enum class State { outside, header, body };
    enum class Kind { none, thinking, text, tool_json, tool_xml, tool_token_json };

    struct JsonStringTracker {
        bool in_string = false;
        bool escape = false;

        void feed(char ch) noexcept {
            if (in_string) {
                if (escape) {
                    escape = false;
                } else if (ch == '\\') {
                    escape = true;
                } else if (ch == '"') {
                    in_string = false;
                }
            } else if (ch == '"') {
                in_string = true;
            }
        }

        void feed(std::string_view text) noexcept {
            for (const char ch : text) feed(ch);
        }
    };

    struct TokenJsonState {
        enum class Phase : uint8_t { name, call_id, args, between_calls };
        Phase phase = Phase::name;
        std::string id;
        std::string name;
        std::string args_buf;
        int brace_depth = 0;
        JsonStringTracker json_str{};
        bool args_started = false;
        bool saw_open_brace = false;
    };

    struct ToolState {
        int index = 0;
        std::string id;
        std::string header;
        std::string prefix_buf;
        std::string pending_args;
        std::optional<std::string> name;
        JsonStringTracker json_str{};
        bool prefix_matched = false;
    };

    struct XmlState {
        enum class Phase { open, function, value, raw };
        Phase phase = Phase::open;
        std::string buf;
        std::string key;
        std::size_t scanned = 0;
        JsonStringTracker raw_json_str{};
        bool raw_is_json = false;
        bool any_function = false;
        bool any_param = false;
        std::optional<bool> param_is_string;
    };

    struct Trim {
        bool started = false;
        std::string hold;
        std::string push(std::string_view text);
    };

    StreamParser(std::shared_ptr<const detail::FormatData> fmt, StreamOptions options);

    std::string decode_ids(std::span<const int32_t> ids) const;
    std::string detok_push(int32_t token);
    std::string detok_flush();
    void begin_body(Kind kind);
    void end_body(std::vector<Delta>& out);
    void end_text(std::vector<Delta>& out);
    void route(std::string_view text, std::vector<Delta>& out);
    bool probe_think_tool(int32_t tok, std::vector<Delta>& out);
    void release_think_tool(std::vector<Delta>& out);
    void route_text(std::string_view text, std::vector<Delta>& out);
    void emit_reasoning(std::string_view text, std::vector<Delta>& out);
    void emit_content(std::string_view text, std::vector<Delta>& out);
    void push_text(std::string_view text, std::vector<Delta>& out);
    void push_think_tagged(std::string_view text, std::vector<Delta>& out);
    void flush_think_tag_buf(std::vector<Delta>& out);
    void push_inline_tool_text(std::string_view text, std::vector<Delta>& out);
    void announce_tool(ToolState& t, std::vector<Delta>& out);
    void emit_tool_args(const ToolState& t, std::string_view args, std::vector<Delta>& out);
    void flush_pending_args(ToolState& t, std::vector<Delta>& out);
    void push_tool_text(std::string_view text, std::vector<Delta>& out);
    void close_tool(std::vector<Delta>& out);
    void push_xml(std::string_view text, std::vector<Delta>& out);
    bool step_xml(std::vector<Delta>& out);
    void leave_xml(std::size_t close_at, std::vector<Delta>& out);
    void close_xml(std::vector<Delta>& out);
    void open_function(std::string_view name, std::vector<Delta>& out);
    void emit_param(std::string_view value, std::vector<Delta>& out);
    void close_function(std::vector<Delta>& out);
    void close_raw(std::string_view body, std::vector<Delta>& out);
    bool in_json_string() const noexcept;
    bool commit_token_json(std::vector<Delta>& out);
    void fallback_token_json(std::vector<Delta>& out);
    void push_token_json(std::string_view text, std::vector<Delta>& out);
    void close_token_json(std::vector<Delta>& out);

    std::shared_ptr<const detail::FormatData> fmt_;
    std::vector<std::string> stop_;
    std::size_t hold_len_ = 0;
    std::function<std::string()> new_id_;
    nlohmann::ordered_json tools_;
    bool accumulate_ = true;
    bool parse_think_tags_ = false;
    bool parallel_tool_calls_ = true;
    bool in_think_tag_ = false;
    bool strip_post_think_newline_ = false;
    State state_ = State::outside;
    std::vector<int32_t> header_ids_;
    std::string header_;
    Kind kind_ = Kind::none;
    std::string pending_utf8_;
    std::string hold_;
    std::string tag_buf_;
    std::string tool_tag_buf_;
    std::string think_tool_hold_;
    std::size_t think_tool_tag_len_ = 0;
    int think_tool_tokens_ = 0;
    bool think_tool_probe_ = false;
    std::optional<ToolState> tool_;
    XmlState xml_;
    TokenJsonState token_json_;
    Trim trim_reasoning_;
    Trim trim_content_;
    std::string reasoning_;
    std::string content_;
    std::vector<ToolCall> tool_calls_;
    int tool_call_count_ = 0;
    int num_tokens_ = 0;
    int reasoning_tokens_ = 0;
    bool saw_stop_token_ = false;
    bool stopped_by_string_ = false;
    bool stopped_by_tool_limit_ = false;
    std::optional<std::string> finish_reason_;
    std::optional<std::string> matched_stop_;
};

class ChatFormat {
  public:
    static const ChatDialect* match_dialect(const Tokenizer& tokenizer,
                                            std::span<const ChatDialect> dialects) noexcept;
    static ChatFormat load(const std::filesystem::path& model_path, const ChatDialect& dialect);
    static ChatFormat load(const std::filesystem::path& model_path,
                           std::span<const ChatDialect> dialects);
    static ChatFormat from_gguf(const gguf::File& file, const ChatDialect& dialect);
    static ChatFormat from_gguf(const gguf::File& file, std::span<const ChatDialect> dialects);
    static ChatFormat from_parts(Tokenizer tokenizer, const std::string& chat_template,
                                 const ChatDialect& dialect);
    static ChatFormat from_parts(Tokenizer tokenizer, const std::string& chat_template,
                                 std::span<const ChatDialect> dialects);

    RenderedPrompt render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                          const ChatOptions& options) const;
    StreamParser parser(std::span<const int32_t> prefill_ids, StreamOptions options) const;
    StreamParser parser(std::span<const int32_t> prefill_ids, std::vector<std::string> stop = {},
                        std::function<std::string()> id_factory = {}) const;
    Completion parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids = {},
                     std::vector<std::string> stop = {}, std::function<std::string()> id_factory = {}) const;
    struct GrammarSpec {
        std::optional<int32_t> trigger_token;
        std::optional<int32_t> soft_stop_token;
        std::vector<int32_t> hard_stop_ids;
        std::optional<int32_t> think_open_token;
        std::optional<int32_t> think_close_token;
        std::optional<int32_t> tool_open_token;
        std::optional<int32_t> tool_close_token;
        std::optional<int32_t> turn_open_token;
        std::optional<int32_t> tool_json_channel_token;
        bool is_inline_tags = false;
        std::string_view tool_open;
        std::string_view tool_close;
        TagToolSpec tag_tools{};
        ToolFraming tool_framing = ToolFraming::structured_channel;
        std::optional<int32_t> tool_args_sep_token;
        std::optional<int32_t> tool_call_id_sep_token;
    };

    std::vector<int32_t> stop_ids() const;
    std::vector<int32_t> no_thinking_prefill() const;
    GrammarSpec grammar_spec() const;
    std::string decode(std::span<const int32_t> ids) const;
    const Tokenizer& tokenizer() const;
    const ChatDialect& dialect() const noexcept;
    int32_t image_placeholder_id() const noexcept;

  private:
    explicit ChatFormat(std::shared_ptr<const detail::FormatData> data) : data_(std::move(data)) {}
    std::shared_ptr<const detail::FormatData> data_;
};

}
