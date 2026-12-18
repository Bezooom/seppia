#pragma once

#include "text/chat.h"
#include "text/jinja.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace seppia::text::detail {

struct RenderCache;

struct FormatData {
    Tokenizer tokenizer;
    JinjaTemplate chat_template;
    ChatDialect dialect;
    int32_t turn_open_id = -1;
    int32_t turn_close_id = -1;
    int32_t text_channel_id = -1;
    int32_t thinking_channel_id = -1;
    int32_t tool_json_channel_id = -1;
    int32_t think_open_id = -1;
    int32_t think_close_id = -1;
    int32_t tool_open_id = -1;
    int32_t tool_close_id = -1;
    int32_t tool_args_id = -1;
    int32_t tool_call_id_id = -1;
    int32_t image_placeholder_id = -1;
    std::unordered_set<int32_t> stop_ids;
    std::vector<int32_t> grammar_hard_stop_ids;
    std::unordered_map<int32_t, int> content_kind;
    std::unique_ptr<RenderCache> cache;

    FormatData(Tokenizer tok, JinjaTemplate tmpl, ChatDialect d);
    ~FormatData() noexcept;
    FormatData(const FormatData&) = delete;
    FormatData& operator=(const FormatData&) = delete;

    bool is_inline_tags() const noexcept { return dialect.framing == ChatFraming::inline_tags; }
    ToolFraming effective_tool_framing() const noexcept {
        if (dialect.tool_framing != ToolFraming::structured_channel) return dialect.tool_framing;
        return is_inline_tags() ? ToolFraming::inline_xml : ToolFraming::structured_channel;
    }
    std::string_view think_open_tag() const noexcept {
        return dialect.think_open.empty() ? std::string_view("<think>") : dialect.think_open;
    }
    std::string_view think_close_tag() const noexcept {
        return dialect.think_close.empty() ? std::string_view("</think>") : dialect.think_close;
    }
    std::string_view tool_open_tag() const noexcept {
        return dialect.tool_open.empty() ? std::string_view("<tool_call>") : dialect.tool_open;
    }
    std::string_view tool_close_tag() const noexcept {
        return dialect.tool_close.empty() ? std::string_view("</tool_call>") : dialect.tool_close;
    }
};

inline const nlohmann::ordered_json* get_field(const nlohmann::ordered_json& object,
                                               const char* key) {
    if (!object.is_object()) return nullptr;
    const auto it = object.find(key);
    return it == object.end() ? nullptr : &*it;
}

inline bool is_none(const nlohmann::ordered_json* v) noexcept {
    return v == nullptr || v->is_null();
}

}  // namespace seppia::text::detail
