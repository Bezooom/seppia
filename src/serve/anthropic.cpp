#include "serve/protocol.h"

#include <algorithm>
#include <string>
#include <utility>

namespace seppia::serve {
namespace {

bool check_cache_control(const Json& obj, int& total_breakpoints) {
    if (!obj.is_object()) return false;
    const auto it = obj.find("cache_control");
    if (it == obj.end() || it->is_null()) return false;
    if (!it->is_object()) {
        throw BadRequest("'cache_control' must be an object", "cache_control");
    }
    const std::string* type = str_at(*it, "type");
    if (type == nullptr || *type != "ephemeral") {
        throw BadRequest("unsupported 'cache_control.type': expected 'ephemeral'", "cache_control");
    }
    ++total_breakpoints;
    if (total_breakpoints > 4) {
        throw BadRequest("at most 4 'cache_control' breakpoints are supported", "cache_control");
    }
    return true;
}

void push_breakpoint(CacheBreakpointPlan* plan, int msg_index) {
    if (plan == nullptr || msg_index < 0) return;
    if (plan->count > 0 && plan->message_indices[static_cast<std::size_t>(plan->count - 1)] == msg_index) {
        return;
    }
    if (plan->count < 4) {
        plan->message_indices[static_cast<std::size_t>(plan->count++)] = msg_index;
    }
}

bool convert_anthropic_user_blocks(const Json& blocks, Json& out_messages, int& total_breakpoints) {
    bool has_bp = false;
    Json user_parts = Json::array();
    Json tool_images = Json::array();
    auto flush_user = [&] {
        if (!user_parts.empty()) {
            out_messages.push_back(Json{{"role", "user"}, {"content", std::move(user_parts)}});
            user_parts = Json::array();
        }
    };
    auto flush_tool_images = [&] {
        if (!tool_images.empty()) {
            out_messages.push_back(Json{{"role", "user"}, {"content", std::move(tool_images)}});
            tool_images = Json::array();
        }
    };

    for (const Json& block : blocks) {
        if (block.is_string()) {
            flush_tool_images();
            user_parts.push_back(Json{{"type", "text"}, {"text", block}});
            continue;
        }
        if (!block.is_object()) {
            throw BadRequest("user content block must be a string or an object", "messages");
        }
        if (check_cache_control(block, total_breakpoints)) has_bp = true;
        const std::string* type = str_at(block, "type");
        if (type && *type == "tool_result") {
            flush_user();
            const std::string* call_id = str_at(block, "tool_use_id");
            if (!call_id || call_id->empty()) {
                throw BadRequest("tool_result block requires 'tool_use_id'", "messages");
            }
            const auto content_it = block.find("content");
            std::string text = content_it == block.end()
                                   ? std::string{}
                                   : flatten_text_blocks(*content_it, "messages");
            if (const auto err_it = block.find("is_error");
                err_it != block.end() && err_it->is_boolean() && err_it->get<bool>()) {
                text = "[Tool Error]\n" + text;
            }
            out_messages.push_back(
                Json{{"role", "tool"}, {"tool_call_id", *call_id}, {"content", std::move(text)}});
            if (content_it != block.end() && content_it->is_array()) {
                for (const Json& sub : *content_it) {
                    if (sub.is_string()) continue;
                    if (!sub.is_object()) {
                        throw BadRequest("tool_result content block must be a string or an object",
                                         "messages");
                    }
                    if (check_cache_control(sub, total_breakpoints)) has_bp = true;
                    const std::string* sub_type = str_at(sub, "type");
                    if (sub_type && *sub_type == "image") {
                        tool_images.push_back(sub);
                    } else if (!sub_type || *sub_type != "text") {
                        throw BadRequest(
                            "unsupported tool_result content block type: " +
                                (sub_type ? *sub_type : std::string("<missing>")),
                            "messages");
                    }
                }
            }
        } else if (type && *type == "image") {
            flush_tool_images();
            user_parts.push_back(block);
        } else if (type && *type == "text") {
            flush_tool_images();
            const std::string* t = str_at(block, "text");
            if (!t) throw BadRequest("text block requires string 'text'", "messages");
            user_parts.push_back(Json{{"type", "text"}, {"text", *t}});
        } else {
            throw BadRequest(
                "unsupported content block type: " + (type ? *type : std::string("<missing>")),
                "messages");
        }
    }
    flush_tool_images();
    flush_user();
    return has_bp;
}

bool convert_anthropic_assistant_blocks(const Json& blocks, Json& out_messages,
                                        int& total_breakpoints) {
    bool has_bp = false;
    std::string text;
    std::string thinking;
    Json tool_calls = Json::array();
    for (const Json& block : blocks) {
        if (block.is_string()) {
            text += block.get<std::string>();
            continue;
        }
        if (!block.is_object()) {
            throw BadRequest("assistant content block must be a string or an object", "messages");
        }
        if (check_cache_control(block, total_breakpoints)) has_bp = true;
        const std::string* type = str_at(block, "type");
        if (type && *type == "text") {
            const std::string* t = str_at(block, "text");
            if (!t) throw BadRequest("text block requires string 'text'", "messages");
            text += *t;
        } else if (type && *type == "thinking") {
            const std::string* t = str_at(block, "thinking");
            if (!t) throw BadRequest("thinking block requires string 'thinking'", "messages");
            thinking += *t;
        } else if (type && *type == "tool_use") {
            const std::string* id = str_at(block, "id");
            const std::string* name = str_at(block, "name");
            if (!id || !name) throw BadRequest("tool_use block requires 'id' and 'name'", "messages");
            const auto input_it = block.find("input");
            const std::string args =
                input_it == block.end() || input_it->is_null() ? "{}" : input_it->dump();
            tool_calls.push_back(Json{{"id", *id},
                                      {"type", "function"},
                                      {"function", {{"name", *name}, {"arguments", args}}}});
        } else {
            throw BadRequest(
                "unsupported assistant content block type: " +
                    (type ? *type : std::string("<missing>")),
                "messages");
        }
    }
    Json msg{{"role", "assistant"}, {"content", text}};
    if (!thinking.empty()) msg["reasoning_content"] = std::move(thinking);
    if (!tool_calls.empty()) msg["tool_calls"] = std::move(tool_calls);
    out_messages.push_back(std::move(msg));
    return has_bp;
}

struct AnthropicInputUsage {
    int input_tokens = 0;
    int cache_read_input_tokens = 0;
    int cache_creation_input_tokens = 0;
};

AnthropicInputUsage split_anthropic_input(int prompt_tokens, int cached_tokens,
                                          int cache_created_tokens) noexcept {
    const int total = std::max(0, prompt_tokens);
    const int cache_read = std::clamp(cached_tokens, 0, total);
    const int cache_creation = std::clamp(cache_created_tokens, 0, total - cache_read);
    return {total - cache_read - cache_creation, cache_read, cache_creation};
}

class AnthropicSseWriter final : public SseWriter {
  public:
    AnthropicSseWriter(SseSink& sink, std::string_view job_id, std::string_view model_id,
                       int input_tokens)
        : sink_(sink), job_id_(job_id), model_id_(model_id), prompt_tokens_(input_tokens) {}

    void on_prefill_ready(int cached_tokens, int cache_created_tokens) override {
        set_cache_usage(cached_tokens, cache_created_tokens);
        ensure_started(cached_tokens_, cache_created_tokens_);
    }

    void set_cache_usage(int cached_tokens, int cache_created_tokens) override {
        cached_tokens_ = cached_tokens;
        cache_created_tokens_ = cache_created_tokens;
    }

    void write_delta(const text::Delta& d, int) override {
        ensure_started(cached_tokens_, cache_created_tokens_);
        if (!d.reasoning_content.empty()) {
            if (block_ != Block::thinking) {
                close_block();
                ++block_index_;
                block_ = Block::thinking;
                emitted_any_block_ = true;
                sink_.write(sse_event_frame(
                    "content_block_start",
                    Json{{"type", "content_block_start"},
                         {"index", block_index_},
                         {"content_block",
                          {{"type", "thinking"}, {"thinking", ""}, {"signature", ""}}}}));
            }
            sink_.write(sse_event_frame(
                "content_block_delta",
                Json{{"type", "content_block_delta"},
                     {"index", block_index_},
                     {"delta", {{"type", "thinking_delta"}, {"thinking", d.reasoning_content}}}}));
        }
        if (!d.content.empty()) {
            if (block_ != Block::text) {
                close_block();
                ++block_index_;
                block_ = Block::text;
                emitted_any_block_ = true;
                sink_.write(sse_event_frame(
                    "content_block_start",
                    Json{{"type", "content_block_start"},
                         {"index", block_index_},
                         {"content_block", {{"type", "text"}, {"text", ""}}}}));
            }
            sink_.write(sse_event_frame(
                "content_block_delta",
                Json{{"type", "content_block_delta"},
                     {"index", block_index_},
                     {"delta", {{"type", "text_delta"}, {"text", d.content}}}}));
        }
        if (d.tool_call.has_value()) {
            const text::ToolCallDelta& tc = *d.tool_call;
            if (block_ != Block::tool || tc.index != active_tool_index_) {
                close_block();
                ++block_index_;
                block_ = Block::tool;
                emitted_any_block_ = true;
                active_tool_index_ = tc.index;
                sink_.write(sse_event_frame(
                    "content_block_start",
                    Json{{"type", "content_block_start"},
                         {"index", block_index_},
                         {"content_block",
                          {{"type", "tool_use"},
                           {"id", tc.id.value_or("call_" + std::to_string(tc.index))},
                           {"name", tc.name.value_or("")},
                           {"input", Json::object()}}}}));
            }
            if (!tc.arguments.empty()) {
                sink_.write(sse_event_frame(
                    "content_block_delta",
                    Json{{"type", "content_block_delta"},
                         {"index", block_index_},
                         {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments}}}}));
            }
        }
    }

    void finish(const std::optional<std::string>& finish_reason,
                const std::optional<std::string>& stop_sequence, int output_tokens,
                int cached_tokens, int, const std::optional<GenerateStats>&,
                int cache_created_tokens) override {
        ensure_started(cached_tokens, cache_created_tokens);
        if (!emitted_any_block_) {
            ++block_index_;
            block_ = Block::text;
            emitted_any_block_ = true;
            sink_.write(sse_event_frame(
                "content_block_start",
                Json{{"type", "content_block_start"},
                     {"index", block_index_},
                     {"content_block", {{"type", "text"}, {"text", ""}}}}));
        }
        close_block();
        const AnthropicInputUsage u =
            split_anthropic_input(prompt_tokens_, cached_tokens, cache_created_tokens);
        sink_.write(sse_event_frame(
            "message_delta",
            Json{{"type", "message_delta"},
                 {"delta",
                  {{"stop_reason",
                    anthropic_stop_reason(finish_reason, stop_sequence.has_value())},
                   {"stop_sequence", stop_sequence ? Json(*stop_sequence) : Json(nullptr)}}},
                 {"usage",
                  {{"input_tokens", u.input_tokens},
                   {"output_tokens", output_tokens},
                   {"cache_read_input_tokens", u.cache_read_input_tokens},
                   {"cache_creation_input_tokens", u.cache_creation_input_tokens}}}}));
        sink_.write(sse_event_frame("message_stop", Json{{"type", "message_stop"}}));
    }

    void fail(std::string_view message, int) override {
        close_block();
        sink_.write(sse_event_frame("error", anthropic_error_body(500, message)));
    }

  private:
    enum class Block { none, thinking, text, tool };

    void ensure_started(int cached_tokens, int cache_created_tokens) {
        if (started_) return;
        started_ = true;
        const AnthropicInputUsage u =
            split_anthropic_input(prompt_tokens_, cached_tokens, cache_created_tokens);
        sink_.write(sse_event_frame(
            "message_start",
            Json{{"type", "message_start"},
                 {"message",
                  {{"id", "msg_" + job_id_},
                   {"type", "message"},
                   {"role", "assistant"},
                   {"model", model_id_},
                   {"content", Json::array()},
                   {"stop_reason", nullptr},
                   {"stop_sequence", nullptr},
                   {"usage",
                    {{"input_tokens", u.input_tokens},
                     {"output_tokens", 0},
                     {"cache_read_input_tokens", u.cache_read_input_tokens},
                     {"cache_creation_input_tokens", u.cache_creation_input_tokens}}}}}}));
    }

    void close_block() {
        if (block_ == Block::none) return;
        sink_.write(sse_event_frame(
            "content_block_stop", Json{{"type", "content_block_stop"}, {"index", block_index_}}));
        block_ = Block::none;
    }

    SseSink& sink_;
    std::string job_id_;
    std::string model_id_;
    int prompt_tokens_ = 0;
    int cached_tokens_ = 0;
    int cache_created_tokens_ = 0;
    bool started_ = false;
    Block block_ = Block::none;
    bool emitted_any_block_ = false;
    int block_index_ = -1;
    int active_tool_index_ = -1;
};

}  // namespace

Json anthropic_to_chat_body(const Json& body, bool require_max_tokens,
                            CacheBreakpointPlan* cache_plan_out) {
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    if (cache_plan_out != nullptr) *cache_plan_out = CacheBreakpointPlan{};
    int total_breakpoints = 0;

    Json out = Json::object();
    if (const auto model = body.find("model"); model != body.end() && !model->is_null()) {
        out["model"] = *model;
    }
    if (const auto max_tok = body.find("max_tokens"); max_tok != body.end() && !max_tok->is_null()) {
        out["max_tokens"] = *max_tok;
    } else if (require_max_tokens) {
        throw BadRequest("'max_tokens' is required", "max_tokens");
    }

    Json messages = Json::array();
    bool sys_bp = false;
    if (const auto sys = body.find("system"); sys != body.end() && !sys->is_null()) {
        if (sys->is_array()) {
            for (const Json& block : *sys) {
                if (check_cache_control(block, total_breakpoints)) sys_bp = true;
            }
        }
        const std::string sys_text = flatten_text_blocks(*sys, "system");
        if (!sys_text.empty()) {
            messages.push_back(Json{{"role", "system"}, {"content", sys_text}});
            if (sys_bp) push_breakpoint(cache_plan_out, static_cast<int>(messages.size()) - 1);
        }
    }

    if (const auto tools = body.find("tools"); tools != body.end() && !tools->is_null()) {
        if (!tools->is_array()) throw BadRequest("'tools' must be an array", "tools");
        Json mapped = Json::array();
        bool tool_bp = false;
        for (const Json& t : *tools) {
            if (!t.is_object()) continue;
            if (check_cache_control(t, total_breakpoints)) tool_bp = true;
            if (t.contains("function")) {
                mapped.push_back(t);
                continue;
            }
            mapped.push_back(make_function_tool(t, "input_schema", "tools"));
        }
        if (tool_bp && !messages.empty()) {
            push_breakpoint(cache_plan_out, static_cast<int>(messages.size()) - 1);
        }
        out["tools"] = std::move(mapped);
    }

    const auto msgs_it = body.find("messages");
    if (msgs_it == body.end() || !msgs_it->is_array() || msgs_it->empty()) {
        throw BadRequest("'messages' must be a non-empty array", "messages");
    }
    for (const Json& m : *msgs_it) {
        if (!m.is_object()) throw BadRequest("each message must be an object", "messages");
        const std::string* role = str_at(m, "role");
        if (!role) throw BadRequest("each message must have a string 'role'", "messages");
        bool msg_bp = check_cache_control(m, total_breakpoints);
        const auto content_it = m.find("content");
        if (content_it == m.end() || content_it->is_null()) {
            messages.push_back(Json{{"role", *role}, {"content", ""}});
        } else if (content_it->is_string()) {
            messages.push_back(Json{{"role", *role}, {"content", *content_it}});
        } else if (!content_it->is_array()) {
            throw BadRequest("'content' must be a string or an array", "messages");
        } else if (*role == "user") {
            if (convert_anthropic_user_blocks(*content_it, messages, total_breakpoints)) {
                msg_bp = true;
            }
        } else if (*role == "assistant") {
            if (convert_anthropic_assistant_blocks(*content_it, messages, total_breakpoints)) {
                msg_bp = true;
            }
        } else {
            for (const Json& b : *content_it) {
                if (check_cache_control(b, total_breakpoints)) msg_bp = true;
            }
            messages.push_back(
                Json{{"role", *role}, {"content", flatten_text_blocks(*content_it, "messages")}});
        }
        if (msg_bp && !messages.empty()) {
            push_breakpoint(cache_plan_out, static_cast<int>(messages.size()) - 1);
        }
    }
    out["messages"] = std::move(messages);

    if (const auto tc = body.find("tool_choice"); tc != body.end() && !tc->is_null()) {
        if (tc->is_string()) {
            out["tool_choice"] = *tc;
        } else if (tc->is_object()) {
            if (const auto dp = tc->find("disable_parallel_tool_use");
                dp != tc->end() && !dp->is_null()) {
                if (!dp->is_boolean()) {
                    throw BadRequest("'tool_choice.disable_parallel_tool_use' must be a boolean",
                                     "tool_choice");
                }
                if (dp->get<bool>()) out["parallel_tool_calls"] = false;
            }
            const std::string* type = str_at(*tc, "type");
            if (type && *type == "auto") out["tool_choice"] = "auto";
            else if (type && *type == "any") out["tool_choice"] = "required";
            else if (type && *type == "none") out["tool_choice"] = "none";
            else if (type && *type == "tool") {
                const std::string* name = str_at(*tc, "name");
                if (!name || name->empty()) {
                    throw BadRequest("'tool_choice.name' is required when type is 'tool'",
                                     "tool_choice");
                }
                out["tool_choice"] = make_named_tool_choice(*name);
            } else {
                throw BadRequest("unsupported 'tool_choice.type'", "tool_choice");
            }
        } else {
            throw BadRequest("'tool_choice' must be an object or string", "tool_choice");
        }
    }

    if (const auto th = body.find("thinking"); th != body.end() && !th->is_null()) {
        if (!th->is_object()) throw BadRequest("'thinking' must be an object", "thinking");
        const std::string* type = str_at(*th, "type");
        if (!type) throw BadRequest("'thinking.type' must be a string", "thinking");
        if (*type == "disabled") {
            out["enable_thinking"] = false;
        } else if (*type == "enabled" || *type == "adaptive") {
            out["enable_thinking"] = true;
            if (const auto bt = th->find("budget_tokens"); bt != th->end() && !bt->is_null()) {
                out["thinking_budget_tokens"] = *bt;
            }
        } else {
            throw BadRequest("unsupported 'thinking.type': " + *type, "thinking");
        }
    }

    if (const auto oc = body.find("output_config"); oc != body.end() && !oc->is_null()) {
        if (!oc->is_object()) {
            throw BadRequest("'output_config' must be an object", "output_config");
        }
        if (const auto fmt = oc->find("format"); fmt != oc->end() && !fmt->is_null()) {
            if (!fmt->is_object()) {
                throw BadRequest("'output_config.format' must be an object", "output_config");
            }
            const std::string* type = str_at(*fmt, "type");
            if (!type) {
                throw BadRequest("'output_config.format.type' must be a string", "output_config");
            }
            if (*type == "json_schema") {
                const auto schema_it = fmt->find("schema");
                if (schema_it == fmt->end() || !schema_it->is_object()) {
                    throw BadRequest("'output_config.format.schema' must be an object",
                                     "output_config");
                }
                out["response_format"] = Json{
                    {"type", "json_schema"},
                    {"json_schema", {{"name", "output"}, {"schema", *schema_it}}},
                };
            } else if (*type == "json_object") {
                out["response_format"] = Json{{"type", "json_object"}};
            } else if (*type != "text") {
                throw BadRequest("unsupported 'output_config.format.type': " + *type,
                                 "output_config");
            }
        }
    }

    if (const auto stop = body.find("stop_sequences"); stop != body.end() && !stop->is_null()) {
        out["stop"] = *stop;
    }
    for (const char* k :
         {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
          "repeat_penalty", "repetition_penalty", "repeat_last_n", "seed", "stream"}) {
        if (const auto it = body.find(k); it != body.end() && !it->is_null()) out[k] = *it;
    }
    return out;
}

std::string anthropic_stop_reason(const std::optional<std::string>& finish_reason,
                                  bool has_stop_sequence) {
    if (has_stop_sequence) return "stop_sequence";
    if (!finish_reason.has_value()) return "end_turn";
    if (*finish_reason == "length") return "max_tokens";
    if (*finish_reason == "tool_calls") return "tool_use";
    return "end_turn";
}

Json anthropic_message_json(std::string_view id, std::string_view model_id,
                            const text::Completion& result, int input_tokens,
                            int output_tokens, int cached_tokens, int cache_created_tokens) {
    Json content = Json::array();
    if (!result.reasoning_content.empty()) {
        content.push_back(Json{
            {"type", "thinking"}, {"thinking", result.reasoning_content}, {"signature", ""}});
    }
    if (!result.content.empty() || (result.reasoning_content.empty() && result.tool_calls.empty())) {
        content.push_back(Json{{"type", "text"}, {"text", result.content}});
    }
    for (const text::ToolCall& tc : result.tool_calls) {
        Json parsed_input = Json::object();
        if (!tc.arguments.empty()) {
            try {
                parsed_input = Json::parse(tc.arguments);
                if (!parsed_input.is_object()) parsed_input = Json{{"raw", std::move(parsed_input)}};
            } catch (...) {
                parsed_input = Json{{"raw", tc.arguments}};
            }
        }
        content.push_back(Json{{"type", "tool_use"},
                               {"id", tc.id},
                               {"name", tc.name},
                               {"input", std::move(parsed_input)}});
    }

    const AnthropicInputUsage u =
        split_anthropic_input(input_tokens, cached_tokens, cache_created_tokens);
    return Json{{"id", std::string("msg_") + std::string(id)},
                {"type", "message"},
                {"role", "assistant"},
                {"model", model_id},
                {"content", std::move(content)},
                {"stop_reason",
                 anthropic_stop_reason(result.finish_reason, result.stop_sequence.has_value())},
                {"stop_sequence",
                 result.stop_sequence ? Json(*result.stop_sequence) : Json(nullptr)},
                {"usage",
                 {{"input_tokens", u.input_tokens},
                  {"output_tokens", output_tokens},
                  {"cache_read_input_tokens", u.cache_read_input_tokens},
                  {"cache_creation_input_tokens", u.cache_creation_input_tokens}}}};
}

Json anthropic_error_body(int status, std::string_view message) {
    const char* kind = status == 400 ? "invalid_request_error"
                       : status == 401 ? "authentication_error"
                       : status == 404 ? "not_found_error"
                       : status == 413 ? "request_too_large"
                       : status == 429 ? "rate_limit_error"
                       : status == 503 ? "overloaded_error"
                                       : "api_error";
    return Json{{"type", "error"}, {"error", {{"type", kind}, {"message", message}}}};
}

std::unique_ptr<SseWriter> make_anthropic_sse_writer(SseSink& sink, std::string_view job_id,
                                                     std::string_view model_id, int input_tokens) {
    return std::make_unique<AnthropicSseWriter>(sink, job_id, model_id, input_tokens);
}

}  // namespace seppia::serve
