#include "serve/protocol.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

Json convert_responses_content(const Json& content) {
    if (content.is_string()) return content;
    if (!content.is_array()) return flatten_text_blocks(content, "input");
    Json parts = Json::array();
    for (const Json& p : content) {
        if (p.is_string()) {
            parts.push_back(Json{{"type", "text"}, {"text", p}});
            continue;
        }
        if (!p.is_object()) {
            throw BadRequest("content part must be a string or an object", "input");
        }
        const std::string* type = str_at(p, "type");
        if (type && (*type == "input_text" || *type == "output_text" || *type == "text")) {
            const std::string* t = str_at(p, "text");
            if (!t) throw BadRequest("text part requires string 'text'", "input");
            parts.push_back(Json{{"type", "text"}, {"text", *t}});
        } else if (type && (*type == "input_image" || *type == "image_url" || *type == "image")) {
            parts.push_back(p);
        } else {
            throw BadRequest(
                "unsupported content part type: " + (type ? *type : std::string("<missing>")),
                "input");
        }
    }
    if (parts.size() == 1 && parts[0].contains("text")) return parts[0]["text"];
    return parts;
}

std::string extract_reasoning_blocks(const Json& field) {
    if (field.is_string()) return field.get<std::string>();
    if (!field.is_array()) return {};
    std::string out;
    for (const Json& part : field) {
        if (part.is_string()) {
            out += part.get<std::string>();
            continue;
        }
        if (!part.is_object()) continue;
        const std::string* type = str_at(part, "type");
        if (type && *type != "reasoning_text" && *type != "summary_text" && *type != "text" &&
            *type != "output_text" && *type != "input_text") {
            continue;
        }
        if (const std::string* text = str_at(part, "text")) out += *text;
    }
    return out;
}

std::string extract_responses_reasoning(const Json& item) {
    if (const auto content_it = item.find("content");
        content_it != item.end() && !content_it->is_null()) {
        std::string raw = extract_reasoning_blocks(*content_it);
        if (!raw.empty()) return raw;
    }
    if (const auto summary_it = item.find("summary");
        summary_it != item.end() && !summary_it->is_null()) {
        std::string summary = extract_reasoning_blocks(*summary_it);
        if (!summary.empty()) return summary;
    }
    if (const std::string* text = str_at(item, "text")) return *text;
    return {};
}

class ResponsesSseWriter final : public SseWriter {
  public:
    ResponsesSseWriter(SseSink& sink, std::string_view job_id, int64_t created,
                       std::string_view model_id, int input_tokens)
        : sink_(sink),
          job_id_(job_id),
          created_(created),
          model_id_(model_id),
          input_tokens_(input_tokens) {
        Json initial = responses_object_json(job_id_, created_, model_id_, {}, input_tokens_, 0,
                                             "in_progress");
        send_event("response.created",
                   Json{{"type", "response.created"}, {"response", initial}});
        send_event("response.in_progress",
                   Json{{"type", "response.in_progress"}, {"response", std::move(initial)}});
    }

    void write_delta(const text::Delta& d, int) override {
        if (!d.reasoning_content.empty()) {
            if (item_ != Item::reasoning) {
                close_item();
                ++output_index_;
                item_ = Item::reasoning;
                item_reasoning_.clear();
                active_item_id_ = "rs_" + job_id_ + "_" + std::to_string(output_index_);
                send_event("response.output_item.added",
                           Json{{"type", "response.output_item.added"},
                                {"output_index", output_index_},
                                {"item",
                                 {{"id", active_item_id_},
                                  {"type", "reasoning"},
                                  {"status", "in_progress"},
                                  {"summary", Json::array()}}}});
                send_event("response.reasoning_summary_part.added",
                           Json{{"type", "response.reasoning_summary_part.added"},
                                {"item_id", active_item_id_},
                                {"output_index", output_index_},
                                {"summary_index", 0},
                                {"part", {{"type", "summary_text"}, {"text", ""}}}});
            }
            item_reasoning_ += d.reasoning_content;
            send_event("response.reasoning_summary_text.delta",
                       Json{{"type", "response.reasoning_summary_text.delta"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"summary_index", 0},
                            {"delta", d.reasoning_content}});
        }
        if (!d.content.empty()) {
            if (item_ != Item::message) {
                close_item();
                ++output_index_;
                item_ = Item::message;
                item_text_.clear();
                active_item_id_ = "msg_" + job_id_ + "_" + std::to_string(output_index_);
                send_event("response.output_item.added",
                           Json{{"type", "response.output_item.added"},
                                {"output_index", output_index_},
                                {"item",
                                 {{"id", active_item_id_},
                                  {"type", "message"},
                                  {"status", "in_progress"},
                                  {"role", "assistant"},
                                  {"content", Json::array()}}}});
                send_event("response.content_part.added",
                           Json{{"type", "response.content_part.added"},
                                {"item_id", active_item_id_},
                                {"output_index", output_index_},
                                {"content_index", 0},
                                {"part",
                                 {{"type", "output_text"},
                                  {"text", ""},
                                  {"annotations", Json::array()}}}});
            }
            item_text_ += d.content;
            send_event("response.output_text.delta",
                       Json{{"type", "response.output_text.delta"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"content_index", 0},
                            {"delta", d.content}});
        }
        if (d.tool_call.has_value()) {
            const text::ToolCallDelta& tc = *d.tool_call;
            if (item_ != Item::function_call || tc.index != active_tool_index_) {
                close_item();
                ++output_index_;
                item_ = Item::function_call;
                active_tool_index_ = tc.index;
                item_tool_ = text::ToolCall{
                    tc.id.value_or("call_" + std::to_string(tc.index)), tc.name.value_or(""), ""};
                active_item_id_ = "fc_" + job_id_ + "_" + std::to_string(output_index_);
                send_event("response.output_item.added",
                           Json{{"type", "response.output_item.added"},
                                {"output_index", output_index_},
                                {"item",
                                 {{"id", active_item_id_},
                                  {"type", "function_call"},
                                  {"status", "in_progress"},
                                  {"call_id", item_tool_.id},
                                  {"name", item_tool_.name},
                                  {"arguments", ""}}}});
            }
            if (!tc.arguments.empty()) {
                item_tool_.arguments += tc.arguments;
                send_event("response.function_call_arguments.delta",
                           Json{{"type", "response.function_call_arguments.delta"},
                                {"item_id", active_item_id_},
                                {"output_index", output_index_},
                                {"delta", tc.arguments}});
            }
        }
    }

    void finish(const std::optional<std::string>& finish_reason,
                const std::optional<std::string>&, int output_tokens, int cached_tokens,
                int reasoning_tokens, const std::optional<GenerateStats>&, int) override {
        const bool is_incomplete = finish_reason.has_value() && *finish_reason == "length";
        if (item_ == Item::none && completed_output_.empty()) {
            ++output_index_;
            item_ = Item::message;
            item_text_.clear();
            active_item_id_ = "msg_" + job_id_ + "_" + std::to_string(output_index_);
            send_event("response.output_item.added",
                       Json{{"type", "response.output_item.added"},
                            {"output_index", output_index_},
                            {"item",
                             {{"id", active_item_id_},
                              {"type", "message"},
                              {"status", "in_progress"},
                              {"role", "assistant"},
                              {"content", Json::array()}}}});
            send_event("response.content_part.added",
                       Json{{"type", "response.content_part.added"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"content_index", 0},
                            {"part",
                             {{"type", "output_text"},
                              {"text", ""},
                              {"annotations", Json::array()}}}});
        }
        close_item(is_incomplete ? "incomplete" : "completed");
        const std::string status = is_incomplete ? "incomplete" : "completed";
        Json terminal{{"id", "resp_" + job_id_},
                      {"object", "response"},
                      {"created_at", created_},
                      {"status", status},
                      {"model", model_id_},
                      {"output", completed_output_},
                      {"usage",
                       {{"input_tokens", input_tokens_},
                        {"input_tokens_details",
                         {{"cached_tokens", std::clamp(cached_tokens, 0, std::max(0, input_tokens_))}}},
                        {"output_tokens", output_tokens},
                        {"output_tokens_details",
                         {{"reasoning_tokens",
                           std::clamp(reasoning_tokens, 0, std::max(0, output_tokens))}}},
                        {"total_tokens", input_tokens_ + output_tokens}}}};
        if (is_incomplete) {
            terminal["incomplete_details"] = Json{{"reason", "max_output_tokens"}};
        }
        const char* event_name = is_incomplete ? "response.incomplete" : "response.completed";
        send_event(event_name, Json{{"type", event_name}, {"response", std::move(terminal)}});
    }

    void fail(std::string_view message, int output_tokens) override {
        close_item("incomplete");
        Json failed = responses_object_json(job_id_, created_, model_id_, {}, input_tokens_,
                                            output_tokens, "failed");
        failed["output"] = completed_output_;
        failed["usage"] = {{"input_tokens", input_tokens_},
                           {"output_tokens", output_tokens},
                           {"total_tokens", input_tokens_ + output_tokens}};
        failed["error"] = Json{{"code", "server_error"}, {"message", message}};
        send_event("response.failed",
                   Json{{"type", "response.failed"}, {"response", std::move(failed)}});
    }

  private:
    enum class Item { none, reasoning, message, function_call };

    void send_event(std::string_view event, Json payload) {
        payload["sequence_number"] = seq_++;
        sink_.write(sse_event_frame(event, payload));
    }

    void close_item(std::string_view item_status = "completed") {
        if (item_ == Item::none) return;
        if (item_ == Item::reasoning) {
            send_event("response.reasoning_summary_text.done",
                       Json{{"type", "response.reasoning_summary_text.done"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"summary_index", 0},
                            {"text", item_reasoning_}});
            Json part{{"type", "summary_text"}, {"text", item_reasoning_}};
            send_event("response.reasoning_summary_part.done",
                       Json{{"type", "response.reasoning_summary_part.done"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"summary_index", 0},
                            {"part", part}});
            Json done_item{{"id", active_item_id_},
                           {"type", "reasoning"},
                           {"status", item_status},
                           {"summary", Json::array({std::move(part)})}};
            send_event("response.output_item.done",
                       Json{{"type", "response.output_item.done"},
                            {"output_index", output_index_},
                            {"item", done_item}});
            completed_output_.push_back(std::move(done_item));
        } else if (item_ == Item::message) {
            send_event("response.output_text.done",
                       Json{{"type", "response.output_text.done"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"content_index", 0},
                            {"text", item_text_}});
            Json part{{"type", "output_text"},
                      {"text", item_text_},
                      {"annotations", Json::array()}};
            send_event("response.content_part.done",
                       Json{{"type", "response.content_part.done"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"content_index", 0},
                            {"part", part}});
            Json done_item{{"id", active_item_id_},
                           {"type", "message"},
                           {"status", item_status},
                           {"role", "assistant"},
                           {"content", Json::array({std::move(part)})}};
            send_event("response.output_item.done",
                       Json{{"type", "response.output_item.done"},
                            {"output_index", output_index_},
                            {"item", done_item}});
            completed_output_.push_back(std::move(done_item));
        } else if (item_ == Item::function_call) {
            send_event("response.function_call_arguments.done",
                       Json{{"type", "response.function_call_arguments.done"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"arguments", item_tool_.arguments}});
            Json done_item{{"id", active_item_id_},
                           {"type", "function_call"},
                           {"status", item_status},
                           {"call_id", item_tool_.id},
                           {"name", item_tool_.name},
                           {"arguments", item_tool_.arguments}};
            send_event("response.output_item.done",
                       Json{{"type", "response.output_item.done"},
                            {"output_index", output_index_},
                            {"item", done_item}});
            completed_output_.push_back(std::move(done_item));
        }
        item_ = Item::none;
    }

    SseSink& sink_;
    std::string job_id_;
    int64_t created_ = 0;
    std::string model_id_;
    int input_tokens_ = 0;
    Item item_ = Item::none;
    int output_index_ = -1;
    int active_tool_index_ = -1;
    int seq_ = 0;
    std::string active_item_id_;
    std::string item_reasoning_;
    std::string item_text_;
    text::ToolCall item_tool_;
    Json completed_output_ = Json::array();
};

}  // namespace

Json responses_to_chat_body(const Json& body) {
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");

    if (const auto prev = body.find("previous_response_id");
        prev != body.end() && !prev->is_null()) {
        throw BadRequest("'previous_response_id' is not supported; pass full conversation in 'input'",
                         "previous_response_id");
    }
    if (const auto bg = body.find("background");
        bg != body.end() && bg->is_boolean() && bg->get<bool>()) {
        throw BadRequest("'background' mode is not supported", "background");
    }

    Json out = Json::object();
    Json messages = Json::array();

    if (const auto instr = body.find("instructions"); instr != body.end() && !instr->is_null()) {
        if (!instr->is_string()) throw BadRequest("'instructions' must be a string", "instructions");
        const std::string& s = instr->get_ref<const std::string&>();
        if (!s.empty()) messages.push_back(Json{{"role", "system"}, {"content", s}});
    }

    const auto input_it = body.find("input");
    if (input_it == body.end() || input_it->is_null()) {
        throw BadRequest("'input' is required", "input");
    }
    if (input_it->is_string()) {
        messages.push_back(Json{{"role", "user"}, {"content", *input_it}});
    } else if (input_it->is_array()) {
        Json pending_calls = Json::array();
        Json pending_tool_images = Json::array();
        std::string pending_reasoning;
        auto flush_pending_turn = [&] {
            if (pending_calls.empty() && pending_reasoning.empty()) return;
            if (!pending_calls.empty()) {
                flush_pending_assistant(pending_calls, messages);
                if (!pending_reasoning.empty()) {
                    Json& prev = messages.back();
                    if (const std::string* existing = str_at(prev, "reasoning_content")) {
                        prev["reasoning_content"] = *existing + pending_reasoning;
                    } else {
                        prev["reasoning_content"] = std::move(pending_reasoning);
                    }
                    pending_reasoning.clear();
                }
                return;
            }
            messages.push_back(Json{{"role", "assistant"},
                                    {"content", ""},
                                    {"reasoning_content", std::move(pending_reasoning)}});
            pending_reasoning.clear();
        };
        auto flush_tool_images = [&] {
            if (!pending_tool_images.empty()) {
                messages.push_back(
                    Json{{"role", "user"}, {"content", std::move(pending_tool_images)}});
                pending_tool_images = Json::array();
            }
        };
        for (const Json& item : *input_it) {
            if (item.is_string()) {
                flush_pending_turn();
                flush_tool_images();
                messages.push_back(Json{{"role", "user"}, {"content", item}});
                continue;
            }
            if (!item.is_object()) throw BadRequest("each input item must be an object", "input");
            const std::string* type = str_at(item, "type");
            const std::string* role = str_at(item, "role");

            if ((!type || *type == "message") && role) {
                const std::string mapped_role = (*role == "developer") ? "system" : *role;
                if (mapped_role == "assistant") {
                    if (!pending_calls.empty()) flush_pending_turn();
                    flush_tool_images();
                } else {
                    flush_pending_turn();
                    flush_tool_images();
                }
                const auto content_it = item.find("content");
                Json content = (content_it == item.end() || content_it->is_null())
                                   ? Json("")
                                   : convert_responses_content(*content_it);
                Json msg{{"role", mapped_role}, {"content", std::move(content)}};
                if (mapped_role == "assistant" && !pending_reasoning.empty()) {
                    msg["reasoning_content"] = std::move(pending_reasoning);
                    pending_reasoning.clear();
                }
                messages.push_back(std::move(msg));
            } else if (type && *type == "function_call") {
                flush_tool_images();
                const std::string* call_id = str_at(item, "call_id");
                if (!call_id) call_id = str_at(item, "id");
                const std::string* name = str_at(item, "name");
                if (!call_id || !name) {
                    throw BadRequest("function_call item requires 'call_id' and 'name'", "input");
                }
                const auto args_it = item.find("arguments");
                const std::string args = args_it == item.end() || args_it->is_null()
                                             ? "{}"
                                             : (args_it->is_string() ? args_it->get<std::string>()
                                                                     : args_it->dump());
                pending_calls.push_back(Json{{"id", *call_id},
                                             {"type", "function"},
                                             {"function", {{"name", *name}, {"arguments", args}}}});
            } else if (type && *type == "function_call_output") {
                flush_pending_turn();
                const std::string* call_id = str_at(item, "call_id");
                if (!call_id) throw BadRequest("function_call_output requires 'call_id'", "input");
                const auto out_it = item.find("output");
                const std::string text = out_it == item.end() || out_it->is_null()
                                             ? std::string{}
                                             : flatten_text_blocks(*out_it, "input");
                messages.push_back(
                    Json{{"role", "tool"}, {"tool_call_id", *call_id}, {"content", text}});
                if (out_it != item.end() && out_it->is_array()) {
                    for (const Json& sub : *out_it) {
                        if (sub.is_string()) continue;
                        if (!sub.is_object()) {
                            throw BadRequest("function_call_output part must be a string or an object",
                                             "input");
                        }
                        const std::string* sub_type = str_at(sub, "type");
                        if (sub_type && (*sub_type == "input_image" || *sub_type == "image_url" ||
                                         *sub_type == "image")) {
                            pending_tool_images.push_back(sub);
                        } else if (!sub_type || (*sub_type != "input_text" &&
                                                *sub_type != "output_text" && *sub_type != "text")) {
                            throw BadRequest(
                                "unsupported function_call_output part type: " +
                                    (sub_type ? *sub_type : std::string("<missing>")),
                                "input");
                        }
                    }
                }
            } else if (type && *type == "reasoning") {
                flush_tool_images();
                std::string text = extract_responses_reasoning(item);
                if (!text.empty()) pending_reasoning += text;
            } else {
                throw BadRequest(
                    "unsupported input item type: " + (type ? *type : std::string("<missing>")),
                    "input");
            }
        }
        flush_pending_turn();
        flush_tool_images();
    } else {
        throw BadRequest("'input' must be a string or an array", "input");
    }

    if (messages.empty()) throw BadRequest("'input' must produce at least one message", "input");
    out["messages"] = std::move(messages);

    if (const auto tools = body.find("tools"); tools != body.end() && !tools->is_null()) {
        if (!tools->is_array()) throw BadRequest("'tools' must be an array", "tools");
        Json mapped = Json::array();
        for (const Json& t : *tools) {
            if (!t.is_object()) continue;
            const std::string* type = str_at(t, "type");
            if (type && *type != "function") {
                if (*type == "namespace" || *type == "web_search" || *type == "web_search_preview") {
                    continue;
                }
                throw BadRequest("unsupported tool type: " + *type, "tools");
            }
            if (t.contains("function")) {
                mapped.push_back(t);
                continue;
            }
            mapped.push_back(make_function_tool(t, "parameters", "tools"));
        }
        if (!mapped.empty()) out["tools"] = std::move(mapped);
    }

    if (const auto tc = body.find("tool_choice"); tc != body.end() && !tc->is_null()) {
        const std::string* type = tc->is_object() ? str_at(*tc, "type") : nullptr;
        const std::string* name = (type && *type == "function") ? str_at(*tc, "name") : nullptr;
        out["tool_choice"] = name ? make_named_tool_choice(*name) : *tc;
    }

    if (const auto r = body.find("reasoning"); r != body.end() && r->is_object()) {
        if (const std::string* effort = str_at(*r, "effort")) {
            out["reasoning_effort"] = *effort;
            if (*effort == "none") out["enable_thinking"] = false;
        }
    }

    if (const auto text = body.find("text"); text != body.end() && text->is_object()) {
        if (const auto fmt = text->find("format"); fmt != text->end() && fmt->is_object()) {
            const std::string* type = str_at(*fmt, "type");
            if (type && *type == "json_schema") {
                const auto schema_it = fmt->find("schema");
                if (schema_it == fmt->end() || !schema_it->is_object()) {
                    throw BadRequest(
                        "text.format requires an object 'schema' when type is 'json_schema'",
                        "text");
                }
                Json js{{"schema", *schema_it}};
                if (const std::string* name = str_at(*fmt, "name")) js["name"] = *name;
                if (fmt->contains("strict")) js["strict"] = (*fmt)["strict"];
                out["response_format"] = Json{{"type", "json_schema"}, {"json_schema", std::move(js)}};
            } else if (type) {
                out["response_format"] = Json{{"type", *type}};
            }
        }
    }

    if (const auto max_out = body.find("max_output_tokens");
        max_out != body.end() && !max_out->is_null()) {
        out["max_tokens"] = *max_out;
    }
    for (const char* k :
         {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
          "repeat_penalty", "repetition_penalty", "repeat_last_n", "seed", "stop",
          "parallel_tool_calls", "stream", "store"}) {
        if (const auto it = body.find(k); it != body.end() && !it->is_null()) out[k] = *it;
    }
    return out;
}

Json responses_object_json(std::string_view id, int64_t created, std::string_view model_id,
                           const text::Completion& result, int input_tokens,
                           int output_tokens, std::string_view status, int cached_tokens) {
    const std::string resolved_status =
        (status == "completed" && result.finish_reason.has_value() &&
         *result.finish_reason == "length")
            ? std::string("incomplete")
            : std::string(status);
    Json output = Json::array();
    if (resolved_status == "completed" || resolved_status == "incomplete") {
        if (!result.reasoning_content.empty()) {
            const std::size_t idx = output.size();
            output.push_back(Json{
                {"id", std::string("rs_") + std::string(id) + "_" + std::to_string(idx)},
                {"type", "reasoning"},
                {"status", resolved_status},
                {"summary", Json::array({Json{{"type", "summary_text"},
                                              {"text", result.reasoning_content}}})}});
        }
        if (!result.content.empty() ||
            (result.reasoning_content.empty() && result.tool_calls.empty())) {
            const std::size_t idx = output.size();
            output.push_back(Json{
                {"id", std::string("msg_") + std::string(id) + "_" + std::to_string(idx)},
                {"type", "message"},
                {"status", resolved_status},
                {"role", "assistant"},
                {"content", Json::array({Json{{"type", "output_text"},
                                              {"text", result.content},
                                              {"annotations", Json::array()}}})}});
        }
        for (const text::ToolCall& tc : result.tool_calls) {
            const std::size_t idx = output.size();
            output.push_back(Json{{"id", std::string("fc_") + std::string(id) + "_" + std::to_string(idx)},
                                  {"type", "function_call"},
                                  {"status", resolved_status},
                                  {"call_id", tc.id},
                                  {"name", tc.name},
                                  {"arguments", tc.arguments}});
        }
    }

    Json resp{{"id", std::string("resp_") + std::string(id)},
              {"object", "response"},
              {"created_at", created},
              {"status", resolved_status},
              {"model", model_id},
              {"output", std::move(output)}};
    if (resolved_status == "incomplete") {
        resp["incomplete_details"] = Json{{"reason", "max_output_tokens"}};
    }
    if (resolved_status == "completed" || resolved_status == "incomplete") {
        const int clamped_cached = std::clamp(cached_tokens, 0, std::max(0, input_tokens));
        const int clamped_reasoning =
            std::clamp(result.reasoning_tokens, 0, std::max(0, output_tokens));
        resp["usage"] = Json{{"input_tokens", input_tokens},
                             {"input_tokens_details", {{"cached_tokens", clamped_cached}}},
                             {"output_tokens", output_tokens},
                             {"output_tokens_details", {{"reasoning_tokens", clamped_reasoning}}},
                             {"total_tokens", input_tokens + output_tokens}};
    }
    return resp;
}

std::unique_ptr<SseWriter> make_responses_sse_writer(SseSink& sink, std::string_view job_id,
                                                     int64_t created, std::string_view model_id,
                                                     int input_tokens) {
    return std::make_unique<ResponsesSseWriter>(sink, job_id, created, model_id, input_tokens);
}

}  // namespace seppia::serve
