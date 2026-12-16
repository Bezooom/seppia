#include "serve/openai.h"
#include "serve/telemetry.h"

#include "core/log.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/kv.h"
#include "text/pyjson.h"
#include "text/unicode.h"

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>

namespace seppia::serve {
namespace {

std::string range_message(const char* key, const std::optional<Bound>& lo,
                          const std::optional<Bound>& hi) {
    return std::string("'") + key + "' must be in [" + (lo ? lo->text : "None") + ", " +
           (hi ? hi->text : "None") + "]";
}

int64_t saturate_i64(double v) {
    if (v >= 9.2233720368547758e18) return std::numeric_limits<int64_t>::max();
    if (v <= -9.2233720368547758e18) return std::numeric_limits<int64_t>::min();
    return static_cast<int64_t>(v);
}

int clamp_int(int64_t v) { return static_cast<int>(std::clamp<int64_t>(v, INT_MIN, INT_MAX)); }

struct ImagePart {
    std::string where;
    const std::string* uri = nullptr;
    const std::string* base64 = nullptr;
};

const std::string* string_at(const Json& object, const char* key) {
    const auto it = object.find(key);
    return it != object.end() && it->is_string() ? &it->get_ref<const std::string&>() : nullptr;
}

bool is_image_part(const Json& part) {
    if (!part.is_object()) return false;
    const std::string* type = string_at(part, "type");
    return type && (*type == "image_url" || *type == "input_image" || *type == "image");
}

Json trim_excess_images(const Json& messages, int max_images, std::size_t total) {
    Json trimmed = messages;
    const std::size_t keep = static_cast<std::size_t>(max_images);
    const std::size_t dropped = total - keep;
    std::size_t seen = 0;
    std::size_t last_dropped_msg = 0;
    bool found_dropped = false;
    for (std::size_t i = 0; i < trimmed.size(); ++i) {
        Json& message = trimmed[i];
        if (!message.is_object()) continue;
        const auto content = message.find("content");
        if (content == message.end() || !content->is_array()) continue;
        Json kept_parts = Json::array();
        for (const Json& part : *content) {
            if (is_image_part(part)) {
                if (seen < keep) {
                    kept_parts.push_back(part);
                } else {
                    last_dropped_msg = i;
                    found_dropped = true;
                }
                ++seen;
            } else {
                kept_parts.push_back(part);
            }
        }
        *content = std::move(kept_parts);
    }
    const std::string note =
        "[Note: the user attached " + std::to_string(total) +
        " images, but only up to " + std::to_string(keep) +
        " are supported; the first " + std::to_string(keep) +
        " images were provided and " + std::to_string(dropped) +
        " extra were omitted.]";
    if (found_dropped) {
        trimmed[last_dropped_msg]["content"].push_back(Json{{"type", "text"}, {"text", note}});
    }
    log::warn("serve: request attached " + std::to_string(total) + " images (max_images=" +
              std::to_string(keep) + "); keeping first " + std::to_string(keep) +
              " and omitting " + std::to_string(dropped));
    return trimmed;
}

std::vector<ImagePart> collect_images(const Json& messages) {
    std::vector<ImagePart> parts;
    if (!messages.is_array()) return parts;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const Json& message = messages[i];
        if (!message.is_object()) continue;
        const auto content = message.find("content");
        if (content == message.end() || !content->is_array()) continue;
        for (std::size_t j = 0; j < content->size(); ++j) {
            const Json& part = (*content)[j];
            if (!is_image_part(part)) continue;

            ImagePart found;
            found.where = "messages[" + std::to_string(i) + "].content[" + std::to_string(j) + "]";
            if (const auto url = part.find("image_url"); url != part.end() && url->is_object()) {
                found.uri = string_at(*url, "url");
            } else {
                found.uri = string_at(part, "image_url");
            }
            if (!found.uri) found.uri = string_at(part, "image");
            if (!found.uri) found.uri = string_at(part, "url");
            if (!found.uri) {
                if (const auto source = part.find("source"); source != part.end() && source->is_object()) {
                    const std::string* kind = string_at(*source, "type");
                    if (kind && *kind == "base64") found.base64 = string_at(*source, "data");
                    if (kind && *kind == "url") found.uri = string_at(*source, "url");
                }
            }
            if (!found.uri && !found.base64) {
                throw BadRequest(found.where + ": an image part needs a base64 data: URI (image_url.url)", "messages");
            }
            parts.push_back(std::move(found));
        }
    }
    return parts;
}

void expand_images(const std::vector<ImagePart>& parts, const ImageOptions& options,
                   int32_t placeholder_id, std::vector<int32_t>& ids,
                   std::vector<PromptImage>& images) {
    const auto placeholders = std::count(ids.begin(), ids.end(), placeholder_id);
    if (placeholders != static_cast<std::ptrdiff_t>(parts.size())) {
        throw BadRequest(
            "message text must not contain the image placeholder token in a request with images",
            "messages");
    }

    std::vector<image::Image> decoded;
    decoded.reserve(parts.size());
    int64_t total_image_tokens = 0;
    for (const ImagePart& part : parts) {
        try {
            if (part.uri) {
                decoded.push_back(image::decode_data_uri(*part.uri, options.limits));
            } else {
                const std::string raw = image::decode_base64(*part.base64);
                const std::span<const uint8_t> view(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());
                decoded.push_back(image::decode(view, options.limits));
            }
        } catch (const image::Error& e) {
            throw BadRequest(part.where + ": " + e.what(), "messages");
        }
        total_image_tokens += decoded.back().tokens();
    }
    if (total_image_tokens > options.max_total_tokens) {
        throw BadRequest("the images of the request take " + std::to_string(total_image_tokens) +
                             " tokens; at most " + std::to_string(options.max_total_tokens) + " are accepted",
                         "messages");
    }

    std::vector<int32_t> expanded;
    expanded.reserve(ids.size() + static_cast<std::size_t>(total_image_tokens));
    std::size_t next = 0;
    for (const int32_t id : ids) {
        if (id != placeholder_id) {
            expanded.push_back(id);
            continue;
        }
        image::Image& img = decoded[next++];
        PromptImage entry;
        entry.token_pos = static_cast<int>(expanded.size());
        entry.height_px = img.height_px;
        entry.width_px = img.width_px;
        const int count = img.tokens();
        for (int k = 0; k < count; ++k) expanded.push_back(image::token_id(img.hash, k));
        entry.rgb = std::make_shared<const std::vector<uint8_t>>(std::move(img.rgb));
        images.push_back(std::move(entry));
    }
    ids = std::move(expanded);
}

Json usage_json(int prompt_tokens, int completion_tokens, int cached_tokens,
                int reasoning_tokens) {
    const int clamped_cached = std::clamp(cached_tokens, 0, std::max(0, prompt_tokens));
    const int clamped_reasoning = std::clamp(reasoning_tokens, 0, std::max(0, completion_tokens));
    return Json{
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"total_tokens", prompt_tokens + completion_tokens},
        {"prompt_tokens_details", Json{{"cached_tokens", clamped_cached}}},
        {"completion_tokens_details", Json{{"reasoning_tokens", clamped_reasoning}}},
    };
}

Json tier_usage_json(const std::optional<tier::Usage>& u) {
    if (!u.has_value()) return nullptr;
    return Json{
        {"slots_used", u->slots_used},
        {"used_bytes", u->used_bytes},
        {"budget_bytes", u->budget_bytes},
    };
}

text::ResponseFormat parse_response_format(const Json& body, bool structured_outputs) {
    text::ResponseFormat out{};
    const Json* rf = find_non_null(body, "response_format");
    if (rf == nullptr) return out;
    if (!rf->is_object()) {
        throw BadRequest("response_format must be an object", "response_format");
    }
    const std::string* kind = string_at(*rf, "type");
    if (kind == nullptr) {
        throw BadRequest("response_format.type must be a string", "response_format");
    }
    if (*kind == "text") return out;

    if (*kind != "json_object" && *kind != "json_schema") {
        throw BadRequest("unsupported response_format.type: " + *kind, "response_format");
    }
    if (!structured_outputs) {
        throw BadRequest("response_format structured outputs are disabled (--structured-outputs off)",
                         "response_format");
    }
    if (*kind == "json_object") {
        out.kind = text::ResponseFormatKind::json_object;
        return out;
    }

    const auto js = rf->find("json_schema");
    if (js == rf->end() || !js->is_object()) {
        throw BadRequest("response_format.json_schema must be an object", "response_format");
    }
    if (const Json* name = find_non_null(*js, "name")) {
        if (!name->is_string() || name->get_ref<const std::string&>().empty()) {
            throw BadRequest("response_format.json_schema.name must be a non-empty string",
                             "response_format");
        }
    }
    const auto schema = js->find("schema");
    if (schema == js->end() || !schema->is_object()) {
        throw BadRequest("response_format.json_schema.schema must be an object", "response_format");
    }
    bool is_strict = false;
    if (const Json* strict = find_non_null(*js, "strict")) {
        if (!strict->is_boolean()) {
            throw BadRequest("response_format.json_schema.strict must be a boolean",
                             "response_format");
        }
        is_strict = strict->get<bool>();
    }
    out.kind = text::ResponseFormatKind::json_schema;
    out.schema_json = schema->dump();
    out.is_strict = is_strict;
    return out;
}

void reject_unsupported_fields(const Json& body) {
    if (const Json* m = find_non_null(body, "model")) {
        if (!m->is_string()) throw BadRequest("'model' must be a string", "model");
    }
    for (const char* k : {"audio", "prediction", "web_search_options"}) {
        if (find_non_null(body, k) != nullptr) {
            throw BadRequest(std::string("'") + k + "' is not supported", k);
        }
    }
    if (const Json* mod = find_non_null(body, "modalities")) {
        if (!mod->is_array()) throw BadRequest("'modalities' must be an array", "modalities");
        for (const Json& entry : *mod) {
            if (!entry.is_string() || entry.get_ref<const std::string&>() != "text") {
                throw BadRequest("only 'text' output modality is supported", "modalities");
            }
        }
    }
    for (const char* k : {"functions", "function_call"}) {
        if (find_non_null(body, k) != nullptr) {
            throw BadRequest(std::string("deprecated '") + k +
                                 "' is not supported; use 'tools' and 'tool_choice'",
                             k);
        }
    }
    if (const Json* store = find_non_null(body, "store")) {
        if (!store->is_boolean()) throw BadRequest("'store' must be a boolean", "store");
        if (store->get<bool>()) {
            throw BadRequest("'store=true' is not supported on this stateless server", "store");
        }
    }
}

text::ToolChoice parse_tool_choice(const Json& body, const Json* tools_ptr,
                                   bool structured_outputs) {
    text::ToolChoice choice{};
    const Json* tc = find_non_null(body, "tool_choice");
    if (tc == nullptr) return choice;

    if (tc->is_string()) {
        const std::string& s = tc->get_ref<const std::string&>();
        if (s == "auto") {
            choice.kind = text::ToolChoiceKind::auto_mode;
        } else if (s == "none") {
            choice.kind = text::ToolChoiceKind::none;
        } else if (s == "required") {
            choice.kind = text::ToolChoiceKind::required;
        } else {
            throw BadRequest("unsupported 'tool_choice': " + s, "tool_choice");
        }
    } else if (tc->is_object()) {
        const std::string* type = string_at(*tc, "type");
        const auto fn = tc->find("function");
        const std::string* name =
            (fn != tc->end() && fn->is_object()) ? string_at(*fn, "name") : nullptr;
        if (type == nullptr || *type != "function" || name == nullptr || name->empty()) {
            throw BadRequest(
                R"('tool_choice' object must be {"type": "function", "function": {"name": "..."}})",
                "tool_choice");
        }
        choice.kind = text::ToolChoiceKind::named;
        choice.function_name = *name;
    } else {
        throw BadRequest("'tool_choice' must be a string or an object", "tool_choice");
    }

    if (!choice.is_constrained()) return choice;

    if (tools_ptr == nullptr || !tools_ptr->is_array() || tools_ptr->empty()) {
        throw BadRequest("'tool_choice' requires a non-empty 'tools' list", "tool_choice");
    }
    bool found_any = false;
    bool found_named = false;
    for (const Json& t : *tools_ptr) {
        if (!t.is_object()) continue;
        const auto fn = t.find("function");
        const Json* obj = (fn != t.end() && fn->is_object()) ? &*fn : &t;
        const std::string* name = string_at(*obj, "name");
        if (name == nullptr || name->empty()) continue;
        found_any = true;
        if (choice.kind == text::ToolChoiceKind::named && *name == choice.function_name) {
            found_named = true;
        }
    }
    if (!found_any) {
        throw BadRequest("'tool_choice' requires at least one valid function in 'tools'",
                         "tool_choice");
    }
    if (choice.kind == text::ToolChoiceKind::named && !found_named) {
        throw BadRequest("tool_choice function '" + choice.function_name + "' is not in 'tools'",
                         "tool_choice");
    }
    if (!structured_outputs) {
        throw BadRequest("constrained 'tool_choice' requires structured outputs (--structured-outputs on)",
                         "tool_choice");
    }
    return choice;
}

}  // namespace

const Json* find_non_null(const Json& body, const char* key) {
    const auto it = body.find(key);
    return it == body.end() || it->is_null() ? nullptr : &*it;
}

std::optional<int64_t> parse_int_field(const Json& body, const char* key,
                                       std::optional<Bound> lo, std::optional<Bound> hi) {
    const Json* v = find_non_null(body, key);
    if (!v) return std::nullopt;
    if (v->is_boolean() || !v->is_number() ||
        (v->is_number_float() && std::trunc(v->get<double>()) != v->get<double>())) {
        throw BadRequest(std::string("'") + key + "' must be an integer", key);
    }
    int64_t value = 0;
    if (v->is_number_unsigned()) {
        value = static_cast<int64_t>(
            std::min<uint64_t>(v->get<uint64_t>(), static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
    } else if (v->is_number_integer()) {
        value = v->get<int64_t>();
    } else {
        value = saturate_i64(v->get<double>());
    }
    if ((lo && static_cast<double>(value) < lo->value) ||
        (hi && static_cast<double>(value) > hi->value)) {
        throw BadRequest(range_message(key, lo, hi), key);
    }
    return value;
}

std::optional<double> parse_float_field(const Json& body, const char* key,
                                        std::optional<Bound> lo, std::optional<Bound> hi) {
    const Json* v = find_non_null(body, key);
    if (!v) return std::nullopt;
    if (v->is_boolean() || !v->is_number()) {
        throw BadRequest(std::string("'") + key + "' must be a number", key);
    }
    const double value = v->get<double>();
    if (!std::isfinite(value) || (lo && value < lo->value) || (hi && value > hi->value)) {
        throw BadRequest(range_message(key, lo, hi), key);
    }
    return value;
}

std::vector<std::pair<int32_t, float>> parse_logit_bias(const Json& body, int vocab_size) {
    std::vector<std::pair<int32_t, float>> out;
    const Json* lb = find_non_null(body, "logit_bias");
    if (lb == nullptr) return out;
    if (!lb->is_object()) {
        throw BadRequest("'logit_bias' must be an object mapping token IDs to biases", "logit_bias");
    }
    if (lb->size() > static_cast<std::size_t>(k_max_logit_bias)) {
        throw BadRequest("'logit_bias' exceeds maximum of " +
                             std::to_string(k_max_logit_bias) + " entries",
                         "logit_bias");
    }
    out.reserve(lb->size());
    for (const auto& [key, val] : lb->items()) {
        if (key.empty() || key[0] < '0' || key[0] > '9' || (key.size() > 1 && key[0] == '0')) {
            throw BadRequest("invalid token id '" + key + "' in 'logit_bias'", "logit_bias");
        }
        int64_t token_id = -1;
        const char* first = key.data();
        const char* last = key.data() + key.size();
        const auto [ptr, ec] = std::from_chars(first, last, token_id, 10);
        if (ec == std::errc::invalid_argument || ptr != last) {
            throw BadRequest("invalid token id '" + key + "' in 'logit_bias'", "logit_bias");
        }
        if (ec != std::errc{} || token_id < 0 || token_id >= vocab_size) {
            throw BadRequest("token id '" + key + "' in 'logit_bias' is out of range [0, " +
                                 std::to_string(vocab_size) + ")",
                             "logit_bias");
        }
        if (val.is_boolean() || !val.is_number()) {
            throw BadRequest("bias value for token '" + key + "' must be a number", "logit_bias");
        }
        const double bias = val.get<double>();
        if (!std::isfinite(bias) || bias < -100.0 || bias > 100.0) {
            throw BadRequest("'logit_bias' values must be in [-100.0, 100.0]", "logit_bias");
        }
        out.emplace_back(static_cast<int32_t>(token_id), static_cast<float>(bias));
    }
    return out;
}

void parse_sampling_fields(const Json& body, const Sampling& defaults, int vocab_size,
                           Sampling& out) {
    out.temperature = static_cast<float>(
        parse_float_field(body, "temperature", Bound{0.0, "0.0"}, Bound{2.0, "2.0"})
            .value_or(defaults.temperature));
    out.top_p = static_cast<float>(
        parse_float_field(body, "top_p", Bound{0.0, "0.0"}, Bound{1.0, "1.0"})
            .value_or(defaults.top_p));
    if (out.top_p <= 0.0f) throw BadRequest("'top_p' must be in (0, 1]", "top_p");

    if (const auto k = parse_int_field(body, "top_k", Bound{-1, "-1"})) {
        if (*k > 0) out.top_k = clamp_int(*k);
        else out.top_k = std::nullopt;
    } else {
        out.top_k = defaults.top_k;
    }
    out.min_p = static_cast<float>(
        parse_float_field(body, "min_p", Bound{0.0, "0.0"}, Bound{1.0, "1.0"})
            .value_or(defaults.min_p));
    out.presence_penalty = static_cast<float>(
        parse_float_field(body, "presence_penalty", Bound{-2.0, "-2.0"}, Bound{2.0, "2.0"})
            .value_or(defaults.presence_penalty));
    out.frequency_penalty = static_cast<float>(
        parse_float_field(body, "frequency_penalty", Bound{-2.0, "-2.0"}, Bound{2.0, "2.0"})
            .value_or(defaults.frequency_penalty));

    const std::optional<double> rp =
        parse_float_field(body, "repeat_penalty", Bound{0.0, "0.0"}, std::nullopt);
    const std::optional<double> rep_p =
        parse_float_field(body, "repetition_penalty", Bound{0.0, "0.0"}, std::nullopt);
    if (rp.has_value() && *rp <= 0.0) {
        throw BadRequest("'repeat_penalty' must be > 0", "repeat_penalty");
    }
    if (rep_p.has_value() && *rep_p <= 0.0) {
        throw BadRequest("'repetition_penalty' must be > 0", "repetition_penalty");
    }
    if (rp.has_value() && rep_p.has_value() && std::fabs(*rp - *rep_p) > 1e-6) {
        throw BadRequest("'repeat_penalty' and 'repetition_penalty' must match when both are set",
                         "repeat_penalty");
    }
    out.repeat_penalty = static_cast<float>(
        rp.has_value() ? *rp : (rep_p.has_value() ? *rep_p : defaults.repeat_penalty));

    if (const auto rln = parse_int_field(body, "repeat_last_n", Bound{-1, "-1"})) {
        out.repeat_last_n = clamp_int(*rln);
    } else {
        out.repeat_last_n = defaults.repeat_last_n;
    }

    out.logit_bias = parse_logit_bias(body, vocab_size);

    if (const auto seed = parse_int_field(body, "seed")) {
        out.seed = static_cast<uint64_t>(*seed);
    }
}

std::vector<std::string> parse_stop_field(const Json& body) {
    std::vector<std::string> out;
    if (const Json* stop = find_non_null(body, "stop")) {
        if (stop->is_string()) {
            out.push_back(stop->get<std::string>());
        } else if (stop->is_array() &&
                   std::all_of(stop->begin(), stop->end(),
                               [](const Json& s) { return s.is_string(); })) {
            for (const Json& s : *stop) out.push_back(s.get<std::string>());
        } else {
            throw BadRequest("'stop' must be a string or a list of strings", "stop");
        }
    }
    return out;
}

void parse_stream_options(const Json& body, bool& stream, bool& include_usage) {
    if (const Json* st = find_non_null(body, "stream")) {
        if (!st->is_boolean()) throw BadRequest("'stream' must be a boolean", "stream");
        stream = st->get<bool>();
    }
    if (const Json* so = find_non_null(body, "stream_options")) {
        if (!so->is_object()) throw BadRequest("'stream_options' must be an object", "stream_options");
        if (!stream) {
            throw BadRequest("'stream_options' may only be set when 'stream' is true",
                             "stream_options");
        }
        if (const Json* u = find_non_null(*so, "include_usage")) {
            if (!u->is_boolean()) {
                throw BadRequest("'stream_options.include_usage' must be a boolean",
                                 "stream_options");
            }
            include_usage = u->get<bool>();
        }
    }
}

ChatRequest parse_request(const Json& body, const text::ChatFormat& fmt, int max_model_len,
                          const Sampling& defaults, const ImageOptions& image_options,
                          ParseOptions options) {
    reject_unsupported_fields(body);
    if (parse_int_field(body, "n", Bound{1, "1"}, Bound{1, "1"}).value_or(1) != 1) {
        throw BadRequest("only n=1 is supported", "n");
    }
    if (parse_int_field(body, "best_of", Bound{1, "1"}, Bound{1, "1"}).value_or(1) != 1) {
        throw BadRequest("only best_of=1 is supported", "best_of");
    }

    Json kwargs = Json::object();
    if (const auto it = body.find("chat_template_kwargs"); it != body.end() && text::py::truthy(*it)) {
        if (!it->is_object()) {
            throw BadRequest("'chat_template_kwargs' must be an object", "chat_template_kwargs");
        }
        kwargs = *it;
    }

    Json effort = kwargs.contains("reasoning_effort") ? kwargs["reasoning_effort"] : Json();
    kwargs.erase("reasoning_effort");
    if (const auto it = body.find("reasoning_effort"); it != body.end()) effort = *it;

    const Json* et = find_non_null(kwargs, "enable_thinking");
    if (!et) et = find_non_null(body, "enable_thinking");
    bool enable_thinking = true;
    if (et) {
        if (!et->is_boolean()) {
            throw BadRequest("'enable_thinking' must be a boolean", "enable_thinking");
        }
        enable_thinking = et->get<bool>();
    }
    kwargs.erase("enable_thinking");

    const auto messages = body.find("messages");
    const Json* tools_ptr = find_non_null(body, "tools");
    if (tools_ptr != nullptr && !tools_ptr->is_array()) {
        throw BadRequest("'tools' must be a list", "tools");
    }
    const text::ToolChoice tool_choice =
        parse_tool_choice(body, tools_ptr, options.structured_outputs);
    const text::ResponseFormat response_format =
        parse_response_format(body, options.structured_outputs);
    if (tool_choice.is_constrained() && response_format.is_constrained()) {
        throw BadRequest("'tool_choice' cannot be combined with constrained 'response_format'",
                         "tool_choice");
    }

    text::ChatOptions chat_opts;
    chat_opts.reasoning_effort = std::move(effort);
    chat_opts.enable_thinking = enable_thinking;
    chat_opts.template_kwargs = std::move(kwargs);
    chat_opts.force_tool_call = tool_choice.is_constrained();

    static const Json k_absent;
    const bool tools_none = tool_choice.kind == text::ToolChoiceKind::none;
    const Json& msg_ref = messages == body.end() ? k_absent : *messages;
    const Json& tools_ref = (tools_ptr == nullptr || tools_none) ? k_absent : *tools_ptr;

    std::vector<ImagePart> image_parts = collect_images(msg_ref);
    if (!image_parts.empty() && !image_options.enabled) {
        throw BadRequest("this server does not take images (vision is disabled)", "messages");
    }
    if (!image_parts.empty() && image_options.max_images <= 0) {
        throw BadRequest("the request has " + std::to_string(image_parts.size()) + " images; at most 0 are accepted",
                         "messages");
    }

    Json trimmed_messages;
    const Json* render_messages = &msg_ref;
    if (image_options.max_images > 0 && static_cast<int64_t>(image_parts.size()) > image_options.max_images) {
        trimmed_messages = trim_excess_images(msg_ref, image_options.max_images, image_parts.size());
        image_parts.resize(static_cast<std::size_t>(image_options.max_images));
        render_messages = &trimmed_messages;
    }

    text::RenderedPrompt rendered = fmt.render(*render_messages, tools_ref, chat_opts);
    ChatRequest req;
    if (!image_parts.empty()) {
        const int32_t placeholder_id = fmt.image_placeholder_id();
        expand_images(image_parts, image_options, placeholder_id, rendered.ids, req.images);
    }

    const int64_t room = static_cast<int64_t>(max_model_len) - static_cast<int64_t>(rendered.ids.size());
    if (options.check_room && room <= 0) {
        throw BadRequest("prompt has " + std::to_string(rendered.ids.size()) +
                             " tokens, which exceeds the model's maximum context length of " +
                             std::to_string(max_model_len) + " tokens (context_length_exceeded)",
                         "messages");
    }

    std::optional<int64_t> max_tokens = parse_int_field(body, "max_completion_tokens", Bound{1, "1"});
    if (!max_tokens) max_tokens = parse_int_field(body, "max_tokens", Bound{1, "1"});

    parse_sampling_fields(body, defaults, static_cast<int>(fmt.tokenizer().vocab_size()),
                          req.sampling);

    if (const Json* ptc = find_non_null(body, "parallel_tool_calls")) {
        if (!ptc->is_boolean()) {
            throw BadRequest("'parallel_tool_calls' must be a boolean", "parallel_tool_calls");
        }
        req.parallel_tool_calls = ptc->get<bool>();
    }
    if (const auto tbt = parse_int_field(body, "thinking_budget_tokens", Bound{1, "1"})) {
        req.thinking_budget_tokens = clamp_int(*tbt);
    }

    req.stop = parse_stop_field(body);
    parse_stream_options(body, req.stream, req.include_usage);

    req.tool_choice = tool_choice;
    req.enable_thinking = enable_thinking;
    req.response_format = response_format;
    req.max_new_tokens = static_cast<int>(std::min(max_tokens.value_or(room), room));
    if (tools_ref.is_array()) req.tools = tools_ref;

    if (options.cache_plan != nullptr && options.cache_plan->count > 0 && render_messages->is_array()) {
        req.has_explicit_cache_control = true;
        int prev_split = 0;
        for (int i = 0; i < options.cache_plan->count && i < 4; ++i) {
            const int msg_idx = options.cache_plan->message_indices[static_cast<std::size_t>(i)];
            if (msg_idx < 0 || static_cast<std::size_t>(msg_idx) >= render_messages->size()) continue;
            Json slice = Json::array();
            for (int k = 0; k <= msg_idx; ++k) slice.push_back((*render_messages)[static_cast<std::size_t>(k)]);
            const text::RenderedPrompt prefix_r = fmt.render(slice, tools_ref, chat_opts);
            int split_pos = static_cast<int>(prefix_r.ids.size()) - prefix_r.gen_prompt_tokens;
            if (split_pos <= prev_split ||
                static_cast<std::size_t>(split_pos) > rendered.ids.size()) {
                continue;
            }
            if (std::equal(prefix_r.ids.begin(),
                           prefix_r.ids.begin() + static_cast<std::ptrdiff_t>(split_pos),
                           rendered.ids.begin())) {
                req.checkpoint_splits[static_cast<std::size_t>(req.checkpoint_split_count++)] =
                    split_pos;
                prev_split = split_pos;
            }
        }
    }
    if (req.checkpoint_split_count == 0 && rendered.gen_prompt_tokens > 0 &&
        static_cast<std::size_t>(rendered.gen_prompt_tokens) < rendered.ids.size()) {
        req.checkpoint_splits[0] =
            static_cast<int>(rendered.ids.size()) - rendered.gen_prompt_tokens;
        req.checkpoint_split_count = 1;
    }
    if (const Json* lp = find_non_null(body, "logprobs")) {
        if (!lp->is_boolean()) throw BadRequest("'logprobs' must be a boolean", "logprobs");
        req.want_logprobs = lp->get<bool>();
    }
    const std::optional<int64_t> top_logprobs =
        parse_int_field(body, "top_logprobs", Bound{0, "0"}, Bound{20, "20"});
    if (top_logprobs.has_value() && !req.want_logprobs) {
        throw BadRequest("'top_logprobs' may only be set when 'logprobs' is true",
                         "top_logprobs");
    }
    if (req.want_logprobs) {
        req.logprobs_top_k = top_logprobs.has_value() ? static_cast<int>(*top_logprobs) : 0;
        req.sampling.logprobs = true;
        req.sampling.logprobs_top_k = req.logprobs_top_k;
    }

    req.prompt_ids = std::move(rendered.ids);
    req.prefill_ids = std::move(rendered.prefill_ids);
    return req;
}

Json error_body(int status, std::string_view message, const std::optional<std::string>& param) {
    const char* kind = status == 400   ? "invalid_request_error"
                       : status == 401 ? "authentication_error"
                       : status == 404 ? "not_found_error"
                       : status == 503 ? "server_busy"
                                       : "server_error";
    return Json{{"error",
                 {{"message", message},
                  {"type", kind},
                  {"param", param.has_value() ? Json(*param) : Json()},
                  {"code", status}}}};
}

Json delta_json(const text::Delta& d) {
    if (!d.reasoning_content.empty()) return Json{{"reasoning_content", d.reasoning_content}};
    if (!d.content.empty()) return Json{{"content", d.content}};
    const text::ToolCallDelta& tc = *d.tool_call;
    if (tc.id.has_value()) {
        return Json{{"tool_calls",
                     Json::array({Json{{"index", tc.index},
                                       {"id", *tc.id},
                                       {"type", "function"},
                                       {"function",
                                        {{"name", tc.name.has_value() ? Json(*tc.name) : Json()},
                                         {"arguments", tc.arguments}}}}})}};
    }
    return Json{{"tool_calls",
                 Json::array({Json{{"index", tc.index},
                                   {"function", {{"arguments", tc.arguments}}}}})}};
}

Json timings_json(const GenerateStats& stats) {
    const int cache_n = std::clamp(stats.reused_tokens, 0, std::max(0, stats.prompt_tokens));
    const int prompt_n = std::max(0, stats.prompt_tokens - cache_n);
    const int predicted_n = std::max(0, stats.generated_tokens);
    const double prefill_s =
        (std::isfinite(stats.prefill_s) && stats.prefill_s > 0.0) ? stats.prefill_s : 0.0;
    const double decode_s =
        (std::isfinite(stats.decode_s) && stats.decode_s > 0.0) ? stats.decode_s : 0.0;
    const double prompt_ms = prefill_s * 1000.0;
    const double predicted_ms = decode_s * 1000.0;
    const double prompt_per_second = prefill_s > 0.0 ? static_cast<double>(prompt_n) / prefill_s : 0.0;
    const double prompt_per_token_ms = prompt_n > 0 ? prompt_ms / static_cast<double>(prompt_n) : 0.0;
    const int predicted_denom = predicted_n > 1 ? (predicted_n - 1) : predicted_n;
    const double predicted_per_second =
        decode_s > 0.0 ? static_cast<double>(predicted_denom) / decode_s : 0.0;
    const double predicted_per_token_ms =
        predicted_denom > 0 ? predicted_ms / static_cast<double>(predicted_denom) : 0.0;

    Json out{
        {"cache_n", cache_n},
        {"prompt_n", prompt_n},
        {"prompt_ms", prompt_ms},
        {"prompt_per_token_ms", prompt_per_token_ms},
        {"prompt_per_second", prompt_per_second},
        {"predicted_n", predicted_n},
        {"predicted_ms", predicted_ms},
        {"predicted_per_token_ms", predicted_per_token_ms},
        {"predicted_per_second", predicted_per_second},
    };
    if (stats.spec_rounds > 0) {
        out["spec_rounds"] = stats.spec_rounds;
        out["draft_n_accepted"] = std::max(0, stats.spec_accepted_tokens);
    }
    return out;
}

Json token_entry(int32_t token_id, float logprob, const text::Tokenizer* tok) {
    Json entry{{"token", ""},
               {"logprob", std::isfinite(logprob) ? logprob : -9999.0f},
               {"bytes", Json::array()}};
    if (tok != nullptr) {
        const std::string_view raw = tok->token_bytes_view(token_id);
        entry["token"] = text::unicode::utf8_lossy(raw);
        for (const char c : raw) {
            entry["bytes"].push_back(static_cast<int>(static_cast<unsigned char>(c)));
        }
    }
    return entry;
}

Json logprobs_json(const std::vector<TokenLogprob>* rows, const text::Tokenizer* tok) {
    if (rows == nullptr) return Json();
    Json content = Json::array();
    for (const TokenLogprob& row : *rows) {
        Json entry = token_entry(row.token_id, row.logprob, tok);
        Json tops = Json::array();
        for (const TokenLogprob::Alt& alt : row.top) {
            tops.push_back(token_entry(alt.token_id, alt.logprob, tok));
        }
        entry["top_logprobs"] = std::move(tops);
        content.push_back(std::move(entry));
    }
    return Json{{"content", std::move(content)}};
}

Json chunk_json(std::string_view id, int64_t created, std::string_view model_id, Json delta,
                const std::optional<std::string>& finish_reason, bool include_usage,
                std::optional<int> completion_tokens,
                const std::optional<GenerateStats>& timings,
                const std::vector<TokenLogprob>* logprobs, const text::Tokenizer* tok) {
    Json c{{"id", id},
           {"object", "chat.completion.chunk"},
           {"created", created},
           {"model", model_id},
           {"system_fingerprint", nullptr},
           {"choices",
            Json::array({Json{{"index", 0},
                              {"delta", std::move(delta)},
                              {"logprobs", logprobs_json(logprobs, tok)},
                              {"finish_reason", finish_reason.has_value() ? Json(*finish_reason) : Json()}}})}};
    if (include_usage) {
        c["usage"] = nullptr;
        if (completion_tokens.has_value()) c["x_completion_tokens"] = *completion_tokens;
    }
    if (timings.has_value()) c["timings"] = timings_json(*timings);
    return c;
}

Json usage_chunk_json(std::string_view id, int64_t created, std::string_view model_id,
                      int prompt_tokens, int completion_tokens, int cached_tokens,
                      int reasoning_tokens, const std::optional<GenerateStats>& timings) {
    Json out{{"id", id},
             {"object", "chat.completion.chunk"},
             {"created", created},
             {"model", model_id},
             {"system_fingerprint", nullptr},
             {"choices", Json::array()},
             {"usage",
              usage_json(prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens)}};
    if (timings.has_value()) out["timings"] = timings_json(*timings);
    return out;
}

Json completion_json(std::string_view id, int64_t created, std::string_view model_id,
                     const text::Completion& result, int prompt_tokens, int completion_tokens,
                     int cached_tokens, const std::optional<GenerateStats>& timings,
                     const std::vector<TokenLogprob>* logprobs, const text::Tokenizer* tok) {
    Json message{{"role", "assistant"},
                 {"content", !result.content.empty() || result.tool_calls.empty() ? Json(result.content) : Json()},
                 {"reasoning_content", result.reasoning_content.empty() ? Json() : Json(result.reasoning_content)},
                 {"refusal", nullptr}};
    if (!result.tool_calls.empty()) {
        Json calls = Json::array();
        for (const text::ToolCall& tc : result.tool_calls) {
            calls.push_back(Json{{"id", tc.id},
                                 {"type", "function"},
                                 {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
        }
        message["tool_calls"] = std::move(calls);
    }
    Json out{{"id", id},
             {"object", "chat.completion"},
             {"created", created},
             {"model", model_id},
             {"system_fingerprint", nullptr},
             {"choices",
              Json::array({Json{{"index", 0},
                                {"message", std::move(message)},
                                {"logprobs", logprobs_json(logprobs, tok)},
                                {"finish_reason",
                                 result.finish_reason.has_value() ? Json(*result.finish_reason) : Json()}}})},
             {"usage", usage_json(prompt_tokens, completion_tokens, cached_tokens, result.reasoning_tokens)}};
    if (timings.has_value()) out["timings"] = timings_json(*timings);
    return out;
}

template <class T>
Json opt_json(const std::optional<T>& v) {
    return v.has_value() ? Json(*v) : Json();
}

Json stats_json(const LiveStats& s, const SchedulerStats& q) {
    const GenerateStats& lr = s.last_request;
    const telemetry::Snapshot tel = telemetry::sample();
    const int prefilled = std::max(0, lr.prompt_tokens - lr.reused_tokens);
    const double prefill_tok_s = lr.prefill_s > 0.0 ? static_cast<double>(prefilled) / lr.prefill_s : 0.0;
    const double decode_tok_s =
        (lr.decode_s > 0.0 && lr.generated_tokens > 1)
            ? static_cast<double>(lr.generated_tokens - 1) / lr.decode_s
            : 0.0;
    const double spec_tpr =
        lr.spec_rounds > 0
            ? static_cast<double>(lr.spec_accepted_tokens + lr.spec_rounds) / static_cast<double>(lr.spec_rounds)
            : 0.0;

    return Json{
        {"model", s.model_id},
        {"gpu",
         {{"name", s.gpu_name},
          {"cc", s.gpu_cc},
          {"sms", s.gpu_sms},
          {"vram_used_bytes", s.vram_used_bytes},
          {"vram_total_bytes", s.vram_total_bytes},
          {"util_pct", opt_json(tel.gpu.util_pct)},
          {"power_w", opt_json(tel.gpu.power_w)},
          {"power_limit_w", opt_json(tel.gpu.power_limit_w)},
          {"temp_c", opt_json(tel.gpu.temp_c)}}},
        {"system",
         {{"cpu_name", tel.system.cpu_name},
          {"cpu_pct", opt_json(tel.system.cpu_pct)},
          {"ram_used_bytes", tel.system.ram_used_bytes},
          {"ram_total_bytes", tel.system.ram_total_bytes},
          {"swap_used_bytes", tel.system.swap_used_bytes},
          {"swap_total_bytes", tel.system.swap_total_bytes}}},
        {"ready_s", s.ready_s},
        {"precision", s.precision_name},
        {"dense", s.dense_summary},
        {"kv",
         {{"format", std::string(kv::name_of(s.kv_format))},
          {"bytes", s.kv_bytes},
          {"used_tokens", s.used_ctx_tokens},
          {"max_tokens", s.max_ctx_tokens}}},
        {"prefill_chunk_tokens", s.prefill_chunk_tokens},
        {"drafter",
         {{"kind", std::string(draft::name_of(s.drafter))},
          {"min_confidence", s.drafter_min_confidence}}},
        {"edit", std::string(edit::name_of(s.edit_kind))},
        {"has_vision", s.has_vision},
        {"parking",
         {{"host", tier_usage_json(s.parking.host)},
          {"disk", tier_usage_json(s.parking.disk)}}},
        {"queue",
         {{"running", q.running},
          {"waiting", q.waiting},
          {"max_queue", q.max_queue}}},
        {"last_request",
         {{"prompt_tokens", lr.prompt_tokens},
          {"reused_tokens", lr.reused_tokens},
          {"generated_tokens", lr.generated_tokens},
          {"prefill_s", lr.prefill_s},
          {"decode_s", lr.decode_s},
          {"ttft_s", lr.ttft_s},
          {"prefill_tok_s", prefill_tok_s},
          {"decode_tok_s", decode_tok_s},
          {"spec_rounds", lr.spec_rounds},
          {"spec_accepted_tokens", lr.spec_accepted_tokens},
          {"spec_tokens_per_round", spec_tpr},
          {"reuse", std::string(name_of(lr.reuse))},
          {"finish", std::string(name_of(lr.finish))}}},
    };
}

std::string dump(const Json& value) {
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

}  // namespace seppia::serve
