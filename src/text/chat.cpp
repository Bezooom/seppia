#include "text/chat.h"

#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/os.h"
#include "core/parse.h"
#include "text/jinja.h"
#include "text/pyjson.h"
#include "text/unicode.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <unordered_map>
#include <unordered_set>

namespace seppia::text {

using Json = nlohmann::ordered_json;
namespace uni = unicode;

namespace detail {

struct RenderCache {
    struct Entry {
        std::string text;
        std::vector<int32_t> ids;
        std::vector<TokenBoundary> boundaries;
    };
    static constexpr std::size_t k_entries = 4;
    std::mutex mu;
    std::deque<std::shared_ptr<const Entry>> entries;
};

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
    int32_t image_placeholder_id = -1;
    std::unordered_set<int32_t> stop_ids;
    std::vector<int32_t> grammar_hard_stop_ids;
    std::unordered_map<int32_t, int> content_kind;
    std::unique_ptr<RenderCache> cache = std::make_unique<RenderCache>();

    bool is_inline_tags() const noexcept { return dialect.framing == ChatFraming::inline_tags; }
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

}

namespace {

constexpr std::string_view k_replacement = "\xEF\xBF\xBD";
constexpr int k_think_tool_probe_tokens = 16;
constexpr std::string_view k_generation_tags[] = {"{%- generation -%}", "{%- endgeneration -%}", "{% generation %}",
                                                  "{% endgeneration %}"};
constexpr std::size_t k_max_pending_utf8_bytes = 64;
constexpr std::size_t k_max_header_tokens = 1024;
constexpr std::size_t k_prefix_block_bytes = 4096;

int32_t require_id(const Tokenizer& tok, std::string_view name) {
    const auto id = tok.token_id(name);
    if (!id) throw std::invalid_argument("tokenizer lacks " + std::string(name));
    return *id;
}

const Json* get_field(const Json& object, const char* key) {
    if (!object.is_object()) return nullptr;
    const auto it = object.find(key);
    return it == object.end() ? nullptr : &*it;
}

bool is_none(const Json* v) noexcept { return v == nullptr || v->is_null(); }

Json normalize_tool_call(const Json& tc) {
    const Json* function = get_field(tc, "function");
    if (!tc.is_object() || function == nullptr || !function->is_object()) {
        throw ChatError("tool_calls entries must be objects with a 'function' object");
    }
    const Json* name = get_field(*function, "name");
    if (name == nullptr || !name->is_string()) throw ChatError("tool call function name must be a string");
    const std::string& fname = name->get_ref<const std::string&>();
    const Json* arguments = get_field(*function, "arguments");
    Json args;
    if (is_none(arguments) || (arguments->is_string() && arguments->get_ref<const std::string&>().empty())) {
        args = Json::object();
    } else if (arguments->is_string()) {
        try {
            args = py::json_loads(arguments->get_ref<const std::string&>());
        } catch (const py::JsonDecodeError& e) {
            throw ChatError("tool call arguments for " + py::str_repr(fname) + " are not valid JSON: " + e.what());
        }
    } else {
        args = *arguments;
    }
    if (!args.is_object()) throw ChatError("tool call arguments for " + py::str_repr(fname) + " must be a JSON object");

    Json fn = Json::object();
    bool wrote_args = false;
    for (const auto& [k, v] : function->items()) {
        if (k == "arguments") {
            fn[k] = std::move(args);
            wrote_args = true;
        } else {
            fn[k] = v;
        }
    }
    if (!wrote_args) fn["arguments"] = std::move(args);

    Json out = Json::object();
    for (const auto& [k, v] : tc.items()) {
        if (k == "function") {
            out[k] = std::move(fn);
        } else {
            out[k] = v;
        }
    }
    return out;
}

void validate_content(const Json* content) {
    if (is_none(content)) return;
    if (content->is_array()) {
        for (const Json& part : *content) {
            if (part.is_object()) {
                const Json* type = get_field(part, "type");
                if (!is_none(type) && !(*type == "text" || *type == "input_text" || *type == "image_url" ||
                                        *type == "input_image" || *type == "image")) {
                    throw ChatError("unsupported content part type " + py::repr(*type) + " (text and images only)");
                }
            } else if (!part.is_string()) {
                throw ChatError("content parts must be strings or objects");
            }
        }
    } else if (!content->is_string()) {
        throw ChatError("message content must be a string, a list of parts, or null");
    }
}

Json normalize_messages(const Json& messages) {
    if (!messages.is_array() || messages.empty()) throw ChatError("'messages' must be a non-empty list");
    Json out = Json::array();
    for (const Json& message : messages) {
        const Json* role_field = get_field(message, "role");
        if (!message.is_object() || role_field == nullptr || !role_field->is_string()) {
            throw ChatError("each message must be an object with a string 'role'");
        }
        const std::string& raw_role = role_field->get_ref<const std::string&>();
        const std::string_view role = raw_role == "developer" ? std::string_view("system") : std::string_view(raw_role);
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            throw ChatError("unsupported message role " + py::str_repr(role));
        }
        validate_content(get_field(message, "content"));

        const bool is_assistant = role == "assistant";
        const Json* rc = get_field(message, "reasoning_content");
        const Json* reasoning = get_field(message, "reasoning");
        const Json* thinking = get_field(message, "thinking");
        const bool promote_reasoning =
            is_assistant && !(rc != nullptr && py::truthy(*rc)) && reasoning != nullptr && reasoning->is_string();

        const Json* effective_rc = promote_reasoning ? reasoning : (rc != nullptr && !rc->is_null() ? rc : nullptr);
        const Json* alias_reasoning = nullptr;
        if (effective_rc != nullptr) {
            alias_reasoning = effective_rc;
        } else if (thinking != nullptr && !thinking->is_null()) {
            alias_reasoning = thinking;
        } else if (!is_assistant && reasoning != nullptr && !reasoning->is_null()) {
            alias_reasoning = reasoning;
        }
        const bool prepend_thinking = alias_reasoning != nullptr && (thinking == nullptr || thinking->is_null());

        const Json* calls = is_assistant ? get_field(message, "tool_calls") : nullptr;
        Json normalized_calls;
        const bool keep_calls = calls != nullptr && py::truthy(*calls);
        if (keep_calls) {
            if (!calls->is_array()) throw ChatError("'tool_calls' must be a list");
            normalized_calls = Json::array();
            for (const Json& tc : *calls) normalized_calls.push_back(normalize_tool_call(tc));
        }

        Json m = Json::object();
        if (prepend_thinking) m["thinking"] = *alias_reasoning;
        bool wrote_rc = false;
        for (const auto& [k, v] : message.items()) {
            if (k == "role") {
                m[k] = std::string(role);
            } else if (k == "content") {
                if (!v.is_null()) m[k] = v;
            } else if (is_assistant && k == "reasoning") {
                continue;
            } else if (is_assistant && k == "tool_calls") {
                if (keep_calls) m[k] = std::move(normalized_calls);
            } else if (k == "reasoning_content") {
                if (alias_reasoning != nullptr) {
                    m[k] = *alias_reasoning;
                    wrote_rc = true;
                }
            } else {
                if (v.is_null()) continue;
                m[k] = v;
            }
        }
        if (!wrote_rc && alias_reasoning != nullptr) {
            m["reasoning_content"] = *alias_reasoning;
        }
        out.push_back(std::move(m));
    }
    return out;
}

struct PrefixMatch {
    std::string name_literal;
    std::size_t end = 0;
};

std::optional<PrefixMatch> match_tool_prefix(std::string_view s) {
    std::size_t pos = 0;
    const auto skip_ws = [&] {
        while (pos < s.size()) {
            const auto cp = uni::utf8_codepoint_at(s, pos, "tool call");
            if (!uni::is_py_space(cp.value)) break;
            pos += cp.length;
        }
    };
    const auto literal = [&](std::string_view lit) {
        if (pos + lit.size() > s.size() || s.compare(pos, lit.size(), lit) != 0) return false;
        pos += lit.size();
        return true;
    };
    skip_ws();
    if (!literal("{")) return std::nullopt;
    skip_ws();
    if (!literal("\"name\"")) return std::nullopt;
    skip_ws();
    if (!literal(":")) return std::nullopt;
    skip_ws();
    const std::size_t start = pos;
    if (!literal("\"")) return std::nullopt;
    while (true) {
        if (pos >= s.size()) return std::nullopt;
        if (s[pos] == '"') break;
        if (s[pos] == '\\') {
            if (pos + 1 >= s.size()) return std::nullopt;
            pos += 1 + uni::utf8_codepoint_at(s, pos + 1, "tool call").length;
        } else {
            pos += uni::utf8_codepoint_at(s, pos, "tool call").length;
        }
    }
    ++pos;
    PrefixMatch m;
    m.name_literal = std::string(s.substr(start, pos - start));
    skip_ws();
    if (!literal(",")) return std::nullopt;
    skip_ws();
    if (!literal("\"args\"")) return std::nullopt;
    skip_ws();
    if (!literal(":")) return std::nullopt;
    skip_ws();
    m.end = pos;
    return m;
}

std::size_t args_emit_len(std::string_view tail) {
    tail = uni::py_rstrip(tail);
    if (!tail.empty() && tail.back() == '}') tail.remove_suffix(1);
    return tail.size();
}

std::string random_call_id() {
    thread_local std::mt19937_64 rng{std::random_device{}() ^
                                     (static_cast<std::uint64_t>(std::random_device{}()) << 32)};
    static constexpr char k_hex[] = "0123456789abcdef";
    std::string id = "call_";
    id.reserve(29);
    for (int i = 0; i < 24; ++i) id.push_back(k_hex[rng() & 15]);
    return id;
}

std::size_t common_prefix(std::string_view a, std::string_view b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i + k_prefix_block_bytes <= n && std::memcmp(a.data() + i, b.data() + i, k_prefix_block_bytes) == 0) {
        i += k_prefix_block_bytes;
    }
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

std::size_t partial_tag_suffix(std::string_view text, std::string_view tag) noexcept {
    const std::size_t max_len = std::min(text.size(), tag.size() - 1);
    for (std::size_t len = max_len; len > 0; --len) {
        if (text.compare(text.size() - len, len, tag.data(), len) == 0) return len;
    }
    return 0;
}

bool is_partial(std::string_view text, std::string_view tag) noexcept {
    return text.size() < tag.size() && tag.starts_with(text);
}

std::string_view py_lstrip(std::string_view text) {
    const std::string_view core = uni::py_strip(text);
    return core.empty() ? core : text.substr(static_cast<std::size_t>(core.data() - text.data()));
}

std::string_view unwrap_newlines(std::string_view value) {
    if (value.starts_with('\n')) value.remove_prefix(1);
    if (value.ends_with('\n')) value.remove_suffix(1);
    return value;
}

void erase_ws(std::string& buf) { buf.erase(0, buf.size() - py_lstrip(buf).size()); }

void erase_to_tag(std::string& buf) {
    const std::size_t lt = buf.find('<', 1);
    buf.erase(0, lt == std::string::npos ? buf.size() : lt);
}

std::string strip_generation(std::string source) {
    for (const std::string_view tag : k_generation_tags) {
        for (std::size_t at = source.find(tag); at != std::string::npos; at = source.find(tag, at)) {
            source.erase(at, tag.size());
        }
    }
    return source;
}

const Json* param_schema(const Json& tools, std::string_view function, std::string_view param) {
    if (!tools.is_array()) return nullptr;
    for (const Json& tool : tools) {
        const Json* fn = get_field(tool, "function");
        if (fn == nullptr || !fn->is_object()) fn = &tool;
        const Json* name = get_field(*fn, "name");
        if (name == nullptr || !name->is_string() || name->get_ref<const std::string&>() != function) continue;
        const Json* params = get_field(*fn, "parameters");
        if (params == nullptr) params = get_field(*fn, "input_schema");
        const Json* props = params != nullptr ? get_field(*params, "properties") : nullptr;
        if (props == nullptr) return nullptr;
        const auto it = props->find(std::string(param));
        return it == props->end() ? nullptr : &*it;
    }
    return nullptr;
}

bool is_string_schema(const Json& schema) {
    const Json* type = get_field(schema, "type");
    if (type != nullptr && type->is_string()) return *type == "string";
    if (type != nullptr && type->is_array()) {
        bool any = false;
        for (const Json& t : *type) {
            if (t == "null") continue;
            if (t != "string") return false;
            any = true;
        }
        return any;
    }
    const Json* values = get_field(schema, "enum");
    return type == nullptr && values != nullptr && values->is_array() && !values->empty() &&
           std::all_of(values->begin(), values->end(), [](const Json& v) { return v.is_string(); });
}

std::string coerce_param(const Json& tools, std::string_view function, std::string_view param,
                         std::string_view raw) {
    const Json* schema = param_schema(tools, function, param);
    if (schema == nullptr || !is_string_schema(*schema)) {
        const std::string_view lit = parse::trim_ascii(raw);
        if (lit == "True") return "true";
        if (lit == "False") return "false";
        if (lit == "None") return "null";
        try {
            const Json value = py::json_loads(raw);
            if (!value.is_number_float() || std::isfinite(value.get<double>())) return py::json_dumps(value);
        } catch (const py::JsonDecodeError&) {
        }
    }
    return py::json_dumps(Json(std::string(raw)));
}

Json content_parts(const Json& content) {
    if (!content.is_array()) return content;
    Json parts = Json::array();
    for (const Json& part : content) {
        const Json* type = get_field(part, "type");
        if (!part.is_object() || (type != nullptr && type->is_string() && *type != "input_text" && *type != "input_image")) {
            parts.push_back(part);
            continue;
        }
        Json p = part;
        const bool image = type != nullptr ? *type == "input_image" : part.contains("image_url") || part.contains("image");
        p["type"] = image ? "image" : "text";
        parts.push_back(std::move(p));
    }
    return parts;
}

std::string_view quantized_effort(const Json& effort, bool thinking) {
    if (!thinking) return "off";
    if (effort.is_number()) {
        const double v = effort.get<double>();
        return v <= 0.0 ? "off" : v < 0.4 ? "low" : v < 0.8 ? "high" : "xhigh";
    }
    if (!effort.is_string()) return "high";
    const std::string& level = effort.get_ref<const std::string&>();
    if (level == "none") return "off";
    if (level == "minimal" || level == "low") return "low";
    if (level == "xhigh" || level == "max") return "xhigh";
    return "high";
}

std::vector<int32_t> encode_prompt(const detail::FormatData& fmt, const std::string& text) {
    detail::RenderCache& cache = *fmt.cache;
    std::deque<std::shared_ptr<const detail::RenderCache::Entry>> entries;
    {
        std::lock_guard lock(cache.mu);
        entries = cache.entries;
    }
    std::shared_ptr<const detail::RenderCache::Entry> base;
    std::size_t common = 0;
    for (const auto& e : entries) {
        const std::size_t p = common_prefix(e->text, text);
        if (p > common || !base) {
            base = e;
            common = p;
        }
    }

    auto entry = std::make_shared<detail::RenderCache::Entry>();
    entry->text = text;
    if (base && common == text.size() && base->text.size() == text.size()) {
        entry->ids = base->ids;
        entry->boundaries = base->boundaries;
    } else {
        std::size_t byte = 0;
        std::size_t tokens = 0;
        std::size_t kept = 0;
        if (base) {
            const std::size_t reach = fmt.tokenizer.max_added_token_bytes();
            for (const TokenBoundary& b : base->boundaries) {
                if (b.byte + reach > common + 1) break;
                byte = b.byte;
                tokens = b.tokens;
                ++kept;
            }
        }
        entry->ids.reserve(tokens + (text.size() - byte) / 3 + 1);
        if (base) {
            entry->ids.assign(base->ids.begin(), base->ids.begin() + static_cast<std::ptrdiff_t>(tokens));
            entry->boundaries.assign(base->boundaries.begin(), base->boundaries.begin() + static_cast<std::ptrdiff_t>(kept));
        }
        fmt.tokenizer.encode_special(std::string_view(text).substr(byte), entry->ids, &entry->boundaries, byte);
    }
    std::vector<int32_t> ids = entry->ids;
    {
        std::lock_guard lock(cache.mu);
        if (base && common >= base->text.size() - base->text.size() / 10) {
            cache.entries.erase(std::remove(cache.entries.begin(), cache.entries.end(), base), cache.entries.end());
        }
        cache.entries.push_front(std::move(entry));
        while (cache.entries.size() > detail::RenderCache::k_entries) cache.entries.pop_back();
    }
    return ids;
}

}

Json normalize_effort(const Json& effort) {
    if (effort.is_null()) return effort;
    if (effort.is_boolean()) throw ChatError("invalid reasoning_effort: " + py::repr(effort), "reasoning_effort");
    Json value = effort;
    if (effort.is_string()) {
        const std::string key = uni::py_lower(uni::py_strip(effort.get_ref<const std::string&>()));
        for (const std::string_view level : k_effort_levels) {
            if (key == level) return Json(key);
        }
        const auto parsed = py::parse_float(key);
        if (!parsed) {
            throw ChatError("invalid reasoning_effort " + py::repr(effort) +
                                ": expected one of none, minimal, low, medium, high, xhigh, max or a number in [0, 0.99]",
                            "reasoning_effort");
        }
        value = Json(*parsed);
    }
    if (!value.is_number() || !(value.get<double>() >= 0.0 && value.get<double>() <= 0.99)) {
        throw ChatError("reasoning_effort must be in [0.0, 0.99], got " + py::repr(value), "reasoning_effort");
    }
    return Json(value.get<double>());
}

std::vector<Delta> merge_deltas(const std::vector<Delta>& deltas) {
    std::vector<Delta> out;
    for (const Delta& d : deltas) {
        if (!out.empty()) {
            Delta& last = out.back();
            if (!d.reasoning_content.empty() && !last.reasoning_content.empty()) {
                last.reasoning_content += d.reasoning_content;
                continue;
            }
            if (!d.content.empty() && !last.content.empty()) {
                last.content += d.content;
                continue;
            }
            if (d.tool_call && last.tool_call && !d.tool_call->id && d.tool_call->index == last.tool_call->index) {
                last.tool_call->arguments += d.tool_call->arguments;
                continue;
            }
        }
        out.push_back(d);
    }
    return out;
}

const ChatDialect* ChatFormat::match_dialect(const Tokenizer& tokenizer,
                                             std::span<const ChatDialect> dialects) noexcept {
    for (const ChatDialect& d : dialects) {
        if (d.probe_token.empty()) continue;
        if (!tokenizer.token_id(d.probe_token).has_value()) continue;
        if (!d.probe_token_alt.empty() && !tokenizer.token_id(d.probe_token_alt).has_value()) continue;
        return &d;
    }
    return nullptr;
}

ChatFormat ChatFormat::from_parts(Tokenizer tokenizer, const std::string& chat_template,
                                  const ChatDialect& dialect) {
    const std::string effective =
        chat_template.empty() ? std::string(dialect.fallback_template) : chat_template;
    if (dialect.require_template && effective.empty()) {
        throw std::invalid_argument("tokenizer lacks a chat template");
    }
    auto data = std::make_shared<detail::FormatData>(detail::FormatData{
        std::move(tokenizer),
        JinjaTemplate(dialect.strip_generation_tags ? strip_generation(effective) : effective),
        dialect,
    });
    const Tokenizer& tok = data->tokenizer;

    for (const std::string_view stop : dialect.required_stops) {
        if (!stop.empty()) data->stop_ids.insert(require_id(tok, stop));
    }
    for (const std::string_view stop : dialect.optional_stops) {
        if (!stop.empty()) {
            if (const auto id = tok.token_id(stop)) data->stop_ids.insert(*id);
        }
    }

    if (dialect.framing == ChatFraming::inline_tags) {
        const std::string_view turn_open =
            dialect.turn_open.empty() ? dialect.probe_token : dialect.turn_open;
        const std::string_view turn_close =
            dialect.turn_close.empty() ? dialect.probe_token_alt : dialect.turn_close;
        if (!turn_open.empty()) {
            if (const auto id = tok.token_id(turn_open)) data->turn_open_id = *id;
        }
        if (!turn_close.empty()) {
            if (const auto id = tok.token_id(turn_close)) data->turn_close_id = *id;
        }
        if (!dialect.think_open.empty()) {
            if (const auto id = tok.token_id(dialect.think_open)) data->think_open_id = *id;
        }
        if (!dialect.think_close.empty()) {
            if (const auto id = tok.token_id(dialect.think_close)) data->think_close_id = *id;
        }
        if (!dialect.tool_open.empty()) {
            if (const auto id = tok.token_id(dialect.tool_open)) data->tool_open_id = *id;
        }
        if (!dialect.tool_close.empty()) {
            if (const auto id = tok.token_id(dialect.tool_close)) data->tool_close_id = *id;
        }
        if (data->think_open_id >= 0) data->content_kind[data->think_open_id] = 1;
        if (data->think_close_id >= 0) data->content_kind[data->think_close_id] = 2;
        if (data->tool_open_id >= 0) data->content_kind[data->tool_open_id] = 4;
        if (data->tool_close_id >= 0) data->content_kind[data->tool_close_id] = 2;
    } else {
        if (!dialect.turn_open.empty()) data->turn_open_id = require_id(tok, dialect.turn_open);
        if (!dialect.turn_close.empty()) data->turn_close_id = require_id(tok, dialect.turn_close);
        if (!dialect.text_channel.empty()) {
            data->text_channel_id = require_id(tok, dialect.text_channel);
            data->content_kind[data->text_channel_id] = 2;
        }
        if (!dialect.thinking_channel.empty()) {
            data->thinking_channel_id = require_id(tok, dialect.thinking_channel);
            data->content_kind[data->thinking_channel_id] = 1;
        }
        if (!dialect.tool_error_channel.empty()) {
            data->content_kind[require_id(tok, dialect.tool_error_channel)] = 2;
        }
        if (!dialect.tool_text_channel.empty()) {
            data->content_kind[require_id(tok, dialect.tool_text_channel)] = 2;
        }
        if (!dialect.tool_json_channel.empty()) {
            data->tool_json_channel_id = require_id(tok, dialect.tool_json_channel);
            data->content_kind[data->tool_json_channel_id] = 3;
        }
    }

    bool explicit_hard_stops = false;
    for (const std::string_view stop : dialect.grammar_hard_stops) {
        if (stop.empty()) continue;
        explicit_hard_stops = true;
        if (const auto id = tok.token_id(stop)) {
            if (std::find(data->grammar_hard_stop_ids.begin(), data->grammar_hard_stop_ids.end(), *id) ==
                data->grammar_hard_stop_ids.end()) {
                data->grammar_hard_stop_ids.push_back(*id);
            }
        }
    }
    if (!explicit_hard_stops) {
        data->grammar_hard_stop_ids.assign(data->stop_ids.begin(), data->stop_ids.end());
    }
    std::sort(data->grammar_hard_stop_ids.begin(), data->grammar_hard_stop_ids.end());

    if (!dialect.image_placeholder.empty()) {
        if (const auto id = tok.token_id(dialect.image_placeholder)) {
            data->image_placeholder_id = *id;
        }
    }
    if (data->image_placeholder_id < 0) {
        data->image_placeholder_id = dialect.fallback_image_placeholder_id;
    }

    return ChatFormat(std::move(data));
}

ChatFormat ChatFormat::from_parts(Tokenizer tokenizer, const std::string& chat_template,
                                  std::span<const ChatDialect> dialects) {
    const ChatDialect* matched = match_dialect(tokenizer, dialects);
    if (matched == nullptr) {
        throw std::invalid_argument("tokenizer does not match any registered chat dialect");
    }
    return from_parts(std::move(tokenizer), chat_template, *matched);
}

namespace {

template <class DialectArg>
ChatFormat load_from_gguf(const gguf::File& file, DialectArg&& dialect_arg) {
    const auto tmpl = file.kv_string("tokenizer.chat_template");
    if (!tmpl || tmpl->empty()) throw std::invalid_argument("gguf: missing tokenizer.chat_template");
    return ChatFormat::from_parts(Tokenizer::from_gguf(file), std::string(*tmpl),
                                  std::forward<DialectArg>(dialect_arg));
}

template <class DialectArg>
ChatFormat load_from_path(const std::filesystem::path& model_path, DialectArg&& dialect_arg) {
    const std::filesystem::path resolved = checkpoint::resolve_model_path(model_path);
    if (std::filesystem::is_regular_file(resolved)) {
        const gguf::File file(resolved);
        return ChatFormat::from_gguf(file, std::forward<DialectArg>(dialect_arg));
    }
    const auto jinja_path = resolved / "chat_template.jinja";
    std::string tmpl = std::filesystem::exists(jinja_path) ? os::read_text(jinja_path) : std::string{};
    if (tmpl.empty()) {
        const auto tok_cfg = resolved / "tokenizer_config.json";
        if (std::filesystem::is_regular_file(tok_cfg)) {
            const auto j = nlohmann::json::parse(os::read_text(tok_cfg));
            if (j.is_object() && j.contains("chat_template") && j["chat_template"].is_string()) {
                tmpl = j["chat_template"].get<std::string>();
            }
        }
    }
    return ChatFormat::from_parts(Tokenizer::load(resolved), tmpl, std::forward<DialectArg>(dialect_arg));
}

}

ChatFormat ChatFormat::from_gguf(const gguf::File& file, const ChatDialect& dialect) {
    return load_from_gguf(file, dialect);
}

ChatFormat ChatFormat::from_gguf(const gguf::File& file, std::span<const ChatDialect> dialects) {
    return load_from_gguf(file, dialects);
}

ChatFormat ChatFormat::load(const std::filesystem::path& model_path, const ChatDialect& dialect) {
    return load_from_path(model_path, dialect);
}

ChatFormat ChatFormat::load(const std::filesystem::path& model_path,
                            std::span<const ChatDialect> dialects) {
    return load_from_path(model_path, dialects);
}

const Tokenizer& ChatFormat::tokenizer() const { return data_->tokenizer; }
const ChatDialect& ChatFormat::dialect() const noexcept { return data_->dialect; }
int32_t ChatFormat::image_placeholder_id() const noexcept { return data_->image_placeholder_id; }

std::vector<int32_t> ChatFormat::stop_ids() const {
    std::vector<int32_t> ids(data_->stop_ids.begin(), data_->stop_ids.end());
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::vector<int32_t> ChatFormat::no_thinking_prefill() const {
    if (data_->is_inline_tags()) {
        if (data_->think_open_id >= 0 && data_->think_close_id >= 0) {
            return {data_->think_open_id, data_->think_close_id};
        }
        return {};
    }
    std::vector<int32_t> ids;
    if (data_->turn_open_id >= 0) ids.push_back(data_->turn_open_id);
    if (data_->text_channel_id >= 0) ids.push_back(data_->text_channel_id);
    return ids;
}

ChatFormat::GrammarSpec ChatFormat::grammar_spec() const {
    GrammarSpec spec{};
    spec.is_inline_tags = data_->is_inline_tags();
    spec.hard_stop_ids = data_->grammar_hard_stop_ids;
    spec.tool_open = data_->tool_open_tag();
    spec.tool_close = data_->tool_close_tag();
    spec.tag_tools = data_->dialect.tag_tools;
    if (data_->is_inline_tags()) {
        if (data_->think_open_id >= 0) spec.think_open_token = data_->think_open_id;
        if (data_->think_close_id >= 0) {
            spec.trigger_token = data_->think_close_id;
            spec.think_close_token = data_->think_close_id;
        }
        if (data_->tool_open_id >= 0) spec.tool_open_token = data_->tool_open_id;
        if (data_->tool_close_id >= 0) spec.tool_close_token = data_->tool_close_id;
        return spec;
    }
    if (data_->turn_open_id >= 0) spec.turn_open_token = data_->turn_open_id;
    if (data_->text_channel_id >= 0) spec.trigger_token = data_->text_channel_id;
    if (data_->thinking_channel_id >= 0) spec.think_open_token = data_->thinking_channel_id;
    if (data_->turn_close_id >= 0) {
        spec.soft_stop_token = data_->turn_close_id;
        spec.think_close_token = data_->turn_close_id;
    }
    if (data_->tool_json_channel_id >= 0) {
        spec.tool_json_channel_token = data_->tool_json_channel_id;
    }
    return spec;
}

std::string ChatFormat::decode(std::span<const int32_t> ids) const { return data_->tokenizer.decode_lossy(ids); }

RenderedPrompt ChatFormat::render(const Json& messages, const Json& tools, const ChatOptions& options) const {
    Json msgs = normalize_messages(messages);
    if (!tools.is_null() && !tools.is_array()) throw ChatError("'tools' must be a list", "tools");
    const ChatDialect& d = data_->dialect;
    const bool quant_effort = d.effort_policy == EffortPolicy::quantized_four_tier;
    const bool effort_off_alias =
        quant_effort && options.reasoning_effort.is_string() &&
        uni::py_lower(uni::py_strip(options.reasoning_effort.get_ref<const std::string&>())) == "off";
    const Json effort = normalize_effort(effort_off_alias ? Json("none") : options.reasoning_effort);

    Json context = Json::object();
    if (!options.template_kwargs.is_null() && !options.template_kwargs.is_object()) {
        throw ChatError("chat template error: template kwargs must be an object");
    }
    if (options.template_kwargs.is_object()) {
        for (const auto& [key, value] : options.template_kwargs.items()) {
            if (key == "messages" || key == "conversation" || key == "tools" || key == "tokenize" ||
                key == "reasoning_effort" || key == "enable_thinking") {
                throw ChatError("chat template error: got multiple values for keyword argument '" + key + "'");
            }
            if (key == "chat_template" || key == "continue_final_message" || key == "sanitize_control_tokens" ||
                key == "return_assistant_tokens_mask") {
                throw ChatError("chat template error: chat_template_kwargs key '" + key + "' is not supported");
            }
            if (key == "documents" || key == "add_generation_prompt" || key == "padding" || key == "truncation" ||
                key == "max_length" || key == "return_tensors" || key == "return_dict" || key == "tokenizer_kwargs") {
                continue;
            }
            context[key] = value;
        }
    }
    Json tool_schemas = nullptr;
    if (tools.is_array() && !tools.empty()) {
        for (const Json& tool : tools) {
            if (!tool.is_object()) {
                throw ChatError(
                    "chat template error: Tools should either be a JSON schema, or a callable function with type hints and "
                    "a docstring suitable for auto-conversion to a schema.");
            }
        }
        tool_schemas = tools;
    }
    const bool has_tools = tools.is_array() && !tools.empty();
    context["messages"] = std::move(msgs);
    context["tools"] = std::move(tool_schemas);
    context["documents"] = nullptr;
    context["add_generation_prompt"] = d.add_generation_prompt;
    context["reasoning_effort"] =
        (!quant_effort && !py::truthy(options.enable_thinking) && effort.is_null()) ? Json("none")
                                                                                    : effort;

    if (d.normalize_content_parts) {
        for (Json& m : context["messages"]) {
            if (const auto it = m.find("content"); it != m.end()) *it = content_parts(*it);
        }
    }

    RenderedPrompt prompt;
    std::string_view tier_level;
    if (quant_effort) {
        tier_level = quantized_effort(effort, py::truthy(options.enable_thinking));
        context["enable_thinking"] = tier_level != "off";
        context["reasoning_effort"] = std::string(tier_level);
    }
    try {
        prompt.text = data_->chat_template.render(context);
    } catch (const TemplateError& e) {
        throw ChatError(std::string("chat template error: ") + e.what());
    }
    bool appended_gen_prompt = false;
    if (data_->is_inline_tags()) {
        if (data_->think_open_id >= 0 && data_->think_close_id >= 0) {
            const bool thinking_off = quant_effort ? (tier_level == "off") : !py::truthy(options.enable_thinking);
            prompt.prefill_ids =
                thinking_off ? no_thinking_prefill() : std::vector<int32_t>{data_->think_open_id};
        }
    } else if (!py::truthy(options.enable_thinking) && !options.force_tool_call && !has_tools) {
        prompt.text += d.turn_open;
        prompt.text += d.text_channel;
        prompt.prefill_ids = no_thinking_prefill();
        appended_gen_prompt = true;
    }
    prompt.ids = encode_prompt(*data_, prompt.text);
    if ((d.add_generation_prompt || appended_gen_prompt) && data_->turn_open_id >= 0 && prompt.ids.size() > 1) {
        constexpr std::size_t k_max_gen_prompt_scan = 32;
        const std::size_t lo =
            prompt.ids.size() > k_max_gen_prompt_scan ? prompt.ids.size() - k_max_gen_prompt_scan : 1;
        for (std::size_t i = prompt.ids.size(); i-- > lo;) {
            if (prompt.ids[i] == data_->turn_open_id) {
                prompt.gen_prompt_tokens = static_cast<int>(prompt.ids.size() - i);
                break;
            }
        }
    }
    return prompt;
}

StreamParser ChatFormat::parser(std::span<const int32_t> prefill_ids, StreamOptions options) const {
    StreamParser p(data_, std::move(options));
    if (data_->is_inline_tags()) p.begin_body(StreamParser::Kind::text);
    std::vector<Delta> discard;
    for (const int32_t t : prefill_ids) p.feed(t, discard);
    p.num_tokens_ = 0;
    p.reasoning_tokens_ = 0;
    return p;
}

StreamParser ChatFormat::parser(std::span<const int32_t> prefill_ids, std::vector<std::string> stop,
                                std::function<std::string()> id_factory) const {
    StreamOptions options;
    options.stop = std::move(stop);
    options.id_factory = std::move(id_factory);
    return parser(prefill_ids, std::move(options));
}

Completion ChatFormat::parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids,
                             std::vector<std::string> stop, std::function<std::string()> id_factory) const {
    StreamParser p = parser(prefill_ids, std::move(stop), std::move(id_factory));
    std::vector<Delta> discard;
    for (const int32_t t : ids) {
        if (p.finished()) break;
        discard.clear();
        p.feed(t, discard);
    }
    discard.clear();
    p.finish(discard);
    return p.result();
}

StreamParser::StreamParser(std::shared_ptr<const detail::FormatData> fmt, StreamOptions options)
    : fmt_(std::move(fmt)),
      new_id_(options.id_factory ? std::move(options.id_factory) : std::function<std::string()>(random_call_id)),
      tools_(std::move(options.tools)),
      accumulate_(options.accumulate),
      parse_think_tags_(options.parse_think_tags),
      parallel_tool_calls_(options.parallel_tool_calls) {
    std::size_t longest = 1;
    bool any = false;
    for (auto& s : options.stop) {
        if (s.empty()) continue;
        const std::size_t n = uni::utf8_length(s);
        longest = any ? std::max(longest, n) : n;
        any = true;
        stop_.push_back(std::move(s));
    }
    hold_len_ = longest - 1;
}

Completion StreamParser::result() const { return Completion{reasoning_, content_, tool_calls_, finish_reason_, matched_stop_, reasoning_tokens_}; }

std::string StreamParser::decode_ids(std::span<const int32_t> ids) const { return fmt_->tokenizer.decode_lossy(ids); }

void StreamParser::feed(int32_t tok, std::vector<Delta>& out) {
    if (finished()) return;
    ++num_tokens_;
    const detail::FormatData& fmt = *fmt_;
    if (think_tool_probe_ && probe_think_tool(tok, out)) return;
    if (fmt.stop_ids.contains(tok)) {
        end_body(out);
        saw_stop_token_ = true;
        return;
    }
    if (const auto kind = fmt.content_kind.find(tok); kind != fmt.content_kind.end()) {
        if (fmt.is_inline_tags() && state_ == State::body) {
            const bool stay_literal = (kind_ == Kind::thinking && tok != fmt.think_close_id) ||
                                      (kind_ == Kind::tool_xml && tok != fmt.tool_close_id && tok != fmt.tool_open_id);
            if (stay_literal) {
                if (kind_ == Kind::thinking) ++reasoning_tokens_;
                std::string text = detok_push(tok);
                if (kind_ == Kind::thinking && tok == fmt.tool_open_id && !tools_.empty()) {
                    think_tool_tag_len_ = text.size();
                    think_tool_hold_ = std::move(text);
                    think_tool_tokens_ = 1;
                    think_tool_probe_ = true;
                    return;
                }
                if (!text.empty()) route(text, out);
                return;
            }
            if (kind_ == Kind::text && tok == fmt.tool_close_id) return;
        }
        if (state_ == State::body) {
            end_body(out);
        } else if (state_ == State::header) {
            header_ = decode_ids(header_ids_);
        } else {
            header_.clear();
        }
        header_ids_.clear();
        begin_body(static_cast<Kind>(kind->second));
        return;
    }
    if (fmt.tokenizer.is_special(tok)) {
        if (fmt.turn_open_id >= 0 && tok == fmt.turn_open_id) {
            end_body(out);
            state_ = State::header;
            header_ids_.clear();
        } else if (fmt.turn_close_id >= 0 && tok == fmt.turn_close_id) {
            end_body(out);
            state_ = State::outside;
        }
        return;
    }
    if (state_ == State::header) {
        if (header_ids_.size() < k_max_header_tokens) header_ids_.push_back(tok);
    } else if (state_ == State::body) {
        if (kind_ == Kind::thinking || in_think_tag_) ++reasoning_tokens_;
        const std::string text = detok_push(tok);
        if (!text.empty()) route(text, out);
    }
}

std::vector<Delta> StreamParser::feed(int32_t tok) {
    std::vector<Delta> out;
    feed(tok, out);
    return out;
}

bool StreamParser::probe_think_tool(int32_t tok, std::vector<Delta>& out) {
    const detail::FormatData& fmt = *fmt_;
    const TagToolSpec& ts = fmt.dialect.tag_tools;
    if (!ts.active() || fmt.tokenizer.is_special(tok) || fmt.stop_ids.contains(tok) ||
        fmt.content_kind.contains(tok)) {
        release_think_tool(out);
        return false;
    }
    ++reasoning_tokens_;
    ++think_tool_tokens_;
    think_tool_hold_ += detok_push(tok);
    const std::string_view after = py_lstrip(std::string_view(think_tool_hold_).substr(think_tool_tag_len_));
    if (after.size() < ts.invoke_open.size()) {
        if (!ts.invoke_open.starts_with(after) || think_tool_tokens_ > k_think_tool_probe_tokens) {
            release_think_tool(out);
        }
        return true;
    }
    if (!after.starts_with(ts.invoke_open)) {
        release_think_tool(out);
        return true;
    }
    const std::string body = think_tool_hold_.substr(think_tool_tag_len_);
    reasoning_tokens_ -= think_tool_tokens_;
    think_tool_hold_.clear();
    think_tool_tokens_ = 0;
    think_tool_probe_ = false;
    end_body(out);
    begin_body(Kind::tool_xml);
    route(body, out);
    return true;
}

void StreamParser::release_think_tool(std::vector<Delta>& out) {
    const std::string held = std::move(think_tool_hold_);
    think_tool_hold_.clear();
    think_tool_tokens_ = 0;
    think_tool_probe_ = false;
    if (!held.empty()) route(held, out);
}

void StreamParser::finish(std::vector<Delta>& out) {
    if (finish_reason_) return;
    if (think_tool_probe_) release_think_tool(out);
    if (!(saw_stop_token_ || stopped_by_string_ || stopped_by_tool_limit_)) end_body(out);
    if (stopped_by_string_) {
        finish_reason_ = "stop";
    } else if (stopped_by_tool_limit_) {
        finish_reason_ = "tool_calls";
    } else if (saw_stop_token_) {
        finish_reason_ = tool_call_count_ == 0 ? "stop" : "tool_calls";
    } else {
        finish_reason_ = "length";
    }
}

std::vector<Delta> StreamParser::finish() {
    std::vector<Delta> out;
    finish(out);
    return out;
}

std::string StreamParser::detok_push(int32_t tok) {
    const std::string_view bytes = fmt_->tokenizer.token_bytes_view(tok);
    if (bytes.empty()) return {};
    if (pending_utf8_.empty() && uni::is_valid_utf8(bytes) && !bytes.ends_with(k_replacement)) {
        return std::string(bytes);
    }
    pending_utf8_.append(bytes);
    std::string decoded = uni::utf8_lossy(pending_utf8_);
    if (!decoded.empty() && !decoded.ends_with(k_replacement)) {
        pending_utf8_.clear();
        return decoded;
    }
    if (pending_utf8_.size() > k_max_pending_utf8_bytes) {
        const std::size_t cut = pending_utf8_.size() - 3;
        std::string flushed = uni::utf8_lossy(std::string_view(pending_utf8_).substr(0, cut));
        pending_utf8_.erase(0, cut);
        return flushed;
    }
    return {};
}

std::string StreamParser::detok_flush() {
    if (pending_utf8_.empty()) return {};
    std::string out = uni::utf8_lossy(pending_utf8_);
    pending_utf8_.clear();
    return out;
}

void StreamParser::begin_body(Kind kind) {
    state_ = State::body;
    kind_ = kind;
    in_think_tag_ = false;
    tag_buf_.clear();
    tool_tag_buf_.clear();
    trim_reasoning_ = Trim{};
    trim_content_ = Trim{};
    if (kind == Kind::tool_json) {
        tool_ = ToolState{};
        tool_->index = tool_call_count_;
        tool_->id = new_id_();
        tool_->header = std::string(uni::py_strip(header_));
    } else if (kind == Kind::tool_xml) {
        tool_.reset();
        xml_ = XmlState{};
    }
}

void StreamParser::end_text(std::vector<Delta>& out) {
    flush_think_tag_buf(out);
    if (!stopped_by_string_ && !hold_.empty()) {
        emit_content(hold_, out);
        hold_.clear();
    }
    trim_reasoning_ = Trim{};
    trim_content_ = Trim{};
}

void StreamParser::end_body(std::vector<Delta>& out) {
    if (state_ != State::body) {
        if (state_ == State::header) state_ = State::outside;
        return;
    }
    const std::string tail = detok_flush();
    if (!tail.empty()) route(tail, out);
    if (stopped_by_string_) return;
    if (kind_ == Kind::text) {
        if (!tool_tag_buf_.empty()) {
            const std::string held = std::move(tool_tag_buf_);
            tool_tag_buf_.clear();
            route_text(held, out);
        }
        if (stopped_by_string_) return;
        end_text(out);
    } else if (kind_ == Kind::tool_json && tool_) {
        close_tool(out);
    } else if (kind_ == Kind::tool_xml) {
        close_xml(out);
    }
    trim_reasoning_ = Trim{};
    trim_content_ = Trim{};
    in_think_tag_ = false;
    state_ = State::outside;
    kind_ = Kind::none;
}

void StreamParser::route(std::string_view text, std::vector<Delta>& out) {
    if (kind_ == Kind::thinking) {
        emit_reasoning(text, out);
    } else if (kind_ == Kind::text) {
        if (fmt_->is_inline_tags() && !fmt_->dialect.tool_open.empty()) {
            push_inline_tool_text(text, out);
        } else {
            route_text(text, out);
        }
    } else if (kind_ == Kind::tool_json) {
        push_tool_text(text, out);
    } else if (kind_ == Kind::tool_xml) {
        push_xml(text, out);
    }
}

void StreamParser::route_text(std::string_view text, std::vector<Delta>& out) {
    if (parse_think_tags_) {
        push_think_tagged(text, out);
    } else {
        push_text(text, out);
    }
}

std::string StreamParser::Trim::push(std::string_view text) {
    if (!started) {
        text = py_lstrip(text);
        if (text.empty()) return {};
        started = true;
    }
    const std::size_t body = uni::py_rstrip(text).size();
    if (body == 0) {
        hold.append(text);
        return {};
    }
    std::string chunk = std::move(hold);
    chunk.append(text.substr(0, body));
    hold.assign(text.substr(body));
    return chunk;
}

void StreamParser::emit_reasoning(std::string_view text, std::vector<Delta>& out) {
    if (text.empty()) return;
    std::string trimmed;
    if (fmt_->dialect.trim_stream_text) {
        trimmed = trim_reasoning_.push(text);
        text = trimmed;
        if (text.empty()) return;
    }
    if (accumulate_) reasoning_ += text;
    out.push_back(Delta{.reasoning_content = std::string(text)});
}

void StreamParser::emit_content(std::string_view text, std::vector<Delta>& out) {
    if (text.empty()) return;
    std::string trimmed;
    if (fmt_->dialect.trim_stream_text) {
        trimmed = trim_content_.push(text);
        text = trimmed;
        if (text.empty()) return;
    }
    if (accumulate_) content_ += text;
    out.push_back(Delta{.content = std::string(text)});
}

void StreamParser::push_text(std::string_view text, std::vector<Delta>& out) {
    if (stop_.empty()) {
        emit_content(text, out);
        return;
    }
    hold_.append(text);
    std::size_t first = std::string::npos;
    const std::string* matched = nullptr;
    for (const std::string& s : stop_) {
        const std::size_t pos = hold_.find(s);
        if (pos < first) {
            first = pos;
            matched = &s;
        }
    }
    if (first != std::string::npos) {
        emit_content(std::string_view(hold_).substr(0, first), out);
        hold_.clear();
        stopped_by_string_ = true;
        matched_stop_ = *matched;
        return;
    }
    const std::size_t len = uni::utf8_length(hold_);
    const std::size_t keep = std::min(hold_len_, len);
    const std::size_t cut = uni::utf8_offset(hold_, len - keep);
    emit_content(std::string_view(hold_).substr(0, cut), out);
    hold_.erase(0, cut);
}

void StreamParser::push_think_tagged(std::string_view text, std::vector<Delta>& out) {
    tag_buf_.append(text);
    std::size_t pos = 0;
    while (pos < tag_buf_.size() && !stopped_by_string_) {
        const std::string_view rem(tag_buf_.data() + pos, tag_buf_.size() - pos);
        const std::string_view target = in_think_tag_ ? fmt_->think_close_tag() : fmt_->think_open_tag();
        const std::size_t hit = rem.find(target);
        if (hit != std::string_view::npos) {
            if (hit > 0) {
                if (in_think_tag_) {
                    emit_reasoning(rem.substr(0, hit), out);
                } else {
                    push_text(rem.substr(0, hit), out);
                }
            }
            if (stopped_by_string_) break;
            if (!in_think_tag_ && !hold_.empty()) {
                emit_content(hold_, out);
                hold_.clear();
            }
            in_think_tag_ = !in_think_tag_;
            pos += hit + target.size();
            continue;
        }
        const std::size_t hold_tag = partial_tag_suffix(rem, target);
        const std::size_t safe = rem.size() - hold_tag;
        if (safe > 0) {
            if (in_think_tag_) {
                emit_reasoning(rem.substr(0, safe), out);
            } else {
                push_text(rem.substr(0, safe), out);
            }
            pos += safe;
        }
        break;
    }
    tag_buf_.erase(0, pos);
}

void StreamParser::flush_think_tag_buf(std::vector<Delta>& out) {
    if (tag_buf_.empty()) return;
    const std::string leftover = std::move(tag_buf_);
    tag_buf_.clear();
    if (in_think_tag_) {
        emit_reasoning(leftover, out);
    } else {
        push_text(leftover, out);
    }
}

void StreamParser::announce_tool(ToolState& t, std::vector<Delta>& out) {
    ++tool_call_count_;
    if (accumulate_) tool_calls_.push_back(ToolCall{t.id, t.name.value_or(""), ""});
    out.push_back(Delta{.tool_call = ToolCallDelta{t.index, t.id, t.name, ""}});
}

void StreamParser::emit_tool_args(const ToolState& t, std::string_view args, std::vector<Delta>& out) {
    if (args.empty()) return;
    if (accumulate_) tool_calls_[static_cast<std::size_t>(t.index)].arguments += args;
    out.push_back(Delta{.tool_call = ToolCallDelta{t.index, std::nullopt, std::nullopt, std::string(args)}});
}

void StreamParser::flush_pending_args(ToolState& t, std::vector<Delta>& out) {
    const std::size_t emit_len = args_emit_len(t.pending_args);
    if (emit_len > 0) {
        emit_tool_args(t, std::string_view(t.pending_args).substr(0, emit_len), out);
        t.pending_args.erase(0, emit_len);
    }
}

void StreamParser::push_tool_text(std::string_view text, std::vector<Delta>& out) {
    ToolState& t = *tool_;
    if (!t.prefix_matched) {
        t.prefix_buf.append(text);
        const auto m = match_tool_prefix(t.prefix_buf);
        if (!m) return;
        std::string name;
        try {
            const Json loaded = py::json_loads(m->name_literal);
            name = loaded.is_string() ? loaded.get<std::string>() : std::string();
        } catch (const py::JsonDecodeError&) {
            name.clear();
        }
        if (name.empty()) name = t.header;
        t.name = name;
        if (name.empty()) return;
        t.prefix_matched = true;
        t.pending_args.assign(t.prefix_buf, m->end, std::string::npos);
        t.prefix_buf.clear();
        t.prefix_buf.shrink_to_fit();
        announce_tool(t, out);
        flush_pending_args(t, out);
        return;
    }
    t.pending_args.append(text);
    flush_pending_args(t, out);
}

void StreamParser::close_tool(std::vector<Delta>& out) {
    ToolState t = std::move(*tool_);
    tool_.reset();
    if (t.prefix_matched) {
        flush_pending_args(t, out);
        if (!parallel_tool_calls_ && tool_call_count_ >= 1) stopped_by_tool_limit_ = true;
        return;
    }
    std::string name = t.header;
    std::string arguments(uni::py_strip(t.prefix_buf));
    std::optional<Json> obj;
    try {
        obj = py::json_loads(t.prefix_buf);
    } catch (const py::JsonDecodeError&) {
        obj.reset();
    }
    if (obj && obj->is_object()) {
        const Json* n = get_field(*obj, "name");
        if (n != nullptr && n->is_string() && !n->get_ref<const std::string&>().empty()) name = n->get<std::string>();
        const Json* args = get_field(*obj, "args");
        if (is_none(args)) args = get_field(*obj, "arguments");
        arguments = py::json_dumps(!is_none(args) && args->is_object() ? *args : Json::object());
    }
    if (name.empty()) return;
    t.name = name;
    announce_tool(t, out);
    emit_tool_args(t, arguments, out);
    if (!parallel_tool_calls_ && tool_call_count_ >= 1) stopped_by_tool_limit_ = true;
}

void StreamParser::push_inline_tool_text(std::string_view text, std::vector<Delta>& out) {
    const std::string_view tool_open = fmt_->tool_open_tag();
    tool_tag_buf_.append(text);
    const std::size_t hit = tool_tag_buf_.find(tool_open);
    if (hit == std::string::npos) {
        const std::size_t safe = tool_tag_buf_.size() - partial_tag_suffix(tool_tag_buf_, tool_open);
        if (safe == 0) return;
        const std::string head = tool_tag_buf_.substr(0, safe);
        tool_tag_buf_.erase(0, safe);
        route_text(head, out);
        return;
    }
    const std::string head = tool_tag_buf_.substr(0, hit);
    const std::string rest = tool_tag_buf_.substr(hit + tool_open.size());
    tool_tag_buf_.clear();
    route_text(head, out);
    if (stopped_by_string_) return;
    end_text(out);
    if (stopped_by_string_) return;
    kind_ = Kind::tool_xml;
    tool_.reset();
    xml_ = XmlState{};
    push_xml(rest, out);
}

void StreamParser::push_xml(std::string_view text, std::vector<Delta>& out) {
    xml_.buf.append(text);
    while (kind_ == Kind::tool_xml && !stopped_by_tool_limit_ && step_xml(out)) {
    }
}

bool StreamParser::step_xml(std::vector<Delta>& out) {
    const std::string_view tool_open = fmt_->tool_open_tag();
    const std::string_view tool_close = fmt_->tool_close_tag();
    const TagToolSpec& ts = fmt_->dialect.tag_tools;
    XmlState& x = xml_;
    using Phase = XmlState::Phase;
    if (x.phase == Phase::raw || x.phase == Phase::value) {
        const bool raw = x.phase == Phase::raw;
        std::size_t end = std::string::npos;
        std::string_view tag;
        for (const std::string_view t : {tool_close, ts.param_close, ts.invoke_close, ts.param_open}) {
            if (t.empty()) continue;
            const std::size_t at = x.buf.find(t, x.scanned);
            if (at < end) {
                end = at;
                tag = t;
            }
            if (raw) break;
        }
        if (end == std::string::npos) {
            const std::size_t max_tag = std::max(ts.param_close.size(), tool_close.size());
            x.scanned = x.buf.size() - std::min(x.buf.size(), max_tag);
            return false;
        }
        if (raw) {
            leave_xml(end, out);
            return false;
        }
        emit_param(unwrap_newlines(std::string_view(x.buf).substr(0, end)), out);
        x.buf.erase(0, end + (tag == ts.param_close ? tag.size() : 0));
        x.phase = Phase::function;
        return true;
    }
    erase_ws(x.buf);
    if (x.buf.empty()) return false;
    if (x.buf.starts_with(tool_close)) {
        if (x.phase == Phase::function) {
            close_function(out);
            x.phase = Phase::open;
        }
        leave_xml(0, out);
        return false;
    }
    if (x.phase == Phase::open) {
        if (x.buf.starts_with(tool_open)) {
            x.buf.erase(0, tool_open.size());
            return true;
        }
        if (ts.active() && x.buf.starts_with(ts.invoke_open)) {
            const std::size_t close_pos = x.buf.find(ts.invoke_name_close, ts.invoke_open.size());
            if (close_pos == std::string::npos) return false;
            open_function(
                parse::trim_ascii(std::string_view(x.buf).substr(ts.invoke_open.size(),
                                                                 close_pos - ts.invoke_open.size())),
                out);
            x.buf.erase(0, close_pos + ts.invoke_name_close.size());
            x.phase = Phase::function;
            return true;
        }
        if ((ts.active() && is_partial(x.buf, ts.invoke_open)) || is_partial(x.buf, tool_close) ||
            is_partial(x.buf, tool_open)) {
            return false;
        }
        if (!x.any_function) {
            x.phase = Phase::raw;
            x.scanned = 0;
            return true;
        }
        erase_to_tag(x.buf);
        return !x.buf.empty();
    }
    if (ts.active() && x.buf.starts_with(ts.param_open)) {
        const std::size_t close_pos = x.buf.find(ts.param_name_close, ts.param_open.size());
        if (close_pos == std::string::npos) return false;
        std::string_view header =
            std::string_view(x.buf).substr(ts.param_open.size(), close_pos - ts.param_open.size());
        x.param_is_string.reset();
        if (!ts.param_string_true_attr.empty() && header.ends_with(ts.param_string_true_attr)) {
            header.remove_suffix(ts.param_string_true_attr.size());
            x.param_is_string = true;
        } else if (!ts.param_string_false_attr.empty() &&
                   header.ends_with(ts.param_string_false_attr)) {
            header.remove_suffix(ts.param_string_false_attr.size());
            x.param_is_string = false;
        }
        x.key = std::string(parse::trim_ascii(header));
        x.buf.erase(0, close_pos + ts.param_name_close.size());
        x.phase = Phase::value;
        x.scanned = 0;
        return true;
    }
    if (ts.active() && (x.buf.starts_with(ts.invoke_close) || x.buf.starts_with(ts.invoke_open))) {
        if (x.buf.starts_with(ts.invoke_close)) x.buf.erase(0, ts.invoke_close.size());
        close_function(out);
        x.phase = Phase::open;
        return true;
    }
    if ((ts.active() && (is_partial(x.buf, ts.param_open) || is_partial(x.buf, ts.invoke_close) ||
                         is_partial(x.buf, ts.invoke_open))) ||
        is_partial(x.buf, tool_close)) {
        return false;
    }
    erase_to_tag(x.buf);
    return !x.buf.empty();
}

void StreamParser::leave_xml(std::size_t close_at, std::vector<Delta>& out) {
    const std::string rest = xml_.buf.substr(close_at + fmt_->tool_close_tag().size());
    xml_.buf.resize(close_at);
    close_xml(out);
    kind_ = Kind::text;
    trim_reasoning_ = Trim{};
    trim_content_ = Trim{};
    if (stopped_by_tool_limit_) return;
    if (!rest.empty()) route(rest, out);
}

void StreamParser::close_xml(std::vector<Delta>& out) {
    XmlState& x = xml_;
    const TagToolSpec& ts = fmt_->dialect.tag_tools;
    using Phase = XmlState::Phase;
    if (x.phase == Phase::value) {
        std::string_view value = x.buf;
        if (!ts.param_close.empty()) value.remove_suffix(partial_tag_suffix(value, ts.param_close));
        emit_param(unwrap_newlines(value), out);
        close_function(out);
    } else if (x.phase == Phase::function) {
        close_function(out);
    } else if (x.phase == Phase::raw) {
        close_raw(x.buf, out);
    }
    tool_.reset();
    xml_ = XmlState{};
}

void StreamParser::open_function(std::string_view name, std::vector<Delta>& out) {
    xml_.any_function = true;
    xml_.any_param = false;
    tool_.reset();
    if (name.empty()) return;
    tool_ = ToolState{};
    tool_->index = tool_call_count_;
    tool_->id = new_id_();
    tool_->name = std::string(name);
    announce_tool(*tool_, out);
}

void StreamParser::emit_param(std::string_view value, std::vector<Delta>& out) {
    if (!tool_) return;
    std::string args = xml_.any_param ? "," : "{";
    args += py::json_dumps(Json(xml_.key));
    args += ":";
    if (xml_.param_is_string.has_value() && *xml_.param_is_string) {
        args += py::json_dumps(Json(std::string(value)));
    } else {
        args += coerce_param(tools_, *tool_->name, xml_.key, value);
    }
    emit_tool_args(*tool_, args, out);
    xml_.any_param = true;
    xml_.param_is_string.reset();
}

void StreamParser::close_function(std::vector<Delta>& out) {
    if (tool_) {
        emit_tool_args(*tool_, xml_.any_param ? "}" : "{}", out);
        if (!parallel_tool_calls_ && tool_call_count_ >= 1) stopped_by_tool_limit_ = true;
    }
    tool_.reset();
    xml_.any_param = false;
}

void StreamParser::close_raw(std::string_view body, std::vector<Delta>& out) {
    body = uni::py_strip(body);
    if (body.empty()) return;
    std::optional<Json> obj;
    try {
        obj = py::json_loads(body);
    } catch (const py::JsonDecodeError&) {
        obj.reset();
    }
    const Json* name = obj ? get_field(*obj, "name") : nullptr;
    if (name == nullptr || !name->is_string() || name->get_ref<const std::string&>().empty()) {
        emit_content(body, out);
        return;
    }
    Json args = Json::object();
    for (const char* key : {"arguments", "parameters", "args"}) {
        const Json* a = get_field(*obj, key);
        if (is_none(a)) continue;
        args = *a;
        if (args.is_string()) {
            try {
                args = py::json_loads(args.get_ref<const std::string&>());
            } catch (const py::JsonDecodeError&) {
                args = Json::object();
            }
        }
        break;
    }
    ToolState t;
    t.index = tool_call_count_;
    t.id = new_id_();
    t.name = name->get<std::string>();
    announce_tool(t, out);
    emit_tool_args(t, py::json_dumps(args.is_object() ? args : Json::object()), out);
    if (!parallel_tool_calls_ && tool_call_count_ >= 1) stopped_by_tool_limit_ = true;
}

}
