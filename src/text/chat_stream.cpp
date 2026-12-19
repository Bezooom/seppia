#include "text/chat_internal.h"

#include "core/parse.h"
#include "text/pyjson.h"
#include "text/unicode.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace seppia::text {

using Json = nlohmann::ordered_json;
namespace uni = unicode;

namespace {

constexpr std::string_view k_replacement = "\xEF\xBF\xBD";
constexpr int k_think_tool_probe_tokens = 16;
constexpr std::size_t k_max_pending_utf8_bytes = 64;
constexpr std::size_t k_max_header_tokens = 1024;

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
    if (!literal("\"args\"") && !literal("\"arguments\"") && !literal("\"parameters\"")) {
        return std::nullopt;
    }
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

const Json* param_schema(const Json& tools, std::string_view function, std::string_view param) {
    if (!tools.is_array()) return nullptr;
    for (const Json& tool : tools) {
        const Json* fn = detail::get_field(tool, "function");
        if (fn == nullptr || !fn->is_object()) fn = &tool;
        const Json* name = detail::get_field(*fn, "name");
        if (name == nullptr || !name->is_string() ||
            name->get_ref<const std::string&>() != function) {
            continue;
        }
        const Json* params = detail::get_field(*fn, "parameters");
        if (params == nullptr) params = detail::get_field(*fn, "input_schema");
        const Json* props = params != nullptr ? detail::get_field(*params, "properties") : nullptr;
        if (props == nullptr) return nullptr;
        const auto it = props->find(std::string(param));
        return it == props->end() ? nullptr : &*it;
    }
    return nullptr;
}

bool is_string_schema(const Json& schema) {
    const Json* type = detail::get_field(schema, "type");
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
    const Json* values = detail::get_field(schema, "enum");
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
            if (!value.is_number_float() || std::isfinite(value.get<double>())) {
                return py::json_dumps(value);
            }
        } catch (const py::JsonDecodeError&) {
        }
    }
    return py::json_dumps(Json(std::string(raw)));
}

}  // namespace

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
            if (d.tool_call && last.tool_call && !d.tool_call->id &&
                d.tool_call->index == last.tool_call->index) {
                last.tool_call->arguments += d.tool_call->arguments;
                continue;
            }
        }
        out.push_back(d);
    }
    return out;
}

StreamParser::StreamParser(std::shared_ptr<const detail::FormatData> fmt, StreamOptions options)
    : fmt_(std::move(fmt)),
      new_id_(options.id_factory ? std::move(options.id_factory)
                                 : std::function<std::string()>(random_call_id)),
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

Completion StreamParser::result() const {
    return Completion{reasoning_, content_, tool_calls_, finish_reason_, matched_stop_,
                      reasoning_tokens_};
}

std::string StreamParser::decode_ids(std::span<const int32_t> ids) const {
    return fmt_->tokenizer.decode_lossy(ids);
}

bool StreamParser::in_json_string() const noexcept {
    if (state_ != State::body) return false;
    if (kind_ == Kind::tool_token_json) {
        return token_json_.phase == TokenJsonState::Phase::args && token_json_.json_str.in_string;
    }
    if (kind_ == Kind::tool_xml) {
        return xml_.phase == XmlState::Phase::raw && xml_.raw_is_json && xml_.raw_json_str.in_string;
    }
    return false;
}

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
    if (in_json_string()) {
        const std::string text = detok_push(tok);
        if (!text.empty()) route(text, out);
        return;
    }
    if (fmt.effective_tool_framing() == ToolFraming::control_token_json) {
        if (fmt.tool_call_id_id >= 0 && tok == fmt.tool_call_id_id && state_ == State::body &&
            kind_ == Kind::tool_token_json &&
            token_json_.phase == TokenJsonState::Phase::name) {
            const std::string tail = detok_flush();
            if (!tail.empty()) token_json_.name.append(tail);
            token_json_.name = std::string(uni::py_strip(token_json_.name));
            token_json_.id.clear();
            token_json_.phase = TokenJsonState::Phase::call_id;
            return;
        }
        if (fmt.tool_args_id >= 0 && tok == fmt.tool_args_id && state_ == State::body &&
            kind_ == Kind::tool_token_json &&
            (token_json_.phase == TokenJsonState::Phase::name ||
             token_json_.phase == TokenJsonState::Phase::call_id)) {
            const std::string tail = detok_flush();
            if (!tail.empty()) {
                if (token_json_.phase == TokenJsonState::Phase::name) {
                    token_json_.name.append(tail);
                } else {
                    token_json_.id.append(tail);
                }
            }
            token_json_.name = std::string(uni::py_strip(token_json_.name));
            token_json_.id = std::string(uni::py_strip(token_json_.id));
            token_json_.phase = TokenJsonState::Phase::args;
            return;
        }
    }
    if (const auto kind = fmt.content_kind.find(tok); kind != fmt.content_kind.end()) {
        if (!fmt.is_inline_tags() && state_ == State::body && kind_ == Kind::tool_json && tool_ &&
            tool_->json_str.in_string) {
            const std::string text = detok_push(tok);
            if (!text.empty()) route(text, out);
            return;
        }
        if (fmt.is_inline_tags() && state_ == State::body) {
            const bool stay_literal =
                (kind_ == Kind::thinking && tok != fmt.think_close_id) ||
                (kind_ == Kind::tool_xml && tok != fmt.tool_close_id && tok != fmt.tool_open_id);
            if (stay_literal) {
                if (kind_ == Kind::thinking) ++reasoning_tokens_;
                std::string text = detok_push(tok);
                if (kind_ == Kind::thinking && tok == fmt.tool_open_id && !tools_.empty() &&
                    fmt.effective_tool_framing() == ToolFraming::inline_xml) {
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
            if (finished()) return;
        } else if (state_ == State::header) {
            header_ = decode_ids(header_ids_);
        } else {
            header_.clear();
        }
        header_ids_.clear();
        const bool closing_think = (fmt.think_close_id >= 0 && tok == fmt.think_close_id);
        begin_body(static_cast<Kind>(kind->second));
        if (closing_think && fmt.dialect.strip_leading_newline_after_think) {
            strip_post_think_newline_ = true;
        }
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
    const std::string_view after =
        py_lstrip(std::string_view(think_tool_hold_).substr(think_tool_tag_len_));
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
    strip_post_think_newline_ = false;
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
    } else if (kind == Kind::tool_token_json) {
        tool_.reset();
        token_json_ = TokenJsonState{};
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
    } else if (kind_ == Kind::tool_token_json) {
        close_token_json(out);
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
        if (fmt_->effective_tool_framing() == ToolFraming::inline_xml &&
            !fmt_->dialect.tool_open.empty()) {
            push_inline_tool_text(text, out);
        } else {
            route_text(text, out);
        }
    } else if (kind_ == Kind::tool_json) {
        push_tool_text(text, out);
    } else if (kind_ == Kind::tool_xml) {
        push_xml(text, out);
    } else if (kind_ == Kind::tool_token_json) {
        push_token_json(text, out);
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
    if (strip_post_think_newline_) {
        while (!text.empty() && text.front() == '\n') text.remove_prefix(1);
        if (text.empty()) return;
        strip_post_think_newline_ = false;
    }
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
        const std::string_view target =
            in_think_tag_ ? fmt_->think_close_tag() : fmt_->think_open_tag();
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
            const bool was_thinking = in_think_tag_;
            in_think_tag_ = !in_think_tag_;
            if (was_thinking && !in_think_tag_ && fmt_->dialect.strip_leading_newline_after_think) {
                strip_post_think_newline_ = true;
            }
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

void StreamParser::emit_tool_args(const ToolState& t, std::string_view args,
                                  std::vector<Delta>& out) {
    if (args.empty()) return;
    if (accumulate_) tool_calls_[static_cast<std::size_t>(t.index)].arguments += args;
    out.push_back(
        Delta{.tool_call = ToolCallDelta{t.index, std::nullopt, std::nullopt, std::string(args)}});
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
    t.json_str.feed(text);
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
        const Json* n = detail::get_field(*obj, "name");
        if (n != nullptr && n->is_string() && !n->get_ref<const std::string&>().empty()) {
            name = n->get<std::string>();
        }
        const Json* args = detail::get_field(*obj, "args");
        if (detail::is_none(args)) args = detail::get_field(*obj, "arguments");
        if (detail::is_none(args)) {
            arguments = "{}";
        } else if (args->is_object()) {
            arguments = py::json_dumps(*args);
        } else if (args->is_string()) {
            arguments = args->get<std::string>();
        } else {
            arguments = py::json_dumps(*args);
        }
    }
    if (name.empty()) {
        const std::string_view raw = uni::py_strip(t.prefix_buf);
        if (!raw.empty()) emit_content(raw, out);
        return;
    }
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
    if (x.phase == Phase::raw && x.raw_is_json && !tool_close.empty()) {
        std::size_t pos = x.scanned;
        while (pos < x.buf.size()) {
            if (x.raw_json_str.in_string) {
                x.raw_json_str.feed(x.buf[pos]);
                ++pos;
                continue;
            }
            if (x.buf[pos] == tool_close[0]) {
                const std::size_t avail = x.buf.size() - pos;
                if (avail >= tool_close.size()) {
                    if (std::string_view(x.buf).compare(pos, tool_close.size(), tool_close) == 0) {
                        leave_xml(pos, out);
                        return false;
                    }
                } else if (tool_close.starts_with(std::string_view(x.buf).substr(pos))) {
                    x.scanned = pos;
                    return false;
                }
            }
            x.raw_json_str.feed(x.buf[pos]);
            ++pos;
        }
        x.scanned = pos;
        return false;
    }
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
            open_function(parse::trim_ascii(std::string_view(x.buf).substr(
                              ts.invoke_open.size(), close_pos - ts.invoke_open.size())),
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
            x.raw_json_str = JsonStringTracker{};
            x.raw_is_json = !x.buf.empty() && x.buf[0] == '{';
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
    } else if (x.phase == Phase::open) {
        const std::string_view leftover = uni::py_strip(x.buf);
        if (!leftover.empty()) emit_content(leftover, out);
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
    const Json* name = obj ? detail::get_field(*obj, "name") : nullptr;
    if (name == nullptr || !name->is_string() || name->get_ref<const std::string&>().empty()) {
        if (const auto m = match_tool_prefix(body)) {
            std::string parsed_name;
            try {
                const Json loaded = py::json_loads(m->name_literal);
                if (loaded.is_string()) parsed_name = loaded.get<std::string>();
            } catch (const py::JsonDecodeError&) {
                parsed_name.clear();
            }
            if (!parsed_name.empty()) {
                ToolState t;
                t.index = tool_call_count_;
                t.id = new_id_();
                t.name = std::move(parsed_name);
                announce_tool(t, out);
                emit_tool_args(t, uni::py_strip(body.substr(m->end)), out);
                if (!parallel_tool_calls_ && tool_call_count_ >= 1) stopped_by_tool_limit_ = true;
                return;
            }
        }
        emit_content(body, out);
        return;
    }
    std::string serialized_args = "{}";
    for (const char* key : {"arguments", "parameters", "args"}) {
        const Json* a = detail::get_field(*obj, key);
        if (detail::is_none(a)) continue;
        if (a->is_string()) {
            const std::string& raw = a->get_ref<const std::string&>();
            if (raw.empty()) {
                serialized_args = "{}";
            } else {
                try {
                    const Json parsed = py::json_loads(raw);
                    serialized_args = parsed.is_object() ? py::json_dumps(parsed) : raw;
                } catch (const py::JsonDecodeError&) {
                    serialized_args = raw;
                }
            }
        } else {
            serialized_args = py::json_dumps(*a);
        }
        break;
    }
    ToolState t;
    t.index = tool_call_count_;
    t.id = new_id_();
    t.name = name->get<std::string>();
    announce_tool(t, out);
    emit_tool_args(t, serialized_args, out);
    if (!parallel_tool_calls_ && tool_call_count_ >= 1) stopped_by_tool_limit_ = true;
}

bool StreamParser::commit_token_json(std::vector<Delta>& out) {
    if (token_json_.phase != TokenJsonState::Phase::args || token_json_.name.empty()) return false;
    const std::string_view trimmed = uni::py_strip(token_json_.args_buf);
    if (token_json_.id.empty()) token_json_.id = new_id_();
    const int index = tool_call_count_;
    ++tool_call_count_;
    if (accumulate_) {
        tool_calls_.push_back(ToolCall{token_json_.id, token_json_.name, std::string(trimmed)});
    }
    out.push_back(Delta{.tool_call = ToolCallDelta{index, token_json_.id, token_json_.name, ""}});
    if (!trimmed.empty()) {
        out.push_back(Delta{.tool_call = ToolCallDelta{index, std::nullopt, std::nullopt,
                                                       std::string(trimmed)}});
    }
    token_json_ = TokenJsonState{};
    token_json_.phase = TokenJsonState::Phase::between_calls;
    if (!parallel_tool_calls_ && tool_call_count_ >= 1) stopped_by_tool_limit_ = true;
    return true;
}

void StreamParser::fallback_token_json(std::vector<Delta>& out) {
    std::string fallback;
    fallback.reserve(token_json_.name.size() + token_json_.args_buf.size());
    fallback.append(token_json_.name);
    fallback.append(token_json_.args_buf);
    token_json_ = TokenJsonState{};
    token_json_.phase = TokenJsonState::Phase::between_calls;
    if (!fallback.empty()) emit_content(fallback, out);
}

void StreamParser::push_token_json(std::string_view text, std::vector<Delta>& out) {
    if (text.empty()) return;
    if (token_json_.phase == TokenJsonState::Phase::name) {
        token_json_.name.append(text);
        return;
    }
    if (token_json_.phase == TokenJsonState::Phase::call_id) {
        token_json_.id.append(text);
        return;
    }
    if (token_json_.phase == TokenJsonState::Phase::between_calls) {
        const std::string_view rem = py_lstrip(text);
        if (rem.empty()) return;
        token_json_ = TokenJsonState{};
        kind_ = Kind::text;
        route(rem, out);
        return;
    }
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        token_json_.args_buf.push_back(ch);
        if (token_json_.json_str.in_string) {
            token_json_.json_str.feed(ch);
            continue;
        }
        if (!token_json_.args_started) {
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
            token_json_.args_started = true;
            if (ch == '{') {
                token_json_.saw_open_brace = true;
                token_json_.brace_depth = 1;
            } else if (ch == '"') {
                token_json_.json_str.feed(ch);
            }
            continue;
        }
        if (ch == '"') {
            token_json_.json_str.feed(ch);
        } else if (token_json_.saw_open_brace && ch == '{') {
            ++token_json_.brace_depth;
        } else if (token_json_.saw_open_brace && ch == '}') {
            --token_json_.brace_depth;
            if (token_json_.brace_depth == 0) {
                const std::string_view rest = text.substr(i + 1);
                if (commit_token_json(out)) {
                    if (stopped_by_tool_limit_ || rest.empty()) return;
                    push_token_json(rest, out);
                    return;
                }
                fallback_token_json(out);
                kind_ = Kind::text;
                if (!rest.empty()) route(rest, out);
                return;
            }
        }
    }
}

void StreamParser::close_token_json(std::vector<Delta>& out) {
    if (token_json_.phase != TokenJsonState::Phase::between_calls) {
        if (!commit_token_json(out)) fallback_token_json(out);
    }
    token_json_ = TokenJsonState{};
}

}  // namespace seppia::text
