#include "serve/protocol.h"

#include "core/os.h"
#include "core/parse.h"
#include "serve/chat.h"

#include <cstdio>
#include <random>

#include <string>
#include <utility>

namespace seppia::serve {
namespace {

class OpenAiSseWriter final : public SseWriter {
  public:
    OpenAiSseWriter(SseSink& sink, std::string_view job_id, int64_t created,
                    std::string_view model_id, int input_tokens, bool include_usage,
                    const text::Tokenizer* tok = nullptr)
        : sink_(sink),
          job_id_(job_id),
          created_(created),
          model_id_(model_id),
          input_tokens_(input_tokens),
          include_usage_(include_usage),
          tok_(tok) {
        sink_.write(sse_frame(dump(chunk_json(job_id_, created_, model_id_,
                                              Json{{"role", "assistant"}, {"content", ""}},
                                              std::nullopt, include_usage_))));
    }

    void write_delta(const text::Delta& delta, int output_tokens) override {
        const Json d = delta_json(delta);
        if (!d.empty()) {
            const std::vector<TokenLogprob>* lp =
                lp_pending_.empty() ? nullptr : &lp_pending_;
            sink_.write(sse_frame(dump(chunk_json(job_id_, created_, model_id_, d, std::nullopt,
                                                  include_usage_, output_tokens,
                                                  std::nullopt, lp, tok_))));
            lp_pending_.clear();
        }
    }

    void push_logprobs(const std::vector<TokenLogprob>& rows) override {
        lp_pending_.insert(lp_pending_.end(), rows.begin(), rows.end());
    }

    void finish(const std::optional<std::string>& finish_reason,
                const std::optional<std::string>&, int output_tokens, int cached_tokens,
                int reasoning_tokens, const std::optional<GenerateStats>& timings, int) override {
        const std::vector<TokenLogprob>* lp =
            lp_pending_.empty() ? nullptr : &lp_pending_;
        sink_.write(sse_frame(dump(chunk_json(
            job_id_, created_, model_id_, Json::object(), finish_reason, include_usage_,
            output_tokens, include_usage_ ? std::nullopt : timings, lp, tok_))));
        lp_pending_.clear();
        if (include_usage_) {
            sink_.write(sse_frame(dump(usage_chunk_json(job_id_, created_, model_id_, input_tokens_,
                                                        output_tokens, cached_tokens,
                                                        reasoning_tokens, timings))));
        }
        sink_.write(sse_frame("[DONE]"));
    }

    void fail(std::string_view message, int) override {
        sink_.write(sse_frame(dump(error_body(500, message))));
        sink_.write(sse_frame("[DONE]"));
    }

  private:
    SseSink& sink_;
    std::string job_id_;
    int64_t created_ = 0;
    std::string model_id_;
    int input_tokens_ = 0;
    bool include_usage_ = false;
    const text::Tokenizer* tok_ = nullptr;
    std::vector<TokenLogprob> lp_pending_;
};

class LegacyCompletionsSseWriter final : public SseWriter {
  public:
    LegacyCompletionsSseWriter(SseSink& sink, std::string_view job_id, int64_t created,
                               std::string_view model_id, int input_tokens, bool include_usage,
                               const text::Tokenizer* tok, std::string_view echo_prefix,
                               std::string_view suffix)
        : sink_(sink),
          job_id_(job_id),
          created_(created),
          model_id_(model_id),
          input_tokens_(input_tokens),
          include_usage_(include_usage),
          tok_(tok),
          suffix_(suffix) {
        if (!echo_prefix.empty()) {
            sink_.write(sse_frame(dump(legacy_chunk_json(job_id_, created_, model_id_, echo_prefix,
                                                         std::nullopt, include_usage_,
                                                         std::nullopt, nullptr, tok_, 0))));
            text_offset_ = echo_prefix.size();
        }
    }

    void write_delta(const text::Delta& delta, int) override {
        std::string piece = delta.reasoning_content + delta.content;
        if (piece.empty() && lp_pending_.empty()) return;
        const std::vector<TokenLogprob>* lp = lp_pending_.empty() ? nullptr : &lp_pending_;
        sink_.write(sse_frame(dump(legacy_chunk_json(job_id_, created_, model_id_, piece,
                                                     std::nullopt, include_usage_, std::nullopt,
                                                     lp, tok_, text_offset_))));
        text_offset_ += piece.size();
        lp_pending_.clear();
    }

    void push_logprobs(const std::vector<TokenLogprob>& rows) override {
        lp_pending_.insert(lp_pending_.end(), rows.begin(), rows.end());
    }

    void finish(const std::optional<std::string>& finish_reason,
                const std::optional<std::string>&, int output_tokens, int cached_tokens, int,
                const std::optional<GenerateStats>& timings, int) override {
        const std::vector<TokenLogprob>* lp = lp_pending_.empty() ? nullptr : &lp_pending_;
        sink_.write(sse_frame(dump(legacy_chunk_json(
            job_id_, created_, model_id_, suffix_, finish_reason, include_usage_,
            include_usage_ ? std::nullopt : timings, lp, tok_, text_offset_))));
        lp_pending_.clear();
        if (include_usage_) {
            sink_.write(sse_frame(dump(legacy_usage_chunk_json(
                job_id_, created_, model_id_, input_tokens_, output_tokens, cached_tokens,
                timings))));
        }
        sink_.write(sse_frame("[DONE]"));
    }

    void fail(std::string_view message, int) override {
        sink_.write(sse_frame(dump(error_body(500, message))));
        sink_.write(sse_frame("[DONE]"));
    }

  private:
    SseSink& sink_;
    std::string job_id_;
    int64_t created_ = 0;
    std::string model_id_;
    int input_tokens_ = 0;
    bool include_usage_ = false;
    const text::Tokenizer* tok_ = nullptr;
    std::string suffix_;
    std::size_t text_offset_ = 0;
    std::vector<TokenLogprob> lp_pending_;
};

}  // namespace

const std::string* str_at(const Json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? &it->get_ref<const std::string&>() : nullptr;
}

std::string flatten_text_blocks(const Json& content, const char* param) {
    if (content.is_string()) return content.get<std::string>();
    if (content.is_null()) return {};
    if (!content.is_array()) {
        throw BadRequest("content must be a string or an array of blocks", param);
    }
    std::string out;
    for (const Json& block : content) {
        if (block.is_string()) {
            out += block.get<std::string>();
            continue;
        }
        if (!block.is_object()) {
            throw BadRequest("content block must be a string or an object", param);
        }
        const std::string* type = str_at(block, "type");
        if (type && (*type == "text" || *type == "input_text" || *type == "output_text")) {
            const std::string* t = str_at(block, "text");
            if (!t) throw BadRequest("text block requires string 'text'", param);
            out += *t;
        } else if (type && (*type == "image" || *type == "input_image" || *type == "image_url")) {
            continue;
        } else {
            throw BadRequest(
                "unsupported content block type: " + (type ? *type : std::string("<missing>")),
                param);
        }
    }
    return out;
}

Json make_function_tool(const Json& t, const char* schema_key, const char* param) {
    const std::string* name = str_at(t, "name");
    if (!name || name->empty()) throw BadRequest("tool entry requires 'name'", param);
    Json fn{{"name", *name}};
    if (const std::string* desc = str_at(t, "description")) fn["description"] = *desc;
    if (const auto s = t.find(schema_key); s != t.end() && !s->is_null()) {
        fn["parameters"] = *s;
    } else {
        fn["parameters"] = Json{{"type", "object"}, {"properties", Json::object()}};
    }
    return Json{{"type", "function"}, {"function", std::move(fn)}};
}

Json make_named_tool_choice(std::string_view name) {
    return Json{{"type", "function"}, {"function", {{"name", name}}}};
}

void flush_pending_assistant(Json& pending_calls, Json& out_messages) {
    if (pending_calls.empty()) return;
    if (!out_messages.empty() && out_messages.back().is_object() &&
        str_at(out_messages.back(), "role") != nullptr &&
        *str_at(out_messages.back(), "role") == "assistant") {
        Json& prev = out_messages.back();
        if (!prev.contains("tool_calls") || !prev["tool_calls"].is_array()) {
            prev["tool_calls"] = Json::array();
        }
        for (Json& tc : pending_calls) prev["tool_calls"].push_back(std::move(tc));
    } else {
        out_messages.push_back(
            Json{{"role", "assistant"}, {"content", ""}, {"tool_calls", std::move(pending_calls)}});
    }
    pending_calls = Json::array();
}

std::string sse_frame(std::string_view payload) {
    std::string out;
    out.reserve(payload.size() + 8);
    out.append("data: ").append(payload).append("\n\n");
    return out;
}

std::string sse_event_frame(std::string_view event, const Json& payload) {
    const std::string data = dump(payload);
    std::string out;
    out.reserve(event.size() + data.size() + 18);
    out.append("event: ").append(event).append("\ndata: ").append(data).append("\n\n");
    return out;
}

Json protocol_error_body(ApiProtocol protocol, int status, std::string_view message,
                         const std::optional<std::string>& param) {
    if (protocol == ApiProtocol::anthropic_messages) {
        return anthropic_error_body(status, message);
    }
    return error_body(status, message, param);
}

Json protocol_completion_json(ApiProtocol protocol, std::string_view id, int64_t created,
                              std::string_view model_id, const text::Completion& result,
                              int input_tokens, int output_tokens, int cached_tokens,
                              const std::optional<GenerateStats>& timings,
                              const std::vector<TokenLogprob>* logprobs,
                              const text::Tokenizer* tok, int cache_created_tokens,
                              std::string_view echo_prefix, std::string_view suffix) {
    if (protocol == ApiProtocol::legacy_completions) {
        std::string full_text;
        full_text.reserve(echo_prefix.size() + result.reasoning_content.size() +
                          result.content.size() + suffix.size());
        full_text.append(echo_prefix);
        full_text.append(result.reasoning_content);
        full_text.append(result.content);
        full_text.append(suffix);
        return legacy_completion_json(id, created, model_id, full_text, result.finish_reason,
                                      input_tokens, output_tokens, cached_tokens, timings,
                                      logprobs, tok, echo_prefix.size());
    }
    if (protocol == ApiProtocol::anthropic_messages) {
        return anthropic_message_json(id, model_id, result, input_tokens, output_tokens,
                                      cached_tokens, cache_created_tokens);
    }
    if (protocol == ApiProtocol::openai_responses) {
        return responses_object_json(id, created, model_id, result, input_tokens, output_tokens,
                                     "completed", cached_tokens);
    }
    return completion_json(id, created, model_id, result, input_tokens, output_tokens,
                           cached_tokens, timings, logprobs, tok);
}

std::unique_ptr<SseWriter> make_sse_writer(ApiProtocol protocol, SseSink& sink,
                                           std::string_view job_id, int64_t created,
                                           std::string_view model_id, int input_tokens,
                                           bool include_usage, const text::Tokenizer* tok,
                                           std::string_view echo_prefix, std::string_view suffix) {
    if (protocol == ApiProtocol::legacy_completions) {
        return std::make_unique<LegacyCompletionsSseWriter>(
            sink, job_id, created, model_id, input_tokens, include_usage, tok, echo_prefix, suffix);
    }
    if (protocol == ApiProtocol::anthropic_messages) {
        return make_anthropic_sse_writer(sink, job_id, model_id, input_tokens);
    }
    if (protocol == ApiProtocol::openai_responses) {
        return make_responses_sse_writer(sink, job_id, created, model_id, input_tokens);
    }
    return std::make_unique<OpenAiSseWriter>(sink, job_id, created, model_id, input_tokens,
                                             include_usage, tok);
}

namespace {

constexpr uint64_t k_sip_k0 = 0x7365707069613234ULL;
constexpr uint64_t k_sip_k1 = 0x7072656669786873ULL;
constexpr std::size_t k_prefix_hash_max_tokens = 256;
constexpr std::size_t k_max_cache_ns_bytes = 128;

uint64_t rotl64(uint64_t x, int b) noexcept { return (x << b) | (x >> (64 - b)); }

void sip_round(uint64_t& v0, uint64_t& v1, uint64_t& v2, uint64_t& v3) noexcept {
    v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
    v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
    v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
    v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
}

uint64_t load_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (i * 8);
    return v;
}

std::string random_req_id() {
    thread_local std::mt19937_64 rng{
        std::random_device{}() ^ (static_cast<uint64_t>(std::random_device{}()) << 32)};
    char buf[24];
    std::snprintf(buf, sizeof(buf), "req_%016llx", static_cast<unsigned long long>(rng()));
    return std::string(buf, 20);
}

}  // namespace

uint64_t siphash24(uint64_t k0, uint64_t k1, std::span<const uint8_t> data) noexcept {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;
    const std::size_t nblocks = data.size() / 8;
    for (std::size_t i = 0; i < nblocks; ++i) {
        const uint64_t m = load_le64(data.data() + i * 8);
        v3 ^= m;
        sip_round(v0, v1, v2, v3);
        sip_round(v0, v1, v2, v3);
        v0 ^= m;
    }
    uint64_t b = static_cast<uint64_t>(data.size()) << 56;
    const uint8_t* tail = data.data() + nblocks * 8;
    const std::size_t rem = data.size() & 7;
    for (std::size_t i = 0; i < rem; ++i) b |= static_cast<uint64_t>(tail[i]) << (i * 8);
    v3 ^= b;
    sip_round(v0, v1, v2, v3);
    sip_round(v0, v1, v2, v3);
    v0 ^= b;
    v2 ^= 0xff;
    for (int i = 0; i < 4; ++i) sip_round(v0, v1, v2, v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

uint64_t derive_tenant_ns(std::string_view cache_ns_header, std::string_view presented_api_key,
                          tier::CacheIsolation isolation) noexcept {
    if (isolation == tier::CacheIsolation::off) return 0;
    std::string_view raw = parse::trim_ascii(cache_ns_header);
    if (raw.size() > k_max_cache_ns_bytes) raw = raw.substr(0, k_max_cache_ns_bytes);
    if (!raw.empty()) {
        return siphash24(
            k_sip_k0, k_sip_k1,
            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(raw.data()), raw.size()));
    }
    if (isolation == tier::CacheIsolation::tenant) {
        const std::string_view key = parse::trim_ascii(presented_api_key);
        if (!key.empty()) {
            return siphash24(
                k_sip_k1, k_sip_k0,
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(key.data()), key.size()));
        }
    }
    return 0;
}

std::string compute_prefix_hash_hex(std::string_view model_id, uint64_t tenant_ns,
                                    std::span<const int32_t> prompt_ids) {
    const std::size_t n = std::min(prompt_ids.size(), k_prefix_hash_max_tokens);
    std::vector<uint8_t> buf;
    buf.reserve(model_id.size() + 1 + 8 + n * 4);
    buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(model_id.data()),
               reinterpret_cast<const uint8_t*>(model_id.data() + model_id.size()));
    buf.push_back(0);
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((tenant_ns >> (i * 8)) & 0xFF));
    for (std::size_t i = 0; i < n; ++i) {
        const uint32_t tok = static_cast<uint32_t>(prompt_ids[i]);
        for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((tok >> (b * 8)) & 0xFF));
    }
    return os::hex_u64(siphash24(k_sip_k0, k_sip_k1, buf));
}

std::string resolve_request_id(std::string_view incoming, bool& invalid_crlf) {
    invalid_crlf = false;
    if (incoming.empty()) return random_req_id();
    for (unsigned char c : incoming) {
        if (c == '\r' || c == '\n') {
            invalid_crlf = true;
            return {};
        }
    }
    if (incoming.size() > 128) return random_req_id();
    for (unsigned char c : incoming) {
        if (c < 0x21 || c > 0x7E) return random_req_id();
    }
    return std::string(incoming);
}

std::string normalize_default_effort(std::string_view raw) {
    const std::string_view trimmed = parse::trim_ascii(raw);
    if (trimmed.empty()) return {};
    const std::string lower = parse::ascii_lower(trimmed);
    if (lower == "off") return "none";
    for (const std::string_view level : text::k_effort_levels) {
        if (lower == level) return lower;
    }
    throw std::invalid_argument(
        "invalid --default-effort '" + std::string(raw) +
        "': expected none, off, minimal, low, medium, high, xhigh, or max");
}

int effective_thinking_budget(int max_new_tokens, std::optional<int> explicit_budget,
                              int reserve_tokens, bool has_tools,
                              int thinking_max_tokens) noexcept {
    if (max_new_tokens <= 0) return 0;
    if (explicit_budget.has_value()) {
        return (*explicit_budget > 0 && *explicit_budget < max_new_tokens) ? *explicit_budget : 0;
    }
    int budget = 0;
    if (reserve_tokens > 0 && max_new_tokens >= 8) {
        constexpr int k_tool_min_reserve_tokens = 1024;
        const int target_reserve =
            has_tools ? std::max(reserve_tokens,
                                 std::min(max_new_tokens / 3, k_tool_min_reserve_tokens))
                      : reserve_tokens;
        const int min_res = std::min(64, max_new_tokens / 2);
        const int eff_reserve = std::min(
            {target_reserve, max_new_tokens - 1, std::max(min_res, max_new_tokens / 3)});
        budget = max_new_tokens - eff_reserve;
    }
    if (thinking_max_tokens > 0 && thinking_max_tokens < max_new_tokens) {
        budget = budget > 0 ? std::min(budget, thinking_max_tokens) : thinking_max_tokens;
    }
    return budget;
}

HttpResponse make_json_response(int status, const Json& body,
                                std::vector<std::pair<std::string, std::string>> headers) {
    HttpResponse res;
    res.status = status;
    res.content_type = "application/json";
    res.headers = std::move(headers);
    res.body = dump(body);
    return res;
}

}  // namespace seppia::serve
