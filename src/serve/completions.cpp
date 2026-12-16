#include "serve/openai.h"

#include "text/unicode.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

Json legacy_logprobs_json(const std::vector<TokenLogprob>* rows, const text::Tokenizer* tok,
                          std::size_t text_offset_base) {
    if (rows == nullptr) return nullptr;
    Json tokens = Json::array();
    Json token_logprobs = Json::array();
    Json top_logprobs = Json::array();
    Json text_offset = Json::array();

    std::size_t offset = text_offset_base;
    for (const TokenLogprob& row : *rows) {
        std::string tok_str;
        if (tok != nullptr) tok_str = text::unicode::utf8_lossy(tok->token_bytes_view(row.token_id));
        tokens.push_back(tok_str);
        token_logprobs.push_back(std::isfinite(row.logprob) ? row.logprob : -9999.0f);
        text_offset.push_back(static_cast<int64_t>(offset));
        offset += tok_str.size();

        Json top_map = Json::object();
        for (const TokenLogprob::Alt& alt : row.top) {
            std::string alt_str =
                tok != nullptr ? text::unicode::utf8_lossy(tok->token_bytes_view(alt.token_id))
                               : std::to_string(alt.token_id);
            top_map[std::move(alt_str)] = std::isfinite(alt.logprob) ? alt.logprob : -9999.0f;
        }
        top_logprobs.push_back(std::move(top_map));
    }

    return Json{
        {"tokens", std::move(tokens)},
        {"token_logprobs", std::move(token_logprobs)},
        {"top_logprobs", std::move(top_logprobs)},
        {"text_offset", std::move(text_offset)},
    };
}

Json legacy_usage_json(int prompt_tokens, int completion_tokens, int cached_tokens) {
    const int clamped_cached = std::clamp(cached_tokens, 0, std::max(0, prompt_tokens));
    return Json{
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"total_tokens", prompt_tokens + completion_tokens},
        {"prompt_tokens_details", Json{{"cached_tokens", clamped_cached}}},
    };
}

}  // namespace

ChatRequest parse_completions_request(const Json& body, const text::ChatFormat& fmt,
                                      int max_model_len, const Sampling& defaults,
                                      bool supports_prompt_logprobs) {
    if (const Json* m = find_non_null(body, "model")) {
        if (!m->is_string()) throw BadRequest("'model' must be a string", "model");
    }
    if (parse_int_field(body, "n", Bound{1, "1"}, Bound{1, "1"}).value_or(1) != 1) {
        throw BadRequest("only n=1 is supported", "n");
    }
    if (parse_int_field(body, "best_of", Bound{1, "1"}, Bound{1, "1"}).value_or(1) != 1) {
        throw BadRequest("only best_of=1 is supported", "best_of");
    }

    const Json* prompt_val = find_non_null(body, "prompt");
    if (prompt_val == nullptr) {
        throw BadRequest("'prompt' is required", "prompt");
    }

    const text::Tokenizer& tok = fmt.tokenizer();
    const int vocab_size = static_cast<int>(tok.vocab_size());
    std::vector<int32_t> prompt_ids;
    std::string prompt_text;

    auto encode_str = [&](const std::string& s) {
        if (s.empty()) throw BadRequest("'prompt' must not be empty", "prompt");
        prompt_text = s;
        prompt_ids = tok.encode(s, true);
        if (prompt_ids.empty()) throw BadRequest("'prompt' encoded to zero tokens", "prompt");
    };

    if (prompt_val->is_string()) {
        encode_str(prompt_val->get_ref<const std::string&>());
    } else if (prompt_val->is_array()) {
        if (prompt_val->empty()) {
            throw BadRequest("'prompt' array must not be empty", "prompt");
        }
        const bool all_ints = std::all_of(prompt_val->begin(), prompt_val->end(), [](const Json& e) {
            return e.is_number_integer() || e.is_number_unsigned();
        });
        if (all_ints) {
            prompt_ids.reserve(prompt_val->size());
            for (const Json& e : *prompt_val) {
                const int64_t tid = e.is_number_unsigned()
                                        ? static_cast<int64_t>(e.get<uint64_t>())
                                        : e.get<int64_t>();
                if (tid < 0 || tid >= vocab_size) {
                    throw BadRequest("token id in 'prompt' is out of range [0, " +
                                         std::to_string(vocab_size) + ")",
                                     "prompt");
                }
                prompt_ids.push_back(static_cast<int32_t>(tid));
            }
            prompt_text = tok.decode_lossy(prompt_ids);
        } else if (prompt_val->size() == 1 && (*prompt_val)[0].is_string()) {
            encode_str((*prompt_val)[0].get_ref<const std::string&>());
        } else if (prompt_val->size() == 1 && (*prompt_val)[0].is_array()) {
            const Json& inner = (*prompt_val)[0];
            if (inner.empty()) throw BadRequest("'prompt' token array must not be empty", "prompt");
            prompt_ids.reserve(inner.size());
            for (const Json& e : inner) {
                if (e.is_boolean() || (!e.is_number_integer() && !e.is_number_unsigned())) {
                    throw BadRequest("'prompt' token array must contain integers", "prompt");
                }
                const int64_t tid = e.is_number_unsigned()
                                        ? static_cast<int64_t>(e.get<uint64_t>())
                                        : e.get<int64_t>();
                if (tid < 0 || tid >= vocab_size) {
                    throw BadRequest("token id in 'prompt' is out of range [0, " +
                                         std::to_string(vocab_size) + ")",
                                     "prompt");
                }
                prompt_ids.push_back(static_cast<int32_t>(tid));
            }
            prompt_text = tok.decode_lossy(prompt_ids);
        } else {
            throw BadRequest("only a single prompt string or token array is supported", "prompt");
        }
    } else {
        throw BadRequest("'prompt' must be a string, 1-element string array, or token-id array",
                         "prompt");
    }

    const int64_t room = static_cast<int64_t>(max_model_len) - static_cast<int64_t>(prompt_ids.size());
    if (room <= 0) {
        throw BadRequest("prompt has " + std::to_string(prompt_ids.size()) +
                             " tokens, which exceeds the model's maximum context length of " +
                             std::to_string(max_model_len) + " tokens (context_length_exceeded)",
                         "prompt");
    }

    ChatRequest req{};
    req.is_legacy_completions = true;
    req.enable_thinking = false;
    req.prompt_ids = std::move(prompt_ids);

    const std::optional<int64_t> max_tokens = parse_int_field(body, "max_tokens", Bound{1, "1"});
    req.max_new_tokens = static_cast<int>(std::min(max_tokens.value_or(std::min<int64_t>(16, room)), room));

    parse_sampling_fields(body, defaults, vocab_size, req.sampling);
    req.stop = parse_stop_field(body);
    parse_stream_options(body, req.stream, req.include_usage);

    bool echo = false;
    if (const Json* echo_val = find_non_null(body, "echo")) {
        if (!echo_val->is_boolean()) throw BadRequest("'echo' must be a boolean", "echo");
        echo = echo_val->get<bool>();
    }
    if (const Json* suf = find_non_null(body, "suffix")) {
        if (!suf->is_string()) throw BadRequest("'suffix' must be a string", "suffix");
        req.suffix = suf->get<std::string>();
    }
    if (const auto lp = parse_int_field(body, "logprobs", Bound{0, "0"}, Bound{5, "5"})) {
        req.want_logprobs = true;
        req.logprobs_top_k = static_cast<int>(*lp);
        req.sampling.logprobs = true;
        req.sampling.logprobs_top_k = req.logprobs_top_k;
    }
    if (echo && req.want_logprobs && !supports_prompt_logprobs) {
        throw BadRequest("'echo=true' with 'logprobs' is not supported by this engine", "echo");
    }
    if (echo) req.echo_prefix = std::move(prompt_text);

    return req;
}

Json legacy_completion_json(std::string_view id, int64_t created, std::string_view model_id,
                            std::string_view text, const std::optional<std::string>& finish_reason,
                            int prompt_tokens, int completion_tokens, int cached_tokens,
                            const std::optional<GenerateStats>& timings,
                            const std::vector<TokenLogprob>* logprobs,
                            const text::Tokenizer* tok, std::size_t text_offset_base) {
    Json out{
        {"id", id},
        {"object", "text_completion"},
        {"created", created},
        {"model", model_id},
        {"choices",
         Json::array({Json{
             {"text", text},
             {"index", 0},
             {"logprobs", legacy_logprobs_json(logprobs, tok, text_offset_base)},
             {"finish_reason", finish_reason.has_value() ? Json(*finish_reason) : Json()},
         }})},
        {"usage", legacy_usage_json(prompt_tokens, completion_tokens, cached_tokens)},
    };
    if (timings.has_value()) out["timings"] = timings_json(*timings);
    return out;
}

Json legacy_chunk_json(std::string_view id, int64_t created, std::string_view model_id,
                       std::string_view text, const std::optional<std::string>& finish_reason,
                       bool include_usage, const std::optional<GenerateStats>& timings,
                       const std::vector<TokenLogprob>* logprobs, const text::Tokenizer* tok,
                       std::size_t text_offset_base) {
    Json out{
        {"id", id},
        {"object", "text_completion"},
        {"created", created},
        {"model", model_id},
        {"choices",
         Json::array({Json{
             {"text", text},
             {"index", 0},
             {"logprobs", legacy_logprobs_json(logprobs, tok, text_offset_base)},
             {"finish_reason", finish_reason.has_value() ? Json(*finish_reason) : Json()},
         }})},
    };
    if (include_usage) out["usage"] = nullptr;
    if (timings.has_value()) out["timings"] = timings_json(*timings);
    return out;
}

Json legacy_usage_chunk_json(std::string_view id, int64_t created, std::string_view model_id,
                             int prompt_tokens, int completion_tokens, int cached_tokens,
                             const std::optional<GenerateStats>& timings) {
    Json out{
        {"id", id},
        {"object", "text_completion"},
        {"created", created},
        {"model", model_id},
        {"choices", Json::array()},
        {"usage", legacy_usage_json(prompt_tokens, completion_tokens, cached_tokens)},
    };
    if (timings.has_value()) out["timings"] = timings_json(*timings);
    return out;
}

}  // namespace seppia::serve
