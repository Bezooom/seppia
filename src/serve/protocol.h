#pragma once

#include "serve/openai.h"

#include "text/chat.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::serve {

enum class ApiProtocol {
    chat_completions,
    legacy_completions,
    anthropic_messages,
    openai_responses,
};

struct SseSink {
    virtual ~SseSink() = default;
    virtual void write(std::string_view payload) = 0;
};

class SseWriter {
  public:
    virtual ~SseWriter() = default;
    virtual void on_prefill_ready(int cached_tokens, int cache_created_tokens) {
        set_cache_usage(cached_tokens, cache_created_tokens);
    }
    virtual void write_delta(const text::Delta& delta, int output_tokens) = 0;
    virtual void set_cached_tokens(int cached_tokens) { set_cache_usage(cached_tokens, 0); }
    virtual void set_cache_usage(int cached_tokens, int cache_created_tokens) {
        (void)cached_tokens;
        (void)cache_created_tokens;
    }
    virtual void push_logprobs(const std::vector<TokenLogprob>& rows) { (void)rows; }
    virtual void finish(const std::optional<std::string>& finish_reason,
                        const std::optional<std::string>& stop_sequence, int output_tokens,
                        int cached_tokens = 0, int reasoning_tokens = 0,
                        const std::optional<GenerateStats>& timings = std::nullopt,
                        int cache_created_tokens = 0) = 0;
    virtual void fail(std::string_view message, int output_tokens) = 0;
};

const std::string* str_at(const Json& obj, const char* key);
std::string flatten_text_blocks(const Json& content, const char* param);
Json make_function_tool(const Json& t, const char* schema_key, const char* param);
Json make_named_tool_choice(std::string_view name);
void flush_pending_assistant(Json& pending_calls, Json& out_messages);

std::string sse_frame(std::string_view payload);
std::string sse_event_frame(std::string_view event, const Json& payload);

Json anthropic_to_chat_body(const Json& body, bool require_max_tokens = true,
                            CacheBreakpointPlan* cache_plan_out = nullptr);
Json responses_to_chat_body(const Json& body);

std::string anthropic_stop_reason(const std::optional<std::string>& finish_reason,
                                  bool has_stop_sequence = false);
Json anthropic_message_json(std::string_view id, std::string_view model_id,
                            const text::Completion& result, int input_tokens,
                            int output_tokens, int cached_tokens = 0,
                            int cache_created_tokens = 0);
Json anthropic_error_body(int status, std::string_view message);

Json responses_object_json(std::string_view id, int64_t created, std::string_view model_id,
                           const text::Completion& result, int input_tokens,
                           int output_tokens, std::string_view status = "completed",
                           int cached_tokens = 0);

std::string normalize_default_effort(std::string_view raw);

Json protocol_error_body(ApiProtocol protocol, int status, std::string_view message,
                         const std::optional<std::string>& param = std::nullopt);
Json protocol_completion_json(ApiProtocol protocol, std::string_view id, int64_t created,
                              std::string_view model_id, const text::Completion& result,
                              int input_tokens, int output_tokens, int cached_tokens = 0,
                              const std::optional<GenerateStats>& timings = std::nullopt,
                              const std::vector<TokenLogprob>* logprobs = nullptr,
                              const text::Tokenizer* tok = nullptr,
                              int cache_created_tokens = 0,
                              std::string_view echo_prefix = {}, std::string_view suffix = {});

std::unique_ptr<SseWriter> make_anthropic_sse_writer(SseSink& sink, std::string_view job_id,
                                                     std::string_view model_id, int input_tokens);
std::unique_ptr<SseWriter> make_responses_sse_writer(SseSink& sink, std::string_view job_id,
                                                     int64_t created, std::string_view model_id,
                                                     int input_tokens);
std::unique_ptr<SseWriter> make_sse_writer(ApiProtocol protocol, SseSink& sink,
                                           std::string_view job_id, int64_t created,
                                           std::string_view model_id, int input_tokens,
                                           bool include_usage,
                                           const text::Tokenizer* tok = nullptr,
                                           std::string_view echo_prefix = {},
                                           std::string_view suffix = {});

}  // namespace seppia::serve
