#pragma once

#include "seppia/engine.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace seppia::text {

enum class ResponseFormatKind : uint8_t {
    text,
    json_object,
    json_schema,
};

struct ResponseFormat {
    ResponseFormatKind kind = ResponseFormatKind::text;
    std::string schema_json;
    bool is_strict = false;

    bool is_constrained() const noexcept { return kind != ResponseFormatKind::text; }
};

enum class ToolChoiceKind : uint8_t {
    auto_mode,
    none,
    required,
    named,
};

struct ToolChoice {
    ToolChoiceKind kind = ToolChoiceKind::auto_mode;
    std::string function_name;

    bool is_constrained() const noexcept {
        return kind == ToolChoiceKind::required || kind == ToolChoiceKind::named;
    }
};

struct GrammarError : std::runtime_error {
    explicit GrammarError(const std::string& message) : std::runtime_error(message) {}
};

inline constexpr int k_min_thinking_loop_ngram_tokens = 8;
inline constexpr int k_max_thinking_loop_ngram_tokens = 128;
inline constexpr int k_default_thinking_loop_ngram_tokens = 32;
inline constexpr std::string_view k_default_thinking_close_note =
    "I have thought enough; I will act now.";
inline constexpr std::string_view k_default_thinking_loop_note =
    "I am repeating myself; let me stop thinking and give a direct answer now.";

struct ThinkingGuardOptions {
    int budget_tokens = 0;
    int loop_ngram_tokens = 0;
    int max_new_tokens = 0;
    std::string close_note{k_default_thinking_close_note};
    std::string loop_note{k_default_thinking_loop_note};
};

class GrammarEngine {
  public:
    explicit GrammarEngine(ChatFormat fmt);
    ~GrammarEngine();

    GrammarEngine(const GrammarEngine&) = delete;
    GrammarEngine& operator=(const GrammarEngine&) = delete;
    GrammarEngine(GrammarEngine&&) noexcept;
    GrammarEngine& operator=(GrammarEngine&&) noexcept;

    std::shared_ptr<TokenConstraint> create_constraint(const ResponseFormat& format,
                                                       std::span<const int32_t> prefill_ids);

    std::shared_ptr<TokenConstraint> create_tool_constraint(const ToolChoice& choice,
                                                            const nlohmann::ordered_json& tools,
                                                            bool parallel_tool_calls,
                                                            bool enable_thinking,
                                                            std::span<const int32_t> prefill_ids);

    std::shared_ptr<TokenConstraint> wrap_thinking_guard(const ThinkingGuardOptions& options,
                                                         std::span<const int32_t> prefill_ids,
                                                         std::shared_ptr<TokenConstraint> inner);

  private:
    struct Impl;
    void ensure_initialized();

    ChatFormat fmt_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::text
