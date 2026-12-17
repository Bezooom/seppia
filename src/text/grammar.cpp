#include "text/grammar.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"

#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::text {
namespace {

constexpr int64_t k_grammar_cache_max_bytes = int64_t{256} << 20;
constexpr int k_compiler_shards = 4;
constexpr int k_grammar_compiler_threads = 2;
constexpr const char* k_json_object_schema = R"({"type":"object"})";
constexpr const char* k_leading_ws_regex = R"([ \n\r\t]{0,4})";
constexpr int k_thinking_loop_window_tokens = 2048;

uint64_t hash_ngram(const int32_t* tokens, int count) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < count; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 0x9e3779b97f4a7c15ull;
        h *= 0x100000001b3ull;
    }
    return h;
}

bool contains_token(std::span<const int32_t> ids, int32_t target) noexcept {
    return std::find(ids.begin(), ids.end(), target) != ids.end();
}

void set_allowed_tokens(uint32_t* dst_words, int word_count, std::span<const int32_t> allowed) {
    std::memset(dst_words, 0, static_cast<std::size_t>(word_count) * sizeof(uint32_t));
    for (const int32_t id : allowed) {
        if (id >= 0 && (id >> 5) < word_count) {
            dst_words[id >> 5] |= (uint32_t{1} << (id & 31));
        }
    }
}

std::string escape_ebnf_literal(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (const char ch : s) {
        if (ch == '\\' || ch == '"') out.push_back('\\');
        out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

struct ToolEntry {
    std::string name;
    nlohmann::ordered_json parameters;
};

std::vector<ToolEntry> select_allowed_tools(const ToolChoice& choice,
                                            const nlohmann::ordered_json& tools) {
    std::vector<ToolEntry> out;
    if (!tools.is_array()) return out;
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        const auto fn = t.find("function");
        const nlohmann::ordered_json* obj =
            (fn != t.end() && fn->is_object()) ? &*fn : &t;
        const auto name_it = obj->find("name");
        if (name_it == obj->end() || !name_it->is_string()) continue;
        const std::string& name = name_it->get_ref<const std::string&>();
        if (name.empty()) continue;
        if (choice.kind == ToolChoiceKind::named && name != choice.function_name) continue;
        nlohmann::ordered_json params = nlohmann::ordered_json::object();
        if (const auto pit = obj->find("parameters"); pit != obj->end() && pit->is_object()) {
            params = *pit;
        }
        out.push_back(ToolEntry{name, std::move(params)});
    }
    return out;
}

std::string escape_ebnf_char_class(char ch) {
    if (ch == '\\' || ch == ']' || ch == '^' || ch == '-') return std::string{'\\', ch};
    if (ch == '\n') return "\\n";
    if (ch == '\r') return "\\r";
    if (ch == '\t') return "\\t";
    return std::string{ch};
}

std::string build_not_containing_rule(std::string_view stop) {
    if (stop.empty()) return "[^\\x00]*";
    const std::size_t depth = std::min<std::size_t>(stop.size(), 4);
    std::string out = "(";
    for (std::size_t i = 0; i < depth; ++i) {
        if (i > 0) out += " | ";
        if (i > 0) out += escape_ebnf_literal(stop.substr(0, i)) + " ";
        out += "[^" + escape_ebnf_char_class(stop[i]) + "]";
    }
    out += ")*";
    return out;
}

std::string build_tag_tool_ebnf(const std::vector<ToolEntry>& tools,
                                const ChatFormat::GrammarSpec& spec, bool wrap_tags) {
    const TagToolSpec& ts = spec.tag_tools;
    if (!ts.active()) {
        throw GrammarError("inline tag tool_choice requires active TagToolSpec on ChatDialect");
    }
    std::string ebnf;
    if (wrap_tags) {
        ebnf += "root ::= ws " + escape_ebnf_literal(spec.tool_open) + " ws " +
                escape_ebnf_literal(ts.invoke_open) + " fn_name " +
                escape_ebnf_literal(ts.invoke_name_close) + " \"\\n\" param* " +
                escape_ebnf_literal(ts.invoke_close) + " ws " +
                escape_ebnf_literal(spec.tool_close) + "\n";
    } else {
        ebnf += "root ::= ws " + escape_ebnf_literal(ts.invoke_open) + " fn_name " +
                escape_ebnf_literal(ts.invoke_name_close) + " \"\\n\" param* " +
                escape_ebnf_literal(ts.invoke_close) + " ws\n";
    }
    ebnf += "fn_name ::= ";
    for (std::size_t i = 0; i < tools.size(); ++i) {
        if (i > 0) ebnf += " | ";
        ebnf += escape_ebnf_literal(tools[i].name);
    }
    ebnf += "\n";
    const bool has_typed_attrs =
        !ts.param_string_true_attr.empty() || !ts.param_string_false_attr.empty();
    if (has_typed_attrs) {
        ebnf += "param ::= " + escape_ebnf_literal(ts.param_open) + " param_name param_attr " +
                escape_ebnf_literal(ts.param_name_close) + " \"\\n\" param_val \"\\n\" " +
                escape_ebnf_literal(ts.param_close) + " \"\\n\"\n";
        ebnf += "param_attr ::= \"\"";
        if (!ts.param_string_true_attr.empty()) {
            ebnf += " | " + escape_ebnf_literal(ts.param_string_true_attr);
        }
        if (!ts.param_string_false_attr.empty()) {
            ebnf += " | " + escape_ebnf_literal(ts.param_string_false_attr);
        }
        ebnf += "\n";
    } else {
        ebnf += "param ::= " + escape_ebnf_literal(ts.param_open) + " param_name " +
                escape_ebnf_literal(ts.param_name_close) + " \"\\n\" param_val \"\\n\" " +
                escape_ebnf_literal(ts.param_close) + " \"\\n\"\n";
    }
    ebnf += "param_name ::= [A-Za-z0-9_.-]+\n";
    ebnf += "param_val ::= " + build_not_containing_rule(ts.param_close) + "\n";
    ebnf += "ws ::= [ \\n\\r\\t]{0,4}\n";
    return ebnf;
}

std::string build_json_tool_schema(const ToolEntry& tool) {
    nlohmann::ordered_json args_schema = tool.parameters;
    if (!args_schema.is_object() || args_schema.empty()) {
        args_schema = nlohmann::ordered_json{{"type", "object"}};
    } else if (!args_schema.contains("type")) {
        args_schema["type"] = "object";
    }
    nlohmann::ordered_json schema{
        {"type", "object"},
        {"properties",
         {{"name", {{"const", tool.name}}},
          {"args", std::move(args_schema)}}},
        {"required", nlohmann::ordered_json::array({"name", "args"})},
        {"additionalProperties", false},
    };
    return schema.dump();
}

struct ConstraintConfig {
    int vocab_size = 0;
    std::optional<int32_t> trigger_token;
    bool start_active = true;
    std::vector<int32_t> prefix_tokens;
    std::optional<int32_t> soft_stop_token;
    std::vector<int32_t> hard_stop_ids;
    std::optional<std::vector<int>> override_stop_tokens;
    bool force_hard_stop_after_soft = true;
    bool allow_trailing_after_done = false;
    bool allow_think_turn = false;
    int32_t turn_open_token = -1;
    int32_t think_open_token = -1;
    int32_t tool_channel_token = -1;
};

class GrammarConstraint final : public TokenConstraint {
  public:
    GrammarConstraint(const xgrammar::CompiledGrammar& compiled, ConstraintConfig cfg)
        : matcher_(compiled, cfg.override_stop_tokens),
          vocab_size_(cfg.vocab_size),
          bitmask_words_(xgrammar::GetBitmaskSize(cfg.vocab_size)),
          trigger_token_(cfg.trigger_token),
          prefix_tokens_(std::move(cfg.prefix_tokens)),
          soft_stop_token_(cfg.soft_stop_token),
          hard_stop_ids_(std::move(cfg.hard_stop_ids)),
          force_hard_stop_after_soft_(cfg.force_hard_stop_after_soft),
          allow_trailing_after_done_(cfg.allow_trailing_after_done),
          turn_open_token_(cfg.turn_open_token),
          think_open_token_(cfg.think_open_token),
          tool_channel_token_(cfg.tool_channel_token) {
        if (cfg.allow_think_turn) {
            phase_ = Phase::choose_turn_open;
        } else if (!cfg.start_active) {
            phase_ = Phase::dormant;
        } else if (!prefix_tokens_.empty()) {
            phase_ = Phase::forcing_prefix;
        } else {
            phase_ = Phase::active;
        }
    }

    bool is_active() const noexcept override {
        return phase_ == Phase::choose_turn_open || phase_ == Phase::choose_turn_channel ||
               phase_ == Phase::forcing_prefix || phase_ == Phase::active ||
               phase_ == Phase::forcing_stop;
    }

    bool may_activate_mid_round() const noexcept override {
        return phase_ == Phase::dormant;
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        SEPPIA_CHECK(dst_words != nullptr && word_count >= bitmask_words_,
                     "grammar: bitmask buffer too small");
        if (phase_ == Phase::dormant || phase_ == Phase::done) return false;
        if (phase_ == Phase::choose_turn_open) {
            const int32_t allowed[1] = {turn_open_token_};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::choose_turn_channel) {
            const int32_t allowed[2] = {think_open_token_, tool_channel_token_};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::forcing_prefix) {
            const int32_t allowed[1] = {prefix_tokens_[prefix_pos_]};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (phase_ == Phase::forcing_stop) {
            set_allowed_tokens(dst_words, word_count, hard_stop_ids_);
            return true;
        }
        if (matcher_.IsTerminated()) return false;

        int64_t shape[1] = {static_cast<int64_t>(bitmask_words_)};
        DLTensor tensor{};
        tensor.data = dst_words;
        tensor.device = DLDevice{kDLCPU, 0};
        tensor.ndim = 1;
        tensor.dtype = xgrammar::GetBitmaskDLType();
        tensor.shape = shape;

        const bool has_mask = matcher_.FillNextTokenBitmask(&tensor);
        if (word_count > bitmask_words_) {
            if (!has_mask) {
                std::memset(dst_words, 0xFF,
                            static_cast<std::size_t>(bitmask_words_) * sizeof(uint32_t));
                const int rem = vocab_size_ & 31;
                if (rem != 0) dst_words[bitmask_words_ - 1] = (uint32_t{1} << rem) - 1u;
            }
            std::memset(dst_words + bitmask_words_, 0,
                        static_cast<std::size_t>(word_count - bitmask_words_) * sizeof(uint32_t));
            return true;
        }
        return has_mask;
    }

    bool try_accept(int32_t token) override {
        if (phase_ == Phase::choose_turn_open) {
            if (token != turn_open_token_) return false;
            history_.push_back(Step{phase_, prefix_pos_, false});
            phase_ = Phase::choose_turn_channel;
            return true;
        }
        if (phase_ == Phase::choose_turn_channel) {
            if (token == tool_channel_token_) {
                history_.push_back(Step{phase_, prefix_pos_, false});
                phase_ = Phase::active;
                return true;
            }
            if (token == think_open_token_) {
                history_.push_back(Step{phase_, prefix_pos_, false});
                phase_ = Phase::dormant;
                return true;
            }
            return false;
        }
        if (phase_ == Phase::dormant) {
            history_.push_back(Step{phase_, prefix_pos_, false});
            if (trigger_token_.has_value() && token == *trigger_token_) {
                prefix_pos_ = 0;
                phase_ = prefix_tokens_.empty() ? Phase::active : Phase::forcing_prefix;
            }
            return true;
        }
        if (phase_ == Phase::forcing_prefix) {
            if (token != prefix_tokens_[prefix_pos_]) return false;
            history_.push_back(Step{phase_, prefix_pos_, false});
            ++prefix_pos_;
            if (prefix_pos_ >= prefix_tokens_.size()) phase_ = Phase::active;
            return true;
        }
        if (phase_ == Phase::active) {
            if (matcher_.IsTerminated() || !matcher_.AcceptToken(token)) return false;
            history_.push_back(Step{phase_, prefix_pos_, true});
            if (matcher_.IsTerminated()) {
                if (force_hard_stop_after_soft_ && soft_stop_token_.has_value() &&
                    token == *soft_stop_token_ && !hard_stop_ids_.empty()) {
                    phase_ = Phase::forcing_stop;
                } else {
                    phase_ = Phase::done;
                }
            }
            return true;
        }
        if (phase_ == Phase::forcing_stop) {
            if (!contains_token(hard_stop_ids_, token)) return false;
            history_.push_back(Step{phase_, prefix_pos_, false});
            phase_ = Phase::done;
            return true;
        }
        if (!allow_trailing_after_done_) return false;
        history_.push_back(Step{Phase::done, prefix_pos_, false});
        return true;
    }

    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_CHECK(ok, "grammar: accepted token violates active constraint");
    }

    int checkpoint() const override { return static_cast<int>(history_.size()); }

    void rollback_to(int mark) override {
        const int cur = static_cast<int>(history_.size());
        SEPPIA_CHECK(mark >= 0 && mark <= cur, "grammar: rollback mark out of range");
        if (mark == cur) return;
        int matcher_steps = 0;
        for (int i = mark; i < cur; ++i) {
            if (history_[static_cast<std::size_t>(i)].matcher_advanced) ++matcher_steps;
        }
        phase_ = history_[static_cast<std::size_t>(mark)].prev_phase;
        prefix_pos_ = history_[static_cast<std::size_t>(mark)].prev_prefix_pos;
        history_.resize(static_cast<std::size_t>(mark));
        if (matcher_steps > 0) matcher_.Rollback(matcher_steps);
    }

  private:
    enum class Phase : uint8_t {
        choose_turn_open,
        choose_turn_channel,
        dormant,
        forcing_prefix,
        active,
        forcing_stop,
        done,
    };

    struct Step {
        Phase prev_phase = Phase::dormant;
        std::size_t prev_prefix_pos = 0;
        bool matcher_advanced = false;
    };

    xgrammar::GrammarMatcher matcher_;
    int vocab_size_ = 0;
    int bitmask_words_ = 0;
    std::optional<int32_t> trigger_token_;
    std::vector<int32_t> prefix_tokens_;
    std::size_t prefix_pos_ = 0;
    std::optional<int32_t> soft_stop_token_;
    std::vector<int32_t> hard_stop_ids_;
    bool force_hard_stop_after_soft_ = true;
    bool allow_trailing_after_done_ = false;
    int32_t turn_open_token_ = -1;
    int32_t think_open_token_ = -1;
    int32_t tool_channel_token_ = -1;
    Phase phase_ = Phase::dormant;
    std::vector<Step> history_;
};

class ThinkingBudgetConstraint final : public TokenConstraint {
  public:
    ThinkingBudgetConstraint(int budget_tokens, int loop_ngram_tokens, int max_new_tokens,
                             int32_t think_open_token, int32_t think_close_token,
                             std::vector<int32_t> budget_force_sequence,
                             std::vector<int32_t> loop_force_sequence, bool start_in_thinking,
                             std::shared_ptr<TokenConstraint> inner)
        : budget_tokens_(budget_tokens),
          loop_ngram_tokens_(loop_ngram_tokens),
          max_new_tokens_(max_new_tokens),
          think_open_token_(think_open_token),
          think_close_token_(think_close_token),
          budget_force_sequence_(std::move(budget_force_sequence)),
          loop_force_sequence_(std::move(loop_force_sequence)),
          inner_(std::move(inner)),
          phase_(start_in_thinking ? Phase::thinking : Phase::waiting_open) {
        SEPPIA_CHECK(!budget_force_sequence_.empty() &&
                         budget_force_sequence_.back() == think_close_token_ &&
                         !loop_force_sequence_.empty() &&
                         loop_force_sequence_.back() == think_close_token_,
                     "thinking_guard: invalid force sequence");
    }

    bool is_active() const noexcept override {
        if (phase_ == Phase::forcing_close) return true;
        return inner_ != nullptr && inner_->is_active();
    }

    bool may_activate_within(int tokens) const noexcept override {
        const int margin = std::max(1, tokens);
        if (phase_ == Phase::thinking) {
            if (budget_tokens_ > 0 && (budget_tokens_ - think_tokens_) <= margin) return true;
        } else if (phase_ == Phase::waiting_open) {
            if (budget_tokens_ > 0 && budget_tokens_ <= margin) return true;
        }
        return inner_ != nullptr && inner_->may_activate_within(margin);
    }

    bool may_activate_mid_round() const noexcept override { return may_activate_within(64); }

    int remaining_before_forced_close() const noexcept override {
        int rem = -1;
        if (phase_ == Phase::thinking && budget_tokens_ > 0) {
            rem = std::max(0, budget_tokens_ - think_tokens_);
        } else if (phase_ == Phase::waiting_open && budget_tokens_ > 0) {
            rem = budget_tokens_ + 1;
        }
        if (inner_ != nullptr) {
            const int inner_rem = inner_->remaining_before_forced_close();
            if (inner_rem >= 0) {
                rem = (rem >= 0) ? std::min(rem, inner_rem) : inner_rem;
            }
        }
        return rem;
    }

    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        if (phase_ == Phase::forcing_close) {
            const std::vector<int32_t>& seq = active_force_sequence();
            if (force_pos_ < seq.size()) {
                return std::span<const int32_t>(seq.data() + force_pos_, seq.size() - force_pos_);
            }
        }
        return inner_ != nullptr ? inner_->pending_forced_tokens() : std::span<const int32_t>{};
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        SEPPIA_CHECK(dst_words != nullptr && word_count > 0,
                     "thinking_guard: invalid bitmask buffer");
        if (phase_ == Phase::forcing_close) {
            const int32_t allowed[1] = {active_force_sequence()[force_pos_]};
            set_allowed_tokens(dst_words, word_count, allowed);
            return true;
        }
        if (inner_ != nullptr && inner_->is_active()) {
            return inner_->fill_bitmask(dst_words, word_count);
        }
        return false;
    }

    bool try_accept(int32_t token) override {
        const int inner_mark = inner_ != nullptr ? inner_->checkpoint() : 0;
        if (phase_ == Phase::forcing_close) {
            const std::vector<int32_t>& seq = active_force_sequence();
            if (token != seq[force_pos_]) return false;
            if (inner_ != nullptr && !inner_->try_accept(token)) return false;
            history_.push_back(Step{phase_, think_tokens_, force_pos_, inner_mark, is_loop_cut_});
            ++force_pos_;
            if (force_pos_ >= seq.size()) phase_ = Phase::done;
            return true;
        }
        if (inner_ != nullptr && !inner_->try_accept(token)) return false;
        history_.push_back(Step{phase_, think_tokens_, force_pos_, inner_mark, is_loop_cut_});
        if (phase_ == Phase::waiting_open) {
            if (token == think_open_token_) {
                phase_ = Phase::thinking;
                think_tokens_ = 0;
            }
        } else if (phase_ == Phase::thinking) {
            if (token == think_close_token_) {
                phase_ = Phase::done;
            } else {
                ++think_tokens_;
                const bool hit_budget = budget_tokens_ > 0 && think_tokens_ >= budget_tokens_;
                const bool hit_loop = loop_ngram_tokens_ > 0 && record_and_detect_loop(token);
                if (hit_loop) is_loop_cut_ = true;
                if (hit_budget || hit_loop) {
                    phase_ = Phase::forcing_close;
                    const std::vector<int32_t>& seq = active_force_sequence();
                    const int remaining_tokens =
                        max_new_tokens_ - static_cast<int>(history_.size());
                    const bool fits_note =
                        max_new_tokens_ <= 0 ||
                        remaining_tokens >= static_cast<int>(seq.size());
                    force_pos_ = fits_note ? 0 : seq.size() - 1;
                }
            }
        }
        return true;
    }

    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_CHECK(ok, "thinking_guard: accepted token violates active constraint");
    }

    int checkpoint() const override { return static_cast<int>(history_.size()); }

    void rollback_to(int mark) override {
        const int cur = static_cast<int>(history_.size());
        SEPPIA_CHECK(mark >= 0 && mark <= cur, "thinking_guard: rollback mark out of range");
        if (loop_ngram_tokens_ > 0) {
            SEPPIA_CHECK(ngram_hashes_.size() == think_tokens_buf_.size(),
                         "thinking_guard: hash buffer size mismatch");
        }
        if (mark == cur) return;
        const Step& s = history_[static_cast<std::size_t>(mark)];
        phase_ = s.prev_phase;
        think_tokens_ = s.prev_think_tokens;
        force_pos_ = s.prev_force_pos;
        is_loop_cut_ = s.prev_is_loop_cut;
        if (loop_ngram_tokens_ > 0) {
            const std::size_t target_size = static_cast<std::size_t>(think_tokens_);
            SEPPIA_CHECK(target_size <= think_tokens_buf_.size(),
                         "thinking_guard: rollback buffer size out of range");
            think_tokens_buf_.resize(target_size);
            ngram_hashes_.resize(target_size);
        }
        if (inner_ != nullptr) inner_->rollback_to(s.inner_mark);
        history_.resize(static_cast<std::size_t>(mark));
    }

    void commit() override {
        if (is_loop_cut_ && !is_loop_cut_noted_) {
            is_loop_cut_noted_ = true;
            perf::state().note("thinking_loop_cut", "repeated thinking n-gram forced close");
        }
        if (inner_ != nullptr) inner_->commit();
    }

  private:
    enum class Phase : uint8_t {
        waiting_open,
        thinking,
        forcing_close,
        done,
    };

    struct Step {
        Phase prev_phase = Phase::waiting_open;
        int prev_think_tokens = 0;
        std::size_t prev_force_pos = 0;
        int inner_mark = 0;
        bool prev_is_loop_cut = false;
    };

    bool record_and_detect_loop(int32_t token) {
        think_tokens_buf_.push_back(token);
        const int n = loop_ngram_tokens_;
        const int total = static_cast<int>(think_tokens_buf_.size());
        if (total < n) {
            ngram_hashes_.push_back(uint64_t{0});
            return false;
        }
        const int cur_start = total - n;
        const uint64_t cur_hash = hash_ngram(think_tokens_buf_.data() + cur_start, n);
        ngram_hashes_.push_back(cur_hash);
        const int min_start = std::max(0, cur_start - k_thinking_loop_window_tokens);
        int prior_matches = 0;
        for (int p = min_start; p < cur_start; ++p) {
            if (ngram_hashes_[static_cast<std::size_t>(p + n - 1)] != cur_hash) continue;
            if (std::equal(think_tokens_buf_.begin() + cur_start,
                           think_tokens_buf_.begin() + total,
                           think_tokens_buf_.begin() + p)) {
                if (cur_start - p <= n) return true;
                if (++prior_matches >= 2) return true;
            }
        }
        return false;
    }

    const std::vector<int32_t>& active_force_sequence() const noexcept {
        return is_loop_cut_ ? loop_force_sequence_ : budget_force_sequence_;
    }

    int budget_tokens_ = 0;
    int loop_ngram_tokens_ = 0;
    int max_new_tokens_ = 0;
    int32_t think_open_token_ = -1;
    int32_t think_close_token_ = -1;
    std::vector<int32_t> budget_force_sequence_;
    std::vector<int32_t> loop_force_sequence_;
    std::shared_ptr<TokenConstraint> inner_;
    Phase phase_ = Phase::waiting_open;
    int think_tokens_ = 0;
    std::size_t force_pos_ = 0;
    bool is_loop_cut_ = false;
    bool is_loop_cut_noted_ = false;
    std::vector<int32_t> think_tokens_buf_;
    std::vector<uint64_t> ngram_hashes_;
    std::vector<Step> history_;
};

}  // namespace

struct GrammarEngine::Impl {
    struct CompilerShard {
        std::mutex mu;
        std::optional<xgrammar::GrammarCompiler> compiler;
    };

    std::once_flag init_once;
    int vocab_size = 0;
    ChatFormat::GrammarSpec spec{};
    std::optional<xgrammar::TokenizerInfo> tokenizer_info;
    std::optional<xgrammar::Grammar> leading_ws;
    std::array<CompilerShard, k_compiler_shards> shards;
};

GrammarEngine::GrammarEngine(ChatFormat fmt)
    : fmt_(std::move(fmt)), impl_(std::make_unique<Impl>()) {}

GrammarEngine::~GrammarEngine() = default;
GrammarEngine::GrammarEngine(GrammarEngine&&) noexcept = default;
GrammarEngine& GrammarEngine::operator=(GrammarEngine&&) noexcept = default;

void GrammarEngine::ensure_initialized() {
    std::call_once(impl_->init_once, [this] {
        const Tokenizer& tok = fmt_.tokenizer();
        const int vocab_size = static_cast<int>(tok.vocab_size());
        SEPPIA_CHECK(vocab_size > 0, "grammar: empty tokenizer vocabulary");

        ChatFormat::GrammarSpec spec = fmt_.grammar_spec();
        std::vector<int32_t> xgrammar_stops = spec.hard_stop_ids;
        if (spec.soft_stop_token.has_value() &&
            !contains_token(xgrammar_stops, *spec.soft_stop_token)) {
            xgrammar_stops.push_back(*spec.soft_stop_token);
        }
        if (spec.tool_close_token.has_value() &&
            !contains_token(xgrammar_stops, *spec.tool_close_token)) {
            xgrammar_stops.push_back(*spec.tool_close_token);
        }
        std::sort(xgrammar_stops.begin(), xgrammar_stops.end());

        std::vector<std::string> encoded_vocab;
        encoded_vocab.reserve(static_cast<std::size_t>(vocab_size));
        for (int32_t id = 0; id < vocab_size; ++id) {
            if ((tok.is_special(id) || tok.is_added(id)) && !contains_token(xgrammar_stops, id)) {
                encoded_vocab.emplace_back();
            } else {
                const std::string_view bytes = tok.token_bytes_view(id);
                encoded_vocab.emplace_back(bytes.data(), bytes.size());
            }
        }

        xgrammar::TokenizerInfo local_tok(encoded_vocab, xgrammar::VocabType::RAW, vocab_size,
                                          xgrammar_stops, false);
        xgrammar::Grammar local_ws = xgrammar::Grammar::FromRegex(k_leading_ws_regex);
        constexpr int64_t k_shard_cache_bytes = k_grammar_cache_max_bytes / k_compiler_shards;
        std::array<std::optional<xgrammar::GrammarCompiler>, k_compiler_shards> local_compilers;
        for (int s = 0; s < k_compiler_shards; ++s) {
            local_compilers[static_cast<std::size_t>(s)].emplace(
                local_tok, k_grammar_compiler_threads, true, k_shard_cache_bytes, true);
        }

        impl_->vocab_size = vocab_size;
        impl_->spec = std::move(spec);
        impl_->tokenizer_info.emplace(std::move(local_tok));
        impl_->leading_ws.emplace(std::move(local_ws));
        for (int s = 0; s < k_compiler_shards; ++s) {
            impl_->shards[static_cast<std::size_t>(s)].compiler =
                std::move(local_compilers[static_cast<std::size_t>(s)]);
        }
    });
}

std::shared_ptr<TokenConstraint> GrammarEngine::create_constraint(
    const ResponseFormat& format, std::span<const int32_t> prefill_ids) {
    if (!format.is_constrained()) return nullptr;
    ensure_initialized();

    const int vocab_size = impl_->vocab_size;
    const ChatFormat::GrammarSpec& spec = impl_->spec;
    const std::string schema_str =
        format.kind == ResponseFormatKind::json_object ? std::string(k_json_object_schema)
                                                       : format.schema_json;
    const bool strict =
        format.kind == ResponseFormatKind::json_object ? false : format.is_strict;
    const std::size_t shard_idx =
        static_cast<std::size_t>(math::fnv1a64(schema_str.data(), schema_str.size()) %
                                 static_cast<uint64_t>(k_compiler_shards));

    xgrammar::CompiledGrammar compiled{xgrammar::NullObj{}};
    try {
        xgrammar::Grammar schema_grammar = xgrammar::Grammar::FromJSONSchema(
            schema_str, true, std::nullopt, std::nullopt, strict);
        xgrammar::Grammar full = xgrammar::Grammar::Concat({*impl_->leading_ws, schema_grammar});
        auto& shard = impl_->shards[shard_idx];
        std::lock_guard<std::mutex> lock(shard.mu);
        compiled = shard.compiler->CompileGrammar(full);
    } catch (const std::exception& e) {
        throw GrammarError(std::string("invalid response_format json_schema: ") + e.what());
    }

    std::vector<int> stops;
    for (const int32_t id : spec.hard_stop_ids) stops.push_back(id);
    if (spec.soft_stop_token.has_value() && !contains_token(spec.hard_stop_ids, *spec.soft_stop_token)) {
        stops.push_back(*spec.soft_stop_token);
    }

    ConstraintConfig cfg{};
    cfg.vocab_size = vocab_size;
    cfg.trigger_token = spec.trigger_token;
    cfg.start_active =
        !spec.trigger_token.has_value() || contains_token(prefill_ids, *spec.trigger_token);
    cfg.soft_stop_token = spec.soft_stop_token;
    cfg.hard_stop_ids = spec.hard_stop_ids;
    cfg.override_stop_tokens = std::move(stops);
    cfg.force_hard_stop_after_soft = true;
    return std::make_shared<GrammarConstraint>(compiled, std::move(cfg));
}

std::shared_ptr<TokenConstraint> GrammarEngine::create_tool_constraint(
    const ToolChoice& choice, const nlohmann::ordered_json& tools, bool parallel_tool_calls,
    bool enable_thinking, std::span<const int32_t> prefill_ids) {
    if (!choice.is_constrained()) return nullptr;

    const std::vector<ToolEntry> allowed = select_allowed_tools(choice, tools);
    if (allowed.empty()) {
        throw GrammarError("tool_choice requires at least one matching function in tools");
    }

    ensure_initialized();
    const int vocab_size = impl_->vocab_size;
    const ChatFormat::GrammarSpec& spec = impl_->spec;

    xgrammar::CompiledGrammar compiled{xgrammar::NullObj{}};
    try {
        if (spec.is_inline_tags) {
            const bool has_special_tags =
                spec.tool_open_token.has_value() && spec.tool_close_token.has_value();
            const std::string ebnf = build_tag_tool_ebnf(allowed, spec, !has_special_tags);
            const std::size_t shard_idx =
                static_cast<std::size_t>(math::fnv1a64(ebnf.data(), ebnf.size()) %
                                         static_cast<uint64_t>(k_compiler_shards));
            xgrammar::Grammar g = xgrammar::Grammar::FromEBNF(ebnf);
            auto& shard = impl_->shards[shard_idx];
            std::lock_guard<std::mutex> lock(shard.mu);
            compiled = shard.compiler->CompileGrammar(g);
        } else {
            if (!spec.turn_open_token.has_value() || !spec.tool_json_channel_token.has_value() ||
                !spec.soft_stop_token.has_value()) {
                throw GrammarError("tool_choice enforcement is not supported by this chat dialect");
            }
            uint64_t key_hash = 0;
            std::vector<xgrammar::Grammar> branches;
            branches.reserve(allowed.size());
            for (const ToolEntry& entry : allowed) {
                const std::string schema = build_json_tool_schema(entry);
                key_hash = math::hash_combine(key_hash, math::fnv1a64(schema.data(), schema.size()));
                branches.push_back(xgrammar::Grammar::FromJSONSchema(
                    schema, true, std::nullopt, std::nullopt, false));
            }
            xgrammar::Grammar combined =
                branches.size() == 1 ? std::move(branches[0])
                                     : xgrammar::Grammar::Union(branches);
            const std::size_t shard_idx =
                static_cast<std::size_t>(key_hash % static_cast<uint64_t>(k_compiler_shards));
            auto& shard = impl_->shards[shard_idx];
            std::lock_guard<std::mutex> lock(shard.mu);
            compiled = shard.compiler->CompileGrammar(combined);
        }
    } catch (const GrammarError&) {
        throw;
    } catch (const std::exception& e) {
        throw GrammarError(std::string("failed to compile tool_choice grammar: ") + e.what());
    }

    ConstraintConfig cfg{};
    cfg.vocab_size = vocab_size;
    cfg.hard_stop_ids = spec.hard_stop_ids;
    cfg.force_hard_stop_after_soft = !parallel_tool_calls;
    cfg.allow_trailing_after_done = parallel_tool_calls;

    if (spec.is_inline_tags) {
        cfg.trigger_token = spec.think_close_token;
        cfg.start_active = !spec.think_close_token.has_value() ||
                           contains_token(prefill_ids, *spec.think_close_token);
        if (spec.tool_open_token.has_value() && spec.tool_close_token.has_value()) {
            cfg.prefix_tokens = {*spec.tool_open_token};
            cfg.soft_stop_token = spec.tool_close_token;
            cfg.override_stop_tokens = std::vector<int>{*spec.tool_close_token};
        } else {
            cfg.override_stop_tokens =
                std::vector<int>(spec.hard_stop_ids.begin(), spec.hard_stop_ids.end());
        }
    } else {
        cfg.prefix_tokens = {*spec.turn_open_token, *spec.tool_json_channel_token};
        cfg.soft_stop_token = spec.soft_stop_token;
        cfg.override_stop_tokens = std::vector<int>{*spec.soft_stop_token};
        if (enable_thinking && spec.think_open_token.has_value() &&
            spec.think_close_token.has_value()) {
            cfg.allow_think_turn = true;
            cfg.turn_open_token = *spec.turn_open_token;
            cfg.think_open_token = *spec.think_open_token;
            cfg.tool_channel_token = *spec.tool_json_channel_token;
            cfg.trigger_token = spec.think_close_token;
        } else {
            cfg.start_active = true;
        }
    }

    return std::make_shared<GrammarConstraint>(compiled, std::move(cfg));
}

std::shared_ptr<TokenConstraint> GrammarEngine::wrap_thinking_guard(
    const ThinkingGuardOptions& options, std::span<const int32_t> prefill_ids,
    std::shared_ptr<TokenConstraint> inner) {
    const int budget_tokens = options.budget_tokens > 0 ? options.budget_tokens : 0;
    const int loop_ngram_tokens = options.loop_ngram_tokens > 0 ? options.loop_ngram_tokens : 0;
    SEPPIA_CHECK(loop_ngram_tokens == 0 ||
                     (loop_ngram_tokens >= k_min_thinking_loop_ngram_tokens &&
                      loop_ngram_tokens <= k_max_thinking_loop_ngram_tokens),
                 "thinking_guard: loop_ngram_tokens must be <= 0 or in [8, 128]");
    if (budget_tokens == 0 && loop_ngram_tokens == 0) return inner;

    const ChatFormat::GrammarSpec spec = fmt_.grammar_spec();
    if (!spec.think_open_token.has_value() || !spec.think_close_token.has_value()) return inner;
    if (spec.trigger_token.has_value() && contains_token(prefill_ids, *spec.trigger_token)) {
        return inner;
    }
    const int max_new_tokens = options.max_new_tokens > 0 ? options.max_new_tokens : 0;
    const bool start_in_thinking = contains_token(prefill_ids, *spec.think_open_token) &&
                                   !contains_token(prefill_ids, *spec.think_close_token);
    const auto build_force_sequence = [&](std::string_view note) {
        std::vector<int32_t> seq;
        if (!note.empty()) {
            std::vector<int32_t> note_ids =
                fmt_.tokenizer().encode("\n\n" + std::string(note), false);
            if (!contains_token(note_ids, *spec.think_close_token)) {
                seq = std::move(note_ids);
            }
        }
        seq.push_back(*spec.think_close_token);
        return seq;
    };
    std::vector<int32_t> budget_force_seq = build_force_sequence(options.close_note);
    std::vector<int32_t> loop_force_seq =
        options.loop_note == options.close_note ? budget_force_seq
                                                : build_force_sequence(options.loop_note);
    return std::make_shared<ThinkingBudgetConstraint>(
        budget_tokens, loop_ngram_tokens, max_new_tokens, *spec.think_open_token,
        *spec.think_close_token, std::move(budget_force_seq), std::move(loop_force_seq),
        start_in_thinking, std::move(inner));
}

}  // namespace seppia::text
