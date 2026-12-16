#include "engine/grammar_async.h"
#include "engine/loop.h"
#include "models/common/spec_helpers.h"
#include "qwen4_chat_fixture.h"
#include "test_support.h"
#include "text/grammar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace seppia;

bool is_bit_allowed(const uint32_t* words, int word_count, int32_t token_id) noexcept {
    if (words == nullptr || token_id < 0) return false;
    const int word_index = token_id >> 5;
    if (word_index >= word_count) return false;
    return (words[word_index] & (uint32_t{1} << (token_id & 31))) != 0u;
}

struct SequenceConstraint final : TokenConstraint {
    std::vector<int32_t> expected_tokens;
    int position = 0;
    int throw_on_fill_call = -1;
    int throw_on_try_accept_pos = -1;
    std::atomic<int> fill_calls{0};

    bool is_active() const noexcept override {
        return position < static_cast<int>(expected_tokens.size());
    }

    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        const int call_index = fill_calls.fetch_add(1, std::memory_order_relaxed);
        if (throw_on_fill_call >= 0 && call_index == throw_on_fill_call) {
            throw std::runtime_error("injected grammar bitmask failure");
        }
        if (!is_active()) return false;
        std::fill_n(dst_words, word_count, 0u);
        const int32_t allowed = expected_tokens[static_cast<std::size_t>(position)];
        if (allowed >= 0 && (allowed >> 5) < word_count) {
            dst_words[allowed >> 5] |= (uint32_t{1} << (allowed & 31));
        }
        return true;
    }

    bool try_accept(int32_t token_id) override {
        if (throw_on_try_accept_pos >= 0 && position == throw_on_try_accept_pos) {
            throw std::runtime_error("injected try_accept failure");
        }
        if (!is_active()) return false;
        if (token_id != expected_tokens[static_cast<std::size_t>(position)]) return false;
        ++position;
        return true;
    }

    void accept(int32_t token_id) override {
        if (!try_accept(token_id)) throw std::runtime_error("unexpected token");
    }

    int checkpoint() const override { return position; }

    void rollback_to(int mark) override { position = mark; }
};

class ConstrainedSpecDrafter final : public draft::Drafter {
  public:
    ConstrainedSpecDrafter(std::unordered_map<int32_t, std::vector<int32_t>> scripts_by_tag,
                           int prompt_len_tokens, int max_draft_tokens, int32_t invalid_token_id)
        : scripts_(std::move(scripts_by_tag)),
          prompt_len_tokens_(prompt_len_tokens),
          max_draft_tokens_(max_draft_tokens),
          invalid_token_id_(invalid_token_id) {}

    draft::Kind kind() const noexcept override { return draft::Kind::hybrid; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return max_draft_tokens_; }
    std::size_t workspace_bytes() const noexcept override { return 0; }
    uint64_t fingerprint_hash() const noexcept override { return 0x44556677ULL; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {
        for (auto& slot : slots_) slot = {};
    }
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return false; }

    draft::SlotCaps slot_caps() const noexcept override {
        return draft::SlotCaps{static_cast<int>(slots_.size()), static_cast<int>(slots_.size())};
    }

    void init_slots(int neural_slots, int suffix_slots, Stream) override {
        const int total = std::max(neural_slots, suffix_slots);
        slots_.assign(static_cast<std::size_t>(std::max(1, total)), {});
    }

    void reset_slot(int32_t slot_id, Stream) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slots_.size()) {
            slots_[static_cast<std::size_t>(slot_id)] = {};
        }
    }

    void observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                      const uint16_t*, Stream) override {
        if (slot_id < 0 || static_cast<std::size_t>(slot_id) >= slots_.size()) return;
        SlotHist& hist = slots_[static_cast<std::size_t>(slot_id)];
        if (start_token_pos == 0 && !tokens.empty()) {
            hist.tag = tokens[0];
            hist.prompt_len = prompt_len_tokens_;
            hist.total_len = static_cast<int>(tokens.size());
        } else {
            hist.total_len = std::max(hist.total_len, start_token_pos + static_cast<int>(tokens.size()));
        }
    }

    void observe_slots(std::span<const draft::ObserveSlot> slots,
                       std::span<const int32_t>, const uint16_t*, int, Stream) override {
        for (const auto& entry : slots) {
            if (entry.slot_id < 0 || static_cast<std::size_t>(entry.slot_id) >= slots_.size()) {
                continue;
            }
            SlotHist& hist = slots_[static_cast<std::size_t>(entry.slot_id)];
            hist.total_len = std::max(hist.total_len, entry.start_pos + entry.accepted_tokens);
        }
    }

    draft::BatchProposeHandle propose_slots_begin(draft::Source source,
                                                  std::span<const draft::ProposeSlot> slots,
                                                  int, Stream) override {
        if (source != draft::Source::neural) return {};
        pending_slots_.assign(slots.begin(), slots.end());
        return draft::BatchProposeHandle{
            static_cast<int32_t>(slots.size()), static_cast<int32_t>(max_draft_tokens_), true};
    }

    void propose_slots_end(const draft::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override {
        if (!handle.pending || handle.slot_count != static_cast<int32_t>(pending_slots_.size())) {
            std::fill(out_counts.begin(), out_counts.end(), 0);
            return;
        }
        propose_slots(draft::Source::neural, pending_slots_, out_tokens, out_confs, out_counts,
                      slot_stride_tokens, stream);
    }

    void propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens, Stream) override {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const draft::ProposeSlot& ps = slots[i];
            if (ps.slot_id < 0 || static_cast<std::size_t>(ps.slot_id) >= slots_.size()) {
                out_counts[i] = 0;
                continue;
            }
            const SlotHist& hist = slots_[static_cast<std::size_t>(ps.slot_id)];
            const auto it = scripts_.find(hist.tag);
            if (it == scripts_.end()) {
                out_counts[i] = 0;
                continue;
            }
            const std::vector<int32_t>& script = it->second;
            const int generated = std::max(0, ps.token_pos + 1 - hist.prompt_len);
            const int remaining = static_cast<int>(script.size()) - generated;
            if (remaining <= 1) {
                out_counts[i] = 0;
                continue;
            }
            const int proposed = std::min({ps.max_draft_tokens, slot_stride_tokens, remaining - 1});
            const std::size_t dst_offset = i * static_cast<std::size_t>(slot_stride_tokens);
            for (int k = 0; k < proposed; ++k) {
                const bool inject_invalid_tail =
                    (source == draft::Source::suffix && k == proposed - 1 && proposed >= 3);
                out_tokens[dst_offset + static_cast<std::size_t>(k)] =
                    inject_invalid_tail ? invalid_token_id_
                                        : script[static_cast<std::size_t>(generated + k)];
                out_confs[dst_offset + static_cast<std::size_t>(k)] =
                    (source == draft::Source::neural) ? 0.94f : 0.90f;
            }
            out_counts[i] = proposed;
        }
    }

  private:
    struct SlotHist {
        int32_t tag = 0;
        int prompt_len = 0;
        int total_len = 0;
    };

    std::unordered_map<int32_t, std::vector<int32_t>> scripts_;
    int prompt_len_tokens_ = 20;
    int max_draft_tokens_ = 4;
    int32_t invalid_token_id_ = 0;
    std::vector<SlotHist> slots_;
    std::vector<draft::ProposeSlot> pending_slots_;
};

class ConstrainedBatchRuntime final : public models::ModelRuntime {
  public:
    ConstrainedBatchRuntime(models::BatchSpec spec, int vocab_size,
                            std::unordered_map<int32_t, std::vector<int32_t>> scripts_by_tag,
                            int prompt_len_tokens, int32_t invalid_token_id,
                            bool inject_unmasked_bonus_violation)
        : spec_(spec),
          scripts_(std::move(scripts_by_tag)),
          prompt_len_tokens_(prompt_len_tokens),
          invalid_token_id_(invalid_token_id),
          inject_unmasked_bonus_violation_(inject_unmasked_bonus_violation) {
        cfg_ = ModelConfig::inkling2_mini();
        cfg_.vocab_size = vocab_size;
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0x8899AABBULL; }
    std::string_view family_name() const noexcept override { return "constrained_batch_fake"; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return 4096; }
    kv::Format kv_format() const noexcept override { return kv::Format::fp8; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override { return m == 1 || m == 4; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter* d) override { drafter_ = d; }
    models::BatchSpec batch_spec() const noexcept override { return spec_; }

    void init_batch_pool(const models::PoolConfig& cfg) override {
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = cfg.reserved_kv_pages;
        spec_.mapped_kv_pages = cfg.initial_kv_pages;
        spec_.checkpoint_slots = cfg.checkpoint_slots;
        spec_.max_spec_verify_rows = cfg.max_spec_verify_rows;
        slot_state_.assign(static_cast<std::size_t>(cfg.max_slots + cfg.checkpoint_slots), {});
    }

    int grow_kv_pages(int target_pages) override {
        spec_.mapped_kv_pages =
            std::min(spec_.max_kv_pages, std::max(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }
    int shrink_kv_pages(int target_pages) override {
        spec_.mapped_kv_pages = std::max(0, std::min(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }

    void reset_state() override {
        for (auto& st : slot_state_) st = {};
    }
    void reset_slot(int32_t slot_id) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_state_.size()) {
            slot_state_[static_cast<std::size_t>(slot_id)] = {};
        }
    }
    void set_slot_pages(int32_t, std::span<const int32_t>) override {}
    void copy_slot(models::SlotRef dst, models::SlotRef src) override {
        const int dst_idx = dst.kind == models::SlotKind::active ? dst.id : spec_.max_slots + dst.id;
        const int src_idx = src.kind == models::SlotKind::active ? src.id : spec_.max_slots + src.id;
        slot_state_[static_cast<std::size_t>(dst_idx)] =
            slot_state_[static_cast<std::size_t>(src_idx)];
    }

    models::PrefillResult prefill(const models::PrefillRequest& req,
                                  draft::Drafter* drafter) override {
        if (req.slot_id >= 0 && static_cast<std::size_t>(req.slot_id) < slot_state_.size()) {
            SlotState& st = slot_state_[static_cast<std::size_t>(req.slot_id)];
            st.prompt_len = prompt_len_tokens_;
            if (req.start_pos == 0 && !req.tokens.empty()) {
                st.tag = req.tokens[0];
                if (!req.page_ids.empty()) page_tags_[req.page_ids[0]] = st.tag;
            } else if (st.tag == 0 && !req.page_ids.empty()) {
                const auto pit = page_tags_.find(req.page_ids[0]);
                if (pit != page_tags_.end()) st.tag = pit->second;
            }
            st.pos = req.start_pos + static_cast<int>(req.tokens.size());
            if (drafter != nullptr && !req.tokens.empty()) {
                drafter->observe_slot(req.slot_id, req.start_pos, req.tokens, nullptr, nullptr);
            }
        }
        return models::PrefillResult{
            .last_logits_dev = req.wants_logits ? &dummy_logit_ : nullptr,
            .processed_tokens = static_cast<int>(req.tokens.size()),
            .cancelled = false,
        };
    }

    models::SlotSampleResult sample_slot_logits(int32_t slot_id,
                                                const models::SlotSampling& sampling,
                                                const uint32_t* bitmask_host,
                                                int bitmask_stride_words) override {
        const SlotState& st = slot_state_[static_cast<std::size_t>(slot_id)];
        const int generated = std::max(0, st.pos - st.prompt_len);
        const int32_t desired = script_token(st.tag, generated);
        const int32_t chosen =
            pick_masked_token(desired, sampling.has_bitmask ? bitmask_host : nullptr,
                              bitmask_stride_words);
        return models::SlotSampleResult{chosen, models::SlotError::none, std::nullopt};
    }

    models::BatchResult step_batch(const models::BatchRequest& req) override {
        batch_steps.fetch_add(1, std::memory_order_relaxed);
        if (req.is_spec_verify()) {
            spec_verify_steps.fetch_add(1, std::memory_order_relaxed);
        }
        sampled_out_.assign(static_cast<std::size_t>(req.total_rows), 0);
        accepted_out_.assign(static_cast<std::size_t>(req.active_slots), 0);
        errors_out_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);

        const int word_count = kernels::head::bitmask_words(cfg_.vocab_size);
        for (int b = 0; b < req.active_slots; ++b) {
            const models::SlotInput& si = req.slots[static_cast<std::size_t>(b)];
            const models::SlotSampling& ss = req.sampling[static_cast<std::size_t>(b)];
            SlotState& st = slot_state_[static_cast<std::size_t>(si.slot_id)];
            const uint32_t* mask_row =
                (ss.has_bitmask && req.bitmasks_host != nullptr && req.bitmask_stride_words > 0)
                    ? (req.bitmasks_host +
                       static_cast<std::size_t>(b) *
                           static_cast<std::size_t>(req.bitmask_stride_words))
                    : nullptr;
            if (mask_row != nullptr) {
                masked_steps.fetch_add(1, std::memory_order_relaxed);
            }

            const int draft_base = si.offset_rows - b;
            const int row_count = 1 + si.draft_tokens;
            int emitted = 0;
            for (int r = 0; r < row_count; ++r) {
                const int generated = std::max(0, si.seq_tokens + 1 + r - st.prompt_len);
                const int32_t desired = script_token(st.tag, generated);
                int32_t sampled = desired;
                if (r == 0) {
                    sampled = pick_masked_token(desired, mask_row, word_count);
                } else if (inject_unmasked_bonus_violation_ && r == si.draft_tokens &&
                           si.draft_tokens >= 2 && (st.inject_counter % 3 == 0)) {
                    sampled = invalid_token_id_;
                    injected_bonus_violations.fetch_add(1, std::memory_order_relaxed);
                }
                sampled_out_[static_cast<std::size_t>(si.offset_rows + r)] = sampled;
                emitted = r + 1;
                if (r < si.draft_tokens) {
                    const int32_t draft_tok =
                        req.draft_token_ids[static_cast<std::size_t>(draft_base + r)];
                    if (draft_tok != sampled) break;
                }
            }
            ++st.inject_counter;
            accepted_out_[static_cast<std::size_t>(b)] = emitted;
            st.pos = si.seq_tokens + 1 + emitted;
        }

        return models::BatchResult{
            .sampled_tokens = sampled_out_,
            .slot_accepted_tokens = accepted_out_,
            .slot_errors = errors_out_,
            .logprobs = {},
            .verified_taps_bf16_dev = nullptr,
            .tap_row_stride_elems = 0,
            .was_graph_capture = false,
        };
    }

    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return &dummy_logit_; }
    const float* run_step_eager(int) override { return &dummy_logit_; }
    void run_greedy_step1() override {}
    const float* decode_logits(int32_t, int) override { return &dummy_logit_; }
    models::SpecStats run_spec_decode(
        const float*, int start_pos, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids, draft::Drafter&,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
        std::span<const int32_t>, const models::SpecRoundHook* hook) override {
        models::SpecStats st{};
        SlotState& s0 = slot_state_[0];
        int pos = start_pos;
        int generated_now = 0;
        const int word_count = kernels::head::bitmask_words(cfg_.vocab_size);
        std::vector<uint32_t> mask_words(static_cast<std::size_t>(std::max(1, word_count)),
                                         0xFFFFFFFFu);

        while (generated_now < max_new_tokens) {
            if (cancel.is_requested()) {
                st.finish = FinishReason::cancelled;
                break;
            }
            if (hook != nullptr && hook->before_round && !hook->before_round(pos, 1)) {
                st.finish = FinishReason::length;
                break;
            }
            const int script_index = std::max(0, pos - s0.prompt_len);
            const int32_t desired = script_token(s0.tag, script_index);
            const uint32_t* mask_ptr = nullptr;
            if (sampling.constraint != nullptr && sampling.constraint->is_active() &&
                sampling.constraint->fill_bitmask(mask_words.data(), word_count)) {
                mask_ptr = mask_words.data();
            }
            const int32_t chosen = pick_masked_token(desired, mask_ptr, word_count);
            if (sampling.constraint != nullptr) {
                const int mark = sampling.constraint->checkpoint();
                if (sampling.constraint->try_accept(chosen)) {
                    sampling.constraint->commit();
                } else {
                    sampling.constraint->rollback_to(mark);
                }
            }
            const std::array<int32_t, 1> chunk{chosen};
            const bool keep = on_tokens(chunk);
            ++pos;
            ++generated_now;
            s0.pos = pos;
            st.generated_tokens = generated_now;
            ++st.rounds;
            if (models::is_stop_token(chosen, stop_ids)) {
                st.finish = FinishReason::stop;
                break;
            }
            if (!keep) {
                st.finish = FinishReason::cancelled;
                break;
            }
            if (hook != nullptr && hook->after_round && !hook->after_round(pos, chunk)) {
                st.finish = FinishReason::length;
                break;
            }
        }
        if (generated_now >= max_new_tokens && st.finish == FinishReason::stop &&
            !models::is_stop_token(script_token(s0.tag, std::max(0, pos - 1 - s0.prompt_len)),
                                   stop_ids)) {
            st.finish = FinishReason::length;
        }
        return st;
    }
    void copy_logits_to_host(const float*, std::span<float> out) const override {
        std::fill(out.begin(), out.end(), 0.0f);
    }

    std::atomic<int> batch_steps{0};
    std::atomic<int> spec_verify_steps{0};
    std::atomic<int> masked_steps{0};
    std::atomic<int> injected_bonus_violations{0};

  private:
    struct SlotState {
        int32_t tag = 0;
        int prompt_len = 0;
        int pos = 0;
        int inject_counter = 0;
    };

    int32_t script_token(int32_t tag, int generated_index) const {
        const auto it = scripts_.find(tag);
        if (it == scripts_.end() || it->second.empty()) return 1;
        const std::size_t idx =
            std::min<std::size_t>(static_cast<std::size_t>(generated_index), it->second.size() - 1);
        return it->second[idx];
    }

    int32_t pick_masked_token(int32_t desired, const uint32_t* mask_words,
                              int word_count) const noexcept {
        if (mask_words == nullptr || word_count <= 0) return desired;
        if (is_bit_allowed(mask_words, word_count, desired)) return desired;
        for (int word_index = 0; word_index < word_count; ++word_index) {
            const uint32_t word = mask_words[word_index];
            if (word == 0u) continue;
            for (int bit = 0; bit < 32; ++bit) {
                if ((word & (uint32_t{1} << bit)) != 0u) {
                    const int32_t candidate = word_index * 32 + bit;
                    if (candidate < cfg_.vocab_size) return candidate;
                }
            }
        }
        return desired;
    }

    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    models::BatchSpec spec_{};
    draft::Drafter* drafter_ = nullptr;
    std::array<int, 2> widths_{1, 4};
    float dummy_logit_ = 0.0f;
    std::unordered_map<int32_t, std::vector<int32_t>> scripts_;
    int prompt_len_tokens_ = 20;
    int32_t invalid_token_id_ = 0;
    bool inject_unmasked_bonus_violation_ = false;
    std::vector<SlotState> slot_state_;
    std::unordered_map<int32_t, int32_t> page_tags_;
    std::vector<int32_t> sampled_out_;
    std::vector<int32_t> accepted_out_;
    std::vector<models::SlotError> errors_out_;
};

void test_grammar_async_worker_double_buffer_and_exception_tsan() {
    constexpr int k_slots = 8;
    constexpr int k_words = 64;
    constexpr int k_stride = 64;
    engine::GrammarAsyncWorker worker(k_slots, 4);
    SEPPIA_TEST_CHECK(worker.worker_count() >= 1 &&
                      worker.worker_count() <= engine::k_grammar_async_max_workers);

    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> thread_errors(k_slots);
    threads.reserve(k_slots);
    for (int slot_id = 0; slot_id < k_slots; ++slot_id) {
        threads.emplace_back([&, slot_id] {
            try {
                auto constraint = std::make_shared<SequenceConstraint>();
                constraint->expected_tokens.resize(24);
                for (int step = 0; step < 24; ++step) {
                    constraint->expected_tokens[static_cast<std::size_t>(step)] =
                        (slot_id * 31 + step * 7 + 3) % (k_words * 32);
                }
                const uint64_t request_id = static_cast<uint64_t>(1000 + slot_id);
                const uint32_t* prev_words_ptr = nullptr;

                for (int step = 0; step < 24; ++step) {
                    worker.prefetch(slot_id, request_id, 10 + step, constraint, k_words, k_stride);
                    if (step == 11) {
                        worker.cancel_slot(slot_id);
                    }
                    const engine::GrammarBitmaskView view = worker.acquire(
                        slot_id, request_id, 10 + step, constraint.get(), k_words, k_stride);
                    SEPPIA_TEST_CHECK(view.has_mask && view.words != nullptr);
                    if (prev_words_ptr != nullptr) {
                        SEPPIA_TEST_CHECK(view.words != prev_words_ptr);
                    }
                    prev_words_ptr = view.words;
                    const int32_t expected_tok =
                        constraint->expected_tokens[static_cast<std::size_t>(step)];
                    SEPPIA_TEST_CHECK(is_bit_allowed(view.words, k_words, expected_tok));
                    SEPPIA_TEST_CHECK(
                        !is_bit_allowed(view.words, k_words, (expected_tok + 1) % (k_words * 32)));
                    SEPPIA_TEST_CHECK(constraint->try_accept(expected_tok));
                }
                worker.cancel_slot(slot_id);
            } catch (...) {
                thread_errors[static_cast<std::size_t>(slot_id)] = std::current_exception();
            }
        });
    }
    for (std::thread& th : threads) th.join();
    for (const std::exception_ptr& ep : thread_errors) {
        if (ep) std::rethrow_exception(ep);
    }

    auto throwing_constraint = std::make_shared<SequenceConstraint>();
    throwing_constraint->expected_tokens = {5, 6, 7};
    throwing_constraint->throw_on_fill_call = 0;
    worker.prefetch(0, 9999ULL, 1, throwing_constraint, k_words, k_stride);
    bool caught = false;
    try {
        (void)worker.acquire(0, 9999ULL, 1, throwing_constraint.get(), k_words, k_stride);
    } catch (const std::runtime_error& err) {
        caught = (std::string_view(err.what()).find("injected grammar bitmask failure") !=
                  std::string_view::npos);
    }
    SEPPIA_TEST_CHECK(caught);

    auto healthy = std::make_shared<SequenceConstraint>();
    healthy->expected_tokens = {42};
    worker.prefetch(0, 10000ULL, 1, healthy, k_words, k_stride);
    const engine::GrammarBitmaskView ok_view =
        worker.acquire(0, 10000ULL, 1, healthy.get(), k_words, k_stride);
    SEPPIA_TEST_CHECK(ok_view.has_mask && is_bit_allowed(ok_view.words, k_words, 42));
    worker.cancel_all();
    worker.shutdown();
}

void test_clip_constrained_draft_exact_rollback() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    text::GrammarEngine grammar_engine(fmt);
    const auto prefill = fmt.no_thinking_prefill();

    text::ResponseFormat rf{};
    rf.kind = text::ResponseFormatKind::json_schema;
    rf.is_strict = true;
    rf.schema_json = R"({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "count": {"type": "integer"}
        },
        "required": ["name", "count"],
        "additionalProperties": false
    })";
    auto constraint = grammar_engine.create_constraint(rf, prefill);
    SEPPIA_TEST_CHECK(constraint != nullptr && constraint->is_active());

    const std::vector<int32_t> valid_json =
        fmt.tokenizer().encode(R"({"name":"alpha","count":7})", false);
    const int32_t bad_token = fmt.tokenizer().encode("INVALID", false)[0];
    SEPPIA_TEST_CHECK(valid_json.size() >= 4);

    std::vector<int32_t> mixed_draft(valid_json.begin(), valid_json.begin() + 3);
    mixed_draft.push_back(bad_token);
    mixed_draft.push_back(valid_json[3]);

    const int mark_before = constraint->checkpoint();
    const int clipped = models::clip_constrained_draft(constraint.get(), mixed_draft);
    SEPPIA_TEST_EQ(clipped, 3);
    SEPPIA_TEST_EQ(constraint->checkpoint(), mark_before);
    for (int32_t tok : valid_json) {
        SEPPIA_TEST_CHECK(constraint->try_accept(tok));
    }

    SequenceConstraint throwing{};
    throwing.expected_tokens = {10, 20, 30};
    throwing.throw_on_try_accept_pos = 1;
    const std::array<int32_t, 3> draft_ids{10, 20, 30};
    bool threw = false;
    try {
        (void)models::clip_constrained_draft(&throwing, draft_ids);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
    SEPPIA_TEST_EQ(throwing.checkpoint(), 0);
}

void test_loop_concurrent_json_and_tool_spec_tsan() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    text::GrammarEngine grammar_engine(fmt);
    const auto prefill_ids = fmt.no_thinking_prefill();
    const int vocab_size = fmt.tokenizer().vocab_size();
    const int32_t stop_id = fmt.tokenizer().encode("<|im_end|>", true)[0];
    const int32_t bad_token = fmt.tokenizer().encode("\x01", false)[0];

    text::ResponseFormat json_rf{};
    json_rf.kind = text::ResponseFormatKind::json_schema;
    json_rf.is_strict = true;
    json_rf.schema_json = R"({
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "label": {"type": "string", "enum": ["alpha", "beta", "gamma"]}
        },
        "required": ["id", "label"],
        "additionalProperties": false
    })";

    const nlohmann::ordered_json tools = nlohmann::ordered_json::parse(R"([
        {
            "type": "function",
            "function": {
                "name": "lookup_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    },
                    "required": ["city", "days"],
                    "additionalProperties": false
                }
            }
        }
    ])");
    text::ToolChoice tool_choice{};
    tool_choice.kind = text::ToolChoiceKind::required;

    constexpr int k_concurrency = 6;
    constexpr int k_prompt_len = 20;
    std::unordered_map<int32_t, std::vector<int32_t>> scripts_by_tag;
    std::array<std::string, k_concurrency> expected_payloads = {
        R"({"id":1,"label":"alpha"})",
        R"({"id":2,"label":"beta"})",
        R"({"id":3,"label":"gamma"})",
        "<tool_call>\n<function=lookup_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
        R"({"id":5,"label":"alpha"})",
        "<tool_call>\n<function=lookup_weather>\n<parameter=city>\nMilan\n</parameter>\n<parameter=days>\n5\n</parameter>\n</function>\n</tool_call>",
    };

    for (int i = 0; i < k_concurrency; ++i) {
        const int32_t tag = 200 + i;
        std::vector<int32_t> tokens =
            fmt.tokenizer().encode(expected_payloads[static_cast<std::size_t>(i)], true);
        tokens.push_back(stop_id);
        const bool is_tool = (i == 3 || i == 5);
        std::shared_ptr<TokenConstraint> check_oracle =
            is_tool ? grammar_engine.create_tool_constraint(tool_choice, tools, false, false,
                                                            prefill_ids)
                    : grammar_engine.create_constraint(json_rf, prefill_ids);
        for (int32_t token_id : tokens) {
            SEPPIA_TEST_CHECK(check_oracle->try_accept(token_id));
        }
        scripts_by_tag.emplace(tag, std::move(tokens));
    }

    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 8;
    spec.recommended_max_slots = 8;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 256;
    spec.checkpoint_slots = 4;
    spec.max_neural_spec_slots = 8;
    spec.max_suffix_spec_slots = 8;
    spec.max_spec_verify_rows = 32;

    ConstrainedBatchRuntime runtime(spec, vocab_size, scripts_by_tag, k_prompt_len, bad_token,
                                    true);
    runtime.init_batch_pool({8, 256, 256, 4, 32});
    ConstrainedSpecDrafter drafter(scripts_by_tag, k_prompt_len, 4, bad_token);
    drafter.init_slots(8, 8, nullptr);
    runtime.bind_drafter(&drafter);

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    engine::Loop loop(runtime, &drafter, nullptr, cfg);

    std::atomic<int> ready{0};
    std::atomic<int> total_spec_rounds{0};
    std::atomic<int> total_spec_accepted{0};
    std::vector<std::thread> clients;
    std::vector<std::exception_ptr> client_errors(k_concurrency);
    clients.reserve(k_concurrency);
    for (int i = 0; i < k_concurrency; ++i) {
        clients.emplace_back([&, i] {
            try {
                const bool is_tool = (i == 3 || i == 5);
                std::shared_ptr<TokenConstraint> constraint =
                    is_tool ? grammar_engine.create_tool_constraint(tool_choice, tools, false,
                                                                    false, prefill_ids)
                            : grammar_engine.create_constraint(json_rf, prefill_ids);
                SEPPIA_TEST_CHECK(constraint != nullptr && constraint->is_active());

                std::vector<int32_t> prompt(k_prompt_len, 10 + i);
                prompt[0] = 200 + i;
                Sampling sampling{};
                sampling.temperature = 0.0f;
                sampling.constraint = constraint;

                std::vector<int32_t> emitted;
                const std::array<int32_t, 1> stops{stop_id};
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < k_concurrency) {
                    std::this_thread::yield();
                }
                const GenerateStats stats = loop.generate(
                    Prompt{.ids = prompt}, 256, sampling, stops,
                    [&](std::span<const int32_t> chunk) {
                        emitted.insert(emitted.end(), chunk.begin(), chunk.end());
                        return true;
                    });

                SEPPIA_TEST_CHECK(stats.finish == FinishReason::stop);
                SEPPIA_TEST_CHECK(!emitted.empty() && emitted.back() == stop_id);
                total_spec_rounds.fetch_add(stats.spec_rounds, std::memory_order_relaxed);
                total_spec_accepted.fetch_add(stats.spec_accepted_tokens,
                                              std::memory_order_relaxed);

                std::shared_ptr<TokenConstraint> oracle =
                    is_tool ? grammar_engine.create_tool_constraint(tool_choice, tools, false,
                                                                    false, prefill_ids)
                            : grammar_engine.create_constraint(json_rf, prefill_ids);
                for (int32_t token_id : emitted) {
                    SEPPIA_TEST_CHECK(oracle->try_accept(token_id));
                }

                if (!is_tool) {
                    std::vector<int32_t> content_ids(emitted.begin(), emitted.end() - 1);
                    const std::string text_out = fmt.tokenizer().decode(content_ids);
                    const nlohmann::json parsed = nlohmann::json::parse(text_out);
                    SEPPIA_TEST_CHECK(parsed.is_object() && parsed.contains("id") &&
                                      parsed.contains("label"));
                }
            } catch (...) {
                client_errors[static_cast<std::size_t>(i)] = std::current_exception();
            }
        });
    }
    for (std::thread& th : clients) th.join();
    for (const std::exception_ptr& ep : client_errors) {
        if (ep) std::rethrow_exception(ep);
    }

    SEPPIA_TEST_CHECK(runtime.spec_verify_steps.load() > 0);
    SEPPIA_TEST_CHECK(runtime.masked_steps.load() > 0);
    SEPPIA_TEST_CHECK(runtime.injected_bonus_violations.load() > 0);
    SEPPIA_TEST_CHECK(total_spec_rounds.load() > 0);
    SEPPIA_TEST_CHECK(total_spec_accepted.load() > 0);
    SEPPIA_TEST_EQ(loop.stats().active_slots, 0);
    loop.kv_pool().verify_invariants();
}

void test_loop_mid_stream_cancel_and_error_isolation_tsan() {
    constexpr int k_vocab = 2048;
    constexpr int32_t k_stop = 2;
    constexpr int32_t k_bad = 1999;
    constexpr int k_clients = 8;

    std::unordered_map<int32_t, std::vector<int32_t>> scripts_by_tag;
    for (int i = 0; i < k_clients; ++i) {
        const int32_t tag = 300 + i;
        std::vector<int32_t> seq;
        seq.reserve(41);
        for (int s = 0; s < 40; ++s) {
            seq.push_back(40 + i * 50 + s);
        }
        seq.push_back(k_stop);
        scripts_by_tag.emplace(tag, std::move(seq));
    }

    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 8;
    spec.recommended_max_slots = 8;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 256;
    spec.checkpoint_slots = 4;
    spec.max_neural_spec_slots = 8;
    spec.max_suffix_spec_slots = 8;
    spec.max_spec_verify_rows = 32;

    constexpr int k_prompt_len = 20;
    ConstrainedBatchRuntime runtime(spec, k_vocab, scripts_by_tag, k_prompt_len, k_bad, true);
    runtime.init_batch_pool({8, 256, 256, 4, 32});
    ConstrainedSpecDrafter drafter(scripts_by_tag, k_prompt_len, 4, k_bad);
    drafter.init_slots(8, 8, nullptr);
    runtime.bind_drafter(&drafter);

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    engine::Loop loop(runtime, &drafter, nullptr, cfg);

    std::atomic<int> ready{0};
    std::atomic<int> healthy_done{0};
    std::atomic<int> cancelled_done{0};
    std::atomic<int> error_done{0};
    std::vector<std::thread> clients;
    std::vector<std::exception_ptr> client_errors(k_clients);
    clients.reserve(k_clients);
    for (int i = 0; i < k_clients; ++i) {
        clients.emplace_back([&, i] {
            try {
                const int32_t tag = 300 + i;
                auto constraint = std::make_shared<SequenceConstraint>();
                constraint->expected_tokens = scripts_by_tag.at(tag);
                if (i == 0) constraint->throw_on_fill_call = 1;

                std::vector<int32_t> prompt(k_prompt_len, 20 + i);
                prompt[0] = tag;
                Sampling sampling{};
                sampling.temperature = 0.0f;
                sampling.constraint = constraint;

                std::atomic<uint8_t> cancel_flag{0};
                CancelToken cancel{&cancel_flag};
                std::vector<int32_t> emitted;
                const std::array<int32_t, 1> stops{k_stop};

                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < k_clients) {
                    std::this_thread::yield();
                }

                try {
                    const GenerateStats stats = loop.generate(
                        Prompt{.ids = prompt}, 64, sampling, stops,
                        [&](std::span<const int32_t> chunk) {
                            emitted.insert(emitted.end(), chunk.begin(), chunk.end());
                            if (i == 1 && emitted.size() >= 6) return false;
                            if (i == 2 && emitted.size() >= 9) {
                                cancel_flag.store(
                                    static_cast<uint8_t>(CancelReason::client_disconnect),
                                    std::memory_order_release);
                            }
                            if (i == 3 && emitted.size() >= 4) return false;
                            return true;
                        },
                        cancel);

                    const std::vector<int32_t>& expected = scripts_by_tag.at(tag);
                    SEPPIA_TEST_CHECK(emitted.size() <= expected.size());
                    for (std::size_t k = 0; k < emitted.size(); ++k) {
                        SEPPIA_TEST_EQ(emitted[k], expected[k]);
                    }
                    if (i == 1 || i == 2 || i == 3) {
                        SEPPIA_TEST_CHECK(stats.finish == FinishReason::cancelled);
                        cancelled_done.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        SEPPIA_TEST_CHECK(stats.finish == FinishReason::stop);
                        SEPPIA_TEST_EQ(emitted.size(), expected.size());
                        healthy_done.fetch_add(1, std::memory_order_relaxed);
                    }
                } catch (const std::runtime_error& err) {
                    SEPPIA_TEST_EQ(i, 0);
                    SEPPIA_TEST_CHECK(
                        std::string_view(err.what()).find("injected grammar bitmask failure") !=
                        std::string_view::npos);
                    error_done.fetch_add(1, std::memory_order_relaxed);
                }
            } catch (...) {
                client_errors[static_cast<std::size_t>(i)] = std::current_exception();
            }
        });
    }
    for (std::thread& th : clients) th.join();
    for (const std::exception_ptr& ep : client_errors) {
        if (ep) std::rethrow_exception(ep);
    }

    SEPPIA_TEST_EQ(error_done.load(), 1);
    SEPPIA_TEST_EQ(cancelled_done.load(), 3);
    SEPPIA_TEST_EQ(healthy_done.load(), 4);
    SEPPIA_TEST_EQ(loop.stats().active_slots, 0);
    loop.kv_pool().verify_invariants();
}

}  // namespace

int main() {
    return seppia::test::run("grammar_async_spec_tsan", [] {
        test_grammar_async_worker_double_buffer_and_exception_tsan();
        test_clip_constrained_draft_exact_rollback();
        test_loop_concurrent_json_and_tool_spec_tsan();
        test_loop_mid_stream_cancel_and_error_isolation_tsan();
    });
}
