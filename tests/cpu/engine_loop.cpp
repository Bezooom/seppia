#include "engine/loop.h"
#include "engine/plan.h"
#include "models/common/head_policy.h"
#include "seppia/vram.h"
#include "tier/disk.h"
#include "test_support.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

class FakeBatchRuntime final : public models::ModelRuntime {
  public:
    explicit FakeBatchRuntime(models::BatchSpec spec, int max_ctx = 4096)
        : spec_(spec), max_ctx_(max_ctx) {
        cfg_ = ModelConfig::inkling2_mini();
        cfg_.vocab_size = 1024;
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0x12345678ULL; }
    std::string_view family_name() const noexcept override { return "fake_batch"; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    kv::Format kv_format() const noexcept override { return kv::Format::fp8; }
    bool has_vision() const noexcept override { return has_vision_override; }
    image::GridSpec vision_grid() const noexcept override {
        return has_vision_override ? image::GridSpec{.tile_px = 32} : image::GridSpec{};
    }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override { return m == 1 || m == 4; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter* d) override { drafter_ = d; }
    std::size_t finalize_reserve_bytes() const noexcept override { return finalize_reserve_override; }
    models::BatchSpec batch_spec() const noexcept override { return spec_; }
    void init_batch_pool(const models::PoolConfig& cfg) override {
        ++init_batch_pool_calls;
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = cfg.reserved_kv_pages;
        spec_.mapped_kv_pages = cfg.initial_kv_pages;
        spec_.checkpoint_slots = cfg.checkpoint_slots;
        spec_.max_spec_verify_rows = cfg.max_spec_verify_rows;
        slot_state_.assign(static_cast<std::size_t>(cfg.max_slots + cfg.checkpoint_slots), {});
    }

    int grow_kv_pages(int target_pages) override {
        spec_.mapped_kv_pages = std::min(spec_.max_kv_pages, std::max(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }
    int shrink_kv_pages(int target_pages) override {
        spec_.mapped_kv_pages = std::max(0, std::min(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }

    void reset_state() override {
        for (auto& s : slot_state_) s = {};
    }
    void reset_slot(int32_t slot_id) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_state_.size()) {
            slot_state_[static_cast<std::size_t>(slot_id)] = {};
        }
    }
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_state_.size()) {
            slot_state_[static_cast<std::size_t>(slot_id)].pages.assign(page_ids.begin(), page_ids.end());
        }
    }
    void copy_slot(models::SlotRef dst, models::SlotRef src) override {
        const int di = dst.kind == models::SlotKind::active ? dst.id : spec_.max_slots + dst.id;
        const int si = src.kind == models::SlotKind::active ? src.id : spec_.max_slots + src.id;
        slot_state_[static_cast<std::size_t>(di)] = slot_state_[static_cast<std::size_t>(si)];
        ++copy_slot_calls;
    }

    struct RecordedPrefillItem {
        int32_t slot_id = -1;
        int start_pos = 0;
        int tokens = 0;
        bool wants_logits = false;
        bool record_taps = false;
    };

    models::PrefillResult prefill(const models::PrefillRequest& req,
                                  draft::Drafter* drafter) override {
        ++prefill_calls;
        if (on_prefill) on_prefill(req);
        if (prefill_delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(prefill_delay_ms));
        }
        if (req.slot_id >= 0 && static_cast<std::size_t>(req.slot_id) < slot_state_.size()) {
            auto& st = slot_state_[static_cast<std::size_t>(req.slot_id)];
            if (!req.tokens.empty()) {
                if (req.start_pos == 0) st.tag = req.tokens[0];
                st.last_tok = req.tokens.back();
                st.pos = req.start_pos + static_cast<int>(req.tokens.size());
                if (drafter != nullptr) {
                    drafter->observe_slot(req.slot_id, req.start_pos, req.tokens, nullptr, nullptr);
                }
            }
        }
        return models::PrefillResult{
            .last_logits_dev = req.wants_logits ? &dummy_logit_ : nullptr,
            .processed_tokens = static_cast<int>(req.tokens.size()),
            .cancelled = false,
        };
    }

    std::vector<models::PrefillResult> prefill_batch(std::span<const models::PrefillRequest> reqs,
                                                     draft::Drafter* drafter) override {
        ++prefill_batch_calls;
        std::vector<RecordedPrefillItem> rec;
        rec.reserve(reqs.size());
        std::vector<models::PrefillResult> out;
        out.reserve(reqs.size());
        for (const models::PrefillRequest& req : reqs) {
            rec.push_back(RecordedPrefillItem{
                .slot_id = req.slot_id,
                .start_pos = req.start_pos,
                .tokens = static_cast<int>(req.tokens.size()),
                .wants_logits = req.wants_logits,
                .record_taps = req.record_taps,
            });
            if (req.slot_id >= 0 && static_cast<std::size_t>(req.slot_id) < slot_state_.size()) {
                auto& st = slot_state_[static_cast<std::size_t>(req.slot_id)];
                if (!req.tokens.empty()) {
                    if (req.start_pos == 0) st.tag = req.tokens[0];
                    st.last_tok = req.tokens.back();
                    st.pos = req.start_pos + static_cast<int>(req.tokens.size());
                    if (drafter != nullptr) {
                        drafter->observe_slot(req.slot_id, req.start_pos, req.tokens, nullptr,
                                              nullptr);
                    }
                }
            }
            out.push_back(models::PrefillResult{
                .last_logits_dev = req.wants_logits ? &dummy_logit_ : nullptr,
                .processed_tokens = static_cast<int>(req.tokens.size()),
                .cancelled = false,
            });
        }
        {
            std::lock_guard<std::mutex> lock(record_mu_);
            recorded_batches.push_back(std::move(rec));
        }
        if (on_prefill_batch) on_prefill_batch(reqs, out);
        return out;
    }

    models::SlotSampleResult sample_slot_logits(int32_t slot_id,
                                                const models::SlotSampling& /*sampling*/,
                                                const uint32_t* /*bitmask_host*/,
                                                int /*bitmask_stride_words*/) override {
        {
            std::lock_guard<std::mutex> lock(record_mu_);
            sampled_slots.push_back(slot_id);
        }
        const auto& st = slot_state_[static_cast<std::size_t>(slot_id)];
        if (poison_tag != 0 && st.tag == poison_tag) {
            return models::SlotSampleResult{-1, models::SlotError::invalid_logits, std::nullopt};
        }
        const int32_t tok = (st.tag * 10 + st.pos) % 900 + 1;
        return models::SlotSampleResult{tok, models::SlotError::none, std::nullopt};
    }

    models::BatchResult step_batch(const models::BatchRequest& req) override {
        ++batch_steps;
        const int batch_rows =
            req.verify_bucket_rows > 0 ? req.verify_bucket_rows : req.bucket_slots;
        const int max_rows = std::max(spec_.max_slots, spec_.max_spec_verify_rows);
        SEPPIA_TEST_CHECK(req.bucket_slots >= 1 && req.bucket_slots <= spec_.max_slots &&
                          req.active_slots >= 0 && req.active_slots <= req.bucket_slots &&
                          batch_rows >= req.bucket_slots && batch_rows <= max_rows);
        if (req.active_slots > max_observed_active_slots) {
            max_observed_active_slots = req.active_slots;
        }
        if (on_step_batch) on_step_batch(req);
        if (req.is_spec_verify()) ++spec_verify_steps;
        sampled_out_.assign(static_cast<std::size_t>(req.total_rows), 0);
        accepted_out_.assign(static_cast<std::size_t>(req.active_slots), 0);
        errors_out_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);

        for (int b = 0; b < req.active_slots; ++b) {
            const auto& si = req.slots[static_cast<std::size_t>(b)];
            auto& st = slot_state_[static_cast<std::size_t>(si.slot_id)];
            if (poison_tag != 0 && st.tag == poison_tag && si.seq_tokens >= poison_at_pos) {
                errors_out_[static_cast<std::size_t>(b)] = models::SlotError::invalid_logits;
                accepted_out_[static_cast<std::size_t>(b)] = 0;
                continue;
            }
            const int n_rows = 1 + si.draft_tokens;
            const int draft_base = si.offset_rows - b;
            int emitted = 0;
            for (int r = 0; r < n_rows; ++r) {
                const int32_t next_tok = (st.tag * 10 + si.seq_tokens + 1 + r) % 900 + 1;
                sampled_out_[static_cast<std::size_t>(si.offset_rows + r)] = next_tok;
                emitted = r + 1;
                if (r < si.draft_tokens) {
                    const bool dev_match =
                        req.dev_drafts.tokens_dev != nullptr &&
                        req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)] >= 0;
                    if (!dev_match) {
                        const int32_t draft_tok =
                            req.draft_token_ids[static_cast<std::size_t>(draft_base + r)];
                        if (draft_tok != next_tok) break;
                    }
                }
            }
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
    models::SpecStats run_spec_decode(const float*, int start_pos, int max_new_tokens,
                                      const Sampling&, std::span<const int32_t> stop_ids,
                                      draft::Drafter&,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                      CancelToken cancel, std::span<const int32_t>,
                                      const models::SpecRoundHook* hook) override {
        models::SpecStats st{};
        auto& s0 = slot_state_[0];
        int pos = start_pos;
        int gen = 0;
        bool hit_stop = false;
        while (gen < max_new_tokens) {
            if (cancel.is_requested()) {
                st.finish = FinishReason::cancelled;
                break;
            }
            const int step = std::min(3, max_new_tokens - gen);
            if (hook != nullptr && hook->before_round && !hook->before_round(pos, step)) {
                st.finish = FinishReason::length;
                break;
            }
            std::vector<int32_t> batch;
            for (int k = 0; k < step; ++k) {
                const int32_t tok = (s0.tag * 10 + pos + k) % 900 + 1;
                batch.push_back(tok);
                if (std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end()) {
                    hit_stop = true;
                    break;
                }
            }
            const int emitted = static_cast<int>(batch.size());
            const bool keep = on_tokens(batch);
            pos += emitted;
            gen += emitted;
            s0.pos = pos;
            st.generated_tokens = gen;
            st.accepted_tokens += std::max(0, emitted - 1);
            ++st.rounds;
            if (hit_stop) {
                st.finish = FinishReason::stop;
                break;
            }
            if (hook != nullptr && hook->after_round && !hook->after_round(pos, batch)) {
                st.finish = FinishReason::cancelled;
                break;
            }
            if (!keep) {
                st.finish = FinishReason::cancelled;
                break;
            }
        }
        if (!hit_stop && gen >= max_new_tokens && st.finish == FinishReason::stop) {
            st.finish = FinishReason::length;
        }
        return st;
    }
    void copy_logits_to_host(const float*, std::span<float> out) const override {
        std::fill(out.begin(), out.end(), 0.0f);
    }

    bool has_vision_override = false;
    int32_t poison_tag = 0;
    int poison_at_pos = 0;
    int prefill_delay_ms = 0;
    int prefill_calls = 0;
    int prefill_batch_calls = 0;
    int batch_steps = 0;
    int spec_verify_steps = 0;
    int copy_slot_calls = 0;
    int max_observed_active_slots = 0;
    int init_batch_pool_calls = 0;
    std::size_t finalize_reserve_override = 0;
    std::function<void(const models::PrefillRequest&)> on_prefill;
    std::function<void(std::span<const models::PrefillRequest>, std::span<models::PrefillResult>)>
        on_prefill_batch;
    std::function<void(const models::BatchRequest&)> on_step_batch;
    std::mutex record_mu_;
    std::vector<std::vector<RecordedPrefillItem>> recorded_batches;
    std::vector<int32_t> sampled_slots;

  private:
    struct SlotState {
        int32_t tag = 0;
        int32_t last_tok = 0;
        int pos = 0;
        std::vector<int32_t> pages;
    };

    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    models::BatchSpec spec_{};
    int max_ctx_ = 4096;
    draft::Drafter* drafter_ = nullptr;
    std::array<int, 2> widths_{1, 4};
    std::vector<SlotState> slot_state_;
    std::vector<int32_t> sampled_out_;
    std::vector<int32_t> accepted_out_;
    std::vector<models::SlotError> errors_out_;
    float dummy_logit_ = 0.0f;
};

class FakeMultiSlotDrafter final : public draft::Drafter {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 3; }
    uint64_t fingerprint_hash() const noexcept override { return 0xABCDULL; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    draft::SlotCaps slot_caps() const noexcept override { return caps_override; }
    void init_slots(int neural_slots, int suffix_slots, Stream) override {
        ++init_slots_calls;
        last_neural_slots = neural_slots;
        last_suffix_slots = suffix_slots;
        tags_.assign(static_cast<std::size_t>(std::max(1, neural_slots)), 0);
    }
    void reset_slot(int32_t slot_id, Stream) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < tags_.size()) {
            tags_[static_cast<std::size_t>(slot_id)] = 0;
        }
    }
    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                      const uint16_t*, Stream) override {
        if (start_pos == 0 && !tokens.empty() && slot_id >= 0 &&
            static_cast<std::size_t>(slot_id) < tags_.size()) {
            tags_[static_cast<std::size_t>(slot_id)] = tokens[0];
        }
    }
    void propose_slots(draft::Source /*source*/, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens, Stream) override {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& ps = slots[i];
            const int32_t tag =
                (ps.slot_id >= 0 && static_cast<std::size_t>(ps.slot_id) < tags_.size())
                    ? tags_[static_cast<std::size_t>(ps.slot_id)]
                    : 0;
            const int k = std::min(ps.max_draft_tokens, 2);
            out_counts[i] = k;
            for (int j = 0; j < k; ++j) {
                out_tokens[i * static_cast<std::size_t>(slot_stride_tokens) +
                           static_cast<std::size_t>(j)] = (tag * 10 + ps.token_pos + 1 + j) % 900 + 1;
                out_confs[i * static_cast<std::size_t>(slot_stride_tokens) +
                          static_cast<std::size_t>(j)] = 1.0f;
            }
        }
    }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }

    draft::SlotCaps caps_override{32, 64, 3};
    int init_slots_calls = 0;
    int last_neural_slots = 0;
    int last_suffix_slots = 0;

  private:
    std::vector<int32_t> tags_;
};

void test_select_head_path_crossover() {
    using namespace seppia::models;
    HeadQuery q{};
    q.m = 1;
    q.top_k = 1;
    q.pruned_max_m = 8;
    q.pruned_max_k = 64;
    q.has_pruned = true;
    q.has_s8tc_q6k = true;
    SEPPIA_TEST_CHECK(select_head_path(q) == HeadPath::pruned_argmax);

    q.m = 16;
    SEPPIA_TEST_CHECK(select_head_path(q) == HeadPath::s8tc_q6k_topk);

    q.has_s8tc_q6k = false;
    SEPPIA_TEST_CHECK(select_head_path(q) == HeadPath::dense_logits);

    q.m = 1;
    q.top_k = 32;
    SEPPIA_TEST_CHECK(select_head_path(q) == HeadPath::pruned_topk);

    q.top_k = 0;
    SEPPIA_TEST_CHECK(select_head_path(q) == HeadPath::dense_logits);
}

void test_plan_pure_functions() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.max_slots = 64;
    spec.recommended_max_slots = 32;
    spec.kv_page_bytes = 64u * 1024u;
    spec.slot_state_bytes = 4u * 1024u * 1024u;
    spec.checkpoint_bytes = 4u * 1024u * 1024u;
    spec.max_neural_spec_slots = 32;
    spec.max_suffix_spec_slots = 64;
    spec.max_spec_verify_rows = 128;
    spec.spec_verify_row_bytes = 2u * 1024u * 1024u;

    plan::PoolPlanInput in{};
    in.spec = spec;
    in.draft_caps = draft::SlotCaps{32, 64, 3};
    in.requested_max_batch_slots = 32;
    in.target_ctx_tokens = 4096;
    in.free_vram_bytes = std::size_t{4} << 30;
    in.host_ram_available_bytes = std::size_t{8} << 30;
    in.use_multi_slot_spec = true;

    const auto res = plan::pool(in);
    SEPPIA_TEST_EQ(res.pool.max_slots, 32);
    SEPPIA_TEST_CHECK(res.pool.reserved_kv_pages >= 256);
    SEPPIA_TEST_CHECK(res.pool.max_spec_verify_rows > 0);
    SEPPIA_TEST_CHECK(res.fitted_neural_slots > 0);
    SEPPIA_TEST_CHECK(res.fitted_suffix_slots == 32);

    in.free_vram_bytes = std::size_t{340} << 20;
    const auto tight = plan::pool(in);
    SEPPIA_TEST_CHECK(tight.pool.max_slots <= 8);

    plan::ChunkInput ci{};
    ci.start_pos = 0;
    ci.prompt_tokens = 4096;
    ci.prefill_chunk_tokens = 2048;
    ci.active_decode_slots = 2;
    ci.itl_target_ms = 20;
    ci.measured_prefill_tok_s = 20000.0;
    const int chunk = plan::chunk_tokens(ci);
    SEPPIA_TEST_CHECK(chunk >= 128 && chunk <= 512);

    SEPPIA_TEST_CHECK(plan::should_yield(4096, 128, 0));
    SEPPIA_TEST_CHECK(plan::should_yield(4096, 128, 1));
    SEPPIA_TEST_CHECK(!plan::should_yield(4096, 128, 2));
    SEPPIA_TEST_CHECK(!plan::should_yield(256, 128, 0));

    const std::array<KvSlotSnapshot, 3> snaps{{
        {0, 10, 1, 8},
        {1, 11, 5, 4},
        {2, 12, 3, 6},
    }};
    SEPPIA_TEST_EQ(plan::victim(snaps), 1);

    const std::vector<int32_t> prompt = {1, 2, 3, 4};
    const std::vector<int32_t> gen = {5, 6, 7};
    SEPPIA_TEST_CHECK((plan::resume_penalties(prompt, gen, 2) == std::vector<int32_t>{6, 7}));
    SEPPIA_TEST_CHECK((plan::resume_penalties(prompt, gen, 0) == std::vector<int32_t>{5, 6, 7}));
    SEPPIA_TEST_CHECK(
        (plan::resume_penalties(prompt, gen, -1) == std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}));

    std::array<bool, 8> occ{};
    SEPPIA_TEST_EQ(plan::slot(8, occ), 0);
    occ[0] = true;
    SEPPIA_TEST_EQ(plan::slot(8, occ), 1);
    occ[0] = false;
    occ[1] = true;
    SEPPIA_TEST_EQ(plan::slot(8, occ), 0);
    occ.fill(true);
    SEPPIA_TEST_EQ(plan::slot(8, occ), -1);
}

void test_loop_concurrent_c8_and_spec_verify() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 8;
    spec.recommended_max_slots = 8;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 256;
    spec.max_neural_spec_slots = 8;
    spec.max_suffix_spec_slots = 8;
    spec.max_spec_verify_rows = 32;

    FakeBatchRuntime runtime(spec);
    runtime.prefill_delay_ms = 2;
    runtime.init_batch_pool({8, 256, 256, 0, 32});
    FakeMultiSlotDrafter drafter;
    drafter.init_slots(8, 8, nullptr);
    runtime.bind_drafter(&drafter);

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;

    engine::Loop loop(runtime, &drafter, nullptr, cfg);

    constexpr int k_clients = 8;
    constexpr int k_gen = 24;
    std::vector<std::thread> threads;
    std::vector<std::vector<int32_t>> outputs(k_clients);
    std::vector<GenerateStats> stats(k_clients);

    for (int i = 0; i < k_clients; ++i) {
        threads.emplace_back([&, i] {
            std::vector<int32_t> ids(32);
            for (int k = 0; k < 32; ++k) ids[static_cast<std::size_t>(k)] = (i + 1) * 10 + k;
            Prompt p{};
            p.ids = ids;
            Sampling s{};
            s.temperature = 0.0f;
            stats[static_cast<std::size_t>(i)] = loop.generate(
                p, k_gen, s, {},
                [&, i](std::span<const int32_t> toks) {
                    outputs[static_cast<std::size_t>(i)].insert(
                        outputs[static_cast<std::size_t>(i)].end(), toks.begin(), toks.end());
                    return true;
                });
        });
    }
    for (auto& t : threads) t.join();

    for (int i = 0; i < k_clients; ++i) {
        const auto& out = outputs[static_cast<std::size_t>(i)];
        SEPPIA_TEST_EQ(static_cast<int>(out.size()), k_gen);
        const int32_t tag = (i + 1) * 10;
        for (int k = 0; k < k_gen; ++k) {
            const int32_t expected = (tag * 10 + 32 + k) % 900 + 1;
            SEPPIA_TEST_EQ(out[static_cast<std::size_t>(k)], expected);
        }
    }
    SEPPIA_TEST_CHECK(runtime.batch_steps > 0);
    SEPPIA_TEST_CHECK(runtime.spec_verify_steps > 0);
}

void test_loop_slot_error_isolation_and_preemption() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 64;
    spec.mapped_kv_pages = 64;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 64, 64, 0, 0});
    runtime.poison_tag = 22;
    runtime.poison_at_pos = 34;

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = false;
    engine::Loop loop(runtime, nullptr, nullptr, cfg);

    std::atomic<bool> poison_threw{false};
    std::vector<int32_t> healthy_out;

    std::thread t_poison([&] {
        try {
            std::vector<int32_t> ids(32, 22);
            Prompt p{};
            p.ids = ids;
            (void)loop.generate(p, 16, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
        } catch (const std::exception&) {
            poison_threw.store(true);
        }
    });

    std::thread t_healthy([&] {
        std::vector<int32_t> ids(32, 33);
        Prompt p{};
        p.ids = ids;
        (void)loop.generate(p, 16, Sampling{}, {}, [&](std::span<const int32_t> toks) {
            healthy_out.insert(healthy_out.end(), toks.begin(), toks.end());
            return true;
        });
    });

    t_poison.join();
    t_healthy.join();
    SEPPIA_TEST_CHECK(poison_threw.load());
    SEPPIA_TEST_EQ(healthy_out.size(), std::size_t{16});
}

void test_loop_checkpoint_warm_and_clear_caches() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 64;
    spec.mapped_kv_pages = 64;
    spec.checkpoint_slots = 2;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 64, 64, 2, 0});

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    engine::Loop loop(runtime, nullptr, nullptr, cfg);

    std::vector<int32_t> prefix(32);
    for (int i = 0; i < 32; ++i) prefix[static_cast<std::size_t>(i)] = 50 + i;
    const WarmStats ws = loop.warm_prefix(prefix);
    SEPPIA_TEST_EQ(ws.prefix_tokens, 32);

    std::vector<int32_t> q = prefix;
    q.push_back(99);
    Prompt p{};
    p.ids = q;
    int reused = -1;
    (void)loop.generate(
        p, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; }, {},
        [&](int r, int) { reused = r; });
    SEPPIA_TEST_EQ(reused, 32);
    SEPPIA_TEST_CHECK(runtime.copy_slot_calls >= 2);

    loop.clear_caches();
    reused = -1;
    (void)loop.generate(
        p, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; }, {},
        [&](int r, int) { reused = r; });
    SEPPIA_TEST_EQ(reused, 0);
}

models::BatchSpec make_qwen4_capability_spec() noexcept {
    constexpr std::size_t k_kib = std::size_t{1} << 10;
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 64;
    spec.recommended_max_slots = 32;
    spec.max_kv_pages = 0;
    spec.mapped_kv_pages = 0;
    spec.checkpoint_slots = 32;
    spec.kv_page_bytes = 165u * k_kib;
    spec.slot_state_bytes = 64u * k_mib;
    spec.checkpoint_bytes = 63u * k_mib;
    spec.max_neural_spec_slots = 32;
    spec.max_suffix_spec_slots = 64;
    spec.max_spec_verify_rows = 128;
    spec.spec_verify_row_bytes = 2200u * k_kib;
    return spec;
}

void test_plan_pool_24g_and_32g_qwen4_footprints() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr int k_ctx_140k = 140000;
    constexpr int k_pages_140k = (k_ctx_140k + 15) / 16;

    const models::BatchSpec q4_spec = make_qwen4_capability_spec();
    const draft::SlotCaps dflash2_caps{8, 0, 10u * k_mib};
    const std::size_t vram_floor = 550u * k_mib;
    const std::size_t finalize_reserve = 384u * k_mib;

    {
        plan::PoolPlanInput in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 0;
        in.target_ctx_tokens = k_ctx_140k;
        in.free_vram_bytes = 3584u * k_mib;
        in.vram_reserve_bytes = vram_floor + finalize_reserve;
        in.host_ram_available_bytes = std::size_t{32} << 30;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;

        const plan::PoolPlanResult r4090 = plan::pool(in);
        SEPPIA_TEST_CHECK(r4090.pool.max_slots >= 8);
        SEPPIA_TEST_EQ(r4090.pool.reserved_kv_pages, k_pages_140k);
        SEPPIA_TEST_EQ(r4090.pool.initial_kv_pages, k_pages_140k);
        SEPPIA_TEST_CHECK(r4090.pool.checkpoint_slots >= 1);
        SEPPIA_TEST_CHECK(r4090.pool.max_spec_verify_rows >= 32);
        SEPPIA_TEST_CHECK(!r4090.spec_verify_vram_clamped);
        SEPPIA_TEST_EQ(r4090.fitted_neural_slots, 8);

        const std::size_t used =
            static_cast<std::size_t>(r4090.pool.initial_kv_pages) * q4_spec.kv_page_bytes +
            static_cast<std::size_t>(r4090.pool.max_slots - 1) * q4_spec.slot_state_bytes +
            static_cast<std::size_t>(r4090.pool.checkpoint_slots) * q4_spec.checkpoint_bytes +
            static_cast<std::size_t>(r4090.pool.max_spec_verify_rows) * q4_spec.spec_verify_row_bytes +
            static_cast<std::size_t>(r4090.fitted_neural_slots - 1) * dflash2_caps.neural_slot_bytes;
        SEPPIA_TEST_CHECK(used <= in.free_vram_bytes - in.vram_reserve_bytes);
    }

    {
        plan::PoolPlanInput in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 0;
        in.target_ctx_tokens = k_ctx_140k;
        in.free_vram_bytes = 4378u * k_mib;
        in.vram_reserve_bytes = vram_floor + finalize_reserve;
        in.host_ram_available_bytes = std::size_t{32} << 30;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;

        const plan::PoolPlanResult r3090 = plan::pool(in);
        SEPPIA_TEST_CHECK(r3090.pool.max_slots >= 12);
        SEPPIA_TEST_CHECK(r3090.pool.max_spec_verify_rows >= 48);
        SEPPIA_TEST_CHECK(!r3090.spec_verify_vram_clamped);
        SEPPIA_TEST_EQ(r3090.fitted_neural_slots, 8);
    }

    {
        plan::PoolPlanInput in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 0;
        in.target_ctx_tokens = k_ctx_140k;
        in.free_vram_bytes = 11776u * k_mib;
        in.vram_reserve_bytes = 700u * k_mib + finalize_reserve;
        in.host_ram_available_bytes = std::size_t{64} << 30;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;

        const plan::PoolPlanResult r5090 = plan::pool(in);
        SEPPIA_TEST_EQ(r5090.pool.max_slots, 32);
        SEPPIA_TEST_EQ(r5090.pool.reserved_kv_pages, k_pages_140k);
        SEPPIA_TEST_EQ(r5090.pool.initial_kv_pages, k_pages_140k);
        SEPPIA_TEST_CHECK(r5090.pool.checkpoint_slots >= 8);
        SEPPIA_TEST_EQ(r5090.pool.max_spec_verify_rows, 64);
        SEPPIA_TEST_EQ(r5090.fitted_neural_slots, 8);
    }

    {
        plan::PoolPlanInput in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 32;
        in.target_ctx_tokens = k_ctx_140k;
        in.free_vram_bytes = 2500u * k_mib;
        in.vram_reserve_bytes = vram_floor + finalize_reserve;
        in.kv_grow = false;
        in.use_multi_slot_spec = true;

        const plan::PoolPlanResult fixed = plan::pool(in);
        SEPPIA_TEST_EQ(fixed.pool.reserved_kv_pages, k_pages_140k);
        SEPPIA_TEST_EQ(fixed.pool.initial_kv_pages, k_pages_140k);
        SEPPIA_TEST_CHECK(fixed.pool.max_slots >= 2 && fixed.pool.max_slots < 32);
    }

    {
        plan::PoolPlanInput in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 0;
        in.target_ctx_tokens = k_ctx_140k;
        in.free_vram_bytes = vram_floor + finalize_reserve;
        in.vram_reserve_bytes = vram_floor + finalize_reserve;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;

        const plan::PoolPlanResult zero_avail = plan::pool(in);
        SEPPIA_TEST_EQ(zero_avail.pool.max_slots, 1);
        SEPPIA_TEST_EQ(zero_avail.pool.checkpoint_slots, 0);
        SEPPIA_TEST_EQ(zero_avail.pool.max_spec_verify_rows, 0);
        SEPPIA_TEST_EQ(zero_avail.pool.reserved_kv_pages, k_pages_140k);
        SEPPIA_TEST_EQ(zero_avail.pool.initial_kv_pages, 1);

        in.kv_grow = false;
        const plan::PoolPlanResult zero_fixed = plan::pool(in);
        SEPPIA_TEST_EQ(zero_fixed.pool.max_slots, 1);
        SEPPIA_TEST_EQ(zero_fixed.pool.reserved_kv_pages, 1);
        SEPPIA_TEST_EQ(zero_fixed.pool.initial_kv_pages, 1);
    }
}

void test_init_runtime_pool_single_shot_no_poison() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr int k_ctx_140k = 140000;
    constexpr int k_pages_140k = (k_ctx_140k + 15) / 16;

    FakeBatchRuntime runtime(make_qwen4_capability_spec(), k_ctx_140k);
    runtime.finalize_reserve_override = 384u * k_mib;
    FakeMultiSlotDrafter drafter;
    drafter.caps_override = draft::SlotCaps{8, 0, 10u * k_mib};
    runtime.bind_drafter(&drafter);

    const plan::RuntimePoolOptions opts{
        .requested_max_batch_slots = 0,
        .plan_recommended_max_slots = 64,
        .target_ctx_tokens = k_ctx_140k,
        .free_vram_bytes = 3584u * k_mib,
        .vram_floor_bytes = 550u * k_mib,
        .host_ram_available_bytes = std::size_t{32} << 30,
        .kv_grow = true,
        .use_multi_slot_spec = true,
    };
    const plan::PoolPlanResult res = plan::init_runtime_pool(runtime, &drafter, opts);
    SEPPIA_TEST_EQ(runtime.init_batch_pool_calls, 1);
    SEPPIA_TEST_CHECK(runtime.batch_spec().max_slots >= 8);
    SEPPIA_TEST_CHECK(runtime.batch_spec().checkpoint_slots >= 1);
    SEPPIA_TEST_CHECK(runtime.batch_spec().max_spec_verify_rows >= 16);
    SEPPIA_TEST_EQ(runtime.batch_spec().max_kv_pages, k_pages_140k);
    SEPPIA_TEST_EQ(drafter.init_slots_calls, 1);
    SEPPIA_TEST_EQ(drafter.last_neural_slots, res.fitted_neural_slots);
    SEPPIA_TEST_EQ(drafter.last_neural_slots, 8);

    FakeBatchRuntime poisoned(make_qwen4_capability_spec(), k_ctx_140k);
    poisoned.finalize_reserve_override = 384u * k_mib;
    poisoned.finalize_ctx_and_graphs(k_ctx_140k);
    const plan::PoolPlanResult poisoned_res = plan::init_runtime_pool(poisoned, &drafter, opts);
    SEPPIA_TEST_EQ(poisoned.init_batch_pool_calls, 2);
    SEPPIA_TEST_EQ(poisoned_res.pool.max_slots, 1);
    SEPPIA_TEST_EQ(poisoned_res.pool.max_spec_verify_rows, 0);
}

void test_loop_sequential_shared_prefix_solo_and_paged_spec() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 8;
    spec.recommended_max_slots = 8;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 256;
    spec.checkpoint_slots = 2;
    spec.max_neural_spec_slots = 8;
    spec.max_suffix_spec_slots = 8;
    spec.max_spec_verify_rows = 32;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({8, 256, 256, 2, 32});
    FakeMultiSlotDrafter drafter;
    drafter.init_slots(8, 8, nullptr);
    runtime.bind_drafter(&drafter);

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    engine::Loop loop(runtime, &drafter, nullptr, cfg);

    std::vector<int32_t> p1(35);
    for (int i = 0; i < 35; ++i) p1[static_cast<std::size_t>(i)] = 100 + i;
    std::vector<int32_t> out1;
    const GenerateStats st1 = loop.generate(
        Prompt{.ids = p1}, 64, Sampling{.temperature = 0.0f}, {},
        [&](std::span<const int32_t> toks) {
            out1.insert(out1.end(), toks.begin(), toks.end());
            return true;
        });
    SEPPIA_TEST_EQ(st1.generated_tokens, 64);
    SEPPIA_TEST_EQ(out1.size(), std::size_t{64});

    std::vector<int32_t> p2(42);
    for (int i = 0; i < 16; ++i) p2[static_cast<std::size_t>(i)] = p1[static_cast<std::size_t>(i)];
    for (int i = 16; i < 42; ++i) p2[static_cast<std::size_t>(i)] = 500 + i;
    std::vector<int32_t> out2;
    const GenerateStats st2 = loop.generate(
        Prompt{.ids = p2}, 128, Sampling{.temperature = 0.0f}, {},
        [&](std::span<const int32_t> toks) {
            out2.insert(out2.end(), toks.begin(), toks.end());
            return true;
        });
    SEPPIA_TEST_EQ(st2.generated_tokens, 128);
    SEPPIA_TEST_EQ(out2.size(), std::size_t{128});
    SEPPIA_TEST_CHECK(runtime.batch_steps > 0);
}

struct DormantThresholdConstraint final : TokenConstraint {
    int activate_after = 3;
    int forced_tok = 77;
    int seen_accept = 0;
    int seen_commit = 0;
    bool active = false;
    int bitmask_calls = 0;

    bool is_active() const noexcept override { return active; }
    bool may_activate_mid_round() const noexcept override { return !active; }
    bool fill_bitmask(uint32_t* words, int n_words) override {
        ++bitmask_calls;
        if (!active || words == nullptr || n_words <= 0) return false;
        std::fill_n(words, n_words, 0u);
        const int wi = forced_tok / 32;
        if (wi < n_words) words[wi] = 1u << (forced_tok % 32);
        return true;
    }
    bool try_accept(int32_t /*token_id*/) override {
        ++seen_accept;
        if (seen_accept >= activate_after) active = true;
        return true;
    }
    void accept(int32_t token_id) override { (void)try_accept(token_id); }
    int checkpoint() const override { return seen_accept; }
    void rollback_to(int mark) override {
        seen_accept = mark;
        active = (seen_accept >= activate_after);
    }
    void commit() override { ++seen_commit; }
};

void test_loop_dormant_constraint_and_idle_slot0_extend() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;
    spec.checkpoint_slots = 2;
    spec.max_neural_spec_slots = 4;
    spec.max_suffix_spec_slots = 4;
    spec.max_spec_verify_rows = 16;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 128, 128, 2, 16});
    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    engine::Loop loop(runtime, nullptr, nullptr, cfg);

    auto tc = std::make_shared<DormantThresholdConstraint>();
    Sampling samp{};
    samp.temperature = 0.0f;
    samp.constraint = tc;

    std::vector<int32_t> p1(24);
    for (int i = 0; i < 24; ++i) p1[static_cast<std::size_t>(i)] = 10 + i;
    std::vector<int32_t> out1;
    const GenerateStats st1 = loop.generate(
        Prompt{.ids = p1}, 8, samp, {},
        [&](std::span<const int32_t> toks) {
            out1.insert(out1.end(), toks.begin(), toks.end());
            return true;
        });
    SEPPIA_TEST_EQ(st1.generated_tokens, 8);
    SEPPIA_TEST_EQ(tc->seen_accept, 8);
    SEPPIA_TEST_EQ(tc->seen_commit, 8);
    SEPPIA_TEST_CHECK(tc->active);
    SEPPIA_TEST_CHECK(tc->bitmask_calls >= 1);
    SEPPIA_TEST_EQ(loop.stats().active_slots, 0);

    std::vector<int32_t> p2 = p1;
    p2.insert(p2.end(), out1.begin(), out1.end() - 1);
    p2.push_back(901);
    p2.push_back(902);
    const GenerateStats st2 = loop.generate(
        Prompt{.ids = p2}, 4, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_CHECK(st2.reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(st2.reused_tokens, static_cast<int>(p1.size() + out1.size() - 1));
    SEPPIA_TEST_EQ(loop.stats().active_slots, 0);

    std::vector<int32_t> p3(20, 404);
    const GenerateStats st3 = loop.generate(
        Prompt{.ids = p3}, 4, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_CHECK(st3.reuse == ReuseMode::none);
    SEPPIA_TEST_EQ(st3.reused_tokens, 0);
    loop.clear_caches();
    SEPPIA_TEST_EQ(loop.kv_pool().stats().active_slots, 0);
}

void test_loop_3tier_warm_bg_park_force_park_and_restart() {
    test::TempDir tmp("engine_loop_3tier");
    tier::Fingerprint fp{};
    fp.model_hash = 0x12345678ULL;
    fp.kv_format = kv::Format::fp8;
    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 4,
                                 .recommended_max_slots = 4,
                                 .max_kv_pages = 64,
                                 .mapped_kv_pages = 64,
                                 .checkpoint_slots = 2};

    std::vector<int32_t> warm_pfx(32), turn_prompt(48);
    for (int i = 0; i < 32; ++i) warm_pfx[static_cast<std::size_t>(i)] = 200 + i;
    for (int i = 0; i < 48; ++i) turn_prompt[static_cast<std::size_t>(i)] = 500 + i;

    auto make_ops = [](tier::Store& st, std::atomic<int>& snaps, std::atomic<int>& restores) {
        engine::LoopHostOps ops{};
        ops.snapshot_pages_to_bytes = [&](std::span<const int32_t> pids,
                                          std::optional<models::SlotRef>,
                                          std::vector<std::byte>& out) {
            ++snaps;
            out.assign(pids.size() * 64u, std::byte{0x5A});
            return !out.empty();
        };
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x5A});
            const auto id = st.park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>) {
            ++restores;
            std::vector<std::byte> blob(pids.size() * 64u);
            return st.restore_bytes(id, blob);
        };
        return ops;
    };
    const engine::LoopConfig cfg{.prefill_chunk_tokens = 64,
                                 .min_park_tokens = 32,
                                 .cache_isolation = tier::CacheIsolation::tenant};
    const auto sink = [](std::span<const int32_t>) { return true; };

    {
        auto store = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 64, 64, 2, 0});
        std::atomic<int> snaps{0}, restores{0};
        engine::Loop loop(runtime, nullptr, store.get(), cfg, make_ops(*store, snaps, restores));
        SEPPIA_TEST_CHECK(loop.warm_prefix(warm_pfx, 101).parked);
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);

        (void)loop.generate(Prompt{.ids = turn_prompt, .tenant_ns = 202}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_CHECK(loop.force_park_to_disk() >= 2);
        SEPPIA_TEST_CHECK(snaps.load() >= 1);
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 2);
    }
    {
        auto reopened = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SEPPIA_TEST_EQ(reopened->list_entries().size(), std::size_t{2});
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 64, 64, 2, 0});
        std::atomic<int> snaps{0}, restores{0};
        engine::Loop loop(runtime, nullptr, reopened.get(), cfg, make_ops(*reopened, snaps, restores));

        std::vector<int32_t> q_warm = warm_pfx;
        q_warm.push_back(999);
        const GenerateStats sw =
            loop.generate(Prompt{.ids = q_warm, .tenant_ns = 101}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(sw.reused_tokens, 32);
        SEPPIA_TEST_CHECK(sw.reuse == ReuseMode::parked);
        SEPPIA_TEST_CHECK(sw.reuse_location == tier::Location::disk);
        SEPPIA_TEST_CHECK(restores.load() >= 1);
        const GenerateStats smiss =
            loop.generate(Prompt{.ids = q_warm, .tenant_ns = 999}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(smiss.reused_tokens, 0);
        SEPPIA_TEST_CHECK(smiss.reuse == ReuseMode::none);

        std::vector<int32_t> q_turn = turn_prompt;
        q_turn.push_back(777);
        const GenerateStats st =
            loop.generate(Prompt{.ids = q_turn, .tenant_ns = 202}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(st.reused_tokens, 48);
        SEPPIA_TEST_CHECK(st.reuse == ReuseMode::parked);
        SEPPIA_TEST_CHECK(st.reuse_location == tier::Location::disk);
    }
}

void test_loop_min_checkpoint_gate() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;
    spec.checkpoint_slots = 2;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 128, 128, 2, 0});
    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    engine::Loop loop(runtime, nullptr, nullptr, cfg);

    std::vector<int32_t> short_a(32);
    for (int i = 0; i < 32; ++i) short_a[static_cast<std::size_t>(i)] = 200 + i;
    Prompt pa{};
    pa.ids = short_a;
    pa.checkpoint_splits = {16, 0, 0, 0};
    pa.checkpoint_split_count = 1;
    (void)loop.generate(pa, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; });

    std::vector<int32_t> short_b = short_a;
    short_b[20] = 999;
    const GenerateStats sb = loop.generate(
        Prompt{.ids = short_b}, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(sb.reused_tokens, 0);

    std::vector<int32_t> long_a(80);
    for (int i = 0; i < 80; ++i) long_a[static_cast<std::size_t>(i)] = 300 + i;
    Prompt pla{};
    pla.ids = long_a;
    pla.checkpoint_splits = {64, 0, 0, 0};
    pla.checkpoint_split_count = 1;
    (void)loop.generate(pla, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; });

    std::vector<int32_t> long_b = long_a;
    long_b[70] = 888;
    const GenerateStats slb = loop.generate(
        Prompt{.ids = long_b}, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_CHECK(slb.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(slb.reused_tokens, 64);
}

class FakeHostRamStore final : public tier::Store {
  public:
    tier::Kind kind() const noexcept override { return tier::Kind::host_ram; }

    std::optional<tier::PrefixMatch> find_prefix(
        std::span<const int32_t>, int, uint64_t, std::span<const tier::ImageDigest>) const override {
        return std::nullopt;
    }

    std::shared_ptr<const tier::Meta> meta(uint64_t id) const override {
        auto it = entries_.find(id);
        return it == entries_.end() ? nullptr : it->second.meta;
    }

    std::optional<uint64_t> park(tier::Entry, std::span<const ConstDeviceSpan>, Stream,
                                 uint64_t = 0) override {
        return std::nullopt;
    }

    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override { return false; }

    std::optional<uint64_t> park_bytes(tier::Entry entry, std::span<const std::byte> blob,
                                       uint64_t = 0) override {
        const uint64_t id = next_id_++;
        auto m = std::make_shared<const tier::Meta>(
            tier::Meta{id, std::move(entry), blob.size(), tier::Location::host_ram});
        entries_[id] = Stored{std::move(m), std::vector<std::byte>(blob.begin(), blob.end())};
        return id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        auto it = entries_.find(id);
        if (it == entries_.end() || it->second.blob.size() != out_blob.size()) return false;
        std::copy(it->second.blob.begin(), it->second.blob.end(), out_blob.begin());
        return true;
    }

    void remove(uint64_t id) override { entries_.erase(id); }
    void clear(tier::TierMask = tier::TierMask::all) override { entries_.clear(); }
    tier::Stats stats() const override { return {}; }

  private:
    struct Stored {
        std::shared_ptr<const tier::Meta> meta;
        std::vector<std::byte> blob;
    };
    uint64_t next_id_ = 1;
    std::unordered_map<uint64_t, Stored> entries_;
};

void test_loop_host_ram_demotion_and_no_periodic_thrash() {
    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 4,
                                 .recommended_max_slots = 4,
                                 .max_kv_pages = 1024,
                                 .mapped_kv_pages = 1024,
                                 .checkpoint_slots = 1};
    FakeBatchRuntime runtime(spec, 16384);
    runtime.init_batch_pool({4, 1024, 1024, 1, 0});
    FakeHostRamStore store;
    int park_calls = 0;
    int restore_calls = 0;

    engine::LoopHostOps ops{};
    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                         std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
        ++park_calls;
        std::vector<std::byte> blob(pids.size() * 16u, std::byte{0x3C});
        const auto id = store.park_bytes(entry, blob, prot);
        if (!id.has_value()) return false;
        out_id = *id;
        return true;
    };
    ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                            std::optional<models::SlotRef>) {
        ++restore_calls;
        std::vector<std::byte> blob(pids.size() * 16u);
        return store.restore_bytes(id, blob);
    };

    const engine::LoopConfig cfg{.prefill_chunk_tokens = 2048, .min_park_tokens = 256};
    engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));
    const auto sink = [](std::span<const int32_t>) { return true; };

    std::vector<int32_t> long_prompt(9000);
    for (int i = 0; i < 9000; ++i) long_prompt[static_cast<std::size_t>(i)] = 1000 + i;
    (void)loop.generate(Prompt{.ids = long_prompt}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(park_calls, 0);
    SEPPIA_TEST_EQ(runtime.copy_slot_calls, 1);

    std::vector<int32_t> prompt_b(512);
    for (int i = 0; i < 512; ++i) prompt_b[static_cast<std::size_t>(i)] = 20000 + i;
    (void)loop.generate(Prompt{.ids = prompt_b}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(park_calls, 1);

    std::vector<int32_t> prompt_c(512);
    for (int i = 0; i < 512; ++i) prompt_c[static_cast<std::size_t>(i)] = 30000 + i;
    (void)loop.generate(Prompt{.ids = prompt_c}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(park_calls, 2);

    std::vector<int32_t> long_followup = long_prompt;
    long_followup.back() = 99999;
    const GenerateStats restored_stats =
        loop.generate(Prompt{.ids = long_followup}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_CHECK(restored_stats.reuse == ReuseMode::parked);
    SEPPIA_TEST_EQ(restored_stats.reused_tokens, 8992);
    SEPPIA_TEST_EQ(restore_calls, 1);
    SEPPIA_TEST_EQ(park_calls, 2);

    SEPPIA_TEST_CHECK(loop.force_park_to_disk() >= 1);
    SEPPIA_TEST_EQ(park_calls, 3);

    std::vector<int32_t> prompt_d(512);
    for (int i = 0; i < 512; ++i) prompt_d[static_cast<std::size_t>(i)] = 40000 + i;
    (void)loop.generate(Prompt{.ids = prompt_d}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(park_calls, 3);

    std::vector<int32_t> warm_toks(256);
    for (int i = 0; i < 256; ++i) warm_toks[static_cast<std::size_t>(i)] = 50000 + i;
    SEPPIA_TEST_CHECK(loop.warm_prefix(warm_toks).parked);
    SEPPIA_TEST_EQ(park_calls, 5);
}

class OverlapTestDrafter final : public draft::Drafter {
  public:
    explicit OverlapTestDrafter(int max_neural_slots, int max_suffix_slots, int max_tokens = 7)
        : max_neural_slots_(max_neural_slots),
          max_suffix_slots_(max_suffix_slots),
          max_tokens_(max_tokens) {}

    draft::Kind kind() const noexcept override { return draft::Kind::hybrid; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return max_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return 0xCAFEBABEULL; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return false; }

    draft::SlotCaps slot_caps() const noexcept override {
        return draft::SlotCaps{max_neural_slots_, max_suffix_slots_, 0};
    }

    void reset_slot(int32_t slot_id, Stream) override {
        std::lock_guard lock(mu_);
        reset_slot_calls.push_back(slot_id);
        if (slot_id >= 0 && slot_id < 64) slot_tag_[static_cast<std::size_t>(slot_id)] = 0;
    }

    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                      const uint16_t*, Stream) override {
        std::lock_guard lock(mu_);
        if (slot_id >= 0 && slot_id < 64 && start_pos == 0 && !tokens.empty()) {
            slot_tag_[static_cast<std::size_t>(slot_id)] = tokens[0];
        }
    }

    draft::BatchProposeHandle propose_slots_begin(draft::Source source,
                                                  std::span<const draft::ProposeSlot> slots,
                                                  int verify_row_cap, Stream) override {
        std::lock_guard lock(mu_);
        if (source != draft::Source::neural) return {};
        ++neural_begin_calls;
        last_neural_slot_count = static_cast<int>(slots.size());
        last_verify_row_cap = verify_row_cap;
        pending_slots_.assign(slots.begin(), slots.end());
        draft::BatchProposeHandle h{static_cast<int32_t>(slots.size()), max_tokens_, true};
        if (device_draft_ptr != nullptr) {
            h.draft_tokens_dev = device_draft_ptr;
            h.draft_stride_tokens = max_tokens_;
            for (std::size_t i = 0; i < slots.size() && i < draft::k_max_handle_slots; ++i) {
                h.request_to_batch_idx[i] = static_cast<int8_t>(i);
            }
        }
        return h;
    }

    void propose_slots_end(const draft::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream) override {
        std::lock_guard lock(mu_);
        std::fill(out_counts.begin(), out_counts.end(), 0);
        if (!handle.pending) return;
        ++neural_end_calls;
        for (std::size_t i = 0; i < pending_slots_.size() && i < out_counts.size(); ++i) {
            const draft::ProposeSlot& req = pending_slots_[i];
            const int32_t tag = (req.slot_id >= 0 && req.slot_id < 64)
                                    ? slot_tag_[static_cast<std::size_t>(req.slot_id)]
                                    : 0;
            const int take = std::min({req.max_draft_tokens, max_tokens_, slot_stride_tokens});
            const std::size_t base = i * static_cast<std::size_t>(slot_stride_tokens);
            for (int k = 0; k < take; ++k) {
                out_tokens[base + static_cast<std::size_t>(k)] =
                    (tag * 10 + req.token_pos + 1 + k) % 900 + 1;
                out_confs[base + static_cast<std::size_t>(k)] = 0.92f;
            }
            out_counts[i] = take;
        }
        pending_slots_.clear();
    }

    void propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens, Stream) override {
        std::lock_guard lock(mu_);
        std::fill(out_counts.begin(), out_counts.end(), 0);
        if (source != draft::Source::suffix) return;
        for (std::size_t i = 0; i < slots.size() && i < out_counts.size(); ++i) {
            const draft::ProposeSlot& req = slots[i];
            const int32_t tag = (req.slot_id >= 0 && req.slot_id < 64)
                                    ? slot_tag_[static_cast<std::size_t>(req.slot_id)]
                                    : 0;
            if (!strong_suffix_all && tag != strong_suffix_tag) continue;
            const int take = std::min({req.max_draft_tokens, max_tokens_, slot_stride_tokens});
            const std::size_t base = i * static_cast<std::size_t>(slot_stride_tokens);
            for (int k = 0; k < take; ++k) {
                out_tokens[base + static_cast<std::size_t>(k)] =
                    (tag * 10 + req.token_pos + 1 + k) % 900 + 1;
                out_confs[base + static_cast<std::size_t>(k)] = 0.90f;
            }
            out_counts[i] = take;
        }
    }

    std::mutex mu_;
    int max_neural_slots_ = 4;
    int max_suffix_slots_ = 4;
    int max_tokens_ = 7;
    int32_t strong_suffix_tag = -1;
    bool strong_suffix_all = false;
    int neural_begin_calls = 0;
    int neural_end_calls = 0;
    int last_neural_slot_count = 0;
    int last_verify_row_cap = 0;
    const int32_t* device_draft_ptr = nullptr;
    std::vector<int32_t> reset_slot_calls;
    std::array<int32_t, 64> slot_tag_{};
    std::vector<draft::ProposeSlot> pending_slots_;
};

void test_batch_draft_overlap_cancel_safety() {
    auto expected_tokens = [](int32_t tag, int prompt_len, int count) {
        std::vector<int32_t> out;
        out.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            out.push_back((tag * 10 + prompt_len + i) % 900 + 1);
        }
        return out;
    };

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 0,
                                     .max_neural_spec_slots = 4,
                                     .max_suffix_spec_slots = 4,
                                     .max_spec_verify_rows = 32,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 0, 32});
        runtime.poison_tag = 44;
        runtime.poison_at_pos = 18;
        OverlapTestDrafter drafter(4, 4, 7);
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 128;
        cfg.use_multi_slot_spec = true;
        engine::Loop loop(runtime, &drafter, nullptr, cfg);

        constexpr int k_prompt_len = 16;
        constexpr int k_gen_tokens = 24;
        const std::array<int32_t, 4> tags = {11, 22, 33, 44};
        std::array<std::vector<int32_t>, 4> emitted{};
        std::array<GenerateStats, 4> stats{};
        std::array<bool, 4> threw{};
        std::atomic<int> ready{0};
        std::vector<std::thread> workers;

        for (int idx = 0; idx < 4; ++idx) {
            workers.emplace_back([&, idx] {
                std::vector<int32_t> prompt(static_cast<std::size_t>(k_prompt_len), tags[static_cast<std::size_t>(idx)]);
                std::vector<int32_t> stop_ids;
                if (idx == 2) {
                    const auto ref = expected_tokens(tags[2], k_prompt_len, k_gen_tokens);
                    stop_ids.push_back(ref[5]);
                }
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < 4) std::this_thread::yield();
                try {
                    stats[static_cast<std::size_t>(idx)] = loop.generate(
                        Prompt{.ids = prompt}, k_gen_tokens, Sampling{}, stop_ids,
                        [&, idx](std::span<const int32_t> chunk) -> bool {
                            auto& dst = emitted[static_cast<std::size_t>(idx)];
                            dst.insert(dst.end(), chunk.begin(), chunk.end());
                            if (idx == 1 && dst.size() >= 4) return false;
                            return true;
                        });
                } catch (...) {
                    threw[static_cast<std::size_t>(idx)] = true;
                }
            });
        }
        for (auto& worker : workers) worker.join();
        loop.stop();

        SEPPIA_TEST_CHECK(!threw[0]);
        SEPPIA_TEST_CHECK(!threw[1]);
        SEPPIA_TEST_CHECK(!threw[2]);
        SEPPIA_TEST_CHECK(threw[3]);

        SEPPIA_TEST_CHECK(emitted[0] == expected_tokens(tags[0], k_prompt_len, k_gen_tokens));
        SEPPIA_TEST_EQ(stats[0].finish, FinishReason::length);
        SEPPIA_TEST_EQ(stats[1].finish, FinishReason::cancelled);
        SEPPIA_TEST_CHECK(emitted[1].size() >= 4 && emitted[1].size() < static_cast<std::size_t>(k_gen_tokens));
        SEPPIA_TEST_EQ(stats[2].finish, FinishReason::stop);
        SEPPIA_TEST_EQ(emitted[2].size(), std::size_t{6});
        SEPPIA_TEST_CHECK(emitted[2] == expected_tokens(tags[2], k_prompt_len, 6));
        SEPPIA_TEST_CHECK(runtime.spec_verify_steps > 0);
        SEPPIA_TEST_CHECK(drafter.neural_begin_calls > 0);
        SEPPIA_TEST_CHECK(!drafter.reset_slot_calls.empty());
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 0,
                                     .max_neural_spec_slots = 4,
                                     .max_suffix_spec_slots = 4,
                                     .max_spec_verify_rows = 32,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 0, 32});
        OverlapTestDrafter drafter(4, 4, 7);
        drafter.strong_suffix_all = true;
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 128;
        cfg.use_multi_slot_spec = true;
        engine::Loop loop(runtime, &drafter, nullptr, cfg);

        std::array<std::vector<int32_t>, 2> emitted{};
        std::atomic<int> ready{0};
        std::vector<std::thread> workers;
        for (int idx = 0; idx < 2; ++idx) {
            workers.emplace_back([&, idx] {
                std::vector<int32_t> prompt(16, 60 + idx);
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
                (void)loop.generate(Prompt{.ids = prompt}, 16, Sampling{}, {},
                                    [&, idx](std::span<const int32_t> chunk) {
                                        auto& dst = emitted[static_cast<std::size_t>(idx)];
                                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                                        return true;
                                    });
            });
        }
        for (auto& worker : workers) worker.join();
        loop.stop();
        SEPPIA_TEST_EQ(drafter.neural_begin_calls, 0);
        SEPPIA_TEST_CHECK(runtime.spec_verify_steps > 0);
        SEPPIA_TEST_CHECK(emitted[0] == expected_tokens(60, 16, 16));
        SEPPIA_TEST_CHECK(emitted[1] == expected_tokens(61, 16, 16));
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 6,
                                     .recommended_max_slots = 6,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 2,
                                     .max_neural_spec_slots = 6,
                                     .max_suffix_spec_slots = 0,
                                     .max_spec_verify_rows = 32,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool(models::PoolConfig{
            .max_slots = 6,
            .reserved_kv_pages = 256,
            .initial_kv_pages = 256,
            .checkpoint_slots = 2,
            .max_spec_verify_rows = 32,
        });
        OverlapTestDrafter drafter(6, 0, 5);
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 16;
        cfg.use_multi_slot_spec = true;
        engine::Loop loop(runtime, &drafter, nullptr, cfg);

        std::array<std::vector<int32_t>, 8> emitted{};
        std::array<FinishReason, 8> finishes{};
        std::atomic<int> ready{0};
        std::atomic<bool> burst_synced{false};
        std::vector<std::thread> workers;
        workers.reserve(8);
        for (int idx = 0; idx < 8; ++idx) {
            workers.emplace_back([&, idx] {
                std::vector<int32_t> prompt(16, 80 + idx);
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < 8) std::this_thread::yield();
                const auto stats = loop.generate(
                    Prompt{.ids = prompt}, 64, Sampling{}, {},
                    [&, idx](std::span<const int32_t> chunk) {
                        if (!burst_synced.exchange(true, std::memory_order_acq_rel)) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        }
                        auto& dst = emitted[static_cast<std::size_t>(idx)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
                finishes[static_cast<std::size_t>(idx)] = stats.finish;
            });
        }
        for (auto& worker : workers) worker.join();
        loop.stop();
        SEPPIA_TEST_EQ(runtime.max_observed_active_slots, 6);
        for (int idx = 0; idx < 8; ++idx) {
            SEPPIA_TEST_EQ(static_cast<int>(finishes[static_cast<std::size_t>(idx)]),
                           static_cast<int>(FinishReason::length));
            SEPPIA_TEST_CHECK(emitted[static_cast<std::size_t>(idx)] ==
                              expected_tokens(80 + idx, 16, 64));
        }
    }
}

void test_packed_burst_prefill_scheduling() {
    auto expected_tokens = [](int32_t tag, int prompt_len, int gen_len) {
        std::vector<int32_t> out;
        out.reserve(static_cast<std::size_t>(gen_len));
        for (int g = 0; g < gen_len; ++g) {
            out.push_back((tag * 10 + prompt_len + g) % 900 + 1);
        }
        return out;
    };

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 0,
                                     .packed_prefill_cap_tokens = 128,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 0, 0});

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool worker_release = false;
        engine::LoopHostOps ops{};
        ops.on_worker_start = [&] {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return worker_release; });
        };

        std::atomic<int> submitted_clock{0};
        engine::ClockFn clock = [&] {
            submitted_clock.fetch_add(1, std::memory_order_acq_rel);
            return std::chrono::steady_clock::now();
        };

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, nullptr, cfg, std::move(ops), clock);

        std::vector<std::vector<int32_t>> prompts;
        for (int i = 0; i < 4; ++i) prompts.emplace_back(24, 10 + i);
        std::vector<std::vector<int32_t>> emitted(4);
        std::vector<GenerateStats> stats(4);
        std::vector<std::thread> workers;
        for (int i = 0; i < 4; ++i) {
            workers.emplace_back([&, i] {
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = prompts[static_cast<std::size_t>(i)]}, 8, Sampling{}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
            });
        }
        while (submitted_clock.load(std::memory_order_acquire) < 4) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            worker_release = true;
        }
        gate_cv.notify_all();
        for (auto& w : workers) w.join();
        SEPPIA_TEST_EQ(runtime.prefill_batch_calls, 1);
        SEPPIA_TEST_EQ(runtime.prefill_calls, 0);
        SEPPIA_TEST_EQ(runtime.recorded_batches.size(), std::size_t{1});
        SEPPIA_TEST_EQ(runtime.recorded_batches[0].size(), std::size_t{4});
        for (int i = 0; i < 4; ++i) {
            SEPPIA_TEST_CHECK(emitted[static_cast<std::size_t>(i)] ==
                              expected_tokens(10 + i, 24, 8));
        }
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 0,
                                     .packed_prefill_cap_tokens = 128,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 0, 0});

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool worker_release = false;
        engine::LoopHostOps ops{};
        ops.on_worker_start = [&] {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return worker_release; });
        };

        std::atomic<int> submitted_clock{0};
        engine::ClockFn clock = [&] {
            submitted_clock.fetch_add(1, std::memory_order_acq_rel);
            return std::chrono::steady_clock::now();
        };

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, nullptr, cfg, std::move(ops), clock);

        std::vector<std::vector<int32_t>> prompts;
        prompts.emplace_back(90, 21);
        prompts.emplace_back(90, 22);
        std::vector<std::vector<int32_t>> emitted(2);
        std::vector<GenerateStats> stats(2);
        std::vector<std::thread> workers;
        for (int i = 0; i < 2; ++i) {
            workers.emplace_back([&, i] {
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = prompts[static_cast<std::size_t>(i)]}, 6, Sampling{}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
            });
        }
        while (submitted_clock.load(std::memory_order_acquire) < 2) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            worker_release = true;
        }
        gate_cv.notify_all();
        for (auto& w : workers) w.join();

        SEPPIA_TEST_EQ(runtime.prefill_batch_calls, 1);
        SEPPIA_TEST_EQ(runtime.prefill_calls, 1);
        SEPPIA_TEST_EQ(runtime.recorded_batches.size(), std::size_t{1});
        SEPPIA_TEST_EQ(runtime.recorded_batches[0].size(), std::size_t{2});
        SEPPIA_TEST_EQ(runtime.recorded_batches[0][0].tokens, 90);
        SEPPIA_TEST_CHECK(runtime.recorded_batches[0][0].wants_logits);
        SEPPIA_TEST_EQ(runtime.recorded_batches[0][1].tokens, 38);
        SEPPIA_TEST_CHECK(!runtime.recorded_batches[0][1].wants_logits);
        SEPPIA_TEST_CHECK(emitted[0] == expected_tokens(21, 90, 6));
        SEPPIA_TEST_CHECK(emitted[1] == expected_tokens(22, 90, 6));
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 4,
                                     .packed_prefill_cap_tokens = 128,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.has_vision_override = true;
        runtime.init_batch_pool({4, 256, 256, 4, 0});

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool worker_release = false;
        engine::LoopHostOps ops{};
        ops.on_worker_start = [&] {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return worker_release; });
        };

        std::atomic<int> submitted_clock{0};
        engine::ClockFn clock = [&] {
            submitted_clock.fetch_add(1, std::memory_order_acq_rel);
            return std::chrono::steady_clock::now();
        };

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, nullptr, cfg, std::move(ops), clock);

        auto rgb = std::make_shared<std::vector<uint8_t>>(32u * 32u * 3u, 128u);
        std::vector<std::vector<int32_t>> prompts;
        prompts.emplace_back(40, 31);
        prompts[0][8] = -1;
        prompts.emplace_back(80, 32);
        prompts.emplace_back(24, 33);
        std::vector<std::vector<PromptImage>> imgs(3);
        imgs[0].push_back(PromptImage{8, 32, 32, rgb});
        std::vector<std::array<int, 4>> splits(3, std::array<int, 4>{0, 0, 0, 0});
        splits[1][0] = 64;
        std::vector<int> split_counts{0, 1, 0};

        std::vector<std::vector<int32_t>> emitted(3);
        std::vector<GenerateStats> stats(3);
        std::vector<std::thread> workers;
        for (int i = 0; i < 3; ++i) {
            workers.emplace_back([&, i] {
                Prompt p{};
                p.ids = prompts[static_cast<std::size_t>(i)];
                p.images = imgs[static_cast<std::size_t>(i)];
                p.checkpoint_splits = splits[static_cast<std::size_t>(i)];
                p.checkpoint_split_count = split_counts[static_cast<std::size_t>(i)];
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    p, 6, Sampling{}, {}, [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
            });
        }
        while (submitted_clock.load(std::memory_order_acquire) < 3) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            worker_release = true;
        }
        gate_cv.notify_all();
        for (auto& w : workers) w.join();

        SEPPIA_TEST_CHECK(runtime.prefill_batch_calls >= 1);
        SEPPIA_TEST_CHECK(runtime.prefill_calls >= 1);
        SEPPIA_TEST_CHECK(runtime.copy_slot_calls >= 1);
        bool saw_truncated_split = false;
        for (const auto& batch : runtime.recorded_batches) {
            for (const auto& item : batch) {
                if (item.tokens == 64 && !item.wants_logits) saw_truncated_split = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_truncated_split);
        SEPPIA_TEST_CHECK(emitted[0] == expected_tokens(31, 40, 6));
        SEPPIA_TEST_CHECK(emitted[1] == expected_tokens(32, 80, 6));
        SEPPIA_TEST_CHECK(emitted[2] == expected_tokens(33, 24, 6));
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 0,
                                     .packed_prefill_cap_tokens = 128,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 0, 0});

        std::atomic<bool> leader_decoding{false};
        std::mutex decode_mu;
        std::condition_variable decode_cv;
        bool release_decode = false;
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        cfg.itl_target_ms = 50;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        std::vector<int32_t> leader_out;
        std::thread t_leader([&] {
            std::vector<int32_t> prompt(32, 40);
            (void)loop.generate(Prompt{.ids = prompt}, 12, Sampling{}, {},
                                [&](std::span<const int32_t> chunk) {
                                    leader_out.insert(leader_out.end(), chunk.begin(), chunk.end());
                                    if (leader_out.size() == 1) {
                                        leader_decoding.store(true, std::memory_order_release);
                                        std::unique_lock<std::mutex> lk(decode_mu);
                                        decode_cv.wait(lk, [&] { return release_decode; });
                                    }
                                    return true;
                                });
        });
        while (!leader_decoding.load(std::memory_order_acquire)) std::this_thread::yield();

        std::vector<std::vector<int32_t>> arrival_prompts;
        arrival_prompts.emplace_back(32, 41);
        arrival_prompts.emplace_back(32, 42);
        std::vector<std::vector<int32_t>> arrival_out(2);
        std::vector<GenerateStats> arrival_stats(2);
        std::atomic<int> arrived{0};
        std::vector<std::thread> t_arrivals;
        for (int i = 0; i < 2; ++i) {
            t_arrivals.emplace_back([&, i] {
                arrived.fetch_add(1, std::memory_order_acq_rel);
                arrival_stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = arrival_prompts[static_cast<std::size_t>(i)]}, 6, Sampling{}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = arrival_out[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
            });
        }
        while (arrived.load(std::memory_order_acquire) < 2) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        {
            std::lock_guard<std::mutex> lk(decode_mu);
            release_decode = true;
        }
        decode_cv.notify_all();
        t_leader.join();
        for (auto& t : t_arrivals) t.join();

        SEPPIA_TEST_CHECK(runtime.prefill_batch_calls >= 1);
        bool saw_non_zero_slot_pack = false;
        for (const auto& batch : runtime.recorded_batches) {
            if (batch.size() == 2 && batch[0].slot_id != 0 && batch[1].slot_id != 0) {
                saw_non_zero_slot_pack = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_non_zero_slot_pack);
        SEPPIA_TEST_CHECK(leader_out == expected_tokens(40, 32, 12));
        SEPPIA_TEST_CHECK(arrival_out[0] == expected_tokens(41, 32, 6));
        SEPPIA_TEST_CHECK(arrival_out[1] == expected_tokens(42, 32, 6));
    }
}

void test_packed_burst_midburst_cancel_and_kv_pressure() {
    auto expected_tokens = [](int32_t tag, int prompt_len, int gen_len) {
        std::vector<int32_t> out;
        out.reserve(static_cast<std::size_t>(gen_len));
        for (int g = 0; g < gen_len; ++g) {
            out.push_back((tag * 10 + prompt_len + g) % 900 + 1);
        }
        return out;
    };

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 4,
                                     .packed_prefill_cap_tokens = 128,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 4, 0});

        std::atomic<uint8_t> cancel_mid_flag{0};
        std::atomic<int32_t> cancelled_slot{-1};
        runtime.on_prefill_batch = [&](std::span<const models::PrefillRequest> reqs,
                                       std::span<models::PrefillResult>) {
            for (const models::PrefillRequest& req : reqs) {
                if (!req.tokens.empty() && req.tokens[0] == 52) {
                    cancelled_slot.store(req.slot_id, std::memory_order_release);
                    cancel_mid_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                          std::memory_order_release);
                }
            }
        };

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool worker_release = false;
        engine::LoopHostOps ops{};
        ops.on_worker_start = [&] {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return worker_release; });
        };

        std::atomic<int> submitted_clock{0};
        engine::ClockFn clock = [&] {
            submitted_clock.fetch_add(1, std::memory_order_acq_rel);
            return std::chrono::steady_clock::now();
        };

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, nullptr, cfg, std::move(ops), clock);

        std::array<std::vector<int32_t>, 3> emitted{};
        std::array<GenerateStats, 3> stats{};
        std::atomic<int> on_prefill_mid_calls{0};
        std::vector<std::thread> workers;
        for (int i = 0; i < 3; ++i) {
            workers.emplace_back([&, i] {
                std::vector<int32_t> prompt(32, 51 + i);
                CancelToken tok = (i == 1) ? CancelToken{&cancel_mid_flag} : CancelToken{};
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = prompt}, 6, Sampling{}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    },
                    tok,
                    [&, i](int, int) {
                        if (i == 1) on_prefill_mid_calls.fetch_add(1, std::memory_order_acq_rel);
                    });
            });
        }
        while (submitted_clock.load(std::memory_order_acquire) < 3) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            worker_release = true;
        }
        gate_cv.notify_all();
        for (auto& w : workers) w.join();

        SEPPIA_TEST_EQ(runtime.prefill_batch_calls, 1);
        SEPPIA_TEST_EQ(static_cast<int>(stats[1].finish), static_cast<int>(FinishReason::cancelled));
        SEPPIA_TEST_EQ(on_prefill_mid_calls.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_CHECK(emitted[1].empty());
        const int32_t cslot = cancelled_slot.load(std::memory_order_acquire);
        SEPPIA_TEST_CHECK(cslot >= 0);
        for (int32_t sampled_id : runtime.sampled_slots) {
            SEPPIA_TEST_CHECK(sampled_id != cslot);
        }
        SEPPIA_TEST_CHECK(emitted[0] == expected_tokens(51, 32, 6));
        SEPPIA_TEST_CHECK(emitted[2] == expected_tokens(53, 32, 6));
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 28,
                                     .mapped_kv_pages = 28,
                                     .checkpoint_slots = 0,
                                     .packed_prefill_cap_tokens = 512,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 28, 28, 0, 0});

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool worker_release = false;
        engine::LoopHostOps ops{};
        ops.on_worker_start = [&] {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return worker_release; });
        };

        std::atomic<int> submitted_clock{0};
        engine::ClockFn clock = [&] {
            submitted_clock.fetch_add(1, std::memory_order_acq_rel);
            return std::chrono::steady_clock::now();
        };

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 512;
        engine::Loop loop(runtime, nullptr, nullptr, cfg, std::move(ops), clock);

        std::array<std::vector<int32_t>, 3> emitted{};
        std::array<GenerateStats, 3> stats{};
        std::vector<std::thread> workers;
        for (int i = 0; i < 3; ++i) {
            workers.emplace_back([&, i] {
                std::vector<int32_t> prompt(160, 71 + i);
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = prompt}, 4, Sampling{}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
            });
        }
        while (submitted_clock.load(std::memory_order_acquire) < 3) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            worker_release = true;
        }
        gate_cv.notify_all();
        for (auto& w : workers) w.join();

        SEPPIA_TEST_CHECK(runtime.prefill_calls >= 1);
        for (int i = 0; i < 3; ++i) {
            SEPPIA_TEST_EQ(static_cast<int>(stats[static_cast<std::size_t>(i)].finish),
                           static_cast<int>(FinishReason::length));
            SEPPIA_TEST_CHECK(emitted[static_cast<std::size_t>(i)] ==
                              expected_tokens(71 + i, 160, 4));
        }
        loop.clear_caches();
        const KvPoolStats ks = loop.kv_pool().stats();
        SEPPIA_TEST_EQ(ks.active_slots, 0);
        SEPPIA_TEST_EQ(ks.free_pages, ks.mapped_pages);
    }
}

void test_loop_constrained_slot_disables_batch_draft() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;
    spec.max_neural_spec_slots = 4;
    spec.max_suffix_spec_slots = 4;
    spec.max_spec_verify_rows = 20;

    FakeBatchRuntime runtime(spec);
    runtime.prefill_delay_ms = 2;
    runtime.init_batch_pool({4, 128, 128, 0, 20});
    FakeMultiSlotDrafter drafter;
    drafter.init_slots(4, 4, nullptr);
    runtime.bind_drafter(&drafter);

    std::atomic<int> bitmask_with_draft{0};
    std::atomic<int> bitmask_steps{0};
    std::atomic<int> unmasked_draft_steps{0};
    runtime.on_step_batch = [&](const models::BatchRequest& req) {
        for (int i = 0; i < req.active_slots; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            if (req.sampling[ui].has_bitmask) {
                bitmask_steps.fetch_add(1, std::memory_order_relaxed);
                if (req.slots[ui].draft_tokens > 0) {
                    bitmask_with_draft.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (req.slots[ui].draft_tokens > 0) {
                unmasked_draft_steps.fetch_add(1, std::memory_order_relaxed);
            }
        }
    };

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    engine::Loop loop(runtime, &drafter, nullptr, cfg);

    auto tc = std::make_shared<DormantThresholdConstraint>();
    tc->active = true;

    std::thread t_constrained([&] {
        std::vector<int32_t> ids(32, 21);
        Sampling s{};
        s.temperature = 0.0f;
        s.constraint = tc;
        const GenerateStats st = loop.generate(
            Prompt{.ids = ids}, 12, s, {}, [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st.generated_tokens, 12);
    });
    std::thread t_free([&] {
        std::vector<int32_t> ids(32, 42);
        Sampling s{};
        s.temperature = 0.0f;
        const GenerateStats st = loop.generate(
            Prompt{.ids = ids}, 12, s, {}, [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st.generated_tokens, 12);
    });
    t_constrained.join();
    t_free.join();

    SEPPIA_TEST_CHECK(bitmask_steps.load() >= 1);
    SEPPIA_TEST_EQ(bitmask_with_draft.load(), 0);
    SEPPIA_TEST_CHECK(unmasked_draft_steps.load() >= 1);
    SEPPIA_TEST_EQ(runtime.prefill_calls, 2);
}

class FakeForcedCloseConstraint final : public TokenConstraint {
  public:
    FakeForcedCloseConstraint(int budget_tokens, std::vector<int32_t> forced_seq)
        : budget_tokens_(budget_tokens), forced_seq_(std::move(forced_seq)) {}

    bool is_active() const noexcept override { return phase_ == 1; }
    bool may_activate_mid_round() const noexcept override {
        return phase_ == 0 && (budget_tokens_ - think_count_) <= 64;
    }
    int remaining_before_forced_close() const noexcept override {
        return phase_ == 0 ? std::max(0, budget_tokens_ - think_count_) : -1;
    }
    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        if (phase_ == 1 && force_pos_ < forced_seq_.size()) {
            return std::span<const int32_t>(forced_seq_.data() + force_pos_,
                                            forced_seq_.size() - force_pos_);
        }
        return {};
    }
    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        if (phase_ != 1) return false;
        std::fill_n(dst_words, word_count, 0u);
        const int32_t allowed = forced_seq_[force_pos_];
        dst_words[static_cast<std::size_t>(allowed >> 5)] |= (uint32_t{1} << (allowed & 31));
        return true;
    }
    bool try_accept(int32_t token) override {
        if (phase_ == 1) {
            if (token != forced_seq_[force_pos_]) return false;
            history_.push_back({phase_, think_count_, force_pos_});
            ++force_pos_;
            if (force_pos_ >= forced_seq_.size()) phase_ = 2;
            return true;
        }
        history_.push_back({phase_, think_count_, force_pos_});
        if (phase_ == 0) {
            ++think_count_;
            if (think_count_ >= budget_tokens_) {
                phase_ = 1;
                force_pos_ = 0;
            }
        }
        return true;
    }
    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_TEST_CHECK(ok);
    }
    int checkpoint() const override { return static_cast<int>(history_.size()); }
    void rollback_to(int mark) override {
        if (mark == static_cast<int>(history_.size())) return;
        const Step& s = history_[static_cast<std::size_t>(mark)];
        phase_ = s.phase;
        think_count_ = s.think_count;
        force_pos_ = s.force_pos;
        history_.resize(static_cast<std::size_t>(mark));
    }

  private:
    struct Step {
        int phase = 0;
        int think_count = 0;
        std::size_t force_pos = 0;
    };
    int budget_tokens_ = 0;
    std::vector<int32_t> forced_seq_;
    int phase_ = 0;
    int think_count_ = 0;
    std::size_t force_pos_ = 0;
    std::vector<Step> history_;
};

void test_thinking_budget_single_step_close_no_slot_nuke() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 256;
    spec.max_neural_spec_slots = 4;
    spec.max_spec_verify_rows = 32;
    spec.packed_prefill_cap_tokens = 128;

    FakeBatchRuntime runtime(spec, 2048);
    runtime.prefill_delay_ms = 2;
    runtime.init_batch_pool({4, 256, 256, 0, 32});
    FakeMultiSlotDrafter drafter;
    drafter.init_slots(4, 4, nullptr);
    runtime.bind_drafter(&drafter);
    std::atomic<int> bitmask_decode_steps{0};
    std::atomic<int> zero_start_prefills{0};
    std::atomic<int> incremental_close_prefills{0};
    runtime.on_prefill = [&](const models::PrefillRequest& req) {
        if (req.start_pos == 0) ++zero_start_prefills;
        else ++incremental_close_prefills;
    };
    runtime.on_prefill_batch = [&](std::span<const models::PrefillRequest> reqs,
                                   std::span<models::PrefillResult>) {
        for (const auto& req : reqs) {
            if (req.start_pos == 0) ++zero_start_prefills;
            else ++incremental_close_prefills;
        }
    };
    runtime.on_step_batch = [&](const models::BatchRequest& req) {
        if (req.bitmasks_host != nullptr) ++bitmask_decode_steps;
    };

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    engine::Loop loop(runtime, &drafter, nullptr, cfg);

    const std::vector<int32_t> close_seq = {701, 702, 703, 704, 705};
    std::vector<int32_t> emitted_a;
    std::vector<int32_t> emitted_b;

    auto run_one = [&](int32_t tag, std::vector<int32_t>& out) {
        std::vector<int32_t> ids(24, tag);
        Sampling s{};
        s.temperature = 0.0f;
        s.constraint = std::make_shared<FakeForcedCloseConstraint>(5, close_seq);
        const GenerateStats st = loop.generate(
            Prompt{.ids = ids}, 14, s, {}, [&](std::span<const int32_t> chunk) {
                out.insert(out.end(), chunk.begin(), chunk.end());
                return true;
            });
        SEPPIA_TEST_EQ(st.generated_tokens, 14);
    };

    std::thread ta([&] { run_one(11, emitted_a); });
    std::thread tb([&] { run_one(22, emitted_b); });
    ta.join();
    tb.join();

    SEPPIA_TEST_EQ(zero_start_prefills.load(), 2);
    SEPPIA_TEST_EQ(incremental_close_prefills.load(), 2);
    SEPPIA_TEST_EQ(bitmask_decode_steps.load(), 0);
    for (const auto& emitted : {emitted_a, emitted_b}) {
        SEPPIA_TEST_EQ(emitted.size(), std::size_t{14});
        for (std::size_t i = 0; i < close_seq.size(); ++i) {
            SEPPIA_TEST_EQ(emitted[5 + i], close_seq[i]);
        }
    }

    int32_t dummy_dev_tok = 0;
    models::BatchSpec dev_spec = spec;
    dev_spec.supports_device_drafts = true;
    FakeBatchRuntime dev_rt(dev_spec, 2048);
    dev_rt.prefill_delay_ms = 2;
    dev_rt.init_batch_pool({4, 256, 256, 0, 32});
    OverlapTestDrafter dev_drafter(4, 0, 4);
    dev_drafter.device_draft_ptr = &dummy_dev_tok;
    dev_rt.bind_drafter(&dev_drafter);
    std::atomic<int> dev_zero_prefills{0};
    std::atomic<int> dev_inc_prefills{0};
    std::atomic<int> dev_overshoot_drafts{0};
    dev_rt.on_prefill = [&](const models::PrefillRequest& req) {
        if (req.start_pos == 0) ++dev_zero_prefills;
        else ++dev_inc_prefills;
    };
    dev_rt.on_prefill_batch = [&](std::span<const models::PrefillRequest> reqs,
                                  std::span<models::PrefillResult>) {
        for (const auto& req : reqs) {
            if (req.start_pos == 0) ++dev_zero_prefills;
            else ++dev_inc_prefills;
        }
    };
    dev_rt.on_step_batch = [&](const models::BatchRequest& req) {
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& si = req.slots[static_cast<std::size_t>(b)];
            const int gen_so_far = si.seq_tokens - 23;
            if (gen_so_far >= 1 && gen_so_far <= 5 && gen_so_far + 1 + si.draft_tokens > 6) {
                ++dev_overshoot_drafts;
            }
        }
    };
    engine::Loop dev_loop(dev_rt, &dev_drafter, nullptr, cfg);
    std::vector<int32_t> dev_a;
    std::vector<int32_t> dev_b;
    auto run_dev = [&](int32_t tag, std::vector<int32_t>& out) {
        std::vector<int32_t> ids(24, tag);
        Sampling s{};
        s.temperature = 0.0f;
        s.constraint = std::make_shared<FakeForcedCloseConstraint>(5, close_seq);
        const GenerateStats st = dev_loop.generate(
            Prompt{.ids = ids}, 14, s, {}, [&](std::span<const int32_t> chunk) {
                out.insert(out.end(), chunk.begin(), chunk.end());
                return true;
            });
        SEPPIA_TEST_EQ(st.generated_tokens, 14);
    };
    std::thread dt_a([&] { run_dev(11, dev_a); });
    std::thread dt_b([&] { run_dev(22, dev_b); });
    dt_a.join();
    dt_b.join();
    SEPPIA_TEST_EQ(dev_zero_prefills.load(), 2);
    SEPPIA_TEST_EQ(dev_inc_prefills.load(), 2);
    SEPPIA_TEST_EQ(dev_overshoot_drafts.load(), 0);
    SEPPIA_TEST_CHECK(dev_rt.spec_verify_steps > 0);
    for (const auto& emitted : {dev_a, dev_b}) {
        SEPPIA_TEST_EQ(emitted.size(), std::size_t{14});
        for (std::size_t i = 0; i < close_seq.size(); ++i) {
            SEPPIA_TEST_EQ(emitted[5 + i], close_seq[i]);
        }
    }
}

void test_vram_budget_post_load_pool_cap_sweep() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_os_floor = 550u * k_mib;
    constexpr std::size_t k_finalize_reserve = 384u * k_mib;
    constexpr int k_ctx = 65536;

    const models::BatchSpec spec = make_qwen4_capability_spec();
    const draft::SlotCaps draft_caps{8, 0, 10u * k_mib};

    struct BudgetCase {
        std::size_t initial_free_mib;
        std::size_t weights_mib;
        std::size_t budget_gib;
    };
    const std::array<BudgetCase, 5> cases{{
        {13824, 9011, 11},
        {23552, 9011, 11},
        {23552, 12288, 16},
        {31744, 18432, 24},
        {96256, 20480, 32},
    }};
    for (const BudgetCase& c : cases) {
        const std::size_t initial_free = c.initial_free_mib * k_mib;
        const std::size_t weights = c.weights_mib * k_mib;
        const std::size_t budget = c.budget_gib * k_gib;
        const std::size_t effective_floor =
            vram::effective_floor_bytes(k_os_floor, initial_free, budget);
        const std::size_t free_before_pool = vram::sat_sub(initial_free, weights);

        plan::PoolPlanInput in{};
        in.spec = spec;
        in.draft_caps = draft_caps;
        in.requested_max_batch_slots = 0;
        in.target_ctx_tokens = k_ctx;
        in.free_vram_bytes = free_before_pool;
        in.vram_reserve_bytes = vram::sat_add(effective_floor, k_finalize_reserve);
        in.kv_grow = true;
        in.use_multi_slot_spec = true;

        const plan::PoolPlanResult res = plan::pool(in);
        const std::size_t pool_kv =
            static_cast<std::size_t>(res.pool.initial_kv_pages) * spec.kv_page_bytes;
        const std::size_t pool_slots =
            static_cast<std::size_t>(res.pool.max_slots - 1) * spec.slot_state_bytes;
        const std::size_t pool_verify =
            static_cast<std::size_t>(res.pool.max_spec_verify_rows) * spec.spec_verify_row_bytes;
        const std::size_t pool_ckpt =
            static_cast<std::size_t>(res.pool.checkpoint_slots) * spec.checkpoint_bytes;
        const std::size_t pool_neural =
            res.fitted_neural_slots > 1
                ? static_cast<std::size_t>(res.fitted_neural_slots - 1) * draft_caps.neural_slot_bytes
                : 0;
        const std::size_t pool_total =
            pool_kv + pool_slots + pool_verify + pool_ckpt + pool_neural;
        const std::size_t total_process_vram =
            weights + pool_total + k_finalize_reserve + vram::k_ctx_overhead_bytes;
        SEPPIA_TEST_CHECK(total_process_vram <= budget);
    }
}

void test_loop_namespace_isolation_matrix() {
    constexpr uint64_t k_ns_empty = 0ULL;
    constexpr uint64_t k_ns_alpha = 0x1111222233334444ULL;
    constexpr uint64_t k_ns_beta = 0x5555666677778888ULL;

    std::vector<int32_t> base_prompt(48);
    for (int i = 0; i < 48; ++i) base_prompt[static_cast<std::size_t>(i)] = 100 + i;
    std::vector<int32_t> follow_prompt = base_prompt;
    follow_prompt.push_back(999);
    const auto sink = [](std::span<const int32_t>) { return true; };

    for (tier::CacheIsolation mode :
         {tier::CacheIsolation::global, tier::CacheIsolation::tenant, tier::CacheIsolation::off}) {
        test::TempDir tmp(std::string("loop_ns_matrix_") + std::string(tier::name_of(mode)));
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 64;
        spec.checkpoint_slots = 2;

        tier::Fingerprint fp{};
        fp.model_hash = 0x12345678ULL;
        fp.kv_format = kv::Format::fp8;
        auto store = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 64, 64, 2, 0});
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& id_out) {
            std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x2A});
            const auto id = store->park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            id_out = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>) {
            std::vector<std::byte> blob(pids.size() * 64u);
            return store->restore_bytes(id, blob);
        };

        const engine::LoopConfig cfg{.prefill_chunk_tokens = 64,
                                     .min_park_tokens = 32,
                                     .cache_isolation = mode};
        engine::Loop loop(runtime, nullptr, store.get(), cfg, ops);
        const bool expect_reuse = (mode != tier::CacheIsolation::off);

        const GenerateStats s_a1 = loop.generate(
            Prompt{.ids = base_prompt, .tenant_ns = k_ns_alpha}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s_a1.reused_tokens, 0);

        const GenerateStats s_b1 = loop.generate(
            Prompt{.ids = follow_prompt, .tenant_ns = k_ns_beta}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s_b1.reused_tokens, 0);
        SEPPIA_TEST_CHECK(s_b1.reuse == ReuseMode::none);

        const GenerateStats s_g1 = loop.generate(
            Prompt{.ids = follow_prompt, .tenant_ns = k_ns_empty}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s_g1.reused_tokens, 0);
        SEPPIA_TEST_CHECK(s_g1.reuse == ReuseMode::none);

        const GenerateStats s_a2 = loop.generate(
            Prompt{.ids = follow_prompt, .tenant_ns = k_ns_alpha}, 2, Sampling{}, {}, sink);
        const GenerateStats s_b2 = loop.generate(
            Prompt{.ids = follow_prompt, .tenant_ns = k_ns_beta}, 2, Sampling{}, {}, sink);
        const GenerateStats s_g2 = loop.generate(
            Prompt{.ids = follow_prompt, .tenant_ns = k_ns_empty}, 2, Sampling{}, {}, sink);

        if (expect_reuse) {
            SEPPIA_TEST_CHECK(s_a2.reused_tokens >= 48);
            SEPPIA_TEST_CHECK(s_a2.reuse != ReuseMode::none);
            SEPPIA_TEST_CHECK(s_b2.reused_tokens >= 48);
            SEPPIA_TEST_CHECK(s_b2.reuse != ReuseMode::none);
            SEPPIA_TEST_CHECK(s_g2.reused_tokens >= 48);
            SEPPIA_TEST_CHECK(s_g2.reuse != ReuseMode::none);
        } else {
            SEPPIA_TEST_EQ(s_a2.reused_tokens, 0);
            SEPPIA_TEST_CHECK(s_a2.reuse == ReuseMode::none);
            SEPPIA_TEST_EQ(s_b2.reused_tokens, 0);
            SEPPIA_TEST_CHECK(s_b2.reuse == ReuseMode::none);
            SEPPIA_TEST_EQ(s_g2.reused_tokens, 0);
            SEPPIA_TEST_CHECK(s_g2.reuse == ReuseMode::none);
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("engine_loop", [] {
        test_select_head_path_crossover();
        test_plan_pure_functions();
        test_plan_pool_24g_and_32g_qwen4_footprints();
        test_init_runtime_pool_single_shot_no_poison();
        test_loop_concurrent_c8_and_spec_verify();
        test_loop_slot_error_isolation_and_preemption();
        test_loop_checkpoint_warm_and_clear_caches();
        test_loop_sequential_shared_prefix_solo_and_paged_spec();
        test_loop_dormant_constraint_and_idle_slot0_extend();
        test_loop_3tier_warm_bg_park_force_park_and_restart();
        test_loop_min_checkpoint_gate();
        test_loop_host_ram_demotion_and_no_periodic_thrash();
        test_batch_draft_overlap_cancel_safety();
        test_packed_burst_prefill_scheduling();
        test_packed_burst_midburst_cancel_and_kv_pressure();
        test_loop_constrained_slot_disables_batch_draft();
        test_thinking_budget_single_step_close_no_slot_nuke();
        test_vram_budget_post_load_pool_cap_sweep();
        test_loop_namespace_isolation_matrix();
    });
}
