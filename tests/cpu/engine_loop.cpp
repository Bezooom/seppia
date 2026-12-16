#include "engine/loop.h"
#include "engine/plan.h"
#include "models/common/head_policy.h"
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
    bool has_vision() const noexcept override { return false; }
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

    models::PrefillResult prefill(const models::PrefillRequest& req,
                                  draft::Drafter* drafter) override {
        ++prefill_calls;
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

    models::SlotSampleResult sample_slot_logits(int32_t slot_id,
                                                const models::SlotSampling& /*sampling*/,
                                                const uint32_t* /*bitmask_host*/,
                                                int /*bitmask_stride_words*/) override {
        const auto& st = slot_state_[static_cast<std::size_t>(slot_id)];
        if (poison_tag != 0 && st.tag == poison_tag) {
            return models::SlotSampleResult{-1, models::SlotError::invalid_logits, std::nullopt};
        }
        const int32_t tok = (st.tag * 10 + st.pos) % 900 + 1;
        return models::SlotSampleResult{tok, models::SlotError::none, std::nullopt};
    }

    models::BatchResult step_batch(const models::BatchRequest& req) override {
        ++batch_steps;
        if (req.active_slots > max_observed_active_slots) {
            max_observed_active_slots = req.active_slots;
        }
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
                    const int32_t draft_tok =
                        req.draft_token_ids[static_cast<std::size_t>(draft_base + r)];
                    if (draft_tok != next_tok) break;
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
                                      const Sampling&, std::span<const int32_t>, draft::Drafter&,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                      CancelToken cancel, std::span<const int32_t>,
                                      const models::SpecRoundHook* hook) override {
        models::SpecStats st{};
        auto& s0 = slot_state_[0];
        int pos = start_pos;
        int gen = 0;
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
                batch.push_back((s0.tag * 10 + pos + k) % 900 + 1);
            }
            const bool keep = on_tokens(batch);
            pos += step;
            gen += step;
            s0.pos = pos;
            st.generated_tokens = gen;
            st.accepted_tokens += step - 1;
            ++st.rounds;
            if (hook != nullptr && hook->after_round && !hook->after_round(pos, batch)) {
                break;
            }
            if (!keep) {
                st.finish = FinishReason::cancelled;
                break;
            }
        }
        if (gen >= max_new_tokens && st.finish == FinishReason::stop) {
            st.finish = FinishReason::length;
        }
        return st;
    }
    void copy_logits_to_host(const float*, std::span<float> out) const override {
        std::fill(out.begin(), out.end(), 0.0f);
    }

    int32_t poison_tag = 0;
    int poison_at_pos = 0;
    int prefill_delay_ms = 0;
    int prefill_calls = 0;
    int batch_steps = 0;
    int spec_verify_steps = 0;
    int copy_slot_calls = 0;
    int max_observed_active_slots = 0;
    int init_batch_pool_calls = 0;
    std::size_t finalize_reserve_override = 0;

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
        SEPPIA_TEST_CHECK(snaps.load() >= 1);
        SEPPIA_TEST_CHECK(loop.force_park_to_disk() >= 2);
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
        SEPPIA_TEST_CHECK(restores.load() >= 1);
        SEPPIA_TEST_EQ(
            loop.generate(Prompt{.ids = q_warm, .tenant_ns = 999}, 2, Sampling{}, {}, sink).reused_tokens,
            0);

        std::vector<int32_t> q_turn = turn_prompt;
        q_turn.push_back(777);
        const GenerateStats st =
            loop.generate(Prompt{.ids = q_turn, .tenant_ns = 202}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(st.reused_tokens, 48);
        SEPPIA_TEST_CHECK(st.reuse == ReuseMode::parked);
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
    });
}
