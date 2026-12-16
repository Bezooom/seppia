#include "engine/session.h"
#include "models/common/head_policy.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace seppia;

class StubRuntime final : public models::ModelRuntime {
  public:
    explicit StubRuntime(int max_ctx = 4096) : max_ctx_(max_ctx) {}

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0x1234ULL; }
    std::string_view family_name() const noexcept override { return "stub"; }
    int vocab_size() const noexcept override { return 32000; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    kv::Format kv_format() const noexcept override { return kv::Format::fp8; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return false; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return {}; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter*) override {}
    void finalize_ctx_and_graphs(int) override {}
    void reset_state() override {
        ++reset_calls;
        live_tokens.clear();
    }
    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return &dummy_logit_; }
    const float* run_step_eager(int) override { return &dummy_logit_; }
    void run_greedy_step1() override {}
    const float* decode_logits(int32_t, int) override { return &dummy_logit_; }

    models::PrefillResult prefill(const models::PrefillRequest& req, draft::Drafter*) override {
        ++prefill_calls;
        prefill_spans.emplace_back(req.start_pos, static_cast<int>(req.tokens.size()));
        if (req.cancel.is_requested()) return {nullptr, 0, true};
        if (req.start_pos < static_cast<int>(live_tokens.size())) {
            live_tokens.resize(static_cast<std::size_t>(req.start_pos));
        }
        live_tokens.insert(live_tokens.end(), req.tokens.begin(), req.tokens.end());
        return {&dummy_logit_, static_cast<int>(req.tokens.size()), false};
    }

    models::SpecStats run_plain_decode(const float*, int, int, const Sampling&,
                                       std::span<const int32_t>,
                                       const std::function<bool(std::span<const int32_t>)>&,
                                       CancelToken, std::span<const int32_t>,
                                       const std::function<void(std::span<const TokenLogprob>)>&) override {
        return {};
    }

    models::SpecStats run_spec_decode(const float*, int, int, const Sampling&,
                                      std::span<const int32_t>, draft::Drafter&,
                                      const std::function<bool(std::span<const int32_t>)>&,
                                      CancelToken, std::span<const int32_t>) override {
        return {};
    }

    std::size_t checkpoint_bytes() const noexcept override { return 64; }
    std::size_t full_rows_bytes(int tokens) const noexcept override {
        return static_cast<std::size_t>(tokens) * 16u;
    }
    void save_device_checkpoint() override {
        ++save_ckpt_calls;
        ckpt_tokens = live_tokens;
    }
    void sync_draft_checkpoint() override { ++sync_draft_calls; }
    void restore_device_checkpoint() override {
        ++restore_ckpt_calls;
        live_tokens = ckpt_tokens;
    }
    std::vector<int32_t> checkpoint_metadata() const override {
        return {static_cast<int32_t>(ckpt_tokens.size())};
    }
    bool can_adopt_device_checkpoint(std::span<const int32_t> metadata,
                                     std::span<const int32_t> tokens) const override {
        return allow_adopt && metadata.size() == 1 &&
               metadata[0] == static_cast<int32_t>(tokens.size());
    }
    bool adopt_device_checkpoint(std::span<const int32_t> metadata,
                                 std::span<const int32_t> tokens) override {
        if (!can_adopt_device_checkpoint(metadata, tokens)) return false;
        ckpt_tokens.assign(tokens.begin(), tokens.end());
        return true;
    }
    std::vector<ConstDeviceSpan> park_read_spans(int tokens) const override {
        const std::size_t bytes = static_cast<std::size_t>(tokens) * 16u;
        return {ConstDeviceSpan{buf_.data(), bytes, 1, bytes}};
    }
    std::vector<DeviceSpan> park_write_spans(int tokens) override {
        const std::size_t bytes = static_cast<std::size_t>(tokens) * 16u;
        return {DeviceSpan{buf_.data(), bytes, 1, bytes}};
    }
    const float* checkpoint_logits_dev() const noexcept override { return &ckpt_logit_; }
    void copy_logits_to_host(const float*, std::span<float>) const override {}

    int prefill_calls = 0;
    int reset_calls = 0;
    int save_ckpt_calls = 0;
    int restore_ckpt_calls = 0;
    int sync_draft_calls = 0;
    bool allow_adopt = true;
    std::vector<int32_t> live_tokens;
    std::vector<int32_t> ckpt_tokens;
    std::vector<std::pair<int, int>> prefill_spans;

  private:
    int max_ctx_ = 4096;
    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    float dummy_logit_ = 1.0f;
    float ckpt_logit_ = 2.0f;
    std::array<std::byte, 64> buf_{};
};

class StubDrafter final : public draft::Drafter {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return 7; }
    uint64_t fingerprint_hash() const noexcept override { return 0xABCDULL; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {
        ++reset_calls;
        ctx_.clear();
    }
    void note_prompt(std::span<const int32_t> tokens, const uint16_t*, int, Stream) override {
        ctx_.assign(tokens.begin(), tokens.end());
    }
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override { ++save_calls; }
    void restore_checkpoint(Stream) override { ++restore_calls; }
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return {ConstDeviceSpan{buf_.data(), 32u, 1, 32u}};
    }
    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return {DeviceSpan{buf_.data(), 32u, 1, 32u}};
    }
    std::span<const int32_t> context_tokens() const noexcept override { return ctx_; }
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream) override {
        ctx_.assign(ctx_tokens.begin(), ctx_tokens.end());
        return true;
    }

    int reset_calls = 0;
    int save_calls = 0;
    int restore_calls = 0;

  private:
    std::vector<int32_t> ctx_;
    std::array<std::byte, 32> buf_{};
};

class SpyStore final : public tier::Store {
  public:
    tier::Kind kind() const noexcept override { return tier::Kind::host_ram; }

    std::optional<tier::PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                                 uint64_t tenant_ns = 0) const override {
        std::optional<tier::PrefixMatch> best;
        for (const auto& [id, meta] : entries_) {
            if (meta->entry.tenant_ns != tenant_ns) continue;
            const auto& toks = meta->entry.tokens;
            if (static_cast<int>(toks.size()) < min_tokens || toks.size() > prompt.size()) continue;
            if (!std::equal(toks.begin(), toks.end(), prompt.begin())) continue;
            if (!best.has_value() || static_cast<int>(toks.size()) > best->matched_tokens) {
                best = tier::PrefixMatch{id, static_cast<int>(toks.size()), tier::Location::host_ram};
            }
        }
        return best;
    }

    std::shared_ptr<const tier::Meta> meta(uint64_t id) const override {
        const auto it = entries_.find(id);
        return it == entries_.end() ? nullptr : it->second;
    }

    std::optional<uint64_t> park(tier::Entry entry, std::span<const ConstDeviceSpan> src, Stream,
                                 uint64_t protected_id) override {
        ++park_calls;
        last_protected_id = protected_id;
        std::size_t total = 0;
        for (const ConstDeviceSpan& sp : src) total += sp.packed_bytes();
        auto m = std::make_shared<tier::Meta>();
        m->id = next_id_++;
        m->entry = std::move(entry);
        m->payload_bytes = total;
        m->resident = tier::Location::host_ram;
        entries_[m->id] = m;
        return m->id;
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream) override {
        ++restore_calls;
        if (force_restore_fail) return false;
        const auto it = entries_.find(id);
        if (it == entries_.end()) return false;
        std::size_t total = 0;
        for (const DeviceSpan& sp : dst) total += sp.packed_bytes();
        return total == it->second->payload_bytes;
    }

    std::optional<uint64_t> park_bytes(tier::Entry, std::span<const std::byte>, uint64_t) override {
        return std::nullopt;
    }
    bool restore_bytes(uint64_t, std::span<std::byte>) override { return false; }
    void remove(uint64_t id) override { entries_.erase(id); }
    void clear(tier::TierMask mask = tier::TierMask::all) override {
        if (tier::has_tier(mask, tier::TierMask::l2_ram)) entries_.clear();
    }
    tier::Stats stats() const override { return {}; }

    int park_calls = 0;
    int restore_calls = 0;
    uint64_t last_protected_id = 0;
    bool force_restore_fail = false;

  private:
    uint64_t next_id_ = 1;
    std::map<uint64_t, std::shared_ptr<tier::Meta>> entries_;
};

std::vector<int32_t> make_seq(int32_t base, int count) {
    std::vector<int32_t> out(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) out[static_cast<std::size_t>(i)] = base + i;
    return out;
}

void test_single_session_never_parks_or_blocks_teardown() {
    StubRuntime rt;
    StubDrafter dr;
    SpyStore store;

    {
        Session sess(rt, &dr, &store, 16);
        const std::vector<int32_t> p1 = make_seq(100, 64);
        const auto o1 = sess.prepare_and_prefill(Prompt{p1, {}}, {});
        SEPPIA_TEST_CHECK(!o1.cancelled);
        SEPPIA_TEST_EQ(o1.reuse, ReuseMode::none);
        SEPPIA_TEST_EQ(o1.reused_tokens, 0);
        SEPPIA_TEST_EQ(store.park_calls, 0);
        SEPPIA_TEST_EQ(sess.used_ctx_tokens(), 64);

        const std::array<int32_t, 4> gen1 = {900, 901, 902, 903};
        sess.note_decoded(gen1, true);
        SEPPIA_TEST_EQ(sess.used_ctx_tokens(), 68);
        SEPPIA_TEST_EQ(store.park_calls, 0);

        std::vector<int32_t> p2 = p1;
        p2.insert(p2.end(), gen1.begin(), gen1.end());
        p2.push_back(904);
        p2.push_back(905);
        const auto o2 = sess.prepare_and_prefill(Prompt{p2, {}}, {});
        SEPPIA_TEST_EQ(o2.reuse, ReuseMode::extend);
        SEPPIA_TEST_EQ(o2.reused_tokens, 68);
        SEPPIA_TEST_EQ(store.park_calls, 0);
        SEPPIA_TEST_EQ(rt.prefill_spans.back().first, 68);
        SEPPIA_TEST_EQ(rt.prefill_spans.back().second, 2);

        std::vector<int32_t> branch = p2;
        branch.push_back(999);
        sess.note_decoded(std::array<int32_t, 2>{777, 778}, true);
        const auto o3 = sess.prepare_and_prefill(Prompt{branch, {}}, {});
        SEPPIA_TEST_EQ(o3.reuse, ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(o3.reused_tokens, 70);
        SEPPIA_TEST_EQ(store.park_calls, 0);
        SEPPIA_TEST_EQ(store.restore_calls, 0);
    }

    SEPPIA_TEST_EQ(store.park_calls, 0);
    SEPPIA_TEST_EQ(store.restore_calls, 0);
}

void test_multi_agent_switch_parks_and_restores() {
    StubRuntime rt;
    StubDrafter dr;
    SpyStore store;
    Session sess(rt, &dr, &store, 16);

    const std::vector<int32_t> agent_a = make_seq(1000, 32);
    const std::vector<int32_t> agent_b = make_seq(2000, 40);

    const auto oa1 = sess.prepare_and_prefill(Prompt{agent_a, {}}, {});
    SEPPIA_TEST_EQ(oa1.reuse, ReuseMode::none);
    SEPPIA_TEST_EQ(store.park_calls, 0);

    const auto ob1 = sess.prepare_and_prefill(Prompt{agent_b, {}}, {});
    SEPPIA_TEST_EQ(ob1.reuse, ReuseMode::none);
    SEPPIA_TEST_EQ(ob1.reused_tokens, 0);
    SEPPIA_TEST_EQ(store.park_calls, 1);
    SEPPIA_TEST_EQ(rt.sync_draft_calls, 1);

    std::vector<int32_t> agent_a_turn2 = agent_a;
    agent_a_turn2.push_back(1500);
    agent_a_turn2.push_back(1501);
    const auto oa2 = sess.prepare_and_prefill(Prompt{agent_a_turn2, {}}, {});
    SEPPIA_TEST_EQ(oa2.reuse, ReuseMode::parked);
    SEPPIA_TEST_EQ(oa2.reused_tokens, 32);
    SEPPIA_TEST_EQ(store.park_calls, 2);
    SEPPIA_TEST_EQ(store.restore_calls, 1);
    SEPPIA_TEST_EQ(store.last_protected_id, uint64_t{1});
    SEPPIA_TEST_EQ(rt.prefill_spans.back().first, 32);
    SEPPIA_TEST_EQ(rt.prefill_spans.back().second, 2);

    SEPPIA_TEST_CHECK(sess.park_checkpoint(true));
    SEPPIA_TEST_EQ(store.park_calls, 3);
}

void test_checkpoint_split_and_metadata_rejection() {
    StubRuntime rt;
    SpyStore store;
    Session sess(rt, nullptr, &store, 16);

    const int split_pos = std::max(16, kv::k_seal_sink_tokens) + 32;
    const std::vector<int32_t> sys_plus_user = make_seq(500, split_pos + 32);
    Prompt split_prompt{sys_plus_user, {}};
    split_prompt.checkpoint_splits[0] = split_pos;
    split_prompt.checkpoint_split_count = 1;
    const auto o1 = sess.prepare_and_prefill(split_prompt, {});
    SEPPIA_TEST_EQ(o1.reuse, ReuseMode::none);
    SEPPIA_TEST_EQ(store.park_calls, 0);
    SEPPIA_TEST_EQ(rt.ckpt_tokens.size(), static_cast<std::size_t>(split_pos));

    std::vector<int32_t> other_user(sys_plus_user.begin(), sys_plus_user.begin() + split_pos);
    other_user.push_back(9999);
    const auto o2 = sess.prepare_and_prefill(Prompt{other_user, {}}, {});
    SEPPIA_TEST_EQ(o2.reuse, ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(o2.reused_tokens, split_pos);
    SEPPIA_TEST_EQ(store.park_calls, 0);

    const std::vector<int32_t> disjoint = make_seq(8000, 32);
    (void)sess.prepare_and_prefill(Prompt{disjoint, {}}, {});
    SEPPIA_TEST_EQ(store.park_calls, 1);

    rt.allow_adopt = false;
    const auto o3 = sess.prepare_and_prefill(Prompt{other_user, {}}, {});
    SEPPIA_TEST_EQ(o3.reuse, ReuseMode::none);
    SEPPIA_TEST_EQ(o3.reused_tokens, 0);
    SEPPIA_TEST_EQ(store.restore_calls, 0);

    std::atomic<uint8_t> cancel{static_cast<uint8_t>(CancelReason::client_disconnect)};
    const auto oc = sess.prepare_and_prefill(Prompt{make_seq(9000, 24), {}}, CancelToken{&cancel});
    SEPPIA_TEST_CHECK(oc.cancelled);
    sess.forget_state();
    SEPPIA_TEST_EQ(sess.used_ctx_tokens(), 0);
}

void test_checkpoint_split_short_advance_skips_sync_park() {
    StubRuntime rt(8192);
    SpyStore store;
    constexpr int k_min_park = 256;
    Session sess(rt, nullptr, &store, k_min_park);

    const int split1 = 512;
    const std::vector<int32_t> turn1 = make_seq(100, split1 + 24);
    Prompt p1{turn1, {}};
    p1.checkpoint_splits[0] = split1;
    p1.checkpoint_split_count = 1;
    const auto o1 = sess.prepare_and_prefill(p1, {});
    SEPPIA_TEST_EQ(o1.reuse, ReuseMode::none);
    SEPPIA_TEST_EQ(store.park_calls, 0);
    SEPPIA_TEST_EQ(rt.ckpt_tokens.size(), static_cast<std::size_t>(split1));

    sess.note_decoded(std::array<int32_t, 4>{9001, 9002, 9003, 9004}, true);

    std::vector<int32_t> turn2(turn1.begin(), turn1.begin() + split1);
    const std::vector<int32_t> short_delta = make_seq(5000, 48);
    turn2.insert(turn2.end(), short_delta.begin(), short_delta.end());
    Prompt p2{turn2, {}};
    p2.checkpoint_splits[0] = split1 + 30;
    p2.checkpoint_split_count = 1;
    const auto o2 = sess.prepare_and_prefill(p2, {});
    SEPPIA_TEST_EQ(o2.reuse, ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(o2.reused_tokens, split1);
    SEPPIA_TEST_EQ(store.park_calls, 0);
    SEPPIA_TEST_EQ(rt.ckpt_tokens.size(), static_cast<std::size_t>(split1 + 30));

    sess.note_decoded(std::array<int32_t, 2>{9101, 9102}, true);

    std::vector<int32_t> turn3(turn2.begin(), turn2.begin() + split1 + 30);
    const std::vector<int32_t> large_delta = make_seq(6000, k_min_park + 40);
    turn3.insert(turn3.end(), large_delta.begin(), large_delta.end());
    Prompt p3{turn3, {}};
    p3.checkpoint_splits[0] = split1 + 30 + k_min_park;
    p3.checkpoint_split_count = 1;
    const auto o3 = sess.prepare_and_prefill(p3, {});
    SEPPIA_TEST_EQ(o3.reuse, ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(o3.reused_tokens, split1 + 30);
    SEPPIA_TEST_EQ(store.park_calls, 1);
    SEPPIA_TEST_EQ(rt.ckpt_tokens.size(), static_cast<std::size_t>(split1 + 30 + k_min_park));
}

void test_select_head_path_crossover() {
    using models::HeadPath;
    using models::HeadQuery;
    using models::select_head_path;

    for (int m : {0, -1}) {
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, true, true}),
                       HeadPath::dense_logits);
    }
    for (int k : {0, -5}) {
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{4, k, 8, 64, true, true}),
                       HeadPath::dense_logits);
    }

    for (int m = 1; m <= 8; ++m) {
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, true, true}),
                       HeadPath::pruned_argmax);
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, true, false}),
                       HeadPath::pruned_argmax);
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, false, true}),
                       HeadPath::s8tc_q6k_topk);
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, false, false}),
                       HeadPath::dense_logits);
    }

    for (int m : {9, 12, 16}) {
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, true, true}),
                       HeadPath::s8tc_q6k_topk);
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, true, false}),
                       HeadPath::dense_logits);
    }

    for (int top_k : {2, 20, 64}) {
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{1, top_k, 8, 64, true, true}),
                       HeadPath::pruned_topk);
        for (int m = 2; m <= 16; ++m) {
            SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, top_k, 8, 64, true, true}),
                           HeadPath::s8tc_q6k_topk);
        }
        for (int m = 1; m <= 8; ++m) {
            SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, top_k, 8, 64, true, false}),
                           HeadPath::pruned_topk);
        }
        for (int m : {9, 16}) {
            SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, top_k, 8, 64, true, false}),
                           HeadPath::dense_logits);
        }
        for (int m = 1; m <= 16; ++m) {
            SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, top_k, 8, 64, false, true}),
                           HeadPath::s8tc_q6k_topk);
            SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, top_k, 8, 64, false, false}),
                           HeadPath::dense_logits);
        }
    }

    for (int m = 1; m <= 16; ++m) {
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 65, 8, 64, true, true}),
                       HeadPath::s8tc_q6k_topk);
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 65, 8, 64, true, false}),
                       HeadPath::dense_logits);
    }
}

void test_tenant_ns_isolation() {
    StubRuntime rt(4096);
    SpyStore store;
    Session sess(rt, nullptr, &store, 16);

    const std::vector<int32_t> shared = make_seq(300, 128);
    Prompt p1{shared, {}};
    p1.tenant_ns = 1;
    p1.checkpoint_splits[0] = 64;
    p1.checkpoint_split_count = 1;
    const auto o1 = sess.prepare_and_prefill(p1, {});
    SEPPIA_TEST_EQ(o1.reuse, ReuseMode::none);

    Prompt p2{shared, {}};
    p2.tenant_ns = 2;
    const auto o2 = sess.prepare_and_prefill(p2, {});
    SEPPIA_TEST_EQ(o2.reuse, ReuseMode::none);
    SEPPIA_TEST_EQ(o2.reused_tokens, 0);

    Prompt p1_again{shared, {}};
    p1_again.tenant_ns = 1;
    const auto o3 = sess.prepare_and_prefill(p1_again, {});
    SEPPIA_TEST_EQ(o3.reuse, ReuseMode::parked);
    SEPPIA_TEST_EQ(o3.reused_tokens, 128);
}

}  // namespace

int main() {
    return seppia::test::run("engine_session", [] {
        test_single_session_never_parks_or_blocks_teardown();
        test_multi_agent_switch_parks_and_restores();
        test_checkpoint_split_and_metadata_rejection();
        test_checkpoint_split_short_advance_skips_sync_park();
        test_select_head_path_crossover();
        test_tenant_ns_isolation();
    });
}
