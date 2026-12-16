#pragma once

#include "engine/kv_pool.h"
#include "engine/plan.h"
#include "models/common/model.h"
#include "models/common/spec_policy.h"
#include "seppia/draft.h"
#include "seppia/engine.h"
#include "seppia/tier.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::engine {

using ClockFn = std::function<std::chrono::steady_clock::time_point()>;

struct LoopHostOps {
    std::function<void()> on_worker_start;
    std::function<void()> on_worker_stop;
    std::function<void()> drain_stream;
    std::function<std::pair<std::size_t, std::size_t>()> query_vram_bytes;
    std::function<bool(const tier::Entry& entry, std::span<const int32_t> page_ids,
                       std::optional<models::SlotRef> state_slot, uint64_t protected_id,
                       uint64_t& out_store_id)>
        park_pages;
    std::function<bool(std::span<const int32_t> page_ids,
                       std::optional<models::SlotRef> state_slot,
                       std::vector<std::byte>& out_blob)>
        snapshot_pages_to_bytes;
    std::function<bool(uint64_t store_id, std::span<const int32_t> page_ids,
                       std::optional<models::SlotRef> state_slot)>
        restore_pages;
};

struct LoopConfig {
    int prefill_chunk_tokens = 2048;
    int min_park_tokens = 256;
    int itl_target_ms = 0;
    bool use_multi_slot_spec = true;
    tier::CacheIsolation cache_isolation = tier::CacheIsolation::global;
};

struct LoopStats {
    int active_slots = 0;
    int max_slots = 1;
    int used_ctx_tokens = 0;
    uint64_t preemptions = 0;
    KvPoolStats kv{};
};

class Loop {
  public:
    Loop(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
         const LoopConfig& config, LoopHostOps ops = {}, ClockFn clock = {});
    ~Loop() noexcept;

    Loop(const Loop&) = delete;
    Loop& operator=(const Loop&) = delete;

    void stop() noexcept;

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel = {},
        const std::function<void(int reused_tokens, int cache_created_tokens)>& on_prefill = {},
        const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs = {},
        const std::function<void(int done, int total)>& on_prefill_progress = {});

    WarmStats warm_prefix(std::span<const int32_t> prefix, uint64_t tenant_ns = 0);

    void clear_caches(tier::TierMask mask = tier::TierMask::all);
    std::size_t force_park_to_disk();

    LoopStats stats() const;
    const KvPool& kv_pool() const noexcept { return kv_pool_; }
    const draft::CostLearner& cost_learner() const noexcept { return cost_learner_; }

  private:
    struct Request {
        uint64_t id = 0;
        std::vector<int32_t> prompt_ids;
        std::vector<PromptImage> images;
        std::vector<tier::ImageDigest> image_digests;
        std::array<int, 4> checkpoint_splits{0, 0, 0, 0};
        int checkpoint_split_count = 0;
        uint64_t tenant_ns = 0;
        int max_new_tokens = 0;
        Sampling sampling{};
        std::vector<int32_t> forced_owned;
        std::vector<int32_t> stop_ids;
        std::function<bool(std::span<const int32_t>)> on_tokens;
        CancelToken cancel{};
        std::function<void(int, int)> on_prefill;
        std::function<void(std::span<const TokenLogprob>)> on_token_logprobs;
        std::function<void(int, int)> on_prefill_progress;

        uint64_t resolved_seed = 0;
        uint64_t rng_counter = 0;
        std::vector<int32_t> committed_gen;
        bool billing_frozen = false;
        bool prefill_notified = false;
        bool is_warm_only = false;
        bool is_resumed = false;
        GenerateStats stats{};
        std::chrono::steady_clock::time_point submitted_at{};
        std::chrono::steady_clock::time_point decode_t0{};
        bool saw_first_token = false;

        std::mutex done_mu;
        std::condition_variable done_cv;
        bool done = false;
        std::exception_ptr error;
        WarmStats warm_stats{};
    };

    struct ActiveReq {
        std::shared_ptr<Request> req;
        int32_t slot_id = -1;
        std::vector<int32_t> all_tokens;
        int target_prefill_tokens = 0;
        int prefill_pos = 0;
        int seq_tokens = 0;
        int kv_synced_tokens = 0;
        int yields_so_far = 0;
        int neural_synced_pos = -1;
        int suffix_synced_pos = -1;
        bool is_prefilling = true;
        bool solo_spec_tried = false;
        bool hit_ctx_cap = false;
        const float* first_logits_dev = nullptr;
        int next_checkpoint_split_idx = 0;
        int highest_saved_split = 0;
    };

    struct ControlCmd {
        enum class Kind : uint8_t { clear_caches, force_park };
        Kind kind = Kind::clear_caches;
        tier::TierMask mask = tier::TierMask::all;
        std::size_t parked_count = 0;
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::exception_ptr error;
    };

    struct BgParkJob {
        tier::Entry entry;
        std::vector<std::byte> blob;
        uint64_t key_hash = 0;
    };

    struct IdleSlot0 {
        bool active = false;
        uint64_t tenant_ns = 0;
        std::vector<int32_t> tokens;
        std::vector<tier::ImageDigest> image_digests;
        bool drafter_synced = false;
    };

    void release_idle_slot0() noexcept;
    bool try_admit_idle_slot0(const std::shared_ptr<Request>& req,
                              std::vector<int32_t>& full_tokens);
    void worker_main() noexcept;
    void worker_tick();
    void handle_control_cmds();
    void try_admit_waiting();
    bool admit_one(std::shared_ptr<Request> req);
    void step_prefill(ActiveReq& ar);
    bool step_solo_spec(ActiveReq& ar);
    void step_batched_decode();
    void finish_active(std::size_t idx, FinishReason reason, bool allow_seal);
    void fail_active(std::size_t idx, std::exception_ptr ep);
    void preempt_one_victim();
    bool ensure_pages_for_step(std::span<const KvStepReserveRequest> reqs,
                               std::vector<KvStepAllocation>& out_allocs);
    void ensure_sealkv_private_page(ActiveReq& ar);
    void sync_slot_pages(int32_t slot_id);
    void sync_slot_pages_trimmed(int32_t slot_id, int prev_pages);
    void seal_and_sync(ActiveReq& ar, bool force_seal_tail = false);
    static bool is_identity_pages(std::span<const int32_t> pages) noexcept;
    void reset_slot_and_drafter(int32_t slot_id) noexcept;
    models::SlotSampling build_slot_sampling(const ActiveReq& ar, bool has_gumbel) const noexcept;
    bool commit_tokens(ActiveReq& ar, std::span<const int32_t> tokens,
                       std::span<const TokenLogprob> logprobs, FinishReason& out_reason);
    void reload_tier_index();
    bool park_snapshot_to_tier(tier::Entry entry, std::span<const int32_t> page_ids,
                               std::optional<models::SlotRef> state_slot, bool sync_disk);
    void park_evicted_checkpoint(const KvEvictedCheckpoint& evicted);
    bool park_active_to_tier(const ActiveReq& ar, bool warmed_prefix);
    std::size_t run_force_park_on_worker();
    void enqueue_bg_park(tier::Entry entry, std::vector<std::byte> blob);
    void drain_bg_park() noexcept;
    void stop_bg_park() noexcept;
    void bg_park_main() noexcept;
    std::chrono::steady_clock::time_point now() const;

    models::ModelRuntime& runtime_;
    draft::Drafter* drafter_ = nullptr;
    tier::Store* store_ = nullptr;
    LoopConfig cfg_{};
    LoopHostOps ops_{};
    ClockFn clock_{};

    models::BatchSpec batch_spec_{};
    KvPool kv_pool_;
    draft::CostLearner cost_learner_{};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool stopping_ = false;
    uint64_t next_req_id_ = 1;
    std::deque<std::shared_ptr<Request>> waiting_;
    std::deque<std::shared_ptr<ControlCmd>> control_cmds_;
    std::vector<std::unique_ptr<ActiveReq>> active_;

    bool slot0_is_active_chat_ = false;
    std::chrono::steady_clock::time_point slot0_last_used_{};
    IdleSlot0 idle_slot0_{};
    double measured_prefill_tok_s_ = 0.0;
    int prefill_chunks_since_decode_ = 0;

    std::atomic<int> active_request_count_{0};
    std::atomic<int> used_ctx_tokens_{0};
    std::thread worker_;

    std::mutex bg_park_mu_;
    std::condition_variable bg_park_cv_;
    std::condition_variable bg_park_idle_cv_;
    std::deque<BgParkJob> bg_park_queue_;
    std::size_t bg_park_queued_bytes_ = 0;
    bool bg_park_busy_ = false;
    bool bg_park_stopping_ = false;
    std::thread bg_park_worker_;
};

}  // namespace seppia::engine
