#pragma once

#include "core/os.h"
#include "engine/scheduler.h"
#include "seppia/engine.h"
#include "text/chat.h"
#include "text/grammar.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace seppia::serve {

enum class ModelState : uint8_t {
    unloaded,
    loading,
    ready,
    draining,
    parked,
};

constexpr std::string_view name_of(ModelState state) noexcept {
    switch (state) {
        case ModelState::unloaded: return "unloaded";
        case ModelState::loading: return "loading";
        case ModelState::ready: return "ready";
        case ModelState::draining: return "draining";
        case ModelState::parked: return "parked";
    }
    return "unknown";
}

enum class RouterError : uint8_t {
    none,
    unknown_model,
    queue_full,
    queue_timeout,
    server_draining,
    load_failed,
    busy,
    unsupported,
};

struct RouterResult {
    RouterError error = RouterError::none;
    std::string detail;
    bool ok() const noexcept { return error == RouterError::none; }
};

struct ModelSpec {
    std::string id;
    Options engine_options{};
    std::vector<int> device_indices{0};
    int max_model_len = 0;
    Sampling sampling_defaults{};
    std::string chat_template_override;
};

struct RouterOptions {
    int max_loaded_models = 1;
    int max_queue_per_model = 64;
    double queue_timeout_s = 60.0;
    std::size_t ram_park_budget_bytes = 0;
    std::size_t ram_floor_bytes = std::size_t{8} << 30;
    int park_monitor_interval_ms = 2000;
    std::function<std::size_t()> mem_avail_fn;
};

struct LoadedModel {
    std::unique_ptr<Engine> engine;
    text::ChatFormat fmt;
};

using ModelFactory = std::function<LoadedModel(const ModelSpec&)>;

struct ModelHandle {
    ModelHandle(std::string model_id_in, std::vector<int> devices_in, int max_len_in,
                int64_t created_in, Sampling sampling_in, std::unique_ptr<Engine> engine_in,
                text::ChatFormat fmt_in, int max_queue);
    ~ModelHandle();

    ModelHandle(const ModelHandle&) = delete;
    ModelHandle& operator=(const ModelHandle&) = delete;

    std::string model_id;
    std::vector<int> device_indices;
    int max_model_len = 0;
    int64_t created = 0;
    Sampling sampling_defaults{};
    std::unique_ptr<Engine> engine;
    text::ChatFormat fmt;
    text::GrammarEngine grammar;
    std::unique_ptr<Scheduler> scheduler;
};

struct ModelSlot;

class ModelLease {
  public:
    ModelLease() noexcept = default;
    ModelLease(std::shared_ptr<ModelSlot> slot, std::shared_ptr<ModelHandle> handle) noexcept;
    ~ModelLease() noexcept;

    ModelLease(const ModelLease&) = delete;
    ModelLease& operator=(const ModelLease&) = delete;
    ModelLease(ModelLease&& other) noexcept;
    ModelLease& operator=(ModelLease&& other) noexcept;

    explicit operator bool() const noexcept { return handle_ != nullptr; }
    ModelHandle* get() const noexcept { return handle_.get(); }
    ModelHandle& operator*() const noexcept { return *handle_; }
    ModelHandle* operator->() const noexcept { return handle_.get(); }

    void release() noexcept;

  private:
    std::shared_ptr<ModelSlot> slot_;
    std::shared_ptr<ModelHandle> handle_;
};

struct AcquireResult {
    ModelLease lease;
    RouterResult status;
};

struct ModelSnapshot {
    std::string id;
    ModelState state = ModelState::unloaded;
    std::vector<int> device_indices;
    int max_model_len = 0;
    int64_t created = 0;
    bool has_vision = false;
    image::GridSpec vision_grid{};
    int active_leases = 0;
    std::size_t parked_bytes = 0;
    SchedulerStats queue{};
    std::optional<LiveStats> live;
};

void validate_router_options(std::vector<ModelSpec>& specs, const RouterOptions& opts,
                             bool supports_vmm_park = os::supports_vmm_ram_parking());

class ModelRouter {
  public:
    ModelRouter(std::vector<ModelSpec> specs, RouterOptions options = {},
                ModelFactory factory = {});
    ~ModelRouter() noexcept;

    ModelRouter(const ModelRouter&) = delete;
    ModelRouter& operator=(const ModelRouter&) = delete;

    void adopt_loaded(const std::string& id, std::unique_ptr<Engine> engine, text::ChatFormat fmt);

    AcquireResult acquire(std::string_view id, CancelToken cancel = {});
    bool is_ready(std::string_view id) const noexcept;
    bool has_model(std::string_view id) const noexcept;
    std::size_t catalog_size() const noexcept;
    std::string default_model_id() const;
    std::vector<ModelSnapshot> list() const;
    std::optional<ModelSnapshot> find(std::string_view id) const;

    RouterResult load(std::string_view id);
    RouterResult unload(std::string_view id);
    RouterResult sleep(std::string_view id);
    RouterResult wake(std::string_view id);
    RouterResult clear_caches(std::string_view id = {}, tier::TierMask mask = tier::TierMask::all);
    RouterResult force_park_caches(std::string_view id = {}, std::size_t* parked_out = nullptr);
    RouterResult reload_with_loras(std::string_view id, std::vector<LoraAdapterSpec> loras);
    std::vector<LoraAdapterSpec> configured_loras(std::string_view id) const;

    bool cancel_request(std::string_view id, CancelReason reason = CancelReason::admin_cancel);
    std::vector<JobSnapshot> in_flight_requests() const;

    void set_max_queue(int max_queue) noexcept;
    int max_queue() const noexcept { return max_queue_.load(std::memory_order_acquire); }
    int active_max_batch() const noexcept;
    bool set_max_batch_limit(int max_batch) noexcept;

    int ready_count() const noexcept;
    std::size_t parked_bytes() const noexcept {
        return parked_total_bytes_.load(std::memory_order_acquire);
    }

    void begin_drain() noexcept;
    void close() noexcept;

  private:
    struct PendingSwapGuard;

    std::shared_ptr<ModelSlot> find_slot_locked(std::string_view id) const;
    bool has_conflicting_pending_swap_locked(const ModelSlot& slot) const;
    int active_resident_count_locked() const noexcept;
    bool cards_busy_locked(const std::vector<int>& devices, std::string_view self_id) const;
    bool plan_victims_locked(const std::shared_ptr<ModelSlot>& target,
                             std::vector<std::shared_ptr<ModelSlot>>& victims_out);
    void wait_slot_drained(const std::shared_ptr<ModelSlot>& slot);
    void evict_or_park_victim(const std::shared_ptr<ModelSlot>& victim, bool force_unload);
    void watchdog_loop();
    std::size_t current_mem_avail_bytes() const noexcept;
    RouterResult for_each_ready_engine(std::string_view id,
                                       const std::function<void(Engine&)>& fn);

    RouterOptions opts_;
    ModelFactory factory_;
    bool supports_vmm_park_ = false;
    mutable std::mutex router_mu_;
    std::condition_variable router_cv_;
    std::vector<std::shared_ptr<ModelSlot>> catalog_;
    std::unordered_map<std::string, std::shared_ptr<ModelSlot>> by_id_;
    std::unordered_map<int, std::string> card_owner_;
    std::unordered_map<std::string, int> pending_swaps_;
    uint64_t lru_clock_ = 0;
    std::atomic<int> max_queue_{64};
    std::atomic<std::size_t> parked_total_bytes_{0};
    bool draining_ = false;
    bool closed_ = false;

    std::mutex watchdog_mu_;
    std::condition_variable watchdog_cv_;
    bool stop_watchdog_ = false;
    std::thread watchdog_thread_;
};

}  // namespace seppia::serve
