#include "serve/router.h"

#include "core/log.h"
#include "core/perf.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <exception>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace seppia::serve {

struct ModelSlot {
    std::string id;
    ModelSpec spec;
    ModelState state = ModelState::unloaded;
    uint64_t last_used_tick = 0;
    std::size_t parked_bytes = 0;
    int64_t created = 0;
    std::string last_error;
    std::shared_ptr<ModelHandle> handle;

    mutable std::mutex mu;
    std::condition_variable drain_cv;
    int busy = 0;
};

ModelHandle::ModelHandle(std::string model_id_in, std::vector<int> devices_in, int max_len_in,
                         int64_t created_in, Sampling sampling_in,
                         std::unique_ptr<Engine> engine_in, text::ChatFormat fmt_in, int max_queue)
    : model_id(std::move(model_id_in)),
      device_indices(std::move(devices_in)),
      max_model_len(max_len_in > 0 ? std::min(max_len_in, engine_in->max_ctx_tokens())
                                   : engine_in->max_ctx_tokens()),
      created(created_in),
      sampling_defaults(std::move(sampling_in)),
      engine(std::move(engine_in)),
      fmt(std::move(fmt_in)),
      grammar(fmt),
      scheduler(std::make_unique<Scheduler>(*engine, fmt.stop_ids(), max_queue)) {}

ModelHandle::~ModelHandle() {
    if (scheduler) scheduler->close();
}

ModelLease::ModelLease(std::shared_ptr<ModelSlot> slot,
                       std::shared_ptr<ModelHandle> handle) noexcept
    : slot_(std::move(slot)), handle_(std::move(handle)) {}

ModelLease::~ModelLease() noexcept { release(); }

ModelLease::ModelLease(ModelLease&& other) noexcept
    : slot_(std::move(other.slot_)), handle_(std::move(other.handle_)) {}

ModelLease& ModelLease::operator=(ModelLease&& other) noexcept {
    if (this != &other) {
        release();
        slot_ = std::move(other.slot_);
        handle_ = std::move(other.handle_);
    }
    return *this;
}

void ModelLease::release() noexcept {
    if (!slot_) return;
    handle_.reset();
    bool notify = false;
    {
        // Level 2 lock only: never acquire router_mu_ inside ~ModelLease to prevent inversion.
        std::lock_guard lk(slot_->mu);
        if (slot_->busy > 0) --slot_->busy;
        notify = (slot_->busy == 0);
    }
    if (notify) slot_->drain_cv.notify_all();
    slot_.reset();
}

void validate_router_options(std::vector<ModelSpec>& specs, const RouterOptions& opts,
                             bool supports_vmm_park) {
    if (opts.max_loaded_models < 1) {
        throw std::invalid_argument("--max-loaded-models must be >= 1");
    }
    if (opts.max_queue_per_model < 0) {
        throw std::invalid_argument("--max-queue must be >= 0");
    }
    if (!(opts.queue_timeout_s > 0.0) || !std::isfinite(opts.queue_timeout_s)) {
        throw std::invalid_argument("--queue-timeout-s must be > 0");
    }
    if (opts.ram_park_budget_bytes > 0 && !supports_vmm_park) {
        throw std::invalid_argument(
            "--model-cache VMM RAM parking is only supported on Linux (unsupported on Windows WDDM)");
    }
    std::unordered_set<std::string> seen_ids;
    for (ModelSpec& spec : specs) {
        if (spec.id.empty()) {
            throw std::invalid_argument("model catalog entry requires non-empty id");
        }
        if (!seen_ids.insert(spec.id).second) {
            throw std::invalid_argument("duplicate model id in catalog: " + spec.id);
        }
        if (spec.device_indices.empty()) {
            throw std::invalid_argument("model '" + spec.id + "' requires at least one device index");
        }
        if (spec.device_indices.size() > 1) {
            throw std::invalid_argument("model '" + spec.id +
                                        "': multi-GPU tensor parallelism is not supported yet");
        }
        if (spec.device_indices[0] < 0) {
            throw std::invalid_argument("model '" + spec.id + "' has negative device index");
        }
        spec.engine_options.device_index = spec.device_indices[0];
    }
}

struct ModelRouter::PendingSwapGuard {
    ModelRouter& router;
    std::string id;
    bool active = false;

    PendingSwapGuard(ModelRouter& r, std::string model_id) : router(r), id(std::move(model_id)) {}

    void register_locked() {
        if (!active) {
            ++router.pending_swaps_[id];
            active = true;
        }
    }

    ~PendingSwapGuard() noexcept {
        if (!active) return;
        {
            std::lock_guard lk(router.router_mu_);
            if (const auto it = router.pending_swaps_.find(id); it != router.pending_swaps_.end()) {
                if (--it->second <= 0) router.pending_swaps_.erase(it);
            }
        }
        router.router_cv_.notify_all();
    }
};

ModelRouter::ModelRouter(std::vector<ModelSpec> specs, RouterOptions options, ModelFactory factory)
    : opts_(std::move(options)),
      factory_(std::move(factory)),
      supports_vmm_park_(os::supports_vmm_ram_parking()),
      max_queue_(std::max(0, opts_.max_queue_per_model)) {
    validate_router_options(specs, opts_, supports_vmm_park_);
    const int64_t now = static_cast<int64_t>(std::time(nullptr));
    catalog_.reserve(specs.size());
    for (ModelSpec& spec : specs) {
        auto slot = std::make_shared<ModelSlot>();
        slot->id = spec.id;
        slot->spec = std::move(spec);
        slot->created = now;
        by_id_.emplace(slot->id, slot);
        catalog_.push_back(std::move(slot));
    }
    if (opts_.ram_park_budget_bytes > 0 && opts_.park_monitor_interval_ms > 0) {
        watchdog_thread_ = std::thread([this] { watchdog_loop(); });
    }
}

ModelRouter::~ModelRouter() noexcept { close(); }

void ModelRouter::adopt_loaded(const std::string& id, std::unique_ptr<Engine> engine,
                               text::ChatFormat fmt) {
    if (!engine) throw std::invalid_argument("ModelRouter::adopt_loaded: engine is null");
    std::lock_guard lk(router_mu_);
    auto slot = find_slot_locked(id);
    if (!slot) throw std::invalid_argument("ModelRouter::adopt_loaded: unknown model " + id);
    auto handle = std::make_shared<ModelHandle>(
        slot->id, slot->spec.device_indices, slot->spec.max_model_len, slot->created,
        slot->spec.sampling_defaults, std::move(engine), std::move(fmt),
        max_queue_.load(std::memory_order_acquire));
    for (int dev : slot->spec.device_indices) card_owner_[dev] = slot->id;
    slot->handle = std::move(handle);
    slot->state = ModelState::ready;
    slot->last_used_tick = ++lru_clock_;
    router_cv_.notify_all();
}

std::shared_ptr<ModelSlot> ModelRouter::find_slot_locked(std::string_view id) const {
    if (id.empty() && catalog_.size() == 1) return catalog_[0];
    const auto it = by_id_.find(std::string(id));
    return it == by_id_.end() ? nullptr : it->second;
}

bool ModelRouter::has_conflicting_pending_swap_locked(const ModelSlot& slot) const {
    if (pending_swaps_.empty()) return false;
    const bool at_capacity = active_resident_count_locked() >= opts_.max_loaded_models;
    for (const auto& [other_id, count] : pending_swaps_) {
        if (count <= 0 || other_id == slot.id) continue;
        const auto it = by_id_.find(other_id);
        if (it == by_id_.end()) continue;
        if (it->second->state == ModelState::ready) continue;
        if (at_capacity) return true;
        for (int dev : it->second->spec.device_indices) {
            if (std::find(slot.spec.device_indices.begin(), slot.spec.device_indices.end(), dev) !=
                slot.spec.device_indices.end()) {
                return true;
            }
        }
    }
    return false;
}

int ModelRouter::active_resident_count_locked() const noexcept {
    int n = 0;
    for (const auto& s : catalog_) {
        if (s->state == ModelState::ready || s->state == ModelState::loading ||
            s->state == ModelState::draining) {
            ++n;
        }
    }
    return n;
}

bool ModelRouter::cards_busy_locked(const std::vector<int>& devices,
                                    std::string_view self_id) const {
    for (int dev : devices) {
        const auto it = card_owner_.find(dev);
        if (it == card_owner_.end() || it->second == self_id) continue;
        const auto sit = by_id_.find(it->second);
        if (sit == by_id_.end()) continue;
        if (sit->second->state == ModelState::loading ||
            sit->second->state == ModelState::draining) {
            return true;
        }
    }
    return false;
}

bool ModelRouter::plan_victims_locked(const std::shared_ptr<ModelSlot>& target,
                                      std::vector<std::shared_ptr<ModelSlot>>& victims_out) {
    victims_out.clear();
    if (cards_busy_locked(target->spec.device_indices, target->id)) return false;

    auto is_idle = [](const ModelSlot& s) {
        std::lock_guard lk(s.mu);
        return s.busy == 0;
    };

    std::unordered_set<std::string> picked;
    for (int dev : target->spec.device_indices) {
        const auto it = card_owner_.find(dev);
        if (it == card_owner_.end() || it->second == target->id) continue;
        const auto sit = by_id_.find(it->second);
        if (sit == by_id_.end()) continue;
        if (sit->second->state != ModelState::ready || !is_idle(*sit->second)) return false;
        if (picked.insert(sit->second->id).second) victims_out.push_back(sit->second);
    }

    int projected = active_resident_count_locked() - static_cast<int>(victims_out.size());
    while (projected >= opts_.max_loaded_models) {
        std::shared_ptr<ModelSlot> oldest;
        for (const auto& s : catalog_) {
            if (s->id == target->id || s->state != ModelState::ready || picked.contains(s->id) ||
                !is_idle(*s)) {
                continue;
            }
            if (!oldest || s->last_used_tick < oldest->last_used_tick) oldest = s;
        }
        if (!oldest) return false;
        picked.insert(oldest->id);
        victims_out.push_back(std::move(oldest));
        --projected;
    }
    return true;
}

void ModelRouter::wait_slot_drained(const std::shared_ptr<ModelSlot>& slot) {
    std::unique_lock lk(slot->mu);
    slot->drain_cv.wait(lk, [&] { return slot->busy == 0; });
}

void ModelRouter::evict_or_park_victim(const std::shared_ptr<ModelSlot>& victim,
                                       bool force_unload) {
    wait_slot_drained(victim);

    std::shared_ptr<ModelHandle> handle;
    {
        std::lock_guard lk(router_mu_);
        handle = victim->handle;
    }
    if (!handle) {
        std::lock_guard lk(router_mu_);
        for (int dev : victim->spec.device_indices) {
            if (const auto it = card_owner_.find(dev);
                it != card_owner_.end() && it->second == victim->id) {
                card_owner_.erase(it);
            }
        }
        victim->state = ModelState::unloaded;
        router_cv_.notify_all();
        return;
    }

    bool parked = false;
    std::size_t vram_bytes = 0;
    if (!force_unload && opts_.ram_park_budget_bytes > 0 && supports_vmm_park_) {
        vram_bytes = handle->engine->resident_vram_bytes();
        const std::size_t cur_parked = parked_total_bytes_.load(std::memory_order_acquire);
        const std::size_t avail = current_mem_avail_bytes();
        if (vram_bytes > 0 && cur_parked + vram_bytes <= opts_.ram_park_budget_bytes &&
            avail >= opts_.ram_floor_bytes + vram_bytes) {
            if (handle->scheduler) handle->scheduler->close();
            if (handle->engine->sleep_to_ram(opts_.ram_floor_bytes)) {
                parked = true;
            }
        }
    }

    if (parked) {
        std::lock_guard lk(router_mu_);
        for (int dev : victim->spec.device_indices) {
            if (const auto it = card_owner_.find(dev);
                it != card_owner_.end() && it->second == victim->id) {
                card_owner_.erase(it);
            }
        }
        victim->parked_bytes = vram_bytes;
        parked_total_bytes_.fetch_add(vram_bytes, std::memory_order_acq_rel);
        victim->state = ModelState::parked;
        router_cv_.notify_all();
        return;
    }

    std::shared_ptr<ModelHandle> to_destroy;
    {
        std::lock_guard lk(router_mu_);
        to_destroy = std::move(victim->handle);
        for (int dev : victim->spec.device_indices) {
            if (const auto it = card_owner_.find(dev);
                it != card_owner_.end() && it->second == victim->id) {
                card_owner_.erase(it);
            }
        }
        victim->parked_bytes = 0;
    }
    handle.reset();
    if (to_destroy && to_destroy->scheduler) to_destroy->scheduler->close();
    to_destroy.reset();

    {
        std::lock_guard lk(router_mu_);
        victim->state = ModelState::unloaded;
    }
    router_cv_.notify_all();
}

AcquireResult ModelRouter::acquire(std::string_view id, CancelToken cancel) {
    const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                             std::chrono::duration<double>(opts_.queue_timeout_s));
    std::shared_ptr<ModelSlot> target;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closed_) {
            return {{}, {RouterError::server_draining, "server is draining"}};
        }
        target = find_slot_locked(id);
        if (!target) {
            return {{}, {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"}};
        }
        if (target->state == ModelState::ready && !has_conflicting_pending_swap_locked(*target)) {
            target->last_used_tick = ++lru_clock_;
            std::lock_guard slot_lk(target->mu);
            ++target->busy;
            return {ModelLease(target, target->handle), {RouterError::none, {}}};
        }
    }

    PendingSwapGuard swap_guard(*this, target->id);
    for (;;) {
        std::vector<std::shared_ptr<ModelSlot>> victims;
        bool need_load = false;
        bool was_parked = false;
        std::shared_ptr<ModelHandle> parked_handle;
        std::size_t prev_parked_bytes = 0;

        {
            std::unique_lock lk(router_mu_);
            if (draining_ || closed_) {
                return {{}, {RouterError::server_draining, "server is draining"}};
            }
            if (cancel.is_requested()) {
                return {{}, {RouterError::queue_timeout, "request cancelled while waiting for model"}};
            }
            if (target->state == ModelState::ready) {
                if (!has_conflicting_pending_swap_locked(*target)) {
                    target->last_used_tick = ++lru_clock_;
                    std::lock_guard slot_lk(target->mu);
                    ++target->busy;
                    return {ModelLease(target, target->handle), {RouterError::none, {}}};
                }
            } else if (target->state == ModelState::unloaded ||
                       target->state == ModelState::parked) {
                swap_guard.register_locked();
                if (plan_victims_locked(target, victims)) {
                    was_parked = (target->state == ModelState::parked);
                    parked_handle = was_parked ? target->handle : nullptr;
                    prev_parked_bytes = target->parked_bytes;
                    for (const auto& v : victims) v->state = ModelState::draining;
                    target->state = ModelState::loading;
                    target->last_error.clear();
                    for (int dev : target->spec.device_indices) card_owner_[dev] = target->id;
                    need_load = true;
                }
            } else {
                swap_guard.register_locked();
            }

            if (!need_load) {
                if (Clock::now() >= deadline) {
                    return {{},
                            {RouterError::queue_timeout,
                             "timed out waiting for model '" + target->id + "'"}};
                }
                const auto wait_until =
                    std::min(deadline, Clock::now() + std::chrono::milliseconds(5));
                router_cv_.wait_until(lk, wait_until);
                if (target->state == ModelState::unloaded && !target->last_error.empty()) {
                    return {{}, {RouterError::load_failed, target->last_error}};
                }
                continue;
            }
        }

        for (const auto& victim : victims) {
            evict_or_park_victim(victim, false);
        }

        std::shared_ptr<ModelHandle> committed;
        std::string load_err;
        try {
            if (was_parked && parked_handle && parked_handle->engine) {
                if (parked_handle->engine->wake_from_ram()) {
                    parked_handle->scheduler = std::make_unique<Scheduler>(
                        *parked_handle->engine, parked_handle->fmt.stop_ids(),
                        max_queue_.load(std::memory_order_acquire));
                    committed = std::move(parked_handle);
                    parked_total_bytes_.fetch_sub(prev_parked_bytes, std::memory_order_acq_rel);
                } else {
                    parked_handle.reset();
                    parked_total_bytes_.fetch_sub(prev_parked_bytes, std::memory_order_acq_rel);
                }
            }
            if (!committed) {
                if (!factory_) {
                    throw std::runtime_error("no model factory configured for '" + target->id + "'");
                }
                LoadedModel loaded = factory_(target->spec);
                if (!loaded.engine) {
                    throw std::runtime_error("model factory returned null engine for '" + target->id + "'");
                }
                committed = std::make_shared<ModelHandle>(
                    target->id, target->spec.device_indices, target->spec.max_model_len,
                    target->created, target->spec.sampling_defaults, std::move(loaded.engine),
                    std::move(loaded.fmt), max_queue_.load(std::memory_order_acquire));
            }
        } catch (const std::exception& e) {
            load_err = e.what();
        } catch (...) {
            load_err = "unknown error loading model";
        }

        {
            std::lock_guard lk(router_mu_);
            if (committed && !draining_ && !closed_) {
                target->handle = committed;
                target->parked_bytes = 0;
                target->state = ModelState::ready;
                target->last_used_tick = ++lru_clock_;
                target->last_error.clear();
                std::lock_guard slot_lk(target->mu);
                ++target->busy;
                router_cv_.notify_all();
                return {ModelLease(target, std::move(committed)), {RouterError::none, {}}};
            }
            for (int dev : target->spec.device_indices) {
                if (const auto it = card_owner_.find(dev);
                    it != card_owner_.end() && it->second == target->id) {
                    card_owner_.erase(it);
                }
            }
            target->handle.reset();
            target->parked_bytes = 0;
            target->state = ModelState::unloaded;
            target->last_error = load_err.empty() ? "server is draining" : load_err;
            router_cv_.notify_all();
        }
        if (committed) {
            if (committed->scheduler) committed->scheduler->close();
            committed.reset();
        }
        if (!load_err.empty()) {
            return {{}, {RouterError::load_failed, load_err}};
        }
        return {{}, {RouterError::server_draining, "server is draining"}};
    }
}

bool ModelRouter::is_ready(std::string_view id) const noexcept {
    std::lock_guard lk(router_mu_);
    const auto slot = find_slot_locked(id);
    return slot != nullptr && slot->state == ModelState::ready;
}

bool ModelRouter::has_model(std::string_view id) const noexcept {
    std::lock_guard lk(router_mu_);
    return find_slot_locked(id) != nullptr;
}

std::size_t ModelRouter::catalog_size() const noexcept {
    std::lock_guard lk(router_mu_);
    return catalog_.size();
}

std::string ModelRouter::default_model_id() const {
    std::lock_guard lk(router_mu_);
    return catalog_.empty() ? std::string{} : catalog_[0]->id;
}

std::vector<ModelSnapshot> ModelRouter::list() const {
    struct RawSlot {
        std::shared_ptr<ModelSlot> slot;
        ModelState state;
        std::size_t parked_bytes;
        std::shared_ptr<ModelHandle> handle;
    };
    std::vector<RawSlot> raw;
    {
        std::lock_guard lk(router_mu_);
        raw.reserve(catalog_.size());
        for (const auto& s : catalog_) {
            raw.push_back(RawSlot{s, s->state, s->parked_bytes, s->handle});
        }
    }
    std::vector<ModelSnapshot> out;
    out.reserve(raw.size());
    for (const RawSlot& r : raw) {
        ModelSnapshot snap{};
        snap.id = r.slot->id;
        snap.state = r.state;
        snap.device_indices = r.slot->spec.device_indices;
        snap.max_model_len = r.handle ? r.handle->max_model_len : r.slot->spec.max_model_len;
        snap.created = r.slot->created;
        snap.has_vision = r.handle && r.handle->engine ? r.handle->engine->has_vision() : false;
        snap.vision_grid = r.handle && r.handle->engine ? r.handle->engine->vision_grid()
                                                        : image::GridSpec{};
        snap.parked_bytes = r.parked_bytes;
        {
            std::lock_guard slk(r.slot->mu);
            snap.active_leases = r.slot->busy;
        }
        if (r.handle && r.state == ModelState::ready) {
            if (r.handle->scheduler) snap.queue = r.handle->scheduler->stats();
            if (r.handle->engine) snap.live = r.handle->engine->live_stats();
        }
        out.push_back(std::move(snap));
    }
    return out;
}

std::optional<ModelSnapshot> ModelRouter::find(std::string_view id) const {
    for (ModelSnapshot& snap : list()) {
        if (snap.id == id) return std::move(snap);
    }
    return std::nullopt;
}

RouterResult ModelRouter::load(std::string_view id) {
    AcquireResult r = acquire(id);
    return r.status;
}

RouterResult ModelRouter::unload(std::string_view id) {
    std::shared_ptr<ModelSlot> target;
    {
        std::lock_guard lk(router_mu_);
        target = find_slot_locked(id);
        if (!target) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
        if (target->state == ModelState::unloaded) return {RouterError::none, {}};
        if (target->state == ModelState::loading || target->state == ModelState::draining) {
            return {RouterError::busy, "model is currently transitioning"};
        }
        if (target->state == ModelState::parked) {
            const std::size_t pb = target->parked_bytes;
            auto old = std::move(target->handle);
            target->parked_bytes = 0;
            target->state = ModelState::unloaded;
            parked_total_bytes_.fetch_sub(pb, std::memory_order_acq_rel);
            router_cv_.notify_all();
            return {RouterError::none, {}};
        }
        target->state = ModelState::draining;
    }
    evict_or_park_victim(target, true);
    return {RouterError::none, {}};
}

RouterResult ModelRouter::sleep(std::string_view id) {
    std::shared_ptr<ModelSlot> target;
    {
        std::lock_guard lk(router_mu_);
        target = find_slot_locked(id);
        if (!target) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
        if (target->state == ModelState::parked) return {RouterError::none, {}};
        if (target->state != ModelState::ready) {
            return {RouterError::busy, "model is not ready"};
        }
        target->state = ModelState::draining;
    }
    wait_slot_drained(target);

    std::shared_ptr<ModelHandle> handle;
    {
        std::lock_guard lk(router_mu_);
        handle = target->handle;
    }
    if (!handle || !handle->engine) {
        std::lock_guard lk(router_mu_);
        target->state = ModelState::unloaded;
        router_cv_.notify_all();
        return {RouterError::unsupported, "engine missing"};
    }
    const std::size_t vram_bytes = handle->engine->resident_vram_bytes();
    if (handle->scheduler) handle->scheduler->close();
    if (!handle->engine->sleep_to_ram(opts_.ram_floor_bytes)) {
        handle->scheduler = std::make_unique<Scheduler>(
            *handle->engine, handle->fmt.stop_ids(), max_queue_.load(std::memory_order_acquire));
        std::lock_guard lk(router_mu_);
        target->state = ModelState::ready;
        router_cv_.notify_all();
        return {RouterError::unsupported, "model runtime does not support RAM parking"};
    }
    {
        std::lock_guard lk(router_mu_);
        for (int dev : target->spec.device_indices) {
            if (const auto it = card_owner_.find(dev);
                it != card_owner_.end() && it->second == target->id) {
                card_owner_.erase(it);
            }
        }
        target->parked_bytes = vram_bytes;
        parked_total_bytes_.fetch_add(vram_bytes, std::memory_order_acq_rel);
        target->state = ModelState::parked;
    }
    router_cv_.notify_all();
    return {RouterError::none, {}};
}

RouterResult ModelRouter::wake(std::string_view id) { return load(id); }

RouterResult ModelRouter::for_each_ready_engine(std::string_view id,
                                                const std::function<void(Engine&)>& fn) {
    std::vector<std::shared_ptr<ModelSlot>> targets;
    {
        std::lock_guard lk(router_mu_);
        if (id.empty()) {
            targets = catalog_;
        } else {
            auto s = find_slot_locked(id);
            if (!s) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
            targets.push_back(std::move(s));
        }
    }
    for (const auto& s : targets) {
        std::shared_ptr<ModelHandle> handle;
        {
            std::lock_guard lk(router_mu_);
            if (s->state != ModelState::ready || !s->handle) continue;
            s->state = ModelState::draining;
            handle = s->handle;
        }
        struct Restore {
            ModelRouter& self;
            const std::shared_ptr<ModelSlot>& slot;
            ~Restore() noexcept {
                {
                    std::lock_guard lk(self.router_mu_);
                    if (slot->state == ModelState::draining && !self.closed_) slot->state = ModelState::ready;
                }
                self.router_cv_.notify_all();
            }
        } guard{*this, s};
        wait_slot_drained(s);
        if (handle && handle->engine) fn(*handle->engine);
    }
    return {RouterError::none, {}};
}

RouterResult ModelRouter::clear_caches(std::string_view id, tier::TierMask mask) {
    return for_each_ready_engine(id, [mask](Engine& eng) { eng.clear_caches(mask); });
}

RouterResult ModelRouter::force_park_caches(std::string_view id, std::size_t* parked_out) {
    std::size_t total = 0;
    const RouterResult r =
        for_each_ready_engine(id, [&](Engine& eng) { total += eng.flush_kv_to_disk(); });
    if (parked_out != nullptr) *parked_out = total;
    return r;
}

std::vector<LoraAdapterSpec> ModelRouter::configured_loras(std::string_view id) const {
    std::lock_guard lk(router_mu_);
    const auto s = find_slot_locked(id);
    if (!s) return {};
    return s->spec.engine_options.loras;
}

RouterResult ModelRouter::reload_with_loras(std::string_view id,
                                            std::vector<LoraAdapterSpec> loras) {
    std::shared_ptr<ModelSlot> slot;
    std::shared_ptr<ModelHandle> old_handle;
    ModelSpec prev_spec{};
    ModelSpec next_spec{};
    bool was_ready = false;
    {
        std::lock_guard lk(router_mu_);
        slot = find_slot_locked(id);
        if (!slot) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
        if (slot->state == ModelState::loading || slot->state == ModelState::draining) {
            return {RouterError::busy, "model is currently transitioning"};
        }
        if (slot->state != ModelState::ready) {
            slot->spec.engine_options.loras = std::move(loras);
            return {RouterError::none, {}};
        }
        if (!factory_) {
            return {RouterError::unsupported, "model factory not configured for LoRA reload"};
        }
        was_ready = true;
        prev_spec = slot->spec;
        next_spec = slot->spec;
        next_spec.engine_options.loras = loras;
        slot->state = ModelState::draining;
    }
    if (!was_ready) return {RouterError::none, {}};

    wait_slot_drained(slot);
    {
        std::lock_guard lk(router_mu_);
        old_handle = std::move(slot->handle);
        slot->state = ModelState::loading;
    }
    if (old_handle && old_handle->scheduler) old_handle->scheduler->close();
    old_handle.reset();

    auto open_for = [&](const ModelSpec& sp) -> std::shared_ptr<ModelHandle> {
        LoadedModel loaded = factory_(sp);
        if (!loaded.engine) throw std::runtime_error("model factory returned null engine");
        return std::make_shared<ModelHandle>(
            slot->id, sp.device_indices, sp.max_model_len, slot->created, sp.sampling_defaults,
            std::move(loaded.engine), std::move(loaded.fmt),
            max_queue_.load(std::memory_order_acquire));
    };

    std::string err;
    std::shared_ptr<ModelHandle> committed;
    try {
        committed = open_for(next_spec);
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "unknown error reloading model with LoRA";
    }

    if (committed) {
        std::lock_guard lk(router_mu_);
        slot->spec.engine_options.loras = std::move(loras);
        slot->handle = std::move(committed);
        slot->state = ModelState::ready;
        slot->last_error.clear();
        router_cv_.notify_all();
        return {RouterError::none, {}};
    }

    std::shared_ptr<ModelHandle> restored;
    try {
        restored = open_for(prev_spec);
    } catch (...) {
        restored.reset();
    }
    {
        std::lock_guard lk(router_mu_);
        if (restored) {
            slot->handle = std::move(restored);
            slot->state = ModelState::ready;
        } else {
            for (int dev : slot->spec.device_indices) {
                if (const auto it = card_owner_.find(dev);
                    it != card_owner_.end() && it->second == slot->id) {
                    card_owner_.erase(it);
                }
            }
            slot->handle.reset();
            slot->state = ModelState::unloaded;
            slot->last_error = err;
        }
        router_cv_.notify_all();
    }
    return {RouterError::load_failed, err};
}

bool ModelRouter::cancel_request(std::string_view id, CancelReason reason) {
    if (id.empty()) return false;
    std::vector<std::shared_ptr<ModelHandle>> handles;
    {
        std::lock_guard lk(router_mu_);
        for (const auto& s : catalog_) {
            if (s->handle) handles.push_back(s->handle);
        }
    }
    for (const auto& h : handles) {
        if (h && h->scheduler && h->scheduler->cancel_by_id(id, reason)) return true;
    }
    return false;
}

std::vector<JobSnapshot> ModelRouter::in_flight_requests() const {
    std::vector<std::shared_ptr<ModelHandle>> handles;
    {
        std::lock_guard lk(router_mu_);
        for (const auto& s : catalog_) {
            if (s->handle) handles.push_back(s->handle);
        }
    }
    std::vector<JobSnapshot> out;
    for (const auto& h : handles) {
        if (!h || !h->scheduler) continue;
        std::vector<JobSnapshot> sub = h->scheduler->in_flight();
        for (JobSnapshot& js : sub) {
            if (js.model_id.empty()) js.model_id = h->model_id;
            out.push_back(std::move(js));
        }
    }
    return out;
}

void ModelRouter::set_max_queue(int max_queue) noexcept {
    const int clamped = std::max(0, max_queue);
    max_queue_.store(clamped, std::memory_order_release);
    std::vector<std::shared_ptr<ModelHandle>> handles;
    {
        std::lock_guard lk(router_mu_);
        for (const auto& s : catalog_) {
            if (s->handle) handles.push_back(s->handle);
        }
    }
    for (const auto& h : handles) {
        if (h && h->scheduler) h->scheduler->set_max_queue(clamped);
    }
}

int ModelRouter::active_max_batch() const noexcept {
    std::lock_guard lk(router_mu_);
    int limit = 1;
    bool any_ready = false;
    for (const auto& s : catalog_) {
        if (s->state == ModelState::ready && s->handle && s->handle->engine) {
            const int cap = std::max(1, s->handle->engine->max_batch());
            limit = any_ready ? std::min(limit, cap) : cap;
            any_ready = true;
        }
    }
    return limit;
}

bool ModelRouter::set_max_batch_limit(int max_batch) noexcept {
    if (max_batch < 1) return false;
    std::vector<std::shared_ptr<ModelHandle>> handles;
    {
        std::lock_guard lk(router_mu_);
        for (const auto& s : catalog_) {
            if (s->state == ModelState::ready && s->handle && s->handle->engine) {
                if (max_batch > std::max(1, s->handle->engine->max_batch())) return false;
                handles.push_back(s->handle);
            }
        }
        if (handles.empty() && max_batch != 1) return false;
    }
    for (const auto& h : handles) {
        if (!h->engine->set_max_batch_limit(max_batch)) return false;
    }
    return true;
}

int ModelRouter::ready_count() const noexcept {
    std::lock_guard lk(router_mu_);
    int count = 0;
    for (const auto& s : catalog_) {
        if (s->state == ModelState::ready) ++count;
    }
    return count;
}

void ModelRouter::begin_drain() noexcept {
    {
        std::lock_guard lk(router_mu_);
        draining_ = true;
    }
    router_cv_.notify_all();
}

void ModelRouter::close() noexcept {
    {
        std::lock_guard wlk(watchdog_mu_);
        stop_watchdog_ = true;
    }
    watchdog_cv_.notify_all();
    if (watchdog_thread_.joinable()) watchdog_thread_.join();

    std::vector<std::shared_ptr<ModelHandle>> handles;
    {
        std::lock_guard lk(router_mu_);
        draining_ = true;
        closed_ = true;
        for (const auto& s : catalog_) {
            if (s->handle) handles.push_back(std::move(s->handle));
            s->parked_bytes = 0;
            s->state = ModelState::unloaded;
        }
        card_owner_.clear();
        parked_total_bytes_.store(0, std::memory_order_release);
    }
    router_cv_.notify_all();
    for (auto& h : handles) {
        if (h && h->scheduler) h->scheduler->close();
        if (h && h->engine) {
            try { (void)h->engine->flush_kv_to_disk(); } catch (...) {}
        }
    }
    handles.clear();
}

std::size_t ModelRouter::current_mem_avail_bytes() const noexcept {
    if (opts_.mem_avail_fn) {
        try { return opts_.mem_avail_fn(); } catch (...) { return 0; }
    }
    return os::host_mem_info().effective_available_bytes();
}

void ModelRouter::watchdog_loop() {
    try {
        std::unique_lock wlk(watchdog_mu_);
        const auto interval = std::chrono::milliseconds(std::max(5, opts_.park_monitor_interval_ms));
        while (!stop_watchdog_) {
            watchdog_cv_.wait_for(wlk, interval, [&] { return stop_watchdog_; });
            if (stop_watchdog_) break;
            wlk.unlock();

            if (parked_total_bytes_.load(std::memory_order_acquire) > 0 &&
                current_mem_avail_bytes() < opts_.ram_floor_bytes) {
                std::shared_ptr<ModelHandle> evicted_handle;
                {
                    std::lock_guard lk(router_mu_);
                    std::shared_ptr<ModelSlot> oldest;
                    for (const auto& s : catalog_) {
                        if (s->state != ModelState::parked) continue;
                        if (!oldest || s->last_used_tick < oldest->last_used_tick) oldest = s;
                    }
                    if (oldest) {
                        const std::size_t pb = oldest->parked_bytes;
                        evicted_handle = std::move(oldest->handle);
                        oldest->parked_bytes = 0;
                        oldest->state = ModelState::unloaded;
                        parked_total_bytes_.fetch_sub(pb, std::memory_order_acq_rel);
                        router_cv_.notify_all();
                    }
                }
                evicted_handle.reset();
            }

            wlk.lock();
        }
    } catch (const std::exception& e) {
        log::error(std::string("ModelRouter watchdog error: ") + e.what());
    } catch (...) {
        log::error("ModelRouter watchdog error: unknown exception");
    }
}

}  // namespace seppia::serve
