#include "serve/history.h"

#include "core/os.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <utility>

namespace seppia::serve {
namespace {

template <class T>
Json opt_json(const std::optional<T>& v) {
    return v.has_value() ? Json(*v) : Json();
}

Json tier_usage_json(const std::optional<tier::Usage>& u) {
    if (!u.has_value()) return nullptr;
    return Json{
        {"slots_used", u->slots_used},
        {"used_bytes", u->used_bytes},
        {"budget_bytes", u->budget_bytes},
    };
}

Json gpu_sample_json(const GpuHistorySample& g) {
    return Json{
        {"device_index", g.device_index},
        {"vram_used_bytes", opt_json(g.vram_used_bytes)},
        {"vram_total_bytes", opt_json(g.vram_total_bytes)},
        {"util_pct", opt_json(g.util_pct)},
        {"mem_util_pct", opt_json(g.mem_util_pct)},
        {"temp_c", opt_json(g.temp_c)},
        {"power_w", opt_json(g.power_w)},
        {"throttle_mask", g.throttle_mask},
    };
}

Json sample_to_json(const HistorySample& s) {
    Json gpus = Json::array();
    for (const GpuHistorySample& g : s.gpus) gpus.push_back(gpu_sample_json(g));
    return Json{
        {"ts_ms", s.ts_ms},
        {"ts_utc", s.ts_utc},
        {"gpus", std::move(gpus)},
        {"vram_used_bytes", opt_json(s.vram_used_bytes)},
        {"vram_total_bytes", opt_json(s.vram_total_bytes)},
        {"gpu_util_pct", opt_json(s.gpu_util_pct)},
        {"gpu_mem_util_pct", opt_json(s.gpu_mem_util_pct)},
        {"gpu_temp_c", opt_json(s.gpu_temp_c)},
        {"gpu_power_w", opt_json(s.gpu_power_w)},
        {"ram_used_bytes", s.ram_used_bytes},
        {"ram_total_bytes", s.ram_total_bytes},
        {"cpu_pct", opt_json(s.cpu_pct)},
        {"decode_tok_s", s.decode_tok_s},
        {"prefill_tok_s", s.prefill_tok_s},
        {"spec_accept_rate", s.spec_accept_rate},
        {"kv_used_tokens", s.kv_used_tokens},
        {"kv_max_tokens", s.kv_max_tokens},
        {"kv_l1_ratio", s.kv_l1_ratio},
        {"kv_l2_ratio", s.kv_l2_ratio},
        {"kv_l3_ratio", s.kv_l3_ratio},
        {"running", s.running},
        {"waiting", s.waiting},
        {"batch_size", s.batch_size},
    };
}

Json request_to_json(const RequestRecord& r) {
    return Json{
        {"ts_utc", r.ts_utc},
        {"job_id", r.job_id},
        {"request_id", r.request_id},
        {"trace_id", r.trace_id},
        {"model", r.model},
        {"protocol", r.protocol},
        {"prompt_tokens", r.prompt_tokens},
        {"reused_tokens", r.reused_tokens},
        {"generated_tokens", r.generated_tokens},
        {"queue_wait_s", r.queue_wait_s},
        {"ttft_s", r.ttft_s},
        {"prefill_s", r.prefill_s},
        {"decode_s", r.decode_s},
        {"e2e_s", r.e2e_s},
        {"decode_tok_s", r.decode_tok_s},
        {"prefill_tok_s", r.prefill_tok_s},
        {"spec_accept_rate", r.spec_accept_rate},
        {"reuse", r.reuse},
        {"finish", r.finish},
    };
}

Json minmax_to_json(const MinMaxBucket& b) {
    return Json{
        {"count", b.count},
        {"ttft_min_s", b.ttft_min_s},
        {"ttft_max_s", b.ttft_max_s},
        {"decode_tok_s_min", b.decode_tok_s_min},
        {"decode_tok_s_max", b.decode_tok_s_max},
        {"prefill_tok_s_min", b.prefill_tok_s_min},
        {"prefill_tok_s_max", b.prefill_tok_s_max},
    };
}

Json log_entry_to_json(const log::Entry& e) {
    return Json{
        {"seq", e.seq},
        {"time", e.time},
        {"ts_utc", e.ts_utc},
        {"level", e.level},
        {"msg", e.message},
        {"request_id", e.request_id},
        {"trace_id", e.trace_id},
        {"span_id", e.span_id},
        {"model", e.model},
    };
}

Json percentiles_for(const Histogram& h) {
    return Json{
        {"p50", h.quantile(0.50)},
        {"p95", h.quantile(0.95)},
        {"p99", h.quantile(0.99)},
    };
}

Json perf_gates_json(const PerfGates& g) {
    Json notes = Json::array();
    for (const auto& [tag, count] : g.fallback_notes) {
        notes.push_back(Json{{"tag", tag}, {"count", count}});
    }
    return Json{
        {"decode_graph", g.decode_graph},
        {"spec_graph", g.spec_graph},
        {"mega_graph", g.mega_graph},
        {"wide_suffix", g.wide_suffix},
        {"batch_tree", g.batch_tree},
        {"l2_hints", g.l2_hints},
        {"l2_persist", g.l2_persist},
        {"prefill_gemm_pin", g.prefill_gemm_pin},
        {"sliding_l2_split", g.sliding_l2_split},
        {"moe_mma", g.moe_mma},
        {"fallback_notes", std::move(notes)},
    };
}

}  // namespace

void MinMaxBucket::observe(const RequestRecord& r) noexcept {
    if (count == 0) {
        ttft_min_s = ttft_max_s = r.ttft_s;
        decode_tok_s_min = decode_tok_s_max = r.decode_tok_s;
        prefill_tok_s_min = prefill_tok_s_max = r.prefill_tok_s;
    } else {
        ttft_min_s = std::min(ttft_min_s, r.ttft_s);
        ttft_max_s = std::max(ttft_max_s, r.ttft_s);
        decode_tok_s_min = std::min(decode_tok_s_min, r.decode_tok_s);
        decode_tok_s_max = std::max(decode_tok_s_max, r.decode_tok_s);
        prefill_tok_s_min = std::min(prefill_tok_s_min, r.prefill_tok_s);
        prefill_tok_s_max = std::max(prefill_tok_s_max, r.prefill_tok_s);
    }
    ++count;
}

Json stats_json(const LiveStats& s, const SchedulerStats& q,
                const telemetry::Snapshot* tel_opt) {
    const GenerateStats& lr = s.last_request;
    const telemetry::Snapshot tel = tel_opt ? *tel_opt : telemetry::sample();
    const int safe_prompt = std::max(0, lr.prompt_tokens);
    const int safe_reused = std::clamp(lr.reused_tokens, 0, safe_prompt);
    const int prefilled = safe_prompt - safe_reused;
    const double prefill_tok_s =
        lr.prefill_s > 0.0 ? static_cast<double>(prefilled) / lr.prefill_s : 0.0;
    const double decode_tok_s =
        (lr.decode_s > 0.0 && lr.generated_tokens > 1)
            ? static_cast<double>(lr.generated_tokens - 1) / lr.decode_s
            : 0.0;
    const double spec_tpr =
        lr.spec_rounds > 0
            ? static_cast<double>(lr.spec_accepted_tokens + lr.spec_rounds) /
                  static_cast<double>(lr.spec_rounds)
            : 0.0;

    Json loras = Json::array();
    for (const LoraAdapterInfo& lora : s.active_loras) {
        loras.push_back(Json{
            {"id", lora.id},
            {"path", lora.path_utf8},
            {"strength", lora.strength},
            {"mode", std::string(name_of(lora.mode))},
        });
    }

    return Json{
        {"model", s.model_id},
        {"gpu",
         {{"name", s.gpu_name},
          {"cc", s.gpu_cc},
          {"sms", s.gpu_sms},
          {"vram_used_bytes", s.vram_used_bytes},
          {"vram_total_bytes", s.vram_total_bytes},
          {"util_pct", opt_json(tel.gpu.util_pct)},
          {"mem_util_pct", opt_json(tel.gpu.mem_util_pct)},
          {"power_w", opt_json(tel.gpu.power_w)},
          {"power_limit_w", opt_json(tel.gpu.power_limit_w)},
          {"temp_c", opt_json(tel.gpu.temp_c)},
          {"ecc_corrected", opt_json(tel.gpu.ecc_corrected)},
          {"ecc_uncorrected", opt_json(tel.gpu.ecc_uncorrected)},
          {"throttle",
           {{"mask", tel.gpu.throttle_reasons_mask},
            {"thermal", tel.gpu.throttle_thermal},
            {"sw_thermal", tel.gpu.throttle_sw_thermal},
            {"power", tel.gpu.throttle_power},
            {"hw_slowdown", tel.gpu.throttle_hw_slowdown}}}}},
        {"system",
         {{"cpu_name", tel.system.cpu_name},
          {"cpu_pct", opt_json(tel.system.cpu_pct)},
          {"ram_used_bytes", tel.system.ram_used_bytes},
          {"ram_total_bytes", tel.system.ram_total_bytes},
          {"swap_used_bytes", tel.system.swap_used_bytes},
          {"swap_total_bytes", tel.system.swap_total_bytes}}},
        {"ready_s", s.ready_s},
        {"precision", s.precision_name},
        {"dense", s.dense_summary},
        {"kv",
         {{"format", std::string(kv::name_of(s.kv_format))},
          {"bytes", s.kv_bytes},
          {"vmm_committed_bytes", s.kv_vmm_committed_bytes},
          {"vmm_reserved_bytes", s.kv_vmm_reserved_bytes},
          {"used_tokens", s.used_ctx_tokens},
          {"max_tokens", s.max_ctx_tokens}}},
        {"prefill_chunk_tokens", s.prefill_chunk_tokens},
        {"drafter",
         {{"kind", std::string(draft::name_of(s.drafter))},
          {"label", s.drafter_label},
          {"min_confidence", s.drafter_min_confidence},
          {"workspace_bytes", s.drafter_workspace_bytes}}},
        {"edit", std::string(edit::name_of(s.edit_kind))},
        {"has_vision", s.has_vision},
        {"batch",
         {{"current", s.batch_size_current},
          {"max", std::max(1, s.batch_size_max)}}},
        {"preemptions", s.preemptions},
        {"perf_gates", perf_gates_json(s.perf_gates)},
        {"spill",
         {{"active", s.spill.is_active},
          {"mode", std::string(name_of(s.spill.mode))},
          {"hit_pct", s.spill.hit_pct},
          {"cpu_misses", s.spill.cpu_misses},
          {"promotions", s.spill.promotions},
          {"crossover_tokens", s.spill.crossover_tokens},
          {"miss_frac_ema", s.spill.miss_frac_ema}}},
        {"active_loras", std::move(loras)},
        {"parking",
         {{"host", tier_usage_json(s.parking.host)},
          {"disk", tier_usage_json(s.parking.disk)}}},
        {"queue",
         {{"running", q.running},
          {"waiting", q.waiting},
          {"max_queue", q.max_queue}}},
        {"last_request",
         {{"prompt_tokens", safe_prompt},
          {"reused_tokens", safe_reused},
          {"generated_tokens", lr.generated_tokens},
          {"queue_wait_s", lr.queue_wait_s},
          {"prefill_s", lr.prefill_s},
          {"decode_s", lr.decode_s},
          {"ttft_s", lr.ttft_s},
          {"prefill_tok_s", prefill_tok_s},
          {"decode_tok_s", decode_tok_s},
          {"spec_rounds", lr.spec_rounds},
          {"spec_accepted_tokens", lr.spec_accepted_tokens},
          {"spec_tokens_per_round", spec_tpr},
          {"reuse", std::string(name_of(lr.reuse))},
          {"finish", std::string(name_of(lr.finish))}}},
    };
}

RequestRecord build_request_record(const Job& job, std::string_view model_id,
                                   std::string_view protocol, const GenerateStats& stats,
                                   int output_tokens, double e2e_s, double ttft_s,
                                   double spec_rate, const std::optional<std::string>& finish_str) {
    const int in_tok = std::max(0, static_cast<int>(job.prompt_ids.size()));
    const int safe_reused = std::clamp(stats.reused_tokens, 0, in_tok);
    const int prefilled = in_tok - safe_reused;
    const double prefill_tok_s =
        stats.prefill_s > 0.0 ? static_cast<double>(prefilled) / stats.prefill_s : 0.0;
    const double decode_tok_s =
        (stats.decode_s > 0.0 && output_tokens > 1)
            ? static_cast<double>(output_tokens - 1) / stats.decode_s
            : 0.0;
    return RequestRecord{
        .ts_utc = os::utc_time_iso8601_ms(),
        .job_id = job.id,
        .request_id = job.request_id,
        .trace_id = job.trace_id,
        .model = std::string(model_id),
        .protocol = std::string(protocol),
        .prompt_tokens = in_tok,
        .reused_tokens = safe_reused,
        .generated_tokens = output_tokens,
        .queue_wait_s = stats.queue_wait_s,
        .ttft_s = ttft_s,
        .prefill_s = stats.prefill_s,
        .decode_s = stats.decode_s,
        .e2e_s = e2e_s,
        .decode_tok_s = decode_tok_s,
        .prefill_tok_s = prefill_tok_s,
        .spec_accept_rate = spec_rate,
        .reuse = std::string(name_of(stats.reuse)),
        .finish = finish_str.value_or(std::string(name_of(stats.finish))),
    };
}

StatsHistory::StatsHistory(std::size_t capacity, int interval_ms)
    : capacity_(std::min(capacity, k_max_capacity)),
      interval_ms_(std::max(10, interval_ms)) {}

StatsHistory::~StatsHistory() noexcept {
    stop_sampler();
    close_all_sse();
}

void StatsHistory::start_sampler(std::function<HistorySample()> sample_fn, int interval_ms) {
    if (capacity_ == 0 || !sample_fn) return;
    stop_sampler();
    interval_ms_ = std::max(10, interval_ms);
    {
        std::lock_guard lk(sampler_mu_);
        stop_sampler_ = false;
    }
    sampler_thread_ = std::thread([this, fn = std::move(sample_fn), ms = interval_ms_] {
        std::unique_lock lk(sampler_mu_);
        while (!stop_sampler_) {
            lk.unlock();
            try {
                HistorySample s = fn();
                {
                    std::lock_guard hlk(history_mu_);
                    last_error_.clear();
                }
                record_sample(std::move(s));
            } catch (const std::exception& e) {
                std::lock_guard hlk(history_mu_);
                last_error_ = e.what();
            } catch (...) {
                std::lock_guard hlk(history_mu_);
                last_error_ = "unknown sampler error";
            }
            lk.lock();
            if (stop_sampler_) break;
            sampler_cv_.wait_for(lk, std::chrono::milliseconds(ms), [&] { return stop_sampler_; });
        }
    });
}

void StatsHistory::stop_sampler() noexcept {
    {
        std::lock_guard lk(sampler_mu_);
        stop_sampler_ = true;
    }
    sampler_cv_.notify_all();
    if (sampler_thread_.joinable()) sampler_thread_.join();
}

void StatsHistory::record_sample(HistorySample sample) {
    if (sample.ts_utc.empty()) sample.ts_utc = os::utc_time_iso8601_ms();
    if (sample.ts_ms == 0) {
        sample.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::system_clock::now().time_since_epoch())
                           .count();
    }
    if (!sample.gpus.empty() && !sample.vram_used_bytes.has_value()) {
        const GpuHistorySample& p = sample.gpus[0];
        sample.vram_used_bytes = p.vram_used_bytes;
        sample.vram_total_bytes = p.vram_total_bytes;
        sample.gpu_util_pct = p.util_pct;
        sample.gpu_mem_util_pct = p.mem_util_pct;
        sample.gpu_temp_c = p.temp_c;
        sample.gpu_power_w = p.power_w;
    }
    const std::string payload = dump(sample_to_json(sample));
    if (capacity_ > 0) {
        std::lock_guard lk(history_mu_);
        while (samples_.size() >= capacity_) samples_.pop_front();
        samples_.push_back(std::move(sample));
    }
    broadcast_sse("sample", payload);
}

void StatsHistory::record_request(RequestRecord record) {
    if (record.ts_utc.empty()) record.ts_utc = os::utc_time_iso8601_ms();
    const std::string payload = dump(request_to_json(record));
    {
        std::lock_guard lk(history_mu_);
        if (record.reused_tokens > 0) {
            hot_minmax_.observe(record);
        } else {
            cold_minmax_.observe(record);
        }
        while (recent_requests_.size() >= k_recent_requests_cap) recent_requests_.pop_front();
        recent_requests_.push_back(std::move(record));
    }
    broadcast_sse("request", payload);
}

void StatsHistory::record_log(const log::Entry& entry) {
    const std::string payload = dump(log_entry_to_json(entry));
    broadcast_sse("log", payload);
}

void StatsHistory::broadcast_sse(std::string_view event_name, std::string_view json_payload) {
    std::vector<std::shared_ptr<SseSubscriber>> targets;
    {
        std::lock_guard lk(sse_broker_mu_);
        if (subscribers_.empty()) return;
        targets.reserve(subscribers_.size());
        auto it = subscribers_.begin();
        while (it != subscribers_.end()) {
            if (!(*it) || (*it)->handle.is_closed()) {
                it = subscribers_.erase(it);
            } else {
                targets.push_back(*it);
                ++it;
            }
        }
    }
    if (targets.empty()) return;

    std::string frame;
    frame.reserve(event_name.size() + json_payload.size() + 18);
    frame += "event: ";
    frame += event_name;
    frame += "\ndata: ";
    frame += json_payload;
    frame += "\n\n";

    for (const auto& sub : targets) {
        bool wake = false;
        {
            std::lock_guard slk(sub->mu);
            if (!sub->closed) {
                while (sub->frames.size() >= k_sse_subscriber_queue_cap) sub->frames.pop_front();
                sub->frames.push_back(frame);
                wake = true;
            }
        }
        if (wake) sub->handle.wake_sse();
    }
}

void StatsHistory::remove_subscriber(const std::shared_ptr<SseSubscriber>& sub) {
    std::lock_guard lk(sse_broker_mu_);
    subscribers_.erase(std::remove(subscribers_.begin(), subscribers_.end(), sub),
                       subscribers_.end());
}

bool StatsHistory::attach_sse(AsyncResponseHandle handle,
                              std::vector<std::pair<std::string, std::string>> headers,
                              int max_events) {
    auto sub = std::make_shared<SseSubscriber>();
    sub->handle = handle;
    sub->max_events = std::max(0, max_events);
    {
        std::lock_guard lk(sse_broker_mu_);
        subscribers_.erase(
            std::remove_if(subscribers_.begin(), subscribers_.end(),
                           [](const std::shared_ptr<SseSubscriber>& s) {
                               return !s || s->handle.is_closed();
                           }),
            subscribers_.end());
        if (subscribers_.size() >= k_max_sse_subscribers) return false;
        subscribers_.push_back(sub);
    }

    SseStreamHandler sse;
    sse.headers = std::move(headers);
    sse.pump = [this, sub](std::string& out) -> bool {
        bool done = false;
        {
            std::lock_guard slk(sub->mu);
            while (!sub->frames.empty()) {
                if (sub->max_events > 0 && sub->emitted >= sub->max_events) {
                    sub->closed = true;
                    break;
                }
                out += sub->frames.front();
                sub->frames.pop_front();
                ++sub->emitted;
            }
            if (sub->max_events > 0 && sub->emitted >= sub->max_events) sub->closed = true;
            done = sub->closed;
        }
        if (done) {
            remove_subscriber(sub);
            return false;
        }
        return true;
    };
    sse.on_disconnect = [this, sub] {
        {
            std::lock_guard slk(sub->mu);
            sub->closed = true;
            sub->frames.clear();
        }
        remove_subscriber(sub);
    };
    handle.start_sse(std::move(sse));
    return true;
}

std::size_t StatsHistory::sse_subscriber_count() const {
    std::lock_guard lk(sse_broker_mu_);
    return subscribers_.size();
}

void StatsHistory::close_all_sse() noexcept {
    std::vector<std::shared_ptr<SseSubscriber>> targets;
    {
        std::lock_guard lk(sse_broker_mu_);
        targets.swap(subscribers_);
    }
    for (const auto& sub : targets) {
        if (!sub) continue;
        {
            std::lock_guard slk(sub->mu);
            sub->closed = true;
            sub->frames.clear();
        }
        sub->handle.wake_sse();
    }
}

Json StatsHistory::history_json(const Metrics* metrics) const {
    std::vector<HistorySample> s_copy;
    std::vector<RequestRecord> r_copy;
    MinMaxBucket cold{};
    MinMaxBucket hot{};
    std::string err;
    {
        std::lock_guard lk(history_mu_);
        s_copy.assign(samples_.begin(), samples_.end());
        r_copy.assign(recent_requests_.begin(), recent_requests_.end());
        cold = cold_minmax_;
        hot = hot_minmax_;
        err = last_error_;
    }
    Json samples_arr = Json::array();
    for (const HistorySample& s : s_copy) samples_arr.push_back(sample_to_json(s));
    Json reqs_arr = Json::array();
    for (const RequestRecord& r : r_copy) reqs_arr.push_back(request_to_json(r));

    Json pcts = Json::object();
    if (metrics != nullptr) {
        pcts["ttft_s"] = percentiles_for(metrics->ttft_histogram());
        pcts["itl_s"] = percentiles_for(metrics->itl_histogram());
        pcts["tpot_s"] = percentiles_for(metrics->tpot_histogram());
    } else {
        const Json zero{{"p50", 0.0}, {"p95", 0.0}, {"p99", 0.0}};
        pcts["ttft_s"] = zero;
        pcts["itl_s"] = zero;
        pcts["tpot_s"] = zero;
    }

    return Json{
        {"capacity", capacity_},
        {"interval_s", interval_s()},
        {"count", samples_arr.size()},
        {"samples", std::move(samples_arr)},
        {"recent_requests", std::move(reqs_arr)},
        {"percentiles", std::move(pcts)},
        {"minmax", {{"cold", minmax_to_json(cold)}, {"hot", minmax_to_json(hot)}}},
        {"error", err.empty() ? Json() : Json(err)},
    };
}

}  // namespace seppia::serve
