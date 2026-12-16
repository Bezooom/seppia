#include "serve/metrics.h"

#include "serve/telemetry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace seppia::serve {
namespace {

struct RejectMeta {
    const char* code;
    const char* reason;
};

constexpr std::array<RejectMeta, static_cast<std::size_t>(RejectReason::count)> k_reject_meta = {{
    {"400", "bad_request"},
    {"401", "unauthorized"},
    {"404", "unknown_model"},
    {"404", "not_found"},
    {"411", "length_required"},
    {"413", "payload_too_large"},
    {"431", "header_too_large"},
    {"429", "rate_limited"},
    {"503", "server_busy"},
    {"503", "draining"},
    {"500", "internal_error"},
}};

void append_fmt(std::string& out, const char* fmt, double v) {
    char buf[64];
    const int n = std::snprintf(buf, sizeof(buf), fmt, v);
    if (n > 0) out.append(buf, static_cast<std::size_t>(n));
}

void render_histogram(std::string& out, std::string_view name, std::string_view help,
                      const LatencyHistogram& h) {
    out += "# HELP ";
    out += name;
    out += ' ';
    out += help;
    out += "\n# TYPE ";
    out += name;
    out += " histogram\n";

    uint64_t cumulative = 0;
    for (std::size_t i = 0; i < LatencyHistogram::k_bucket_count; ++i) {
        cumulative += h.buckets[i].load(std::memory_order_relaxed);
        out += name;
        out += "_bucket{le=\"";
        append_fmt(out, "%.6g", LatencyHistogram::k_bounds_s[i]);
        out += "\"} ";
        out += std::to_string(cumulative);
        out += '\n';
    }
    cumulative += h.buckets[LatencyHistogram::k_bucket_count].load(std::memory_order_relaxed);
    out += name;
    out += "_bucket{le=\"+Inf\"} ";
    out += std::to_string(cumulative);
    out += '\n';

    const double sum_s = static_cast<double>(h.sum_us.load(std::memory_order_relaxed)) * 1e-6;
    out += name;
    out += "_sum ";
    append_fmt(out, "%.6f", sum_s);
    out += '\n';

    out += name;
    out += "_count ";
    out += std::to_string(cumulative);
    out += '\n';
}

}  // namespace

void LatencyHistogram::observe(double value_s) noexcept {
    if (!std::isfinite(value_s) || value_s < 0.0) return;
    std::size_t idx = k_bucket_count;
    for (std::size_t i = 0; i < k_bucket_count; ++i) {
        if (value_s <= k_bounds_s[i]) {
            idx = i;
            break;
        }
    }
    buckets[idx].fetch_add(1, std::memory_order_relaxed);
    const double us = std::min(value_s * 1e6, static_cast<double>(std::numeric_limits<uint64_t>::max() / 2));
    sum_us.fetch_add(static_cast<uint64_t>(us), std::memory_order_relaxed);
}

std::string Metrics::escape_label(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (const char c : raw) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    return out;
}

void Metrics::register_model(std::string_view model_id) {
    if (model_id.empty()) return;
    std::lock_guard lk(models_mu_);
    const std::string key(model_id);
    if (!model_counters_.contains(key)) {
        model_counters_.emplace(key, std::make_unique<ModelCounters>());
    }
}

Metrics::ModelCounters* Metrics::find_or_fallback(std::string_view model_id) const {
    std::lock_guard lk(models_mu_);
    const auto it = model_counters_.find(std::string(model_id));
    if (it != model_counters_.end()) return it->second.get();
    return &fallback_counters_;
}

void Metrics::record_rejection(int /*http_code*/, RejectReason reason) noexcept {
    const auto idx = static_cast<std::size_t>(reason);
    if (idx < rejections_.size()) {
        rejections_[idx].fetch_add(1, std::memory_order_relaxed);
    }
}

void Metrics::record_tokens(std::string_view model_id, int prompt_tokens, int reused_tokens,
                            int generated_tokens) {
    ModelCounters* c = find_or_fallback(model_id);
    if (prompt_tokens > 0) {
        c->prompt_tokens.fetch_add(static_cast<uint64_t>(prompt_tokens), std::memory_order_relaxed);
        c->prefix_queries_tokens.fetch_add(static_cast<uint64_t>(prompt_tokens),
                                           std::memory_order_relaxed);
    }
    if (reused_tokens > 0) {
        c->prefix_hits_tokens.fetch_add(static_cast<uint64_t>(reused_tokens),
                                        std::memory_order_relaxed);
    }
    if (generated_tokens > 0) {
        c->generated_tokens.fetch_add(static_cast<uint64_t>(generated_tokens),
                                      std::memory_order_relaxed);
    }
}

std::string Metrics::render_prometheus(const ModelRouter* router,
                                       std::span<const int> gpu_devices) const {
    std::string out;
    out.reserve(4096);

    const std::vector<ModelSnapshot> snaps = router ? router->list() : std::vector<ModelSnapshot>{};

    out += "# HELP seppia_requests_running Number of currently running requests per model.\n";
    out += "# TYPE seppia_requests_running gauge\n";
    for (const ModelSnapshot& s : snaps) {
        out += "seppia_requests_running{model=\"" + escape_label(s.id) + "\"} " +
               std::to_string(s.queue.running) + "\n";
    }

    out += "# HELP seppia_requests_waiting Number of waiting requests per model.\n";
    out += "# TYPE seppia_requests_waiting gauge\n";
    for (const ModelSnapshot& s : snaps) {
        out += "seppia_requests_waiting{model=\"" + escape_label(s.id) + "\"} " +
               std::to_string(s.queue.waiting) + "\n";
    }

    out += "# HELP seppia_kv_cache_usage_ratio Ratio of used KV context tokens to max context tokens.\n";
    out += "# TYPE seppia_kv_cache_usage_ratio gauge\n";
    for (const ModelSnapshot& s : snaps) {
        double ratio = 0.0;
        if (s.live.has_value() && s.live->max_ctx_tokens > 0) {
            ratio = std::clamp(static_cast<double>(s.live->used_ctx_tokens) /
                                   static_cast<double>(s.live->max_ctx_tokens),
                               0.0, 1.0);
        }
        out += "seppia_kv_cache_usage_ratio{model=\"" + escape_label(s.id) + "\"} ";
        append_fmt(out, "%.6f", ratio);
        out += "\n";
    }

    out += "# HELP seppia_model_loaded Model lifecycle state indicator (1 for active state).\n";
    out += "# TYPE seppia_model_loaded gauge\n";
    for (const ModelSnapshot& s : snaps) {
        out += "seppia_model_loaded{model=\"" + escape_label(s.id) + "\",state=\"" +
               std::string(name_of(s.state)) + "\"} 1\n";
    }

    out += "# HELP seppia_requests_rejected_total Total rejected HTTP requests by code and reason.\n";
    out += "# TYPE seppia_requests_rejected_total counter\n";
    for (std::size_t i = 0; i < rejections_.size(); ++i) {
        const uint64_t val = rejections_[i].load(std::memory_order_relaxed);
        out += "seppia_requests_rejected_total{code=\"";
        out += k_reject_meta[i].code;
        out += "\",reason=\"";
        out += k_reject_meta[i].reason;
        out += "\"} ";
        out += std::to_string(val);
        out += "\n";
    }

    struct CounterSnap {
        std::string id;
        uint64_t hits = 0;
        uint64_t queries = 0;
        uint64_t prompt = 0;
        uint64_t generated = 0;
    };
    std::vector<CounterSnap> csnaps;
    {
        std::lock_guard lk(models_mu_);
        csnaps.reserve(model_counters_.size());
        for (const auto& [id, ptr] : model_counters_) {
            csnaps.push_back(CounterSnap{
                id,
                ptr->prefix_hits_tokens.load(std::memory_order_relaxed),
                ptr->prefix_queries_tokens.load(std::memory_order_relaxed),
                ptr->prompt_tokens.load(std::memory_order_relaxed),
                ptr->generated_tokens.load(std::memory_order_relaxed),
            });
        }
    }
    std::sort(csnaps.begin(), csnaps.end(),
              [](const CounterSnap& a, const CounterSnap& b) { return a.id < b.id; });

    out += "# HELP seppia_prefix_cache_hits_tokens_total Total prompt tokens served from prefix cache.\n";
    out += "# TYPE seppia_prefix_cache_hits_tokens_total counter\n";
    for (const CounterSnap& c : csnaps) {
        out += "seppia_prefix_cache_hits_tokens_total{model=\"" + escape_label(c.id) + "\"} " +
               std::to_string(c.hits) + "\n";
    }

    out += "# HELP seppia_prefix_cache_queries_tokens_total Total prompt tokens queried against prefix cache.\n";
    out += "# TYPE seppia_prefix_cache_queries_tokens_total counter\n";
    for (const CounterSnap& c : csnaps) {
        out += "seppia_prefix_cache_queries_tokens_total{model=\"" + escape_label(c.id) + "\"} " +
               std::to_string(c.queries) + "\n";
    }

    out += "# HELP seppia_tokens_prompt_total Total prompt tokens processed.\n";
    out += "# TYPE seppia_tokens_prompt_total counter\n";
    for (const CounterSnap& c : csnaps) {
        out += "seppia_tokens_prompt_total{model=\"" + escape_label(c.id) + "\"} " +
               std::to_string(c.prompt) + "\n";
    }

    out += "# HELP seppia_tokens_generated_total Total completion tokens generated.\n";
    out += "# TYPE seppia_tokens_generated_total counter\n";
    for (const CounterSnap& c : csnaps) {
        out += "seppia_tokens_generated_total{model=\"" + escape_label(c.id) + "\"} " +
               std::to_string(c.generated) + "\n";
    }

    std::vector<int> devs(gpu_devices.begin(), gpu_devices.end());
    if (devs.empty()) {
        for (const ModelSnapshot& s : snaps) {
            for (int d : s.device_indices) {
                if (std::find(devs.begin(), devs.end(), d) == devs.end()) devs.push_back(d);
            }
        }
    }
    std::sort(devs.begin(), devs.end());
    devs.erase(std::unique(devs.begin(), devs.end()), devs.end());
    if (!devs.empty()) {
        out += "# HELP seppia_gpu_vram_used_bytes GPU VRAM used in bytes.\n";
        out += "# TYPE seppia_gpu_vram_used_bytes gauge\n";
        out += "# HELP seppia_gpu_vram_total_bytes GPU VRAM total in bytes.\n";
        out += "# TYPE seppia_gpu_vram_total_bytes gauge\n";
        out += "# HELP seppia_gpu_temp_celsius GPU temperature in Celsius.\n";
        out += "# TYPE seppia_gpu_temp_celsius gauge\n";
        out += "# HELP seppia_gpu_power_watts GPU power draw in watts.\n";
        out += "# TYPE seppia_gpu_power_watts gauge\n";
        for (int dev : devs) {
            const telemetry::GpuMetrics gm = telemetry::sample_gpu(dev);
            const std::string dlabel = std::to_string(dev);
            if (gm.vram_used_bytes.has_value()) {
                out += "seppia_gpu_vram_used_bytes{device=\"" + dlabel + "\"} " +
                       std::to_string(*gm.vram_used_bytes) + "\n";
            }
            if (gm.vram_total_bytes.has_value()) {
                out += "seppia_gpu_vram_total_bytes{device=\"" + dlabel + "\"} " +
                       std::to_string(*gm.vram_total_bytes) + "\n";
            }
            if (gm.temp_c.has_value()) {
                out += "seppia_gpu_temp_celsius{device=\"" + dlabel + "\"} " +
                       std::to_string(*gm.temp_c) + "\n";
            }
            if (gm.power_w.has_value()) {
                out += "seppia_gpu_power_watts{device=\"" + dlabel + "\"} ";
                append_fmt(out, "%.3f", *gm.power_w);
                out += "\n";
            }
        }
    }

    render_histogram(out, "seppia_ttft_seconds", "Time to first token in seconds.", ttft_);
    render_histogram(out, "seppia_itl_seconds", "Inter-token latency in seconds.", itl_);
    render_histogram(out, "seppia_request_queue_time_seconds",
                     "Request queue wait time in seconds.", queue_wait_);
    return out;
}

}  // namespace seppia::serve
