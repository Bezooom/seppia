#pragma once

#include "engine/scheduler.h"
#include "seppia/engine.h"
#include "serve/admin.h"
#include "serve/reactor.h"
#include "serve/metrics.h"
#include "serve/openai.h"
#include "serve/protocol.h"
#include "serve/router.h"
#include "serve/history.h"
#include "serve/trace.h"
#include "text/chat.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::serve {

struct ServerOptions {
    int max_queue = 4;
    int max_model_len = 0;
    std::string model_id;
    Sampling sampling{};
    ImageOptions images{};
    bool structured_outputs = true;
    std::string default_effort;
    int thinking_max_tokens = 0;
    int thinking_answer_reserve_tokens = 0;
    int thinking_loop_ngram_tokens = 0;
    std::string thinking_close_note{text::k_default_thinking_close_note};
    std::string thinking_loop_note{text::k_default_thinking_loop_note};
    std::string api_key;
    std::string admin_api_key;
    tier::CacheIsolation cache_isolation = tier::CacheIsolation::global;
    std::string cors_origin = "*";
    bool zdr = false;
    bool initially_ready = true;
    bool lazy_models = false;
    std::string admin_host = "127.0.0.1";
    int admin_port = 0;
    bool separate_admin_listener = false;
    std::size_t stats_history_capacity = StatsHistory::k_default_capacity;
    int stats_history_interval_ms = 1000;
    std::filesystem::path lora_dir;
    std::string default_lang = "en";
    int rpm_limit = 0;
    int tpm_limit = 0;
    AsyncServerOptions http{};
};

int effective_thinking_budget(int max_new_tokens, std::optional<int> explicit_budget,
                              int reserve_tokens, bool has_tools = false,
                              int thinking_max_tokens = 0) noexcept;

uint64_t siphash24(uint64_t k0, uint64_t k1, std::span<const uint8_t> data) noexcept;
uint64_t derive_tenant_ns(std::string_view cache_ns_header, std::string_view presented_api_key,
                          tier::CacheIsolation isolation = tier::CacheIsolation::tenant) noexcept;
std::string compute_prefix_hash_hex(std::string_view model_id, uint64_t tenant_ns,
                                    std::span<const int32_t> prompt_ids);
std::string resolve_request_id(std::string_view incoming, bool& invalid_crlf);

class ChatService {
  public:
    ChatService(ModelRouter& router, Metrics& metrics, ServerOptions options = {},
                StatsHistory* stats_history = nullptr, RateLimiter* rate_limiter = nullptr,
                std::function<void()> on_idle = {});
    ~ChatService();

    ChatService(const ChatService&) = delete;
    ChatService& operator=(const ChatService&) = delete;

    const std::string& model_id() const noexcept { return default_model_id_; }
    int max_model_len() const noexcept;
    bool is_zdr() const noexcept { return zdr_; }

    Json model_card(const ModelSnapshot& snap) const;
    Json models_list_json() const;
    std::optional<Json> model_card_by_id(std::string_view id) const;
    Json health_json(bool is_ready, bool is_draining) const;
    Json live_stats_json() const;

    std::string protocol_for_job(std::string_view job_id) const;

    void handle_protocol(HttpRequest req, AsyncResponseHandle handle, ApiProtocol protocol,
                         std::string req_id, TraceContext trace,
                         std::vector<std::pair<std::string, std::string>> base_headers,
                         std::string_view presented_api_key);
    void handle_count_tokens(HttpRequest req, AsyncResponseHandle handle,
                             std::vector<std::pair<std::string, std::string>> base_headers);

    void wait_drained(double timeout_s) noexcept;
    int active_requests() const noexcept { return active_requests_.load(std::memory_order_acquire); }
    void close() noexcept;

  private:
    struct ActiveGuard;
    struct SwapPool;
    struct SseSession;

    void register_job_protocol(const std::string& job_id, ApiProtocol protocol);
    void unregister_job_protocol(const std::string& job_id);
    void record_completed(const Job& job, std::string_view model_id, ApiProtocol protocol,
                          const GenerateStats& stats, int output_tokens,
                          const std::optional<Clock::time_point>& first_token_at,
                          const std::optional<std::string>& finish_str);

    bool parse_protocol_request(const ModelLease& lease, ApiProtocol protocol, const Json& body,
                                AsyncResponseHandle& handle,
                                std::vector<std::pair<std::string, std::string>>& base_headers,
                                ChatRequest& out);
    void execute_protocol(HttpRequest req, AsyncResponseHandle handle, ApiProtocol protocol,
                          std::string req_id, TraceContext trace,
                          std::vector<std::pair<std::string, std::string>> base_headers,
                          std::string_view presented_api_key, Json body, std::string target_model,
                          std::shared_ptr<ActiveGuard> active_guard);
    void complete_sync(ModelLease lease, std::shared_ptr<Job> job, text::StreamParser parser,
                       const ChatRequest& request, ApiProtocol protocol, AsyncResponseHandle handle,
                       std::vector<std::pair<std::string, std::string>> base_headers);
    void complete_sse(ModelLease lease, std::shared_ptr<Job> job, text::StreamParser parser,
                      const ChatRequest& request, ApiProtocol protocol, AsyncResponseHandle handle,
                      std::vector<std::pair<std::string, std::string>> base_headers,
                      std::shared_ptr<ActiveGuard> active_guard);
    void complete_with_lease(ModelLease lease, ChatRequest request, ApiProtocol protocol,
                             AsyncResponseHandle handle, std::string req_id, TraceContext trace,
                             std::string prefix_hash, uint64_t tenant_ns,
                             std::vector<std::pair<std::string, std::string>> base_headers,
                             std::shared_ptr<ActiveGuard> active_guard);

    ModelRouter& router_;
    Metrics& metrics_;
    StatsHistory* stats_history_ = nullptr;
    RateLimiter* rate_limiter_ = nullptr;
    std::function<void()> on_idle_;
    const std::string default_model_id_;
    const int max_model_len_override_;
    const Sampling sampling_defaults_;
    const ImageOptions image_options_;
    const bool structured_outputs_;
    const std::string default_effort_;
    const int thinking_max_tokens_;
    const int thinking_answer_reserve_tokens_;
    const int thinking_loop_ngram_tokens_;
    const std::string thinking_close_note_;
    const std::string thinking_loop_note_;
    const bool zdr_;
    const tier::CacheIsolation cache_isolation_;

    std::atomic<int> active_requests_{0};
    mutable std::mutex drain_mu_;
    std::condition_variable drain_cv_;
    mutable std::mutex job_proto_mu_;
    std::unordered_map<std::string, std::string> job_protocols_;
    std::unique_ptr<SwapPool> swap_pool_;
};

HttpResponse make_json_response(int status, const Json& body,
                                std::vector<std::pair<std::string, std::string>> headers = {});

}  // namespace seppia::serve
