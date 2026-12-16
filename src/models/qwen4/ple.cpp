#include "core/os.h"
#include "models/qwen4/ple.h"

#include "core/check.h"
#include "core/gguf.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/common/weight_helpers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr uint64_t k_splitmix_gamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t k_prime_stride = 10007ULL;
constexpr std::size_t k_direct_fallback_align_bytes = 4096;
constexpr std::size_t k_auto_ple_cache_max_bytes = std::size_t{2} << 30;
constexpr std::size_t k_auto_ple_cache_min_bytes = std::size_t{64} << 20;
constexpr std::size_t k_min_ple_cache_slots = 1024;
constexpr std::size_t k_direct_batch_max_ops = 64;
constexpr std::size_t k_direct_coalesce_max_bytes = std::size_t{64} << 10;
constexpr double k_mib_bytes = 1048576.0;

struct DirectMiss {
    uint64_t row_id = 0;
    std::size_t out_idx = 0;
};

struct UniqueDirectMiss {
    std::size_t file_index = 0;
    std::size_t file_offset = 0;
    uint64_t row_id = 0;
    std::size_t miss_begin = 0;
    std::size_t miss_end = 0;
    std::size_t slab_offset = 0;
};

std::size_t ple_ram_headroom_bytes(const os::HostMemInfo& mem) noexcept {
    if (mem.total_bytes == 0) return 0;
    return std::clamp(mem.total_bytes / 8, std::size_t{1} << 30, std::size_t{4} << 30);
}

struct DirectBounce {
    std::byte* data = nullptr;
    std::size_t capacity_bytes = 0;
    std::size_t align_bytes = 0;

    DirectBounce() noexcept = default;
    ~DirectBounce() noexcept { os::free_aligned(data); }
    DirectBounce(const DirectBounce&) = delete;
    DirectBounce& operator=(const DirectBounce&) = delete;

    std::byte* ensure(std::size_t need_bytes, std::size_t need_align_bytes) {
        if (data == nullptr || capacity_bytes < need_bytes || align_bytes < need_align_bytes) {
            std::byte* fresh =
                static_cast<std::byte*>(os::alloc_aligned(need_bytes, need_align_bytes));
            os::free_aligned(data);
            data = fresh;
            capacity_bytes = need_bytes;
            align_bytes = need_align_bytes;
        }
        return data;
    }
};

struct DirectGatherScratch {
    std::vector<DirectMiss> misses;
    std::vector<UniqueDirectMiss> unique;
    std::vector<os::DirectReadOp> ops;
    DirectBounce slab;
};

void sort_misses_by_row(std::vector<DirectMiss>& misses) noexcept {
    const std::size_t n = misses.size();
    if (n <= 1) return;
    if (n <= 32) {
        for (std::size_t i = 1; i < n; ++i) {
            const DirectMiss key = misses[i];
            std::size_t j = i;
            while (j > 0 && misses[j - 1].row_id > key.row_id) {
                misses[j] = misses[j - 1];
                --j;
            }
            misses[j] = key;
        }
        return;
    }
    std::sort(misses.begin(), misses.end(),
              [](const DirectMiss& a, const DirectMiss& b) noexcept { return a.row_id < b.row_id; });
}

template <class Fn>
void dispatch_range(std::size_t count, Fn&& fn, std::size_t min_parallel = 1024,
                    std::size_t max_threads = 4) {
    if (count < min_parallel) {
        fn(0, count);
        return;
    }
    const std::size_t threads = std::min<std::size_t>(
        max_threads, std::max<std::size_t>(1, std::thread::hardware_concurrency()));
    if (threads <= 1) {
        fn(0, count);
        return;
    }
    const std::size_t chunk = (count + threads - 1) / threads;
    std::mutex err_mu;
    std::exception_ptr err_ptr;
    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    try {
        for (std::size_t t = 1; t < threads; ++t) {
            const std::size_t b = t * chunk;
            const std::size_t e = std::min(count, b + chunk);
            if (b < e) {
                workers.emplace_back([&, b, e] {
                    try {
                        fn(b, e);
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!err_ptr) err_ptr = std::current_exception();
                    }
                });
            }
        }
        fn(0, std::min(count, chunk));
    } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!err_ptr) err_ptr = std::current_exception();
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    if (err_ptr) std::rethrow_exception(err_ptr);
}

bool is_prime_u64(uint64_t v) noexcept {
    if (v < 2) return false;
    if ((v & 1ULL) == 0) return v == 2;
    const uint64_t lim = static_cast<uint64_t>(std::sqrt(static_cast<double>(v)));
    for (uint64_t d = 3; d <= lim; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

uint64_t next_prime_after(uint64_t v) noexcept {
    uint64_t p = v + 1;
    while (!is_prime_u64(p)) ++p;
    return p;
}

std::vector<uint64_t> read_u64_tensor(const checkpoint::Bundle& bundle, std::string_view name) {
    const checkpoint::TensorInfo& t = bundle.require(name);
    const std::vector<std::byte> raw = bundle.read_bytes(name);
    std::vector<uint64_t> out;
    if (t.storage == weights::Storage::i64) {
        const std::size_t n = raw.size() / sizeof(int64_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int64_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int64_t), sizeof(int64_t));
            out[i] = static_cast<uint64_t>(v);
        }
    } else if (t.storage == weights::Storage::i32) {
        const std::size_t n = raw.size() / sizeof(int32_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int32_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int32_t), sizeof(int32_t));
            out[i] = static_cast<uint64_t>(v);
        }
    } else {
        throw std::runtime_error("ple: unsupported integer tensor storage for " + std::string(name));
    }
    return out;
}

inline void touch_row(const std::byte* src, std::size_t rb) noexcept {
    const auto* p = reinterpret_cast<const volatile std::byte*>(src);
    (void)p[0];
    if (rb > 1) (void)p[rb - 1];
}

}  // namespace

PleParams PleParams::from_config(const ModelConfig& cfg, uint64_t seed, int ple_index) {
    PleParams p{};
    p.layer_idx = cfg.ple_layer_idx;
    p.ngram_size = cfg.ple_ngram_size > 0 ? cfg.ple_ngram_size : k_ple_ngram_size;
    p.heads_per_ngram =
        cfg.ple_heads_per_ngram > 0 ? cfg.ple_heads_per_ngram : k_ple_heads_per_ngram;
    p.n_heads = (p.ngram_size - 1) * p.heads_per_ngram;
    p.embed_dim = cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : k_ple_embed_dim;
    p.head_dim = p.n_heads > 0 ? (p.embed_dim / p.n_heads) : k_ple_head_dim;
    p.conv_k = cfg.ple_conv_k > 0 ? cfg.ple_conv_k : k_ple_conv_k;
    p.eos_token_id = cfg.ple_eos_token_id > 0 ? cfg.ple_eos_token_id : 248044;
    p.image_token_id = cfg.ple_image_token_id > 0 ? cfg.ple_image_token_id : p.eos_token_id;

    SEPPIA_CHECK(p.ngram_size >= 2 && p.ngram_size <= k_max_ple_ngram, "ple: invalid ngram_size");
    SEPPIA_CHECK(p.n_heads > 0 && p.n_heads <= k_max_ple_heads, "ple: invalid n_heads");

    const uint64_t vocab =
        cfg.vocab_size > 0 ? static_cast<uint64_t>(cfg.vocab_size) : uint64_t{248320};
    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t half_bound = std::max<uint64_t>(1, (max_i64 / vocab) / 2);
    const uint64_t base_seed = seed + k_prime_stride * static_cast<uint64_t>(ple_index);
    for (int i = 0; i < p.ngram_size; ++i) {
        const uint64_t v = base_seed + k_splitmix_gamma * static_cast<uint64_t>(i + 1);
        p.multipliers[static_cast<std::size_t>(i)] = 2 * (math::splitmix64(v) % half_bound) + 1;
    }

    const uint64_t base_vocab =
        cfg.ple_vocab_base > 0 ? static_cast<uint64_t>(cfg.ple_vocab_base) : uint64_t{10000000};
    uint64_t prime = base_vocab - 1;
    for (int skip = 0; skip < ple_index * p.n_heads; ++skip) prime = next_prime_after(prime);

    uint64_t offset = 0;
    for (int h = 0; h < p.n_heads; ++h) {
        prime = next_prime_after(prime);
        p.head_vocab_sizes[static_cast<std::size_t>(h)] = static_cast<uint32_t>(prime);
        p.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(offset);
        offset += prime;
    }
    const uint64_t div =
        cfg.ple_vocab_divisor > 0 ? static_cast<uint64_t>(cfg.ple_vocab_divisor) : uint64_t{512};
    p.total_rows = ((offset + div - 1) / div) * div;
    return p;
}

PleParams PleParams::from_bundle(const ModelConfig& cfg, const checkpoint::Bundle& bundle) {
    PleParams p = from_config(cfg);
    auto read_gguf_ple = [&](const gguf::File* gf) -> bool {
        if (gf == nullptr) return false;
        const gguf::File& f = *gf;
        const std::string arch(f.kv_string("general.architecture").value_or("qwen4exp"));
        const std::string pfx = arch + ".";
        const auto mults = model::gguf_u64_array(f, pfx + "ple.layer_multipliers");
        const auto offs = model::gguf_u64_array(f, pfx + "ple.head_offsets");
        const auto vocs = model::gguf_u64_array(f, pfx + "ple.head_vocab_sizes");
        if (mults.empty() && offs.empty() && vocs.empty()) return false;
        if (mults.size() >= static_cast<std::size_t>(p.ngram_size)) {
            for (int i = 0; i < p.ngram_size; ++i) {
                p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
            }
        }
        if (offs.size() >= static_cast<std::size_t>(p.n_heads) &&
            vocs.size() >= static_cast<std::size_t>(p.n_heads)) {
            uint64_t max_end = 0;
            for (int h = 0; h < p.n_heads; ++h) {
                p.head_offsets[static_cast<std::size_t>(h)] =
                    static_cast<uint32_t>(offs[static_cast<std::size_t>(h)]);
                p.head_vocab_sizes[static_cast<std::size_t>(h)] =
                    static_cast<uint32_t>(vocs[static_cast<std::size_t>(h)]);
                max_end = std::max(max_end,
                                   offs[static_cast<std::size_t>(h)] + vocs[static_cast<std::size_t>(h)]);
            }
            p.total_rows = std::max(p.total_rows, max_end);
        }
        return true;
    };
    const gguf::File* const gf_ple = bundle.gguf_of("per_layer_token_embd.weight");
    const gguf::File* const gf_main = bundle.gguf();
    if (read_gguf_ple(gf_ple)) return p;
    if (gf_main != gf_ple && read_gguf_ple(gf_main)) return p;
    if (gf_ple != nullptr || gf_main != nullptr) return p;

    const int lyr = p.layer_idx >= 0 ? p.layer_idx : k_ple_layer;
    const std::string bases[2] = {
        "model.language_model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
    };
    for (const std::string& base : bases) {
        if (!bundle.contains(base + "layer_multipliers")) continue;
        const auto mults = read_u64_tensor(bundle, base + "layer_multipliers");
        const auto offs = read_u64_tensor(bundle, base + "ngram_heads_offsets");
        const auto vocs = read_u64_tensor(bundle, base + "ngram_heads_vocab_sizes");
        for (int i = 0; i < p.ngram_size && i < static_cast<int>(mults.size()); ++i) {
            p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
        }
        uint64_t max_end = 0;
        for (int h = 0; h < p.n_heads && h < static_cast<int>(offs.size()) &&
                        h < static_cast<int>(vocs.size());
             ++h) {
            p.head_offsets[static_cast<std::size_t>(h)] =
                static_cast<uint32_t>(offs[static_cast<std::size_t>(h)]);
            p.head_vocab_sizes[static_cast<std::size_t>(h)] =
                static_cast<uint32_t>(vocs[static_cast<std::size_t>(h)]);
            max_end = std::max(max_end,
                               offs[static_cast<std::size_t>(h)] + vocs[static_cast<std::size_t>(h)]);
        }
        if (max_end > 0) p.total_rows = std::max(p.total_rows, max_end);
        break;
    }
    return p;
}

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows) noexcept {
    const int n_tokens = static_cast<int>(tokens.size());
    const int n_gram = params.ngram_size;
    const int n_heads = params.n_heads;
    const int per_gram = params.heads_per_ngram;
    const int32_t eos = params.eos_token_id;
    const int32_t fallback_tok = params.image_token_id != 0 ? params.image_token_id : eos;
    const int n_prev = static_cast<int>(prev_tokens.size());

    for (int i = 0; i < n_tokens; ++i) {
        std::array<int64_t, k_max_ple_ngram> ctx{};
        const int32_t cur = tokens[static_cast<std::size_t>(i)];
        ctx[0] = cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(fallback_tok);

        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                if (i >= s) {
                    t = tokens[static_cast<std::size_t>(i - s)];
                } else {
                    const int prev_idx = n_prev - (s - i);
                    if (prev_idx >= 0 && prev_idx < n_prev) {
                        t = prev_tokens[static_cast<std::size_t>(prev_idx)];
                    }
                }
            }
            if (cut || t < 0 || t == eos) {
                cut = true;
                ctx[static_cast<std::size_t>(s)] = eos;
            } else {
                ctx[static_cast<std::size_t>(s)] = t;
            }
        }

        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * params.multipliers[0];
        for (int n = 2; n <= n_gram; ++n) {
            mixed ^= static_cast<uint64_t>(ctx[static_cast<std::size_t>(n - 1)]) *
                     params.multipliers[static_cast<std::size_t>(n - 1)];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base + g;
                const uint64_t row =
                    (mixed % params.head_vocab_sizes[static_cast<std::size_t>(h)]) +
                    params.head_offsets[static_cast<std::size_t>(h)];
                out_rows[static_cast<std::size_t>(i * n_heads + h)] = static_cast<int32_t>(row);
            }
        }
    }
}

std::size_t storage_row_bytes(weights::Storage storage, int cols) {
    SEPPIA_CHECK(cols > 0, "ple: invalid row cols");
    switch (storage) {
        case weights::Storage::f32:
        case weights::Storage::f16:
        case weights::Storage::bf16:
        case weights::Storage::fp8_e4m3:
        case weights::Storage::u8:
        case weights::Storage::i8:
        case weights::Storage::q4_0:
        case weights::Storage::q4_1:
        case weights::Storage::q5_0:
        case weights::Storage::q8_0:
        case weights::Storage::iq4_nl:
        case weights::Storage::mxfp4:
        case weights::Storage::q2_k:
        case weights::Storage::q3_k:
        case weights::Storage::q4_k:
        case weights::Storage::q5_k:
        case weights::Storage::q6_k:
        case weights::Storage::iq4_xs: {
            const auto rb = weights::storage_bytes(storage, static_cast<std::size_t>(cols));
            SEPPIA_CHECK(rb.has_value(), "ple: row cols incompatible with PLE table storage");
            return *rb;
        }
        default:
            throw std::runtime_error("ple: unsupported PLE table storage");
    }
}

PleIoMode select_ple_host_io_mode(std::size_t table_bytes) noexcept {
    if (table_bytes == 0) return PleIoMode::mmap;
    const os::HostMemInfo mem = os::host_mem_info();
    if (mem.total_bytes == 0) return PleIoMode::mmap;
    return os::has_ram_headroom(table_bytes, ple_ram_headroom_bytes(mem)) ? PleIoMode::mmap
                                                                          : PleIoMode::direct;
}

std::size_t select_ple_cache_bytes(std::size_t table_bytes, std::optional<std::size_t> requested) {
    if (table_bytes == 0) return 0;
    if (requested.has_value() && *requested == 0) return 0;
    const os::HostMemInfo mem = os::host_mem_info();
    const std::size_t reserve_bytes = ple_ram_headroom_bytes(mem);
    const std::size_t avail_bytes = mem.effective_available_bytes();
    const std::size_t spare_bytes = avail_bytes > reserve_bytes ? avail_bytes - reserve_bytes : 0;

    if (requested.has_value()) {
        std::size_t budget_bytes = std::min(*requested, table_bytes);
        if (mem.total_bytes > 0 && budget_bytes > spare_bytes) {
            const std::size_t before_bytes = budget_bytes;
            budget_bytes = spare_bytes;
            perf::state().note("ple_cache_clamped",
                               "qwen4: --ple-cache clamped to available host RAM headroom");
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "qwen4: --ple-cache clamped from %.0f MiB to %.0f MiB (host RAM headroom)",
                          static_cast<double>(before_bytes) / k_mib_bytes,
                          static_cast<double>(budget_bytes) / k_mib_bytes);
            log::info(msg);
        }
        return budget_bytes;
    }

    if (mem.total_bytes == 0) return 0;
    const std::size_t budget_bytes =
        std::min({spare_bytes / 4, k_auto_ple_cache_max_bytes, table_bytes / 4});
    return budget_bytes >= k_auto_ple_cache_min_bytes ? budget_bytes : 0;
}

struct PleHostTable::RamCache {
    mutable std::mutex mu;
    uint32_t* tags = nullptr;
    std::byte* vals = nullptr;
    std::size_t tag_bytes = 0;
    std::size_t val_bytes = 0;
    std::size_t slot_count = 0;
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
    std::atomic<uint64_t> dedup_hits{0};
    std::atomic<uint64_t> disk_reads{0};

    RamCache() noexcept = default;
    ~RamCache() noexcept { free_storage(); }
    RamCache(const RamCache&) = delete;
    RamCache& operator=(const RamCache&) = delete;

    void free_storage() noexcept {
        os::free_host(vals, val_bytes);
        os::free_host(tags, tag_bytes);
        vals = nullptr;
        tags = nullptr;
        val_bytes = 0;
        tag_bytes = 0;
        slot_count = 0;
    }

    std::size_t slot_of(uint32_t row_id) const noexcept {
        const uint32_t h = row_id * 2654435761u;
        return static_cast<std::size_t>((static_cast<uint64_t>(h) * slot_count) >> 32);
    }
};

PleHostTable::PleHostTable() noexcept = default;

PleHostTable::~PleHostTable() noexcept { prefaulter_.stop(); }

PleHostTable::PleHostTable(PleHostTable&& other) noexcept
    : params_(other.params_),
      storage_(other.storage_),
      fp8_scale_(other.fp8_scale_),
      row_bytes_(other.row_bytes_),
      total_rows_(other.total_rows_),
      owned_files_(std::move(other.owned_files_)),
      shards_(std::move(other.shards_)),
      direct_align_bytes_(std::move(other.direct_align_bytes_)),
      max_direct_align_bytes_(other.max_direct_align_bytes_),
      io_mode_(other.io_mode_),
      is_unbuffered_direct_(other.is_unbuffered_direct_),
      ram_cache_(std::move(other.ram_cache_)),
      prefaulter_(std::move(other.prefaulter_)) {
    other.total_rows_ = 0;
    other.row_bytes_ = 0;
    other.max_direct_align_bytes_ = 0;
    other.io_mode_ = PleIoMode::mmap;
    other.is_unbuffered_direct_ = false;
}

PleHostTable& PleHostTable::operator=(PleHostTable&& other) noexcept {
    if (this != &other) {
        prefaulter_.stop();
        ram_cache_.reset();
        shards_.clear();
        owned_files_.clear();
        direct_align_bytes_.clear();
        params_ = other.params_;
        storage_ = other.storage_;
        fp8_scale_ = other.fp8_scale_;
        row_bytes_ = other.row_bytes_;
        total_rows_ = other.total_rows_;
        owned_files_ = std::move(other.owned_files_);
        shards_ = std::move(other.shards_);
        direct_align_bytes_ = std::move(other.direct_align_bytes_);
        max_direct_align_bytes_ = other.max_direct_align_bytes_;
        io_mode_ = other.io_mode_;
        is_unbuffered_direct_ = other.is_unbuffered_direct_;
        ram_cache_ = std::move(other.ram_cache_);
        prefaulter_ = std::move(other.prefaulter_);
        other.total_rows_ = 0;
        other.row_bytes_ = 0;
        other.max_direct_align_bytes_ = 0;
        other.io_mode_ = PleIoMode::mmap;
        other.is_unbuffered_direct_ = false;
    }
    return *this;
}

void PleHostTable::copy_all_shards_to(std::byte* dst) {
    SEPPIA_CHECK(dst != nullptr && !shards_.empty() && row_bytes_ > 0 && total_rows_ > 0,
                 "ple: copy_all_shards_to requires loaded table and non-null destination");
    prefaulter_.stop();
    if (shards_.size() == 1) {
        const Shard& sh = shards_[0];
        const std::size_t total = static_cast<std::size_t>(sh.row_count) * row_bytes_;
        constexpr std::size_t k_window_bytes = std::size_t{256} << 20;
        for (std::size_t off = 0; off < total; off += k_window_bytes) {
            const std::size_t win = std::min(k_window_bytes, total - off);
            constexpr std::size_t k_chunk_bytes = std::size_t{4} << 20;
            const std::size_t n_chunks = (win + k_chunk_bytes - 1) / k_chunk_bytes;
            dispatch_range(
                n_chunks,
                [&](std::size_t cb, std::size_t ce) {
                    const std::size_t b = cb * k_chunk_bytes;
                    const std::size_t len = std::min(win, ce * k_chunk_bytes) - b;
                    std::memcpy(dst + off + b, sh.data + off + b, len);
                },
                2, 8);
            if (sh.file_index < owned_files_.size()) {
                owned_files_[sh.file_index].advise_dontneed(sh.file_offset + off, win);
            }
        }
        return;
    }
    dispatch_range(
        shards_.size(),
        [&](std::size_t sb, std::size_t se) {
            for (std::size_t i = sb; i < se; ++i) {
                const Shard& sh = shards_[i];
                const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
                std::memcpy(dst + static_cast<std::size_t>(sh.row_begin) * row_bytes_, sh.data,
                            bytes);
                if (sh.file_index < owned_files_.size()) {
                    owned_files_[sh.file_index].advise_dontneed(sh.file_offset, bytes);
                }
            }
        },
        2, 8);
}

void PleHostTable::adopt_external_contiguous(const std::byte* data) noexcept {
    prefaulter_.stop();
    if (data == nullptr || shards_.empty() || total_rows_ == 0) return;
    for (const Shard& sh : shards_) {
        if (sh.file_index < owned_files_.size()) {
            const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
            owned_files_[sh.file_index].advise_dontneed(sh.file_offset, bytes);
        }
    }
    shards_[0] = Shard{data, 0, total_rows_, 0, 0};
    shards_.resize(1);
    ram_cache_.reset();
    owned_files_.clear();
    direct_align_bytes_.clear();
    max_direct_align_bytes_ = 0;
    io_mode_ = PleIoMode::ram;
    is_unbuffered_direct_ = false;
}

bool PleHostTable::enable_direct_io(std::size_t cache_bytes) noexcept {
    prefaulter_.stop();
    ram_cache_.reset();
    if (shards_.empty() || owned_files_.empty()) return false;
    try {
        direct_align_bytes_.assign(owned_files_.size(), k_direct_fallback_align_bytes);
        auto cache = std::make_unique<RamCache>();
        const std::size_t slot_stride_bytes = row_bytes_ + sizeof(uint32_t);
        if (cache_bytes > 0 && row_bytes_ > 0 && total_rows_ > 0 &&
            total_rows_ < std::numeric_limits<uint32_t>::max()) {
            const std::size_t slots = std::min<std::size_t>(
                cache_bytes / slot_stride_bytes, std::numeric_limits<uint32_t>::max());
            if (slots >= k_min_ple_cache_slots) {
                const std::size_t t_bytes = slots * sizeof(uint32_t);
                const std::size_t v_bytes = slots * row_bytes_;
                try {
                    cache->tags = static_cast<uint32_t*>(os::alloc_host(t_bytes));
                    cache->tag_bytes = t_bytes;
                    cache->vals = static_cast<std::byte*>(os::alloc_host(v_bytes));
                    cache->val_bytes = v_bytes;
                    cache->slot_count = slots;
                } catch (...) {
                    cache->free_storage();
                    perf::state().note("ple_cache_alloc_failed",
                                       "qwen4: PLE RAM cache allocation failed; continuing uncached");
                }
            }
        }
        ram_cache_ = std::move(cache);
    } catch (...) {
        return false;
    }
    std::size_t max_align = k_direct_fallback_align_bytes;
    bool all_unbuffered = true;
    for (std::size_t f = 0; f < owned_files_.size(); ++f) {
        const std::size_t a = owned_files_[f].direct_align_bytes();
        if (a > 0 && math::is_pow2(a)) {
            direct_align_bytes_[f] = a;
            max_align = std::max(max_align, a);
        } else {
            all_unbuffered = false;
        }
    }
    for (const Shard& sh : shards_) {
        const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
        owned_files_[sh.file_index].advise_dontneed(sh.file_offset, bytes);
    }
    max_direct_align_bytes_ = max_align;
    io_mode_ = PleIoMode::direct;
    is_unbuffered_direct_ = all_unbuffered;
    return all_unbuffered;
}

bool PleHostTable::has_ram_cache() const noexcept {
    return ram_cache_ != nullptr && ram_cache_->slot_count > 0;
}

std::size_t PleHostTable::ram_cache_bytes() const noexcept {
    if (!has_ram_cache()) return 0;
    return ram_cache_->tag_bytes + ram_cache_->val_bytes;
}

std::size_t PleHostTable::ram_cache_slots() const noexcept {
    return has_ram_cache() ? ram_cache_->slot_count : 0;
}

PleCacheStats PleHostTable::cache_stats() const noexcept {
    if (!ram_cache_) return {};
    return PleCacheStats{
        ram_cache_->hits.load(std::memory_order_relaxed),
        ram_cache_->misses.load(std::memory_order_relaxed),
        ram_cache_->dedup_hits.load(std::memory_order_relaxed),
        ram_cache_->disk_reads.load(std::memory_order_relaxed),
    };
}

void PleHostTable::start_prefault() {
    if (io_mode_ != PleIoMode::mmap) return;
    if (shards_.empty() || row_bytes_ == 0 || total_rows_ == 0) return;
    if (owned_files_.empty()) return;
    std::size_t total_bytes = 0;
    std::vector<os::PrefaultRange> ranges;
    ranges.reserve(shards_.size());
    for (const Shard& sh : shards_) {
        const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
        ranges.push_back(os::PrefaultRange{sh.data, bytes});
        total_bytes += bytes;
    }
    bool should_prefault = true;
    const std::optional<bool> override_flag = env::flag("SEPPIA_PLE_PREFAULT");
    if (override_flag.has_value()) {
        should_prefault = *override_flag;
    } else {
        const os::HostMemInfo mem = os::host_mem_info();
        if (mem.total_bytes > 0) {
            should_prefault = os::has_ram_headroom(total_bytes, ple_ram_headroom_bytes(mem));
        }
    }
    if (!should_prefault) {
        for (const Shard& sh : shards_) {
            const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
            owned_files_[sh.file_index].advise_random(sh.file_offset, bytes);
        }
        return;
    }
    prefaulter_.start(std::move(ranges));
}

bool PleHostTable::load_from_bundle(const PleParams& params, const checkpoint::Bundle& bundle,
                                    bool auto_prefault) {
    prefaulter_.stop();
    ram_cache_.reset();
    shards_.clear();
    owned_files_.clear();
    direct_align_bytes_.clear();
    max_direct_align_bytes_ = 0;
    io_mode_ = PleIoMode::mmap;
    is_unbuffered_direct_ = false;
    params_ = params;
    fp8_scale_ = 1.0f;
    total_rows_ = 0;

    std::unordered_map<std::string, std::size_t> file_idx;
    auto map_file = [&](const std::filesystem::path& path) -> std::size_t {
        const std::string key = os::path_utf8(path);
        if (auto it = file_idx.find(key); it != file_idx.end()) {
            return it->second;
        }
        owned_files_.emplace_back(path);
        const std::size_t idx = owned_files_.size() - 1;
        file_idx.emplace(key, idx);
        return idx;
    };

    if (const checkpoint::TensorInfo* gg = bundle.find("per_layer_token_embd.weight");
        gg != nullptr) {
        storage_ = gg->storage;
        row_bytes_ = storage_row_bytes(storage_, params.head_dim);
        SEPPIA_CHECK(row_bytes_ > 0 && (gg->bytes % row_bytes_) == 0,
                     "ple: GGUF table byte size mismatch");
        total_rows_ = gg->bytes / row_bytes_;
        const std::size_t fidx = map_file(gg->file_path);
        const os::MappedFile& mf = owned_files_[fidx];
        SEPPIA_CHECK(gg->file_offset + gg->bytes <= mf.size(), "ple: GGUF table out of bounds");
        shards_.push_back(Shard{mf.data() + gg->file_offset, 0, total_rows_, fidx, gg->file_offset});
        if (bundle.contains("per_layer_token_embd.scale")) {
            const std::vector<float> sc = bundle.read_f32("per_layer_token_embd.scale");
            if (!sc.empty()) fp8_scale_ = sc[0];
        }
        if (auto_prefault) start_prefault();
        return true;
    }

    const int lyr = params.layer_idx >= 0 ? params.layer_idx : k_ple_layer;
    const std::string prefixes[2] = {
        "model.language_model.layers." + std::to_string(lyr) +
            ".ple.ple_embedding.ngram_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.ngram_embedding.",
    };

    for (const std::string& pfx : prefixes) {
        if (const checkpoint::TensorInfo* single = bundle.find(pfx + "weight"); single != nullptr) {
            storage_ = single->storage;
            row_bytes_ = storage_row_bytes(storage_, params.head_dim);
            SEPPIA_CHECK(row_bytes_ > 0 && (single->bytes % row_bytes_) == 0,
                         "ple: safetensors table byte size mismatch");
            total_rows_ = single->bytes / row_bytes_;
            const std::size_t fidx = map_file(single->file_path);
            const os::MappedFile& mf = owned_files_[fidx];
            SEPPIA_CHECK(single->file_offset + single->bytes <= mf.size(),
                         "ple: safetensors table out of bounds");
            shards_.push_back(
                Shard{mf.data() + single->file_offset, 0, total_rows_, fidx, single->file_offset});
        } else if (bundle.contains(pfx + "shard_0.weight")) {
            uint64_t row_cursor = 0;
            for (int s = 0;; ++s) {
                const checkpoint::TensorInfo* ti =
                    bundle.find(pfx + "shard_" + std::to_string(s) + ".weight");
                if (ti == nullptr) break;
                if (s == 0) {
                    storage_ = ti->storage;
                    row_bytes_ = storage_row_bytes(storage_, params.head_dim);
                } else {
                    SEPPIA_CHECK(ti->storage == storage_, "ple: mixed shard storage");
                }
                SEPPIA_CHECK(row_bytes_ > 0 && (ti->bytes % row_bytes_) == 0,
                             "ple: shard byte size mismatch");
                const uint64_t rows = ti->bytes / row_bytes_;
                const std::size_t fidx = map_file(ti->file_path);
                const os::MappedFile& mf = owned_files_[fidx];
                SEPPIA_CHECK(ti->file_offset + ti->bytes <= mf.size(), "ple: shard out of bounds");
                shards_.push_back(
                    Shard{mf.data() + ti->file_offset, row_cursor, rows, fidx, ti->file_offset});
                row_cursor += rows;
            }
            total_rows_ = row_cursor;
        } else {
            continue;
        }

        if (bundle.contains(pfx + "weight_scale")) {
            const std::vector<float> sc = bundle.read_f32(pfx + "weight_scale");
            SEPPIA_CHECK(!sc.empty() && std::isfinite(sc[0]) && sc[0] > 0.0f,
                         "ple: invalid safetensors weight_scale");
            fp8_scale_ = sc[0];
        } else if (storage_ == weights::Storage::fp8_e4m3) {
            SEPPIA_CHECK(false, "ple: FP8 safetensors PLE table missing weight_scale");
        }
        if (!shards_.empty() && auto_prefault) start_prefault();
        return !shards_.empty();
    }

    return false;
}

const PleHostTable::Shard* PleHostTable::find_shard(uint64_t row) const noexcept {
    if (shards_.size() == 1) {
        return row < shards_[0].row_count ? &shards_[0] : nullptr;
    }
    auto it = std::upper_bound(
        shards_.begin(), shards_.end(), row,
        [](uint64_t r, const Shard& sh) noexcept { return r < sh.row_begin + sh.row_count; });
    if (it == shards_.end() || row < it->row_begin || row >= it->row_begin + it->row_count) {
        return nullptr;
    }
    return &*it;
}

void PleHostTable::gather_rows_direct(std::span<const int32_t> row_ids, std::byte* dst) const {
    const std::size_t rb = row_bytes_;
    const std::size_t n = row_ids.size();
    for (std::size_t i = 0; i < n; ++i) {
        const int32_t raw_id = row_ids[i];
        SEPPIA_CHECK(raw_id >= 0 && static_cast<uint64_t>(raw_id) < total_rows_,
                     "ple: row index out of range");
    }

    thread_local DirectGatherScratch scratch;
    scratch.misses.clear();
    const bool cached = has_ram_cache();
    if (cached) {
        uint64_t local_hits = 0;
        {
            std::lock_guard<std::mutex> lk(ram_cache_->mu);
            for (std::size_t i = 0; i < n; ++i) {
                const uint32_t rid = static_cast<uint32_t>(row_ids[i]);
                const std::size_t slot = ram_cache_->slot_of(rid);
                if (ram_cache_->tags[slot] == rid + 1u) {
                    ++local_hits;
                    if (dst != nullptr) {
                        std::memcpy(dst + i * rb, ram_cache_->vals + slot * rb, rb);
                    }
                } else {
                    scratch.misses.push_back(DirectMiss{rid, i});
                }
            }
        }
        if (local_hits > 0) ram_cache_->hits.fetch_add(local_hits, std::memory_order_relaxed);
        if (!scratch.misses.empty()) {
            ram_cache_->misses.fetch_add(static_cast<uint64_t>(scratch.misses.size()),
                                         std::memory_order_relaxed);
        }
        if (scratch.misses.empty()) return;
    } else {
        scratch.misses.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            scratch.misses[i] = DirectMiss{static_cast<uint64_t>(row_ids[i]), i};
        }
        if (ram_cache_) {
            ram_cache_->misses.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
        }
    }

    sort_misses_by_row(scratch.misses);

    scratch.unique.clear();
    for (std::size_t b = 0; b < scratch.misses.size();) {
        const uint64_t rid = scratch.misses[b].row_id;
        std::size_t e = b + 1;
        while (e < scratch.misses.size() && scratch.misses[e].row_id == rid) ++e;
        const Shard* sh = find_shard(rid);
        SEPPIA_CHECK(sh != nullptr, "ple: shard lookup failed");
        const std::size_t foff =
            sh->file_offset + static_cast<std::size_t>(rid - sh->row_begin) * rb;
        scratch.unique.push_back(UniqueDirectMiss{sh->file_index, foff, rid, b, e, 0});
        b = e;
    }
    const uint64_t dedup = static_cast<uint64_t>(scratch.misses.size() - scratch.unique.size());
    if (ram_cache_ && dedup > 0) {
        ram_cache_->dedup_hits.fetch_add(dedup, std::memory_order_relaxed);
    }
    if (shards_.size() > 1) {
        std::sort(scratch.unique.begin(), scratch.unique.end(),
                  [](const UniqueDirectMiss& a, const UniqueDirectMiss& b) noexcept {
                      if (a.file_index != b.file_index) return a.file_index < b.file_index;
                      return a.file_offset < b.file_offset;
                  });
    }

    const std::size_t max_align =
        max_direct_align_bytes_ > 0 ? max_direct_align_bytes_ : k_direct_fallback_align_bytes;
    std::array<std::size_t, k_direct_batch_max_ops> op_slab_offs{};
    uint64_t local_reads = 0;

    for (std::size_t u_idx = 0; u_idx < scratch.unique.size();) {
        const std::size_t fi = scratch.unique[u_idx].file_index;
        const std::size_t align = direct_align_bytes_[fi];
        const std::size_t chunk_begin = u_idx;
        scratch.ops.clear();
        std::size_t slab_cursor = 0;

        while (u_idx < scratch.unique.size() && scratch.unique[u_idx].file_index == fi) {
            UniqueDirectMiss& um = scratch.unique[u_idx];
            const std::size_t req_off = um.file_offset & ~(align - 1);
            const std::size_t req_end = math::align_up(um.file_offset + rb, align);

            if (!scratch.ops.empty()) {
                os::DirectReadOp& prev = scratch.ops.back();
                const std::size_t prev_end = prev.aligned_offset_bytes + prev.aligned_bytes;
                if (um.file_offset + rb <= prev_end) {
                    um.slab_offset = op_slab_offs[scratch.ops.size() - 1] +
                                     (um.file_offset - prev.aligned_offset_bytes);
                    ++u_idx;
                    continue;
                }
                if (req_off <= prev_end &&
                    req_end - prev.aligned_offset_bytes <= k_direct_coalesce_max_bytes) {
                    const std::size_t add_bytes = req_end - prev_end;
                    prev.aligned_bytes += add_bytes;
                    slab_cursor += add_bytes;
                    um.slab_offset = op_slab_offs[scratch.ops.size() - 1] +
                                     (um.file_offset - prev.aligned_offset_bytes);
                    ++u_idx;
                    continue;
                }
            }
            if (scratch.ops.size() == k_direct_batch_max_ops) break;
            slab_cursor = math::align_up(slab_cursor, align);
            const std::size_t op_off = slab_cursor;
            op_slab_offs[scratch.ops.size()] = op_off;
            scratch.ops.push_back(os::DirectReadOp{req_off, nullptr, req_end - req_off});
            slab_cursor += (req_end - req_off);
            um.slab_offset = op_off + (um.file_offset - req_off);
            ++u_idx;
        }
        const std::size_t chunk_end = u_idx;

        std::byte* slab = scratch.slab.ensure(slab_cursor, max_align);
        for (std::size_t k = 0; k < scratch.ops.size(); ++k) {
            scratch.ops[k].aligned_dst = slab + op_slab_offs[k];
        }
        owned_files_[fi].read_direct_batch(scratch.ops);
        local_reads += static_cast<uint64_t>(scratch.ops.size());

        if (dst != nullptr) {
            for (std::size_t u = chunk_begin; u < chunk_end; ++u) {
                const UniqueDirectMiss& um = scratch.unique[u];
                const std::byte* src = slab + um.slab_offset;
                for (std::size_t m = um.miss_begin; m < um.miss_end; ++m) {
                    std::memcpy(dst + scratch.misses[m].out_idx * rb, src, rb);
                }
            }
        }
        if (cached) {
            std::lock_guard<std::mutex> lk(ram_cache_->mu);
            for (std::size_t u = chunk_begin; u < chunk_end; ++u) {
                const UniqueDirectMiss& um = scratch.unique[u];
                const uint32_t rid = static_cast<uint32_t>(um.row_id);
                const std::size_t slot = ram_cache_->slot_of(rid);
                std::memcpy(ram_cache_->vals + slot * rb, slab + um.slab_offset, rb);
                ram_cache_->tags[slot] = rid + 1u;
            }
        }
    }
    if (ram_cache_ && local_reads > 0) {
        ram_cache_->disk_reads.fetch_add(local_reads, std::memory_order_relaxed);
    }
}

void PleHostTable::gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const {
    if (row_ids.empty() || shards_.empty()) return;
    if (io_mode_ == PleIoMode::direct) {
        if (dst == nullptr && !has_ram_cache()) return;
        gather_rows_direct(row_ids, dst);
        return;
    }
    const std::size_t rb = row_bytes_;
    const std::size_t n = row_ids.size();
    constexpr std::size_t k_prefetch_dist = 8;

    auto gather_range = [&](std::size_t begin, std::size_t end) {
        if (shards_.size() == 1) {
            const Shard& sh = shards_[0];
            for (std::size_t i = begin; i < end; ++i) {
                if (i + k_prefetch_dist < end) {
                    const uint64_t pr = static_cast<uint64_t>(row_ids[i + k_prefetch_dist]);
                    if (pr < sh.row_count) os::prefetch_read(sh.data + pr * rb);
                }
                const uint64_t r = static_cast<uint64_t>(row_ids[i]);
                SEPPIA_CHECK(r < sh.row_count, "ple: row index out of range");
                const std::byte* src = sh.data + r * rb;
                if (dst != nullptr) {
                    std::memcpy(dst + i * rb, src, rb);
                } else {
                    touch_row(src, rb);
                }
            }
            return;
        }
        for (std::size_t i = begin; i < end; ++i) {
            if (i + k_prefetch_dist < end) {
                const uint64_t pr = static_cast<uint64_t>(row_ids[i + k_prefetch_dist]);
                if (pr < total_rows_) {
                    if (const Shard* psh = find_shard(pr); psh != nullptr) {
                        os::prefetch_read(psh->data + (pr - psh->row_begin) * rb);
                    }
                }
            }
            const uint64_t r = static_cast<uint64_t>(row_ids[i]);
            SEPPIA_CHECK(r < total_rows_, "ple: sharded row index out of range");
            const Shard* sh = find_shard(r);
            SEPPIA_CHECK(sh != nullptr, "ple: shard lookup failed");
            const std::byte* src = sh->data + (r - sh->row_begin) * rb;
            if (dst != nullptr) {
                std::memcpy(dst + i * rb, src, rb);
            } else {
                touch_row(src, rb);
            }
        }
    };

    dispatch_range(n, gather_range);
}

void PlePrefetchWorker::run_loop() noexcept {
    for (;;) {
        QueueItem item{};
        bool skip_for_err = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            work_cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            item = std::move(queue_.front());
            queue_.pop_front();
            skip_for_err = (err_ != nullptr);
        }

        const auto slot = static_cast<std::size_t>(item.job.slot);
        std::exception_ptr step_err;
        if (!skip_for_err) {
            try {
                if (item.job.before_gather) item.job.before_gather();
                if (item.job.table != nullptr && !item.job.row_ids.empty()) {
                    item.job.table->gather_rows_raw(item.job.row_ids, item.job.host_dst);
                }
                if (item.job.after_gather) item.job.after_gather();
            } catch (...) {
                step_err = std::current_exception();
            }
        }
        item.job = {};
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (step_err && !err_) err_ = step_err;
            completed_seq_[slot] = item.seq;
        }
        done_cv_.notify_all();
    }
}

void PlePrefetchWorker::drop_pending_unlocked() noexcept {
    std::deque<QueueItem> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const QueueItem& item : queue_) {
            completed_seq_[static_cast<std::size_t>(item.job.slot)] = item.seq;
        }
        dropped.swap(queue_);
    }
    done_cv_.notify_all();
    dropped.clear();
}

void PlePrefetchWorker::submit(PlePrefetchJob job) {
    SEPPIA_CHECK(job.slot == 0 || job.slot == 1, "ple_prefetch: slot must be 0 or 1");
    const auto slot = static_cast<std::size_t>(job.slot);
    {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return stop_ || completed_seq_[slot] == submitted_seq_[slot]; });
        if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
        if (stop_) return;
        if (!thread_.joinable()) {
            thread_ = std::thread(&PlePrefetchWorker::run_loop, this);
        }
        const uint64_t seq = next_seq_ + 1;
        queue_.push_back(QueueItem{seq, std::move(job)});
        next_seq_ = seq;
        submitted_seq_[slot] = seq;
    }
    work_cv_.notify_one();
}

void PlePrefetchWorker::wait_slot(int slot) {
    SEPPIA_CHECK(slot == 0 || slot == 1, "ple_prefetch: slot must be 0 or 1");
    const auto idx = static_cast<std::size_t>(slot);
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return stop_ || completed_seq_[idx] == submitted_seq_[idx]; });
    if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
}

void PlePrefetchWorker::cancel_pending() {
    drop_pending_unlocked();
    drain();
}

void PlePrefetchWorker::drain() {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] {
        return completed_seq_[0] == submitted_seq_[0] && completed_seq_[1] == submitted_seq_[1];
    });
    if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
}

void PlePrefetchWorker::cancel_noexcept() noexcept {
    drop_pending_unlocked();
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] {
        return completed_seq_[0] == submitted_seq_[0] && completed_seq_[1] == submitted_seq_[1];
    });
    err_ = nullptr;
}

void PlePrefetchWorker::shutdown() noexcept {
    std::deque<QueueItem> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        for (const QueueItem& item : queue_) {
            completed_seq_[static_cast<std::size_t>(item.job.slot)] = item.seq;
        }
        dropped.swap(queue_);
    }
    work_cv_.notify_all();
    done_cv_.notify_all();
    dropped.clear();
    if (thread_.joinable()) thread_.join();
    err_ = nullptr;
}

}  // namespace seppia::models::qwen4
