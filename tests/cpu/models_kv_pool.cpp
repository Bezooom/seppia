#include "core/math.h"
#include "engine/kv_pool.h"
#include "engine/plan.h"
#include "models/common/batch.h"
#include "models/common/model.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

constexpr uint64_t splitmix64_inverse(uint64_t z) noexcept {
    constexpr uint64_t k_inv_mul2 = 0x319642b2d24d8ec3ULL;
    constexpr uint64_t k_inv_mul1 = 0x96de1b173f119089ULL;
    static_assert(0x94d049bb133111ebULL * k_inv_mul2 == 1ULL);
    static_assert(0xbf58476d1ce4e5b9ULL * k_inv_mul1 == 1ULL);

    z ^= z >> 31;
    z ^= z >> 62;
    z *= k_inv_mul2;
    z ^= z >> 27;
    z ^= z >> 54;
    z *= k_inv_mul1;
    z ^= z >> 30;
    z ^= z >> 60;
    return z - 0x9e3779b97f4a7c15ULL;
}

static_assert(math::splitmix64(splitmix64_inverse(0x0123456789abcdefULL)) ==
              0x0123456789abcdefULL);

std::vector<int32_t> make_tokens(int count, int32_t seed = 100) {
    std::vector<int32_t> out(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        out[static_cast<std::size_t>(i)] = seed + i;
    }
    return out;
}

PromptImage make_prompt_image(int token_pos, int width_px, int height_px, uint8_t fill,
                              uint8_t accent) {
    auto rgb = std::make_shared<std::vector<uint8_t>>(
        static_cast<std::size_t>(width_px) * static_cast<std::size_t>(height_px) * 3, fill);
    if (!rgb->empty()) {
        (*rgb)[rgb->size() / 2] = accent;
    }
    return PromptImage{token_pos, height_px, width_px, std::move(rgb)};
}

void insert_prompt(KvPool& pool, uint64_t req_id, std::span<const int32_t> tokens,
                   std::span<const tier::ImageDigest> images = {}, uint64_t tenant_ns = 0,
                   bool attach_ckpt = false, bool is_intermediate = false,
                   uint64_t tier_id = 0) {
    const KvMatchResult match = pool.match_prefix(tokens, images, tenant_ns);
    const int page_tokens = pool.config().page_tokens;
    const int total_pages = math::ceil_div(static_cast<int>(tokens.size()), page_tokens);
    const int extra_pages = std::max(0, total_pages - static_cast<int>(match.page_ids.size()));
    const int32_t slot = pool.admit_slot(req_id, match, extra_pages, tenant_ns);
    SEPPIA_TEST_CHECK(slot >= 0);
    (void)pool.seal_pages(slot, tokens, images);
    const int full_tokens = (static_cast<int>(tokens.size()) / page_tokens) * page_tokens;
    if (attach_ckpt && full_tokens > 0) {
        const auto ckpt = pool.attach_checkpoint(
            slot, tokens.first(static_cast<std::size_t>(full_tokens)), images, is_intermediate);
        SEPPIA_TEST_CHECK(ckpt.checkpoint_slot >= 0);
    }
    if (tier_id != 0 && full_tokens > 0) {
        SEPPIA_TEST_CHECK(pool.attach_tier_entry(
            tokens.first(static_cast<std::size_t>(full_tokens)), images, tenant_ns, tier_id));
    }
    pool.release_slot(slot);
}

void test_sha256_nist_vectors() {
    const auto empty_digest = sha256_bytes({});
    SEPPIA_TEST_EQ(empty_digest[0], 0xe3b0c44298fc1c14ULL);
    SEPPIA_TEST_EQ(empty_digest[1], 0x9afbf4c8996fb924ULL);
    SEPPIA_TEST_EQ(empty_digest[2], 0x27ae41e4649b934cULL);
    SEPPIA_TEST_EQ(empty_digest[3], 0xa495991b7852b855ULL);

    constexpr std::string_view k_abc = "abc";
    const auto abc_digest = sha256_bytes(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(k_abc.data()), k_abc.size()));
    SEPPIA_TEST_EQ(abc_digest[0], 0xba7816bf8f01cfeaULL);
    SEPPIA_TEST_EQ(abc_digest[1], 0x414140de5dae2223ULL);
    SEPPIA_TEST_EQ(abc_digest[2], 0xb00361a396177a9cULL);
    SEPPIA_TEST_EQ(abc_digest[3], 0xb410ff61f20015adULL);

    constexpr std::string_view k_long =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    const auto long_digest = sha256_bytes(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(k_long.data()), k_long.size()));
    SEPPIA_TEST_EQ(long_digest[0], 0x248d6a61d20638b8ULL);
    SEPPIA_TEST_EQ(long_digest[1], 0xe5c026930c3e6039ULL);
    SEPPIA_TEST_EQ(long_digest[2], 0xa33ce45964ff2167ULL);
    SEPPIA_TEST_EQ(long_digest[3], 0xf6ecedd419db06c1ULL);
}

void test_batch_contracts_and_defaults() {
    models::BatchSpec spec{};
    SEPPIA_TEST_CHECK(!spec.supports_batching());
    SEPPIA_TEST_CHECK(!spec.supports_spec_verify());
    SEPPIA_TEST_CHECK(spec.branch_mode == models::BranchMode::any_page);
    SEPPIA_TEST_EQ(spec.page_tokens, 16);
    SEPPIA_TEST_EQ(spec.max_slots, 1);

    spec.max_slots = 64;
    spec.max_neural_spec_slots = 32;
    spec.max_suffix_spec_slots = 64;
    spec.max_spec_verify_rows = 128;
    SEPPIA_TEST_CHECK(spec.supports_batching());
    SEPPIA_TEST_CHECK(spec.supports_spec_verify());

    models::PageKey a{};
    a.tokens = {1, 2, 3};
    models::PageKey b = a;
    SEPPIA_TEST_CHECK(a == b);
    b.tenant_ns = 1;
    SEPPIA_TEST_CHECK(!(a == b));

    models::PrefillRequest req{};
    SEPPIA_TEST_EQ(req.slot_id, 0);
    SEPPIA_TEST_CHECK(req.page_ids.empty());
    SEPPIA_TEST_EQ(req.total_seq_tokens, 0);
    SEPPIA_TEST_CHECK(req.wants_logits);

    SEPPIA_TEST_EQ(tier::name_of(tier::CacheIsolation::global), std::string_view("global"));
    SEPPIA_TEST_EQ(tier::name_of(tier::CacheIsolation::tenant), std::string_view("tenant"));
    SEPPIA_TEST_EQ(tier::name_of(tier::CacheIsolation::off), std::string_view("off"));
    SEPPIA_TEST_CHECK(tier::parse_cache_isolation("tenant") == tier::CacheIsolation::tenant);
    SEPPIA_TEST_CHECK(!tier::parse_cache_isolation("bogus").has_value());
}

void test_forced_splitmix64_inverse_collision() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 64;
    cfg.mapped_pages = 64;
    cfg.grow_step_pages = 16;
    KvPool pool(cfg);

    std::vector<int32_t> prompt_a = make_tokens(32, 1000);
    insert_prompt(pool, 1, prompt_a);

    const std::array<uint64_t, 4> no_img{};
    const uint64_t target_hash =
        kv_page_chain_hash(0, 0, false, no_img, std::span<const int32_t>(prompt_a.data(), 16));

    std::vector<int32_t> prompt_b(32, 0);
    for (int i = 0; i < 14; ++i) {
        prompt_b[static_cast<std::size_t>(i)] = 90000 + i;
    }
    const uint64_t prev_hash =
        kv_page_chain_hash(0, 0, false, no_img, std::span<const int32_t>(prompt_b.data(), 14));
    const uint64_t forged_word = splitmix64_inverse(target_hash) ^ prev_hash;
    prompt_b[14] = static_cast<int32_t>(static_cast<uint32_t>(forged_word & 0xFFFFFFFFULL));
    prompt_b[15] = static_cast<int32_t>(static_cast<uint32_t>(forged_word >> 32));
    for (int i = 16; i < 32; ++i) {
        prompt_b[static_cast<std::size_t>(i)] = 50000 + i;
    }

    const uint64_t forged_hash =
        kv_page_chain_hash(0, 0, false, no_img, std::span<const int32_t>(prompt_b.data(), 16));
    SEPPIA_TEST_EQ(forged_hash, target_hash);
    SEPPIA_TEST_CHECK(std::vector<int32_t>(prompt_a.begin(), prompt_a.begin() + 16) !=
                      std::vector<int32_t>(prompt_b.begin(), prompt_b.begin() + 16));

    const KvMatchResult miss = pool.match_prefix(prompt_b);
    SEPPIA_TEST_EQ(miss.reused_tokens, 0);
    SEPPIA_TEST_CHECK(miss.page_ids.empty());

    insert_prompt(pool, 2, prompt_b);

    std::vector<int32_t> query_a = prompt_a;
    query_a.push_back(777);
    const KvMatchResult hit_a = pool.match_prefix(query_a);
    SEPPIA_TEST_EQ(hit_a.reused_tokens, 32);

    std::vector<int32_t> query_b = prompt_b;
    query_b.push_back(888);
    const KvMatchResult hit_b = pool.match_prefix(query_b);
    SEPPIA_TEST_EQ(hit_b.reused_tokens, 32);
    SEPPIA_TEST_CHECK(hit_a.page_ids[0] != hit_b.page_ids[0]);

    pool.verify_invariants();
}

void test_two_image_identical_placeholder_isolation() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 128;
    cfg.mapped_pages = 128;
    cfg.grow_step_pages = 16;
    KvPool pool(cfg);

    constexpr image::GridSpec k_grid{.tile_px = 40};
    const PromptImage img1 = make_prompt_image(16, 160, 160, 0x10, 0xAA);
    const PromptImage img2 = make_prompt_image(16, 160, 160, 0x10, 0xBB);
    const auto dig1 = compute_image_digests(std::span<const PromptImage>(&img1, 1), k_grid);
    const auto dig2 = compute_image_digests(std::span<const PromptImage>(&img2, 1), k_grid);
    SEPPIA_TEST_EQ(dig1.size(), std::size_t{1});
    SEPPIA_TEST_EQ(dig1[0].token_count, 16);
    SEPPIA_TEST_CHECK(dig1[0].sha256 != dig2[0].sha256);

    std::vector<int32_t> prompt(64, 0);
    for (int i = 0; i < 16; ++i) prompt[static_cast<std::size_t>(i)] = 100 + i;
    for (int i = 16; i < 32; ++i) prompt[static_cast<std::size_t>(i)] = -1;
    for (int i = 32; i < 64; ++i) prompt[static_cast<std::size_t>(i)] = 200 + i;

    insert_prompt(pool, 1, prompt, dig1);

    std::vector<int32_t> prompt_ext = prompt;
    prompt_ext.push_back(999);

    const KvMatchResult same_img = pool.match_prefix(prompt_ext, dig1);
    SEPPIA_TEST_EQ(same_img.reused_tokens, 64);

    const KvMatchResult other_img = pool.match_prefix(prompt_ext, dig2);
    SEPPIA_TEST_EQ(other_img.reused_tokens, 16);

    const KvMatchResult text_only = pool.match_prefix(prompt_ext, {});
    SEPPIA_TEST_EQ(text_only.reused_tokens, 16);

    const PromptImage img_at_0_a = make_prompt_image(0, 160, 160, 0x20, 0x01);
    const PromptImage img_at_0_b = make_prompt_image(0, 160, 160, 0x20, 0x02);
    const auto d0_a =
        compute_image_digests(std::span<const PromptImage>(&img_at_0_a, 1), k_grid);
    const auto d0_b =
        compute_image_digests(std::span<const PromptImage>(&img_at_0_b, 1), k_grid);

    std::vector<int32_t> p0(48, -1);
    for (int i = 16; i < 48; ++i) p0[static_cast<std::size_t>(i)] = 300 + i;
    insert_prompt(pool, 2, p0, d0_a);

    std::vector<int32_t> p0_ext = p0;
    p0_ext.push_back(42);
    SEPPIA_TEST_EQ(pool.match_prefix(p0_ext, d0_a).reused_tokens, 48);
    SEPPIA_TEST_EQ(pool.match_prefix(p0_ext, d0_b).reused_tokens, 0);

    pool.verify_invariants();
}

void test_tenant_isolation_modes() {
    const auto base = make_tokens(64, 500);
    auto query = base;
    query.push_back(999);

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 64;
        cfg.grow_step_pages = 16;
        cfg.isolation = tier::CacheIsolation::global;
        KvPool pool(cfg);

        insert_prompt(pool, 1, base, {}, 0u);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 0u).reused_tokens, 64);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 101u).reused_tokens, 0);

        insert_prompt(pool, 2, base, {}, 101u);
        const auto m0 = pool.match_prefix(query, {}, 0u);
        const auto m1 = pool.match_prefix(query, {}, 101u);
        SEPPIA_TEST_EQ(m0.reused_tokens, 64);
        SEPPIA_TEST_EQ(m1.reused_tokens, 64);
        SEPPIA_TEST_CHECK(m0.page_ids[0] != m1.page_ids[0]);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 202u).reused_tokens, 0);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 64;
        cfg.grow_step_pages = 16;
        cfg.isolation = tier::CacheIsolation::tenant;
        KvPool pool(cfg);

        insert_prompt(pool, 1, base, {}, 101u);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 101u).reused_tokens, 64);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 202u).reused_tokens, 0);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 0u).reused_tokens, 0);

        insert_prompt(pool, 2, base, {}, 202u);
        const auto m1 = pool.match_prefix(query, {}, 101u);
        const auto m2 = pool.match_prefix(query, {}, 202u);
        SEPPIA_TEST_EQ(m1.reused_tokens, 64);
        SEPPIA_TEST_EQ(m2.reused_tokens, 64);
        SEPPIA_TEST_CHECK(m1.page_ids[0] != m2.page_ids[0]);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 64;
        cfg.grow_step_pages = 16;
        cfg.isolation = tier::CacheIsolation::off;
        KvPool pool(cfg);

        insert_prompt(pool, 1, base, {}, 101u);
        SEPPIA_TEST_EQ(pool.match_prefix(query, {}, 101u).reused_tokens, 0);
        SEPPIA_TEST_EQ(pool.stats().cached_unpinned_pages, 0);
        SEPPIA_TEST_EQ(pool.stats().free_pages, 64);
        pool.verify_invariants();
    }
}

void test_leave_one_token_and_checkpointed_branch_mode() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 128;
    cfg.mapped_pages = 128;
    cfg.grow_step_pages = 16;
    cfg.checkpoint_slots = 2;
    cfg.branch_mode = models::BranchMode::checkpointed;
    KvPool pool(cfg);

    const auto p64 = make_tokens(64, 10);
    insert_prompt(pool, 1, p64, {}, 0, false);
    auto q65 = p64;
    q65.push_back(999);
    SEPPIA_TEST_EQ(pool.match_prefix(q65).reused_tokens, 0);

    const int32_t slot = pool.admit_slot(2, {}, 4, 0);
    SEPPIA_TEST_CHECK(slot >= 0);
    (void)pool.seal_pages(slot, p64);
    const auto ck32 =
        pool.attach_checkpoint(slot, std::span<const int32_t>(p64.data(), 32), {}, true);
    SEPPIA_TEST_CHECK(ck32.checkpoint_slot >= 0);
    const auto ck64 = pool.attach_checkpoint(slot, p64, {}, false);
    SEPPIA_TEST_CHECK(ck64.checkpoint_slot >= 0);
    SEPPIA_TEST_CHECK(ck64.checkpoint_slot != ck32.checkpoint_slot);
    pool.release_slot(slot);

    const auto exact64 = pool.match_prefix(p64);
    SEPPIA_TEST_EQ(exact64.reused_tokens, 32);
    SEPPIA_TEST_EQ(exact64.checkpoint_slot, ck32.checkpoint_slot);

    const auto plus1 = pool.match_prefix(q65);
    SEPPIA_TEST_EQ(plus1.reused_tokens, 64);
    SEPPIA_TEST_EQ(plus1.checkpoint_slot, ck64.checkpoint_slot);

    const auto tiny = make_tokens(1, 10);
    SEPPIA_TEST_EQ(pool.match_prefix(tiny).reused_tokens, 0);

    const auto other_p = make_tokens(32, 9000);
    const int32_t slot3 = pool.admit_slot(3, {}, 2, 0);
    SEPPIA_TEST_CHECK(slot3 >= 0);
    (void)pool.seal_pages(slot3, other_p);
    const auto ck_other = pool.attach_checkpoint(slot3, other_p, {}, false);
    SEPPIA_TEST_CHECK(ck_other.checkpoint_slot == ck32.checkpoint_slot);
    SEPPIA_TEST_CHECK(ck_other.evicted.has_value());
    SEPPIA_TEST_EQ(ck_other.evicted->checkpoint_slot, ck32.checkpoint_slot);
    SEPPIA_TEST_EQ(ck_other.evicted->matched_tokens, 32);
    pool.release_slot(slot3);

    SEPPIA_TEST_EQ(pool.match_prefix(p64).reused_tokens, 0);

    SEPPIA_TEST_CHECK(
        pool.attach_tier_entry(std::span<const int32_t>(p64.data(), 32), {}, 0, 777u));
    const auto l2_hit = pool.match_prefix(p64);
    SEPPIA_TEST_EQ(l2_hit.reused_tokens, 32);
    SEPPIA_TEST_EQ(l2_hit.checkpoint_slot, -1);
    SEPPIA_TEST_EQ(l2_hit.tier_store_id, uint64_t{777});

    pool.detach_tier_entry(777u);
    SEPPIA_TEST_EQ(pool.match_prefix(p64).reused_tokens, 0);
    pool.verify_invariants();
}

void test_32k_radix_lookup_latency() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 4096;
    cfg.mapped_pages = 4096;
    cfg.grow_step_pages = 512;
    KvPool pool(cfg);

    constexpr int k_prompt_tokens = 32768;
    const auto cached = make_tokens(k_prompt_tokens, 10000);
    insert_prompt(pool, 1, cached);

    auto query = cached;
    query.push_back(42);

    const KvMatchResult warm = pool.match_prefix(query);
    SEPPIA_TEST_EQ(warm.reused_tokens, k_prompt_tokens);

    constexpr int k_iters = 500;
    const auto t0 = std::chrono::steady_clock::now();
    int64_t total_reused = 0;
    for (int i = 0; i < k_iters; ++i) {
        const KvMatchResult m = pool.match_prefix(query);
        total_reused += m.reused_tokens;
    }
    const auto t1 = std::chrono::steady_clock::now();
    SEPPIA_TEST_EQ(total_reused, static_cast<int64_t>(k_iters) * k_prompt_tokens);

    const double avg_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(k_iters);

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define SEPPIA_TEST_HAS_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define SEPPIA_TEST_HAS_SANITIZER 1
#endif
#endif

#if defined(NDEBUG) && !defined(SEPPIA_TEST_HAS_SANITIZER)
    SEPPIA_TEST_CHECK(avg_us < 10.0);
#else
    SEPPIA_TEST_CHECK(avg_us < 500.0);
#endif
    pool.verify_invariants();
}

void test_64_active_slots_and_preferred_slot() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = models::k_max_active_slots;
    cfg.reserved_max_pages = 512;
    cfg.mapped_pages = 512;
    cfg.grow_step_pages = 64;
    KvPool pool(cfg);

    const auto shared = make_tokens(32, 700);
    insert_prompt(pool, 1, shared);

    std::vector<int32_t> slots;
    slots.reserve(static_cast<std::size_t>(models::k_max_active_slots));
    for (int i = 0; i < models::k_max_active_slots; ++i) {
        auto prompt = shared;
        prompt.push_back(10000 + i);
        const KvMatchResult m = pool.match_prefix(prompt);
        SEPPIA_TEST_EQ(m.reused_tokens, 32);
        const int32_t preferred = (i == 0) ? 5 : -1;
        const int32_t sid = pool.admit_slot(static_cast<uint64_t>(100 + i), m, 1, 0, preferred);
        SEPPIA_TEST_CHECK(sid >= 0);
        if (i == 0) SEPPIA_TEST_EQ(sid, 5);
        slots.push_back(sid);
    }

    SEPPIA_TEST_EQ(pool.stats().active_slots, models::k_max_active_slots);
    SEPPIA_TEST_EQ(pool.admit_slot(999, {}, 1, 0), -1);

    const auto snaps = pool.active_slot_snapshots();
    SEPPIA_TEST_EQ(static_cast<int>(snaps.size()), models::k_max_active_slots);
    const int32_t vid = plan::victim(snaps);
    SEPPIA_TEST_EQ(vid, slots.back());
    const auto preempted = pool.preempt_slot(vid);
    SEPPIA_TEST_CHECK(preempted.has_value());
    SEPPIA_TEST_EQ(preempted->slot_id, vid);
    slots.pop_back();

    for (int32_t sid : slots) pool.release_slot(sid);
    SEPPIA_TEST_EQ(pool.stats().active_slots, 0);
    pool.verify_invariants();
}

void test_50k_op_fuzz_cow_lifo_preempt_and_monotonic_shrink() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 8;
    cfg.reserved_max_pages = 256;
    cfg.mapped_pages = 64;
    cfg.grow_step_pages = 16;
    cfg.checkpoint_slots = 4;
    cfg.branch_mode = models::BranchMode::any_page;
    KvPool pool(cfg);

    struct LiveReq {
        int32_t slot_id = -1;
        uint64_t req_id = 0;
        uint64_t admit_order = 0;
        std::vector<int32_t> tokens;
    };

    std::mt19937_64 rng(0x5E991A2026ULL);
    std::vector<LiveReq> live;
    uint64_t next_req_id = 1;
    uint64_t next_order = 1;

    constexpr int k_num_prefixes = 6;
    std::vector<std::vector<int32_t>> shared_prefixes(k_num_prefixes);
    for (int i = 0; i < k_num_prefixes; ++i) {
        shared_prefixes[static_cast<std::size_t>(i)] = make_tokens(32 + i * 16, 1000 * (i + 1));
    }

    int cow_copies = 0;
    int preempts = 0;
    int shrinks = 0;
    int grows = 0;

    constexpr int k_ops = 50000;
    for (int op = 0; op < k_ops; ++op) {
        const uint32_t roll = static_cast<uint32_t>(rng() % 100u);

        if (roll < 28u && static_cast<int>(live.size()) < cfg.max_slots) {
            const auto& base = shared_prefixes[static_cast<std::size_t>(rng() % k_num_prefixes)];
            std::vector<int32_t> prompt = base;
            const int tail = static_cast<int>(1 + (rng() % 48u));
            for (int k = 0; k < tail; ++k) {
                prompt.push_back(static_cast<int32_t>(rng() % 32u));
            }
            const KvMatchResult match = pool.match_prefix(prompt);
            SEPPIA_TEST_CHECK(match.reused_tokens <= static_cast<int>(prompt.size()) - 1);
            const int total_pages =
                math::ceil_div(static_cast<int>(prompt.size()), cfg.page_tokens);
            const int extra = std::max(0, total_pages - static_cast<int>(match.page_ids.size()));
            const uint64_t req_id = next_req_id++;
            const int32_t sid = pool.admit_slot(req_id, match, extra, 0);
            if (sid >= 0) {
                live.push_back(LiveReq{sid, req_id, next_order++, std::move(prompt)});
            }
        } else if (roll < 52u && !live.empty()) {
            const std::size_t idx = static_cast<std::size_t>(rng() % live.size());
            LiveReq& r = live[idx];
            const int32_t extra = static_cast<int32_t>(1 + (rng() % 3u));
            const KvStepReserveRequest req{r.slot_id, extra};
            std::vector<KvStepAllocation> allocs;
            if (pool.try_reserve_step(std::span<const KvStepReserveRequest>(&req, 1), allocs)) {
                SEPPIA_TEST_EQ(static_cast<int32_t>(allocs.size()), extra);
                for (int k = 0; k < extra * cfg.page_tokens; ++k) {
                    r.tokens.push_back(static_cast<int32_t>(rng() % 64u));
                }
            } else if (live.size() >= 2) {
                auto oldest_it = std::min_element(
                    live.begin(), live.end(),
                    [](const LiveReq& a, const LiveReq& b) { return a.admit_order < b.admit_order; });
                auto newest_it = std::max_element(
                    live.begin(), live.end(),
                    [](const LiveReq& a, const LiveReq& b) { return a.admit_order < b.admit_order; });
                const auto snaps = pool.active_slot_snapshots();
                const int32_t vid = plan::victim(snaps);
                const auto victim = pool.preempt_slot(vid);
                SEPPIA_TEST_CHECK(victim.has_value());
                SEPPIA_TEST_EQ(victim->slot_id, newest_it->slot_id);
                SEPPIA_TEST_EQ(victim->request_id, newest_it->req_id);
                SEPPIA_TEST_CHECK(victim->slot_id != oldest_it->slot_id);
                live.erase(newest_it);
                ++preempts;
            }
        } else if (roll < 70u && !live.empty()) {
            const std::size_t idx = static_cast<std::size_t>(rng() % live.size());
            LiveReq& r = live[idx];
            (void)pool.seal_pages(r.slot_id, r.tokens);
            const int full_toks =
                (static_cast<int>(r.tokens.size()) / cfg.page_tokens) * cfg.page_tokens;
            if (full_toks > 0 && (rng() % 4u) == 0u) {
                (void)pool.attach_checkpoint(
                    r.slot_id,
                    std::span<const int32_t>(r.tokens.data(), static_cast<std::size_t>(full_toks)),
                    {}, (rng() % 2u) == 0u);
            }
        } else if (roll < 80u && !live.empty()) {
            const std::size_t idx = static_cast<std::size_t>(rng() % live.size());
            LiveReq& r = live[idx];
            const auto pages = pool.slot_pages(r.slot_id);
            if (!pages.empty()) {
                const int32_t last_idx = static_cast<int32_t>(pages.size()) - 1;
                const KvCowResult cow = pool.cow_page(r.slot_id, last_idx);
                if (cow.is_ok && cow.is_copied) {
                    SEPPIA_TEST_CHECK(cow.new_page_id != cow.old_page_id);
                    SEPPIA_TEST_EQ(pool.page_refcount(cow.new_page_id), 1);
                    ++cow_copies;
                }
            }
        } else if (roll < 92u && !live.empty()) {
            const std::size_t idx = static_cast<std::size_t>(rng() % live.size());
            pool.release_slot(live[idx].slot_id);
            live.erase(live.begin() + static_cast<std::ptrdiff_t>(idx));
        } else if (roll < 96u) {
            const int cur_mapped = pool.stats().mapped_pages;
            if (cur_mapped < cfg.reserved_max_pages) {
                const int next_mapped =
                    std::min(cfg.reserved_max_pages, cur_mapped + cfg.grow_step_pages);
                SEPPIA_TEST_EQ(pool.grow_mapped(next_mapped), next_mapped);
                ++grows;
            }
        } else {
            const int before = pool.stats().mapped_pages;
            const int target = cfg.grow_step_pages * static_cast<int>(1 + (rng() % 4u));
            (void)pool.evict_cached_above(target);
            const int highest = pool.highest_live_page_id();
            const int after = pool.shrink_mapped(target);
            SEPPIA_TEST_CHECK(after <= before);
            SEPPIA_TEST_CHECK(after >= highest + 1);
            if (after < before) ++shrinks;
        }

        if ((op % 1000) == 0) {
            pool.verify_invariants();
        }
    }

    for (const LiveReq& r : live) {
        pool.release_slot(r.slot_id);
    }
    live.clear();
    pool.verify_invariants();

    (void)pool.evict_cached_above(0);
    SEPPIA_TEST_EQ(pool.highest_live_page_id(), -1);
    SEPPIA_TEST_EQ(pool.shrink_mapped(0), 0);
    SEPPIA_TEST_EQ(pool.stats().active_pages, 0);
    SEPPIA_TEST_EQ(pool.stats().cached_unpinned_pages, 0);
    SEPPIA_TEST_EQ(pool.stats().free_pages, 0);
    SEPPIA_TEST_CHECK(cow_copies > 0);
    SEPPIA_TEST_CHECK(preempts > 0);
    SEPPIA_TEST_CHECK(grows > 0);
    SEPPIA_TEST_CHECK(shrinks > 0);
    pool.verify_invariants();
}

void test_min_heap_lowest_page_allocation_and_tail_trim() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 64;
    cfg.mapped_pages = 32;
    cfg.grow_step_pages = 16;
    KvPool pool(cfg);

    const int32_t s1 = pool.admit_slot(1, {}, 4, 0);
    const int32_t s2 = pool.admit_slot(2, {}, 4, 0);
    SEPPIA_TEST_CHECK(s1 >= 0 && s2 >= 0);
    const auto p1 = pool.slot_pages(s1);
    const auto p2 = pool.slot_pages(s2);
    SEPPIA_TEST_CHECK((p1 == std::vector<int32_t>{0, 1, 2, 3}));
    SEPPIA_TEST_CHECK((p2 == std::vector<int32_t>{4, 5, 6, 7}));

    pool.trim_tail_pages(s2, 2);
    SEPPIA_TEST_CHECK((pool.slot_pages(s2) == std::vector<int32_t>{4, 5}));
    SEPPIA_TEST_EQ(pool.page_refcount(6), 0);
    SEPPIA_TEST_EQ(pool.page_refcount(7), 0);

    pool.release_slot(s1);
    std::vector<int32_t> reallocated;
    SEPPIA_TEST_CHECK(pool.reserve_slot_pages(s2, 3, reallocated));
    SEPPIA_TEST_CHECK((reallocated == std::vector<int32_t>{0, 1, 2}));

    pool.release_slot(s2);
    SEPPIA_TEST_EQ(pool.shrink_mapped(16), 16);
    pool.verify_invariants();
}

void test_concurrent_readers_and_writers_tsan() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 8;
    cfg.reserved_max_pages = 128;
    cfg.mapped_pages = 128;
    cfg.grow_step_pages = 32;
    KvPool pool(cfg);

    std::atomic<bool> stop{false};
    std::exception_ptr worker_err;
    std::exception_ptr reader_err;

    std::thread reader([&] {
        try {
            const auto probe = make_tokens(64, 100);
            while (!stop.load(std::memory_order_relaxed)) {
                const KvPoolStats st = pool.stats();
                SEPPIA_TEST_EQ(st.free_pages + st.active_pages + st.cached_unpinned_pages,
                               st.mapped_pages);
                (void)pool.match_prefix(probe);
            }
        } catch (...) {
            reader_err = std::current_exception();
        }
    });

    std::thread writer([&] {
        try {
            for (int iter = 0; iter < 500; ++iter) {
                const auto toks = make_tokens(48 + (iter % 4) * 16, 100 + (iter % 3));
                const KvMatchResult m = pool.match_prefix(toks);
                const int need = std::max(0, math::ceil_div(static_cast<int>(toks.size()), 16) -
                                                 static_cast<int>(m.page_ids.size()));
                const int32_t sid = pool.admit_slot(static_cast<uint64_t>(iter + 1), m, need, 0);
                if (sid >= 0) {
                    (void)pool.seal_pages(sid, toks);
                    pool.release_slot(sid);
                }
            }
        } catch (...) {
            worker_err = std::current_exception();
        }
        stop.store(true, std::memory_order_relaxed);
    });

    writer.join();
    reader.join();
    if (worker_err) std::rethrow_exception(worker_err);
    if (reader_err) std::rethrow_exception(reader_err);
    pool.verify_invariants();
}

void test_cold_tier_radix_index_and_recent_branches() {
    KvPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.max_slots = 4;
    cfg.reserved_max_pages = 32;
    cfg.mapped_pages = 32;
    cfg.grow_step_pages = 16;
    cfg.checkpoint_slots = 2;
    cfg.branch_mode = models::BranchMode::checkpointed;
    cfg.isolation = tier::CacheIsolation::tenant;
    KvPool pool(cfg);

    const auto p32 = make_tokens(32, 300);
    const auto p48 = make_tokens(48, 300);
    const auto q49 = make_tokens(49, 300);

    SEPPIA_TEST_CHECK(pool.attach_tier_entry(p48, {}, 42, 9001));
    const KvMatchResult cold_hit = pool.match_prefix(q49, {}, 42);
    SEPPIA_TEST_EQ(cold_hit.reused_tokens, 48);
    SEPPIA_TEST_EQ(cold_hit.tier_store_id, uint64_t{9001});
    SEPPIA_TEST_CHECK(cold_hit.page_ids.empty());
    SEPPIA_TEST_EQ(pool.match_prefix(q49, {}, 99).reused_tokens, 0);

    tier::ImageDigest img_a{0, 16, {1ULL, 2ULL, 3ULL, 4ULL}};
    tier::ImageDigest img_b{0, 16, {5ULL, 6ULL, 7ULL, 8ULL}};
    const std::array<tier::ImageDigest, 1> ia{img_a};
    const std::array<tier::ImageDigest, 1> ib{img_b};
    SEPPIA_TEST_CHECK(pool.attach_tier_entry(p32, ia, 42, 9002));
    const KvMatchResult img_hit = pool.match_prefix(q49, ia, 42);
    SEPPIA_TEST_EQ(img_hit.reused_tokens, 32);
    SEPPIA_TEST_EQ(img_hit.tier_store_id, uint64_t{9002});
    SEPPIA_TEST_EQ(pool.match_prefix(q49, ib, 42).reused_tokens, 0);

    const int32_t s0 = pool.admit_slot(1, {}, 2, 42);
    SEPPIA_TEST_CHECK(s0 >= 0);
    (void)pool.seal_pages(s0, p32);
    const auto ck = pool.attach_checkpoint(s0, p32);
    SEPPIA_TEST_CHECK(ck.checkpoint_slot >= 0);
    pool.release_slot(s0);

    const auto unparked = pool.recent_unparked_branches(16, 4);
    SEPPIA_TEST_EQ(unparked.size(), std::size_t{1});
    SEPPIA_TEST_EQ(unparked[0].tokens.size(), std::size_t{32});
    SEPPIA_TEST_EQ(unparked[0].checkpoint_slot, ck.checkpoint_slot);

    const KvMatchResult deeper_tier = pool.match_prefix(q49, {}, 42);
    SEPPIA_TEST_EQ(deeper_tier.reused_tokens, 48);
    SEPPIA_TEST_EQ(deeper_tier.tier_store_id, uint64_t{9001});
    SEPPIA_TEST_CHECK(deeper_tier.page_ids.empty());

    pool.detach_tier_entry(9001);
    const KvMatchResult l1_hit = pool.match_prefix(q49, {}, 42);
    SEPPIA_TEST_EQ(l1_hit.reused_tokens, 32);
    SEPPIA_TEST_EQ(l1_hit.checkpoint_slot, ck.checkpoint_slot);
    SEPPIA_TEST_EQ(l1_hit.page_ids.size(), std::size_t{2});

    pool.clear_tier_entries();
    SEPPIA_TEST_EQ(pool.match_prefix(q49, ia, 42).reused_tokens, 0);
    pool.verify_invariants();
}

void test_tier_index_longest_prefix_isolation_and_tsan_hammer() {
    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 64;
        cfg.mapped_pages = 64;
        cfg.grow_step_pages = 16;
        cfg.branch_mode = models::BranchMode::any_page;
        cfg.isolation = tier::CacheIsolation::tenant;
        KvPool pool(cfg);

        const auto p32 = make_tokens(32, 700);
        const auto p64 = make_tokens(64, 700);
        const auto p96 = make_tokens(96, 700);
        auto q97 = p96;
        q97.push_back(42);

        SEPPIA_TEST_CHECK(pool.attach_tier_entry(p32, {}, 11, 1001));
        SEPPIA_TEST_CHECK(pool.attach_tier_entry(p64, {}, 11, 1002));
        SEPPIA_TEST_CHECK(pool.attach_tier_entry(p96, {}, 11, 1003));
        SEPPIA_TEST_EQ(pool.find_tier_entry_id(p64, {}, 11), uint64_t{1002});
        SEPPIA_TEST_EQ(pool.find_tier_entry_id(p64, {}, 22), uint64_t{0});

        const KvMatchResult m96 = pool.match_prefix(q97, {}, 11);
        SEPPIA_TEST_EQ(m96.reused_tokens, 96);
        SEPPIA_TEST_EQ(m96.tier_store_id, uint64_t{1003});
        SEPPIA_TEST_CHECK(m96.page_ids.empty());

        insert_prompt(pool, 1, p64, {}, 11);
        const KvMatchResult deeper_tier = pool.match_prefix(q97, {}, 11);
        SEPPIA_TEST_EQ(deeper_tier.reused_tokens, 96);
        SEPPIA_TEST_EQ(deeper_tier.tier_store_id, uint64_t{1003});
        SEPPIA_TEST_CHECK(deeper_tier.page_ids.empty());

        pool.detach_tier_entry(1003);
        const KvMatchResult l1_equal_wins = pool.match_prefix(q97, {}, 11);
        SEPPIA_TEST_EQ(l1_equal_wins.reused_tokens, 64);
        SEPPIA_TEST_EQ(l1_equal_wins.page_ids.size(), std::size_t{4});

        auto q65 = p64;
        q65.push_back(77);
        SEPPIA_TEST_EQ(pool.match_prefix(q65, {}, 22).reused_tokens, 0);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 32;
        cfg.mapped_pages = 32;
        cfg.grow_step_pages = 16;
        cfg.isolation = tier::CacheIsolation::off;
        KvPool pool(cfg);

        const auto p32 = make_tokens(32, 800);
        SEPPIA_TEST_CHECK(!pool.attach_tier_entry(p32, {}, 11, 555));
        SEPPIA_TEST_EQ(pool.find_tier_entry_id(p32, {}, 11), uint64_t{0});
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 8;
        cfg.reserved_max_pages = 128;
        cfg.mapped_pages = 128;
        cfg.grow_step_pages = 32;
        cfg.checkpoint_slots = 4;
        cfg.branch_mode = models::BranchMode::checkpointed;
        cfg.isolation = tier::CacheIsolation::tenant;
        KvPool pool(cfg);

        constexpr int k_threads = 8;
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<int> errors{0};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);

        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    ready.fetch_add(1, std::memory_order_acq_rel);
                    while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                    const uint64_t tenant = static_cast<uint64_t>(1 + (t % 3));
                    for (int i = 0; i < 60; ++i) {
                        const auto toks =
                            make_tokens(32 + (i % 3) * 16, 1000 + (t % 4) * 50 + (i % 2) * 10);
                        const KvMatchResult m = pool.match_prefix(toks, {}, tenant);
                        const int need =
                            std::max(0, math::ceil_div(static_cast<int>(toks.size()), 16) -
                                            static_cast<int>(m.page_ids.size()));
                        const int32_t sid = pool.admit_slot(
                            static_cast<uint64_t>(t * 1000 + i + 1), m, need, tenant);
                        if (sid >= 0) {
                            (void)pool.seal_pages(sid, toks);
                            const int aligned = (static_cast<int>(toks.size()) / 16) * 16;
                            (void)pool.attach_checkpoint(
                                sid,
                                std::span<const int32_t>(toks.data(),
                                                         static_cast<std::size_t>(aligned)));
                            pool.release_slot(sid);
                        }
                        const uint64_t tid = static_cast<uint64_t>(t * 1000 + i + 10);
                        (void)pool.attach_tier_entry(toks, {}, tenant, tid);
                        (void)pool.find_tier_entry_id(toks, {}, tenant);
                        if ((i & 3) == 0) pool.detach_tier_entry(tid);
                        if (t == 0 && (i % 15) == 0) pool.clear_tier_entries();
                        (void)pool.recent_unparked_branches(16, 4);
                        const KvPoolStats st = pool.stats();
                        if (st.free_pages + st.active_pages + st.cached_unpinned_pages !=
                            st.mapped_pages) {
                            errors.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                } catch (...) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        while (ready.load(std::memory_order_acquire) < k_threads) std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (std::thread& w : workers) w.join();

        SEPPIA_TEST_EQ(errors.load(std::memory_order_acquire), 0);
        pool.verify_invariants();
    }
}

void test_checkpoint_lifecycle_all_kv_formats() {
    for (const auto& [name, fmt] : kv::k_format_names) {
        (void)name;
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 512;
        cfg.mapped_pages = 512;
        cfg.grow_step_pages = 64;
        cfg.checkpoint_slots = 2;
        cfg.branch_mode = models::BranchMode::checkpointed;
        cfg.kv_format = fmt;
        KvPool pool(cfg);

        const int initial_free = pool.stats().free_pages;
        SEPPIA_TEST_EQ(initial_free, 512);

        const auto short_p = make_tokens(64, 100);
        const int32_t s_short = pool.admit_slot(1, {}, 4, 0);
        SEPPIA_TEST_CHECK(s_short >= 0);
        (void)pool.seal_pages(s_short, short_p);
        const auto ck_short = pool.attach_checkpoint(s_short, short_p, {}, true);
        SEPPIA_TEST_CHECK(ck_short.checkpoint_slot >= 0);
        SEPPIA_TEST_CHECK(ck_short.is_newly_attached);
        if (kv::is_sealed(fmt)) {
            SEPPIA_TEST_EQ(ck_short.tail_src_pages.size(), std::size_t{4});
            SEPPIA_TEST_EQ(ck_short.tail_dst_pages.size(), std::size_t{4});
        } else {
            SEPPIA_TEST_CHECK(ck_short.tail_dst_pages.empty());
        }
        pool.release_slot(s_short);
        pool.verify_invariants();

        auto q_short = short_p;
        q_short.push_back(999);
        const KvMatchResult m_short = pool.match_prefix(q_short);
        SEPPIA_TEST_EQ(m_short.reused_tokens, 64);
        SEPPIA_TEST_EQ(m_short.checkpoint_slot, ck_short.checkpoint_slot);
        SEPPIA_TEST_EQ(m_short.page_ids.size() + m_short.checkpoint_tail_pages.size(),
                       std::size_t{4});

        const auto long_p = make_tokens(1024, 2000);
        const int32_t s_long = pool.admit_slot(2, {}, 64, 0);
        SEPPIA_TEST_CHECK(s_long >= 0);
        (void)pool.seal_pages(s_long, long_p);
        const auto ck_long = pool.attach_checkpoint(s_long, long_p, {}, false);
        SEPPIA_TEST_CHECK(ck_long.checkpoint_slot >= 0);
        SEPPIA_TEST_CHECK(ck_long.checkpoint_slot != ck_short.checkpoint_slot);
        SEPPIA_TEST_EQ(pool.stats().checkpoint_slots_used, 2);
        if (kv::is_sealed(fmt)) {
            SEPPIA_TEST_EQ(ck_long.tail_dst_pages.size(), std::size_t{15});
        }
        pool.release_slot(s_long);
        pool.verify_invariants();

        auto q_long = long_p;
        q_long.push_back(777);
        const KvMatchResult m_long = pool.match_prefix(q_long);
        SEPPIA_TEST_EQ(m_long.reused_tokens, 1024);
        SEPPIA_TEST_EQ(m_long.checkpoint_slot, ck_long.checkpoint_slot);
        SEPPIA_TEST_EQ(m_long.page_ids.size() + m_long.checkpoint_tail_pages.size(),
                       std::size_t{64});

        const int32_t c1 = pool.admit_slot(3, m_long, 2, 0);
        const int32_t c2 = pool.admit_slot(4, m_long, 2, 0);
        SEPPIA_TEST_CHECK(c1 >= 0 && c2 >= 0 && c1 != c2);
        const auto p_c1 = pool.slot_pages(c1);
        const auto p_c2 = pool.slot_pages(c2);
        SEPPIA_TEST_EQ(p_c1.size(), std::size_t{66});
        SEPPIA_TEST_EQ(p_c2.size(), std::size_t{66});
        for (std::size_t i = 0; i < m_long.page_ids.size(); ++i) {
            SEPPIA_TEST_EQ(p_c1[i], p_c2[i]);
        }
        if (kv::is_sealed(fmt)) {
            for (std::size_t i = m_long.page_ids.size(); i < 64; ++i) {
                SEPPIA_TEST_CHECK(p_c1[i] != p_c2[i]);
                SEPPIA_TEST_EQ(pool.page_refcount(p_c1[i]), 1);
                SEPPIA_TEST_EQ(pool.page_refcount(p_c2[i]), 1);
            }
        }
        pool.release_slot(c1);
        pool.release_slot(c2);
        pool.verify_invariants();

        const auto third_p = make_tokens(512, 9000);
        const int32_t s3 = pool.admit_slot(5, {}, 32, 0);
        SEPPIA_TEST_CHECK(s3 >= 0);
        (void)pool.seal_pages(s3, third_p);
        const auto ck_third = pool.attach_checkpoint(s3, third_p, {}, false);
        SEPPIA_TEST_EQ(ck_third.checkpoint_slot, ck_short.checkpoint_slot);
        SEPPIA_TEST_CHECK(ck_third.evicted.has_value());
        SEPPIA_TEST_EQ(ck_third.evicted->matched_tokens, 64);
        SEPPIA_TEST_EQ(ck_third.evicted->page_ids.size(), std::size_t{4});
        pool.release_slot(s3);
        pool.verify_invariants();

        (void)pool.evict_cached_above(0);
        const KvPoolStats cleared = pool.stats();
        SEPPIA_TEST_EQ(cleared.free_pages, initial_free);
        SEPPIA_TEST_EQ(cleared.active_pages, 0);
        SEPPIA_TEST_EQ(cleared.cached_unpinned_pages, 0);
        SEPPIA_TEST_EQ(cleared.checkpoint_slots_used, 0);
        pool.verify_invariants();
    }
}

void test_checkpoint_ancestry_ladder_and_evict_queue_skip() {
    for (const kv::Format fmt : {kv::Format::fp8, kv::Format::seal4}) {
        {
            KvPoolConfig cfg{};
            cfg.page_tokens = 16;
            cfg.min_prefix_align_tokens = 16;
            cfg.max_slots = 4;
            cfg.reserved_max_pages = 512;
            cfg.mapped_pages = 512;
            cfg.grow_step_pages = 64;
            cfg.checkpoint_slots = 2;
            cfg.branch_mode = models::BranchMode::checkpointed;
            cfg.kv_format = fmt;
            KvPool pool(cfg);

            const auto other = make_tokens(512, 8000);
            insert_prompt(pool, 1, other, {}, 0, true, false);

            const auto long_prompt = make_tokens(2048, 100);
            const int32_t slot = pool.admit_slot(2, {}, 128, 0);
            SEPPIA_TEST_CHECK(slot >= 0);
            (void)pool.seal_pages(slot, long_prompt);
            const auto ck_anc = pool.attach_checkpoint(
                slot, std::span<const int32_t>(long_prompt.data(), 1024), {}, true);
            SEPPIA_TEST_CHECK(ck_anc.checkpoint_slot >= 0);
            SEPPIA_TEST_CHECK(!ck_anc.evicted.has_value());

            const auto ck_desc = pool.attach_checkpoint(slot, long_prompt, {}, true);
            SEPPIA_TEST_CHECK(ck_desc.checkpoint_slot >= 0);
            SEPPIA_TEST_CHECK(ck_desc.evicted.has_value());
            SEPPIA_TEST_EQ(ck_desc.evicted->matched_tokens, 512);
            SEPPIA_TEST_CHECK(ck_desc.checkpoint_slot != ck_anc.checkpoint_slot);
            pool.release_slot(slot);

            std::vector<int32_t> trimmed(long_prompt.begin(), long_prompt.begin() + 1500);
            const KvMatchResult hit = pool.match_prefix(trimmed);
            SEPPIA_TEST_EQ(hit.reused_tokens, 1024);
            SEPPIA_TEST_EQ(hit.checkpoint_slot, ck_anc.checkpoint_slot);
            pool.verify_invariants();
        }

        {
            KvPoolConfig cfg{};
            cfg.page_tokens = 16;
            cfg.min_prefix_align_tokens = 16;
            cfg.max_slots = 4;
            cfg.reserved_max_pages = 512;
            cfg.mapped_pages = 512;
            cfg.grow_step_pages = 64;
            cfg.checkpoint_slots = 3;
            cfg.branch_mode = models::BranchMode::checkpointed;
            cfg.kv_format = fmt;
            KvPool pool(cfg);

            const auto distinct_a = make_tokens(512, 1000);
            insert_prompt(pool, 1, distinct_a, {}, 0, true, false);

            const auto near_b = make_tokens(528, 5000);
            const int32_t sb = pool.admit_slot(2, {}, 33, 0);
            SEPPIA_TEST_CHECK(sb >= 0);
            (void)pool.seal_pages(sb, near_b);
            const auto ck_b1 =
                pool.attach_checkpoint(sb, std::span<const int32_t>(near_b.data(), 512), {}, false);
            const auto ck_b2 = pool.attach_checkpoint(sb, near_b, {}, false);
            SEPPIA_TEST_CHECK(ck_b1.checkpoint_slot >= 0 && ck_b2.checkpoint_slot >= 0);
            pool.release_slot(sb);

            const auto distinct_c = make_tokens(512, 9000);
            const int32_t sc = pool.admit_slot(3, {}, 32, 0);
            SEPPIA_TEST_CHECK(sc >= 0);
            (void)pool.seal_pages(sc, distinct_c);
            const auto ck_c = pool.attach_checkpoint(sc, distinct_c, {}, false);
            SEPPIA_TEST_CHECK(ck_c.evicted.has_value());
            SEPPIA_TEST_EQ(ck_c.evicted->checkpoint_slot, ck_b1.checkpoint_slot);
            pool.release_slot(sc);

            auto q_a = distinct_a;
            q_a.push_back(77);
            SEPPIA_TEST_EQ(pool.match_prefix(q_a).reused_tokens, 512);
            pool.verify_invariants();
        }

        {
            KvPoolConfig cfg{};
            cfg.page_tokens = 16;
            cfg.min_prefix_align_tokens = 16;
            cfg.max_slots = 4;
            cfg.reserved_max_pages = 512;
            cfg.mapped_pages = 512;
            cfg.grow_step_pages = 64;
            cfg.checkpoint_slots = 3;
            cfg.branch_mode = models::BranchMode::checkpointed;
            cfg.kv_format = fmt;
            KvPool pool(cfg);

            const auto ladder = make_tokens(3072, 200);
            const int32_t slot = pool.admit_slot(1, {}, 192, 0);
            SEPPIA_TEST_CHECK(slot >= 0);
            (void)pool.seal_pages(slot, ladder);
            for (int pos : {512, 1024, 1536, 2048, 2560, 3072}) {
                const auto ck = pool.attach_checkpoint(
                    slot, std::span<const int32_t>(ladder.data(), static_cast<std::size_t>(pos)),
                    {}, pos < 3072);
                SEPPIA_TEST_CHECK(ck.checkpoint_slot >= 0);
            }
            pool.release_slot(slot);

            std::vector<int32_t> mid_query(ladder.begin(), ladder.begin() + 1800);
            const KvMatchResult mid_hit = pool.match_prefix(mid_query);
            SEPPIA_TEST_CHECK(mid_hit.reused_tokens >= 512);
            SEPPIA_TEST_CHECK(mid_hit.checkpoint_slot >= 0);
            pool.verify_invariants();
        }
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 10;
        cfg.mapped_pages = 10;
        cfg.grow_step_pages = 4;
        cfg.checkpoint_slots = 2;
        cfg.branch_mode = models::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::fp8;
        KvPool pool(cfg);

        const auto ckpt_prompt = make_tokens(64, 100);
        insert_prompt(pool, 1, ckpt_prompt, {}, 0, true, false);
        const auto plain_prompt = make_tokens(64, 5000);
        insert_prompt(pool, 2, plain_prompt, {}, 0, false, false);
        SEPPIA_TEST_EQ(pool.stats().free_pages, 2);

        const int32_t s3 = pool.admit_slot(3, {}, 6, 0);
        SEPPIA_TEST_CHECK(s3 >= 0);
        auto q_ckpt = ckpt_prompt;
        q_ckpt.push_back(999);
        const KvMatchResult preserved = pool.match_prefix(q_ckpt);
        SEPPIA_TEST_EQ(preserved.reused_tokens, 64);
        SEPPIA_TEST_CHECK(preserved.checkpoint_slot >= 0);
        pool.release_slot(s3);

        const int32_t s4 = pool.admit_slot(4, {}, 10, 0);
        SEPPIA_TEST_CHECK(s4 >= 0);
        SEPPIA_TEST_EQ(pool.stats().checkpoint_slots_used, 0);
        pool.release_slot(s4);
        pool.verify_invariants();
    }

    {
        KvPoolConfig cfg{};
        cfg.page_tokens = 16;
        cfg.min_prefix_align_tokens = 16;
        cfg.max_slots = 4;
        cfg.reserved_max_pages = 512;
        cfg.mapped_pages = 512;
        cfg.grow_step_pages = 64;
        cfg.checkpoint_slots = 3;
        cfg.branch_mode = models::BranchMode::checkpointed;
        cfg.kv_format = kv::Format::seal4;
        KvPool pool(cfg);

        const auto distinct_a = make_tokens(512, 1000);
        insert_prompt(pool, 1, distinct_a, {}, 0, true, false);

        auto branch_b1 = make_tokens(512, 5000);
        auto branch_b2 = branch_b1;
        for (int i = 0; i < 16; ++i) {
            branch_b1[static_cast<std::size_t>(496 + i)] = 6000 + i;
            branch_b2[static_cast<std::size_t>(496 + i)] = 7000 + i;
        }
        branch_b2.resize(528, 7100);
        const std::vector<tier::ImageDigest> b1_imgs = {
            tier::ImageDigest{496, 16, {1, 2, 3, 4}},
        };

        const int32_t s1 = pool.admit_slot(2, {}, 32, 0);
        SEPPIA_TEST_CHECK(s1 >= 0);
        (void)pool.seal_pages(s1, branch_b1, b1_imgs);
        const auto ck_b1 = pool.attach_checkpoint(s1, branch_b1, b1_imgs, false);
        pool.release_slot(s1);

        const int32_t s2 = pool.admit_slot(3, {}, 33, 0);
        SEPPIA_TEST_CHECK(s2 >= 0);
        (void)pool.seal_pages(s2, branch_b2);
        const auto ck_b2 = pool.attach_checkpoint(s2, branch_b2, {}, false);
        SEPPIA_TEST_CHECK(ck_b1.checkpoint_slot >= 0 && ck_b2.checkpoint_slot >= 0);
        pool.release_slot(s2);

        const auto distinct_c = make_tokens(512, 9000);
        const int32_t s3 = pool.admit_slot(4, {}, 32, 0);
        SEPPIA_TEST_CHECK(s3 >= 0);
        (void)pool.seal_pages(s3, distinct_c);
        const auto ck_c = pool.attach_checkpoint(s3, distinct_c, {}, false);
        SEPPIA_TEST_CHECK(ck_c.evicted.has_value());
        SEPPIA_TEST_EQ(ck_c.evicted->checkpoint_slot, ck_b1.checkpoint_slot);
        pool.release_slot(s3);
        pool.verify_invariants();
    }
}

}  // namespace

int main() {
    return seppia::test::run("models_kv_pool", [] {
        test_sha256_nist_vectors();
        test_batch_contracts_and_defaults();
        test_forced_splitmix64_inverse_collision();
        test_two_image_identical_placeholder_isolation();
        test_tenant_isolation_modes();
        test_leave_one_token_and_checkpointed_branch_mode();
        test_32k_radix_lookup_latency();
        test_64_active_slots_and_preferred_slot();
        test_min_heap_lowest_page_allocation_and_tail_trim();
        test_50k_op_fuzz_cow_lifo_preempt_and_monotonic_shrink();
        test_concurrent_readers_and_writers_tsan();
        test_cold_tier_radix_index_and_recent_branches();
        test_tier_index_longest_prefix_isolation_and_tsan_hammer();
        test_checkpoint_lifecycle_all_kv_formats();
        test_checkpoint_ancestry_ladder_and_evict_queue_skip();
    });
}
