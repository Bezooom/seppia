#include "core/memory.h"
#include "seppia/vram.h"
#include "tier/budget.h"
#include "tier/disk.h"
#include "tier/slab.h"
#include "test_support.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

seppia::tier::Entry make_entry(std::initializer_list<int32_t> toks) {
    return seppia::tier::Entry{std::vector<int32_t>(toks), {}};
}

void test_auto_host_budget_and_retry() {
    using namespace seppia::tier::detail;

    constexpr std::size_t k_page_bytes = 4096;
    constexpr std::size_t k_win_total_bytes = std::size_t{8340749} * k_page_bytes;
    constexpr std::size_t k_win_half_bytes = k_win_total_bytes / 2;
    constexpr std::size_t k_pinned_bytes = std::size_t{2898176} * k_page_bytes;
    constexpr std::size_t k_one_full_bytes = std::size_t{2850} << 20;

    const seppia::HostMemInfo win_mem{
        k_win_total_bytes,
        std::size_t{20} << 30,
        std::size_t{20} << 30,
        0,
    };
    const std::size_t pin_cap_bytes = seppia::vram::probe_host_budget(
        win_mem, k_pinned_bytes, k_win_half_bytes, std::size_t{2} << 30, false, true, false);
    const std::size_t auto_budget_bytes =
        align_down_pages(std::min(pin_cap_bytes, std::max(k_one_full_bytes * 2,
                                                          std::min(k_win_total_bytes / 4,
                                                                   std::size_t{32} << 30))),
                         k_page_bytes);
    SEPPIA_TEST_EQ(auto_budget_bytes % k_page_bytes, std::size_t{0});
    SEPPIA_TEST_CHECK(auto_budget_bytes < k_win_half_bytes - k_pinned_bytes);
    SEPPIA_TEST_CHECK(seppia::cuda::detail::fits_pin_quota(auto_budget_bytes, k_pinned_bytes,
                                                           k_win_half_bytes, k_page_bytes));

    {
        constexpr std::size_t k_wddm_cap_bytes = std::size_t{4456} << 20;
        std::vector<std::size_t> tried_bytes;
        std::size_t chosen_bytes = 0;
        std::string last_err;
        auto chosen = retry_auto_host(
            auto_budget_bytes, k_one_full_bytes, k_page_bytes,
            [&](std::size_t budget_bytes) -> std::optional<std::size_t> {
                tried_bytes.push_back(budget_bytes);
                if (budget_bytes > k_wddm_cap_bytes) {
                    throw std::runtime_error("cudaHostRegister failed: cudaErrorMemoryAllocation");
                }
                return budget_bytes;
            },
            &chosen_bytes, &last_err);
        SEPPIA_TEST_CHECK(chosen.has_value());
        SEPPIA_TEST_EQ(tried_bytes.size(), std::size_t{2});
        SEPPIA_TEST_EQ(tried_bytes[0], auto_budget_bytes);
        SEPPIA_TEST_EQ(chosen_bytes, *chosen);
        SEPPIA_TEST_CHECK(chosen_bytes >= k_one_full_bytes);
        SEPPIA_TEST_CHECK(chosen_bytes <= k_wddm_cap_bytes);
        SEPPIA_TEST_EQ(chosen_bytes % k_page_bytes, std::size_t{0});
        SEPPIA_TEST_CHECK(last_err.find("cudaErrorMemoryAllocation") != std::string::npos);
    }

    {
        constexpr std::size_t k_initial_bytes = std::size_t{4000} << 20;
        constexpr std::size_t k_tight_cap_bytes = k_one_full_bytes + k_page_bytes;
        std::vector<std::size_t> tried_bytes;
        std::size_t chosen_bytes = 0;
        auto chosen = retry_auto_host(
            k_initial_bytes, k_one_full_bytes, k_page_bytes,
            [&](std::size_t budget_bytes) -> std::optional<std::size_t> {
                tried_bytes.push_back(budget_bytes);
                if (budget_bytes > k_tight_cap_bytes) {
                    throw std::runtime_error("cap exceeded");
                }
                return budget_bytes;
            },
            &chosen_bytes);
        SEPPIA_TEST_CHECK(chosen.has_value());
        SEPPIA_TEST_EQ(chosen_bytes, k_one_full_bytes);
        SEPPIA_TEST_CHECK(tried_bytes.size() >= std::size_t{2});
    }

    {
        std::vector<std::size_t> tried_bytes;
        std::size_t chosen_bytes = 123;
        std::string last_err;
        auto chosen = retry_auto_host(
            auto_budget_bytes, k_one_full_bytes, k_page_bytes,
            [&](std::size_t budget_bytes) -> std::optional<std::size_t> {
                tried_bytes.push_back(budget_bytes);
                throw std::runtime_error("below one snapshot");
            },
            &chosen_bytes, &last_err);
        SEPPIA_TEST_CHECK(!chosen.has_value());
        SEPPIA_TEST_EQ(chosen_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(tried_bytes.back(), k_one_full_bytes);
        SEPPIA_TEST_EQ(last_err, std::string("below one snapshot"));
    }

    {
        constexpr std::size_t k_small_initial_bytes = std::size_t{1024} << 20;
        std::vector<std::size_t> tried_bytes;
        auto chosen = retry_auto_host(
            k_small_initial_bytes, k_one_full_bytes, k_page_bytes,
            [&](std::size_t budget_bytes) -> std::optional<std::size_t> {
                tried_bytes.push_back(budget_bytes);
                throw std::runtime_error("small initial failed");
            });
        SEPPIA_TEST_CHECK(!chosen.has_value());
        SEPPIA_TEST_EQ(tried_bytes.size(), std::size_t{1});
        SEPPIA_TEST_EQ(tried_bytes[0], k_small_initial_bytes);
    }

    SEPPIA_TEST_EQ(step_auto_host_bytes(k_page_bytes, 0, k_page_bytes), std::size_t{0});
}

}  // namespace

int main() {
    return seppia::test::run("tier_host", [] {
    using namespace seppia::tier;

    Slab slab(1024, 256);

    const auto a = slab.alloc(make_entry({1, 2, 3}), 200);
    SEPPIA_TEST_CHECK(a.has_value());
    SEPPIA_TEST_CHECK(a->offset_bytes == 0);
    SEPPIA_TEST_CHECK(a->aligned_bytes == 256);

    const auto b = slab.alloc(make_entry({10, 20, 30}), 256);
    SEPPIA_TEST_CHECK(b.has_value());
    SEPPIA_TEST_CHECK(b->offset_bytes == 256);

    const auto c = slab.alloc(make_entry({100, 200, 300}), 256);
    SEPPIA_TEST_CHECK(c.has_value());
    SEPPIA_TEST_CHECK(c->offset_bytes == 512);
    SEPPIA_TEST_CHECK(slab.usage().slots_used == 3);
    SEPPIA_TEST_CHECK(slab.usage().used_bytes == 768);

    const auto freed_b = slab.free(b->id);
    SEPPIA_TEST_CHECK(freed_b.has_value());
    SEPPIA_TEST_CHECK(freed_b->id == b->id);

    const auto d = slab.alloc(make_entry({40, 50, 60}), 200);
    SEPPIA_TEST_CHECK(d.has_value());
    SEPPIA_TEST_CHECK(d->offset_bytes == 256);

    {
        const std::vector<int32_t> exact_prompt = {1, 2, 3};
        const auto em = slab.find_prefix(exact_prompt, 2);
        SEPPIA_TEST_CHECK(em.has_value());
        SEPPIA_TEST_CHECK(em->id == a->id);
        SEPPIA_TEST_CHECK(em->matched_tokens == 3);

        const std::vector<int32_t> ext_prompt = {1, 2, 3, 4};
        const auto m = slab.find_prefix(ext_prompt, 2);
        SEPPIA_TEST_CHECK(m.has_value());
        SEPPIA_TEST_CHECK(m->id == a->id);
        SEPPIA_TEST_CHECK(m->matched_tokens == 3);

        SEPPIA_TEST_CHECK(!slab.find_prefix(ext_prompt, 4).has_value());
    }

    {
        std::vector<SlabEvicted> evicted;
        const auto a_ext = slab.alloc(make_entry({1, 2, 3, 4, 5}), 256, &evicted);
        SEPPIA_TEST_CHECK(a_ext.has_value());
        SEPPIA_TEST_CHECK(evicted.size() == 1);
        SEPPIA_TEST_CHECK(evicted[0].id == a->id);
        SEPPIA_TEST_CHECK(evicted[0].superseded);
        SEPPIA_TEST_CHECK(slab.meta(a->id) == nullptr);
        SEPPIA_TEST_CHECK(a_ext->offset_bytes == 0);
    }

    {
        const auto m_c = slab.meta(c->id);
        SEPPIA_TEST_CHECK(m_c != nullptr);
        slab.touch(c->id);

        std::vector<SlabEvicted> evicted;
        const auto big = slab.alloc(make_entry({7, 8, 9}), 512, &evicted);
        SEPPIA_TEST_CHECK(big.has_value());
        SEPPIA_TEST_CHECK(!evicted.empty());
        SEPPIA_TEST_CHECK(evicted[0].id == d->id);
        SEPPIA_TEST_CHECK(!evicted[0].superseded);
        SEPPIA_TEST_CHECK(slab.meta(c->id) != nullptr);
    }

    {
        const Usage before = slab.usage();
        Entry oversize{{9, 8, 7, 6}, {42, 43}};
        SEPPIA_TEST_CHECK(!slab.alloc(oversize, 2048).has_value());
        SEPPIA_TEST_EQ(oversize.tokens.size(), std::size_t{4});
        SEPPIA_TEST_EQ(oversize.tokens[0], 9);
        SEPPIA_TEST_EQ(oversize.drafter_context.size(), std::size_t{2});
        SEPPIA_TEST_EQ(oversize.drafter_context[0], 42);
        SEPPIA_TEST_CHECK(slab.usage().slots_used == before.slots_used);
        SEPPIA_TEST_CHECK(slab.usage().used_bytes == before.used_bytes);

        seppia::test::TempDir spill_tmp("seppia_test_tier_spill");
        {
            Fingerprint fp{};
            fp.model_hash = 0x1234u;
            fp.policy_hash = 0x5678u;
            auto disk = disk::open(spill_tmp.path(), 64 * 1024, fp);
            std::vector<std::byte> payload(2048, std::byte{0x5A});
            const auto disk_id = disk->park_bytes(std::move(oversize), payload);
            SEPPIA_TEST_CHECK(disk_id.has_value());
            const auto meta = disk->meta(*disk_id);
            SEPPIA_TEST_CHECK(meta != nullptr);
            SEPPIA_TEST_EQ(meta->entry.tokens.size(), std::size_t{4});
            SEPPIA_TEST_EQ(meta->entry.tokens[3], 6);
            SEPPIA_TEST_EQ(meta->entry.drafter_context.size(), std::size_t{2});
            SEPPIA_TEST_EQ(meta->entry.drafter_context[1], 43);
            std::vector<std::byte> restored(payload.size());
            SEPPIA_TEST_CHECK(disk->restore_bytes(*disk_id, restored));
            SEPPIA_TEST_CHECK(restored == payload);
        }
    }

    {
        Slab prot_slab(1024, 256);
        const auto s1 = prot_slab.alloc(make_entry({1, 2}), 256);
        const auto s2 = prot_slab.alloc(make_entry({3, 4}), 256);
        const auto s3 = prot_slab.alloc(make_entry({5, 6}), 256);
        SEPPIA_TEST_CHECK(s1.has_value() && s2.has_value() && s3.has_value());

        std::vector<SlabEvicted> ev;
        const auto s4 = prot_slab.alloc(make_entry({7, 8}), 512, &ev, s1->id);
        SEPPIA_TEST_CHECK(s4.has_value());
        SEPPIA_TEST_CHECK(prot_slab.meta(s1->id) != nullptr);
        SEPPIA_TEST_CHECK(prot_slab.meta(s2->id) == nullptr);

        ev.clear();
        const auto sup = prot_slab.alloc(make_entry({1, 2, 3, 4}), 256, &ev, s1->id);
        SEPPIA_TEST_CHECK(sup.has_value());
        SEPPIA_TEST_CHECK(prot_slab.meta(s1->id) != nullptr);

        Slab frag_slab(1024, 256);
        const auto f1 = frag_slab.alloc(make_entry({10, 11}), 256);
        const auto f2 = frag_slab.alloc(make_entry({20, 21}), 256);
        const auto f3 = frag_slab.alloc(make_entry({30, 31}), 256);
        SEPPIA_TEST_CHECK(f1.has_value() && f2.has_value() && f3.has_value());
        ev.clear();
        const auto too_wide = frag_slab.alloc(make_entry({40, 41}), 768, &ev, f2->id);
        SEPPIA_TEST_CHECK(!too_wide.has_value());
        SEPPIA_TEST_CHECK(ev.empty());
        SEPPIA_TEST_CHECK(frag_slab.meta(f1->id) != nullptr);
        SEPPIA_TEST_CHECK(frag_slab.meta(f2->id) != nullptr);
        SEPPIA_TEST_CHECK(frag_slab.meta(f3->id) != nullptr);
    }

    const auto all_cleared = slab.clear();
    SEPPIA_TEST_CHECK(!all_cleared.empty());
    SEPPIA_TEST_CHECK(slab.usage().slots_used == 0);
    SEPPIA_TEST_CHECK(slab.usage().used_bytes == 0);

    {
        Slab tenant_slab(1024, 256);
        Entry t1 = make_entry({10, 20, 30, 40});
        t1.tenant_ns = 111;
        Entry t2 = make_entry({10, 20, 30, 40});
        t2.tenant_ns = 222;
        const auto a1 = tenant_slab.alloc(t1, 256);
        const auto a2 = tenant_slab.alloc(t2, 256);
        SEPPIA_TEST_CHECK(a1.has_value() && a2.has_value());
        const std::vector<int32_t> q{10, 20, 30, 40, 50};
        const auto m1 = tenant_slab.find_prefix(q, 2, 111);
        const auto m2 = tenant_slab.find_prefix(q, 2, 222);
        const auto m0 = tenant_slab.find_prefix(q, 2, 0);
        SEPPIA_TEST_CHECK(m1.has_value() && m1->id == a1->id);
        SEPPIA_TEST_CHECK(m2.has_value() && m2->id == a2->id);
        SEPPIA_TEST_CHECK(!m0.has_value());
    }

    test_auto_host_budget_and_retry();

    {
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("l1_vram"), seppia::tier::TierMask::l1_vram);
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("l2_ram"), seppia::tier::TierMask::l2_ram);
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("l3_disk"), seppia::tier::TierMask::l3_disk);
        SEPPIA_TEST_EQ(seppia::tier::parse_tier_mask("all"), seppia::tier::TierMask::all);
        SEPPIA_TEST_CHECK(!seppia::tier::parse_tier_mask("bogus").has_value());

        const auto tmp = std::filesystem::temp_directory_path() / "seppia_tier_mask_test";
        std::filesystem::remove_all(tmp);
        auto disk = seppia::tier::disk::open(tmp, std::size_t{4} << 20, seppia::tier::Fingerprint{});
        const std::vector<std::byte> payload(4096, std::byte{0x42});
        const auto id = disk->park_bytes(make_entry({1, 2, 3, 4}), payload, 0);
        SEPPIA_TEST_CHECK(id.has_value());
        disk->clear(seppia::tier::TierMask::l2_ram);
        SEPPIA_TEST_CHECK(disk->stats().disk.has_value());
        SEPPIA_TEST_EQ(disk->stats().disk->slots_used, 1);
        disk->clear(seppia::tier::TierMask::l3_disk);
        SEPPIA_TEST_EQ(disk->stats().disk->slots_used, 0);
        std::filesystem::remove_all(tmp);
    }

    });
}
