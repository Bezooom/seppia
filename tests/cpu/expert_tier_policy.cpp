#include "core/os.h"
#include "models/common/expert_tier_policy.h"
#include "test_support.h"

#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models;

class StartGate {
  public:
    explicit StartGate(int target) : target_(target) {}

    void arrive_and_wait() {
        std::unique_lock lk(mu_);
        if (++arrived_ >= target_) {
            cv_.notify_all();
            return;
        }
        cv_.wait(lk, [&] { return arrived_ >= target_; });
    }

  private:
    const int target_;
    int arrived_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
};

uint32_t crc32_ieee(const std::byte* data, std::size_t n) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < n; ++i) {
        crc ^= static_cast<uint32_t>(std::to_integer<uint8_t>(data[i]));
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = (crc & 1u) != 0u ? 0xEDB88320u : 0u;
            crc = (crc >> 1) ^ mask;
        }
    }
    return ~crc;
}

void write_bytes_file(const std::filesystem::path& p, std::span<const std::byte> bytes) {
    std::FILE* fp = os::open_file_write(p);
    SEPPIA_TEST_CHECK(fp != nullptr);
    if (!bytes.empty()) {
        SEPPIA_TEST_EQ(std::fwrite(bytes.data(), 1, bytes.size(), fp), bytes.size());
    }
    SEPPIA_TEST_EQ(std::fclose(fp), 0);
}

void test_ema_bus_and_size_class_floor() {
    const std::array<int, 2> counts{8, 8};
    ExpertTierPolicy policy(counts, 0xABCD1234ULL);

    const std::array<int32_t, 2> hot{3, 5};
    for (int i = 0; i < 64; ++i) {
        policy.record_hits(0, hot, 4);
    }
    SEPPIA_TEST_EQ(policy.total_tokens(), uint64_t{256});
    SEPPIA_TEST_CHECK(policy.combined_score(0, 3) > policy.combined_score(0, 0));
    SEPPIA_TEST_CHECK(policy.combined_score(0, 5) > policy.combined_score(0, 1));

    const std::array<uint8_t, 8> res{1, 1, 1, 0, 0, 0, 0, 0};
    const auto swaps = policy.select_swaps(0, res, 2, 4);
    SEPPIA_TEST_EQ(swaps.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(swaps[0].promote_expert == 3 || swaps[0].promote_expert == 5);
    SEPPIA_TEST_CHECK(swaps[0].score_delta > 0.0f);

    const std::vector<ExpertSwapCandidate> unsorted = {
        {0, 1, 0, 2, 0.5f},
        {1, 2, 0, 8, 0.2f},
        {2, 3, 0, 8, 0.9f},
        {3, 4, 0, 4, 1.5f},
    };
    const auto ordered = bus_by_rows(unsorted);
    SEPPIA_TEST_EQ(ordered.size(), std::size_t{4});
    SEPPIA_TEST_EQ(ordered[0].layer, 2);
    SEPPIA_TEST_EQ(ordered[1].layer, 1);
    SEPPIA_TEST_EQ(ordered[2].layer, 3);
    SEPPIA_TEST_EQ(ordered[3].layer, 0);

    const std::array<SizeClassFloorInput, 6> classes = {
        SizeClassFloorInput{0, 0, 8u << 20, 4},
        SizeClassFloorInput{1, 0, 8u << 20, 4},
        SizeClassFloorInput{2, 1, 16u << 20, 4},
        SizeClassFloorInput{3, 1, 16u << 20, 4},
        SizeClassFloorInput{4, 2, 32u << 20, 4},
        SizeClassFloorInput{5, 2, 32u << 20, 4},
    };
    const auto slots_full = compute_size_class_floor(classes, 128u << 20);
    SEPPIA_TEST_EQ(slots_full.size(), std::size_t{6});
    for (int s : slots_full) SEPPIA_TEST_EQ(s, 1);

    const auto slots_tight = compute_size_class_floor(classes, 60u << 20);
    SEPPIA_TEST_EQ(slots_tight[0], 1);
    SEPPIA_TEST_EQ(slots_tight[1], 1);
    SEPPIA_TEST_EQ(slots_tight[2], 1);
    SEPPIA_TEST_EQ(slots_tight[3], 1);
    SEPPIA_TEST_EQ(slots_tight[4], 0);
    SEPPIA_TEST_EQ(slots_tight[5], 0);
}

void test_swap_state_machine_and_vmm_serialization() {
    const std::array<int, 2> counts{8, 8};
    ExpertTierPolicy policy(counts, 0x1111ULL);
    SEPPIA_TEST_CHECK(policy.swap_state() == SwapState::idle);
    SEPPIA_TEST_CHECK(policy.try_begin_swap());
    SEPPIA_TEST_CHECK(!policy.try_begin_swap());
    SEPPIA_TEST_CHECK(policy.advance_swap(SwapState::usage_in_flight, SwapState::demote_copy));
    SEPPIA_TEST_CHECK(!policy.advance_swap(SwapState::usage_in_flight, SwapState::promote_copy));
    SEPPIA_TEST_CHECK(policy.advance_swap(SwapState::demote_copy, SwapState::promote_copy));
    policy.unwind_swap();
    SEPPIA_TEST_CHECK(policy.swap_state() == SwapState::idle);

    SEPPIA_TEST_CHECK(policy.try_begin_swap());
    SEPPIA_TEST_CHECK(policy.begin_vmm_reclaim());
    SEPPIA_TEST_CHECK(!policy.begin_vmm_reclaim());
    SEPPIA_TEST_CHECK(policy.swap_state() == SwapState::idle);
    SEPPIA_TEST_CHECK(policy.is_vmm_reclaim_active());
    SEPPIA_TEST_CHECK(!policy.try_begin_swap());
    policy.end_vmm_reclaim();
    SEPPIA_TEST_CHECK(!policy.is_vmm_reclaim_active());
    SEPPIA_TEST_CHECK(policy.try_begin_swap());
    SEPPIA_TEST_CHECK(policy.advance_swap(SwapState::usage_in_flight, SwapState::demote_copy));
    SEPPIA_TEST_CHECK(policy.advance_swap(SwapState::demote_copy, SwapState::promote_copy));
    SEPPIA_TEST_CHECK(policy.advance_swap(SwapState::promote_copy, SwapState::finalize));
    SEPPIA_TEST_CHECK(policy.advance_swap(SwapState::finalize, SwapState::idle));
}

void test_usage_profile_roundtrip_and_unhappy_paths() {
    test::TempDir tmp("seppia_eup");
    const std::filesystem::path p = tmp.child("usage.eup");
    const std::array<int, 2> counts{4, 4};

    ExpertTierPolicy policy(counts, 0xCAFEBABE12345678ULL);
    const std::array<int32_t, 2> ids{1, 2};
    policy.record_hits(0, ids, 100);
    SEPPIA_TEST_CHECK(!save_usage_profile(p, policy.snapshot_profile()));
    SEPPIA_TEST_CHECK(!std::filesystem::exists(p));

    policy.record_hits(0, ids, 200);
    const ExpertUsageProfile snap = policy.snapshot_profile();
    SEPPIA_TEST_CHECK(save_usage_profile(p, snap));
    const ExpertUsageProfile loaded = load_usage_profile(p, 0xCAFEBABE12345678ULL, counts);
    SEPPIA_TEST_EQ(loaded.model_hash, snap.model_hash);
    SEPPIA_TEST_EQ(loaded.total_tokens, snap.total_tokens);
    SEPPIA_TEST_EQ(loaded.scores.size(), std::size_t{2});
    for (std::size_t l = 0; l < 2; ++l) {
        for (std::size_t e = 0; e < 4; ++e) {
            SEPPIA_TEST_NEAR(loaded.scores[l][e], snap.scores[l][e], 1e-6f);
        }
    }

    ExpertTierPolicy applied(counts, 0xCAFEBABE12345678ULL);
    applied.apply_profile(loaded);
    SEPPIA_TEST_NEAR(applied.combined_score(0, 1), policy.combined_score(0, 1), 1e-5f);

    const std::vector<std::byte> raw = os::read_file(p);
    SEPPIA_TEST_CHECK(raw.size() > 32);

    {
        auto bad_magic = raw;
        bad_magic[0] = std::byte{'X'};
        const auto bp = tmp.child("bad_magic.eup");
        write_bytes_file(bp, bad_magic);
        SEPPIA_TEST_THROWS((void)load_usage_profile(bp, 0xCAFEBABE12345678ULL, counts),
                           std::runtime_error);
    }
    {
        auto bad_ver = raw;
        const uint32_t v2 = 2;
        std::memcpy(bad_ver.data() + 8, &v2, 4);
        const uint32_t crc = crc32_ieee(bad_ver.data(), bad_ver.size() - 4);
        std::memcpy(bad_ver.data() + bad_ver.size() - 4, &crc, 4);
        const auto bp = tmp.child("bad_ver.eup");
        write_bytes_file(bp, bad_ver);
        SEPPIA_TEST_THROWS((void)load_usage_profile(bp, 0xCAFEBABE12345678ULL, counts),
                           std::runtime_error);
    }
    {
        const std::array<int, 3> wrong_layers{4, 4, 4};
        SEPPIA_TEST_THROWS((void)load_usage_profile(p, 0xCAFEBABE12345678ULL, wrong_layers),
                           std::runtime_error);
        const std::array<int, 2> wrong_experts{4, 8};
        SEPPIA_TEST_THROWS((void)load_usage_profile(p, 0xCAFEBABE12345678ULL, wrong_experts),
                           std::runtime_error);
        SEPPIA_TEST_THROWS((void)load_usage_profile(p, 0x9999ULL, counts), std::runtime_error);
    }
    {
        auto nan_buf = raw;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(nan_buf.data() + 32 + 8, &qnan, 4);
        const uint32_t crc = crc32_ieee(nan_buf.data(), nan_buf.size() - 4);
        std::memcpy(nan_buf.data() + nan_buf.size() - 4, &crc, 4);
        const auto bp = tmp.child("nan.eup");
        write_bytes_file(bp, nan_buf);
        SEPPIA_TEST_THROWS((void)load_usage_profile(bp, 0xCAFEBABE12345678ULL, counts),
                           std::runtime_error);
    }
    {
        auto inf_buf = raw;
        const float ninf = -std::numeric_limits<float>::infinity();
        std::memcpy(inf_buf.data() + 32 + 8, &ninf, 4);
        const uint32_t crc = crc32_ieee(inf_buf.data(), inf_buf.size() - 4);
        std::memcpy(inf_buf.data() + inf_buf.size() - 4, &crc, 4);
        const auto bp = tmp.child("ninf.eup");
        write_bytes_file(bp, inf_buf);
        SEPPIA_TEST_THROWS((void)load_usage_profile(bp, 0xCAFEBABE12345678ULL, counts),
                           std::runtime_error);
    }
    {
        std::vector<std::byte> trunc(raw.begin(), raw.begin() + 20);
        const auto bp = tmp.child("trunc.eup");
        write_bytes_file(bp, trunc);
        SEPPIA_TEST_THROWS((void)load_usage_profile(bp, 0xCAFEBABE12345678ULL, counts),
                           std::runtime_error);
    }
    {
        auto trailing = raw;
        trailing.push_back(std::byte{0x00});
        const auto bp = tmp.child("trailing.eup");
        write_bytes_file(bp, trailing);
        SEPPIA_TEST_THROWS((void)load_usage_profile(bp, 0xCAFEBABE12345678ULL, counts),
                           std::runtime_error);
    }
    {
        auto dos_layers = raw;
        const uint32_t huge = 0xFFFFFFFFu;
        std::memcpy(dos_layers.data() + 20, &huge, 4);
        const uint32_t crc = crc32_ieee(dos_layers.data(), dos_layers.size() - 4);
        std::memcpy(dos_layers.data() + dos_layers.size() - 4, &crc, 4);
        const auto bp = tmp.child("dos_layers.eup");
        write_bytes_file(bp, dos_layers);
        SEPPIA_TEST_THROWS((void)load_usage_profile(bp, 0xCAFEBABE12345678ULL),
                           std::runtime_error);
    }
    {
        auto zero_exp = raw;
        const uint32_t z = 0;
        std::memcpy(zero_exp.data() + 32, &z, 4);
        const uint32_t crc = crc32_ieee(zero_exp.data(), zero_exp.size() - 4);
        std::memcpy(zero_exp.data() + zero_exp.size() - 4, &crc, 4);
        const auto bp = tmp.child("zero_exp.eup");
        write_bytes_file(bp, zero_exp);
        SEPPIA_TEST_THROWS((void)load_usage_profile(bp, 0xCAFEBABE12345678ULL),
                           std::runtime_error);
    }
    {
        auto big_exp = raw;
        const uint32_t too_many = k_max_profile_experts + 1;
        std::memcpy(big_exp.data() + 32, &too_many, 4);
        const uint32_t crc = crc32_ieee(big_exp.data(), big_exp.size() - 4);
        std::memcpy(big_exp.data() + big_exp.size() - 4, &crc, 4);
        const auto bp = tmp.child("big_exp.eup");
        write_bytes_file(bp, big_exp);
        SEPPIA_TEST_THROWS((void)load_usage_profile(bp, 0xCAFEBABE12345678ULL),
                           std::runtime_error);
    }
    {
        const auto blocker = tmp.child("blocker");
        test::write_text_file(blocker, "not-a-directory");
        SEPPIA_TEST_THROWS((void)save_usage_profile(blocker / "profile.eup", snap),
                           std::runtime_error);
        const auto missing_parent = tmp.child("does_not_exist_dir") / "profile.eup";
        SEPPIA_TEST_THROWS((void)save_usage_profile(missing_parent, snap), std::runtime_error);

        int orphan_tmps = 0;
        for (const auto& entry : std::filesystem::directory_iterator(tmp.path())) {
            if (entry.path().filename().string().find(".tmp.") != std::string::npos) {
                ++orphan_tmps;
            }
        }
        SEPPIA_TEST_EQ(orphan_tmps, 0);
    }
}

void test_concurrent_policy_and_profile_stress() {
    test::TempDir tmp("seppia_eup_mt");
    const std::filesystem::path shared_path = tmp.child("shared.eup");
    const std::array<int, 4> counts{16, 16, 16, 16};
    ExpertTierPolicy policy(counts, 0x5E991A0042ULL);
    const std::array<int32_t, 4> seed_ids{0, 1, 2, 3};
    policy.record_hits(0, seed_ids, 512);
    SEPPIA_TEST_CHECK(save_usage_profile(shared_path, policy.snapshot_profile()));

    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                for (int i = 0; i < 64; ++i) {
                    const int role = t & 3;
                    if (role == 0) {
                        const std::array<int32_t, 2> hits{(t + i) % 16, (t * 3 + i) % 16};
                        policy.record_hits(i & 3, hits, 2);
                        const std::array<uint8_t, 16> res{1, 1, 1, 1, 0, 0, 0, 0,
                                                          0, 0, 0, 0, 0, 0, 0, 0};
                        (void)policy.select_swaps(i & 3, res, 2, 4);
                    } else if (role == 1) {
                        if (policy.try_begin_swap()) {
                            (void)policy.advance_swap(SwapState::usage_in_flight,
                                                      SwapState::demote_copy);
                            if ((i & 1) == 0) {
                                policy.unwind_swap();
                            } else {
                                (void)policy.advance_swap(SwapState::demote_copy,
                                                          SwapState::promote_copy);
                                (void)policy.advance_swap(SwapState::promote_copy,
                                                          SwapState::finalize);
                                (void)policy.advance_swap(SwapState::finalize, SwapState::idle);
                            }
                        }
                    } else if (role == 2) {
                        if (policy.begin_vmm_reclaim()) {
                            policy.end_vmm_reclaim();
                        }
                    } else {
                        const auto p_local = tmp.child("t_" + std::to_string(t) + ".eup");
                        const auto snap = policy.snapshot_profile();
                        if (save_usage_profile(p_local, snap)) {
                            const auto loaded =
                                load_usage_profile(p_local, 0x5E991A0042ULL, counts);
                            if (loaded.model_hash != 0x5E991A0042ULL) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) w.join();
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

}  // namespace

int main() {
    return seppia::test::run("expert_tier_policy", [] {
        test_ema_bus_and_size_class_floor();
        test_swap_state_machine_and_vmm_serialization();
        test_usage_profile_roundtrip_and_unhappy_paths();
        test_concurrent_policy_and_profile_stress();
    });
}
