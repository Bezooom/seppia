#include "core/perf.h"
#include "models/common/nvfp4_reorder.h"
#include "seppia/weights.h"
#include "test_support.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

class StartGate {
  public:
    explicit StartGate(int target) : target_(target) {}

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mu_);
        if (++arrived_ >= target_) {
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&] { return arrived_ >= target_; });
        }
    }

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    int target_;
    int arrived_ = 0;
};

void test_perf_state_note_concurrent_stress() {
    perf::set_console_echo(false);
    auto& ps = perf::state();
    ps.reset();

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
                    const std::string tag = "quant_note_" + std::to_string((t + i) & 3);
                    ps.note(tag.c_str(), "concurrent note");
                    (void)ps.format_warnings();
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) w.join();
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
    const std::string w1 = ps.format_warnings();
    SEPPIA_TEST_CHECK(w1.find("quant_note_0") != std::string::npos);

    ps.reset_request();
    SEPPIA_TEST_CHECK(ps.format_warnings().empty());
    ps.note("quant_note_0", "re-emitted after reset_request");
    SEPPIA_TEST_CHECK(ps.format_warnings().find("quant_note_0") != std::string::npos);

    ps.reset();
    perf::set_console_echo(true);
}

void test_quant_host_unpack_concurrent_stress() {
    using S = weights::Storage;
    constexpr S k_fmts[] = {
        S::q4_0, S::q4_1, S::q5_0, S::q5_1, S::q8_0, S::q2_0, S::q2_k, S::q3_k, S::q4_k, S::q5_k,
        S::q6_k, S::iq1_s, S::iq1_m, S::iq2_xxs, S::iq2_xs, S::iq2_s, S::iq3_xxs, S::iq3_s,
        S::iq4_nl, S::iq4_xs, S::mxfp4, S::nvfp4_ggml, S::mxfp8_ggml,
    };
    constexpr int k_cols = 256;

    std::vector<std::vector<uint8_t>> inputs;
    std::vector<std::vector<float>> refs;
    inputs.reserve(std::size(k_fmts));
    refs.reserve(std::size(k_fmts));
    for (std::size_t idx = 0; idx < std::size(k_fmts); ++idx) {
        const std::size_t nb = weights::storage_bytes(k_fmts[idx], k_cols, 1).value();
        std::vector<uint8_t> raw(nb);
        uint32_t st = 0x5E991A01u ^ static_cast<uint32_t>(idx * 977u + 13u);
        for (uint8_t& b : raw) {
            st = st * 1664525u + 1013904223u;
            b = static_cast<uint8_t>(st >> 24);
        }
        if (k_fmts[idx] == S::mxfp8_ggml) {
            for (std::size_t b = 0; b < nb; b += 132) {
                raw[b + 0] = 126u;
                raw[b + 1] = 127u;
                raw[b + 2] = 128u;
                raw[b + 3] = 127u;
                for (std::size_t j = 4; j < 132; ++j) raw[b + j] &= 0x7Eu;
            }
        }
        std::vector<float> ref(k_cols, 0.0f);
        model::dequant_row_f32(k_fmts[idx], raw.data(), k_cols, ref.data());
        inputs.push_back(std::move(raw));
        refs.push_back(std::move(ref));
    }

    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            std::vector<float> out(k_cols, 0.0f);
            std::vector<uint8_t> mx_codes(k_cols, 0u);
            std::vector<uint8_t> mx_scales(k_cols / 32, 0u);
            gate.arrive_and_wait();
            try {
                for (int round = 0; round < 8; ++round) {
                    for (std::size_t i = 0; i < std::size(k_fmts); ++i) {
                        const std::size_t k = (i + static_cast<std::size_t>(t + round)) % std::size(k_fmts);
                        model::dequant_row_f32(k_fmts[k], inputs[k].data(), k_cols, out.data());
                        if (std::memcmp(out.data(), refs[k].data(), k_cols * sizeof(float)) != 0) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        if (k_fmts[k] == S::mxfp8_ggml) {
                            model::unpack_mxfp8_ggml_row(inputs[k].data(), k_cols, mx_codes.data(),
                                                         mx_scales.data());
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
    return seppia::test::run("quant_concurrency", [] {
        test_perf_state_note_concurrent_stress();
        test_quant_host_unpack_concurrent_stress();
    });
}
