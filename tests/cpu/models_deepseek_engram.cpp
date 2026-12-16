#include "core/os.h"
#include "models/common/host_table.h"
#include "models/deepseek/engram_host.h"
#include "test_support.h"
#include "text/unicode.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace seppia;
using namespace seppia::models;
using namespace seppia::models::deepseek;

struct StartGate {
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    int total = 0;
    explicit StartGate(int n) : total(n) {}
    void arrive_and_wait() {
        ready.fetch_add(1, std::memory_order_acq_rel);
        while (!go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }
    void release_when_ready() {
        while (ready.load(std::memory_order_acquire) < total) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
    }
};

void test_normalize_and_primes() {
    SEPPIA_TEST_EQ(text::unicode::normalize_ngram_key("  Café   NAÏVE \t "), "cafe naive");
    SEPPIA_TEST_EQ(text::unicode::normalize_ngram_key("   "), " ");
    SEPPIA_TEST_EQ(text::unicode::normalize_ngram_key("ＦｕｌｌＷｉｄｔｈ"), "fullwidth");
    const std::string bad_utf8("\xFF\xFE\x80", 3);
    SEPPIA_TEST_EQ(text::unicode::normalize_ngram_key(bad_utf8), bad_utf8);

    const auto p48 = compute_engram_primes(k_engram_vocab_base, 48);
    SEPPIA_TEST_EQ(p48.size(), 48u);
    uint64_t sum_l1 = 0;
    uint64_t sum_l14 = 0;
    for (int i = 0; i < 24; ++i) sum_l1 += p48[static_cast<std::size_t>(i)];
    for (int i = 24; i < 48; ++i) sum_l14 += p48[static_cast<std::size_t>(i)];
    SEPPIA_TEST_EQ(sum_l1, 384006168ULL);
    SEPPIA_TEST_EQ(sum_l14, 384016682ULL);

    const auto m1 = compute_engram_multipliers(1, 99092);
    const auto m1_repeat = compute_engram_multipliers(1, 99092);
    const auto m14 = compute_engram_multipliers(14, 99092);
    for (int i = 0; i < k_engram_max_ngram; ++i) {
        SEPPIA_TEST_EQ(m1[static_cast<std::size_t>(i)], m1_repeat[static_cast<std::size_t>(i)]);
        SEPPIA_TEST_CHECK((m1[static_cast<std::size_t>(i)] & 1ULL) == 1ULL);
        SEPPIA_TEST_CHECK((m14[static_cast<std::size_t>(i)] & 1ULL) == 1ULL);
    }
    SEPPIA_TEST_CHECK(m1 != m14);
}

void test_dead_image_isolation_and_incremental_parity() {
    EngramHashConfig cfg{};
    cfg.layer_id = 1;
    cfg.vocab_size = 129280;
    cfg.vocab_base = 1000;
    const EngramParams params = EngramParams::build(cfg);

    const std::vector<int32_t> seq_img = {10, 20, k_image_token_id, 30, 40, -1, 50, -42, 60};
    const std::vector<int32_t> seq_neg = {10, 20, -7, 30, 40, k_image_token_id, 50, k_image_token_id, 60};

    std::vector<uint64_t> out_img(seq_img.size() * static_cast<std::size_t>(params.total_heads));
    std::vector<uint64_t> out_neg(seq_neg.size() * static_cast<std::size_t>(params.total_heads));
    hash_engram_tokens(params, seq_img, {}, out_img);
    hash_engram_tokens(params, seq_neg, {}, out_neg);
    SEPPIA_TEST_EQ(out_img, out_neg);

    for (uint64_t r : out_img) {
        SEPPIA_TEST_CHECK(r < params.total_rows);
    }

    std::vector<uint64_t> out_inc(seq_img.size() * static_cast<std::size_t>(params.total_heads));
    for (std::size_t i = 0; i < seq_img.size(); ++i) {
        std::vector<int32_t> prev;
        for (std::size_t k = (i >= 3 ? i - 3 : 0); k < i; ++k) prev.push_back(seq_img[k]);
        std::span<const int32_t> cur(&seq_img[i], 1);
        std::span<uint64_t> dst(out_inc.data() + i * static_cast<std::size_t>(params.total_heads),
                                static_cast<std::size_t>(params.total_heads));
        hash_engram_tokens(params, cur, prev, dst);
    }
    SEPPIA_TEST_EQ(out_img, out_inc);

    const std::vector<int32_t> bad_ids = {-2, -1, 129280, std::numeric_limits<int32_t>::max()};
    std::vector<uint64_t> out_bad(bad_ids.size() * static_cast<std::size_t>(params.total_heads));
    hash_engram_tokens(params, bad_ids, {}, out_bad);
    for (uint64_t r : out_bad) {
        SEPPIA_TEST_CHECK(r < params.total_rows);
    }
}

void test_direct_vs_ram_and_mt_concurrency() {
    const fs::path tmp = fs::temp_directory_path() / "seppia_engram_table_test.bin";
    constexpr uint64_t k_rows = 4096;
    constexpr std::size_t k_row_bytes = 264;
    std::vector<std::byte> raw(static_cast<std::size_t>(k_rows) * k_row_bytes);
    for (uint64_t r = 0; r < k_rows; ++r) {
        for (std::size_t b = 0; b < k_row_bytes; ++b) {
            raw[static_cast<std::size_t>(r) * k_row_bytes + b] =
                static_cast<std::byte>((r * 131u + b * 17u) & 0xFFu);
        }
    }
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        SEPPIA_TEST_CHECK(f.good());
        f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }

    HostTable ram_tbl;
    ram_tbl.set_memory_view(raw.data(), k_rows, k_row_bytes);

    HostTable direct_tbl;
    direct_tbl.set_row_bytes(k_row_bytes);
    direct_tbl.append_mapped_shard(tmp, 0, k_rows);
    (void)direct_tbl.enable_direct_io(512ULL * 1024ULL);

    const std::vector<uint64_t> probe_ids = {0, 1, 7, 15, 255, 1024, 4095, 7, 0};
    std::vector<std::byte> got_ram(probe_ids.size() * k_row_bytes);
    std::vector<std::byte> got_dir(probe_ids.size() * k_row_bytes);
    ram_tbl.gather_rows_u64(probe_ids, got_ram.data());
    direct_tbl.gather_rows_u64(probe_ids, got_dir.data());
    SEPPIA_TEST_EQ(std::memcmp(got_ram.data(), got_dir.data(), got_ram.size()), 0);

    const std::vector<uint64_t> oob_ids = {k_rows};
    std::vector<std::byte> oob_dst(k_row_bytes);
    SEPPIA_TEST_THROWS(direct_tbl.gather_rows_u64(oob_ids, oob_dst.data()), std::exception);

    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            std::vector<uint64_t> ids(24);
            std::vector<std::byte> dst(ids.size() * k_row_bytes);
            std::vector<std::byte> ref(ids.size() * k_row_bytes);
            for (int iter = 0; iter < 40; ++iter) {
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    ids[i] = (static_cast<uint64_t>(t * 97 + iter * 31) + i * 13u) % k_rows;
                }
                direct_tbl.gather_rows_u64(ids, dst.data());
                ram_tbl.gather_rows_u64(ids, ref.data());
                if (std::memcmp(dst.data(), ref.data(), dst.size()) != 0) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                const auto k = text::unicode::normalize_ngram_key("  Éxample  123 ");
                if (k != "example 123") failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    gate.release_when_ready();
    for (auto& w : workers) w.join();
    SEPPIA_TEST_EQ(failures.load(), 0);

    std::error_code ec;
    fs::remove(tmp, ec);
}

void test_engram_storage_formats_and_async_u64_prefetch() {
    SEPPIA_TEST_EQ(engram_storage_row_bytes(weights::Storage::fp8_e8m0, 256), std::size_t{264});
    SEPPIA_TEST_EQ(engram_storage_row_bytes(weights::Storage::i8, 256), std::size_t{264});
    SEPPIA_TEST_EQ(engram_storage_row_bytes(weights::Storage::u8, 256), std::size_t{264});
    SEPPIA_TEST_EQ(engram_storage_row_bytes(weights::Storage::iq4_nl, 256), std::size_t{144});
    SEPPIA_TEST_EQ(engram_storage_row_bytes(weights::Storage::bf16, 256), std::size_t{512});

    constexpr uint64_t k_rows = 512;
    constexpr std::size_t k_rb = 264;
    std::vector<std::byte> raw(static_cast<std::size_t>(k_rows) * k_rb);
    for (uint64_t r = 0; r < k_rows; ++r) {
        for (std::size_t b = 0; b < k_rb; ++b) {
            raw[static_cast<std::size_t>(r) * k_rb + b] =
                static_cast<std::byte>((r * 53u + b * 7u) & 0xFFu);
        }
    }
    HostTable tbl;
    tbl.set_memory_view(raw.data(), k_rows, k_rb);

    HostTablePrefetchWorker worker;
    std::vector<std::byte> dst0(4u * k_rb);
    std::vector<std::byte> dst1(4u * k_rb);
    std::vector<std::byte> ref0(4u * k_rb);
    std::vector<std::byte> ref1(4u * k_rb);

    const std::vector<uint64_t> ids0 = {0, 17, 255, 511};
    const std::vector<uint64_t> ids1 = {3, 64, 128, 300};
    tbl.gather_rows_u64(ids0, ref0.data());
    tbl.gather_rows_u64(ids1, ref1.data());

    HostTablePrefetchJob j0{};
    j0.slot = 0;
    j0.table = &tbl;
    j0.row_ids_u64 = ids0;
    j0.host_dst = dst0.data();

    HostTablePrefetchJob j1{};
    j1.slot = 1;
    j1.table = &tbl;
    j1.row_ids_u64 = ids1;
    j1.host_dst = dst1.data();

    worker.submit(std::move(j0));
    worker.submit(std::move(j1));
    worker.wait_slot(0);
    worker.wait_slot(1);
    SEPPIA_TEST_EQ(std::memcmp(dst0.data(), ref0.data(), ref0.size()), 0);
    SEPPIA_TEST_EQ(std::memcmp(dst1.data(), ref1.data(), ref1.size()), 0);
    worker.shutdown();
}

}  // namespace

int main() {
    test_normalize_and_primes();
    test_dead_image_isolation_and_incremental_parity();
    test_direct_vs_ram_and_mt_concurrency();
    test_engram_storage_formats_and_async_u64_prefetch();
    return 0;
}
