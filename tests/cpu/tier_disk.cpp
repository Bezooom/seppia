#include "core/os.h"
#include "tier/disk.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::tier;

Fingerprint make_fp(uint64_t model_hash = 0x1122334455667788ULL) {
    Fingerprint fp{};
    fp.model_hash = model_hash;
    fp.policy_hash = 0xaabbccddeeff0011ULL;
    fp.edit_hash = 0x42;
    fp.drafter_hash = 0x99;
    fp.kv_format = kv::Format::int8;
    fp.layout_version = 1;
    return fp;
}

Entry make_entry(std::initializer_list<int32_t> tokens, std::initializer_list<int32_t> draft = {}) {
    return Entry{std::vector<int32_t>(tokens), std::vector<int32_t>(draft)};
}

std::vector<std::byte> make_blob(std::size_t n, uint8_t seed) {
    std::vector<std::byte> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::byte>((seed + i * 17u) & 0xFFu);
    }
    return out;
}

std::size_t count_kv_files(const std::filesystem::path& dir) {
    std::size_t n = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".kv") ++n;
    }
    return n;
}

void test_round_trip_and_prefix() {
    test::TempDir tmp("disk_rt");
    auto store = disk::open(tmp.path(), 4096, make_fp());
    SEPPIA_TEST_CHECK(store->kind() == Kind::disk);

    const auto blob_a = make_blob(256, 5);
    const auto id_a = disk::put(*store, make_entry({10, 20, 30}, {7, 8}), blob_a);
    SEPPIA_TEST_CHECK(id_a.has_value());
    SEPPIA_TEST_CHECK((*id_a & (uint64_t{1} << 63)) == 0);

    const auto m = store->meta(*id_a);
    SEPPIA_TEST_CHECK(m != nullptr);
    SEPPIA_TEST_CHECK(m->resident == Location::disk);
    SEPPIA_TEST_EQ(m->payload_bytes, blob_a.size());
    SEPPIA_TEST_EQ(m->entry.drafter_context.size(), std::size_t{2});

    std::vector<std::byte> out(blob_a.size());
    SEPPIA_TEST_CHECK(disk::get(*store, *id_a, out));
    SEPPIA_TEST_CHECK(std::memcmp(out.data(), blob_a.data(), blob_a.size()) == 0);

    std::vector<std::byte> wrong_sz(128);
    SEPPIA_TEST_THROWS(disk::get(*store, *id_a, wrong_sz), std::invalid_argument);

    const std::vector<int32_t> exact = {10, 20, 30};
    const auto exact_hit = store->find_prefix(exact, 2);
    SEPPIA_TEST_CHECK(exact_hit.has_value());
    SEPPIA_TEST_EQ(exact_hit->id, *id_a);
    SEPPIA_TEST_EQ(exact_hit->matched_tokens, 3);
    SEPPIA_TEST_CHECK(exact_hit->resident == Location::disk);

    const std::vector<int32_t> ext = {10, 20, 30, 40};
    const auto hit = store->find_prefix(ext, 2);
    SEPPIA_TEST_CHECK(hit.has_value());
    SEPPIA_TEST_EQ(hit->id, *id_a);
    SEPPIA_TEST_EQ(hit->matched_tokens, 3);
    SEPPIA_TEST_CHECK(hit->resident == Location::disk);
    SEPPIA_TEST_CHECK(!store->find_prefix(ext, 4).has_value());

    const auto st = store->stats();
    SEPPIA_TEST_CHECK(!st.host.has_value());
    SEPPIA_TEST_CHECK(st.disk.has_value());
    SEPPIA_TEST_EQ(st.disk->slots_used, 1);
    SEPPIA_TEST_EQ(st.disk->used_bytes, std::size_t{256});
    SEPPIA_TEST_EQ(st.disk->budget_bytes, std::size_t{4096});

    disk::evict(*store, *id_a);
    SEPPIA_TEST_CHECK(store->meta(*id_a) == nullptr);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});
}

void test_lru_eviction_and_supersede() {
    test::TempDir tmp("disk_lru");
    auto store = disk::open(tmp.path(), 512, make_fp());

    const auto b1 = make_blob(200, 1);
    const auto b2 = make_blob(200, 2);
    const auto b3 = make_blob(200, 3);

    const auto id1 = disk::put(*store, make_entry({1, 2, 3}), b1);
    const auto id2 = disk::put(*store, make_entry({4, 5, 6}), b2);
    SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value());
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});

    std::vector<std::byte> read_buf(200);
    SEPPIA_TEST_CHECK(disk::get(*store, *id1, read_buf));

    const auto id3 = disk::put(*store, make_entry({7, 8, 9}), b3);
    SEPPIA_TEST_CHECK(id3.has_value());

    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id2) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id3) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{400});
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});

    const auto oversized = make_blob(1024, 9);
    SEPPIA_TEST_CHECK(!disk::put(*store, make_entry({99, 100}), oversized).has_value());
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 2);

    const auto b1_ext = make_blob(250, 11);
    const auto id1_ext = disk::put(*store, make_entry({1, 2, 3, 4, 5}), b1_ext);
    SEPPIA_TEST_CHECK(id1_ext.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id1_ext) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{450});
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});
}

void test_persistence_across_reopen() {
    test::TempDir tmp("disk_reopen");
    const Fingerprint fp = make_fp(0xdeadbeefcafe0001ULL);
    const auto b1 = make_blob(300, 21);
    const auto b2 = make_blob(300, 42);

    {
        auto store = disk::open(tmp.path(), 1024, fp);
        SEPPIA_TEST_CHECK(disk::put(*store, make_entry({11, 22, 33}, {99}), b1).has_value());
        SEPPIA_TEST_CHECK(disk::put(*store, make_entry({44, 55, 66}, {88}), b2).has_value());
    }

    {
        std::ofstream stale(tmp.child("stale.kv.tmp.123.0"), std::ios::binary);
        stale << "partial";
    }

    {
        auto other = disk::open(tmp.path(), 1024, make_fp(0x9999999999999999ULL));
        SEPPIA_TEST_EQ(other->stats().disk->slots_used, 0);
        SEPPIA_TEST_CHECK(!std::filesystem::exists(tmp.child("stale.kv.tmp.123.0")));
    }

    {
        auto reopened = disk::open(tmp.path(), 1024, fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 2);
        SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, std::size_t{600});

        const std::vector<int32_t> p1 = {11, 22, 33, 77};
        const auto m1 = reopened->find_prefix(p1, 2);
        SEPPIA_TEST_CHECK(m1.has_value());
        std::vector<std::byte> out1(b1.size());
        SEPPIA_TEST_CHECK(disk::get(*reopened, m1->id, out1));
        SEPPIA_TEST_CHECK(std::memcmp(out1.data(), b1.data(), b1.size()) == 0);
        const auto meta1 = reopened->meta(m1->id);
        SEPPIA_TEST_CHECK(meta1 != nullptr && meta1->entry.drafter_context == std::vector<int32_t>{99});

        const std::vector<int32_t> p2 = {44, 55, 66, 77};
        const auto m2 = reopened->find_prefix(p2, 2);
        SEPPIA_TEST_CHECK(m2.has_value());
        std::vector<std::byte> out2(b2.size());
        SEPPIA_TEST_CHECK(disk::get(*reopened, m2->id, out2));
        SEPPIA_TEST_CHECK(std::memcmp(out2.data(), b2.data(), b2.size()) == 0);
    }

    {
        auto tight = disk::open(tmp.path(), 350, fp);
        SEPPIA_TEST_EQ(tight->stats().disk->slots_used, 1);
        SEPPIA_TEST_EQ(tight->stats().disk->used_bytes, std::size_t{300});
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
        tight->clear();
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});
    }
}

void expect_blob(Store& store, uint64_t id, std::span<const std::byte> expected) {
    std::vector<std::byte> out(expected.size());
    SEPPIA_TEST_CHECK(disk::get(store, id, out));
    SEPPIA_TEST_CHECK(std::equal(out.begin(), out.end(), expected.begin(), expected.end()));
}

void test_warmed_prefix_survives_conversation_parking() {
    test::TempDir tmp("disk_warm");
    const auto fp = make_fp();
    auto store = disk::open(tmp.path(), 512, fp);

    auto warm = make_entry({10, 20, 30}, {7, 8});
    warm.warmed_prefix = true;
    const auto warm_blob = make_blob(128, 1);
    const auto chat_blob = make_blob(256, 2);
    const auto warm_id = disk::put(*store, warm, warm_blob);
    SEPPIA_TEST_CHECK(warm_id.has_value());
    const auto chat_a = disk::put(*store, make_entry({10, 20, 30, 40}), chat_blob);
    SEPPIA_TEST_CHECK(chat_a.has_value());

    const std::vector<int32_t> chat_b_prompt{10, 20, 30, 50};
    const auto hit = store->find_prefix(chat_b_prompt, 2);
    SEPPIA_TEST_CHECK(hit.has_value());
    SEPPIA_TEST_EQ(hit->id, *warm_id);
    SEPPIA_TEST_EQ(hit->matched_tokens, 3);

    const auto chat_b = disk::put(*store, make_entry({10, 20, 30, 50}), chat_blob);
    SEPPIA_TEST_CHECK(chat_b.has_value());
    SEPPIA_TEST_CHECK(store->meta(*chat_a) == nullptr);
    SEPPIA_TEST_CHECK(store->meta(*warm_id) != nullptr);

    const auto exact = disk::put(*store, make_entry({10, 20, 30}), warm_blob);
    SEPPIA_TEST_CHECK(exact.has_value());
    SEPPIA_TEST_EQ(*exact, *warm_id);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{2});

    const auto too_large = make_blob(400, 3);
    SEPPIA_TEST_CHECK(!disk::put(*store, make_entry({10, 20, 30, 60}), too_large));
    SEPPIA_TEST_CHECK(store->meta(*chat_b) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{384});

    store.reset();
    auto reopened = disk::open(tmp.path(), 384, fp);
    const std::vector<int32_t> chat_c_prompt{10, 20, 30, 60};
    const auto recovered = reopened->find_prefix(chat_c_prompt, 2);
    SEPPIA_TEST_CHECK(recovered.has_value());
    SEPPIA_TEST_EQ(recovered->matched_tokens, 3);
    SEPPIA_TEST_CHECK(reopened->meta(recovered->id)->entry.warmed_prefix);
    expect_blob(*reopened, recovered->id, warm_blob);
}

void test_warming_replaces_exact_conversation() {
    test::TempDir tmp("disk_warm_exact");
    const auto fp = make_fp();
    auto store = disk::open(tmp.path(), 512, fp);

    auto entry = make_entry({10, 20, 30});
    const auto ordinary_blob = make_blob(192, 1);
    const auto ordinary = disk::put(*store, entry, ordinary_blob);
    SEPPIA_TEST_CHECK(ordinary.has_value());
    const auto ordinary_path = std::filesystem::directory_iterator(tmp.path())->path();
    const auto backup = tmp.child("backup");
    std::filesystem::copy_file(ordinary_path, backup);

    entry.warmed_prefix = true;
    const auto warm_blob = make_blob(128, 2);
    const auto warm = disk::put(*store, entry, warm_blob);
    SEPPIA_TEST_CHECK(warm.has_value());
    SEPPIA_TEST_CHECK(store->meta(*ordinary) == nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, warm_blob.size());
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});

    store.reset();
    std::filesystem::rename(backup, ordinary_path);
    {
        auto reopened = disk::open(tmp.path(), 512, fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, warm_blob.size());
        SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
    }
    auto reopened = disk::open(tmp.path(), warm_blob.size(), fp);
    SEPPIA_TEST_CHECK(!disk::put(*reopened, make_entry({40, 50}), make_blob(1, 3)));
    const auto hit = reopened->find_prefix(entry.tokens, 1);
    SEPPIA_TEST_CHECK(hit.has_value());
    SEPPIA_TEST_CHECK(reopened->meta(hit->id)->entry.warmed_prefix);
    expect_blob(*reopened, hit->id, warm_blob);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
}

void test_failed_eviction_does_not_publish() {
    test::TempDir tmp("disk_evict_failure");
    auto store = disk::open(tmp.path(), 128, make_fp());
    const auto blob = make_blob(128, 1);
    const auto first = disk::put(*store, make_entry({10, 20}), blob);
    SEPPIA_TEST_CHECK(first.has_value());
    const auto first_path = std::filesystem::directory_iterator(tmp.path())->path();
    const auto backup = tmp.child("backup");
    std::filesystem::rename(first_path, backup);
    std::filesystem::create_directory(first_path);
    std::ofstream(first_path / "blocker").put('x');

    const auto next = make_entry({30, 40});
    SEPPIA_TEST_CHECK(!disk::put(*store, next, blob));
    SEPPIA_TEST_CHECK(store->meta(*first) != nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, blob.size());
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{0});

    std::filesystem::remove(first_path / "blocker");
    std::filesystem::remove(first_path);
    std::filesystem::rename(backup, first_path);
    SEPPIA_TEST_CHECK(disk::put(*store, next, blob).has_value());
    SEPPIA_TEST_CHECK(store->meta(*first) == nullptr);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
}

void test_failed_write_after_eviction() {
    test::TempDir tmp("disk_write_failure");
    const auto fp = make_fp();
    auto store = disk::open(tmp.path(), 128, fp);
    const auto blob = make_blob(128, 1);
    const auto next = make_entry({30, 40});
    const auto probe = disk::put(*store, next, blob);
    SEPPIA_TEST_CHECK(probe.has_value());
    const auto target = std::filesystem::directory_iterator(tmp.path())->path();
    disk::evict(*store, *probe);
    std::filesystem::create_directory(target);

    const auto first = disk::put(*store, make_entry({10, 20}), blob);
    SEPPIA_TEST_CHECK(first.has_value());
    SEPPIA_TEST_CHECK(!disk::put(*store, next, blob));
    SEPPIA_TEST_CHECK(store->meta(*first) == nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(std::filesystem::directory_iterator(tmp.path())->path(), target);
    SEPPIA_TEST_EQ(std::distance(std::filesystem::directory_iterator(tmp.path()),
                                 std::filesystem::directory_iterator{}), std::ptrdiff_t{1});

    std::filesystem::remove(target);
    SEPPIA_TEST_CHECK(disk::put(*store, next, blob).has_value());
    store.reset();
    auto reopened = disk::open(tmp.path(), 128, fp);
    SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 1);
    SEPPIA_TEST_CHECK(reopened->find_prefix(next.tokens, 1).has_value());
}

void test_failed_warm_replacement_keeps_snapshot() {
    test::TempDir tmp("disk_warm_replace_failure");
    const auto fp = make_fp();
    const auto original = make_blob(128, 1);
    const auto replacement = make_blob(original.size(), 2);
    auto entry = make_entry({10, 20, 30});
    entry.warmed_prefix = true;
    auto store = disk::open(tmp.path(), original.size(), fp);
    const auto first = disk::put(*store, entry, original);
    SEPPIA_TEST_CHECK(first.has_value());
    const auto target = std::filesystem::directory_iterator(tmp.path())->path();
    const auto probe = os::unique_temp_path(target).string();
    const auto separator = probe.rfind('.');
    const auto sequence = std::stoull(probe.substr(separator + 1));
    const auto blocker = probe.substr(0, separator + 1) + std::to_string(sequence + 1);
    SEPPIA_TEST_CHECK(std::filesystem::create_directory(blocker));

    SEPPIA_TEST_CHECK(!disk::put(*store, entry, replacement));
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, original.size());
    expect_blob(*store, *first, original);

    std::filesystem::remove(blocker);
    store.reset();
    auto reopened = disk::open(tmp.path(), original.size(), fp);
    const auto hit = reopened->find_prefix(entry.tokens, 1);
    SEPPIA_TEST_CHECK(hit.has_value());
    expect_blob(*reopened, hit->id, original);

    const auto second = disk::put(*reopened, entry, replacement);
    SEPPIA_TEST_CHECK(second.has_value());
    SEPPIA_TEST_CHECK(reopened->meta(hit->id) == nullptr);
    expect_blob(*reopened, *second, replacement);
    SEPPIA_TEST_EQ(count_kv_files(tmp.path()), std::size_t{1});
    SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, replacement.size());
}

void test_unremovable_snapshot_does_not_hide_shorter_prefix() {
    test::TempDir tmp("disk_unremovable_snapshot");
    const auto blob = make_blob(128, 1);
    auto store = disk::open(tmp.path(), 2 * blob.size(), make_fp());
    const auto longer = make_entry({10, 20, 30});
    const auto bad = disk::put(*store, longer, blob);
    SEPPIA_TEST_CHECK(bad.has_value());
    const auto bad_path = std::filesystem::directory_iterator(tmp.path())->path();
    auto warm = make_entry({10, 20});
    warm.warmed_prefix = true;
    const auto good = disk::put(*store, warm, blob);
    SEPPIA_TEST_CHECK(good.has_value());

    std::filesystem::remove(bad_path);
    std::filesystem::create_directory(bad_path);
    const auto blocker = bad_path / "blocker";
    std::ofstream(blocker).put('x');

    std::vector<std::byte> out(blob.size());
    SEPPIA_TEST_CHECK(!disk::get(*store, *bad, out));
    SEPPIA_TEST_CHECK(store->meta(*bad) == nullptr);
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, 2 * blob.size());
    const auto hit = store->find_prefix(longer.tokens, 1);
    SEPPIA_TEST_CHECK(hit.has_value());
    SEPPIA_TEST_EQ(hit->id, *good);
    expect_blob(*store, hit->id, blob);

    std::filesystem::remove(blocker);
    disk::evict(*store, *bad);
    SEPPIA_TEST_CHECK(!std::filesystem::exists(bad_path));
    SEPPIA_TEST_EQ(store->stats().disk->used_bytes, blob.size());
}

void test_layout_v3_metadata_and_corruption() {
    seppia::test::TempDir tmp("tier_disk_v3");
    Fingerprint fp{};
    SEPPIA_TEST_EQ(fp.layout_version, uint32_t{4});
    fp.model_hash = 0x1122334455667788ULL;
    fp.policy_hash = 0x2233445566778899ULL;
    fp.kv_format = kv::Format::seal2;

    const std::vector<int32_t> rt_meta{0x5134434B, 1, 3, 0, 0, 3, 3, 11, 22, 33};
    Entry e{{11, 22, 33}, {7}, rt_meta};
    const auto blob = make_blob(256, 9);
    {
        auto store = disk::open(tmp.path(), 4096, fp);
        SEPPIA_TEST_CHECK(disk::put(*store, e, blob).has_value());
    }

    Fingerprint fp_v2 = fp;
    fp_v2.layout_version = 2;
    {
        auto old_store = disk::open(tmp.path(), 4096, fp_v2);
        SEPPIA_TEST_EQ(old_store->stats().disk->slots_used, 0);
    }

    {
        auto reopened = disk::open(tmp.path(), 4096, fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 1);
        const std::vector<int32_t> exact{11, 22, 33};
        const auto m = reopened->find_prefix(exact, 2);
        SEPPIA_TEST_CHECK(m.has_value());
        const auto meta = reopened->meta(m->id);
        SEPPIA_TEST_CHECK(meta != nullptr);
        SEPPIA_TEST_CHECK(meta->entry.runtime_metadata == rt_meta);
        SEPPIA_TEST_CHECK(meta->entry.drafter_context == std::vector<int32_t>{7});
    }

    std::filesystem::path kv_file;
    for (const auto& it : std::filesystem::directory_iterator(tmp.path())) {
        if (it.is_regular_file() && it.path().extension() == ".kv") kv_file = it.path();
    }
    SEPPIA_TEST_CHECK(!kv_file.empty());

    std::string raw;
    {
        std::ifstream in(kv_file, std::ios::binary);
        raw.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    SEPPIA_TEST_CHECK(raw.size() > 88u + 4u);

    {
        std::string trunc = raw.substr(0, raw.size() - 4);
        std::ofstream out(kv_file, std::ios::binary | std::ios::trunc);
        out.write(trunc.data(), static_cast<std::streamsize>(trunc.size()));
    }
    {
        auto bad_trunc = disk::open(tmp.path(), 4096, fp);
        SEPPIA_TEST_EQ(bad_trunc->stats().disk->slots_used, 0);
    }

    {
        std::string huge_meta = raw;
        const uint64_t bad_count = (uint64_t{1} << 20) + 1u;
        for (std::size_t i = 0; i < 8; ++i) {
            huge_meta[64 + i] = static_cast<char>((bad_count >> (i * 8)) & 0xFFu);
        }
        std::ofstream out(kv_file, std::ios::binary | std::ios::trunc);
        out.write(huge_meta.data(), static_cast<std::streamsize>(huge_meta.size()));
    }
    {
        auto bad_hdr = disk::open(tmp.path(), 4096, fp);
        SEPPIA_TEST_EQ(bad_hdr->stats().disk->slots_used, 0);
    }
}

void test_protected_id_survives_park() {
    test::TempDir tmp("disk_prot");
    auto store = disk::open(tmp.path(), 512, make_fp());

    const auto b1 = make_blob(200, 1);
    const auto b2 = make_blob(200, 2);
    const auto b3 = make_blob(200, 3);
    const auto id1 = store->park_bytes(make_entry({1, 2, 3}), b1);
    const auto id2 = store->park_bytes(make_entry({4, 5, 6}), b2);
    SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value());

    const auto id3 = store->park_bytes(make_entry({7, 8, 9}), b3, *id1);
    SEPPIA_TEST_CHECK(id3.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id2) == nullptr);
    expect_blob(*store, *id1, b1);

    const auto id_sup = store->park_bytes(make_entry({1, 2, 3, 4}), b2, *id1);
    SEPPIA_TEST_CHECK(id_sup.has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);

    const auto big = make_blob(400, 4);
    SEPPIA_TEST_CHECK(!store->park_bytes(make_entry({9, 9}), big, *id1).has_value());
    SEPPIA_TEST_CHECK(store->meta(*id1) != nullptr);
    SEPPIA_TEST_CHECK(store->meta(*id_sup) != nullptr);

    test::TempDir tmp2("disk_prot_warm");
    auto store2 = disk::open(tmp2.path(), 512, make_fp());
    auto warm = make_entry({10, 20});
    warm.warmed_prefix = true;
    const auto w_id = store2->park_bytes(warm, make_blob(150, 5));
    const auto p_id = store2->park_bytes(make_entry({30, 40}), make_blob(150, 6));
    const auto o_id = store2->park_bytes(make_entry({50, 60}), make_blob(150, 7));
    SEPPIA_TEST_CHECK(w_id.has_value() && p_id.has_value() && o_id.has_value());

    SEPPIA_TEST_CHECK(
        !store2->park_bytes(make_entry({70, 80}), make_blob(250, 8), *p_id).has_value());
    SEPPIA_TEST_CHECK(store2->meta(*w_id) != nullptr);
    SEPPIA_TEST_CHECK(store2->meta(*p_id) != nullptr);
    SEPPIA_TEST_CHECK(store2->meta(*o_id) != nullptr);
}

void test_tenant_ns_isolation_and_v3_persistence() {
    test::TempDir tmp("disk_tenant_ns");
    const auto fp = make_fp();
    const auto b1 = make_blob(128, 11);
    const auto b2 = make_blob(128, 22);
    {
        auto store = disk::open(tmp.path(), 1024, fp);
        Entry e1 = make_entry({1, 2, 3, 4});
        e1.tenant_ns = 1001;
        Entry e2 = make_entry({1, 2, 3, 4});
        e2.tenant_ns = 2002;
        const auto id1 = disk::put(*store, e1, b1);
        const auto id2 = disk::put(*store, e2, b2);
        SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value() && *id1 != *id2);
        SEPPIA_TEST_CHECK(!store->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 0).has_value());
        const auto m1 = store->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 1001);
        const auto m2 = store->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 2002);
        SEPPIA_TEST_CHECK(m1.has_value() && m1->id == *id1);
        SEPPIA_TEST_CHECK(m2.has_value() && m2->id == *id2);
    }
    {
        auto reopened = disk::open(tmp.path(), 1024, fp);
        const auto m1 = reopened->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 1001);
        const auto m2 = reopened->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 2002);
        SEPPIA_TEST_CHECK(m1.has_value() && m2.has_value());
        SEPPIA_TEST_CHECK(!reopened->find_prefix(std::vector<int32_t>{1, 2, 3, 4, 5}, 2, 9999).has_value());
        expect_blob(*reopened, m1->id, b1);
        expect_blob(*reopened, m2->id, b2);
    }
}

void test_direct_io_large_blob_image_isolation_and_dir_lock() {
    test::TempDir tmp("disk_direct_io_lock");
    const auto fp = make_fp(0x55AA123456789ABFULL);

    const auto big_a = make_blob((std::size_t{192} << 10) + 137u, 13);
    const auto big_b = make_blob((std::size_t{192} << 10) + 137u, 91);

    ImageDigest img_a{1, 2, {0x1111ULL, 0x2222ULL, 0x3333ULL, 0x4444ULL}};
    ImageDigest img_b{1, 2, {0xAAAAULL, 0xBBBBULL, 0xCCCCULL, 0xDDDDULL}};

    {
        auto lk1 = os::DirLock::try_lock_exclusive(tmp.path());
        SEPPIA_TEST_CHECK(lk1.has_value() && lk1->is_locked());
        auto lk2 = os::DirLock::try_lock_exclusive(tmp.path());
        if (!os::k_is_windows) {
            SEPPIA_TEST_CHECK(!lk2.has_value());
        }
        lk1->unlock();
        SEPPIA_TEST_CHECK(!lk1->is_locked());
    }

    {
        auto store = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        Entry e_a = make_entry({10, 20, 30, 40});
        e_a.tenant_ns = 77;
        e_a.image_digests = {img_a};
        Entry e_b = make_entry({10, 20, 30, 40});
        e_b.tenant_ns = 77;
        e_b.image_digests = {img_b};

        const auto id_a = disk::put(*store, e_a, big_a);
        const auto id_b = disk::put(*store, e_b, big_b);
        SEPPIA_TEST_CHECK(id_a.has_value() && id_b.has_value() && *id_a != *id_b);

        const auto entries = store->list_entries();
        SEPPIA_TEST_EQ(entries.size(), std::size_t{2});
        SEPPIA_TEST_EQ(store->flush_to_disk(), std::size_t{2});
    }

    {
        auto reopened = disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SEPPIA_TEST_EQ(reopened->list_entries().size(), std::size_t{2});

        const std::vector<int32_t> q{10, 20, 30, 40, 50};
        const std::array<ImageDigest, 1> qa{img_a};
        const std::array<ImageDigest, 1> qb{img_b};
        SEPPIA_TEST_CHECK(!reopened->find_prefix(q, 2, 77).has_value());
        const auto ha = reopened->find_prefix(q, 2, 77, qa);
        const auto hb = reopened->find_prefix(q, 2, 77, qb);
        SEPPIA_TEST_CHECK(ha.has_value() && hb.has_value() && ha->id != hb->id);
        expect_blob(*reopened, ha->id, big_a);
        expect_blob(*reopened, hb->id, big_b);
    }
}

}

int main() {
    return seppia::test::run("tier_disk", [] {
        test_round_trip_and_prefix();
        test_lru_eviction_and_supersede();
        test_persistence_across_reopen();
        test_warmed_prefix_survives_conversation_parking();
        test_warming_replaces_exact_conversation();
        test_failed_eviction_does_not_publish();
        test_failed_write_after_eviction();
        test_failed_warm_replacement_keeps_snapshot();
        test_unremovable_snapshot_does_not_hide_shorter_prefix();
        test_layout_v3_metadata_and_corruption();
        test_protected_id_survives_park();
        test_tenant_ns_isolation_and_v3_persistence();
        test_direct_io_large_blob_image_isolation_and_dir_lock();
    });
}
