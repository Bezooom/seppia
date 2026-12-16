#include "core/gguf.h"
#include "core/pack_v3.h"
#include "core/safetensors.h"
#include "engine/fake.h"
#include "serve/http.h"
#include "serve/openai.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "text/pyjson.h"
#include "inkling2_chat_fixture.h"
#include "serve_test_helpers.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;

fs::path corpus_root() {
    const fs::path dir(SEPPIA_FUZZ_CORPUS_DIR);
    SEPPIA_TEST_CHECK(fs::is_directory(dir));
    return dir;
}

std::vector<fs::path> list_seeds(const fs::path& dir) {
    SEPPIA_TEST_CHECK(fs::is_directory(dir));
    std::vector<fs::path> out;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file()) out.push_back(entry.path());
    }
    std::sort(out.begin(), out.end());
    SEPPIA_TEST_CHECK(!out.empty());
    return out;
}

std::string read_all_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    SEPPIA_TEST_CHECK(static_cast<bool>(in));
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

template <class Fn>
bool threw_exception(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

void fuzz_gguf_corpus(const fs::path& dir) {
    const auto seeds = list_seeds(dir);
    for (const fs::path& seed : seeds) {
        const bool threw = threw_exception([&] {
            const gguf::File f(seed);
            for (const std::string& name : f.names()) {
                (void)f.require(name);
            }
        });
        SEPPIA_TEST_CHECK(threw);
    }
    std::printf("PASS fuzz_corpus gguf: %zu seeds replayed cleanly\n", seeds.size());
}

void fuzz_safetensors_corpus(const fs::path& dir) {
    const auto seeds = list_seeds(dir);
    for (const fs::path& seed : seeds) {
        const bool threw = threw_exception([&] {
            const safetensors::File sf(seed);
            for (const std::string& name : sf.names()) {
                (void)sf.require(name);
            }
        });
        SEPPIA_TEST_CHECK(threw);
    }
    std::printf("PASS fuzz_corpus safetensors: %zu seeds replayed cleanly\n", seeds.size());
}

void fuzz_pack_v3_corpus(const fs::path& dir) {
    const auto seeds = list_seeds(dir);
    for (const fs::path& seed : seeds) {
        const bool threw = threw_exception([&] {
            const pack::PackFile pf(seed);
            (void)pf.verify_all();
        });
        SEPPIA_TEST_CHECK(threw);
    }
    std::printf("PASS fuzz_corpus pack_v3: %zu seeds replayed cleanly\n", seeds.size());
}

void fuzz_json_corpus(const fs::path& dir) {
    const auto seeds = list_seeds(dir);
    for (const fs::path& seed : seeds) {
        const std::string raw = read_all_bytes(seed);
        if (seed.filename().string().starts_with("valid_")) {
            const text::py::Json parsed = text::py::json_loads(raw);
            SEPPIA_TEST_CHECK(parsed.is_object());
            SEPPIA_TEST_CHECK(!text::py::json_dumps(parsed).empty());
        } else {
            const bool threw = threw_exception([&] { (void)text::py::json_loads(raw); });
            SEPPIA_TEST_CHECK(threw);
        }
    }
    std::printf("PASS fuzz_corpus json: %zu seeds replayed cleanly\n", seeds.size());
}

void fuzz_chat_corpus(const fs::path& dir) {
    const auto seeds = list_seeds(dir);
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    for (const fs::path& seed : seeds) {
        const std::string raw = read_all_bytes(seed);
        if (seed.filename().string().starts_with("valid_")) {
            const serve::Json body = serve::Json::parse(raw);
            const serve::ChatRequest req = serve::parse_request(body, fmt, 8192);
            SEPPIA_TEST_CHECK(!req.prompt_ids.empty());
            const std::vector<std::string> valid_adversarial = {
                "",
                std::string("\x00\x01\x02", 3),
                std::string(2048, ' '),
            };
            for (const std::string& s : valid_adversarial) {
                const auto ids = fmt.tokenizer().encode(s, false);
                (void)fmt.tokenizer().decode(ids);
            }
            const std::vector<std::string> invalid_utf8 = {
                std::string("\xFF\xFE\x80", 3),
                "\xC3",
            };
            for (const std::string& s : invalid_utf8) {
                SEPPIA_TEST_CHECK(threw_exception([&] { (void)fmt.tokenizer().encode(s, false); }));
            }
        } else {
            const bool threw = threw_exception([&] {
                const serve::Json body = serve::Json::parse(raw);
                (void)serve::parse_request(body, fmt, 8192);
            });
            SEPPIA_TEST_CHECK(threw);
        }
    }
    std::printf("PASS fuzz_corpus chat: %zu seeds replayed cleanly\n", seeds.size());
}

void fuzz_grammar_corpus(const fs::path& dir) {
    const auto seeds = list_seeds(dir);
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    text::GrammarEngine gf(fmt);
    std::string prefill_txt(models::inkling2::k_message_model);
    prefill_txt.append(models::inkling2::k_content_text);
    const std::vector<int32_t> prefill_ids = fmt.tokenizer().encode(prefill_txt, true);
    const int vocab = fmt.tokenizer().vocab_size();
    const int words = (vocab + 31) / 32;
    std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);

    for (const fs::path& seed : seeds) {
        const std::string raw = read_all_bytes(seed);
        if (seed.filename().string().starts_with("valid_")) {
            text::ResponseFormat rf{};
            rf.kind = text::ResponseFormatKind::json_schema;
            rf.schema_json = raw;
            auto constraint = gf.create_constraint(rf, prefill_ids);
            SEPPIA_TEST_CHECK(constraint != nullptr);
            SEPPIA_TEST_CHECK(constraint->is_active());
            (void)constraint->fill_bitmask(mask.data(), words);
        } else {
            const bool threw = threw_exception([&] {
                text::ResponseFormat rf{};
                rf.kind = text::ResponseFormatKind::json_schema;
                rf.schema_json = raw;
                auto constraint = gf.create_constraint(rf, prefill_ids);
                if (constraint) (void)constraint->fill_bitmask(mask.data(), words);
            });
            SEPPIA_TEST_CHECK(threw);
        }
    }
    std::printf("PASS fuzz_corpus grammar: %zu seeds replayed cleanly\n", seeds.size());
}

void fuzz_http_corpus(const fs::path& dir) {
    const auto seeds = list_seeds(dir);
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    FakeConfig cfg;
    cfg.model_id = "fuzz-http";
    cfg.responder = [](const Prompt&) -> std::vector<int32_t> {
        throw std::runtime_error("fuzz seed must never trigger generation");
    };
    serve::ServerOptions opts;
    opts.max_queue = 2;
    opts.model_id = "fuzz-http";
    FakeEngine engine(std::move(cfg));
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client client("127.0.0.1", server.port());
    client.set_read_timeout(5, 0);
    for (const fs::path& seed : seeds) {
        const std::string bytes = read_all_bytes(seed);
        if (seed.extension() == ".json") {
            const auto r = client.Post("/v1/chat/completions", bytes, "application/json");
            SEPPIA_TEST_CHECK(r != nullptr);
            SEPPIA_TEST_EQ(r->status, 400);
        } else {
            (void)serve::parse_http_request_head(bytes, 65536, 65536);
            test::raw_send_and_close(server.port(), bytes);
        }
    }
    const auto health = client.Get("/health");
    SEPPIA_TEST_CHECK(health != nullptr);
    SEPPIA_TEST_EQ(health->status, 200);
    server.stop();
    std::printf("PASS fuzz_corpus http: %zu seeds replayed cleanly\n", seeds.size());
}

}  // namespace

int main() {
    return seppia::test::run("fuzz_corpus_replay", [] {
        const fs::path root = corpus_root();
        fuzz_gguf_corpus(root / "gguf");
        fuzz_safetensors_corpus(root / "safetensors");
        fuzz_pack_v3_corpus(root / "pack_v3");
        fuzz_json_corpus(root / "json");
        fuzz_chat_corpus(root / "chat");
        fuzz_grammar_corpus(root / "grammar");
        fuzz_http_corpus(root / "http");
    });
}
