#include "test_support.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;

void write_minimal_tekken_json(const std::filesystem::path& path) {
    nlohmann::json j;
    j["config"] = {
        {"pattern", "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
        {"num_vocab_tokens", 131072},
        {"default_vocab_size", 1024},
        {"default_num_special_tokens", 1000},
        {"version", "v15"},
    };
    j["special_tokens"] = nlohmann::json::array({
        {{"rank", 0}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", 1}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", 2}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", 3}, {"token_str", "[INST]"}, {"is_control", true}},
        {{"rank", 4}, {"token_str", "[/INST]"}, {"is_control", true}},
        {{"rank", 5}, {"token_str", "[TOOL_CALLS]"}, {"is_control", true}},
        {{"rank", 6}, {"token_str", "[CALL_ID]"}, {"is_control", true}},
        {{"rank", 7}, {"token_str", "[ARGS]"}, {"is_control", true}},
        {{"rank", 10}, {"token_str", "[IMG]"}, {"is_control", true}},
        {{"rank", 12}, {"token_str", "[IMG_BREAK]"}, {"is_control", true}},
        {{"rank", 13}, {"token_str", "[IMG_END]"}, {"is_control", true}},
        {{"rank", 34}, {"token_str", "[THINK]"}, {"is_control", true}},
        {{"rank", 35}, {"token_str", "[/THINK]"}, {"is_control", true}},
    });
    auto& vocab = j["vocab"];
    vocab = nlohmann::json::array();
    auto b64_byte = [](uint8_t b) -> std::string {
        static constexpr char k_t[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out(4, '=');
        out[0] = k_t[(b >> 2) & 0x3F];
        out[1] = k_t[(b & 0x03) << 4];
        return out;
    };
    for (int i = 0; i < 256; ++i) {
        vocab.push_back({{"rank", i}, {"token_bytes", b64_byte(static_cast<uint8_t>(i))}});
    }
    std::ofstream ofs(path);
    ofs << j.dump();
}

void test_tekken_json_load_and_roundtrip() {
    test::TempDir tmp("seppia_tekken_test");
    const auto p = tmp.child("tekken.json");
    write_minimal_tekken_json(p);

    const text::Tokenizer tok = text::Tokenizer::load(tmp.path());
    SEPPIA_TEST_EQ(*tok.token_id("<s>"), 1);
    SEPPIA_TEST_EQ(*tok.token_id("</s>"), 2);
    SEPPIA_TEST_EQ(*tok.token_id("[TOOL_CALLS]"), 5);
    SEPPIA_TEST_EQ(*tok.token_id("[CALL_ID]"), 6);
    SEPPIA_TEST_EQ(*tok.token_id("[ARGS]"), 7);
    SEPPIA_TEST_EQ(*tok.token_id("[THINK]"), 34);
    SEPPIA_TEST_EQ(*tok.token_id("[/THINK]"), 35);

    const std::string sample = "Hello 123456 world! [TOOL_CALLS]fn[CALL_ID]id1[ARGS]{\"a\":1}";
    const std::vector<int32_t> ids = tok.encode(sample, true);
    SEPPIA_TEST_CHECK(!ids.empty());
    bool saw_tool_calls = false;
    bool saw_call_id = false;
    bool saw_args = false;
    for (int32_t id : ids) {
        if (id == 5) saw_tool_calls = true;
        if (id == 6) saw_call_id = true;
        if (id == 7) saw_args = true;
    }
    SEPPIA_TEST_CHECK(saw_tool_calls && saw_call_id && saw_args);
    const std::string decoded = tok.decode_lossy(ids);
    SEPPIA_TEST_EQ(decoded, sample);
}

}  // namespace

int main() {
    test_tekken_json_load_and_roundtrip();
    return 0;
}
