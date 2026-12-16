#include "core/os.h"
#include "models/common/registry.h"
#include "seppia/engine.h"
#include "serve/router.h"
#include "test_support.h"
#include "text/chat.h"

#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace seppia;

void test_live_model_router_hotswap() {
    const char* m1 = std::getenv("SEPPIA_HOTSWAP_MODEL_A");
    const char* m2 = std::getenv("SEPPIA_HOTSWAP_MODEL_B");
    if (m1 == nullptr || m2 == nullptr || *m1 == '\0' || *m2 == '\0') {
        SEPPIA_TEST_SKIP("set SEPPIA_HOTSWAP_MODEL_A and SEPPIA_HOTSWAP_MODEL_B to run");
    }

    serve::ModelSpec spec_a;
    spec_a.id = "hotswap-a";
    spec_a.engine_options.model_path = os::path_from_utf8(m1);
    spec_a.device_indices = {0};

    serve::ModelSpec spec_b;
    spec_b.id = "hotswap-b";
    spec_b.engine_options.model_path = os::path_from_utf8(m2);
    spec_b.device_indices = {0};

    serve::RouterOptions opts;
    opts.max_loaded_models = 1;
    opts.queue_timeout_s = 60.0;

    serve::ModelRouter router({spec_a, spec_b}, opts, [](const serve::ModelSpec& spec) {
        auto eng = open_engine(spec.engine_options);
        auto fmt = models::load_chat_format(spec.engine_options.model_path);
        return serve::LoadedModel{std::move(eng), std::move(fmt)};
    });

    SEPPIA_TEST_CHECK(router.load("hotswap-a").ok());
    SEPPIA_TEST_CHECK(router.is_ready("hotswap-a"));
    SEPPIA_TEST_CHECK(router.load("hotswap-b").ok());
    SEPPIA_TEST_CHECK(router.is_ready("hotswap-b"));
    SEPPIA_TEST_CHECK(!router.is_ready("hotswap-a"));
    SEPPIA_TEST_CHECK(router.unload("hotswap-b").ok());
}

}  // namespace

int main() {
    return seppia::test::run("model_router_hotswap", [] { test_live_model_router_hotswap(); });
}
