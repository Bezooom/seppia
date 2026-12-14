#include "cli/doctor.h"

#include "cli/args.h"
#include "cli/commands.h"
#include "cli/history.h"
#include "core/os.h"
#include "core/parse.h"
#include "kernels/common/l2.h"
#include "models/common/qcache.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace seppia::cli {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_listed_files = 5;

std::string format_gib(std::uintmax_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / static_cast<double>(1ull << 30));
    return buf;
}

void print_row(const char* label, const std::string& value, bool ok = true) {
    std::printf("  %-14s %s %s\n", label, ok ? "ok  " : "--  ", value.c_str());
}

struct Listing {
    std::vector<std::pair<fs::path, std::uintmax_t>> files;
    std::uintmax_t bytes = 0;
};

Listing list_files(const fs::path& dir, std::string_view extension) {
    Listing out;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return out;
    auto visit = [&](const fs::directory_entry& e) {
        if (!e.is_regular_file(ec) || e.path().extension() != extension) return;
        const std::uintmax_t sz = e.file_size(ec);
        out.files.emplace_back(e.path(), sz);
        out.bytes += sz;
    };
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) visit(*it);
    std::sort(out.files.begin(), out.files.end());
    return out;
}

void print_listing(const char* label, const fs::path& dir, const Listing& l) {
    print_row(label, dir.string() + "  " + std::to_string(l.files.size()) + " files, " + format_gib(l.bytes),
        !l.files.empty());
    for (std::size_t i = 0; i < l.files.size() && i < k_listed_files; ++i) {
        std::printf("  %-14s      %s (%.1f MiB)\n", "", l.files[i].first.filename().string().c_str(),
                    static_cast<double>(l.files[i].second) / (1024.0 * 1024.0));
    }
}

std::optional<fs::path> find_mmproj(const fs::path& model) {
    std::error_code ec;
    const fs::path dir = fs::is_directory(model, ec) ? model : model.parent_path();
    for (const fs::path& root : {dir, dir.parent_path()}) {
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string name = parse::ascii_lower(it->path().filename().string());
            if (name.starts_with("mmproj") && name.ends_with(".gguf")) return it->path();
        }
        ec.clear();
    }
    return std::nullopt;
}

struct GpuProbe {
    bool ok = false;
    gpu::Facts facts{};
    std::string error;
};

GpuProbe probe_gpu(int device) {
    GpuProbe out;
    try {
        out.facts = gpu::read(device);
        out.ok = true;
    } catch (const std::exception& e) {
        out.error = e.what();
    }
    return out;
}

void print_build(const BuildInfo& build) {
    std::printf("build\n");
    print_row("cuda_toolkit", build.cuda_toolkit.empty() ? "unknown" : build.cuda_toolkit, !build.cuda_toolkit.empty());
    print_row("l2_hints", build.l2_status(), build.l2_hints);
}

void print_gpu(int device, const GpuProbe& probe) {
    std::printf("gpu\n");
    if (!probe.ok) {
        print_row("device", probe.error, false);
        return;
    }
    const gpu::Facts& f = probe.facts;
    print_row("device", std::to_string(device) + "  " + std::string(f.name.data()) + "  sm_" +
                      std::to_string(f.cc_major) + std::to_string(f.cc_minor) + "  " +
                      std::to_string(f.sms) + " SMs  " + format_gib(f.vram_bytes));
    print_row("cuda", "runtime " + std::to_string(f.cuda_runtime_version) + "  driver " +
                    std::to_string(f.cuda_driver_version));
    print_row("l2_hints", f.has_l2_evict_first ? "on" : ("off (" + gpu::l2_hints_off_reason(f) + ")"),
              f.has_l2_evict_first);
}

nlohmann::ordered_json gpu_probe_json(int device, const GpuProbe& probe) {
    if (!probe.ok) {
        return {
            {"ok", false},
            {"device", device},
            {"error", probe.error},
        };
    }
    const gpu::Facts& f = probe.facts;
    nlohmann::ordered_json out = {
        {"ok", true},
        {"device", device},
        {"name", std::string(f.name.data())},
        {"cc", f.cc()},
        {"sms", f.sms},
        {"vram_bytes", f.vram_bytes},
        {"cuda_runtime_version", f.cuda_runtime_version},
        {"cuda_driver_version", f.cuda_driver_version},
        {"has_l2_evict_first", f.has_l2_evict_first},
    };
    if (!f.has_l2_evict_first) out["l2_evict_first_reason"] = gpu::l2_hints_off_reason(f);
    return out;
}

bool has_shard_mtp(const fs::path& dir) {
    std::error_code ec;
    const fs::path index = dir / "model.safetensors.index.json";
    if (!fs::is_regular_file(index, ec)) return false;
    try {
        const nlohmann::json j = nlohmann::json::parse(os::read_text(index));
        const auto it = j.find("weight_map");
        if (it == j.end() || !it->is_object()) return false;
        for (const auto& [name, shard] : it->items()) {
            (void)shard;
            if (name.starts_with("mtp.") || name.starts_with("model.mtp.")) return true;
        }
    } catch (...) {
    }
    return false;
}

void check_model(const std::string& model) {
    std::printf("model\n");
    std::error_code ec;
    const fs::path path(model);
    if (!fs::exists(path, ec)) {
        print_row("path", model + " not found", false);
        return;
    }
    const bool gguf = parse::ascii_lower(path.extension().string()) == ".gguf";
    print_row("path", fs::absolute(path, ec).string() + (gguf ? "  (gguf)" : "  (safetensors)"));
    if (!gguf) {
        print_row("config", "config.json", fs::is_regular_file(path / "config.json", ec));
        const bool has_tok_json = fs::is_regular_file(path / "tokenizer.json", ec);
        const bool has_tiktoken = fs::is_regular_file(path / "tiktoken.model", ec);
        print_row("tokenizer",
                  has_tok_json ? "tokenizer.json"
                               : (has_tiktoken ? "tiktoken.model" : "tokenizer.json / tiktoken.model"),
                  has_tok_json || has_tiktoken);
        const bool has_jinja = fs::is_regular_file(path / "chat_template.jinja", ec);
        bool has_cfg_template = false;
        if (!has_jinja && fs::is_regular_file(path / "tokenizer_config.json", ec)) {
            try {
                const auto j = nlohmann::json::parse(os::read_text(path / "tokenizer_config.json"));
                has_cfg_template = j.is_object() && j.contains("chat_template") &&
                                   j["chat_template"].is_string() &&
                                   !j["chat_template"].get_ref<const std::string&>().empty();
            } catch (...) {
            }
        }
        print_row("template",
                  has_jinja ? "chat_template.jinja"
                            : (has_cfg_template ? "tokenizer_config.json"
                                                : "builtin dialect fallback (no chat_template.jinja)"),
                  true);
        const bool mtp_sidecar = fs::is_regular_file(path / "mtp.safetensors", ec);
        const bool mtp_inline = !mtp_sidecar && has_shard_mtp(path);
        print_row("mtp",
                  mtp_sidecar ? "mtp.safetensors"
                              : (mtp_inline ? "in main shards (native MTP)"
                                            : "none (optional; mtp.safetensors or main shards)"),
                  mtp_sidecar || mtp_inline);
    }
    const std::optional<fs::path> dflash2 = find_dflash2(path);
    print_row("dflash2", dflash2 ? dflash2->string() : "none (looked for <MODEL>/dflash2 and <MODEL>-DFlash2)",
        dflash2.has_value());
    const std::optional<fs::path> mmproj = find_mmproj(path);
    print_row("mmproj", mmproj ? mmproj->string() : "none (vision sidecar optional)", mmproj.has_value());
    const std::string ple = os::env_var("SEPPIA_PLE_PATH");
    print_row("ple", ple.empty() ? "built into checkpoint (override with --ple-path)" : ple);
}

void check_caches() {
    std::printf("caches\n");
    const fs::path kv_dir = default_kv_disk_dir();
    print_listing("kv disk", kv_dir, list_files(kv_dir, ".kv"));
    const fs::path qdir = qcache::default_dir();
    print_listing("qcache", qdir, list_files(qdir, ".qcache"));
    const fs::path suffix_dir = os::home_dir() / ".cache" / "seppia";
    print_listing("suffix", suffix_dir, list_files(suffix_dir, ".bin"));
    if (const std::string corpus = os::env_var("SEPPIA_SUFFIX_CORPUS"); !corpus.empty()) {
        std::error_code ec;
        print_row("corpus env", corpus, fs::is_regular_file(corpus, ec));
    }
}

void check_history() {
    std::printf("agent history (seppia suffix-build --from ...)\n");
    std::error_code ec;
    const fs::path oc = history::opencode_root();
    const bool has_db = fs::is_regular_file(oc / "opencode.db", ec);
    const bool has_storage = fs::is_directory(oc / "storage" / "part", ec);
    print_row("opencode", oc.string() + (has_db ? "  opencode.db" : "") + (has_storage ? "  storage/" : "") +
                        (has_db && !history::sqlite_available() ? "  (libsqlite3 not loadable)" : ""),
        has_db || has_storage);
    const fs::path claude = history::claude_root();
    print_row("claude", claude.string(), fs::is_directory(claude, ec));
}

}

int doctor(int argc, char** argv) {
    DoctorFlags f;
    ArgParser ap("seppia doctor", "Check build metadata, GPU, model sidecars, KV disk cache, and suffix corpora.");
    add_flags(ap, f);
    ap.parse(argc, argv);

    try {
        check_flags(f);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "seppia doctor: error: %s\n", e.what());
        return 2;
    }

    const BuildInfo build = BuildInfo::from(kernels::l2::cuda_toolkit_version(), kernels::l2::hints_enabled());
    const GpuProbe gpu = probe_gpu(f.device);

    if (f.json_out) {
        nlohmann::ordered_json doc = {
            {"version", std::string(k_version)},
            {"build", build.to_json()},
            {"gpu", gpu_probe_json(f.device, gpu)},
        };
        const std::string dumped = doc.dump(2);
        std::printf("%s\n", dumped.c_str());
        return 0;
    }

    std::printf("seppia v%s\n", std::string(k_version).c_str());
    print_build(build);
    print_gpu(f.device, gpu);
    if (!f.model.empty()) check_model(f.model);
    check_caches();
    check_history();
    return 0;
}

}
