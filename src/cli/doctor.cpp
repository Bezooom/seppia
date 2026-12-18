#include "cli/doctor.h"

#include "cli/args.h"
#include "cli/commands.h"
#include "cli/history.h"
#include "cli/sfumato_ui.h"
#include "core/checkpoint.h"
#include "core/os.h"
#include "core/parse.h"
#include "kernels/common/l2.h"
#include "models/common/qcache.h"
#include "models/common/registry.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::cli {
namespace {

namespace fs = std::filesystem;

fs::path nearest_existing_dir(const fs::path& dir) {
    std::error_code ec;
    fs::path probe = dir.is_relative() ? fs::absolute(dir, ec) : dir;
    if (ec) probe = dir;
    ec.clear();
    while (!probe.empty() && !fs::exists(probe, ec) && probe != probe.parent_path()) {
        probe = probe.parent_path();
    }
    return (!probe.empty() && fs::is_directory(probe, ec)) ? probe : fs::path{};
}

bool probe_dir_writable(const fs::path& target) {
    if (target.empty()) return false;
    std::error_code ec;
    const fs::path probe = target / (".seppia_probe_" + std::to_string(os::process_id()));
    if (std::FILE* out = os::open_file_write(probe)) {
        std::fclose(out);
        fs::remove(probe, ec);
        return true;
    }
    return false;
}

std::uint64_t probe_dir_free_bytes(const fs::path& target) {
    if (target.empty()) return 0;
    std::error_code ec;
    const fs::space_info sp = fs::space(target, ec);
    return (ec || sp.available == static_cast<std::uintmax_t>(-1))
               ? 0ull
               : static_cast<std::uint64_t>(sp.available);
}

DoctorCacheEntry scan_cache(std::string key, std::string label, const fs::path& dir,
                            std::string_view extension) {
    DoctorCacheEntry out{};
    out.key = std::move(key);
    out.label = std::move(label);
    out.dir = dir;
    std::error_code ec;
    out.exists = fs::is_directory(dir, ec);
    const fs::path target = out.exists ? dir : nearest_existing_dir(dir);
    out.writable = probe_dir_writable(target);
    out.free_bytes = probe_dir_free_bytes(target);
    if (!out.exists) return out;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code f_ec;
        if (!it->is_regular_file(f_ec) || it->path().extension() != extension) continue;
        const std::uintmax_t raw_sz = it->file_size(f_ec);
        const std::uint64_t sz = (f_ec || raw_sz == static_cast<std::uintmax_t>(-1))
                                     ? 0ull
                                     : static_cast<std::uint64_t>(raw_sz);
        out.files.push_back({os::path_utf8(it->path().filename()), sz});
        out.total_bytes += sz;
    }
    std::sort(out.files.begin(), out.files.end(),
              [](const DoctorCacheFile& a, const DoctorCacheFile& b) { return a.name < b.name; });
    return out;
}

std::optional<fs::path> find_mmproj(const fs::path& model) {
    std::error_code ec;
    const fs::path dir = fs::is_directory(model, ec) ? model : model.parent_path();
    for (const fs::path& root : {dir, dir.parent_path()}) {
        if (root.empty()) continue;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code f_ec;
            if (!it->is_regular_file(f_ec)) continue;
            const std::string name = parse::ascii_lower(os::path_utf8(it->path().filename()));
            if (name.starts_with("mmproj") && name.ends_with(".gguf")) return it->path();
        }
        ec.clear();
    }
    return std::nullopt;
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

std::string detect_chat_template(const fs::path& dir) {
    std::error_code ec;
    if (fs::is_regular_file(dir / "chat_template.jinja", ec)) return "chat_template.jinja";
    if (fs::is_regular_file(dir / "tokenizer_config.json", ec)) {
        try {
            const auto j = nlohmann::json::parse(os::read_text(dir / "tokenizer_config.json"));
            if (j.is_object() && j.contains("chat_template") && j["chat_template"].is_string() &&
                !j["chat_template"].get_ref<const std::string&>().empty()) {
                return "tokenizer_config.json";
            }
        } catch (...) {
        }
    }
    return "builtin";
}

void probe_gpu_into(DoctorReport& r, int device) {
    r.device = device;
    try {
        const gpu::Facts f = gpu::read(device);
        r.cuda_ok = true;
        r.gpu_name = short_gpu_name(f.name.data());
        r.cc = f.cc();
        r.sms = f.sms;
        r.vram_total_bytes = f.vram_bytes;
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            r.vram_free_bytes = free_bytes;
            if (total_bytes > 0) r.vram_total_bytes = total_bytes;
        }
        r.driver_version = f.cuda_driver_version;
        r.runtime_version = f.cuda_runtime_version;
        r.has_fp8 = f.has_fp8;
        r.has_pdl = f.has_pdl;
        r.has_sm120a = f.has_block_scaled_mma;
        r.has_l2_evict_first = f.has_l2_evict_first;
        if (!f.has_l2_evict_first) r.l2_evict_first_reason = gpu::l2_hints_off_reason(f);
        r.l2_bytes = f.l2_bytes;
        r.mem_bw_gbps = f.mem_bw_gbps;
        r.support_status = gpu::pick(f, gpu::Preset::auto_pick).support == gpu::Support::tested
                               ? "supported"
                               : "untested";
    } catch (const std::exception& e) {
        r.cuda_ok = false;
        r.gpu_error = e.what();
    }
}

DoctorModelReport probe_model_path(const fs::path& path) {
    DoctorModelReport m{};
    m.requested = true;
    m.requested_path = path;
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        m.error = "not found";
        return m;
    }
    m.exists = true;
    fs::path resolved;
    try {
        resolved = checkpoint::resolve_model_path(path);
    } catch (const std::exception& e) {
        m.error = e.what();
        return m;
    }
    const fs::path abs_path = fs::absolute(resolved, ec);
    m.resolved_path = ec ? resolved : abs_path;
    const bool is_dir = fs::is_directory(resolved, ec);
    const bool is_ckpt_file = checkpoint::is_checkpoint_file(resolved);
    if (!is_dir && !is_ckpt_file) {
        m.error = "expected model directory or checkpoint file (.gguf, .safetensors, .seppia, .basalt)";
        return m;
    }
    bool is_primary_gguf = false;
    try {
        is_primary_gguf = static_cast<bool>(checkpoint::open_primary_gguf(resolved));
    } catch (const std::exception& e) {
        m.error = e.what();
        return m;
    }
    m.is_gguf = is_primary_gguf;
    if (!m.is_gguf) {
        const fs::path meta_dir = is_dir ? resolved : resolved.parent_path();
        m.has_config = checkpoint::read_optional_meta_text(resolved, "config.json").has_value() ||
                       checkpoint::read_optional_meta_text(resolved, "params.json").has_value();
        const bool has_tok_json =
            checkpoint::read_optional_meta_text(resolved, "tokenizer.json").has_value();
        const bool has_tekken =
            checkpoint::read_optional_meta_text(resolved, "tekken.json").has_value();
        const bool has_tiktoken =
            checkpoint::read_optional_meta_text(resolved, "tiktoken.model").has_value();
        m.has_tokenizer = has_tok_json || has_tekken || has_tiktoken;
        m.tokenizer = has_tok_json ? "tokenizer.json"
                    : (has_tekken ? "tekken.json" : (has_tiktoken ? "tiktoken.model" : "missing"));
        m.chat_template = detect_chat_template(meta_dir);
        const bool mtp_sidecar = fs::is_regular_file(meta_dir / "mtp.safetensors", ec);
        const bool mtp_inline = !mtp_sidecar && has_shard_mtp(meta_dir);
        m.has_mtp = mtp_sidecar || mtp_inline;
        m.mtp = mtp_sidecar ? "mtp.safetensors" : (mtp_inline ? "native" : "none");
        if (!m.has_config) {
            m.error = "missing config.json / params.json";
        } else if (!m.has_tokenizer) {
            m.error = "missing tokenizer.json / tekken.json / tiktoken.model";
        }
    }
    if (m.error.empty()) {
        try {
            const models::DetectedModel det = models::detect_model(resolved);
            const models::Family* fam = models::find_family(det.family);
            m.family = fam != nullptr ? std::string(fam->name) : det.arch_name;
            m.ok = true;
        } catch (const std::exception& e) {
            m.error = e.what();
        }
    }
    const auto find_sidecar = [&](auto fn) -> fs::path {
        if (auto p = fn(resolved)) return *p;
        if (resolved != path) {
            if (auto p = fn(path)) return *p;
        }
        return {};
    };
    m.dflash2_path = find_sidecar(find_dflash2);
    m.mmproj_path = find_sidecar(find_mmproj);
    m.ple_env = os::env_var("SEPPIA_PLE_PATH");
    return m;
}

DoctorHistoryReport probe_history() {
    DoctorHistoryReport h{};
    std::error_code ec;
    h.opencode_dir = history::opencode_root();
    h.has_opencode_db = fs::is_regular_file(h.opencode_dir / "opencode.db", ec);
    h.has_opencode_storage = fs::is_directory(h.opencode_dir / "storage" / "part", ec);
    h.sqlite_ok = history::sqlite_available();
    h.claude_dir = history::claude_root();
    h.has_claude = fs::is_directory(h.claude_dir, ec);
    if (const std::string corpus = os::env_var("SEPPIA_SUFFIX_CORPUS"); !corpus.empty()) {
        h.suffix_corpus_env = os::path_from_utf8(corpus);
        h.has_suffix_corpus_env = fs::is_regular_file(h.suffix_corpus_env, ec);
    }
    return h;
}

}

DoctorReport collect_doctor_report(int device, const fs::path& model_path) {
    DoctorReport r{};
    r.version = std::string(k_version);
    r.build = BuildInfo::from(kernels::l2::cuda_toolkit_version(), kernels::l2::hints_enabled());
#if defined(SEPPIA_HAS_SM120A) || defined(SEPPIA_HAS_SM120F)
    r.has_sm120a_build = true;
#endif
    probe_gpu_into(r, device);
    r.ram_total_bytes = os::ram_total_bytes();
    r.ram_avail_bytes = os::ram_available_bytes();
    if (!model_path.empty()) r.model = probe_model_path(model_path);
    r.caches.push_back(scan_cache("kv_disk", "kv disk", default_kv_disk_dir(), ".kv"));
    r.caches.push_back(scan_cache("qcache", "qcache", qcache::default_dir(), ".qcache"));
    r.caches.push_back(scan_cache("suffix", "suffix", os::home_dir() / ".cache" / "seppia", ".bin"));
    r.history = probe_history();
    return r;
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

    const DoctorReport report =
        collect_doctor_report(f.device, f.model.empty() ? fs::path{} : os::path_from_utf8(f.model));
    const std::string out =
        f.json_out ? (to_json(report).dump(2) + "\n") : format_doctor_text(report, has_colour());
    std::fwrite(out.data(), 1, out.size(), stdout);
    return report.is_healthy() ? 0 : 1;
}

}
