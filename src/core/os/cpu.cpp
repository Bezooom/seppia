#include "core/os.h"

#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace seppia::os {
namespace {

#if defined(__x86_64__) || defined(_M_X64)
void query_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t (&regs)[4]) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    int raw[4] = {};
    __cpuidex(raw, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i = 0; i < 4; ++i) regs[i] = static_cast<uint32_t>(raw[i]);
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

uint64_t read_xcr0() noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv(0);
#else
    uint32_t eax = 0;
    uint32_t edx = 0;
    asm volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

CpuFeatures detect_cpu_features_uncached() noexcept {
    CpuFeatures f{};
    uint32_t r0[4] = {};
    query_cpuid(0, 0, r0);
    const uint32_t max_leaf = r0[0];
    if (max_leaf < 1u) return f;

    uint32_t r1[4] = {};
    query_cpuid(1, 0, r1);
    const bool has_osxsave = (r1[2] & (1u << 27)) != 0u;
    const bool has_avx = (r1[2] & (1u << 28)) != 0u;
    if (!has_osxsave || !has_avx) return f;

    const uint64_t xcr0 = read_xcr0();
    const bool has_ymm_state = (xcr0 & 0x6ULL) == 0x6ULL;
    const bool has_zmm_state = (xcr0 & 0xE6ULL) == 0xE6ULL;
    if (!has_ymm_state) return f;

    f.has_fma = (r1[2] & (1u << 12)) != 0u;
    f.has_f16c = (r1[2] & (1u << 29)) != 0u;
    if (max_leaf < 7u) return f;

    uint32_t r7[4] = {};
    query_cpuid(7, 0, r7);
    f.has_avx2 = (r7[1] & (1u << 5)) != 0u;
    if (has_zmm_state) {
        f.has_avx512f = (r7[1] & (1u << 16)) != 0u;
        f.has_avx512dq = (r7[1] & (1u << 17)) != 0u;
        f.has_avx512bw = (r7[1] & (1u << 30)) != 0u;
        f.has_avx512vl = (r7[1] & (1u << 31)) != 0u;
        f.has_avx512_vbmi = (r7[2] & (1u << 1)) != 0u;
        f.has_avx512_vnni = (r7[2] & (1u << 11)) != 0u;
        if (f.has_avx512f && r7[0] >= 1u) {
            uint32_t r7_1[4] = {};
            query_cpuid(7, 1, r7_1);
            f.has_avx512_bf16 = (r7_1[0] & (1u << 5)) != 0u;
        }
    }
    return f;
}
#else
CpuFeatures detect_cpu_features_uncached() noexcept { return {}; }
#endif

#if defined(__linux__)
namespace fs = std::filesystem;

std::optional<int64_t> parse_i64_sv(std::string_view sv) noexcept {
    sv = parse::trim_ascii(sv);
    if (sv.empty()) return std::nullopt;
    int64_t val = 0;
    const char* end = sv.data() + sv.size();
    const auto [ptr, ec] = std::from_chars(sv.data(), end, val);
    if (ec != std::errc{} || ptr != end) return std::nullopt;
    return val;
}

std::optional<std::string> read_first_line(const fs::path& path) noexcept {
    try {
        std::ifstream in(path);
        std::string line;
        if (!std::getline(in, line)) return std::nullopt;
        return line;
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<int> read_sysfs_int(const fs::path& path) noexcept {
    const auto line = read_first_line(path);
    if (!line.has_value()) return std::nullopt;
    const auto v = parse_i64_sv(*line);
    if (!v.has_value() || *v < std::numeric_limits<int>::min() ||
        *v > std::numeric_limits<int>::max()) {
        return std::nullopt;
    }
    return static_cast<int>(*v);
}

std::set<int> parse_cpu_list(std::string_view text) noexcept {
    std::set<int> out;
    text = parse::trim_ascii(text);
    while (!text.empty()) {
        const std::size_t comma = text.find(',');
        const std::string_view token =
            (comma == std::string_view::npos) ? text : text.substr(0, comma);
        const std::size_t dash = token.find('-');
        if (dash == std::string_view::npos) {
            if (const auto id = parse_i64_sv(token); id.has_value() && *id >= 0 && *id < 65536) {
                out.insert(static_cast<int>(*id));
            }
        } else {
            const auto lo = parse_i64_sv(token.substr(0, dash));
            const auto hi = parse_i64_sv(token.substr(dash + 1));
            if (lo.has_value() && hi.has_value() && *lo >= 0 && *hi >= *lo && *hi < 65536) {
                for (int64_t i = *lo; i <= *hi; ++i) out.insert(static_cast<int>(i));
            }
        }
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
    }
    return out;
}

bool cgroup_has_controller(std::string_view controllers, std::string_view wanted) noexcept {
    for (std::size_t pos = 0; pos <= controllers.size();) {
        const std::size_t next = controllers.find(',', pos);
        const std::size_t len =
            (next == std::string_view::npos) ? (controllers.size() - pos) : (next - pos);
        if (controllers.substr(pos, len) == wanted) return true;
        if (next == std::string_view::npos) break;
        pos = next + 1;
    }
    return false;
}

int read_cgroup_cpu_quota_linux() noexcept {
    try {
        std::ifstream proc_cg(fs::path("/proc/self/cgroup"));
        if (!proc_cg) return 0;
        std::string v2_rel;
        std::string v1_rel;
        for (std::string line; std::getline(proc_cg, line);) {
            const std::size_t c1 = line.find(':');
            if (c1 == std::string::npos) continue;
            const std::size_t c2 = line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            const std::string_view controllers =
                std::string_view(line).substr(c1 + 1, c2 - c1 - 1);
            const std::string_view rel = parse::trim_ascii(std::string_view(line).substr(c2 + 1));
            if (controllers.empty()) {
                v2_rel = std::string(rel);
            } else if (cgroup_has_controller(controllers, "cpu")) {
                v1_rel = std::string(rel);
            }
        }

        int best_quota = 0;
        auto apply_quota = [&](int64_t quota, int64_t period) noexcept {
            if (quota <= 0 || period <= 0) return;
            const int capped = static_cast<int>(std::max<int64_t>(1, quota / period));
            best_quota = (best_quota == 0) ? capped : std::min(best_quota, capped);
        };

        if (!v2_rel.empty()) {
            const fs::path root("/sys/fs/cgroup");
            std::string rel = v2_rel;
            while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());
            fs::path cur = rel.empty() ? root : (root / path_from_utf8(rel));
            for (int depth = 0; depth < 64; ++depth) {
                if (const auto line = read_first_line(cur / "cpu.max"); line.has_value()) {
                    const std::string_view sv = parse::trim_ascii(*line);
                    const std::size_t sp = sv.find_first_of(" \t");
                    if (sp != std::string_view::npos) {
                        const std::string_view q_tok = sv.substr(0, sp);
                        const std::string_view p_tok = parse::trim_ascii(sv.substr(sp + 1));
                        if (q_tok != "max") {
                            const auto q = parse_i64_sv(q_tok);
                            const auto p = parse_i64_sv(p_tok);
                            if (q.has_value() && p.has_value()) apply_quota(*q, *p);
                        }
                    }
                }
                if (cur == root || !cur.has_parent_path()) break;
                cur = cur.parent_path();
            }
        }
        if (best_quota == 0 && !v1_rel.empty()) {
            const fs::path root("/sys/fs/cgroup/cpu");
            std::string rel = v1_rel;
            while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());
            fs::path cur = rel.empty() ? root : (root / path_from_utf8(rel));
            for (int depth = 0; depth < 64; ++depth) {
                const auto q = read_sysfs_int(cur / "cpu.cfs_quota_us");
                const auto p = read_sysfs_int(cur / "cpu.cfs_period_us");
                if (q.has_value() && p.has_value()) apply_quota(*q, *p);
                if (cur == root || !cur.has_parent_path()) break;
                cur = cur.parent_path();
            }
        }
        return best_quota;
    } catch (...) {
        return 0;
    }
}

std::size_t parse_cache_size_bytes(std::string_view sv) noexcept {
    sv = parse::trim_ascii(sv);
    if (sv.empty()) return 0;
    uint64_t val = 0;
    const char* end = sv.data() + sv.size();
    const auto [ptr, ec] = std::from_chars(sv.data(), end, val);
    if (ec != std::errc{} || ptr == sv.data() || val == 0) return 0;
    std::size_t shift = 0;
    if (ptr < end) {
        const char unit = static_cast<char>(std::toupper(static_cast<unsigned char>(*ptr)));
        if (unit == 'K') shift = 10;
        else if (unit == 'M') shift = 20;
        else if (unit == 'G') shift = 30;
        else if (unit != 'B') return 0;
    }
    if (shift >= sizeof(std::size_t) * 8 ||
        val > (std::numeric_limits<std::size_t>::max() >> shift)) {
        return 0;
    }
    return static_cast<std::size_t>(val) << shift;
}

void read_cpu_l3_info_linux(const fs::path& cpu_dir, int numa_node, std::string& l3_key_out,
                            std::size_t& l3_size_out) noexcept {
    l3_key_out = std::to_string(numa_node) + ":all";
    l3_size_out = 0;

    auto try_cache_dir = [&](const fs::path& idx_dir) noexcept -> bool {
        if (const auto lvl = read_sysfs_int(idx_dir / "level"); lvl.has_value() && *lvl != 3) {
            return false;
        }
        const auto shared = read_first_line(idx_dir / "shared_cpu_list");
        if (!shared.has_value()) return false;
        l3_key_out = std::to_string(numa_node) + ":" + std::string(parse::trim_ascii(*shared));
        if (const auto sz = read_first_line(idx_dir / "size"); sz.has_value()) {
            l3_size_out = parse_cache_size_bytes(*sz);
        }
        return true;
    };

    if (try_cache_dir(cpu_dir / "cache/index3")) return;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(cpu_dir / "cache", ec)) {
        if (ec) break;
        const std::string name = path_utf8(entry.path().filename());
        if (name.starts_with("index") && name != "index3") {
            if (try_cache_dir(entry.path())) return;
        }
    }
}

int read_cpu_numa_node_linux(const fs::path& cpu_dir) noexcept {
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(cpu_dir, ec)) {
        if (ec) break;
        const std::string name = path_utf8(entry.path().filename());
        if (name.size() > 4 && name.starts_with("node") &&
            std::isdigit(static_cast<unsigned char>(name[4])) != 0) {
            if (const auto id = parse_i64_sv(std::string_view(name).substr(4));
                id.has_value() && *id >= 0) {
                return static_cast<int>(*id);
            }
        }
    }
    return 0;
}

CpuTopology probe_cpu_topology_linux() noexcept {
    CpuTopology topo{};
    try {
        cpu_set_t allowed{};
        CPU_ZERO(&allowed);
        const bool has_affinity = (::sched_getaffinity(0, sizeof(allowed), &allowed) == 0);

        std::set<int> perf_cpu_set;
        std::set<int> eff_cpu_set;
        if (const auto p_line = read_first_line(fs::path("/sys/devices/cpu_core/cpus"));
            p_line.has_value()) {
            perf_cpu_set = parse_cpu_list(*p_line);
        }
        if (const auto e_line = read_first_line(fs::path("/sys/devices/cpu_atom/cpus"));
            e_line.has_value()) {
            eff_cpu_set = parse_cpu_list(*e_line);
        }

        struct CoreInfo {
            int representative_cpu = -1;
            int allowed_cpu = -1;
            int numa_node = 0;
            std::string l3_key;
            std::size_t l3_size_bytes = 0;
            bool is_perf = false;
            bool is_eff = false;
        };

        std::map<std::pair<int, int>, CoreInfo> cores;
        std::set<int> numa_nodes;
        int logical_count = 0;

        const fs::path cpu_root("/sys/devices/system/cpu");
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(cpu_root, ec)) {
            if (ec) break;
            const std::string name = path_utf8(entry.path().filename());
            if (name.size() <= 3 || !name.starts_with("cpu") ||
                std::isdigit(static_cast<unsigned char>(name[3])) == 0) {
                continue;
            }
            const auto id_opt = parse_i64_sv(std::string_view(name).substr(3));
            if (!id_opt.has_value() || *id_opt < 0 || *id_opt >= CPU_SETSIZE) continue;
            const int cpu_id = static_cast<int>(*id_opt);
            if (const auto online = read_sysfs_int(entry.path() / "online");
                online.has_value() && *online == 0) {
                continue;
            }
            ++logical_count;

            const int pkg_id =
                read_sysfs_int(entry.path() / "topology/physical_package_id").value_or(0);
            const int core_id =
                read_sysfs_int(entry.path() / "topology/core_id").value_or(cpu_id);
            const int numa_node = read_cpu_numa_node_linux(entry.path());
            numa_nodes.insert(numa_node);

            std::string l3_key;
            std::size_t l3_size_bytes = 0;
            read_cpu_l3_info_linux(entry.path(), numa_node, l3_key, l3_size_bytes);

            const bool is_allowed = !has_affinity || (CPU_ISSET(cpu_id, &allowed) != 0);
            CoreInfo& ci = cores[{pkg_id, core_id}];
            if (ci.representative_cpu < 0 || cpu_id < ci.representative_cpu) {
                ci.representative_cpu = cpu_id;
                ci.numa_node = numa_node;
                ci.l3_key = l3_key;
                ci.l3_size_bytes = l3_size_bytes;
            } else if (ci.l3_size_bytes == 0 && l3_size_bytes > 0) {
                ci.l3_size_bytes = l3_size_bytes;
            }
            if (is_allowed && (ci.allowed_cpu < 0 || cpu_id < ci.allowed_cpu)) {
                ci.allowed_cpu = cpu_id;
            }
            if (perf_cpu_set.contains(cpu_id)) ci.is_perf = true;
            if (eff_cpu_set.contains(cpu_id)) ci.is_eff = true;
        }

        if (logical_count <= 0 || cores.empty()) {
            const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            topo.logical_cpus = hw;
            topo.physical_cores = hw;
            topo.usable_physical_cores = hw;
            topo.numa_node_count = 1;
            CpuL3Group grp{};
            grp.numa_node = 0;
            for (int i = 0; i < hw; ++i) grp.physical_cpu_ids.push_back(i);
            topo.l3_groups.push_back(std::move(grp));
            return topo;
        }

        std::map<std::string, CpuL3Group> l3_map;
        int usable_cores = 0;
        int perf_cores = 0;
        int eff_cores = 0;
        for (const auto& [key, ci] : cores) {
            (void)key;
            const int chosen_cpu = ci.allowed_cpu >= 0 ? ci.allowed_cpu : ci.representative_cpu;
            if (ci.allowed_cpu >= 0) {
                ++usable_cores;
                if (ci.is_perf) ++perf_cores;
                if (ci.is_eff) ++eff_cores;
                CpuL3Group& grp = l3_map[ci.l3_key];
                grp.numa_node = ci.numa_node;
                grp.l3_size_bytes = std::max(grp.l3_size_bytes, ci.l3_size_bytes);
                grp.physical_cpu_ids.push_back(chosen_cpu);
            }
        }

        topo.logical_cpus = logical_count;
        topo.physical_cores = static_cast<int>(cores.size());
        topo.cgroup_cpu_quota = read_cgroup_cpu_quota_linux();
        topo.usable_physical_cores = std::max(1, usable_cores);
        if (topo.cgroup_cpu_quota > 0) {
            topo.usable_physical_cores =
                std::max(1, std::min(topo.usable_physical_cores, topo.cgroup_cpu_quota));
        }
        if (perf_cores > 0 && eff_cores > 0) {
            topo.perf_cores = perf_cores;
            topo.eff_cores = eff_cores;
        }
        topo.numa_node_count = std::max(1, static_cast<int>(numa_nodes.size()));
        for (auto& [k, grp] : l3_map) {
            (void)k;
            std::sort(grp.physical_cpu_ids.begin(), grp.physical_cpu_ids.end());
            if (!grp.physical_cpu_ids.empty()) topo.l3_groups.push_back(std::move(grp));
        }
        std::sort(topo.l3_groups.begin(), topo.l3_groups.end(),
                  [](const CpuL3Group& a, const CpuL3Group& b) {
                      if (a.numa_node != b.numa_node) return a.numa_node < b.numa_node;
                      return a.physical_cpu_ids.front() < b.physical_cpu_ids.front();
                  });
        return topo;
    } catch (...) {
        return topo;
    }
}
#endif

#if defined(_WIN32)
int first_set_bit(KAFFINITY mask) noexcept {
    for (int bit = 0; bit < 64; ++bit) {
        if ((mask & (KAFFINITY{1} << bit)) != 0) return bit;
    }
    return -1;
}

CpuTopology probe_cpu_topology_windows() noexcept {
    CpuTopology topo{};
    try {
        DWORD len = 0;
        (void)GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
        if (len == 0) {
            const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            topo.logical_cpus = hw;
            topo.physical_cores = hw;
            topo.usable_physical_cores = hw;
            return topo;
        }
        std::vector<std::byte> buf(len);
        if (!GetLogicalProcessorInformationEx(
                RelationAll, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            topo.logical_cpus = hw;
            topo.physical_cores = hw;
            topo.usable_physical_cores = hw;
            return topo;
        }

        struct CoreRec {
            int encoded_cpu = 0;
            uint8_t efficiency_class = 0;
            int numa_node = 0;
            int logical_count = 1;
        };
        std::vector<CoreRec> core_recs;
        std::map<int, int> cpu_to_numa;
        std::set<int> numa_nodes;
        struct WinL3Mask {
            std::size_t size_bytes = 0;
            std::set<int> members;
        };
        std::vector<WinL3Mask> l3_masks;

        std::size_t off = 0;
        while (off < len) {
            const auto* rec =
                reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
            if (rec->Size == 0) break;
            if (rec->Relationship == RelationNumaNode) {
                const int node = static_cast<int>(rec->NumaNode.NodeNumber);
                numa_nodes.insert(node);
                const int grp = static_cast<int>(rec->NumaNode.GroupMask.Group);
                const KAFFINITY mask = rec->NumaNode.GroupMask.Mask;
                for (int bit = 0; bit < 64; ++bit) {
                    if ((mask & (KAFFINITY{1} << bit)) != 0) {
                        cpu_to_numa[grp * 64 + bit] = node;
                    }
                }
            } else if (rec->Relationship == RelationCache && rec->Cache.Level == 3) {
                std::set<int> members;
                const int grp = static_cast<int>(rec->Cache.GroupMask.Group);
                const KAFFINITY mask = rec->Cache.GroupMask.Mask;
                for (int bit = 0; bit < 64; ++bit) {
                    if ((mask & (KAFFINITY{1} << bit)) != 0) members.insert(grp * 64 + bit);
                }
                if (!members.empty()) {
                    l3_masks.push_back(WinL3Mask{static_cast<std::size_t>(rec->Cache.CacheSize),
                                                 std::move(members)});
                }
            } else if (rec->Relationship == RelationProcessorCore &&
                       rec->Processor.GroupCount > 0) {
                const GROUP_AFFINITY& ga = rec->Processor.GroupMask[0];
                const int bit = first_set_bit(ga.Mask);
                if (bit >= 0) {
                    int bits = 0;
                    for (int b = 0; b < 64; ++b) {
                        if ((ga.Mask & (KAFFINITY{1} << b)) != 0) ++bits;
                    }
                    CoreRec cr{};
                    cr.encoded_cpu = static_cast<int>(ga.Group) * 64 + bit;
                    cr.efficiency_class = rec->Processor.EfficiencyClass;
                    cr.logical_count = std::max(1, bits);
                    core_recs.push_back(cr);
                }
            }
            off += rec->Size;
        }

        if (core_recs.empty()) {
            const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            topo.logical_cpus = hw;
            topo.physical_cores = hw;
            topo.usable_physical_cores = hw;
            return topo;
        }

        int logical_total = 0;
        uint8_t min_eff = 255;
        uint8_t max_eff = 0;
        for (CoreRec& cr : core_recs) {
            logical_total += cr.logical_count;
            min_eff = std::min(min_eff, cr.efficiency_class);
            max_eff = std::max(max_eff, cr.efficiency_class);
            if (const auto it = cpu_to_numa.find(cr.encoded_cpu); it != cpu_to_numa.end()) {
                cr.numa_node = it->second;
            }
        }
        topo.logical_cpus = std::max(1, logical_total);
        topo.physical_cores = static_cast<int>(core_recs.size());
        topo.usable_physical_cores = topo.physical_cores;
        topo.numa_node_count = std::max(1, static_cast<int>(numa_nodes.size()));
        if (max_eff > min_eff) {
            for (const CoreRec& cr : core_recs) {
                if (cr.efficiency_class == max_eff) ++topo.perf_cores;
                else ++topo.eff_cores;
            }
        }

        if (!l3_masks.empty()) {
            for (const WinL3Mask& entry : l3_masks) {
                CpuL3Group out{};
                out.l3_size_bytes = entry.size_bytes;
                bool has_node = false;
                for (const CoreRec& cr : core_recs) {
                    if (entry.members.contains(cr.encoded_cpu)) {
                        if (!has_node) {
                            out.numa_node = cr.numa_node;
                            has_node = true;
                        }
                        out.physical_cpu_ids.push_back(cr.encoded_cpu);
                    }
                }
                if (!out.physical_cpu_ids.empty()) {
                    std::sort(out.physical_cpu_ids.begin(), out.physical_cpu_ids.end());
                    topo.l3_groups.push_back(std::move(out));
                }
            }
        }
        if (topo.l3_groups.empty()) {
            std::map<int, CpuL3Group> by_node;
            for (const CoreRec& cr : core_recs) {
                CpuL3Group& g = by_node[cr.numa_node];
                g.numa_node = cr.numa_node;
                g.physical_cpu_ids.push_back(cr.encoded_cpu);
            }
            for (auto& [node, g] : by_node) {
                (void)node;
                std::sort(g.physical_cpu_ids.begin(), g.physical_cpu_ids.end());
                topo.l3_groups.push_back(std::move(g));
            }
        }
        return topo;
    } catch (...) {
        return topo;
    }
}
#endif

}  // namespace

CpuFeatures probe_cpu_features() noexcept {
    static const CpuFeatures cached = detect_cpu_features_uncached();
    return cached;
}

CpuTopology probe_cpu_topology() noexcept {
#if defined(__linux__)
    return probe_cpu_topology_linux();
#elif defined(_WIN32)
    return probe_cpu_topology_windows();
#else
    CpuTopology topo{};
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    topo.logical_cpus = hw;
    topo.physical_cores = hw;
    topo.usable_physical_cores = hw;
    topo.numa_node_count = 1;
    CpuL3Group grp{};
    grp.numa_node = 0;
    for (int i = 0; i < hw; ++i) grp.physical_cpu_ids.push_back(i);
    topo.l3_groups.push_back(std::move(grp));
    return topo;
#endif
}

int pci_device_numa_node(std::string_view pci_bus_id) noexcept {
#if defined(__linux__)
    if (pci_bus_id.empty()) return -1;
    try {
        std::string norm;
        norm.reserve(pci_bus_id.size() + 5);
        int colons = 0;
        for (char c : pci_bus_id) {
            if (c == ':') ++colons;
            norm.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        if (colons == 1) norm = "0000:" + norm;
        const fs::path p = fs::path("/sys/bus/pci/devices") / path_from_utf8(norm) / "numa_node";
        const auto node = read_sysfs_int(p);
        if (!node.has_value() || *node < 0) return -1;
        return *node;
    } catch (...) {
        return -1;
    }
#else
    (void)pci_bus_id;
    return -1;
#endif
}

std::size_t numa_node_free_bytes(int numa_node) noexcept {
#if defined(__linux__)
    if (numa_node < 0) return 0;
    try {
        const fs::path p = fs::path("/sys/devices/system/node") /
                           path_from_utf8("node" + std::to_string(numa_node)) / "meminfo";
        std::ifstream in(p);
        if (!in) return 0;
        std::size_t mem_free_kb = 0;
        std::size_t file_pages_kb = 0;
        for (std::string line; std::getline(in, line);) {
            const std::size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            const std::string_view key = std::string_view(line).substr(0, colon);
            const std::string_view rest = parse::trim_ascii(std::string_view(line).substr(colon + 1));
            const std::size_t sp = rest.find_first_of(" \t");
            const std::string_view num_tok = (sp == std::string_view::npos) ? rest : rest.substr(0, sp);
            const auto kb = parse_i64_sv(num_tok);
            if (!kb.has_value() || *kb < 0) continue;
            if (key.ends_with("MemFree")) mem_free_kb = static_cast<std::size_t>(*kb);
            else if (key.ends_with("FilePages")) file_pages_kb = static_cast<std::size_t>(*kb);
        }
        return (mem_free_kb + file_pages_kb) * std::size_t{1024};
    } catch (...) {
        return 0;
    }
#else
    (void)numa_node;
    return 0;
#endif
}

bool is_numa_node_allowed(int numa_node) noexcept {
    if (numa_node < 0) return false;
#if defined(__linux__)
    try {
        std::ifstream in(fs::path("/proc/self/status"));
        if (!in) return numa_node == 0;
        for (std::string line; std::getline(in, line);) {
            if (line.starts_with("Mems_allowed_list:")) {
                const auto nodes = parse_cpu_list(std::string_view(line).substr(18));
                return nodes.contains(numa_node);
            }
        }
        return numa_node == 0;
    } catch (...) {
        return numa_node == 0;
    }
#else
    return numa_node == 0;
#endif
}

bool pin_current_thread(std::span<const int> cpu_ids) noexcept {
    if (cpu_ids.empty()) return false;
#if defined(__linux__)
    cpu_set_t set{};
    CPU_ZERO(&set);
    int added = 0;
    for (int id : cpu_ids) {
        if (id >= 0 && id < CPU_SETSIZE) {
            CPU_SET(id, &set);
            ++added;
        }
    }
    if (added == 0) return false;
    return ::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set) == 0;
#elif defined(_WIN32)
    int target_group = -1;
    KAFFINITY mask = 0;
    for (int id : cpu_ids) {
        if (id < 0) continue;
        const int grp = id / 64;
        const int bit = id % 64;
        if (target_group < 0) target_group = grp;
        if (grp == target_group) mask |= (KAFFINITY{1} << bit);
    }
    if (target_group < 0 || mask == 0) return false;
    GROUP_AFFINITY ga{};
    ga.Mask = mask;
    ga.Group = static_cast<WORD>(target_group);
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
#else
    return false;
#endif
}

}  // namespace seppia::os
