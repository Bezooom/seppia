#pragma once

#include "core/os.h"
#include "core/perf.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace seppia::test {

inline constexpr int k_skip_code = 77;

inline std::filesystem::path golden_path(std::string_view rel) {
    const std::filesystem::path from_file =
        std::filesystem::path(__FILE__).parent_path().parent_path() / "golden" / rel;
    if (std::filesystem::exists(from_file)) return from_file;
    const std::filesystem::path from_cwd =
        std::filesystem::current_path() / "tests" / "golden" / rel;
    if (std::filesystem::exists(from_cwd)) return from_cwd;
    return std::filesystem::current_path().parent_path() / "tests" / "golden" / rel;
}

struct Failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Skip : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] inline void fail_at(const char* file, int line, const std::string& msg) {
    std::fprintf(stderr, "%s:%d: FAIL: %s\n", file, line, msg.c_str());
    throw Failure(msg);
}

[[noreturn]] inline void skip_at(const char* file, int line, const std::string& msg) {
    std::fprintf(stderr, "%s:%d: SKIP: %s\n", file, line, msg.c_str());
    throw Skip(msg);
}

template <class T>
std::string format_value(const T& val) {
    std::ostringstream oss;
    if constexpr (std::is_enum_v<T>) {
        oss << static_cast<long long>(static_cast<std::underlying_type_t<T>>(val));
    } else if constexpr (std::is_same_v<std::decay_t<T>, bool>) {
        oss << (val ? "true" : "false");
    } else if constexpr (requires(std::ostringstream& s, const T& v) { s << v; }) {
        oss << val;
    } else {
        oss << "<unprintable>";
    }
    return oss.str();
}

inline void check_true(bool ok, const char* expr, const char* file, int line) {
    if (!ok) fail_at(file, line, expr);
}

template <class A, class B>
void check_eq(const A& lhs, const B& rhs, const char* lhs_expr, const char* rhs_expr,
              const char* file, int line) {
    if (!(lhs == rhs)) {
        fail_at(file, line,
                std::string(lhs_expr) + " == " + rhs_expr + " (got " + format_value(lhs) +
                    " vs " + format_value(rhs) + ")");
    }
}

struct Timer {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

    double elapsed_s() const noexcept {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    double elapsed_ms() const noexcept { return elapsed_s() * 1e3; }
};

class TempDir {
  public:
    explicit TempDir(std::string_view prefix = "seppia_test",
                     const std::filesystem::path& base_dir = {}) {
        static std::atomic<unsigned long long> seq{0};
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const unsigned long long id = seq.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path root =
            base_dir.empty() ? std::filesystem::temp_directory_path() : base_dir;
        path_ = root /
                (std::string(prefix) + "_" + std::to_string(stamp) + "_" + std::to_string(id));
        std::filesystem::create_directories(path_);
    }

    ~TempDir() noexcept {
        std::error_code ec;
        if (!path_.empty()) std::filesystem::remove_all(path_, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::filesystem::path& path() const noexcept { return path_; }
    std::filesystem::path child(std::string_view name) const { return path_ / name; }

  private:
    std::filesystem::path path_;
};

class ScopedEnv {
  public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        const std::string prev = os::env_var(name);
        if (!prev.empty()) {
            had_prev_ = true;
            prev_ = prev;
        }
        if (value != nullptr) {
            os::set_env(name, value);
        } else {
            os::unset_env(name);
        }
    }

    ~ScopedEnv() {
        if (had_prev_) {
            os::set_env(name_.c_str(), prev_.c_str());
        } else {
            os::unset_env(name_.c_str());
        }
    }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

  private:
    std::string name_;
    std::string prev_;
    bool had_prev_ = false;
};

inline void write_text_file(const std::filesystem::path& path, std::string_view text) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.good()) {
        throw Failure("write_text_file: failed to open " + path.string());
    }
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!out.good()) {
        throw Failure("write_text_file: failed to write " + path.string());
    }
}

inline std::size_t perf_note_count(const char* key) {
    auto& st = perf::state();
    std::lock_guard lock(st.notes_mu);
    const auto it = st.notes.find(key);
    return it == st.notes.end() ? std::size_t{0} : it->second.count;
}

inline std::string perf_note_reason(const char* key) {
    auto& st = perf::state();
    std::lock_guard lock(st.notes_mu);
    const auto it = st.notes.find(key);
    return it == st.notes.end() ? std::string{} : it->second.reason;
}

inline std::size_t perf_engine_note_count(const char* key) {
    auto& st = perf::state();
    std::lock_guard lock(st.notes_mu);
    const auto it = st.notes.find(key);
    return (it == st.notes.end() || !it->second.persist) ? std::size_t{0} : it->second.count;
}

inline std::string perf_engine_note_reason(const char* key) {
    auto& st = perf::state();
    std::lock_guard lock(st.notes_mu);
    const auto it = st.notes.find(key);
    return (it == st.notes.end() || !it->second.persist) ? std::string{} : it->second.reason;
}

template <class Fn>
int run(const char* suite_name, Fn&& fn) {
    try {
        const Timer t;
        fn();
        std::printf("%s: PASS (%.2f ms)\n", suite_name, t.elapsed_ms());
        return EXIT_SUCCESS;
    } catch (const Skip&) {
        return k_skip_code;
    } catch (const Failure&) {
        return EXIT_FAILURE;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: UNCAUGHT EXCEPTION: %s\n", suite_name, e.what());
        return EXIT_FAILURE;
    }
}

}  // namespace seppia::test

#define SEPPIA_TEST_SKIP(msg) ::seppia::test::skip_at(__FILE__, __LINE__, (msg))

#define SEPPIA_TEST_CHECK(...)                                                                \
    ::seppia::test::check_true(static_cast<bool>(__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)

#define SEPPIA_TEST_EQ(lhs, rhs)                                                              \
    ::seppia::test::check_eq((lhs), (rhs), #lhs, #rhs, __FILE__, __LINE__)

#define SEPPIA_TEST_NEAR(lhs, rhs, tol)                                                       \
    do {                                                                                      \
        const double _a = static_cast<double>(lhs);                                           \
        const double _b = static_cast<double>(rhs);                                           \
        const double _t = static_cast<double>(tol);                                           \
        if (!(std::fabs(_a - _b) <= _t)) {                                                    \
            std::ostringstream _oss;                                                          \
            _oss << "|" << #lhs << " - " << #rhs << "| <= " << #tol                           \
                 << " (got " << _a << " vs " << _b << ", diff " << std::fabs(_a - _b) << ")"; \
            ::seppia::test::fail_at(__FILE__, __LINE__, _oss.str());                          \
        }                                                                                     \
    } while (false)

#define SEPPIA_TEST_THROWS(stmt, ExcType)                                                     \
    do {                                                                                      \
        bool _caught = false;                                                                 \
        try {                                                                                 \
            stmt;                                                                             \
        } catch (const ExcType&) {                                                            \
            _caught = true;                                                                   \
        }                                                                                     \
        if (!_caught) {                                                                       \
            ::seppia::test::fail_at(__FILE__, __LINE__,                                       \
                                    "expected " #ExcType " from: " #stmt);                    \
        }                                                                                     \
    } while (false)
