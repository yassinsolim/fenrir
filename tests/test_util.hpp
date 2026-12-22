// Minimal test harness shared by the Fenrir test executables.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <string>
#include <vector>

namespace fenrir::test {

struct Case {
    const char* name;
    std::function<void()> fn;
};

inline std::vector<Case>& registry() {
    static std::vector<Case> cases;
    return cases;
}

inline int& failures() {
    static int n = 0;
    return n;
}

struct Register {
    Register(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

inline void fail(const char* file, int line, const std::string& what) {
    std::printf("    FAILED %s:%d: %s\n", file, line, what.c_str());
    ++failures();
}

// A scratch file path: $TMPDIR/fenrir-test-<name>.
inline std::string temp_path(const std::string& name) {
#if defined(__ANDROID__)
    constexpr const char* kDefaultTmp = "/data/local/tmp";  // Android has no /tmp
#else
    constexpr const char* kDefaultTmp = "/tmp";
#endif
    const char* dir = std::getenv("TMPDIR");
    std::string base = dir != nullptr && *dir != '\0' ? dir : kDefaultTmp;
    if (base.back() != '/') base += '/';
    return base + "fenrir-test-" + name;
}

inline int run_all() {
    int failed_cases = 0;
    for (const Case& c : registry()) {
        const int before = failures();
        std::printf("[ RUN  ] %s\n", c.name);
        std::fflush(stdout);
        try {
            c.fn();
        } catch (const std::exception& e) {
            fail(__FILE__, __LINE__, std::string("exception: ") + e.what());
        }
        const bool ok = failures() == before;
        if (!ok) ++failed_cases;
        std::printf("[ %s ] %s\n", ok ? " OK " : "FAIL", c.name);
    }
    std::printf("%zu tests, %d failed\n", registry().size(), failed_cases);
    return failed_cases == 0 ? 0 : 1;
}

}  // namespace fenrir::test

#define FENRIR_CONCAT2(a, b) a##b
#define FENRIR_CONCAT(a, b) FENRIR_CONCAT2(a, b)
#define TEST_CASE(name)                                                                              \
    static void FENRIR_CONCAT(test_fn_, __LINE__)();                                                 \
    static const ::fenrir::test::Register FENRIR_CONCAT(test_reg_, __LINE__)(name, &FENRIR_CONCAT(test_fn_, __LINE__)); \
    static void FENRIR_CONCAT(test_fn_, __LINE__)()

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) ::fenrir::test::fail(__FILE__, __LINE__, #cond);        \
    } while (0)

// Compares within one full-expression, so temporaries such as `*opt()` stay alive.
#define CHECK_EQ(a, b)                                                                          \
    do {                                                                                        \
        if (!((a) == (b))) ::fenrir::test::fail(__FILE__, __LINE__, std::string(#a " == " #b)); \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                             \
    do {                                                                                                  \
        const double va_ = static_cast<double>(a);                                                        \
        const double vb_ = static_cast<double>(b);                                                        \
        if (!(std::fabs(va_ - vb_) <= (tol))) {                                                           \
            ::fenrir::test::fail(__FILE__, __LINE__,                                                      \
                                 std::string(#a " ~= " #b ": ") + std::to_string(va_) + " vs " + std::to_string(vb_)); \
        }                                                                                                 \
    } while (0)

#define CHECK_THROWS(expr)                                                       \
    do {                                                                         \
        bool threw_ = false;                                                     \
        try {                                                                    \
            (void)(expr);                                                        \
        } catch (const std::exception&) {                                        \
            threw_ = true;                                                       \
        }                                                                        \
        if (!threw_) ::fenrir::test::fail(__FILE__, __LINE__, "expected throw: " #expr); \
    } while (0)
