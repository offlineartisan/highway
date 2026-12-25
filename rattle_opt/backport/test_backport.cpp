#include "highway_math_backport.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using Clock = std::chrono::steady_clock;

__attribute__((noinline))
static void scalar_exp_loop(const float* __restrict__ in, float* __restrict__ out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = std::expf(in[i]);
    }
}

__attribute__((noinline))
static void scalar_exp2_loop(const float* __restrict__ in, float* __restrict__ out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = std::exp2f(in[i]);
    }
}

__attribute__((noinline))
static void scalar_tanh_loop(const float* __restrict__ in, float* __restrict__ out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = std::tanhf(in[i]);
    }
}

__attribute__((noinline))
static void backport_exp_loop(const float* __restrict__ in, float* __restrict__ out, std::size_t n) {
    highway_backport::highway_exp_f32(in, out, n);
}

__attribute__((noinline))
static void backport_exp2_loop(const float* __restrict__ in, float* __restrict__ out, std::size_t n) {
    highway_backport::highway_exp2_f32(in, out, n);
}

__attribute__((noinline))
static void backport_tanh_loop(const float* __restrict__ in, float* __restrict__ out, std::size_t n) {
    highway_backport::highway_tanh_f32(in, out, n);
}

static uint32_t float_to_ordered(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

static uint32_t ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFu;
    if (a == b) return 0;
    uint32_t oa = float_to_ordered(a);
    uint32_t ob = float_to_ordered(b);
    return (oa > ob) ? (oa - ob) : (ob - oa);
}

struct BenchResult {
    const char* name;
    double scalar_ns_per_elem;
    double backport_ns_per_elem;
    double speedup;
    double max_abs_err;
    double max_rel_err;
    uint32_t max_ulp;
};

template <typename ScalarFn, typename BackportFn>
static BenchResult run_bench(
    const char* name,
    ScalarFn scalar_fn,
    BackportFn backport_fn,
    const std::vector<float>& input,
    int warmup_iters = 50,
    int sample_count = 101,
    int inner_iters = 5
) {
    const std::size_t n = input.size();
    std::vector<float> ref(n, 0.0f);
    std::vector<float> out(n, 0.0f);

    scalar_fn(input.data(), ref.data(), n);
    backport_fn(input.data(), out.data(), n);

    double max_abs = 0.0;
    double max_rel = 0.0;
    uint32_t max_ulp = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double a = static_cast<double>(out[i]);
        double b = static_cast<double>(ref[i]);
        double abs_e = std::abs(a - b);
        if (abs_e > max_abs) max_abs = abs_e;
        if (std::abs(b) > 1e-30) {
            double rel_e = abs_e / std::abs(b);
            if (rel_e > max_rel) max_rel = rel_e;
        }
        uint32_t u = ulp_diff(out[i], ref[i]);
        if (u > max_ulp) max_ulp = u;
    }

    volatile float sink = 0.0f;
    for (int i = 0; i < warmup_iters; ++i) {
        scalar_fn(input.data(), ref.data(), n);
        sink += ref[i % n];
        backport_fn(input.data(), out.data(), n);
        sink += out[i % n];
    }

    std::vector<double> scalar_samples(sample_count);
    for (int s = 0; s < sample_count; ++s) {
        auto t0 = Clock::now();
        for (int k = 0; k < inner_iters; ++k) {
            scalar_fn(input.data(), ref.data(), n);
            sink += ref[k];
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        scalar_samples[s] = ns / (static_cast<double>(n) * inner_iters);
    }

    std::vector<double> backport_samples(sample_count);
    for (int s = 0; s < sample_count; ++s) {
        auto t0 = Clock::now();
        for (int k = 0; k < inner_iters; ++k) {
            backport_fn(input.data(), out.data(), n);
            sink += out[k];
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        backport_samples[s] = ns / (static_cast<double>(n) * inner_iters);
    }
    (void)sink;

    std::sort(scalar_samples.begin(), scalar_samples.end());
    std::sort(backport_samples.begin(), backport_samples.end());
    double scalar_med = scalar_samples[sample_count / 2];
    double backport_med = backport_samples[sample_count / 2];

    return BenchResult{
        name,
        scalar_med,
        backport_med,
        scalar_med / backport_med,
        max_abs,
        max_rel,
        max_ulp,
    };
}

static std::vector<float> make_linspace(std::size_t n, float lo, float hi) {
    std::vector<float> v(n);
    double step = (static_cast<double>(hi) - static_cast<double>(lo)) / static_cast<double>(n - 1);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(static_cast<double>(lo) + step * static_cast<double>(i));
    }
    return v;
}

int main() {
    constexpr std::size_t N = 65536;
    auto in_exp  = make_linspace(N, -20.0f, 20.0f);
    auto in_exp2 = make_linspace(N, -30.0f, 30.0f);
    auto in_tanh = make_linspace(N, -10.0f, 10.0f);

    std::vector<BenchResult> results;
    results.push_back(run_bench("highway_exp_f32",  scalar_exp_loop,  backport_exp_loop,  in_exp));
    results.push_back(run_bench("highway_exp2_f32", scalar_exp2_loop, backport_exp2_loop, in_exp2));
    results.push_back(run_bench("highway_tanh_f32", scalar_tanh_loop, backport_tanh_loop, in_tanh));

    std::printf("N = %zu floats | C++17 AVX2+FMA backport\n\n", N);
    std::printf("%-18s | %12s | %14s | %8s | %11s | %11s | %7s\n",
                "Kernel", "Scalar ns/el", "Backport ns/el", "Speedup",
                "Max Abs Err", "Max Rel Err", "Max ULP");
    std::printf("-------------------+--------------+----------------+----------+-------------+-------------+--------\n");
    for (const auto& r : results) {
        std::printf("%-18s | %12.3f | %14.3f | %7.2fx | %11.3e | %11.3e | %7u\n",
                    r.name, r.scalar_ns_per_elem, r.backport_ns_per_elem, r.speedup,
                    r.max_abs_err, r.max_rel_err, r.max_ulp);
    }

    // Sanity assertions on accuracy.
    if (results[0].max_ulp > 2 || results[1].max_ulp > 2 || results[2].max_abs_err > 1e-6) {
        std::fprintf(stderr, "FAIL: accuracy outside expected bounds\n");
        return 1;
    }

    // Edge-case & numerical audit (runs through AVX2+FMA path via 8-lane vectors).
    auto run_edge_cases = [](const char* fn_name,
                             void (*fn)(const float*, float*, std::size_t),
                             float (*ref_fn)(float),
                             const std::vector<std::pair<const char*, float>>& cases) {
        std::printf("\nEdge-case audit: %s (AVX2+FMA path)\n", fn_name);
        std::printf("%-16s | %14s | %14s | %11s | %10s | %s\n",
                    "Input", "Expected", "Got", "Rel Err", "ULP", "Status");
        std::printf("-----------------+----------------+----------------+-------------+------------+--------\n");
        const std::size_t n = std::max<std::size_t>(cases.size(), 8);
        std::vector<float> in(n, 0.0f);
        std::vector<float> out(n, 0.0f);
        for (std::size_t i = 0; i < cases.size(); ++i) in[i] = cases[i].second;
        fn(in.data(), out.data(), n);
        for (std::size_t i = 0; i < cases.size(); ++i) {
            float x = cases[i].second;
            float exp_v = ref_fn(x);
            float got_v = out[i];
            uint32_t u = ulp_diff(got_v, exp_v);
            double rel = 0.0;
            bool ok = false;
            if (std::isnan(exp_v)) {
                ok = std::isnan(got_v);
                rel = std::numeric_limits<double>::quiet_NaN();
            } else if (std::isinf(exp_v)) {
                ok = std::isinf(got_v) && (std::signbit(got_v) == std::signbit(exp_v));
                rel = ok ? 0.0 : std::numeric_limits<double>::infinity();
            } else if (exp_v == 0.0f) {
                ok = (got_v == 0.0f);
                rel = (got_v == 0.0f) ? 0.0 : std::numeric_limits<double>::infinity();
            } else {
                rel = std::abs(static_cast<double>(got_v) - static_cast<double>(exp_v)) /
                      std::abs(static_cast<double>(exp_v));
                ok = (u <= 4);
            }
            if (std::isnan(exp_v) || std::isinf(exp_v)) {
                std::printf("%-16s | %14g | %14g | %11s | %10s | %s\n",
                            cases[i].first, exp_v, got_v, "-", "-", ok ? "PASS" : "FAIL");
            } else {
                std::printf("%-16s | %14.7e | %14.7e | %11.3e | %10u | %s\n",
                            cases[i].first, exp_v, got_v, rel, u, ok ? "PASS" : "FAIL");
            }
        }
    };

    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    run_edge_cases("highway_exp_f32", highway_backport::highway_exp_f32, std::expf, {
        {"+0.0f",  0.0f},
        {"-0.0f", -0.0f},
        {"+Inf",   inf},
        {"-Inf",  -inf},
        {"NaN",    qnan},
        {"-90.0f (subn)", -90.0f},
    });

    run_edge_cases("highway_exp2_f32", highway_backport::highway_exp2_f32, std::exp2f, {
        {"+0.0f",  0.0f},
        {"-0.0f", -0.0f},
        {"+Inf",   inf},
        {"-Inf",  -inf},
        {"NaN",    qnan},
        {"-130.0f (subn)", -130.0f},
    });

    run_edge_cases("highway_tanh_f32", highway_backport::highway_tanh_f32, std::tanhf, {
        {"+0.0f",   0.0f},
        {"-0.0f",  -0.0f},
        {"+Inf",    inf},
        {"-Inf",   -inf},
        {"NaN",     qnan},
        {"1e-5f",   1e-5f},
        {"1e-3f",   1e-3f},
    });

    return 0;
}
