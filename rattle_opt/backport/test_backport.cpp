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

__attribute__((noinline))
static void scalar_softmax_row(const float* __restrict__ in, float* __restrict__ out, std::size_t n) {
    if (n == 0) return;
    float max_val = in[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (in[i] > max_val) max_val = in[i];
    }
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        float e = std::expf(in[i] - max_val);
        out[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (std::size_t i = 0; i < n; ++i) {
        out[i] *= inv;
    }
}

__attribute__((noinline))
static void scalar_softmax_batched(const float* __restrict__ in, float* __restrict__ out,
                                   std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        scalar_softmax_row(in + r * cols, out + r * cols, cols);
    }
}

__attribute__((noinline))
static void backport_softmax_batched(const float* __restrict__ in, float* __restrict__ out,
                                     std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        highway_backport::highway_softmax_f32(in + r * cols, out + r * cols, cols);
    }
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

    // Batched 128 x 512 Transformer Softmax benchmark (vs scalar std::expf reference).
    constexpr std::size_t SM_ROWS = 128;
    constexpr std::size_t SM_COLS = 512;
    constexpr std::size_t SM_TOTAL = SM_ROWS * SM_COLS;
    std::vector<float> sm_in(SM_TOTAL);
    for (std::size_t r = 0; r < SM_ROWS; ++r) {
        for (std::size_t c = 0; c < SM_COLS; ++c) {
            double phase = 0.017 * static_cast<double>(r * 31 + c * 13);
            sm_in[r * SM_COLS + c] = static_cast<float>(6.0 * std::sin(phase) + 2.0 * std::cos(phase * 0.37));
        }
    }
    std::vector<float> sm_ref(SM_TOTAL, 0.0f);
    std::vector<float> sm_out(SM_TOTAL, 0.0f);

    scalar_softmax_batched(sm_in.data(), sm_ref.data(), SM_ROWS, SM_COLS);
    backport_softmax_batched(sm_in.data(), sm_out.data(), SM_ROWS, SM_COLS);

    double max_prob_err = 0.0;
    double max_sum_err = 0.0;
    for (std::size_t r = 0; r < SM_ROWS; ++r) {
        double row_sum = 0.0;
        for (std::size_t c = 0; c < SM_COLS; ++c) {
            std::size_t idx = r * SM_COLS + c;
            row_sum += static_cast<double>(sm_out[idx]);
            double e = std::abs(static_cast<double>(sm_out[idx]) - static_cast<double>(sm_ref[idx]));
            if (e > max_prob_err) max_prob_err = e;
        }
        double se = std::abs(row_sum - 1.0);
        if (se > max_sum_err) max_sum_err = se;
    }

    constexpr int sm_warmup = 50;
    constexpr int sm_samples = 101;
    constexpr int sm_inner = 5;
    volatile float sm_sink = 0.0f;
    for (int i = 0; i < sm_warmup; ++i) {
        scalar_softmax_batched(sm_in.data(), sm_ref.data(), SM_ROWS, SM_COLS);
        sm_sink += sm_ref[i % SM_TOTAL];
        backport_softmax_batched(sm_in.data(), sm_out.data(), SM_ROWS, SM_COLS);
        sm_sink += sm_out[i % SM_TOTAL];
    }

    std::vector<double> sm_scalar_s(sm_samples);
    for (int s = 0; s < sm_samples; ++s) {
        auto t0 = Clock::now();
        for (int k = 0; k < sm_inner; ++k) {
            scalar_softmax_batched(sm_in.data(), sm_ref.data(), SM_ROWS, SM_COLS);
            sm_sink += sm_ref[k];
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        sm_scalar_s[s] = ns / (static_cast<double>(SM_TOTAL) * sm_inner);
    }

    std::vector<double> sm_backport_s(sm_samples);
    for (int s = 0; s < sm_samples; ++s) {
        auto t0 = Clock::now();
        for (int k = 0; k < sm_inner; ++k) {
            backport_softmax_batched(sm_in.data(), sm_out.data(), SM_ROWS, SM_COLS);
            sm_sink += sm_out[k];
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        sm_backport_s[s] = ns / (static_cast<double>(SM_TOTAL) * sm_inner);
    }
    (void)sm_sink;

    std::sort(sm_scalar_s.begin(), sm_scalar_s.end());
    std::sort(sm_backport_s.begin(), sm_backport_s.end());
    double sm_scalar_med = sm_scalar_s[sm_samples / 2];
    double sm_backport_med = sm_backport_s[sm_samples / 2];

    std::printf("\nBatched Transformer Softmax (%zu x %zu = %zu floats) | C++17 Backport vs Scalar std::expf Ref\n\n",
                SM_ROWS, SM_COLS, SM_TOTAL);
    std::printf("%-20s | %12s | %14s | %8s | %13s | %14s\n",
                "Kernel", "Scalar ns/el", "Backport ns/el", "Speedup",
                "Max Prob Err", "Max |sum-1|");
    std::printf("---------------------+--------------+----------------+----------+---------------+---------------\n");
    std::printf("%-20s | %12.3f | %14.3f | %7.2fx | %13.3e | %14.3e\n",
                "highway_softmax_f32", sm_scalar_med, sm_backport_med,
                sm_scalar_med / sm_backport_med, max_prob_err, max_sum_err);

    // Edge-case checks for softmax: n = 0, n = 1, n = 25 (16 + 8 + 1 tail).
    highway_backport::highway_softmax_f32(nullptr, nullptr, 0);
    float one_in[1] = {42.0f};
    float one_out[1] = {0.0f};
    highway_backport::highway_softmax_f32(one_in, one_out, 1);
    if (std::abs(one_out[0] - 1.0f) > 1e-6f) {
        std::fprintf(stderr, "FAIL: softmax(n=1) got %.7e\n", one_out[0]);
        return 1;
    }
    float tail_in[25];
    float tail_out[25];
    for (int i = 0; i < 25; ++i) tail_in[i] = 3.5f;
    highway_backport::highway_softmax_f32(tail_in, tail_out, 25);
    double tail_sum = 0.0;
    for (int i = 0; i < 25; ++i) {
        if (std::abs(tail_out[i] - 0.04f) > 1e-6f) {
            std::fprintf(stderr, "FAIL: softmax(n=25) lane %d got %.7e\n", i, tail_out[i]);
            return 1;
        }
        tail_sum += tail_out[i];
    }
    if (max_prob_err > 1e-6 || max_sum_err > 1e-5 || std::abs(tail_sum - 1.0) > 1e-5) {
        std::fprintf(stderr, "FAIL: softmax accuracy outside bounds (prob=%.3e, sum=%.3e)\n",
                     max_prob_err, max_sum_err);
        return 1;
    }

    return 0;
}
