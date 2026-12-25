#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

using Clock = std::chrono::steady_clock;

// Rattle &[f32] / &mut [f32] extern "C" ABI: (ptr, len) pairs.
using KernelFn = void (*)(const float*, size_t, float*, size_t);

__attribute__((noinline))
static void scalar_exp_loop(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::exp(in[i]);
    }
}

__attribute__((noinline))
static void scalar_exp2_loop(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::exp2(in[i]);
    }
}

__attribute__((noinline))
static void scalar_tanh_loop(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::tanh(in[i]);
    }
}

__attribute__((noinline))
static void scalar_softmax_row(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    if (n == 0) return;
    float max_val = in[0];
    for (size_t i = 1; i < n; ++i) {
        if (in[i] > max_val) max_val = in[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float e = std::expf(in[i] - max_val);
        out[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (size_t i = 0; i < n; ++i) {
        out[i] *= inv;
    }
}

__attribute__((noinline))
static void scalar_softmax_batched(const float* __restrict__ in, float* __restrict__ out,
                                   size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        scalar_softmax_row(in + r * cols, out + r * cols, cols);
    }
}

__attribute__((noinline))
static void rattle_softmax_batched(KernelFn fn, const float* __restrict__ in,
                                   float* __restrict__ out, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        fn(in + r * cols, cols, out + r * cols, cols);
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
    double rattle_ns_per_elem;
    double speedup;
    double max_abs_err;
    double max_rel_err;
    uint32_t max_ulp;
};

template <typename ScalarFn>
static BenchResult run_bench(
    const char* name,
    ScalarFn scalar_fn,
    KernelFn rattle_fn,
    const std::vector<float>& input,
    int warmup_iters = 50,
    int sample_count = 101,
    int inner_iters = 5
) {
    const size_t n = input.size();
    std::vector<float> ref(n, 0.0f);
    std::vector<float> out(n, 0.0f);

    // Compute reference and Rattle outputs once for accuracy check.
    scalar_fn(input.data(), ref.data(), n);
    rattle_fn(input.data(), n, out.data(), n);

    double max_abs = 0.0;
    double max_rel = 0.0;
    uint32_t max_ulp = 0;
    for (size_t i = 0; i < n; ++i) {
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

    // Warmup
    volatile float sink = 0.0f;
    for (int i = 0; i < warmup_iters; ++i) {
        scalar_fn(input.data(), ref.data(), n);
        sink += ref[i % n];
        rattle_fn(input.data(), n, out.data(), n);
        sink += out[i % n];
    }

    // Time scalar loop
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

    // Time Rattle kernel
    std::vector<double> rattle_samples(sample_count);
    for (int s = 0; s < sample_count; ++s) {
        auto t0 = Clock::now();
        for (int k = 0; k < inner_iters; ++k) {
            rattle_fn(input.data(), n, out.data(), n);
            sink += out[k];
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        rattle_samples[s] = ns / (static_cast<double>(n) * inner_iters);
    }
    (void)sink;

    std::sort(scalar_samples.begin(), scalar_samples.end());
    std::sort(rattle_samples.begin(), rattle_samples.end());
    double scalar_med = scalar_samples[sample_count / 2];
    double rattle_med = rattle_samples[sample_count / 2];

    return BenchResult{
        name,
        scalar_med,
        rattle_med,
        scalar_med / rattle_med,
        max_abs,
        max_rel,
        max_ulp,
    };
}

static std::vector<float> make_linspace(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    double step = (static_cast<double>(hi) - static_cast<double>(lo)) / static_cast<double>(n - 1);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(static_cast<double>(lo) + step * static_cast<double>(i));
    }
    return v;
}

int main(int argc, char** argv) {
    const char* lib_path = (argc > 1) ? argv[1] : "bazel-bin/libhighway_rattle.so";
    void* handle = dlopen(lib_path, RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", lib_path, dlerror());
        return 1;
    }

    auto load_sym = [&](const char* sym) -> KernelFn {
        dlerror();
        void* p = dlsym(handle, sym);
        const char* err = dlerror();
        if (err || !p) {
            std::fprintf(stderr, "dlsym(%s) failed: %s\n", sym, err ? err : "null");
            std::exit(1);
        }
        return reinterpret_cast<KernelFn>(p);
    };

    KernelFn fn_exp     = load_sym("highway_exp_f32");
    KernelFn fn_exp2    = load_sym("highway_exp2_f32");
    KernelFn fn_tanh    = load_sym("highway_tanh_f32");
    KernelFn fn_softmax = load_sym("highway_softmax_f32");

    constexpr size_t N = 65536;
    auto in_exp  = make_linspace(N, -20.0f, 20.0f);
    auto in_exp2 = make_linspace(N, -30.0f, 30.0f);
    auto in_tanh = make_linspace(N, -10.0f, 10.0f);

    std::vector<BenchResult> results;
    results.push_back(run_bench("highway_exp_f32",  scalar_exp_loop,  fn_exp,  in_exp));
    results.push_back(run_bench("highway_exp2_f32", scalar_exp2_loop, fn_exp2, in_exp2));
    results.push_back(run_bench("highway_tanh_f32", scalar_tanh_loop, fn_tanh, in_tanh));

    std::printf("N = %zu floats | Library: %s\n\n", N, lib_path);
    std::printf("%-18s | %12s | %12s | %8s | %11s | %11s | %7s\n",
                "Kernel", "Scalar ns/el", "Rattle ns/el", "Speedup",
                "Max Abs Err", "Max Rel Err", "Max ULP");
    std::printf("-------------------+--------------+--------------+----------+-------------+-------------+--------\n");
    for (const auto& r : results) {
        std::printf("%-18s | %12.3f | %12.3f | %7.2fx | %11.3e | %11.3e | %7u\n",
                    r.name, r.scalar_ns_per_elem, r.rattle_ns_per_elem, r.speedup,
                    r.max_abs_err, r.max_rel_err, r.max_ulp);
    }

    // Batched 128 x 512 Transformer Softmax benchmark (vs scalar std::expf reference).
    constexpr size_t SM_ROWS = 128;
    constexpr size_t SM_COLS = 512;
    constexpr size_t SM_TOTAL = SM_ROWS * SM_COLS;
    std::vector<float> sm_in(SM_TOTAL);
    for (size_t r = 0; r < SM_ROWS; ++r) {
        for (size_t c = 0; c < SM_COLS; ++c) {
            double phase = 0.017 * static_cast<double>(r * 31 + c * 13);
            sm_in[r * SM_COLS + c] = static_cast<float>(6.0 * std::sin(phase) + 2.0 * std::cos(phase * 0.37));
        }
    }
    std::vector<float> sm_ref(SM_TOTAL, 0.0f);
    std::vector<float> sm_out(SM_TOTAL, 0.0f);

    scalar_softmax_batched(sm_in.data(), sm_ref.data(), SM_ROWS, SM_COLS);
    rattle_softmax_batched(fn_softmax, sm_in.data(), sm_out.data(), SM_ROWS, SM_COLS);

    double max_prob_err = 0.0;
    double max_sum_err = 0.0;
    for (size_t r = 0; r < SM_ROWS; ++r) {
        double row_sum = 0.0;
        for (size_t c = 0; c < SM_COLS; ++c) {
            size_t idx = r * SM_COLS + c;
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
        rattle_softmax_batched(fn_softmax, sm_in.data(), sm_out.data(), SM_ROWS, SM_COLS);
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

    std::vector<double> sm_rattle_s(sm_samples);
    for (int s = 0; s < sm_samples; ++s) {
        auto t0 = Clock::now();
        for (int k = 0; k < sm_inner; ++k) {
            rattle_softmax_batched(fn_softmax, sm_in.data(), sm_out.data(), SM_ROWS, SM_COLS);
            sm_sink += sm_out[k];
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        sm_rattle_s[s] = ns / (static_cast<double>(SM_TOTAL) * sm_inner);
    }
    (void)sm_sink;

    std::sort(sm_scalar_s.begin(), sm_scalar_s.end());
    std::sort(sm_rattle_s.begin(), sm_rattle_s.end());
    double sm_scalar_med = sm_scalar_s[sm_samples / 2];
    double sm_rattle_med = sm_rattle_s[sm_samples / 2];

    std::printf("\nBatched Transformer Softmax (%zu x %zu = %zu floats) | Rattle vs Scalar std::expf Ref\n\n",
                SM_ROWS, SM_COLS, SM_TOTAL);
    std::printf("%-20s | %12s | %12s | %8s | %13s | %14s\n",
                "Kernel", "Scalar ns/el", "Rattle ns/el", "Speedup",
                "Max Prob Err", "Max |sum-1|");
    std::printf("---------------------+--------------+--------------+----------+---------------+---------------\n");
    std::printf("%-20s | %12.3f | %12.3f | %7.2fx | %13.3e | %14.3e\n",
                "highway_softmax_f32", sm_scalar_med, sm_rattle_med,
                sm_scalar_med / sm_rattle_med, max_prob_err, max_sum_err);

    dlclose(handle);
    return 0;
}
