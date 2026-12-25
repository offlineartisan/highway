# Highway Rattle-Opt Benchmark

Benchmarks of the formally verified Rattle AVX2+FMA `f32` math kernels (`highway_exp_f32`, `highway_exp2_f32`, `highway_tanh_f32`, and fused `highway_softmax_f32`) in `bazel-bin/libhighway_rattle.so` against `-O3 -march=native` C++ **scalar reference** `std::exp`, `std::exp2`, `std::tanh`, and `std::expf`-based Softmax loops over `N = 65536` floats (`128 × 512` batched Transformer Softmax).

> **Baseline Honesty Caveat**: Highway already ships native SIMD `hn::Exp`, `hn::Exp2`, and `hn::Tanh` in `hwy/contrib/math/math-inl.h`. The `Scalar Ref` column below measures **scalar `libm` (`std::expf`/`exp2f`/`tanhf`)**, **NOT** Highway's native SIMD `hn::Exp`/`Exp2`/`Tanh`. Reported speedups reflect SIMD-vs-scalar acceleration, not speedups over Highway's existing SIMD math routines. Both `bench/bench.cpp` and `backport/test_backport.cpp` use `__attribute__((noinline))` wrappers and `volatile float sink` accumulators inside the timed loops to prevent dead-code elimination (DCE).

## Environment

- **CPU**: AMD Ryzen 9 7900X3D 12-Core Processor (`x86_64`, 24 hardware threads, AVX2+FMA)
- **Compiler**: `g++ (GCC) 16.2.1 20260810`
- **Library**: `bazel-bin/libhighway_rattle.so` (dynamically loaded via `dlopen`/`dlsym`)
- **Vector size**: `N = 65536` `float` elements
- **Input domains**:
  - `highway_exp_f32`: uniform linspace on `[-20.0, 20.0]`
  - `highway_exp2_f32`: uniform linspace on `[-30.0, 30.0]`
  - `highway_tanh_f32`: uniform linspace on `[-10.0, 10.0]`
  - `highway_softmax_f32`: batched `128 × 512` Transformer logits (`65536` floats, deterministic sinusoidal logits in `[-8.0, 8.0]`)
- **Timing**: 50 warmup iterations, median of 101 samples (5 inner iterations per sample).

## Command

From `rattle_opt/`:

```bash
g++ -O3 -march=native -std=c++17 bench/bench.cpp -ldl -o /tmp/bench_highway
/tmp/bench_highway
```

## Results

| Kernel | Scalar Ref (ns/elem) | Rattle (ns/elem) | Speedup vs Scalar | Max Abs Error | Max Rel Error | Max ULP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `highway_exp_f32` | 2.877 | 0.381 | **7.54x** | 3.200e+01 | 1.188e-07 | 1 |
| `highway_exp2_f32` | 2.562 | 0.369 | **6.95x** | 6.400e+01 | 1.170e-07 | 1 |
| `highway_tanh_f32` | 3.285 | 0.402 | **8.17x** | 5.960e-08 | 1.666e-07 | 2 |

### Batched Transformer Softmax (`128 × 512` = 65536 floats)

| Kernel | Scalar Ref (ns/elem) | Rattle (ns/elem) | Speedup vs Scalar | Max Prob Error | Max `|sum(p) - 1.0|` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `highway_softmax_f32` | 3.011 | 0.618 | **4.87x** | 4.843e-08 | 1.312e-07 |

*Note*: For `highway_exp_f32` and `highway_exp2_f32`, the large absolute errors occur at the upper end of the range (`exp(20) ≈ 4.85e8`, `exp2(30) ≈ 1.07e9`) where 1 ULP is `32.0` / `64.0`. For `highway_tanh_f32`, the `expm1` formulation (`em1 = fma(y, pow2q, pow2q - 1.0f)`, `z = em1 / (em1 + 2.0f)`) achieves `5.96e-8` max absolute error and **`2` ULP** max error across `[-10, 10]` with a single exponent shift and no small-`|x|` branch.

## C++ AVX2+FMA Backport

`backport/highway_math_backport.hpp` provides a self-contained C++17 AVX2+FMA (`<immintrin.h>`) backport of the 2x-unrolled `highway_exp_f32`, `highway_exp2_f32`, `highway_tanh_f32`, and fused `highway_softmax_f32` kernels.

> **Note**: Rattle formal proofs cover **only** `rattle_opt/src/lib.rt`, not this C++ backport.

### Command

From `rattle_opt/`:

```bash
g++ -O3 -march=native -std=c++17 backport/test_backport.cpp -o /tmp/test_highway_backport
/tmp/test_highway_backport
```

### Results

| Kernel | Scalar Ref (ns/elem) | Backport (ns/elem) | Speedup vs Scalar | Max Abs Error | Max Rel Error | Max ULP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `highway_exp_f32` | 2.352 | 0.294 | **8.01x** | 3.200e+01 | 1.670e-07 | 2 |
| `highway_exp2_f32` | 2.304 | 0.278 | **8.27x** | 1.280e+02 | 1.848e-07 | 2 |
| `highway_tanh_f32` | 3.305 | 0.315 | **10.50x** | 5.960e-08 | 1.666e-07 | 2 |

#### Batched Transformer Softmax (`128 × 512` = 65536 floats)

| Kernel | Scalar Ref (ns/elem) | Backport (ns/elem) | Speedup vs Scalar | Max Prob Error | Max `|sum(p) - 1.0|` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `highway_softmax_f32` | 2.973 | 0.422 | **7.05x** | 5.215e-08 | 1.194e-07 |

## Edge-Case & Numerical Audit

Measured via `backport/test_backport.cpp` through the 8-lane AVX2+FMA path:

| Kernel | Input | Expected | Got | Rel Err | ULP | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `highway_exp_f32` | `+0.0f` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp_f32` | `-0.0f` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp_f32` | `+Inf` | `inf` | `inf` | `-` | `-` | PASS |
| `highway_exp_f32` | `-Inf` | `0.0000000e+00` | `0.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp_f32` | `NaN` | `nan` | `nan` | `-` | `-` | PASS |
| `highway_exp_f32` | `-90.0f` (subnormal) | `8.1940087e-40` | `8.1940087e-40` | `0.000e+00` | `0` | PASS |
| `highway_exp2_f32` | `+0.0f` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp2_f32` | `-0.0f` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp2_f32` | `+Inf` | `inf` | `inf` | `-` | `-` | PASS |
| `highway_exp2_f32` | `-Inf` | `0.0000000e+00` | `0.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp2_f32` | `NaN` | `nan` | `nan` | `-` | `-` | PASS |
| `highway_exp2_f32` | `-130.0f` (subnormal) | `7.3468397e-40` | `7.3468397e-40` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `+0.0f` | `0.0000000e+00` | `0.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `-0.0f` | `-0.0000000e+00` | `-0.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `+Inf` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `-Inf` | `-1.0000000e+00` | `-1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `NaN` | `nan` | `nan` | `-` | `-` | PASS |
| `highway_tanh_f32` | `1e-5f` | `9.9999997e-06` | `9.9999997e-06` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `1e-3f` | `9.9999970e-04` | `9.9999970e-04` | `0.000e+00` | `0` | PASS |

**Audit findings**:
- **Subnormals**: `exp(-90.0f)` and `exp2(-130.0f)` both pass with `0` ULP thanks to split `pow2i(e1) * pow2i(e2)` scaling.
- **`NaN` propagation**: Passes across all three kernels via explicit unordered-comparison `NaN` blend.
- **`tanh` near-zero accuracy**: Passes at `-0.0f`, `1e-5f`, and `1e-3f` with `0` ULP (preserving `-0.0f` sign bit) using the `expm1` formulation `em1 = fma(y, pow2q, pow2q - 1.0f)` where `pow2q - 1.0f == 0.0f` at `q == 0`, avoiding catastrophic cancellation without a separate small-`|x|` polynomial.
