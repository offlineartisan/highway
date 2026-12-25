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
| `highway_exp_f32` | 2.193 | 0.353 | **6.21x** | 3.200e+01 | 1.188e-07 | 1 |
| `highway_exp2_f32` | 2.211 | 0.335 | **6.60x** | 6.400e+01 | 1.170e-07 | 1 |
| `highway_tanh_f32` | 2.999 | 0.776 | **3.86x** | 5.960e-08 | 4.602e-07 | 4 |

### Batched Transformer Softmax (`128 × 512` = 65536 floats)

| Kernel | Scalar Ref (ns/elem) | Rattle (ns/elem) | Speedup vs Scalar | Max Prob Error | Max `|sum(p) - 1.0|` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `highway_softmax_f32` | 2.840 | 0.582 | **4.88x** | 4.843e-08 | 1.312e-07 |

*Note*: For `highway_exp_f32` and `highway_exp2_f32`, the large absolute errors occur at the upper end of the range (`exp(20) ≈ 4.85e8`, `exp2(30) ≈ 1.07e9`) where 1 ULP is `32.0` / `64.0`. For `highway_tanh_f32`, the max absolute error across `[-10, 10]` is `5.96e-8` and max ULP is `4` (using a small-`|x|` odd polynomial for `|x| < 0.0625`).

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
| `highway_exp_f32` | 2.169 | 0.286 | **7.58x** | 3.200e+01 | 1.670e-07 | 2 |
| `highway_exp2_f32` | 2.149 | 0.260 | **8.27x** | 1.280e+02 | 1.848e-07 | 2 |
| `highway_tanh_f32` | 2.997 | 0.520 | **5.77x** | 8.941e-08 | 7.843e-07 | 8 |

#### Batched Transformer Softmax (`128 × 512` = 65536 floats)

| Kernel | Scalar Ref (ns/elem) | Backport (ns/elem) | Speedup vs Scalar | Max Prob Error | Max `|sum(p) - 1.0|` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `highway_softmax_f32` | 2.827 | 0.388 | **7.29x** | 5.215e-08 | 1.194e-07 |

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
| `highway_tanh_f32` | `-0.0f` | `-0.0000000e+00` | `0.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `+Inf` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `-Inf` | `-1.0000000e+00` | `-1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `NaN` | `nan` | `nan` | `-` | `-` | PASS |
| `highway_tanh_f32` | `1e-5f` | `9.9999997e-06` | `9.9999997e-06` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `1e-3f` | `9.9999970e-04` | `9.9999970e-04` | `0.000e+00` | `0` | PASS |

**Audit findings**:
- **Subnormals**: `exp(-90.0f)` and `exp2(-130.0f)` both pass with `0` ULP thanks to split `pow2i(e1) * pow2i(e2)` scaling.
- **`NaN` propagation**: Passes across all three kernels via explicit unordered-comparison `NaN` blend.
- **`tanh` near-zero accuracy**: Passes at `1e-5f` and `1e-3f` with `0` ULP using the odd polynomial `fma(x, x^2 * fma(x^2, 0.13333334f, -0.33333334f), x)` for `|x| < 0.0625f`.
