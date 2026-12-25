# Highway Rattle-Opt Benchmark

Benchmarks of the formally verified Rattle AVX2+FMA `f32` math kernels (`highway_exp_f32`, `highway_exp2_f32`, `highway_tanh_f32`) in `bazel-bin/libhighway_rattle.so` against `-O3 -march=native` C++ **scalar reference** `std::exp`, `std::exp2`, and `std::tanh` loops over `N = 65536` floats.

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
| `highway_exp_f32` | 2.151 | 0.324 | **6.63x** | 3.200e+01 | 1.188e-07 | 1 |
| `highway_exp2_f32` | 2.161 | 0.307 | **7.04x** | 6.400e+01 | 1.170e-07 | 1 |
| `highway_tanh_f32` | 3.012 | 0.621 | **4.85x** | 5.960e-08 | 1.678e-04 | 1760 |

*Note*: For `highway_exp_f32` and `highway_exp2_f32`, the large absolute errors occur at the upper end of the range (`exp(20) ≈ 4.85e8`, `exp2(30) ≈ 1.07e9`) where 1 ULP is `32.0` / `64.0`. For `highway_tanh_f32`, the max absolute error across `[-10, 10]` is `5.96e-8` (max relative/ULP error occurs near `x = 0` from `exp(2|x|) - 1` cancellation).

## C++ AVX2+FMA Backport

`backport/highway_math_backport.hpp` provides a self-contained C++17 AVX2+FMA (`<immintrin.h>`) backport of the 2x-unrolled `highway_exp_f32`, `highway_exp2_f32`, and `highway_tanh_f32` kernels.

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
| `highway_exp_f32` | 2.167 | 0.256 | **8.47x** | 3.200e+01 | 1.670e-07 | 2 |
| `highway_exp2_f32` | 2.137 | 0.241 | **8.86x** | 1.280e+02 | 1.848e-07 | 2 |
| `highway_tanh_f32` | 2.962 | 0.395 | **7.50x** | 8.941e-08 | 1.678e-04 | 1760 |

## Edge-Case & Numerical Audit

Measured via `backport/test_backport.cpp` through the 8-lane AVX2+FMA path:

| Kernel | Input | Expected | Got | Rel Err | ULP | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `highway_exp_f32` | `+0.0f` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp_f32` | `-0.0f` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp_f32` | `+Inf` | `inf` | `inf` | `-` | `-` | PASS |
| `highway_exp_f32` | `-Inf` | `0.0000000e+00` | `0.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp_f32` | `NaN` | `nan` | `0` | `-` | `-` | **FAIL** |
| `highway_exp_f32` | `-90.0f` (subnormal) | `8.1940087e-40` | `8.1940087e-40` | `0.000e+00` | `0` | PASS |
| `highway_exp2_f32` | `+0.0f` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp2_f32` | `-0.0f` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp2_f32` | `+Inf` | `inf` | `inf` | `-` | `-` | PASS |
| `highway_exp2_f32` | `-Inf` | `0.0000000e+00` | `0.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_exp2_f32` | `NaN` | `nan` | `0` | `-` | `-` | **FAIL** |
| `highway_exp2_f32` | `-130.0f` (subnormal) | `7.3468397e-40` | `7.3468397e-40` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `+0.0f` | `0.0000000e+00` | `0.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `-0.0f` | `-0.0000000e+00` | `-0.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `+Inf` | `1.0000000e+00` | `1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `-Inf` | `-1.0000000e+00` | `-1.0000000e+00` | `0.000e+00` | `0` | PASS |
| `highway_tanh_f32` | `NaN` | `nan` | `-1` | `-` | `-` | **FAIL** |
| `highway_tanh_f32` | `1e-5f` | `9.9999997e-06` | `1.0013480e-05` | `1.348e-03` | `14822` | **FAIL** |
| `highway_tanh_f32` | `1e-3f` | `9.9999970e-04` | `9.9999935e-04` | `3.492e-07` | `3` | PASS |

**Audit findings**:
- **Subnormals**: `exp(-90.0f)` and `exp2(-130.0f)` both pass with `0` ULP thanks to split `pow2i(e1) * pow2i(e2)` scaling.
- **`NaN` propagation**: Fails across all three kernels (`0` for `exp`/`exp2`, `-1` for `tanh`) because x86 `_mm256_max_ps`/`_mm256_min_ps` clamps `NaN` to the finite bound.
- **`tanh` near-zero cancellation**: At `1e-5f`, `exp(2|x|) - 1` suffers catastrophic cancellation (`1.348e-03` rel err, `14822` ULP). At `1e-3f`, error drops to `3.492e-07` (`3` ULP).
