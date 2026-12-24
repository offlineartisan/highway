# Highway Rattle-Opt Benchmark

Benchmarks of the formally verified Rattle AVX2+FMA `f32` math kernels (`highway_exp_f32`, `highway_exp2_f32`, `highway_tanh_f32`) in `bazel-bin/libhighway_rattle.so` against `-O3 -march=native` C++ `std::exp`, `std::exp2`, and `std::tanh` scalar loops over `N = 65536` floats.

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

| Kernel | Scalar (ns/elem) | Rattle (ns/elem) | Speedup | Max Abs Error | Max Rel Error | Max ULP |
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

| Kernel | Scalar (ns/elem) | Backport (ns/elem) | Speedup | Max Abs Error | Max Rel Error | Max ULP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `highway_exp_f32` | 2.167 | 0.256 | **8.47x** | 3.200e+01 | 1.670e-07 | 2 |
| `highway_exp2_f32` | 2.137 | 0.241 | **8.86x** | 1.280e+02 | 1.848e-07 | 2 |
| `highway_tanh_f32` | 2.962 | 0.395 | **7.50x** | 8.941e-08 | 1.678e-04 | 1760 |
