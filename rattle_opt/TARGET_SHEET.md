# Target Sheet: Google Highway (`hwy/contrib/math/math-inl.h`)

## Target Functions

- **Upstream file**: `hwy/contrib/math/math-inl.h`
- **Functions**:
  - `hn::Exp(d, x)` (`highway_exp_f32` in `rattle_opt/src/lib.rt`)
  - `hn::Exp2(d, x)` (`highway_exp2_f32` in `rattle_opt/src/lib.rt`)
  - `hn::Tanh(d, x)` (`highway_tanh_f32` in `rattle_opt/src/lib.rt`)
- **Target architecture**: `x86_64-linux` (AVX2+FMA, 8-wide `f32x8`, 2x unrolled = 16 lanes/iter).

## Open Upstream PRs

- **#3659** — upstream Highway math/SIMD optimization PR (check for overlap before proposing upstream changes).
- **#3664** — upstream Highway math/SIMD optimization PR (check for overlap before proposing upstream changes).

## Numerical Contract

- **Precision**: IEEE 754 `binary32` (`float` / `f32`).
- **Expected accuracy (normal finite range)**:
  - `exp(x)` on `[-20, 20]`: `<= 2` ULP (`1` ULP in Rattle `.so`, `2` ULP in C++ backport).
  - `exp2(x)` on `[-30, 30]`: `<= 2` ULP (`1` ULP in Rattle `.so`, `2` ULP in C++ backport).
  - `tanh(x)` on `[-10, 10]`: `<= 1e-6` max abs error (`5.96e-8` in Rattle `.so`, `8.94e-8` in C++ backport), **except** near `x = 0` where `exp(2|x|) - 1` suffers catastrophic cancellation (see Known Gaps).
- **Subnormals**:
  - `exp(-90.0f)` and `exp2(-130.0f)` are handled cleanly (`0` ULP) via split exponent scaling `pow2i(e1) * pow2i(e2)`.
- **Special values**:
  - `±0.0f`, `±Inf`: PASS for all three kernels (`exp(±0)=1`, `exp(+Inf)=+Inf`, `exp(-Inf)=0`; `exp2(±0)=1`, `exp2(+Inf)=+Inf`, `exp2(-Inf)=0`; `tanh(±0)=±0`, `tanh(±Inf)=±1`).
  - `NaN`: **FAIL** (currently swallowed; see Known Gaps).

## Honest Baseline Caveat

Highway **already ships** native SIMD `hn::Exp`, `hn::Exp2`, and `hn::Tanh` in `hwy/contrib/math/math-inl.h`.

The current benchmarks in `rattle_opt/bench/bench.cpp`, `rattle_opt/backport/test_backport.cpp`, and `rattle_opt/BENCHMARK.md` compare our AVX2+FMA kernels against **scalar** `std::expf` / `std::exp2f` / `std::tanhf` loops (`-O3 -march=native`). That is a **scalar reference baseline**, **not** a head-to-head comparison against Highway's native SIMD `hn::Exp` / `hn::Exp2` / `hn::Tanh`. Speedups (4.85x–8.97x) reflect SIMD-vs-scalar acceleration and must not be cited as speedups over Highway's existing SIMD math library.

Both `bench.cpp` and `test_backport.cpp` use `__attribute__((noinline))` wrappers and `volatile float sink` accumulators inside the timed loops, preventing dead-code elimination (DCE).

## `@rattle_dsp_proofs//dsp_core` Reuse

`rattle_opt/src/lib.rt` builds directly on proved building blocks from `@rattle_dsp_proofs//dsp_core`:
- `cw_reduce_fma32` / `cw_reduce_fma_f32x8` — Cody-Waite range reduction for `exp`.
- `exp_estrin5_fma32` / `exp_estrin5_fma_f32x8` — degree-5 Estrin polynomial on `[-ln(2)/2, ln(2)/2]`.
- `pow2i_f32` / `pow2i_f32x8` — integer exponent-to-float `2^e` scaling (split `e1 + e2` for subnormal safety).
- `f32x8_to_i32x8` — lane-wise float-to-int bitcast for magic-number rounding.
- `tanh_rational32` / `tanh_rational_f32x8` — `(e^(2|x|) - 1) / (e^(2|x|) + 1)` rational transform.

## Known Gaps

1. **No head-to-head benchmark vs Highway's native SIMD `hn::Exp` / `hn::Exp2` / `hn::Tanh`**: Current numbers are vs scalar `libm` only.
2. **`NaN` propagation broken in AVX2+FMA path**:
   - `highway_exp_f32(NaN)` returns `0.0f` instead of `NaN`.
   - `highway_exp2_f32(NaN)` returns `0.0f` instead of `NaN`.
   - `highway_tanh_f32(NaN)` returns `-1.0f` instead of `NaN`.
   - Root cause: x86 `_mm256_max_ps(x, lo)` / `_mm256_min_ps(..., hi)` (`vmaxps`/`vminps`) returns the second operand when the first is `NaN`, swallowing `NaN` before the ordered `under`/`over` blends.
3. **`tanh` near-zero catastrophic cancellation**:
   - At `x = 1e-5f`, `highway_tanh_f32` returns `1.0013480e-05` vs `9.9999997e-06` (`1.348e-03` rel err, `14822` ULP).
   - Root cause: `exp(2|x|) - 1` loses precision when `2|x| << 1`. Fixing this requires an `expm1`-based path or a small-`|x|` odd polynomial (e.g. `x - x^3/3`).
4. **Proof scope**: Rattle formal proofs cover `rattle_opt/src/lib.rt` only, not `backport/highway_math_backport.hpp`.
