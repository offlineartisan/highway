// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0
// SPDX-License-Identifier: BSD-3-Clause
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Per-target include guard
#if defined(HIGHWAY_HWY_CONTRIB_ALGO_SOFTMAX_INL_H_) == \
    defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef HIGHWAY_HWY_CONTRIB_ALGO_SOFTMAX_INL_H_
#undef HIGHWAY_HWY_CONTRIB_ALGO_SOFTMAX_INL_H_
#else
#define HIGHWAY_HWY_CONTRIB_ALGO_SOFTMAX_INL_H_
#endif

#include <stddef.h>

#include "hwy/contrib/math/math-inl.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {

// Computes the numerically stable softmax of `in[0, count)` into
// `out[0, count)` without any scratch buffer:
//   out[i] = exp(in[i] - max(in)) / sum_j exp(in[j] - max(in))
//
// Supports both out-of-place (`in != out`) and in-place (`in == out`) calls.
// If `count == 0`, returns without reading or writing memory.
template <class D, typename T = TFromD<D>, HWY_IF_NOT_SPECIAL_FLOAT_D(D)>
void Softmax(D d, const T* in, size_t count, T* out) {
  if (HWY_UNLIKELY(count == 0)) return;

  const size_t N = Lanes(d);

  // Pass 1: 2x-unrolled max reduction.
  const Vec<D> vneg_inf = Set(d, hwy::NegativeInfOrLowestValue<T>());
  Vec<D> vmax0 = vneg_inf;
  Vec<D> vmax1 = vneg_inf;
  size_t i = 0;
  if (count >= 2 * N) {
    for (; i <= count - 2 * N; i += 2 * N) {
      vmax0 = Max(vmax0, LoadU(d, in + i));
      vmax1 = Max(vmax1, LoadU(d, in + i + N));
    }
  }
  vmax0 = Max(vmax0, vmax1);
  for (; i + N <= count; i += N) {
    vmax0 = Max(vmax0, LoadU(d, in + i));
  }
  if (i < count) {
    const size_t remaining = count - i;
    vmax0 = Max(vmax0, LoadNOr(vneg_inf, d, in + i, remaining));
  }
  const T max_val = ReduceMax(d, vmax0);

  // Pass 2: fused exp(x - max) stored to `out` + 2x-unrolled sum accumulation.
  const Vec<D> vmax = Set(d, max_val);
  Vec<D> vsum0 = Zero(d);
  Vec<D> vsum1 = Zero(d);
  i = 0;
  if (count >= 2 * N) {
    for (; i <= count - 2 * N; i += 2 * N) {
      const Vec<D> e0 = Exp(d, Sub(LoadU(d, in + i), vmax));
      const Vec<D> e1 = Exp(d, Sub(LoadU(d, in + i + N), vmax));
      StoreU(e0, d, out + i);
      StoreU(e1, d, out + i + N);
      vsum0 = Add(vsum0, e0);
      vsum1 = Add(vsum1, e1);
    }
  }
  vsum0 = Add(vsum0, vsum1);
  for (; i + N <= count; i += N) {
    const Vec<D> e = Exp(d, Sub(LoadU(d, in + i), vmax));
    StoreU(e, d, out + i);
    vsum0 = Add(vsum0, e);
  }
  if (i < count) {
    const size_t remaining = count - i;
    const Mask<D> mask = FirstN(d, remaining);
    const Vec<D> v = LoadNOr(vmax, d, in + i, remaining);
    const Vec<D> e = IfThenElseZero(mask, Exp(d, Sub(v, vmax)));
    StoreN(e, d, out + i, remaining);
    vsum0 = Add(vsum0, e);
  }
  const T sum = ReduceSum(d, vsum0);

  // Pass 3: 2x-unrolled normalization by 1 / sum.
  const Vec<D> vinv = Set(d, static_cast<T>(1.0) / sum);
  i = 0;
  if (count >= 2 * N) {
    for (; i <= count - 2 * N; i += 2 * N) {
      StoreU(Mul(LoadU(d, out + i), vinv), d, out + i);
      StoreU(Mul(LoadU(d, out + i + N), vinv), d, out + i + N);
    }
  }
  for (; i + N <= count; i += N) {
    StoreU(Mul(LoadU(d, out + i), vinv), d, out + i);
  }
  if (i < count) {
    const size_t remaining = count - i;
    StoreN(Mul(LoadN(d, out + i, remaining), vinv), d, out + i, remaining);
  }
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#endif  // HIGHWAY_HWY_CONTRIB_ALGO_SOFTMAX_INL_H_
