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

#include <cmath>
#include <cstddef>
#include <vector>

#include "hwy/aligned_allocator.h"
#include "hwy/base.h"

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hwy/contrib/algo/softmax_test.cc"  //NOLINT
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
#include "hwy/contrib/algo/softmax-inl.h"
#include "hwy/tests/test_util-inl.h"
// clang-format on

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

// Double-precision scalar reference softmax.
template <typename T>
void ReferenceSoftmax(const T* in, size_t count, std::vector<double>& ref) {
  ref.resize(count);
  if (count == 0) return;

  double max_val = static_cast<double>(in[0]);
  for (size_t i = 1; i < count; ++i) {
    const double v = static_cast<double>(in[i]);
    if (v > max_val) max_val = v;
  }

  double sum = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double e = std::exp(static_cast<double>(in[i]) - max_val);
    ref[i] = e;
    sum += e;
  }

  const double inv = 1.0 / sum;
  for (size_t i = 0; i < count; ++i) {
    ref[i] *= inv;
  }
}

template <class D>
void VerifySoftmax(D d, const TFromD<D>* in, size_t count, size_t misalign_out,
                   bool in_place) {
  using T = TFromD<D>;
  const T sentinel = static_cast<T>(-99.5);
  AlignedPtr<T> pout = AllocateAligned<T>(misalign_out + count + 1);
  HWY_ASSERT(pout);

  for (size_t i = 0; i < misalign_out; ++i) {
    pout[i] = sentinel;
  }
  T* out = pout.get() + misalign_out;
  for (size_t i = 0; i < count; ++i) {
    out[i] = in_place ? in[i] : sentinel;
  }
  out[count] = sentinel;

  std::vector<double> ref;
  ReferenceSoftmax(in, count, ref);

  if (in_place) {
    Softmax(d, out, count, out);
  } else {
    Softmax(d, in, count, out);
  }

  // Ensure no out-of-bound writes.
  for (size_t i = 0; i < misalign_out; ++i) {
    HWY_ASSERT_EQ(sentinel, pout[i]);
  }
  HWY_ASSERT_EQ(sentinel, out[count]);

  if (count == 0) return;

  const double prob_tol = (sizeof(T) == 4) ? 2e-6 : 1e-13;
  const double sum_tol = (sizeof(T) == 4) ? 5e-6 : 1e-12;

  double actual_sum = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double actual = static_cast<double>(out[i]);
    actual_sum += actual;
    const double err = std::abs(actual - ref[i]);
    if (!(err <= prob_tol)) {
      HWY_ABORT("Softmax mismatch at i=%zu (count=%zu, sizeof(T)=%zu): "
                "expected %.12g, got %.12g, err=%.3e > tol=%.3e",
                i, count, sizeof(T), ref[i], actual, err, prob_tol);
    }
  }

  const double sum_err = std::abs(actual_sum - 1.0);
  if (!(sum_err <= sum_tol)) {
    HWY_ABORT("Softmax sum mismatch (count=%zu, sizeof(T)=%zu): "
              "sum=%.12g, |sum-1|=%.3e > tol=%.3e",
              count, sizeof(T), actual_sum, sum_err, sum_tol);
  }
}

struct TestSoftmax {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D d) const {
    // 1. count == 0 (nullptr safe and sentinel safe).
    Softmax(d, static_cast<const T*>(nullptr), 0, static_cast<T*>(nullptr));
    VerifySoftmax(d, static_cast<const T*>(nullptr), 0, 1, /*in_place=*/false);

    // 2. count == 1 with normal, large positive, and large negative values.
    const T single_vals[] = {static_cast<T>(0.0), static_cast<T>(42.0),
                             static_cast<T>(1000.0), static_cast<T>(-1000.0)};
    for (T v : single_vals) {
      VerifySoftmax(d, &v, 1, 0, /*in_place=*/false);
      VerifySoftmax(d, &v, 1, 1, /*in_place=*/true);
    }

    // 3. Lengths 1..65 plus 512 and 1024 (covering 2x-unrolled, 1x, and tail).
    std::vector<size_t> lengths;
    for (size_t len = 1; len <= 65; ++len) {
      lengths.push_back(len);
    }
    lengths.push_back(512);
    lengths.push_back(1024);

    for (size_t count : lengths) {
      AlignedPtr<T> pin = AllocateAligned<T>(count + 3);
      HWY_ASSERT(pin);
      const size_t misalign_in = count % 3;
      const size_t misalign_out = (count + 1) % 3;
      T* in = pin.get() + misalign_in;
      for (size_t i = 0; i < count; ++i) {
        const double phase = 0.13 * static_cast<double>(i);
        in[i] = static_cast<T>(5.0 * std::sin(phase) +
                               2.0 * std::cos(phase * 0.37));
      }
      VerifySoftmax(d, in, count, misalign_out, /*in_place=*/false);
      if (count <= 65 || count == 512) {
        VerifySoftmax(d, in, count, misalign_out, /*in_place=*/true);
      }
    }

    // 4. Identical values (uniform distribution = 1 / count).
    for (size_t count : {size_t{1}, size_t{7}, size_t{25}, size_t{64}}) {
      std::vector<T> uniform(count, static_cast<T>(3.5));
      VerifySoftmax(d, uniform.data(), count, 0, /*in_place=*/false);
    }

    // 5. Large positive and negative shifts (+1000, -1000) for shift invariance.
    const size_t shift_count = 37;
    std::vector<T> base(shift_count);
    std::vector<T> pos_shift(shift_count);
    std::vector<T> neg_shift(shift_count);
    for (size_t i = 0; i < shift_count; ++i) {
      const double v = -4.0 + 0.25 * static_cast<double>(i);
      base[i] = static_cast<T>(v);
      pos_shift[i] = static_cast<T>(v + 1000.0);
      neg_shift[i] = static_cast<T>(v - 1000.0);
    }
    VerifySoftmax(d, base.data(), shift_count, 0, /*in_place=*/false);
    VerifySoftmax(d, pos_shift.data(), shift_count, 1, /*in_place=*/false);
    VerifySoftmax(d, neg_shift.data(), shift_count, 2, /*in_place=*/false);
  }
};

void TestAllSoftmax() {
  ForFloat3264Types(ForPartialVectors<TestSoftmax>());
}

}  // namespace
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
namespace {
HWY_BEFORE_TEST(SoftmaxTest);
HWY_EXPORT_AND_TEST_P(SoftmaxTest, TestAllSoftmax);
HWY_AFTER_TEST();
}  // namespace
}  // namespace hwy
HWY_TEST_MAIN();
#endif  // HWY_ONCE
