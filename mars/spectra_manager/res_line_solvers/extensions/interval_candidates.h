#pragma once

#include <ATen/ATen.h>
#include <limits>
#include <optional>

#if defined(__CUDACC__)
#define MARS_HOST_DEVICE __host__ __device__
#else
#define MARS_HOST_DEVICE
#endif

namespace mars_resfield {

// Test Eq. (13) and, for looping transitions, Eq. (15) of Stoll and Schweiger.
// bound = 2 * lambda * delta_B, in the same units as a and b.
template <class T>
MARS_HOST_DEVICE bool candidate(T a, T b, T frequency, T bound, bool loop) {
  const bool change = (a <= 0 && b >= 0) || (a >= 0 && b <= 0);
  if (change || !loop) {
    return change;
  }
  const T sum = a + b;
  const T margin = T(8) * std::numeric_limits<T>::epsilon() *
                   ((a < 0 ? -a : a) + (b < 0 ? -b : b) + frequency);
  return (sum < 0 ? -sum : sum) <= bound + margin;
}

inline void check(const at::Tensor& lo, const at::Tensor& hi, const at::Tensor& pairs,
                  const at::Tensor& frequency, const std::optional<at::Tensor>& bound,
                  const std::optional<at::Tensor>& loop) {
  TORCH_CHECK(lo.scalar_type() == at::kFloat || lo.scalar_type() == at::kDouble,
              "Expected float32 or float64 energies.");
  TORCH_CHECK(lo.dim() == 2 && lo.sizes() == hi.sizes(), "Expected equal energy matrices.");
  TORCH_CHECK(lo.device() == hi.device() && lo.device() == pairs.device() &&
              lo.device() == frequency.device(), "Expected inputs on the same device.");
  TORCH_CHECK(lo.scalar_type() == hi.scalar_type() && lo.scalar_type() == frequency.scalar_type() &&
              frequency.numel() == 1, "Expected matching energy types and scalar frequency.");
  TORCH_CHECK(pairs.dim() == 2 && pairs.size(0) == 2 && pairs.scalar_type() == at::kLong,
              "Expected two rows of int64 level indices.");
  TORCH_CHECK(bound.has_value() == loop.has_value(), "Supply both looping arguments together.");
  if (bound) {
    TORCH_CHECK(bound->numel() == lo.size(0) && loop->numel() == lo.size(0) &&
                bound->device() == lo.device() && loop->device() == lo.device() &&
                bound->scalar_type() == lo.scalar_type() && loop->scalar_type() == at::kBool,
                "Expected one matched bound and flag per row.");
  }
}

}
