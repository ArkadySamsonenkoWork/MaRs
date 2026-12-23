#include "interval_candidates.h"

#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

namespace mars_resfield {

template <bool reduce>
at::Tensor screen(const at::Tensor& low, const at::Tensor& high, const at::Tensor& pairs,
                  const at::Tensor& frequency, const std::optional<at::Tensor>& bound,
                  const std::optional<at::Tensor>& loop) {
  check(low, high, pairs, frequency, bound, loop);
  const auto rows = low.size(0), dim = low.size(1), count = pairs.size(1);
  auto out = reduce ? at::empty({rows}, low.options().dtype(at::kBool))
                    : at::empty({rows, count}, low.options().dtype(at::kBool));
  if (out.numel() == 0) {
    return out;
  }
  const auto lo = low.contiguous(), hi = high.contiguous(), indices = pairs.contiguous();
  const auto limits = bound ? bound->contiguous() : at::Tensor{};
  const auto flags = loop ? loop->contiguous() : at::Tensor{};
  const auto* level = indices.const_data_ptr<int64_t>();
  const auto* allow = loop ? flags.const_data_ptr<bool>() : nullptr;
  auto* output = out.mutable_data_ptr<bool>();
  AT_DISPATCH_FLOATING_TYPES(low.scalar_type(), "mars_resfield_screen_cpu", [&] {
    const auto* a = lo.const_data_ptr<scalar_t>();
    const auto* b = hi.const_data_ptr<scalar_t>();
    const auto* limit = bound ? limits.const_data_ptr<scalar_t>() : nullptr;
    const auto omega = *frequency.const_data_ptr<scalar_t>();
    at::parallel_for(0, rows, std::max<int64_t>(1, 16384 / std::max<int64_t>(1, count)),
                    [&](int64_t first, int64_t last) {
      for (auto row = first; row < last; ++row) {
        const auto offset = row * dim;
        const bool looping = allow && allow[row];
        const auto threshold = looping ? limit[row] : scalar_t(0);
        bool found = false;
        for (int64_t pair = 0; pair < count; ++pair) {
          const auto i = level[pair], j = level[count + pair];
          // Invalid pairs are not candidates, as in the CUDA kernel.
          const bool valid = i >= 0 && i < dim && j >= 0 && j < dim && candidate(a[offset+j] - a[offset+i] - omega,
                                       b[offset+j] - b[offset+i] - omega, omega, threshold, looping);
          if constexpr (reduce) {
            if (valid) {
              found = true;
              break;
            }
          } else {
            output[row * count + pair] = valid;
          }
        }
        if constexpr (reduce) {
          output[row] = found;
        }
      }
    });
  });
  return out;
}

}

TORCH_LIBRARY_FRAGMENT(mars_resfield, m) {
  m.def("active_rows_cpu(Tensor low, Tensor high, Tensor pairs, Tensor frequency, Tensor? bound, Tensor? loop) -> Tensor");
  m.def("candidate_mask_cpu(Tensor low, Tensor high, Tensor pairs, Tensor frequency, Tensor? bound, Tensor? loop) -> Tensor");
}

TORCH_LIBRARY_IMPL(mars_resfield, CPU, m) {
  m.impl("active_rows_cpu", mars_resfield::screen<true>);
  m.impl("candidate_mask_cpu", mars_resfield::screen<false>);
}
