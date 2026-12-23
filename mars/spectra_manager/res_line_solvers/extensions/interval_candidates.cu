#include "interval_candidates.h"

#include <algorithm>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

namespace mars_resfield {

template <class T>
__global__ void screen_rows_kernel(const T* low, const T* high, const int64_t* levels,
                                   const T* frequency, const T* bounds, const bool* flags,
                                   int64_t rows, int64_t dim, int64_t count, bool* output) {
  constexpr int warp = 32;
  const int lane = threadIdx.x % warp;
  // Each warp tests one row at a time; all lanes participate in the vote.
  for (int64_t row = int64_t(blockIdx.x) * (blockDim.x / warp) + threadIdx.x / warp;
       row < rows; row += int64_t(gridDim.x) * (blockDim.x / warp)) {
    const auto offset = row * dim;
    const bool looping = flags && flags[row];
    const auto bound = looping ? bounds[row] : T(0);
    const auto omega = *frequency;
    bool found = false;
    for (int64_t first = 0; first < count && !found; first += warp) {
      const auto pair = first + lane;
      bool valid = false;
      if (pair < count) {
        const auto i = levels[pair], j = levels[count + pair];
        if (i >= 0 && i < dim && j >= 0 && j < dim) {
          valid = candidate(low[offset+j] - low[offset+i] - omega,
                            high[offset+j] - high[offset+i] - omega, omega, bound, looping);
        }
      }
      found = __any_sync(0xffffffff, valid);
    }
    if (lane == 0) {
      output[row] = found;
    }
  }
}

template <bool reduce, class T>
__global__ void screen_kernel(const T* low, const T* high, const int64_t* levels,
                              const T* frequency, const T* bounds, const bool* flags,
                              int64_t rows, int64_t dim, int64_t count, bool* output) {
  const auto size = reduce ? rows : rows * count;
  for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       index < size; index += int64_t(gridDim.x) * blockDim.x) {
    const auto row = reduce ? index : index / count;
    const auto first = reduce ? 0 : index % count;
    const auto last = reduce ? count : first + 1;
    const auto offset = row * dim;
    const bool looping = flags && flags[row];
    const auto bound = looping ? bounds[row] : T(0);
    const auto omega = *frequency;
    bool found = false;
    for (auto pair = first; pair < last && !found; ++pair) {
      const auto i = levels[pair], j = levels[count + pair];
      if (i >= 0 && i < dim && j >= 0 && j < dim) {
        found = candidate(low[offset+j] - low[offset+i] - omega,
                          high[offset+j] - high[offset+i] - omega, omega, bound, looping);
      }
    }
    output[index] = found;
  }
}

template <bool reduce>
at::Tensor screen(const at::Tensor& low, const at::Tensor& high, const at::Tensor& pairs,
                  const at::Tensor& frequency, const std::optional<at::Tensor>& bound,
                  const std::optional<at::Tensor>& loop) {
  check(low, high, pairs, frequency, bound, loop);
  const c10::cuda::CUDAGuard guard(low.device());
  const auto rows = low.size(0), dim = low.size(1), count = pairs.size(1);
  auto out = reduce ? at::empty({rows}, low.options().dtype(at::kBool))
                    : at::empty({rows, count}, low.options().dtype(at::kBool));
  if (out.numel() == 0) {
    return out;
  }
  const auto lo = low.contiguous(), hi = high.contiguous(), indices = pairs.contiguous();
  const auto limits = bound ? bound->contiguous() : at::Tensor{};
  const auto flags = loop ? loop->contiguous() : at::Tensor{};
  constexpr int threads = 128;
  const auto blocks = std::min<int64_t>(65535, 1 + (out.numel() - 1) / threads);
  const auto stream = at::cuda::getCurrentCUDAStream(low.get_device());
  AT_DISPATCH_FLOATING_TYPES(low.scalar_type(), "mars_resfield_screen_cuda", [&] {
    const auto* left = lo.const_data_ptr<scalar_t>();
    const auto* right = hi.const_data_ptr<scalar_t>();
    const auto* levels = indices.const_data_ptr<int64_t>();
    const auto* omega = frequency.const_data_ptr<scalar_t>();
    const auto* thresholds = bound ? limits.const_data_ptr<scalar_t>() : nullptr;
    const auto* looping = loop ? flags.const_data_ptr<bool>() : nullptr;
    auto* output = out.mutable_data_ptr<bool>();
    if constexpr (reduce) {
      screen_rows_kernel<<<std::min<int64_t>(65535, 1 + (rows - 1) / (threads / 32)), threads, 0, stream>>>(
          left, right, levels, omega, thresholds, looping, rows, dim, count, output);
    } else {
      screen_kernel<false><<<blocks, threads, 0, stream>>>(
          left, right, levels, omega, thresholds, looping, rows, dim, count, output);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}

TORCH_LIBRARY_FRAGMENT(mars_resfield, m) {
  m.def("active_rows_cuda(Tensor low, Tensor high, Tensor pairs, Tensor frequency, Tensor? bound, Tensor? loop) -> Tensor");
  m.def("candidate_mask_cuda(Tensor low, Tensor high, Tensor pairs, Tensor frequency, Tensor? bound, Tensor? loop) -> Tensor");
}

TORCH_LIBRARY_IMPL(mars_resfield, CUDA, m) {
  m.impl("active_rows_cuda", mars_resfield::screen<true>);
  m.impl("candidate_mask_cuda", mars_resfield::screen<false>);
}
