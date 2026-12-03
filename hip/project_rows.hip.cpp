// Runtime residual-writer projection kernel for Gemma 4.
#include "hip/project_rows.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::models::gemma4::rocm {
namespace {

constexpr unsigned kThreads = 256;

// One block per row. Each thread keeps strided partial dots for every rank,
// then a shared-memory tree reduces them in a fixed order, so the result does
// not depend on scheduling or on the other rows. A zero strength returns
// before touching the row: an unsteered row keeps its exact bits.
__global__ void __launch_bounds__(kThreads)
    ProjectWriterRowsKernel(float* __restrict__ y, int hidden,
                            const float* __restrict__ dirs,
                            ProjectScales scales, float lambda,
                            const float* __restrict__ row_lambda) {
  const int row = static_cast<int>(blockIdx.x);
  const float c = row_lambda != nullptr ? row_lambda[row] : lambda;
  if (c == 0.0F) {
    return;
  }
  float* const out = y + static_cast<std::size_t>(row) * hidden;
  const int rank = scales.rank;
  float partial[kProjectRankMax] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (int i = static_cast<int>(threadIdx.x); i < hidden;
       i += static_cast<int>(kThreads)) {
    const float x = out[i];
#pragma unroll
    for (int k = 0; k < kProjectRankMax; ++k) {
      if (k < rank) {
        partial[k] = __fmaf_rn(
            x, dirs[static_cast<std::size_t>(k) * hidden + i], partial[k]);
      }
    }
  }
  __shared__ float sums[kProjectRankMax][kThreads];
#pragma unroll
  for (int k = 0; k < kProjectRankMax; ++k) {
    sums[k][threadIdx.x] = partial[k];
  }
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (int k = 0; k < kProjectRankMax; ++k) {
        sums[k][threadIdx.x] =
            __fadd_rn(sums[k][threadIdx.x], sums[k][threadIdx.x + stride]);
      }
    }
    __syncthreads();
  }
  float amount[kProjectRankMax];
#pragma unroll
  for (int k = 0; k < kProjectRankMax; ++k) {
    amount[k] = k < rank ? c * scales.s[k] * sums[k][0] : 0.0F;
  }
  for (int i = static_cast<int>(threadIdx.x); i < hidden;
       i += static_cast<int>(kThreads)) {
    float v = out[i];
#pragma unroll
    for (int k = 0; k < kProjectRankMax; ++k) {
      if (k < rank) {
        v = __fmaf_rn(-amount[k], dirs[static_cast<std::size_t>(k) * hidden + i],
                      v);
      }
    }
    out[i] = v;
  }
}

}  // namespace

void ProjectWriterRows(hipStream_t stream, float* y, int rows, int hidden,
                       const float* dirs, const ProjectScales& scales,
                       float lambda, const float* row_lambda) {
  if (rows <= 0 || dirs == nullptr || scales.rank <= 0 ||
      (row_lambda == nullptr && lambda == 0.0F)) {
    return;
  }
  ProjectWriterRowsKernel<<<static_cast<unsigned>(rows), kThreads, 0,
                            stream>>>(y, hidden, dirs, scales, lambda,
                                      row_lambda);
}

}  // namespace gufo::models::gemma4::rocm
