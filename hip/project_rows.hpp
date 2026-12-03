// Runtime residual-writer projection kernel for Gemma 4.
#ifndef GUFO_MODELS_GEMMA4_HIP_PROJECT_ROWS_HPP_
#define GUFO_MODELS_GEMMA4_HIP_PROJECT_ROWS_HPP_

#include <hip/hip_runtime.h>

namespace gufo::models::gemma4::rocm {

inline constexpr int kProjectRankMax = 4;

/// Scales of one writer's directions (unused ranks zero).
struct ProjectScales {
  float s[kProjectRankMax] = {};
  int rank = 0;
};

/// For each of `rows` rows of `y` (stride `hidden`): with `c` the row's
/// strength (`row_lambda[row]`, or `lambda` when that is null), replaces the
/// row by `y - c * sum_k s_k (y . v_k) v_k`. Every dot is taken on the
/// incoming row, in a fixed reduction order, so a row's result does not
/// depend on the other rows of the launch. `dirs` holds `scales.rank` unit
/// directions of `hidden` floats. A row whose strength is zero is not
/// touched. Launches nothing when the scalar strength is zero and no per-row
/// array is given.
void ProjectWriterRows(hipStream_t stream, float* y, int rows, int hidden,
                       const float* dirs, const ProjectScales& scales,
                       float lambda, const float* row_lambda);

}  // namespace gufo::models::gemma4::rocm

#endif  // GUFO_MODELS_GEMMA4_HIP_PROJECT_ROWS_HPP_
