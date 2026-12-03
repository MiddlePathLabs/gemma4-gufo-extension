// Runtime residual-writer projection for Gemma 4: the loader.
#ifndef GUFO_MODELS_GEMMA4_WRITER_PROJECTION_HPP_
#define GUFO_MODELS_GEMMA4_WRITER_PROJECTION_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::gemma4 {

/// Directions one writer of one layer may carry.
inline constexpr std::uint32_t kMaxWriterRank = 4;

/// The two residual writers of a Gemma 4 layer the projection can steer: the
/// attention output projection (`attn_output`, HF `self_attn.o_proj`) and the
/// dense MLP's down projection (`ffn_down`, HF `mlp.down_proj`). The routed
/// experts of the mixture-of-experts models are not a writer here.
enum class Writer : std::uint32_t { kAttention = 0, kFfn = 1 };
inline constexpr std::uint32_t kWriterCount = 2;

/// A runtime low-rank projection of each layer's residual writers, read from
/// a direction GGUF. For a steered request every forward replaces a steered
/// writer's output `y` (before Gemma's post-attention or post-FFN norm reads
/// it) by `y - lambda * sum_k s_k (y . v_k) v_k`, with every dot taken on the
/// incoming row. `v_k` are unit directions and `s_k` their scales. With one
/// direction this serves the abliterated writer `(I - s v v^T) W` without
/// editing the GGUF: abliteration rewrites exactly these two writers.
struct WriterProjection {
  /// `[writer][layer][kMaxWriterRank][hidden]` unit directions; unused ranks
  /// keep zero rows and zero scales.
  std::vector<float> directions;
  /// `[writer][layer][kMaxWriterRank]` scales.
  std::vector<float> scales;
  /// `[writer][layer]` directions each writer carries (0 = unsteered).
  std::vector<std::uint32_t> ranks;
  std::uint32_t num_layers = 0;
  std::uint32_t hidden = 0;
  std::uint32_t first_layer = 0;  ///< Inclusive steered range.
  std::uint32_t last_layer = 0;
  std::uint32_t steered = 0;  ///< Writers with rank > 0.

  [[nodiscard]] bool Empty() const noexcept { return steered == 0; }
  /// Directions writer `w` of `layer` applies, 0 outside the steered range.
  [[nodiscard]] std::uint32_t Rank(Writer w,
                                   std::uint32_t layer) const noexcept {
    if (layer < first_layer || layer > last_layer || layer >= num_layers) {
      return 0;
    }
    return ranks[Index(w, layer)];
  }
  [[nodiscard]] std::size_t Index(Writer w,
                                  std::uint32_t layer) const noexcept {
    return static_cast<std::size_t>(w) * num_layers + layer;
  }
  [[nodiscard]] const float* Directions(Writer w,
                                        std::uint32_t layer) const noexcept {
    return directions.data() + Index(w, layer) * kMaxWriterRank * hidden;
  }
  [[nodiscard]] const float* Scales(Writer w,
                                    std::uint32_t layer) const noexcept {
    return scales.data() + Index(w, layer) * kMaxWriterRank;
  }
};

/// Parses a direction GGUF with F32 tensors `projection.attn.N` and
/// `projection.ffn.N` (layer N) of `hidden * R` elements, `ne = [hidden, R]`,
/// `1 <= R <= kMaxWriterRank`: R columns of `hidden` floats. Each column's
/// norm becomes its scale and the column is normalized. Unknown
/// `projection.*` tensors, layers past the model and all-zero tensors are
/// ignored with a warning; non-finite values, a wrong element count or type,
/// or a file with no usable tensor fail the load. A `projection.model_hint`
/// other than `gemma4` warns, as do columns of one writer that are not
/// orthogonal (the operator is then `I - V S V^T`, not a projection).
[[nodiscard]] bool LoadWriterProjection(const std::string& path,
                                        std::uint32_t num_layers,
                                        std::uint32_t hidden,
                                        WriterProjection* out,
                                        std::string* error_msg,
                                        std::string* warning = nullptr);

/// Restricts a loaded projection to the inclusive layer range `spec`
/// ("LO-HI"); empty keeps every layer. Malformed or out-of-range specs are
/// rejected, never clamped.
[[nodiscard]] bool SelectWriterProjectionLayers(std::string_view spec,
                                                WriterProjection* projection,
                                                std::string* error_msg);

/// SHA-256 over the shape, steered range, ranks, scales and directions.
[[nodiscard]] std::string WriterProjectionFingerprint(
    const WriterProjection& projection);

/// Writers inside the steered range that carry directions.
[[nodiscard]] std::uint32_t SteeredWriters(const WriterProjection& projection);

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_WRITER_PROJECTION_HPP_
