#include "writer_projection.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sha256.hpp>
#include <span>
#include <string>
#include <system_error>
#include <utility>

namespace gufo::models::gemma4 {
namespace {

struct Site {
  std::string_view prefix;
  Writer writer;
};
constexpr std::array<Site, kWriterCount> kSites{{
    {"projection.attn.", Writer::kAttention},
    {"projection.ffn.", Writer::kFfn},
}};
// Columns whose cosine exceeds this are reported as not orthogonal.
constexpr double kOrthogonalTolerance = 1e-3;

bool Fail(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
  return false;
}

void Warn(std::string* warning, const std::string& message) {
  if (warning == nullptr) {
    return;
  }
  if (!warning->empty()) {
    *warning += "; ";
  }
  *warning += message;
}

bool ParseUint(std::string_view text, std::uint32_t* value) {
  const auto* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(text.data(), end, *value);
  return !text.empty() && ec == std::errc{} && ptr == end;
}

template <class T>
void HashValues(crypto::Sha256Hasher& hasher, std::span<const T> values) {
  hasher.Update({reinterpret_cast<const std::uint8_t*>(values.data()),
                 values.size_bytes()});
}

}  // namespace

bool LoadWriterProjection(const std::string& path, std::uint32_t num_layers,
                          std::uint32_t hidden, WriterProjection* out,
                          std::string* error_msg, std::string* warning) {
  if (out == nullptr) {
    return Fail(error_msg, "projection output is null");
  }
  if (num_layers == 0 || hidden == 0) {
    return Fail(error_msg, "projection needs a model with layers");
  }
  std::string open_error;
  auto reader = core::GgufReader::OpenFile(path, &open_error);
  if (reader == nullptr) {
    return Fail(error_msg,
                "cannot open projection vector " + path + ": " + open_error);
  }
  if (const auto hint = reader->GetMetadataString("projection.model_hint");
      hint.has_value() && *hint != "gemma4") {
    Warn(warning, "projection vector " + path + " declares model_hint '" +
                      std::string(*hint) + "' but this model is 'gemma4'");
  }

  WriterProjection result;
  result.num_layers = num_layers;
  result.hidden = hidden;
  result.first_layer = 0;
  result.last_layer = num_layers - 1;
  const std::size_t writers = std::size_t{kWriterCount} * num_layers;
  result.directions.assign(writers * kMaxWriterRank * hidden, 0.0F);
  result.scales.assign(writers * kMaxWriterRank, 0.0F);
  result.ranks.assign(writers, 0);

  for (const auto& tensor : reader->GetTensors()) {
    if (!tensor.name.starts_with("projection.")) {
      continue;
    }
    const std::string name(tensor.name);
    const Site* site = nullptr;
    std::uint32_t layer = 0;
    for (const Site& candidate : kSites) {
      if (tensor.name.starts_with(candidate.prefix) &&
          ParseUint(tensor.name.substr(candidate.prefix.size()), &layer)) {
        site = &candidate;
        break;
      }
    }
    if (site == nullptr) {
      Warn(warning, "ignoring " + name +
                        ": expected projection.attn.N or projection.ffn.N");
      continue;
    }
    if (layer >= num_layers) {
      Warn(warning, "ignoring " + name + ": this model has layers 0.." +
                        std::to_string(num_layers - 1));
      continue;
    }
    const std::size_t count = tensor.ElementCount();
    if (tensor.type != core::GgmlType::kF32 || count == 0 ||
        count % hidden != 0 || count / hidden > kMaxWriterRank) {
      return Fail(error_msg, name + " must be F32 with " +
                                 std::to_string(hidden) + " x R elements, R <= " +
                                 std::to_string(kMaxWriterRank));
    }
    const auto rank = static_cast<std::uint32_t>(count / hidden);
    std::vector<float> cols(count);
    // GGUF aligns tensor data only to general.alignment; copy before reading.
    std::memcpy(cols.data(), tensor.data, count * sizeof(float));
    if (!std::all_of(cols.begin(), cols.end(),
                     [](float x) { return std::isfinite(x); })) {
      return Fail(error_msg, name + " contains non-finite values");
    }
    const std::size_t index = result.Index(site->writer, layer);
    float* dst = result.directions.data() + index * kMaxWriterRank * hidden;
    float* scale = result.scales.data() + index * kMaxWriterRank;
    std::fill(dst, dst + std::size_t{kMaxWriterRank} * hidden, 0.0F);
    std::fill(scale, scale + kMaxWriterRank, 0.0F);
    std::uint32_t kept = 0;
    for (std::uint32_t k = 0; k < rank; ++k) {
      const float* col = cols.data() + std::size_t{k} * hidden;
      double square_norm = 0.0;
      for (std::uint32_t i = 0; i < hidden; ++i) {
        square_norm += static_cast<double>(col[i]) * static_cast<double>(col[i]);
      }
      const double norm = std::sqrt(square_norm);
      if (norm == 0.0) {
        continue;
      }
      const auto s = static_cast<float>(norm);
      if (!std::isfinite(s)) {
        return Fail(error_msg, name + " has a norm beyond the F32 range");
      }
      float* row = dst + std::size_t{kept} * hidden;
      for (std::uint32_t i = 0; i < hidden; ++i) {
        row[i] = static_cast<float>(static_cast<double>(col[i]) / norm);
      }
      scale[kept++] = s;
    }
    if (kept == 0) {
      Warn(warning, "ignoring " + name + ": zero directions");
      continue;
    }
    for (std::uint32_t a = 0; a < kept; ++a) {
      for (std::uint32_t b = a + 1; b < kept; ++b) {
        const float* va = dst + std::size_t{a} * hidden;
        const float* vb = dst + std::size_t{b} * hidden;
        double dot = 0.0;
        for (std::uint32_t i = 0; i < hidden; ++i) {
          dot += static_cast<double>(va[i]) * static_cast<double>(vb[i]);
        }
        if (std::abs(dot) > kOrthogonalTolerance) {
          Warn(warning, name + " columns " + std::to_string(a) + " and " +
                            std::to_string(b) + " are not orthogonal (cos " +
                            std::to_string(dot) + ")");
        }
      }
    }
    if (result.ranks[index] == 0) {
      ++result.steered;
    }
    result.ranks[index] = kept;
  }
  if (result.steered == 0) {
    return Fail(error_msg,
                "projection vector " + path +
                    " carries no usable projection.attn.N or "
                    "projection.ffn.N tensors");
  }
  *out = std::move(result);
  return true;
}

bool SelectWriterProjectionLayers(std::string_view spec,
                                  WriterProjection* projection,
                                  std::string* error_msg) {
  if (projection == nullptr || projection->Empty()) {
    return Fail(error_msg, "no projection vector is loaded");
  }
  const std::uint32_t max_layer = projection->num_layers - 1;
  if (spec.empty()) {
    projection->first_layer = 0;
    projection->last_layer = max_layer;
    return true;
  }
  const auto dash = spec.find('-');
  std::uint32_t lo = 0;
  std::uint32_t hi = 0;
  if (dash == std::string_view::npos || !ParseUint(spec.substr(0, dash), &lo) ||
      !ParseUint(spec.substr(dash + 1), &hi)) {
    return Fail(error_msg,
                "projection layers '" + std::string(spec) + "' must be LO-HI");
  }
  if (lo > hi || hi > max_layer) {
    return Fail(error_msg, "projection layers '" + std::string(spec) +
                               "' must satisfy 0 <= LO <= HI <= " +
                               std::to_string(max_layer));
  }
  projection->first_layer = lo;
  projection->last_layer = hi;
  return true;
}

std::string WriterProjectionFingerprint(const WriterProjection& projection) {
  crypto::Sha256Hasher hasher;
  const std::uint32_t shape[] = {projection.num_layers, projection.hidden,
                                 projection.first_layer, projection.last_layer,
                                 kMaxWriterRank, kWriterCount};
  HashValues(hasher, std::span<const std::uint32_t>(shape));
  HashValues(hasher, std::span<const std::uint32_t>(projection.ranks));
  HashValues(hasher, std::span<const float>(projection.scales));
  HashValues(hasher, std::span<const float>(projection.directions));
  return hasher.FinishHex();
}

std::uint32_t SteeredWriters(const WriterProjection& projection) {
  std::uint32_t count = 0;
  for (std::uint32_t w = 0; w < kWriterCount; ++w) {
    for (std::uint32_t l = 0; l < projection.num_layers; ++l) {
      count += projection.Rank(static_cast<Writer>(w), l) > 0 ? 1 : 0;
    }
  }
  return count;
}

}  // namespace gufo::models::gemma4
