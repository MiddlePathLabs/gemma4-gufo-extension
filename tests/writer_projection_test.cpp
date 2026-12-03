// Gemma 4 residual-writer projection: the direction GGUF loader (ranks,
// scales, unit directions, ignored and rejected tensors, layer ranges,
// fingerprint) and the row kernel against an FP64 reference, with scalar and
// per-row strengths, untouched zero-strength rows and row independence.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "hip/project_rows.hpp"
#include "tests/check.hpp"
#include "writer_projection.hpp"

namespace g = gufo::models::gemma4;
namespace k = gufo::models::gemma4::rocm;
using gemma4_test::Require;

namespace {

struct Tensor {
  std::string name;
  std::vector<std::uint64_t> dims;  // ggml order: ne0 first
  std::vector<float> data;
};

void PutU32(std::string& out, std::uint32_t v) {
  out.append(reinterpret_cast<const char*>(&v), 4);
}
void PutU64(std::string& out, std::uint64_t v) {
  out.append(reinterpret_cast<const char*>(&v), 8);
}
void PutString(std::string& out, const std::string& s) {
  PutU64(out, s.size());
  out += s;
}

// A minimal GGUF v3 file: string metadata and F32 tensors.
std::filesystem::path WriteGguf(
    const std::string& name,
    const std::vector<std::pair<std::string, std::string>>& metadata,
    const std::vector<Tensor>& tensors) {
  constexpr std::size_t kAlign = 32;
  std::string out = "GGUF";
  PutU32(out, 3);
  PutU64(out, tensors.size());
  PutU64(out, metadata.size());
  for (const auto& [key, value] : metadata) {
    PutString(out, key);
    PutU32(out, 8);  // string
    PutString(out, value);
  }
  std::uint64_t offset = 0;
  for (const Tensor& t : tensors) {
    PutString(out, t.name);
    PutU32(out, static_cast<std::uint32_t>(t.dims.size()));
    for (const auto d : t.dims) {
      PutU64(out, d);
    }
    PutU32(out, 0);  // F32
    PutU64(out, offset);
    offset += (t.data.size() * 4 + kAlign - 1) / kAlign * kAlign;
  }
  out.resize((out.size() + kAlign - 1) / kAlign * kAlign, '\0');
  for (const Tensor& t : tensors) {
    const std::size_t bytes = t.data.size() * 4;
    out.append(reinterpret_cast<const char*>(t.data.data()), bytes);
    out.resize(out.size() + (kAlign - bytes % kAlign) % kAlign, '\0');
  }
  const auto path = std::filesystem::temp_directory_path() /
                    ("gemma4_writer_projection_" + name + ".gguf");
  std::ofstream(path, std::ios::binary) << out;
  return path;
}

std::vector<float> Random(std::size_t n, std::mt19937& rng, float scale = 1) {
  std::normal_distribution<float> dist(0.0F, scale);
  std::vector<float> v(n);
  for (auto& x : v) {
    x = dist(rng);
  }
  return v;
}

// Orthonormal columns by Gram-Schmidt, each then scaled by `scale`.
std::vector<float> Basis(std::uint32_t hidden, std::uint32_t rank,
                         float scale, std::mt19937& rng) {
  std::vector<double> q(std::size_t{hidden} * rank);
  for (std::uint32_t c = 0; c < rank; ++c) {
    auto raw = Random(hidden, rng);
    double* col = q.data() + std::size_t{c} * hidden;
    for (std::uint32_t i = 0; i < hidden; ++i) {
      col[i] = raw[i];
    }
    for (std::uint32_t p = 0; p < c; ++p) {
      const double* prev = q.data() + std::size_t{p} * hidden;
      double dot = 0;
      for (std::uint32_t i = 0; i < hidden; ++i) {
        dot += col[i] * prev[i];
      }
      for (std::uint32_t i = 0; i < hidden; ++i) {
        col[i] -= dot * prev[i];
      }
    }
    double norm = 0;
    for (std::uint32_t i = 0; i < hidden; ++i) {
      norm += col[i] * col[i];
    }
    norm = std::sqrt(norm);
    for (std::uint32_t i = 0; i < hidden; ++i) {
      col[i] /= norm;
    }
  }
  std::vector<float> out(q.size());
  for (std::size_t i = 0; i < q.size(); ++i) {
    out[i] = static_cast<float>(q[i] * scale);
  }
  return out;
}

void CheckLoader() {
  constexpr std::uint32_t kLayers = 4;
  constexpr std::uint32_t kHidden = 256;
  std::mt19937 rng(11);
  const auto attn = Basis(kHidden, 2, 3.0F, rng);
  const auto ffn = Basis(kHidden, 1, 2.5F, rng);
  const auto path = WriteGguf(
      "valid", {{"projection.model_hint", "gemma4"}},
      {{"projection.attn.2", {kHidden, 2}, attn},
       {"projection.ffn.2", {kHidden, 1}, ffn},
       {"projection.ffn.3", {kHidden, 1}, std::vector<float>(kHidden, 0.0F)},
       {"projection.attn.9", {kHidden, 1}, ffn},
       {"projection.mixer.1", {kHidden, 1}, ffn}});
  g::WriterProjection p;
  std::string error;
  std::string warning;
  Require(g::LoadWriterProjection(path.string(), kLayers, kHidden, &p, &error,
                                  &warning),
          "valid projection rejected: " + error);
  Require(p.steered == 2, "two writers carry directions");
  Require(p.Rank(g::Writer::kAttention, 2) == 2 &&
              p.Rank(g::Writer::kFfn, 2) == 1 &&
              p.Rank(g::Writer::kFfn, 3) == 0 &&
              p.Rank(g::Writer::kAttention, 1) == 0,
          "ranks per writer");
  Require(warning.find("projection.ffn.3") != std::string::npos &&
              warning.find("projection.attn.9") != std::string::npos &&
              warning.find("projection.mixer.1") != std::string::npos,
          "zero, out-of-range and unknown tensors warn: " + warning);
  for (const auto [w, rank, scale] :
       {std::tuple{g::Writer::kAttention, 2U, 3.0}, {g::Writer::kFfn, 1U, 2.5}}) {
    for (std::uint32_t c = 0; c < rank; ++c) {
      Require(std::abs(p.Scales(w, 2)[c] - scale) < 1e-5, "column scale");
      double norm = 0;
      const float* v = p.Directions(w, 2) + std::size_t{c} * kHidden;
      for (std::uint32_t i = 0; i < kHidden; ++i) {
        norm += double{v[i]} * v[i];
      }
      Require(std::abs(norm - 1.0) < 1e-6, "unit direction");
    }
  }
  Require(g::SteeredWriters(p) == 2, "steered writers");

  const auto full = g::WriterProjectionFingerprint(p);
  Require(g::SelectWriterProjectionLayers("2-3", &p, &error),
          "range 2-3: " + error);
  Require(g::SteeredWriters(p) == 2 && g::WriterProjectionFingerprint(p) != full,
          "a range keeps its writers and changes the fingerprint");
  Require(g::SelectWriterProjectionLayers("3-3", &p, &error) &&
              g::SteeredWriters(p) == 0,
          "a range past the steered layers steers none");
  Require(!g::SelectWriterProjectionLayers("3-2", &p, &error) &&
              !g::SelectWriterProjectionLayers("0-4", &p, &error) &&
              !g::SelectWriterProjectionLayers("1", &p, &error) &&
              !g::SelectWriterProjectionLayers("a-b", &p, &error),
          "malformed or out-of-range layer specs are rejected");
  Require(g::SelectWriterProjectionLayers("", &p, &error) &&
              g::WriterProjectionFingerprint(p) == full,
          "an empty range restores every layer");

  // Hint mismatch warns; non-orthogonal columns warn.
  auto skew = attn;
  for (std::uint32_t i = 0; i < kHidden; ++i) {
    skew[kHidden + i] += 0.5F * skew[i];
  }
  const auto hinted = WriteGguf("hinted", {{"projection.model_hint", "qwen"}},
                                {{"projection.attn.0", {kHidden, 2}, skew}});
  warning.clear();
  Require(g::LoadWriterProjection(hinted.string(), kLayers, kHidden, &p,
                                  &error, &warning) &&
              warning.find("model_hint") != std::string::npos &&
              warning.find("not orthogonal") != std::string::npos,
          "hint and orthogonality warnings: " + warning);

  // Rejections.
  auto bad = ffn;
  bad[7] = std::numeric_limits<float>::quiet_NaN();
  const auto nan = WriteGguf("nan", {}, {{"projection.ffn.1", {kHidden, 1}, bad}});
  Require(!g::LoadWriterProjection(nan.string(), kLayers, kHidden, &p, &error),
          "non-finite values are rejected");
  const auto wide = WriteGguf(
      "wide", {}, {{"projection.attn.1", {kHidden, 5},
                    std::vector<float>(std::size_t{kHidden} * 5, 1.0F)}});
  Require(!g::LoadWriterProjection(wide.string(), kLayers, kHidden, &p, &error),
          "rank above the limit is rejected");
  const auto none = WriteGguf("none", {}, {{"projection.attn.9", {kHidden, 1}, ffn}});
  Require(!g::LoadWriterProjection(none.string(), kLayers, kHidden, &p, &error),
          "a file with no usable tensor is rejected");
  Require(!g::LoadWriterProjection("/nonexistent.gguf", kLayers, kHidden, &p,
                                   &error),
          "a missing file is rejected");
  for (const auto& f : {path, hinted, nan, wide, none}) {
    std::filesystem::remove(f);
  }
}

template <class T>
T* Device(const std::vector<T>& host) {
  T* ptr = nullptr;
  HIP_CHECK(hipMalloc(&ptr, host.size() * sizeof(T) + 16));
  HIP_CHECK(hipMemcpy(ptr, host.data(), host.size() * sizeof(T),
                      hipMemcpyHostToDevice));
  return ptr;
}

std::vector<float> Host(const float* ptr, std::size_t n) {
  std::vector<float> out(n);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(out.data(), ptr, n * sizeof(float),
                      hipMemcpyDeviceToHost));
  return out;
}

void CheckKernel(int hidden, int rank, std::mt19937& rng) {
  constexpr int kRows = 6;
  const auto basis = Basis(static_cast<std::uint32_t>(hidden),
                           static_cast<std::uint32_t>(rank), 1.0F, rng);
  k::ProjectScales scales;
  scales.rank = rank;
  for (int c = 0; c < rank; ++c) {
    scales.s[c] = 3.0F - 0.5F * static_cast<float>(c);
  }
  const auto y = Random(std::size_t(kRows) * hidden, rng, 0.05F);
  // Strengths per row; zeros must leave their rows bit-identical.
  const std::vector<float> lambdas{1.0F, 0.0F, 0.5F, 1.0F, 0.0F, 2.0F};
  float* d_dirs = Device(basis);
  float* d_lambda = Device(lambdas);
  const auto reference = [&](const std::vector<float>& in, int row,
                             double c) {
    std::vector<double> out(hidden);
    const float* x = in.data() + std::size_t(row) * hidden;
    for (int i = 0; i < hidden; ++i) {
      out[i] = x[i];
    }
    for (int r = 0; r < rank; ++r) {
      const float* v = basis.data() + std::size_t(r) * hidden;
      double dot = 0;
      for (int i = 0; i < hidden; ++i) {
        dot += double{x[i]} * v[i];
      }
      for (int i = 0; i < hidden; ++i) {
        out[i] -= c * scales.s[r] * dot * v[i];
      }
    }
    return out;
  };
  const auto compare = [&](const std::vector<float>& got, int row, double c,
                           const std::string& what) {
    const auto want = reference(y, row, c);
    double err = 0;
    double mag = 0;
    for (int i = 0; i < hidden; ++i) {
      err = std::max(err, std::abs(got[std::size_t(row) * hidden + i] - want[i]));
      mag = std::max(mag, std::abs(want[i]));
    }
    Require(err <= 1e-5 * std::max(mag, 1e-3),
            what + " row " + std::to_string(row) + " error " +
                std::to_string(err));
  };

  // Per-row strengths.
  float* d_y = Device(y);
  k::ProjectWriterRows(nullptr, d_y, kRows, hidden, d_dirs, scales, 0.0F,
                       d_lambda);
  const auto rows_out = Host(d_y, y.size());
  for (int r = 0; r < kRows; ++r) {
    if (lambdas[r] == 0.0F) {
      Require(std::memcmp(rows_out.data() + std::size_t(r) * hidden,
                          y.data() + std::size_t(r) * hidden,
                          std::size_t(hidden) * 4) == 0,
              "a zero-strength row keeps its bits");
    } else {
      compare(rows_out, r, lambdas[r], "per-row");
    }
  }

  // Scalar strength over every row, and the same row launched alone gives
  // the same bits (no dependence on the other rows).
  HIP_CHECK(hipMemcpy(d_y, y.data(), y.size() * 4, hipMemcpyHostToDevice));
  k::ProjectWriterRows(nullptr, d_y, kRows, hidden, d_dirs, scales, 1.0F,
                       nullptr);
  const auto all = Host(d_y, y.size());
  for (int r = 0; r < kRows; ++r) {
    compare(all, r, 1.0, "scalar");
  }
  HIP_CHECK(hipMemcpy(d_y, y.data() + 3 * hidden, std::size_t(hidden) * 4,
                      hipMemcpyHostToDevice));
  k::ProjectWriterRows(nullptr, d_y, 1, hidden, d_dirs, scales, 1.0F, nullptr);
  const auto alone = Host(d_y, hidden);
  Require(std::memcmp(alone.data(), all.data() + 3 * hidden,
                      std::size_t(hidden) * 4) == 0,
          "a row's result does not depend on the rest of the launch");
  // With s = 1 on a single direction the operator is idempotent: the
  // component along v is removed.
  if (rank == 1) {
    k::ProjectScales unit;
    unit.rank = 1;
    unit.s[0] = 1.0F;
    HIP_CHECK(hipMemcpy(d_y, y.data(), std::size_t(hidden) * 4,
                        hipMemcpyHostToDevice));
    k::ProjectWriterRows(nullptr, d_y, 1, hidden, d_dirs, unit, 1.0F, nullptr);
    const auto removed = Host(d_y, hidden);
    double dot = 0;
    double norm = 0;
    for (int i = 0; i < hidden; ++i) {
      dot += double{removed[i]} * basis[i];
      norm += double{removed[i]} * removed[i];
    }
    Require(std::abs(dot) <= 1e-6 * std::sqrt(norm),
            "unit-scale projection removes the direction");
  }
  // A zero scalar strength with no per-row array launches nothing.
  HIP_CHECK(hipMemcpy(d_y, y.data(), y.size() * 4, hipMemcpyHostToDevice));
  k::ProjectWriterRows(nullptr, d_y, kRows, hidden, d_dirs, scales, 0.0F,
                       nullptr);
  const auto untouched = Host(d_y, y.size());
  Require(std::memcmp(untouched.data(), y.data(), y.size() * 4) == 0,
          "zero strength leaves every row");
  HIP_CHECK(hipFree(d_y));
  HIP_CHECK(hipFree(d_dirs));
  HIP_CHECK(hipFree(d_lambda));
}

}  // namespace

int main() {
  const int loader = gemma4_test::Run(CheckLoader);
  if (loader != 0) {
    return loader;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no HIP device\n";
    return 77;
  }
  return gemma4_test::Run([] {
    std::mt19937 rng(5);
    CheckKernel(2816, 1, rng);  // 26B-A4B hidden size
    CheckKernel(5376, 3, rng);  // a wider row
    CheckKernel(300, 4, rng);   // not a multiple of the block
  });
}
