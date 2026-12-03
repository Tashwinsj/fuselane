// FP16 Tensor Core GEMM with a fused bias-ReLU-residual epilogue.
//
// The per-channel bias is a rank-1 update inside the same GEMM: the K
// dimension is padded, the last column of A is 1, and the last row of B is
// the bias. The accumulator is therefore AB + bias before the epilogue.
// ReluResidual then computes relu(accumulator) + residual in the CUTLASS
// epilogue, which is relu(AB + bias) + residual.
//
// Build: cmake -DCUTLASS_DIR=/path/to/cutlass -S fuselane -B fuselane/build

#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/half.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

template <typename ElementOutput_, int Count, typename ElementAccumulator_ = float,
          typename ElementCompute_ = float>
class ReluResidual {
 public:
  using ElementOutput = ElementOutput_;
  using ElementAccumulator = ElementAccumulator_;
  using ElementCompute = ElementCompute_;
  static int const kCount = Count;
  static bool const kIsHeavy = false;
  using FragmentOutput = cutlass::Array<ElementOutput, kCount>;
  using FragmentAccumulator = cutlass::Array<ElementAccumulator, kCount>;
  using FragmentCompute = cutlass::Array<ElementCompute, kCount>;
  using FragmentSource = FragmentOutput;
  using FragmentScaleBias = FragmentCompute;
  static cutlass::FloatRoundStyle const kRound = cutlass::FloatRoundStyle::round_to_nearest;

  struct Params {
    ElementCompute alpha;
    ElementCompute beta;
    ElementCompute threshold;
    CUTLASS_HOST_DEVICE
    Params() : alpha(ElementCompute(1)), beta(ElementCompute(1)), threshold(ElementCompute(0)) {}
    CUTLASS_HOST_DEVICE
    Params(ElementCompute alpha_, ElementCompute beta_, ElementCompute threshold_ = ElementCompute(0))
        : alpha(alpha_), beta(beta_), threshold(threshold_) {}
  };

  ElementCompute alpha_;
  ElementCompute beta_;
  ElementCompute threshold_;

  CUTLASS_HOST_DEVICE
  explicit ReluResidual(Params const& params)
      : alpha_(params.alpha), beta_(params.beta), threshold_(params.threshold) {}

  CUTLASS_HOST_DEVICE
  bool is_source_needed() const { return beta_ != ElementCompute(0); }

  CUTLASS_HOST_DEVICE
  void set_k_partition(int k_partition, int k_partition_count) {
    if (k_partition) {
      beta_ = ElementCompute(1);
    }
    if (k_partition != k_partition_count - 1) {
      threshold_ = ElementCompute(-1.0e30f);
      beta_ = ElementCompute(0);
    }
  }

  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(FragmentAccumulator const& accumulator, FragmentOutput const& residual) const {
    cutlass::NumericArrayConverter<ElementCompute, ElementAccumulator, kCount, kRound> acc_convert;
    cutlass::NumericArrayConverter<ElementCompute, ElementOutput, kCount, kRound> residual_convert;
    cutlass::NumericArrayConverter<ElementOutput, ElementCompute, kCount, kRound> out_convert;
    FragmentCompute acc = acc_convert(accumulator);
    FragmentCompute res = residual_convert(residual);
    FragmentCompute y;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) {
      float value = float(alpha_) * float(acc[i]);
      if (value < float(threshold_)) {
        value = float(threshold_);
      }
      value += float(beta_) * float(res[i]);
      y[i] = ElementCompute(value);
    }
    return out_convert(y);
  }

  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(FragmentAccumulator const& accumulator) const {
    FragmentOutput residual;
    residual.clear();
    return (*this)(accumulator, residual);
  }
};

using ElementInput = cutlass::half_t;
using ElementOutput = cutlass::half_t;
using ElementAccumulator = float;
using ElementCompute = float;
using Layout = cutlass::layout::ColumnMajor;

constexpr int kEpilogueCount = 128 / cutlass::sizeof_bits<ElementOutput>::value;
using EpilogueOp = ReluResidual<ElementOutput, kEpilogueCount, ElementAccumulator, ElementCompute>;

using Gemm = cutlass::gemm::device::Gemm<ElementInput,
                                         Layout,
                                         ElementInput,
                                         Layout,
                                         ElementOutput,
                                         Layout,
                                         ElementAccumulator,
                                         cutlass::arch::OpClassTensorOp,
                                         cutlass::arch::Sm80,
                                         cutlass::gemm::GemmShape<128, 128, 32>,
                                         cutlass::gemm::GemmShape<64, 64, 32>,
                                         cutlass::gemm::GemmShape<16, 8, 16>,
                                         EpilogueOp,
                                         cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
                                         3>;

int align16(int value) { return (value + 15) & ~15; }

float next_unit(std::uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return (static_cast<float>(state >> 8) * (1.f / 16777216.f) - 0.5f) * 0.1f;
}

}  // namespace

int main() {
  cudaDeviceProp props;
  if (cudaGetDeviceProperties(&props, 0) != cudaSuccess) {
    std::cerr << "cudaGetDeviceProperties failed\n";
    return 1;
  }
  if (props.major < 8) {
    std::cout << "SKIP: CUTLASS SM80 tensor-core kernel needs compute capability >= 8.0\n";
    return 0;
  }

  constexpr int M = 128;
  constexpr int N = 128;
  constexpr int K = 32;
  const int k_pad = align16(K + 1);

  std::vector<ElementInput> host_a(static_cast<std::size_t>(M) * k_pad);
  std::vector<ElementInput> host_b(static_cast<std::size_t>(k_pad) * N);
  std::vector<ElementOutput> host_residual(static_cast<std::size_t>(M) * N);
  std::vector<float> bias(N);
  std::uint32_t rng = 17;
  for (int k = 0; k < K; ++k) {
    for (int row = 0; row < M; ++row) {
      host_a[row + k * M] = ElementInput(next_unit(rng));
    }
  }
  for (int row = 0; row < M; ++row) {
    host_a[row + (k_pad - 1) * M] = ElementInput(1.f);
  }
  for (int col = 0; col < N; ++col) {
    for (int k = 0; k < K; ++k) {
      host_b[k + col * k_pad] = ElementInput(next_unit(rng));
    }
    bias[col] = next_unit(rng);
    host_b[(k_pad - 1) + col * k_pad] = ElementInput(bias[col]);
  }
  for (int col = 0; col < N; ++col) {
    for (int row = 0; row < M; ++row) {
      host_residual[row + col * M] = ElementOutput(next_unit(rng));
    }
  }

  ElementInput* a = nullptr;
  ElementInput* b = nullptr;
  ElementOutput* residual = nullptr;
  ElementOutput* d = nullptr;
  if (cudaMalloc(&a, host_a.size() * sizeof(ElementInput)) != cudaSuccess ||
      cudaMalloc(&b, host_b.size() * sizeof(ElementInput)) != cudaSuccess ||
      cudaMalloc(&residual, host_residual.size() * sizeof(ElementOutput)) != cudaSuccess ||
      cudaMalloc(&d, host_residual.size() * sizeof(ElementOutput)) != cudaSuccess) {
    std::cerr << "cudaMalloc failed\n";
    return 1;
  }
  cudaMemcpy(a, host_a.data(), host_a.size() * sizeof(ElementInput), cudaMemcpyHostToDevice);
  cudaMemcpy(b, host_b.data(), host_b.size() * sizeof(ElementInput), cudaMemcpyHostToDevice);
  cudaMemcpy(residual, host_residual.data(), host_residual.size() * sizeof(ElementOutput),
             cudaMemcpyHostToDevice);
  cudaMemset(d, 0, host_residual.size() * sizeof(ElementOutput));

  cutlass::gemm::GemmCoord problem(M, N, k_pad);
  typename Gemm::Arguments arguments{
      problem,
      {a, Layout::packed(cutlass::make_Coord(M, k_pad))},
      {b, Layout::packed(cutlass::make_Coord(k_pad, N))},
      {residual, Layout::packed(cutlass::make_Coord(M, N))},
      {d, Layout::packed(cutlass::make_Coord(M, N))},
      {ElementCompute(1), ElementCompute(1), ElementCompute(0)},
      1};

  Gemm gemm;
  cutlass::Status status = gemm.can_implement(arguments);
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "can_implement: " << cutlass::cutlassGetStatusString(status) << "\n";
    return 1;
  }
  const std::size_t workspace_bytes = Gemm::get_workspace_size(arguments);
  void* workspace = nullptr;
  if (workspace_bytes != 0) {
    cudaMalloc(&workspace, workspace_bytes);
  }
  status = gemm.initialize(arguments, workspace);
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "initialize: " << cutlass::cutlassGetStatusString(status) << "\n";
    return 1;
  }
  status = gemm();
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "run: " << cutlass::cutlassGetStatusString(status) << "\n";
    return 1;
  }
  std::vector<ElementOutput> got(host_residual.size());
  cudaMemcpy(got.data(), d, got.size() * sizeof(ElementOutput), cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();

  float worst = 0.f;
  for (int col = 0; col < N; ++col) {
    for (int row = 0; row < M; ++row) {
      float acc = bias[col];
      for (int k = 0; k < K; ++k) {
        acc += float(host_a[row + k * M]) * float(host_b[k + col * k_pad]);
      }
      if (acc < 0.f) {
        acc = 0.f;
      }
      acc += float(host_residual[row + col * M]);
      worst = std::max(worst, std::fabs(acc - float(got[row + col * M])));
    }
  }
  std::cout << "cutlass fused epilogue max_abs=" << worst << "\n";
  cudaFree(a);
  cudaFree(b);
  cudaFree(residual);
  cudaFree(d);
  cudaFree(workspace);
  if (worst > 2e-2f) {
    std::cerr << "fused bias-ReLU-residual result is outside tolerance\n";
    return 1;
  }
  std::cout << "passed\n";
  return 0;
}
