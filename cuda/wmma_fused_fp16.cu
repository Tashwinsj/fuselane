// FP16 WMMA Tensor Core GEMM. The epilogue relu(acc + bias) + residual runs
// on the accumulator tile before the store, in the same kernel.
// M, N, and K must be multiples of 16. Bias is per output column.

#include <cuda_fp16.h>
#include <mma.h>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int kTile = 16;

__global__ void wmma_fused_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                                  const __half* __restrict__ bias, const __half* __restrict__ residual,
                                  __half* __restrict__ d, int M, int N, int K) {
  const int tile_n = blockIdx.x;
  const int tile_m = blockIdx.y;
  if ((tile_m + 1) * kTile > M || (tile_n + 1) * kTile > N) {
    return;
  }

  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, kTile, kTile, kTile, __half, nvcuda::wmma::row_major> a_frag;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, kTile, kTile, kTile, __half, nvcuda::wmma::row_major> b_frag;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, kTile, kTile, kTile, float> c_frag;
  nvcuda::wmma::fill_fragment(c_frag, 0.f);

  for (int k = 0; k < K; k += kTile) {
    const __half* a_tile = a + (tile_m * kTile) * K + k;
    const __half* b_tile = b + k * N + tile_n * kTile;
    nvcuda::wmma::load_matrix_sync(a_frag, a_tile, K);
    nvcuda::wmma::load_matrix_sync(b_frag, b_tile, N);
    nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  }

  __shared__ __align__(16) float tile[kTile * kTile];
  nvcuda::wmma::store_matrix_sync(tile, c_frag, kTile, nvcuda::wmma::mem_row_major);
  __syncwarp();

  const int lane = threadIdx.x & 31;
  for (int element = lane; element < kTile * kTile; element += 32) {
    const int row = element / kTile;
    const int col = element - row * kTile;
    const int out_row = tile_m * kTile + row;
    const int out_col = tile_n * kTile + col;
    float value = tile[element] + __half2float(bias[out_col]);
    if (value < 0.f) {
      value = 0.f;
    }
    value += __half2float(residual[out_row * N + out_col]);
    d[out_row * N + out_col] = __float2half(value);
  }
}

float next_unit(std::uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return (static_cast<float>(state >> 8) * (1.f / 16777216.f) - 0.5f) * 0.1f;
}

}  // namespace

int main() {
  cudaDeviceProp props;
  if (cudaGetDeviceProperties(&props, 0) != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceProperties failed\n");
    return 1;
  }
  if (props.major < 7) {
    std::printf("SKIP: WMMA tensor cores need compute capability >= 7.0\n");
    return 0;
  }

  constexpr int M = 64;
  constexpr int N = 64;
  constexpr int K = 32;
  std::vector<__half> host_a(M * K);
  std::vector<__half> host_b(K * N);
  std::vector<__half> host_bias(N);
  std::vector<__half> host_residual(M * N);
  std::vector<float> a_f(M * K);
  std::vector<float> b_f(K * N);
  std::vector<float> bias_f(N);
  std::vector<float> residual_f(M * N);
  std::uint32_t rng = 23;
  for (int i = 0; i < M * K; ++i) {
    a_f[i] = next_unit(rng);
    host_a[i] = __float2half(a_f[i]);
    a_f[i] = __half2float(host_a[i]);
  }
  for (int i = 0; i < K * N; ++i) {
    b_f[i] = next_unit(rng);
    host_b[i] = __float2half(b_f[i]);
    b_f[i] = __half2float(host_b[i]);
  }
  for (int i = 0; i < N; ++i) {
    bias_f[i] = next_unit(rng);
    host_bias[i] = __float2half(bias_f[i]);
    bias_f[i] = __half2float(host_bias[i]);
  }
  for (int i = 0; i < M * N; ++i) {
    residual_f[i] = next_unit(rng);
    host_residual[i] = __float2half(residual_f[i]);
    residual_f[i] = __half2float(host_residual[i]);
  }

  __half *a = nullptr, *b = nullptr, *bias = nullptr, *residual = nullptr, *d = nullptr;
  cudaMalloc(&a, host_a.size() * sizeof(__half));
  cudaMalloc(&b, host_b.size() * sizeof(__half));
  cudaMalloc(&bias, host_bias.size() * sizeof(__half));
  cudaMalloc(&residual, host_residual.size() * sizeof(__half));
  cudaMalloc(&d, host_residual.size() * sizeof(__half));
  cudaMemcpy(a, host_a.data(), host_a.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(b, host_b.data(), host_b.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(bias, host_bias.data(), host_bias.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(residual, host_residual.data(), host_residual.size() * sizeof(__half), cudaMemcpyHostToDevice);

  dim3 grid(N / kTile, M / kTile);
  wmma_fused_kernel<<<grid, 32>>>(a, b, bias, residual, d, M, N, K);
  if (cudaDeviceSynchronize() != cudaSuccess) {
    std::fprintf(stderr, "WMMA kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
    return 1;
  }
  std::vector<__half> got(M * N);
  cudaMemcpy(got.data(), d, got.size() * sizeof(__half), cudaMemcpyDeviceToHost);

  float worst = 0.f;
  for (int row = 0; row < M; ++row) {
    for (int col = 0; col < N; ++col) {
      float acc = 0.f;
      for (int k = 0; k < K; ++k) {
        acc += a_f[row * K + k] * b_f[k * N + col];
      }
      acc += bias_f[col];
      if (acc < 0.f) {
        acc = 0.f;
      }
      acc += residual_f[row * N + col];
      worst = std::max(worst, fabsf(acc - __half2float(got[row * N + col])));
    }
  }
  std::printf("wmma fused epilogue max_abs=%g\n", worst);
  cudaFree(a);
  cudaFree(b);
  cudaFree(bias);
  cudaFree(residual);
  cudaFree(d);
  if (worst > 2e-2f) {
    std::fprintf(stderr, "fused epilogue is outside tolerance\n");
    return 1;
  }
  std::printf("passed\n");
  return 0;
}
