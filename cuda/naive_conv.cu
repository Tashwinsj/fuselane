#include "fuselane/cuda_conv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace fuselane {
namespace {

#define FUSELANE_CHECK(call)                                                                 \
  do {                                                                                       \
    cudaError_t status = (call);                                                             \
    if (status != cudaSuccess) {                                                             \
      std::fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(status)); \
      return false;                                                                          \
    }                                                                                        \
  } while (0)

__global__ void naive_conv_kernel(const float* __restrict__ input, const float* __restrict__ filter,
                                  float* __restrict__ output, int N, int C, int H, int W, int K, int R,
                                  int S, int stride, int pad, int P, int Q) {
  const int total = N * K * P * Q;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += blockDim.x * gridDim.x) {
    const int q = idx % Q;
    int rest = idx / Q;
    const int p = rest % P;
    rest /= P;
    const int k = rest % K;
    const int n = rest / K;
    float acc = 0.f;
    for (int c = 0; c < C; ++c) {
      for (int r = 0; r < R; ++r) {
        const int ih = p * stride + r - pad;
        if (static_cast<unsigned>(ih) >= static_cast<unsigned>(H)) {
          continue;
        }
        for (int s = 0; s < S; ++s) {
          const int iw = q * stride + s - pad;
          if (static_cast<unsigned>(iw) >= static_cast<unsigned>(W)) {
            continue;
          }
          const float iv = input[((n * C + c) * H + ih) * W + iw];
          const float fv = filter[((k * C + c) * R + r) * S + s];
          acc += iv * fv;
        }
      }
    }
    output[((n * K + k) * P + p) * Q + q] = acc;
  }
}

}  // namespace

bool launch_naive_conv(const CudaConvLaunch& launch, void* stream) {
  const ConvParams& p = launch.params;
  const int P = output_h(p);
  const int Q = output_w(p);
  if (P <= 0 || Q <= 0) {
    return false;
  }
  const int total = p.n * p.k * P * Q;
  const int threads = 256;
  const int blocks = std::max(1, std::min((total + threads - 1) / threads, 2048));
  naive_conv_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      launch.input, launch.filter, launch.output, p.n, p.c, p.h, p.w, p.k, p.r, p.s, p.stride, p.pad,
      P, Q);
  FUSELANE_CHECK(cudaGetLastError());
  return true;
}

}  // namespace fuselane
