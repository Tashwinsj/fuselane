#include "fuselane/cuda_conv.hpp"

#include <cuda_runtime.h>

#include <cstdio>

namespace fuselane {
namespace {

constexpr int kTP = 8;
constexpr int kTQ = 8;
constexpr int kTK = 4;
constexpr int kTC = 8;

#define FUSELANE_CHECK(call)                                                                 \
  do {                                                                                       \
    cudaError_t status = (call);                                                             \
    if (status != cudaSuccess) {                                                             \
      std::fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(status)); \
      return false;                                                                          \
    }                                                                                        \
  } while (0)

// One block computes a TK x TP x TQ output tile. Input and filter slices for a
// TC-wide channel tile live in shared memory; the im2col matrix is not stored.
__global__ void implicit_gemm_kernel(const float* __restrict__ input, const float* __restrict__ filter,
                                     float* __restrict__ output, int C, int H, int W, int K, int R, int S,
                                     int stride, int pad, int P, int Q) {
  const int tq = threadIdx.x;
  const int tp = threadIdx.y;
  const int tk = threadIdx.z;
  const int tid = tq + kTQ * (tp + kTP * tk);
  constexpr int kThreads = kTQ * kTP * kTK;

  const int tiles_q = (Q + kTQ - 1) / kTQ;
  const int tile = blockIdx.x;
  const int p0 = (tile / tiles_q) * kTP;
  const int q0 = (tile - (tile / tiles_q) * tiles_q) * kTQ;
  const int k0 = blockIdx.y * kTK;
  const int n = blockIdx.z;

  const int in_h = (kTP - 1) * stride + R;
  const int in_w = (kTQ - 1) * stride + S;

  extern __shared__ float smem[];
  float* smem_in = smem;
  float* smem_f = smem + kTC * in_h * in_w;

  const int p = p0 + tp;
  const int q = q0 + tq;
  const int k = k0 + tk;
  float acc = 0.f;

  for (int c0 = 0; c0 < C; c0 += kTC) {
    const int in_elems = kTC * in_h * in_w;
    for (int e = tid; e < in_elems; e += kThreads) {
      const int iw_local = e % in_w;
      int tmp = e / in_w;
      const int ih_local = tmp % in_h;
      const int tc = tmp / in_h;
      const int c = c0 + tc;
      const int ih = p0 * stride - pad + ih_local;
      const int iw = q0 * stride - pad + iw_local;
      float value = 0.f;
      if (c < C && static_cast<unsigned>(ih) < static_cast<unsigned>(H) &&
          static_cast<unsigned>(iw) < static_cast<unsigned>(W)) {
        value = input[((n * C + c) * H + ih) * W + iw];
      }
      smem_in[e] = value;
    }

    const int f_elems = kTK * kTC * R * S;
    for (int e = tid; e < f_elems; e += kThreads) {
      const int s = e % S;
      int tmp = e / S;
      const int r = tmp % R;
      tmp /= R;
      const int tc = tmp % kTC;
      const int tk_local = tmp / kTC;
      const int kk = k0 + tk_local;
      const int c = c0 + tc;
      float value = 0.f;
      if (kk < K && c < C) {
        value = filter[((kk * C + c) * R + r) * S + s];
      }
      smem_f[e] = value;
    }
    __syncthreads();

    if (p < P && q < Q && k < K) {
      const int remain = C - c0;
      const int tc_lim = remain < kTC ? remain : kTC;
      for (int tc = 0; tc < tc_lim; ++tc) {
        for (int r = 0; r < R; ++r) {
          for (int s = 0; s < S; ++s) {
            const int ih_local = tp * stride + r;
            const int iw_local = tq * stride + s;
            const float iv = smem_in[(tc * in_h + ih_local) * in_w + iw_local];
            const float fv = smem_f[((tk * kTC + tc) * R + r) * S + s];
            acc += iv * fv;
          }
        }
      }
    }
    __syncthreads();
  }

  if (p < P && q < Q && k < K) {
    output[((n * K + k) * P + p) * Q + q] = acc;
  }
}

}  // namespace

bool launch_implicit_gemm_conv(const CudaConvLaunch& launch, void* stream) {
  const ConvParams& p = launch.params;
  const int P = output_h(p);
  const int Q = output_w(p);
  if (P <= 0 || Q <= 0 || p.r <= 0 || p.s <= 0) {
    return false;
  }
  const int in_h = (kTP - 1) * p.stride + p.r;
  const int in_w = (kTQ - 1) * p.stride + p.s;
  const std::size_t smem_floats =
      static_cast<std::size_t>(kTC) * in_h * in_w +
      static_cast<std::size_t>(kTK) * kTC * p.r * p.s;
  const std::size_t smem_bytes = smem_floats * sizeof(float);
  if (smem_bytes > 48 * 1024) {
    std::fprintf(stderr, "implicit GEMM tile needs %zu bytes of shared memory\n", smem_bytes);
    return false;
  }

  const int tiles_p = (P + kTP - 1) / kTP;
  const int tiles_q = (Q + kTQ - 1) / kTQ;
  dim3 block(kTQ, kTP, kTK);
  dim3 grid(tiles_p * tiles_q, (p.k + kTK - 1) / kTK, p.n);
  implicit_gemm_kernel<<<grid, block, smem_bytes, static_cast<cudaStream_t>(stream)>>>(
      launch.input, launch.filter, launch.output, p.c, p.h, p.w, p.k, p.r, p.s, p.stride, p.pad, P, Q);
  FUSELANE_CHECK(cudaGetLastError());
  return true;
}

}  // namespace fuselane
