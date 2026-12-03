// Times the tiled implicit-GEMM convolution against cuDNN on the largest
// ResNet-50 3x3 activation (56x56, 64 channels) and prints our_ms/cudnn_ms.

#include "fuselane/conv.hpp"
#include "fuselane/cuda_conv.hpp"

#include <cudnn.h>

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#define CHECK_CUDA(call)                                                                 \
  do {                                                                                   \
    cudaError_t status = (call);                                                         \
    if (status != cudaSuccess) {                                                         \
      std::fprintf(stderr, "CUDA %s\n", cudaGetErrorString(status));                    \
      return 1;                                                                          \
    }                                                                                    \
  } while (0)

#define CHECK_CUDNN(call)                                                                \
  do {                                                                                   \
    cudnnStatus_t status = (call);                                                       \
    if (status != CUDNN_STATUS_SUCCESS) {                                                \
      std::fprintf(stderr, "cuDNN %s\n", cudnnGetErrorString(status));                  \
      return 1;                                                                          \
    }                                                                                    \
  } while (0)

int main() {
  fuselane::ConvParams p;
  p.n = 1;
  p.c = 64;
  p.h = 56;
  p.w = 56;
  p.k = 64;
  p.r = 3;
  p.s = 3;
  p.stride = 1;
  p.pad = 1;
  const int P = fuselane::output_h(p);
  const int Q = fuselane::output_w(p);

  std::vector<float> input(fuselane::input_count(p), 0.01f);
  std::vector<float> filter(fuselane::filter_count(p), 0.01f);
  float *d_in = nullptr, *d_f = nullptr, *d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_in, input.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_f, filter.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, fuselane::output_count(p) * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_in, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_f, filter.data(), filter.size() * sizeof(float), cudaMemcpyHostToDevice));

  fuselane::CudaConvLaunch launch{d_in, d_f, d_out, p};
  if (!fuselane::launch_implicit_gemm_conv(launch, nullptr)) {
    std::fprintf(stderr, "implicit GEMM launch failed\n");
    return 1;
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  constexpr int kIters = 20;
  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < kIters; ++i) {
    fuselane::launch_implicit_gemm_conv(launch, nullptr);
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));
  float our_ms = 0.f;
  CHECK_CUDA(cudaEventElapsedTime(&our_ms, start, stop));
  our_ms /= kIters;

  cudnnHandle_t handle;
  CHECK_CUDNN(cudnnCreate(&handle));
  cudnnTensorDescriptor_t x_desc, y_desc;
  cudnnFilterDescriptor_t w_desc;
  cudnnConvolutionDescriptor_t conv_desc;
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  CHECK_CUDNN(cudnnCreateFilterDescriptor(&w_desc));
  CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv_desc));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, p.n, p.c, p.h, p.w));
  CHECK_CUDNN(cudnnSetFilter4dDescriptor(w_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, p.k, p.c, p.r, p.s));
  CHECK_CUDNN(cudnnSetConvolution2dDescriptor(conv_desc, p.pad, p.pad, p.stride, p.stride, 1, 1,
                                              CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, p.n, p.k, P, Q));

  const cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
  size_t workspace_bytes = 0;
  CHECK_CUDNN(cudnnGetConvolutionForwardWorkspaceSize(handle, x_desc, w_desc, conv_desc, y_desc, algo,
                                                      &workspace_bytes));
  void* workspace = nullptr;
  if (workspace_bytes != 0) {
    CHECK_CUDA(cudaMalloc(&workspace, workspace_bytes));
  }
  const float alpha = 1.f;
  const float beta = 0.f;
  CHECK_CUDNN(cudnnConvolutionForward(handle, &alpha, x_desc, d_in, w_desc, d_f, conv_desc, algo, workspace,
                                      workspace_bytes, &beta, y_desc, d_out));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < kIters; ++i) {
    cudnnConvolutionForward(handle, &alpha, x_desc, d_in, w_desc, d_f, conv_desc, algo, workspace,
                            workspace_bytes, &beta, y_desc, d_out);
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));
  float cudnn_ms = 0.f;
  CHECK_CUDA(cudaEventElapsedTime(&cudnn_ms, start, stop));
  cudnn_ms /= kIters;

  const float ratio = cudnn_ms > 0.f ? our_ms / cudnn_ms : 0.f;
  std::printf("shape=layer1_3x3_56x56_64 our_ms=%f cudnn_ms=%f ratio=%f within_15_percent=%s\n", our_ms,
              cudnn_ms, ratio, ratio <= 1.15f ? "yes" : "no");

  cudnnDestroyConvolutionDescriptor(conv_desc);
  cudnnDestroyFilterDescriptor(w_desc);
  cudnnDestroyTensorDescriptor(y_desc);
  cudnnDestroyTensorDescriptor(x_desc);
  cudnnDestroy(handle);
  cudaFree(workspace);
  cudaFree(d_in);
  cudaFree(d_f);
  cudaFree(d_out);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return 0;
}
