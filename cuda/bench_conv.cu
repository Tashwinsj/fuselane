#include "fuselane/conv.hpp"
#include "fuselane/cuda_conv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

struct Shape {
  const char* name;
  fuselane::ConvParams params;
};

bool alloc_copy(const std::vector<float>& host, float** device) {
  if (cudaMalloc(device, host.size() * sizeof(float)) != cudaSuccess) {
    return false;
  }
  return cudaMemcpy(*device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

float max_abs(const std::vector<float>& a, const std::vector<float>& b) {
  float worst = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, fabsf(a[i] - b[i]));
  }
  return worst;
}

bool check_small() {
  fuselane::ConvParams p;
  p.n = 1;
  p.c = 4;
  p.h = 8;
  p.w = 8;
  p.k = 4;
  p.r = 3;
  p.s = 3;
  p.stride = 1;
  p.pad = 1;
  std::vector<float> input(fuselane::input_count(p));
  std::vector<float> filter(fuselane::filter_count(p));
  std::vector<float> cpu(fuselane::output_count(p));
  std::vector<float> gpu_naive(cpu.size());
  std::vector<float> gpu_tiled(cpu.size());
  fuselane::fill_lcg(input.data(), input.size(), 4);
  fuselane::fill_lcg(filter.data(), filter.size(), 8);
  fuselane::conv_naive(input.data(), filter.data(), cpu.data(), p);

  float *d_in = nullptr, *d_f = nullptr, *d_out = nullptr;
  if (!alloc_copy(input, &d_in) || !alloc_copy(filter, &d_f) ||
      cudaMalloc(&d_out, cpu.size() * sizeof(float)) != cudaSuccess) {
    return false;
  }
  fuselane::CudaConvLaunch launch{d_in, d_f, d_out, p};
  bool ok = fuselane::launch_naive_conv(launch, nullptr) &&
            cudaMemcpy(gpu_naive.data(), d_out, cpu.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                cudaSuccess;
  ok = ok && fuselane::launch_implicit_gemm_conv(launch, nullptr) &&
       cudaMemcpy(gpu_tiled.data(), d_out, cpu.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
           cudaSuccess;
  cudaFree(d_in);
  cudaFree(d_f);
  cudaFree(d_out);
  if (!ok) {
    return false;
  }
  const float naive_diff = max_abs(cpu, gpu_naive);
  const float tiled_diff = max_abs(cpu, gpu_tiled);
  std::printf("small naive_diff=%g tiled_diff=%g\n", naive_diff, tiled_diff);
  return naive_diff <= 1e-5f && tiled_diff <= 1e-5f;
}

}  // namespace

int main() {
  if (!check_small()) {
    std::fprintf(stderr, "GPU kernels disagree with the CPU reference\n");
    return 1;
  }

  const Shape shapes[] = {
      {"layer1_3x3", {1, 64, 56, 56, 64, 3, 3, 1, 1}},
      {"layer2_3x3", {1, 128, 28, 28, 128, 3, 3, 1, 1}},
      {"layer3_3x3", {1, 256, 14, 14, 256, 3, 3, 1, 1}},
      {"layer4_3x3", {1, 512, 7, 7, 512, 3, 3, 1, 1}},
  };

  std::printf("shape,naive_ms,tiled_ms,speedup\n");
  for (const Shape& shape : shapes) {
    const fuselane::ConvParams& p = shape.params;
    std::vector<float> input(fuselane::input_count(p), 0.01f);
    std::vector<float> filter(fuselane::filter_count(p), 0.01f);
    float *d_in = nullptr, *d_f = nullptr, *d_out = nullptr;
    if (!alloc_copy(input, &d_in) || !alloc_copy(filter, &d_f) ||
        cudaMalloc(&d_out, fuselane::output_count(p) * sizeof(float)) != cudaSuccess) {
      std::fprintf(stderr, "allocation failed for %s\n", shape.name);
      return 1;
    }
    fuselane::CudaConvLaunch launch{d_in, d_f, d_out, p};
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    fuselane::launch_naive_conv(launch, nullptr);
    cudaDeviceSynchronize();
    constexpr int kIters = 10;
    cudaEventRecord(start);
    for (int i = 0; i < kIters; ++i) {
      fuselane::launch_naive_conv(launch, nullptr);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float naive_ms = 0.f;
    cudaEventElapsedTime(&naive_ms, start, stop);
    naive_ms /= kIters;

    fuselane::launch_implicit_gemm_conv(launch, nullptr);
    cudaDeviceSynchronize();
    cudaEventRecord(start);
    for (int i = 0; i < kIters; ++i) {
      fuselane::launch_implicit_gemm_conv(launch, nullptr);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float tiled_ms = 0.f;
    cudaEventElapsedTime(&tiled_ms, start, stop);
    tiled_ms /= kIters;
    const float speedup = tiled_ms > 0.f ? naive_ms / tiled_ms : 0.f;
    std::printf("%s,%f,%f,%f\n", shape.name, naive_ms, tiled_ms, speedup);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_f);
    cudaFree(d_out);
  }
  return 0;
}
