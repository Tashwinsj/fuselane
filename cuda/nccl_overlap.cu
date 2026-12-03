// Overlaps NCCL gradient all-reduce with the next backward step.
// Backward compute of layer i is the implicit-GEMM kernel on the compute
// stream. All-reduce of that layer waits on the compute event, then runs on
// the communication stream so it overlaps compute of layer i-1.
// This is the same schedule tested in tests/test_overlap.cpp.

#include "fuselane/conv.hpp"
#include "fuselane/cuda_conv.hpp"

#include <nccl.h>

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status = (call);                                      \
    if (status != cudaSuccess) {                                      \
      std::fprintf(stderr, "CUDA %s\n", cudaGetErrorString(status)); \
      return 1;                                                       \
    }                                                                 \
  } while (0)

#define CHECK_NCCL(call)                                              \
  do {                                                                \
    ncclResult_t status = (call);                                     \
    if (status != ncclSuccess) {                                      \
      std::fprintf(stderr, "NCCL %s\n", ncclGetErrorString(status)); \
      return 1;                                                       \
    }                                                                 \
  } while (0)

int main() {
  int device_count = 0;
  CHECK_CUDA(cudaGetDeviceCount(&device_count));
  if (device_count < 1) {
    std::fprintf(stderr, "no CUDA device\n");
    return 1;
  }

  std::vector<int> devices(device_count);
  for (int i = 0; i < device_count; ++i) {
    devices[i] = i;
  }
  std::vector<ncclComm_t> comms(device_count);
  CHECK_NCCL(ncclCommInitAll(comms.data(), device_count, devices.data()));

  fuselane::ConvParams params;
  params.n = 1;
  params.c = 32;
  params.h = 28;
  params.w = 28;
  params.k = 32;
  params.r = 3;
  params.s = 3;
  params.stride = 1;
  params.pad = 1;

  constexpr int kLayers = 4;
  constexpr int kGrad = 1 << 20;

  std::vector<cudaStream_t> compute_streams(device_count);
  std::vector<cudaStream_t> comm_streams(device_count);
  std::vector<cudaEvent_t> ready(device_count);
  std::vector<float*> inputs(device_count);
  std::vector<float*> filters(device_count);
  std::vector<float*> outputs(device_count);
  std::vector<std::vector<float*>> grads(device_count, std::vector<float*>(kLayers));

  std::vector<float> input_host(fuselane::input_count(params), 0.02f);
  std::vector<float> filter_host(fuselane::filter_count(params), 0.02f);
  std::vector<float> ones(kGrad, 1.f);

  for (int device = 0; device < device_count; ++device) {
    CHECK_CUDA(cudaSetDevice(devices[device]));
    CHECK_CUDA(cudaStreamCreate(&compute_streams[device]));
    CHECK_CUDA(cudaStreamCreate(&comm_streams[device]));
    CHECK_CUDA(cudaEventCreate(&ready[device]));
    CHECK_CUDA(cudaMalloc(&inputs[device], input_host.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&filters[device], filter_host.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&outputs[device], fuselane::output_count(params) * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(inputs[device], input_host.data(), input_host.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(filters[device], filter_host.data(), filter_host.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    for (int layer = 0; layer < kLayers; ++layer) {
      CHECK_CUDA(cudaMalloc(&grads[device][layer], kGrad * sizeof(float)));
      CHECK_CUDA(cudaMemcpy(grads[device][layer], ones.data(), ones.size() * sizeof(float),
                            cudaMemcpyHostToDevice));
    }
  }

  for (int layer = kLayers - 1; layer >= 0; --layer) {
    for (int device = 0; device < device_count; ++device) {
      CHECK_CUDA(cudaSetDevice(devices[device]));
      fuselane::CudaConvLaunch launch{inputs[device], filters[device], outputs[device], params};
      if (!fuselane::launch_implicit_gemm_conv(launch, compute_streams[device])) {
        std::fprintf(stderr, "backward launch failed\n");
        return 1;
      }
      CHECK_CUDA(cudaEventRecord(ready[device], compute_streams[device]));
      CHECK_CUDA(cudaStreamWaitEvent(comm_streams[device], ready[device], 0));
    }
    CHECK_NCCL(ncclGroupStart());
    for (int device = 0; device < device_count; ++device) {
      CHECK_CUDA(cudaSetDevice(devices[device]));
      CHECK_NCCL(ncclAllReduce(grads[device][layer], grads[device][layer], kGrad, ncclFloat, ncclSum,
                               comms[device], comm_streams[device]));
    }
    CHECK_NCCL(ncclGroupEnd());
  }

  for (int device = 0; device < device_count; ++device) {
    CHECK_CUDA(cudaSetDevice(devices[device]));
    CHECK_CUDA(cudaStreamSynchronize(compute_streams[device]));
    CHECK_CUDA(cudaStreamSynchronize(comm_streams[device]));
  }

  std::vector<float> host(kGrad);
  CHECK_CUDA(cudaSetDevice(devices[0]));
  CHECK_CUDA(cudaMemcpy(host.data(), grads[0][0], host.size() * sizeof(float), cudaMemcpyDeviceToHost));
  const float expected = static_cast<float>(device_count);
  if (host[0] != expected || host[kGrad - 1] != expected) {
    std::fprintf(stderr, "all-reduce check got %f expected %f\n", host[0], expected);
    return 1;
  }

  std::printf("overlapped %d backward layers with NCCL all-reduce on %d device(s)\n", kLayers, device_count);
  for (int device = 0; device < device_count; ++device) {
    cudaSetDevice(devices[device]);
    ncclCommDestroy(comms[device]);
    cudaStreamDestroy(compute_streams[device]);
    cudaStreamDestroy(comm_streams[device]);
    cudaEventDestroy(ready[device]);
    cudaFree(inputs[device]);
    cudaFree(filters[device]);
    cudaFree(outputs[device]);
    for (float* grad : grads[device]) {
      cudaFree(grad);
    }
  }
  return 0;
}
