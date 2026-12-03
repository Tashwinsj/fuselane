#pragma once

#include "fuselane/conv.hpp"

// Device pointers. The stream argument is a cudaStream_t passed as void* so
// this header does not include the CUDA runtime. A null stream is the default
// stream. Launchers do not synchronize.
namespace fuselane {

struct CudaConvLaunch {
  const float* input = nullptr;
  const float* filter = nullptr;
  float* output = nullptr;
  ConvParams params;
};

bool launch_naive_conv(const CudaConvLaunch& launch, void* stream);
bool launch_implicit_gemm_conv(const CudaConvLaunch& launch, void* stream);

}  // namespace fuselane
