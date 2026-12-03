#pragma once

#include <cstddef>
#include <cstdint>

namespace fuselane {

struct ConvParams {
  int n = 1;
  int c = 1;
  int h = 1;
  int w = 1;
  int k = 1;
  int r = 1;
  int s = 1;
  int stride = 1;
  int pad = 0;
};

inline int output_dim(int input, int kernel, int pad, int stride) {
  return (input + 2 * pad - kernel) / stride + 1;
}

inline int output_h(const ConvParams& p) { return output_dim(p.h, p.r, p.pad, p.stride); }
inline int output_w(const ConvParams& p) { return output_dim(p.w, p.s, p.pad, p.stride); }

inline std::size_t input_count(const ConvParams& p) {
  return static_cast<std::size_t>(p.n) * static_cast<std::size_t>(p.c) *
         static_cast<std::size_t>(p.h) * static_cast<std::size_t>(p.w);
}

inline std::size_t filter_count(const ConvParams& p) {
  return static_cast<std::size_t>(p.k) * static_cast<std::size_t>(p.c) *
         static_cast<std::size_t>(p.r) * static_cast<std::size_t>(p.s);
}

inline std::size_t output_count(const ConvParams& p) {
  return static_cast<std::size_t>(p.n) * static_cast<std::size_t>(p.k) *
         static_cast<std::size_t>(output_h(p)) * static_cast<std::size_t>(output_w(p));
}

// y = relu(acc + bias) + residual. Shared by the standalone epilogue and the
// implicit-GEMM store, which applies it before writing each output.
float bias_relu_residual(float acc, float bias, float residual);

void conv_naive(const float* input, const float* filter, float* output, const ConvParams& p);

// Tiled implicit GEMM. The reduction axis is C*R*S and the input coordinate is
// computed from the output pixel, so the im2col matrix is never materialized.
void conv_implicit_gemm(const float* input, const float* filter, float* output, const ConvParams& p);

// Same tiled GEMM, with bias-ReLU-residual fused into the output store.
void conv_implicit_gemm_fused(const float* input, const float* filter, const float* bias,
                              const float* residual, float* output, const ConvParams& p);

void apply_epilogue(const float* conv, const float* bias, const float* residual, float* output,
                    int n, int k, int p, int q);

// Deterministic fill shared with python/validate.py. Values land in [-0.025, 0.025].
void fill_lcg(float* data, std::size_t count, std::uint32_t seed);

}  // namespace fuselane
