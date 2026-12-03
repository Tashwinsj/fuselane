#include "fuselane/conv.hpp"

namespace fuselane {

float bias_relu_residual(float acc, float bias, float residual) {
  float value = acc + bias;
  if (value < 0.f) {
    value = 0.f;
  }
  return value + residual;
}

void apply_epilogue(const float* conv, const float* bias, const float* residual, float* output,
                    int n, int k, int p, int q) {
  for (int ni = 0; ni < n; ++ni) {
    for (int ki = 0; ki < k; ++ki) {
      for (int pi = 0; pi < p; ++pi) {
        for (int qi = 0; qi < q; ++qi) {
          const std::size_t index =
              ((static_cast<std::size_t>(ni) * static_cast<std::size_t>(k) + ki) *
                   static_cast<std::size_t>(p) +
               pi) *
                  static_cast<std::size_t>(q) +
              qi;
          output[index] = bias_relu_residual(conv[index], bias[ki], residual[index]);
        }
      }
    }
  }
}

}  // namespace fuselane
