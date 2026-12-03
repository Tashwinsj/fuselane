#include "fuselane/conv.hpp"

namespace fuselane {

void conv_naive(const float* input, const float* filter, float* output, const ConvParams& p) {
  const int P = output_h(p);
  const int Q = output_w(p);
  for (int ni = 0; ni < p.n; ++ni) {
    for (int ki = 0; ki < p.k; ++ki) {
      for (int pi = 0; pi < P; ++pi) {
        for (int qi = 0; qi < Q; ++qi) {
          float acc = 0.f;
          for (int ci = 0; ci < p.c; ++ci) {
            for (int ri = 0; ri < p.r; ++ri) {
              const int ih = pi * p.stride + ri - p.pad;
              if (static_cast<unsigned>(ih) >= static_cast<unsigned>(p.h)) {
                continue;
              }
              for (int si = 0; si < p.s; ++si) {
                const int iw = qi * p.stride + si - p.pad;
                if (static_cast<unsigned>(iw) >= static_cast<unsigned>(p.w)) {
                  continue;
                }
                const float iv = input[((ni * p.c + ci) * p.h + ih) * p.w + iw];
                const float fv = filter[((ki * p.c + ci) * p.r + ri) * p.s + si];
                acc += iv * fv;
              }
            }
          }
          output[((ni * p.k + ki) * P + pi) * Q + qi] = acc;
        }
      }
    }
  }
}

void fill_lcg(float* data, std::size_t count, std::uint32_t seed) {
  std::uint32_t state = seed;
  for (std::size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    const float unit = static_cast<float>(state >> 8) * (1.f / 16777216.f) - 0.5f;
    data[i] = unit * 0.05f;
  }
}

}  // namespace fuselane
