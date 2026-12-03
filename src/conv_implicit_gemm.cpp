#include "fuselane/conv.hpp"

#include <algorithm>

namespace fuselane {
namespace {

constexpr int kTileM = 8;
constexpr int kTileN = 8;
constexpr int kTileK = 16;

// GEMM is output channels by N*P*Q, reduced over C*R*S. The input window is
// indexed from the output pixel, so the im2col matrix is never stored.
// The reduction walks (c, r, s), matching conv_naive, which keeps the FP32
// results identical. The fused path applies relu(acc + bias) + residual here,
// at the store, rather than in a second pass over the output.
void conv_implicit_gemm_impl(const float* input, const float* filter, const float* bias,
                             const float* residual, float* output, const ConvParams& p, bool fused) {
  const int P = output_h(p);
  const int Q = output_w(p);
  const int gemm_m = p.k;
  const int gemm_n = p.n * P * Q;
  const int gemm_k = p.c * p.r * p.s;
  const int spatial = P * Q;

  for (int m0 = 0; m0 < gemm_m; m0 += kTileM) {
    const int mlim = std::min(kTileM, gemm_m - m0);
    for (int n0 = 0; n0 < gemm_n; n0 += kTileN) {
      const int nlim = std::min(kTileN, gemm_n - n0);
      float acc[kTileM][kTileN];
      for (int mi = 0; mi < kTileM; ++mi) {
        for (int ni = 0; ni < kTileN; ++ni) {
          acc[mi][ni] = 0.f;
        }
      }

      for (int k0 = 0; k0 < gemm_k; k0 += kTileK) {
        const int klim = std::min(kTileK, gemm_k - k0);
        for (int mi = 0; mi < mlim; ++mi) {
          const int oc = m0 + mi;
          for (int ni = 0; ni < nlim; ++ni) {
            const int col = n0 + ni;
            const int batch = col / spatial;
            const int pix = col - batch * spatial;
            const int pi = pix / Q;
            const int qi = pix - pi * Q;
            float sum = acc[mi][ni];
            for (int kk = 0; kk < klim; ++kk) {
              const int red = k0 + kk;
              const int rs = p.r * p.s;
              const int ci = red / rs;
              const int rs_i = red - ci * rs;
              const int ri = rs_i / p.s;
              const int si = rs_i - ri * p.s;
              const int ih = pi * p.stride + ri - p.pad;
              const int iw = qi * p.stride + si - p.pad;
              float iv = 0.f;
              if (static_cast<unsigned>(ih) < static_cast<unsigned>(p.h) &&
                  static_cast<unsigned>(iw) < static_cast<unsigned>(p.w)) {
                iv = input[((batch * p.c + ci) * p.h + ih) * p.w + iw];
              }
              const float fv = filter[((oc * p.c + ci) * p.r + ri) * p.s + si];
              sum += iv * fv;
            }
            acc[mi][ni] = sum;
          }
        }
      }

      for (int mi = 0; mi < mlim; ++mi) {
        const int oc = m0 + mi;
        for (int ni = 0; ni < nlim; ++ni) {
          const int col = n0 + ni;
          const int batch = col / spatial;
          const int pix = col - batch * spatial;
          const int pi = pix / Q;
          const int qi = pix - pi * Q;
          const std::size_t oi =
              ((static_cast<std::size_t>(batch) * static_cast<std::size_t>(p.k) + oc) *
                   static_cast<std::size_t>(P) +
               pi) *
                  static_cast<std::size_t>(Q) +
              qi;
          float value = acc[mi][ni];
          if (fused) {
            value = bias_relu_residual(value, bias[oc], residual[oi]);
          }
          output[oi] = value;
        }
      }
    }
  }
}

}  // namespace

void conv_implicit_gemm(const float* input, const float* filter, float* output, const ConvParams& p) {
  conv_implicit_gemm_impl(input, filter, nullptr, nullptr, output, p, false);
}

void conv_implicit_gemm_fused(const float* input, const float* filter, const float* bias,
                              const float* residual, float* output, const ConvParams& p) {
  conv_implicit_gemm_impl(input, filter, bias, residual, output, p, true);
}

}  // namespace fuselane
