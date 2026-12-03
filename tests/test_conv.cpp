#include "fuselane/conv.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool cond, const std::string& message) {
  if (!cond) {
    std::cerr << "FAIL " << message << "\n";
    ++g_failures;
  }
}

float max_abs(const std::vector<float>& a, const std::vector<float>& b) {
  float worst = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]));
  }
  return worst;
}

void check_match(const fuselane::ConvParams& p, const std::string& name) {
  std::vector<float> input(fuselane::input_count(p));
  std::vector<float> filter(fuselane::filter_count(p));
  std::vector<float> naive(fuselane::output_count(p));
  std::vector<float> tiled(fuselane::output_count(p));
  fuselane::fill_lcg(input.data(), input.size(), 7);
  fuselane::fill_lcg(filter.data(), filter.size(), 19);
  fuselane::conv_naive(input.data(), filter.data(), naive.data(), p);
  fuselane::conv_implicit_gemm(input.data(), filter.data(), tiled.data(), p);
  const float diff = max_abs(naive, tiled);
  expect(diff <= 1e-6f, name + " naive vs tiled diff " + std::to_string(diff));
}

void check_fused(const fuselane::ConvParams& p, const std::string& name) {
  std::vector<float> input(fuselane::input_count(p));
  std::vector<float> filter(fuselane::filter_count(p));
  std::vector<float> conv(fuselane::output_count(p));
  std::vector<float> fused(fuselane::output_count(p));
  std::vector<float> epilogue(fuselane::output_count(p));
  std::vector<float> bias(static_cast<std::size_t>(p.k));
  std::vector<float> residual(conv.size());
  fuselane::fill_lcg(input.data(), input.size(), 3);
  fuselane::fill_lcg(filter.data(), filter.size(), 5);
  fuselane::fill_lcg(bias.data(), bias.size(), 9);
  fuselane::fill_lcg(residual.data(), residual.size(), 13);
  fuselane::conv_naive(input.data(), filter.data(), conv.data(), p);
  fuselane::apply_epilogue(conv.data(), bias.data(), residual.data(), epilogue.data(), p.n, p.k,
                           fuselane::output_h(p), fuselane::output_w(p));
  fuselane::conv_implicit_gemm_fused(input.data(), filter.data(), bias.data(), residual.data(),
                                     fused.data(), p);
  const float diff = max_abs(epilogue, fused);
  expect(diff <= 1e-6f, name + " fused epilogue diff " + std::to_string(diff));
}

}  // namespace

int main() {
  {
    fuselane::ConvParams p;
    p.n = 1;
    p.c = 1;
    p.h = 1;
    p.w = 1;
    p.k = 1;
    p.r = 1;
    p.s = 1;
    p.stride = 1;
    p.pad = 0;
    check_match(p, "1x1");
  }
  {
    fuselane::ConvParams p;
    p.n = 2;
    p.c = 3;
    p.h = 7;
    p.w = 9;
    p.k = 5;
    p.r = 3;
    p.s = 3;
    p.stride = 2;
    p.pad = 1;
    check_match(p, "stride2");
    check_fused(p, "stride2");
  }
  {
    fuselane::ConvParams p;
    p.n = 1;
    p.c = 16;
    p.h = 14;
    p.w = 14;
    p.k = 16;
    p.r = 3;
    p.s = 3;
    p.stride = 1;
    p.pad = 1;
    check_match(p, "resnet-like");
    check_fused(p, "resnet-like");
  }
  {
    fuselane::ConvParams p;
    p.n = 1;
    p.c = 8;
    p.h = 13;
    p.w = 15;
    p.k = 7;
    p.r = 1;
    p.s = 3;
    p.stride = 1;
    p.pad = 0;
    check_match(p, "asymmetric");
  }

  const float negative = fuselane::bias_relu_residual(-2.f, 0.5f, 1.f);
  const float positive = fuselane::bias_relu_residual(2.f, 0.5f, 1.f);
  expect(negative == 1.f, "relu clamps a negative pre-activation to the residual");
  expect(positive == 3.5f, "relu keeps a positive pre-activation and adds the residual");

  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "conv tests passed\n";
  return 0;
}
