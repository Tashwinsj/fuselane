#include "fuselane/conv.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Shape {
  const char* name;
  fuselane::ConvParams params;
};

// Same ResNet-50 3x3 maps as shapes/resnet50_3x3.json.
const Shape kShapes[] = {
    {"layer1_3x3", {1, 64, 56, 56, 64, 3, 3, 1, 1}},
    {"layer2_3x3", {1, 128, 28, 28, 128, 3, 3, 1, 1}},
    {"layer3_3x3", {1, 256, 14, 14, 256, 3, 3, 1, 1}},
    {"layer4_3x3", {1, 512, 7, 7, 512, 3, 3, 1, 1}},
};

double seconds(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
  return std::chrono::duration<double>(end - start).count();
}

}  // namespace

int main() {
  std::cout << "shape,naive_ms,tiled_ms,speedup\n";
  for (const Shape& shape : kShapes) {
    const fuselane::ConvParams& p = shape.params;
    std::vector<float> input(fuselane::input_count(p));
    std::vector<float> filter(fuselane::filter_count(p));
    std::vector<float> naive(fuselane::output_count(p));
    std::vector<float> tiled(fuselane::output_count(p));
    fuselane::fill_lcg(input.data(), input.size(), 11);
    fuselane::fill_lcg(filter.data(), filter.size(), 29);

    constexpr int kIters = 2;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      fuselane::conv_naive(input.data(), filter.data(), naive.data(), p);
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      fuselane::conv_implicit_gemm(input.data(), filter.data(), tiled.data(), p);
    }
    auto t2 = std::chrono::steady_clock::now();

    const double naive_ms = 1000.0 * seconds(t0, t1) / kIters;
    const double tiled_ms = 1000.0 * seconds(t1, t2) / kIters;
    const double speedup = tiled_ms > 0.0 ? naive_ms / tiled_ms : 0.0;
    std::cout << shape.name << "," << naive_ms << "," << tiled_ms << "," << speedup << "\n";
  }
  return 0;
}
