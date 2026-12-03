#include "fuselane/conv.hpp"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string need(int& i, int argc, char** argv, const char* flag) {
  if (i + 1 >= argc) {
    throw std::runtime_error(std::string("missing value for ") + flag);
  }
  ++i;
  return argv[i];
}

}  // namespace

int main(int argc, char** argv) {
  fuselane::ConvParams params;
  params.n = 1;
  params.c = 1;
  params.h = 8;
  params.w = 8;
  params.k = 1;
  params.r = 3;
  params.s = 3;
  params.stride = 1;
  params.pad = 1;
  std::string mode = "tiled";
  std::string output;
  std::uint32_t seed = 1;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--mode") {
        mode = need(i, argc, argv, "--mode");
      } else if (arg == "--output") {
        output = need(i, argc, argv, "--output");
      } else if (arg == "--seed") {
        seed = static_cast<std::uint32_t>(std::stoul(need(i, argc, argv, "--seed")));
      } else if (arg == "--n") {
        params.n = std::stoi(need(i, argc, argv, "--n"));
      } else if (arg == "--c") {
        params.c = std::stoi(need(i, argc, argv, "--c"));
      } else if (arg == "--h") {
        params.h = std::stoi(need(i, argc, argv, "--h"));
      } else if (arg == "--w") {
        params.w = std::stoi(need(i, argc, argv, "--w"));
      } else if (arg == "--k") {
        params.k = std::stoi(need(i, argc, argv, "--k"));
      } else if (arg == "--r") {
        params.r = std::stoi(need(i, argc, argv, "--r"));
      } else if (arg == "--s") {
        params.s = std::stoi(need(i, argc, argv, "--s"));
      } else if (arg == "--stride") {
        params.stride = std::stoi(need(i, argc, argv, "--stride"));
      } else if (arg == "--pad") {
        params.pad = std::stoi(need(i, argc, argv, "--pad"));
      } else {
        std::cerr << "unknown argument " << arg << "\n";
        return 2;
      }
    }
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 2;
  }

  if (output.empty()) {
    std::cerr << "--output is required\n";
    return 2;
  }
  if (fuselane::output_h(params) <= 0 || fuselane::output_w(params) <= 0) {
    std::cerr << "convolution output size is empty\n";
    return 2;
  }

  std::vector<float> input(fuselane::input_count(params));
  std::vector<float> filter(fuselane::filter_count(params));
  std::vector<float> result(fuselane::output_count(params));
  fuselane::fill_lcg(input.data(), input.size(), seed);
  fuselane::fill_lcg(filter.data(), filter.size(), seed + 1);

  if (mode == "naive") {
    fuselane::conv_naive(input.data(), filter.data(), result.data(), params);
  } else if (mode == "tiled") {
    fuselane::conv_implicit_gemm(input.data(), filter.data(), result.data(), params);
  } else if (mode == "fused") {
    std::vector<float> bias(static_cast<std::size_t>(params.k));
    std::vector<float> residual(result.size());
    fuselane::fill_lcg(bias.data(), bias.size(), seed + 2);
    fuselane::fill_lcg(residual.data(), residual.size(), seed + 3);
    fuselane::conv_implicit_gemm_fused(input.data(), filter.data(), bias.data(), residual.data(),
                                       result.data(), params);
  } else {
    std::cerr << "mode must be naive, tiled, or fused\n";
    return 2;
  }

  std::ofstream out(output, std::ios::binary);
  if (!out) {
    std::cerr << "cannot write " << output << "\n";
    return 1;
  }
  out.write(reinterpret_cast<const char*>(result.data()),
            static_cast<std::streamsize>(result.size() * sizeof(float)));
  if (!out) {
    std::cerr << "failed while writing " << output << "\n";
    return 1;
  }
  return 0;
}
