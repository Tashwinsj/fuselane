#pragma once

#include <vector>

namespace fuselane {

enum class StreamKind { Compute, Comm };

struct LayerCost {
  int compute_us = 0;
  int comm_us = 0;
};

struct StreamInterval {
  int layer = 0;
  StreamKind stream = StreamKind::Compute;
  int start = 0;
  int end = 0;
};

// Backward schedule. Compute of layer i runs on the compute stream. The
// all-reduce of that layer's gradient starts when the compute finishes, on
// the communication stream, so it overlaps the backward compute of layer i-1.
std::vector<StreamInterval> schedule_backward(const std::vector<LayerCost>& layers);

}  // namespace fuselane
