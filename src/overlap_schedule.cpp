#include "fuselane/overlap.hpp"

#include <algorithm>

namespace fuselane {

// Backward walks from the last layer to the first. Compute is sequential.
// All-reduce of layer i starts at max(that layer's compute end, the comm
// cursor), so it overlaps backward of layer i-1. Layer 0's all-reduce stays
// after its compute.
std::vector<StreamInterval> schedule_backward(const std::vector<LayerCost>& layers) {
  std::vector<StreamInterval> intervals;
  intervals.reserve(layers.size() * 2);
  int compute_t = 0;
  int comm_t = 0;
  for (int layer = static_cast<int>(layers.size()) - 1; layer >= 0; --layer) {
    StreamInterval compute;
    compute.layer = layer;
    compute.stream = StreamKind::Compute;
    compute.start = compute_t;
    compute.end = compute_t + layers[static_cast<std::size_t>(layer)].compute_us;
    compute_t = compute.end;

    StreamInterval comm;
    comm.layer = layer;
    comm.stream = StreamKind::Comm;
    comm.start = std::max(compute.end, comm_t);
    comm.end = comm.start + layers[static_cast<std::size_t>(layer)].comm_us;
    comm_t = comm.end;

    intervals.push_back(compute);
    intervals.push_back(comm);
  }
  return intervals;
}

}  // namespace fuselane
