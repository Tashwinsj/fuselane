#include "fuselane/overlap.hpp"

#include <iostream>
#include <vector>

namespace {

const fuselane::StreamInterval* find_interval(const std::vector<fuselane::StreamInterval>& intervals,
                                              int layer, fuselane::StreamKind stream) {
  for (const auto& interval : intervals) {
    if (interval.layer == layer && interval.stream == stream) {
      return &interval;
    }
  }
  return nullptr;
}

bool contains(const fuselane::StreamInterval& outer, const fuselane::StreamInterval& inner) {
  return inner.start >= outer.start && inner.end <= outer.end;
}

bool overlaps(const fuselane::StreamInterval& a, const fuselane::StreamInterval& b) {
  return a.start < b.end && b.start < a.end;
}

}  // namespace

int main() {
  const std::vector<fuselane::LayerCost> layers = {
      {100, 40},
      {120, 50},
      {90, 30},
  };
  const auto intervals = fuselane::schedule_backward(layers);
  if (intervals.size() != 6) {
    std::cerr << "expected 6 intervals\n";
    return 1;
  }

  for (int layer = static_cast<int>(layers.size()) - 1; layer >= 1; --layer) {
    const auto* comm = find_interval(intervals, layer, fuselane::StreamKind::Comm);
    const auto* compute = find_interval(intervals, layer, fuselane::StreamKind::Compute);
    const auto* next = find_interval(intervals, layer - 1, fuselane::StreamKind::Compute);
    if (comm == nullptr || compute == nullptr || next == nullptr) {
      std::cerr << "missing interval for layer " << layer << "\n";
      return 1;
    }
    if (comm->start < compute->end) {
      std::cerr << "all-reduce of layer " << layer << " starts before its backward finishes\n";
      return 1;
    }
    if (!overlaps(*comm, *next) || !contains(*next, *comm)) {
      std::cerr << "all-reduce of layer " << layer
                << " is not hidden inside backward compute of layer " << (layer - 1) << "\n";
      return 1;
    }
  }

  const auto* tail = find_interval(intervals, 0, fuselane::StreamKind::Comm);
  const auto* last_compute = find_interval(intervals, 0, fuselane::StreamKind::Compute);
  if (tail == nullptr || last_compute == nullptr || tail->start != last_compute->end) {
    std::cerr << "the earliest layer's all-reduce should remain after its backward\n";
    return 1;
  }

  std::cout << "overlap schedule passed\n";
  return 0;
}
