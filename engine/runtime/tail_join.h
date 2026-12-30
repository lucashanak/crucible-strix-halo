// Two-device split, join=1 (docs/SPLIT.md): the last page boundary of a prompt falls inside a launch, between its two
// lanes. The first lane leaves its state layer by layer, and the second lane changes it in the same layer, so each part
// of the checkpoint is taken between the two. This is the ledger of these copies. No HIP.
#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace crucible {

class BorderCapture {
 public:
  struct Copy {
    std::size_t offset, bytes;  // in the state slab and in the checkpoint
  };
  // base: the slab. spans: every part that a checkpoint holds.
  void Begin(const std::uint8_t* base, std::vector<std::pair<const void*, std::size_t>> spans) {
    base_ = base;
    left_ = std::move(spans);
    on_ = true;
  }
  bool On() const noexcept { return on_; }
  // The copy of the part at `source`. A part is copied once.
  Copy Take(const void* source) {
    for (auto& span : left_) {
      if (span.first != source) continue;
      const Copy copy{std::size_t(static_cast<const std::uint8_t*>(source) - base_), span.second};
      span = left_.back();
      left_.pop_back();
      return copy;
    }
    throw std::logic_error("prompt tail join: a state part outside the checkpoint, or taken twice");
  }
  // Every part was taken.
  void End() {
    on_ = false;
    if (!left_.empty()) throw std::logic_error("prompt tail join: the checkpoint misses a state part");
  }
  void Cancel() noexcept { on_ = false; }

 private:
  const std::uint8_t* base_ = nullptr;
  std::vector<std::pair<const void*, std::size_t>> left_;
  bool on_ = false;
};

}  // namespace crucible
