// SPDX-License-Identifier: Apache-2.0
// Which prompt states a model keeps on its card besides the host store. Pure bookkeeping: the model owns the buffers.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace crucible::nemochonk {

// A place is free, waits for its download (pending), or holds a copy of the stored checkpoint `id`. IDs are never used
// twice, so a place whose checkpoint left the store is only a miss. One controller thread calls every method.
class CardStates {
 public:
  explicit CardStates(int places) : places_(size_t(std::max(places, 0))) {}
  bool Any() const noexcept { return !places_.empty(); }
  // The place that was not used for the longest time; -1 when all wait for their download.
  int Oldest() const noexcept {
    int oldest = -1;
    for (int i = 0; i < int(places_.size()); ++i)
      if (!places_[i].pending && (oldest < 0 || places_[i].used < places_[oldest].used)) oldest = i;
    return oldest;
  }
  // Before the model writes into the place.
  void Claim(int place) noexcept { places_[size_t(place)] = {0, ++clock_, true}; }
  // Before the download, so that a failed one leaves nothing behind.
  void Free(int place) noexcept { places_[size_t(place)] = {}; }
  // The place now holds what the store keeps under `id`; older copies of that checkpoint are out of date.
  void Keep(int place, uint64_t id) noexcept {
    Forget(id);
    places_[size_t(place)] = {id, ++clock_, false};
  }
  void Forget(uint64_t id) noexcept {
    for (Place& p : places_) if (id && p.id == id) p = {};
  }
  // The place with the checkpoint, or -1. A hit is a use.
  int Find(uint64_t id) noexcept {
    for (int i = 0; i < int(places_.size()); ++i)
      if (id && places_[i].id == id) return places_[i].used = ++clock_, i;
    return -1;
  }

 private:
  struct Place {
    uint64_t id = 0, used = 0;
    bool pending = false;
  };
  std::vector<Place> places_;
  uint64_t clock_ = 0;
};

}  // namespace crucible::nemochonk
