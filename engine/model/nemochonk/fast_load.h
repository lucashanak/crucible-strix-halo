// SPDX-License-Identifier: Apache-2.0
// The fast weight load of Nano (CRUCIBLE_NEMO_LOAD): what is shared with other models is in exl3/fast_load.h.
//
// The stock load hashes the four shards with SHA-256 on every start and then reads them a second time with one thread.
#pragma once
#include "loader.h"
#include "../../exl3/fast_load.h"

namespace crucible::nemochonk::fast {
using namespace crucible::fast_load;

inline Options ParseOptions(const char* text) { return crucible::fast_load::ParseOptions(text, "CRUCIBLE_NEMO_LOAD"); }

// 2,048 rows of a BF16 matrix of the model width, so a slice of the readout ends at a block.
static_assert(kBlock == 2048ull * kWidth * 2);

// The packed projections read their matrices in a fixed order. Threads read ahead into a ring of buffers; the consumer
// takes them in the same order. `Memory` is host memory for device copies: Memory(bytes), Data(), and Settle(), which waits
// until the device has read the last contents.
struct Slice { std::string name; uint64_t start, bytes; };
template<class Memory> class Feed {
 public:
  Feed(const Source& source, std::vector<Slice> plan, int threads, int depth) : source_(source), plan_(std::move(plan)), slots_(size_t(depth)) {
    crew_.on_stop = [this] { const std::lock_guard<std::mutex> lock(mutex_); changed_.notify_all(); };
    for (const auto& s : plan_) largest_ = std::max(largest_, s.bytes);
    for (int i = 0; i < threads; ++i) crew_.Start([this] { Work(); });
  }
  // The next slice, which must be this one. The memory is valid until the next call. Device copies from it may still run then:
  // the reader that takes the memory next calls Settle first.
  Memory& Take(const std::string& name, uint64_t start, uint64_t bytes) {
    std::unique_lock<std::mutex> lock(mutex_);
    Require(taken_ < plan_.size() && plan_[taken_].name == name && plan_[taken_].start == start && plan_[taken_].bytes == bytes,
            "the read-ahead plan differs from the packing order");
    if (taken_) slots_[(taken_ - 1) % slots_.size()].free = true, changed_.notify_all();
    auto& slot = slots_[taken_ % slots_.size()];
    changed_.wait(lock, [&] { return crew_.stop || (slot.ready && slot.index == taken_); });
    if (crew_.stop) { lock.unlock(); crew_.Check(); Require(false, "the read-ahead stopped"); }
    slot.ready = false;
    ++taken_;
    return *slot.memory;
  }
  void Finish() {
    Require(taken_ == plan_.size(), "the read-ahead plan has more reads than the packing");
    crew_.Join();
  }

 private:
  struct Slot { std::unique_ptr<Memory> memory; bool ready = false, free = true; size_t index = 0; };
  void Work() {
    while (true) {
      size_t i;
      Slot* slot;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        if (next_ == plan_.size() || crew_.stop) return;
        i = next_++;
        slot = &slots_[i % slots_.size()];
        // Slice i-depth used this slot before. It is free once the consumer asked for the slice after it.
        changed_.wait(lock, [&] { return crew_.stop || (slot->free && taken_ + slots_.size() > i); });
        if (crew_.stop) return;
        slot->free = false;
      }
      if (slot->memory) slot->memory->Settle(); else slot->memory = std::make_unique<Memory>(largest_);
      source_.Read(plan_[i].name, plan_[i].start, slot->memory->Data(), plan_[i].bytes);
      const std::lock_guard<std::mutex> lock(mutex_);
      slot->index = i;
      slot->ready = true;
      changed_.notify_all();
    }
  }
  const Source& source_;
  std::vector<Slice> plan_;
  std::vector<Slot> slots_;
  uint64_t largest_ = 0;
  size_t next_ = 0, taken_ = 0;
  std::mutex mutex_;
  std::condition_variable changed_;
  Crew crew_;  // last: joined before the rest goes
};
}  // namespace crucible::nemochonk::fast
