// Changed in 2026 by the two-GPU split fork, not by the Crucible authors. See docs/SPLIT.md.
#pragma once
#include <cstdint>

namespace crucible {
struct MigrationWaitResult {
  bool available;
  int stable = 0, waited = 0;
};

// The global counter can keep changing because of unrelated processes.
// A startup check must not wait without a time limit. One pause is a quarter of a second (warmup.h): three quiet
// ones in a row end the wait, so a quiet host waits 0.75 s and a busy one up to 30 s.
template<class Reader, class Sleeper>
MigrationWaitResult WaitForMigration(Reader read, Sleeper pause) {
  constexpr int kStablePauses = 3, kMaxPauses = 120;
  uint64_t previous = 0;
  MigrationWaitResult result{read(previous)};
  while (result.available && result.stable < kStablePauses && result.waited < kMaxPauses) {
    pause(); ++result.waited;
    uint64_t current = 0;
    result.available = read(current);
    result.stable = result.available && current == previous ? result.stable+1 : 0;
    previous = current;
  }
  return result;
}
}  // namespace crucible
