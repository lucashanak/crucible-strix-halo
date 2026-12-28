// Counters of the decode lanes and, for tests, a control page: CRUCIBLE_SPLIT=...,dlanetest=FILE names a file of at least 64
// bytes that one engine maps. The test writes `on` between two commands, so one start gives passes with and without
// lanes, and reads the counters to prove which path ran. Without the key the lanes follow dlanes=N alone.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <string>

#include "fatal.h"
#include "decode_lanes.h"

namespace crucible {

struct DecodeLaneCounts {
  std::uint32_t on;      // written by the test. Bit 0: lanes. Bit 1: no launch of wake=1
  std::uint32_t lanes;   // passes in two lanes
  std::uint32_t cut;     // of them: one user in both lanes
  std::uint32_t whole;   // verify passes that ran as one although dlanes=2
  std::uint32_t rows;    // rows of the passes in two lanes
  std::uint32_t wakes;   // launches of wake=1
};

class DecodeLanePage {
 public:
  void Open(const std::string& path) {
    if (path.empty()) return;
    const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    struct stat info {};
    const bool fits = fd >= 0 && ::fstat(fd, &info) == 0 && info.st_size >= off_t(kBytes);
    void* const page = fits ? ::mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    if (fd >= 0) ::close(fd);
    if (page == MAP_FAILED)
      SwitchFatal(std::string("CRUCIBLE_SPLIT dlanetest: cannot map ") + std::to_string(kBytes) + " bytes of " + path);
    counts_ = static_cast<DecodeLaneCounts*>(page);
    std::fprintf(stderr, "split: TEST: %s turns the decode lanes on and off\n", path.c_str());
  }
  DecodeLanePage() = default;
  DecodeLanePage(const DecodeLanePage&) = delete;
  DecodeLanePage& operator=(const DecodeLanePage&) = delete;
  ~DecodeLanePage() {
    if (counts_ != &own_) ::munmap(counts_, kBytes);
  }

  bool On() const { return (__atomic_load_n(&counts_->on, __ATOMIC_ACQUIRE) & 1) != 0; }
  // Whether wake=1 may launch now. Counts the launch.
  bool Wake() {
    if (__atomic_load_n(&counts_->on, __ATOMIC_ACQUIRE) & 2) return false;
    CountUp(counts_->wakes, 1);
    return true;
  }
  const DecodeLaneCounts& Counts() const { return *counts_; }
  // At the end of the engine.
  void Report() const noexcept {
    std::fprintf(stderr, "split: decode lanes: %u passes in two lanes (%u of one user, %u rows), %u passes as one\n",
                 counts_->lanes, counts_->cut, counts_->rows, counts_->whole);
  }
  void Count(const DecodeLanes& lanes) {
    if (!lanes.On()) {
      CountUp(counts_->whole, 1);
      return;
    }
    if (counts_->lanes == 0)
      std::fprintf(stderr, "split: first decode pass in two lanes: %d and %d rows, users: %d\n", lanes.rows[0],
                   lanes.rows[1], lanes.users);
    CountUp(counts_->lanes, 1);
    CountUp(counts_->cut, lanes.cut);
    CountUp(counts_->rows, std::uint32_t(lanes.rows[0] + lanes.rows[1]));
  }

 private:
  static constexpr std::size_t kBytes = 64;
  static_assert(sizeof(DecodeLaneCounts) <= kBytes);
  static void CountUp(std::uint32_t& to, std::uint32_t n) { __atomic_fetch_add(&to, n, __ATOMIC_RELEASE); }
  DecodeLaneCounts own_{1, 0, 0, 0, 0, 0};
  DecodeLaneCounts* counts_ = &own_;
};

}  // namespace crucible
