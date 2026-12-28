// Two decode lanes of the Flash-Next split (CRUCIBLE_SPLIT=...,dlanes=2): the card computes the dense half of lane B
// while the integrated GPU computes the experts of lane A. This header cuts one decode pass into the two lanes and says
// where their rows lie. Host code only, tests/split_flashnext/split_fn_decode_lanes_test.cc.
//
// A cut of one user relies on the state kernels alone. GdnVerifyKernel folds `replay` pending rows and then the new
// rows, stores the state after row commit-1 and writes the rows from `commit` on back as pending rows. Lane B starts
// from what lane A stored: it folds A's uncommitted rows again (replay) and, when the pass commits none of B's rows,
// commit = -replay names a row before the first one, so it stores nothing and writes the same pending rows once more.
// The attention layers write K/V at pos + r and read only earlier positions.
#pragma once
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "../gfx1151/limits.h"

namespace crucible {

// The rows of one stream in a packed pass, and what its state kernels do with them.
struct DecodeSpan {
  int stream, row, pos, rows, replay, commit;
};

inline constexpr int kDecodeLanes = 2;
inline constexpr int kDecodeLaneUsers = 8;  // the most users that dlaneusers=N can name

// Rows that a lane holds at most, when up to `users` users share a pass of kPackedRows rows and one user has kMaxRows.
struct DecodeLaneCaps {
  int rows[kDecodeLanes];
};
constexpr DecodeLaneCaps LaneCaps(int users) {
  if (users <= 1) return {{(kMaxRows + 1) / 2, kMaxRows / 2}};
  return {{std::min((kPackedRows + kMaxRows) / 2, (users + 1) * kMaxRows / 2), std::min(kPackedRows / 2, users * kMaxRows / 2)}};
}

struct DecodeLanes {
  // `row` counts from the lane's first row. Empty lanes: the pass runs as one.
  std::vector<DecodeSpan> spans[kDecodeLanes];
  int rows[kDecodeLanes] = {0, 0};
  int users = 0;
  bool cut = false;                 // one user in both lanes
  std::vector<int> order;           // the pass's spans in the order of their rows: lane A, then lane B
  bool On() const { return rows[1] > 0; }
};

namespace lanes_detail {
inline void AddLaneSpan(DecodeLanes& lanes, int lane, DecodeSpan span) {
  span.row = lanes.rows[lane];
  lanes.rows[lane] += span.rows;
  lanes.spans[lane].push_back(span);
}
}  // namespace lanes_detail

// One user: the first (R + 1) / 2 rows, then the rest. No lanes for one row, for more than kMaxRows rows, and for a pass
// that commits all of its rows (a prompt, a plain step).
inline DecodeLanes CutUser(const DecodeSpan& span) {
  DecodeLanes out;
  out.users = 1;
  const int r = span.rows, c = span.commit;
  if (r < 2 || r > kMaxRows || c < 1 || c >= r) return out;
  const int a = (r + 1) / 2, stored = std::min(c, a), again = a - stored;
  lanes_detail::AddLaneSpan(out, 0, {span.stream, 0, span.pos, a, span.replay, stored});
  lanes_detail::AddLaneSpan(out, 1, {span.stream, 0, span.pos + a, r - a, again, c > a ? c - a : -again});
  out.cut = true;
  out.order = {0};
  return out;
}

// Several users: each one whole in one lane, the row counts as even as possible, and the larger lane first, because the
// card has nothing to do while the experts of the first lane of a pass run. Equal choices: the first users go to lane A.
inline DecodeLanes DealUsers(const std::vector<DecodeSpan>& spans) {
  DecodeLanes out;
  const int n = int(spans.size());
  out.users = n;
  if (n < 2 || n > kDecodeLaneUsers) return out;
  int total = 0;
  for (const DecodeSpan& s : spans) {
    if (s.rows < 1 || s.rows > kMaxRows) return out;
    total += s.rows;
  }
  if (total > kPackedRows) return out;
  unsigned best = 0;
  int best_rows = total;
  // Bit n-1-i: user i is in lane A. From high to low, so the first of equal choices has the first users.
  for (unsigned mask = (1u << n) - 2; mask > 0; --mask) {
    int rows = 0;
    for (int i = 0; i < n; ++i)
      if (mask >> (n - 1 - i) & 1) rows += spans[i].rows;
    if (2 * rows >= total && rows < best_rows) best = mask, best_rows = rows;
  }
  for (int lane = 0; lane < kDecodeLanes; ++lane)
    for (int i = 0; i < n; ++i)
      if (int(best >> (n - 1 - i) & 1) == 1 - lane) {
        lanes_detail::AddLaneSpan(out, lane, spans[i]);
        out.order.push_back(i);
      }
  return out;
}

// The lanes of one pass. `users`: dlaneusers=N. A pass with more users runs as one.
inline DecodeLanes PlanDecodeLanes(const std::vector<DecodeSpan>& spans, int users) {
  DecodeLanes none;
  none.users = int(spans.size());
  if (none.users > std::max(1, users)) return none;
  DecodeLanes out = spans.size() == 1 ? CutUser(spans[0]) : DealUsers(spans);
  const DecodeLaneCaps caps = LaneCaps(users);
  for (int lane = 0; lane < kDecodeLanes; ++lane)
    if (out.rows[lane] > caps.rows[lane]) return none;
  return out.On() ? out : none;
}

// The lanes' own residual rows. Lane B always starts at the same row, and lane A ends there. So the rows of a pass are
// one block for the embedding and the PLE, and an output projection needs one job for each row count of each lane.
struct DecodeLaneRoom {
  DecodeLaneCaps caps{};
  constexpr int Rows() const { return caps.rows[0] + caps.rows[1]; }
  constexpr int First(int lane, int rows) const { return lane ? caps.rows[0] : caps.rows[0] - rows; }
};

// The order of one pass, for any engine: layer by layer, lane A before lane B, and in front of each lane's dense half
// the experts' result of its last layer. `Steps` has Inject(lane) and Front(lane, layer), the dense half with the hop out.
template <class Steps>
class DecodeLaneOrder {
 public:
  explicit DecodeLaneOrder(Steps& steps) : steps_(steps) {}
  void Layer(int layer) {
    for (int lane = 0; lane < kDecodeLanes; ++lane) {
      Inject(lane);
      steps_.Front(lane, layer);
      open_[lane] = true;
    }
  }
  // Before a step that reads or writes the rows of both lanes: the PLE, and everything after the last layer.
  void Flush() {
    for (int lane = 0; lane < kDecodeLanes; ++lane) Inject(lane);
  }

 private:
  void Inject(int lane) {
    if (!open_[lane]) return;
    open_[lane] = false;
    steps_.Inject(lane);
  }
  Steps& steps_;
  bool open_[kDecodeLanes] = {false, false};
};

}  // namespace crucible
