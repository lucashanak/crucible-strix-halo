// CPU test of engine/runtime/decode_lanes.h: the cut of every decode pass, the state logic of a cut user against the
// index logic of GdnVerifyKernel (engine/layers/gdn_verify.h), and the order of the steps of a pass.
#include "../../engine/runtime/decode_lanes.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <string>

using namespace crucible;

#define CHECK(x) \
  do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

// ---- One stream's recurrent state, with rows as numbers. A state is the list of the rows folded into it.
struct Stream {
  std::vector<int> state;
  int pend[2 * kMaxRows] = {};  // rows past the state, as the kernel keeps them
  std::vector<int> kv;          // attention cache: the row at each position
  std::vector<std::vector<int>> out;
};

// The loop of GdnVerifyKernel over replay + rows, and the K/V write of the attention kernels.
static void Launch(Stream& s, const DecodeSpan& a, const std::vector<int>& rows_in, int first) {
  CHECK(a.replay >= 0 && a.replay < kMaxRows && a.rows >= 1 && a.rows <= kMaxRows);
  std::vector<int> all(s.pend, s.pend + a.replay);
  all.insert(all.end(), rows_in.begin() + first, rows_in.begin() + first + a.rows);
  std::vector<int> S = s.state, store = s.state;
  for (int i = 0; i < a.replay + a.rows; ++i) {
    const int r = i - a.replay;
    S.push_back(all[i]);
    if (r >= 0) s.out.push_back(S);
    if (r == a.commit - 1) store = S;
  }
  for (int r = a.commit; r < a.rows; ++r) {
    CHECK(r - a.commit < 2 * kMaxRows);
    s.pend[r - a.commit] = a.replay + r >= 0 ? all[a.replay + r] : -1;  // a spoiled plan can name a row before the replay
  }
  s.state = store;
  s.kv.resize(std::max<size_t>(s.kv.size(), a.pos + a.rows), -1);
  for (int r = 0; r < a.rows; ++r) {
    for (int p = 0; p < a.pos + r; ++p) CHECK(s.kv[p] >= 0);  // a row reads every earlier position
    s.kv[a.pos + r] = rows_in[first + r];
  }
}

static bool Same(const Stream& a, const Stream& b, int pending) {
  return a.state == b.state && a.out == b.out && a.kv == b.kv && std::equal(a.pend, a.pend + pending, b.pend);
}

// Every rows, replay and commit value of one user. `spoil` changes the plan first; returns how many cases then differ.
static int StateCases(const std::function<void(DecodeLanes&)>& spoil, int* cases = nullptr) {
  int differ = 0, count = 0;
  for (int R = 2; R <= kMaxRows; ++R)
    for (int replay = 0; replay < kMaxRows; ++replay)
      for (int c = 1; c < R; ++c) {
        const int pos = 20 + replay;
        Stream one;
        one.kv.assign(pos, 7);
        for (int i = 0; i < 20; ++i) one.state.push_back(i);
        for (int i = 0; i < replay; ++i) one.pend[i] = 100 + i;
        Stream two = one;
        std::vector<int> rows(R);
        std::iota(rows.begin(), rows.end(), 200);
        const DecodeSpan span{3, 0, pos, R, replay, c};
        Launch(one, span, rows, 0);
        DecodeLanes lanes = PlanDecodeLanes({span}, 6);
        CHECK(lanes.On() && lanes.cut && lanes.users == 1);
        const int a = (R + 1) / 2;
        CHECK(lanes.rows[0] == a && lanes.rows[1] == R - a);
        const DecodeSpan &A = lanes.spans[0][0], &B = lanes.spans[1][0];
        CHECK(A.stream == 3 && B.stream == 3 && A.row == 0 && B.row == 0 && A.pos == pos && B.pos == pos + a);
        CHECK(A.replay == replay && A.commit == std::min(c, a) && B.replay == a - std::min(c, a));
        CHECK(B.commit == (c > a ? c - a : -B.replay));
        if (c == 1) CHECK(B.replay == a - 1 && B.commit == -(a - 1));  // the verify pass of a chat
        // commit == 0 with rows to replay would store the state of the last replayed row.
        CHECK(B.commit != 0 || B.replay == 0);
        if (spoil) spoil(lanes);
        int first[2] = {0, a};
        const bool swapped = lanes.order[0] == 1;
        for (int i = 0; i < 2; ++i) {
          const int lane = swapped ? 1 - i : i;
          if (swapped) two.kv.resize(R + pos, 0);  // the reads then find a value, and only the comparison can fail
          Launch(two, lanes.spans[lane][0], rows, first[lane]);
        }
        ++count;
        differ += !Same(one, two, R - c);
      }
  if (cases) *cases = count;
  return differ;
}

static void State() {
  int cases = 0;
  CHECK(StateCases(nullptr, &cases) == 0);
  CHECK(cases == 28 * 8);  // sum over R = 2..8 of R - 1, and 8 replay counts
  // Each of these faults must show.
  CHECK(StateCases([](DecodeLanes& l) { l.spans[1][0].commit = 0; }) > 0);             // stores after the replay
  CHECK(StateCases([](DecodeLanes& l) { l.spans[1][0].commit += 1; }) > 0);
  CHECK(StateCases([](DecodeLanes& l) { l.spans[0][0].commit = l.rows[0]; }) > 0);     // lane A commits its drafts
  CHECK(StateCases([](DecodeLanes& l) { l.spans[1][0].replay = 0; }) > 0);             // lane B forgets lane A's rows
  CHECK(StateCases([](DecodeLanes& l) { l.spans[1][0].replay = 0; l.spans[1][0].commit = 0; }) > 0);
  CHECK(StateCases([](DecodeLanes& l) { l.spans[0][0].replay = 0; }) > 0);
  CHECK(StateCases([](DecodeLanes& l) { l.order = {1, 0}; }) == cases);                // B before A: always wrong
}

static void NoLanes() {
  for (int users = 1; users <= kDecodeLaneUsers; ++users) {
    CHECK(!PlanDecodeLanes({}, users).On());
    CHECK(!PlanDecodeLanes({{0, 0, 5, 1, 2, 1}}, users).On());       // one row
    CHECK(!PlanDecodeLanes({{0, 0, 5, 4, 0, 4}}, users).On());       // a prompt commits every row
    CHECK(!PlanDecodeLanes({{0, 0, 5, 9, 0, 1}}, users).On());       // a long span
    CHECK(PlanDecodeLanes({{0, 0, 5, 2, 0, 1}}, users).On());
    std::vector<DecodeSpan> more;
    for (int i = 0; i <= users; ++i) more.push_back({i, i, 9, 1, 0, 1});
    CHECK(!PlanDecodeLanes(more, users).On());
    if (more.size() <= size_t(kDecodeLaneUsers)) CHECK(PlanDecodeLanes(more, users + 1).On());
  }
}

static int deals = 0;
static void Deal(const std::vector<int>& rows) {
  const int n = int(rows.size()), total = std::accumulate(rows.begin(), rows.end(), 0);
  std::vector<DecodeSpan> spans;
  int at = 0;
  for (int i = 0; i < n; ++i) {
    spans.push_back({10 + i, at, 100 * i, rows[i], i % 8, 1});
    at += rows[i];
  }
  const DecodeLanes lanes = PlanDecodeLanes(spans, n);
  CHECK(lanes.On() && !lanes.cut && lanes.users == n && lanes.rows[0] + lanes.rows[1] == total);
  int best = total;
  for (unsigned m = 1; m + 1 < 1u << n; ++m) {
    int a = 0;
    for (int i = 0; i < n; ++i) a += m >> i & 1 ? rows[i] : 0;
    best = std::min(best, std::max(a, total - a));
  }
  CHECK(lanes.rows[0] == best && lanes.rows[0] >= lanes.rows[1] && lanes.rows[1] >= 1);
  const DecodeLaneCaps caps = LaneCaps(n), all = LaneCaps(kDecodeLaneUsers);
  for (int lane = 0; lane < 2; ++lane) CHECK(lanes.rows[lane] <= caps.rows[lane] && caps.rows[lane] <= all.rows[lane]);
  // Whole users, each once, unchanged but for the row; the lanes' rows are in `order`.
  std::vector<bool> seen(n, false);
  size_t next = 0;
  for (int lane = 0; lane < 2; ++lane) {
    int row = 0;
    for (const DecodeSpan& s : lanes.spans[lane]) {
      const int i = lanes.order[next++];
      const DecodeSpan& want = spans[i];
      CHECK(!seen[i] && s.stream == want.stream && s.row == row && s.pos == want.pos && s.rows == want.rows &&
            s.replay == want.replay && s.commit == want.commit);
      seen[i] = true;
      row += s.rows;
    }
    CHECK(row == lanes.rows[lane]);
  }
  CHECK(next == size_t(n));
  ++deals;
}

static void Deals() {
  // Every multiset of 2..8 users with 1..8 rows each, up to 32 rows, in rising order and in one mixed order.
  std::vector<int> rows;
  const std::function<void(int, int, int)> grow = [&](int least, int left, int total) {
    if (rows.size() >= 2) {
      Deal(rows);
      std::vector<int> mixed = rows;
      std::rotate(mixed.begin(), mixed.begin() + mixed.size() / 2, mixed.end());
      std::reverse(mixed.begin() + 1, mixed.end());
      Deal(mixed);
    }
    if (!left) return;
    for (int r = least; r <= kMaxRows && total + r <= kPackedRows; ++r) {
      rows.push_back(r);
      grow(r, left - 1, total + r);
      rows.pop_back();
    }
  };
  grow(1, kDecodeLaneUsers, 0);
  CHECK(deals > 5000);
  // More than 32 rows, and a user with a long span: the pass runs as one.
  CHECK(!PlanDecodeLanes(std::vector<DecodeSpan>(5, DecodeSpan{0, 0, 0, 7, 0, 1}), 8).On());
  CHECK(!PlanDecodeLanes({{0, 0, 0, 9, 0, 1}, {1, 9, 0, 2, 0, 1}}, 8).On());
  // Equal choices: the first users go to lane A, so equal passes get equal lanes.
  const DecodeLanes even = PlanDecodeLanes({{4, 0, 0, 2, 0, 1}, {5, 2, 0, 2, 0, 1}, {6, 4, 0, 2, 0, 1}, {7, 6, 0, 2, 0, 1}}, 6);
  CHECK((even.order == std::vector<int>{0, 1, 2, 3}));
}

static void Room() {
  static_assert(LaneCaps(1).rows[0] == 4 && LaneCaps(1).rows[1] == 4);
  static_assert(LaneCaps(8).rows[0] == 20 && LaneCaps(8).rows[1] == 16);
  for (int users = 1; users <= kDecodeLaneUsers; ++users) {
    const DecodeLaneRoom room{LaneCaps(users)};
    for (int a = 1; a <= room.caps.rows[0]; ++a) {
      // One block of rows, inside the buffer, and lane B's first row does not depend on lane A.
      CHECK(room.First(0, a) >= 0 && room.First(0, a) + a == room.First(1, 1));
      for (int b = 1; b <= room.caps.rows[1]; ++b) CHECK(room.First(1, b) + b <= room.Rows());
    }
  }
}

struct Steps {
  std::string log;
  void Inject(int lane) { log += std::string("i") + "AB"[lane] + ' '; }
  void Front(int lane, int layer) { log += std::string("f") + "AB"[lane] + std::to_string(layer) + ' '; }
};

static void Order() {
  Steps steps;
  DecodeLaneOrder order(steps);
  order.Flush();  // before layer 0: nothing is open
  order.Layer(0);
  order.Flush();
  steps.log += "ple ";
  order.Layer(1);
  order.Layer(2);
  order.Flush();
  order.Flush();
  CHECK(steps.log == "fA0 fB0 iA iB ple fA1 fB1 iA fA2 iB fB2 iA iB ");
}

int main() {
  State();
  NoLanes();
  Deals();
  Room();
  Order();
  std::printf("decode lanes: ok, %d deals\n", deals);
}
