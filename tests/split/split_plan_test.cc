// CPU test of engine/split/plan.h: the switch grammar, serials, the order check and the memory budget.
#include "../../engine/split/plan.h"

#include <cstdio>
#include <cstdlib>

using namespace crucible::split;

#define CHECK(x) \
  do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

template <class E, class F>
std::string Throws(F&& f) {
  try {
    f();
  } catch (const E& e) {
    return e.what();
  }
  std::fprintf(stderr, "no exception\n");
  std::exit(1);
}

static void Grammar() {
  for (const char* off : {(const char*)nullptr, "", "0"}) CHECK(ParseOptions(off).mode == Mode::kOff);
  const Options plain = ParseOptions("1");
  CHECK(plain.mode == Mode::kTwoGpu && !plain.serial && plain.card_layers == 0 && plain.chunks == 0 && plain.timeout_ms == 10000);
  CHECK(plain.trace.empty());
  const Options all = ParseOptions("loopback,serial,local=4,chunks=3,timeout=250,trace=/tmp/a,b=1,serial");
  CHECK(all.mode == Mode::kLoopback && all.serial && all.card_layers == 4 && all.chunks == 3 && all.timeout_ms == 250);
  CHECK(all.trace == "/tmp/a,b=1,serial");
  CHECK(plain.order == 0 && plain.draft.empty());
  const Options decode = ParseOptions("1,order=2,draft=53333221:3:1.2,trace=/tmp/a");
  CHECK(decode.order == 2 && decode.draft == "53333221:3:1.2" && decode.trace == "/tmp/a");
  const Options hot = ParseOptions("1,order=2,hot=/lists/hot4.txt,hotrows=8,trace=/tmp/a");
  CHECK(hot.hot == "/lists/hot4.txt" && hot.hot_rows == 8 && plain.hot.empty() && plain.hot_rows == 0);
  CHECK(ParseOptions("1,hot=a").hot_rows == 0);  // the model's default
  for (const char* bad : {"1,hot", "1,hot=", "1,hotrows=4", "1,hot=a,hotrows=1", "1,hot=a,hotrows=17", "1,hot=a,hot=b"})
    CHECK(!Throws<std::invalid_argument>([&] { ParseOptions(bad); }).empty());
  for (const int order : {0, 1, 2, 3, 4}) CHECK(ParseOptions(("1,order=" + std::to_string(order)).c_str()).order == order);
  CHECK(!plain.own_queues && ParseOptions("loopback,queues=own,trace=/tmp/a").own_queues);
  CHECK(!plain.own_copies && ParseOptions("1,queues=own,copies=own,wide=1").own_copies);
  for (const char* bad : {"1,copies", "1,copies=1", "1,copies=own,copies=own", "0,copies=own"})
    CHECK(Throws<std::invalid_argument>([&] { ParseOptions(bad); }).find(",copies=own") != std::string::npos);
  for (const char* bad : {"1,queues", "1,queues=", "1,queues=2", "1,queues=own,queues=own", "0,queues=own"})
    CHECK(Throws<std::invalid_argument>([&] { ParseOptions(bad); }).find(",queues=own") != std::string::npos);
  CHECK(!plain.wide && ParseOptions("1,wide=1,draft=x").wide && !ParseOptions("1,wide=0").wide);
  for (const char* bad : {"1,wide", "1,wide=", "1,wide=2", "1,wide=own", "1,wide=1,wide=1"})
    CHECK(Throws<std::invalid_argument>([&] { ParseOptions(bad); }).find(",wide=N") != std::string::npos);
  CHECK(plain.nlanes == 1 && ParseOptions("1,nlanes=1,chunks=2").nlanes == 1 && ParseOptions("1,chunks=1,nlanes=2").nlanes == 2);
  CHECK(ParseOptions("1,nlanes=2,copies=own,trace=/tmp/a").nlanes == 2);
  CHECK(plain.card_states && !ParseOptions("1,cardstates=0,nlanes=2").card_states && ParseOptions("1,cardstates=1").card_states);
  for (const char* bad : {"1,cardstates", "1,cardstates=2", "1,cardstates=0,cardstates=0"})
    CHECK(Throws<std::invalid_argument>([&] { ParseOptions(bad); }).find(",cardstates=N (0..1)") != std::string::npos);
  for (const char* bad : {"1,nlanes", "1,nlanes=", "1,nlanes=0", "1,nlanes=3", "1,nlanes=2,nlanes=2", "1,nlanes=2,chunks=2",
                          "1,chunks=3,nlanes=2"})
    CHECK(Throws<std::invalid_argument>([&] { ParseOptions(bad); }).find(",nlanes=N (1..2)") != std::string::npos);
  CHECK(plain.dlanes == 1 && plain.dlane_users == 6 && ParseOptions("1,dlanes=1").dlanes == 1);
  CHECK(ParseOptions("1,dlanes=2,trace=/tmp/a").dlanes == 2 && ParseOptions("1,dlanes=2").dlane_users == 6);
  CHECK(ParseOptions("1,dlaneusers=1,dlanes=2").dlane_users == 1 && ParseOptions("loopback,dlanes=2,dlaneusers=8").dlane_users == 8);
  CHECK(ParseOptions("1,dlanes=2,dlanetest=/a/b,trace=/c").dlane_test == "/a/b" && plain.dlane_test.empty());
  for (const char* bad : {"1,dlanes", "1,dlanes=", "1,dlanes=0", "1,dlanes=3", "1,dlanes=2,dlanes=2", "1,dlanes=2,dlaneusers=0",
                          "1,dlanes=2,dlaneusers=9", "1,dlanes=2,dlaneusers", "1,dlaneusers=4", "1,dlanes=1,dlaneusers=4", "1,dlanetest=/a", "1,dlanes=2,dlanetest", "1,dlanes=2,dlanetest="})
    CHECK(Throws<std::invalid_argument>([&] { ParseOptions(bad); }).find(",dlanes=N (1..2) ,dlaneusers=N (1..8) ,dlanetest=FILE") != std::string::npos);
  for (const char* bad : {"1,order=5", "1,order=-1", "1,order=", "1,draft=", "1,draft", "1,draft=1,draft=2"})
    CHECK(!Throws<std::invalid_argument>([&] { ParseOptions(bad); }).empty());
  CHECK(!plain.wake && ParseOptions("1,wake=1").wake && !ParseOptions("1,dlanes=2,wake=0").wake);
  for (const char* bad : {"1,wake", "1,wake=", "1,wake=2", "1,wake=1,wake=1"})
    CHECK(Throws<std::invalid_argument>([&] { ParseOptions(bad); }).find(",wake=N (0..1)") != std::string::npos);
  CHECK(!plain.card_checkpoint && ParseOptions("1,ckpt=1,trace=/a").card_checkpoint && !ParseOptions("1,ckpt=0").card_checkpoint);
  for (const char* bad : {"1,ckpt", "1,ckpt=", "1,ckpt=2", "1,ckpt=1,ckpt=1"})
    CHECK(Throws<std::invalid_argument>([&] { ParseOptions(bad); }).find(",ckpt=N (0..1)") != std::string::npos);
  CHECK(!plain.join_tail && ParseOptions("1,join=1,ckpt=1").join_tail && !ParseOptions("1,ckpt=1,join=0").join_tail);
  CHECK(!ParseOptions("1,join=0").join_tail);
  for (const char* bad : {"1,join", "1,ckpt=1,join=2", "1,join=1", "1,join=1,ckpt=0", "1,ckpt=1,join=1,join=1"})
    CHECK(Throws<std::invalid_argument>([&] { ParseOptions(bad); }).find(",join=N (0..1)") != std::string::npos);
  CHECK(plain.sched == 0 && decode.sched == 0);
  for (int n = 0; n <= 3; ++n) CHECK(ParseOptions(("1,chunks=3,sched=" + std::to_string(n) + ",trace=/tmp/a").c_str()).sched == n);
  for (const char* bad : {"1,sched=4", "1,sched=-1", "1,sched=", "1,sched", "1,sched=1,sched=2"}) {
    const std::string why = Throws<std::invalid_argument>([&] { ParseOptions(bad); });
    CHECK(why.find(",sched=N (0..3)") != why.npos);
  }
  CHECK(ParseOptions("1,timeout=100").timeout_ms == 100 && ParseOptions("1,timeout=600000").timeout_ms == 600000);
  for (const char* bad : {"2", "on", "1,", "1,,serial", ",1", "0,serial", "1,serial=1", "1,serial,serial", "1,local", "1,local=",
                          "1,local=-1", "1,local=2x", "1,local= 2", "1,chunks=0", "1,chunks=5", "1,chunks=2,chunks=3",
                          "1,timeout=99", "1,timeout=600001", "1,timeout=99999999999999999999", "1,trace=", "1,trace",
                          "1,foo", "1,Serial", " 1", "loopback serial"}) {
    const std::string why = Throws<std::invalid_argument>([&] { ParseOptions(bad); });
    CHECK(why.find(std::string("'") + bad + "'") != why.npos && why.find("Accepted: ") != why.npos);
  }
}

static void Serials() {
  static_assert(Reached(5, 5) && Reached(6, 5) && !Reached(4, 5) && !Reached(0, 1));
  static_assert(Reached(0, 0xffffffffu) && Reached(3, 0xfffffffeu) && !Reached(0xffffffffu, 0) && !Reached(0xfffffffeu, 1));
}

static void Hop(Ledger& l, const Ledger::Ticket& t) {
  l.Sent(t, Way::kOut);
  l.Received(t, Way::kOut);
  l.Sent(t, Way::kBack);
  l.Received(t, Way::kBack);
  l.End(t);
}

static void Order() {
  Throws<std::invalid_argument>([] { Ledger l(0); });
  Throws<std::invalid_argument>([] { Ledger l(kMaxSlots + 1); });
  Ledger two(2);
  CHECK(two.Ahead().slot == 0 && two.Ahead().serial == 1 && two.Open() == 0);
  const auto a = two.Begin(), b = two.Begin();
  CHECK(two.Ahead().slot == 0 && two.Ahead().serial == 3);
  CHECK(a.slot == 0 && a.serial == 1 && b.slot == 1 && b.serial == 2 && two.Open() == 2);
  Throws<std::logic_error>([&] { two.Begin(); });
  two.Sent(b, Way::kOut);  // slots interleave
  Hop(two, a);
  CHECK(two.Open() == 1);
  const auto c = two.Begin();
  CHECK(c.slot == 0 && c.serial == 3);
  Throws<std::logic_error>([&] { two.Sent(a, Way::kOut); });  // an old hop on a reused slot
  Throws<std::logic_error>([&] { two.Begin(); });             // slot 1 is still open

  // Every call at every step: exactly one is allowed.
  const auto call = [](Ledger& l, const Ledger::Ticket& t, int i) {
    if (i == 0) l.Sent(t, Way::kOut);
    if (i == 1) l.Received(t, Way::kOut);
    if (i == 2) l.Sent(t, Way::kBack);
    if (i == 3) l.Received(t, Way::kBack);
    if (i == 4) l.End(t);
  };
  for (int step = 0; step < 5; ++step)
    for (int i = 0; i < 5; ++i) {
      Ledger l(1);
      const auto t = l.Begin();
      for (int k = 0; k < step; ++k) call(l, t, k);
      if (i == step) call(l, t, i);
      else Throws<std::logic_error>([&] { call(l, t, i); });
      CHECK(l.Open() == (step == 4 && i == 4 ? 0 : 1));
      if (i != step) {  // a refused call changes nothing
        for (int k = step; k < 5; ++k) call(l, t, k);
        CHECK(l.Open() == 0);
      }
    }
  // One way: no way back, and End right after the receive.
  Ledger hot(1, true);
  for (int i = 0; i < 3; ++i) {
    const Ledger::Ticket t = hot.Begin();
    Throws<std::logic_error>([&] { hot.Received(t, Way::kOut); });
    Throws<std::logic_error>([&] { hot.End(t); });
    hot.Sent(t, Way::kOut);
    Throws<std::logic_error>([&] { hot.End(t); });
    hot.Received(t, Way::kOut);
    Throws<std::logic_error>([&] { hot.Sent(t, Way::kBack); });
    Throws<std::logic_error>([&] { hot.Received(t, Way::kBack); });
    hot.End(t);
    CHECK(hot.Open() == 0);
  }
  Ledger one(1);
  Throws<std::logic_error>([&] { one.Sent({}, Way::kOut); });
  Throws<std::logic_error>([&] { one.Sent({3, 1}, Way::kOut); });
  for (std::uint32_t i = 1; i < 2000; ++i) {
    const auto t = one.Begin();
    CHECK(t.serial == i);
    Hop(one, t);
  }
}

static void Budget() {
  constexpr std::uint64_t kGiB = 1ull << 30;
  const std::vector<Need> needs = {{"weights", true, 9 * kGiB}, {"K/V", true, 6 * kGiB}, {"experts", false, 43 * kGiB}};
  CHECK(BudgetRefusal(needs, {17 * kGiB, 47 * kGiB, 2 * kGiB, 4 * kGiB}).empty());  // exact fit
  const std::string card = BudgetRefusal(needs, {17 * kGiB - kGiB / 2, 47 * kGiB, 2 * kGiB, 4 * kGiB});
  CHECK(card.find("weights") != card.npos && card.find("experts") != card.npos);
  const std::string missing = card.substr(card.find("missing"));
  CHECK(missing.find("0.50") != missing.npos && missing.find("0.00") != missing.npos);
  const std::string experts = BudgetRefusal(needs, {17 * kGiB, 40 * kGiB, 2 * kGiB, 4 * kGiB});
  CHECK(experts.substr(experts.find("missing")).find("7.00") != std::string::npos);
  CHECK(BudgetRefusal({}, {0, 0, 0, 0}).empty());
}

int main() {
  Grammar();
  Serials();
  Order();
  Budget();
  std::puts("split plan: ok");
}
