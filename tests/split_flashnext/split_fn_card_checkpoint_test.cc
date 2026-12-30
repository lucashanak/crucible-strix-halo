// The prompt checkpoint on the card (CRUCIBLE_SPLIT ckpt=1): the host store gets the same bytes as without it, only after
// the first token, in every order of saves, loads, ends and failures. No HIP.
#include "../batch_mock_engine.h"
#include "../mock_qsa_kv_slab.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <unistd.h>

using namespace crucible;

namespace {

constexpr uint64_t kPage = 1024, kState = 4096;


QsaKvPoolOptions Pool(int slots) {
  QsaKvPoolOptions opts;
  opts.max_slots = slots;
  opts.pages_per_segment = 256;
  opts.min_segments = 1;
  opts.max_segments = 4;
  opts.page_payload_bytes = opts.page_budget_bytes = kPage;
  opts.recurrent_checkpoint_bytes = kState;
  opts.cache_budget_bytes = 4 * kState;  // the least: 4 checkpoints
  return opts;
}

std::vector<int32_t> Text(int salt, size_t length) {
  std::vector<int32_t> ids(length);
  for (size_t i = 0; i < length; ++i) ids[i] = int32_t((i * 7 + size_t(salt) * 5 + i / 11) % 16);
  return ids;
}

struct Rig {
  MockQsaKvSlab slab;
  QsaUnifiedKvController pool;
  explicit Rig(const QsaKvPoolOptions& opts, bool card = true) : slab(kPage, kState, opts.max_slots), pool(slab, opts) {
    pool.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    slab.card_room = card;
  }
  size_t Open(uint64_t id, int slot, const std::vector<int32_t>& ids) {
    const auto opened = pool.OpenRequest(id, slot, id, kLocalTenant, ids, {}, "auto");
    CHECK(opened.ok);
    return opened.matched_tokens;
  }
  void Save(int slot, size_t rows, uint8_t state, bool prompt = true) {
    pool.CanonicalizeCompleted(slot, rows);
    slab.StampGdn(slot, state);
    pool.SaveRecurrentCheckpointAt(slot, rows, prompt);
  }
  // Loads what the open matched, and checks that these are the bytes of `state`.
  void Load(int slot, uint8_t state) {
    slab.StampGdn(slot, 99);
    pool.RestoreSlotRecurrentCheckpoint(slot);
    const auto loaded = slab.ReadGdn(slot);
    slab.StampGdn(slot, state);
    CHECK(loaded == slab.ReadGdn(slot));
  }
  void Close(int slot, size_t rows) { pool.ReleaseSlot(slot, rows, /*keep_in_cache=*/true); }
};

void Lifecycle() {
  const auto a = Text(1, 200), b = Text(2, 200);
  Rig rig(Pool(3));
  rig.Open(1, 0, a);
  rig.Save(0, 192, 1);
  CHECK(rig.pool.CardOnlyCheckpoint() == 1 && rig.slab.card_downloads == 0 && rig.slab.save_gdn_calls == 0);
  // A second request of the same text before the download.
  CHECK(rig.Open(2, 1, a) == 192);
  rig.Load(1, 1);
  CHECK(rig.slab.card_restores == 1 && rig.slab.restore_gdn_calls == 0);
  // Another prompt takes the card: the first one goes to the host before.
  rig.Open(3, 2, b);
  rig.Save(2, 192, 2);
  CHECK(rig.pool.CardOnlyCheckpoint() == 3 && rig.slab.card_downloads == 1);
  rig.Close(1, 192);
  CHECK(rig.Open(4, 1, a) == 192);
  rig.Load(1, 1);
  CHECK(rig.slab.restore_gdn_calls == 1);
  // The owner ends without a token. Its checkpoint stays, and the download comes later.
  rig.Close(2, 192);
  CHECK(rig.pool.CardOnlyCheckpoint() == 3);
  rig.pool.FinishCardCheckpoint();
  rig.pool.FinishCardCheckpoint();
  CHECK(!rig.pool.CardOnlyCheckpoint() && rig.slab.card_downloads == 2);
  CHECK(rig.Open(5, 2, b) == 192);
  rig.Load(2, 2);
  CHECK(rig.slab.card_restores == 2 && rig.pool.CheckpointOrderSoundForTest());
}

// The same block again: on the card it replaces the state, from a decode pass the host's bytes are the newer ones.
void SameBlock() {
  const auto a = Text(1, 200);
  for (const bool downloaded : {false, true}) {
    for (const bool prompt : {false, true}) {
      Rig rig(Pool(2));
      rig.Open(1, 0, a);
      rig.Save(0, 192, 1);
      if (downloaded) rig.pool.FinishCardCheckpoint();
      rig.Save(0, 192, 7, prompt);
      CHECK(rig.pool.CardOnlyCheckpoint().has_value() == prompt && rig.pool.CheckpointStoreSizeForTest() == 1);
      CHECK(rig.Open(2, 1, a) == 192);
      rig.Load(1, 7);
      CHECK(rig.slab.card_restores == int(prompt));
      rig.pool.FinishCardCheckpoint();
      rig.Load(1, 7);
    }
  }
}

// A state that only the host can hold (rows to fold, BF16) takes the old path. So does every save without room.
void HostPath() {
  const auto a = Text(1, 200), b = Text(2, 200);
  Rig rig(Pool(2));
  rig.Open(1, 0, a);
  rig.Save(0, 192, 1);
  rig.slab.refuse_card_save = true;
  rig.Open(2, 1, b);
  rig.Save(1, 192, 2);
  CHECK(!rig.pool.CardOnlyCheckpoint() && rig.slab.card_downloads == 1 && rig.slab.save_gdn_calls == 1);
  rig.Close(0, 192);
  CHECK(rig.Open(3, 0, a) == 192);
  rig.Load(0, 1);  // still the card's own checkpoint
  CHECK(rig.slab.card_restores == 1);

  Rig off(Pool(1), /*card=*/false);
  off.Open(1, 0, a);
  off.Save(0, 192, 1);
  CHECK(!off.pool.CardOnlyCheckpoint() && off.slab.save_gdn_calls == 1 && off.slab.card_gdn.empty());
}

void FailedDownload() {
  const auto a = Text(1, 200);
  Rig rig(Pool(2));
  rig.Open(1, 0, a);
  rig.Save(0, 192, 1);
  rig.slab.fail_card_download = true;
  bool failed = false;
  try { rig.pool.FinishCardCheckpoint(); } catch (const std::runtime_error&) { failed = true; }
  CHECK(failed && !rig.pool.CardOnlyCheckpoint() && rig.pool.CheckpointStoreSizeForTest() == 0);
  CHECK(rig.pool.CheckpointOrderSoundForTest() && rig.Open(2, 1, a) == 0);  // neither half a copy nor the card's
}

// The full store evicts, also the checkpoint that the card holds. The bytes that stay are right.
void Eviction() {
  Rig rig(Pool(1));
  const auto ids = Text(3, 8 * 64 + 1);
  rig.Open(1, 0, ids);
  for (size_t block = 1; block <= 8; ++block) {
    rig.Save(0, block * 64, uint8_t(block));
    CHECK(rig.pool.CheckpointStoreSizeForTest() == std::min<size_t>(block, 4) && rig.pool.CheckpointOrderSoundForTest());
  }
  CHECK(rig.slab.card_downloads == 7);
  rig.Close(0, 8 * 64);
  CHECK(rig.Open(2, 0, ids) == 8 * 64);
  rig.Load(0, 8);
}

// The store drops the checkpoint that the card holds too. Its block keeps the id, so the next state of that block has it
// again: the old copy on the card must not serve it.
void EvictedFromBoth() {
  Rig rig(Pool(1));
  const auto ids = Text(1, 65);
  rig.Open(1, 0, ids);
  rig.Save(0, 64, 1);
  rig.Close(0, 64);
  rig.pool.FinishCardCheckpoint();
  for (int salt = 2; salt < 7; ++salt) {  // longer texts: more tokens to lose
    rig.Open(uint64_t(salt), 0, Text(salt, 400));
    rig.Save(0, 384, uint8_t(salt), /*prompt=*/false);
    rig.Close(0, 384);
  }
  CHECK(rig.Open(20, 0, ids) == 0);
  rig.Save(0, 64, 9, /*prompt=*/false);
  rig.Close(0, 64);
  CHECK(rig.Open(21, 0, ids) == 64);
  rig.Load(0, 9);
  CHECK(rig.slab.card_restores == 0);
}

// The disk writer reads the host's bytes, so it waits for them. The split refuses the disk; the pool must not depend on it.
void Disk() {
  const auto dir = std::filesystem::temp_directory_path() / ("split-card-ckpt-" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  {
    auto opts = Pool(2);
    opts.state_dir = dir.string();
    opts.state_disk_gib = opts.state_disk_write_gib_per_day = 1;
    opts.runtime_identity_key = "split-card-checkpoint";
    Rig rig(opts);
    rig.Open(1, 0, Text(1, 200));
    rig.Save(0, 192, 1);
    rig.pool.EnqueueProvenWriteThroughs();
    CHECK(!rig.pool.CardOnlyCheckpoint() && rig.slab.card_downloads == 1);
    rig.Open(2, 1, Text(2, 200));
    rig.Save(1, 192, 2);
  }  // stops with a checkpoint that only the card holds
  std::filesystem::remove_all(dir);
}

// BatchSession: the download comes after the first token was handed out, never between the main part and the tail.
struct PagedEngine : MockEngine {
  void RestorePagedPrefixState(int slot, std::span<const int> prefix) { histories[slot].assign(prefix.begin(), prefix.end()); }
  void SetPhaseRouting(int, bool) {}
};

struct Served {
  Rig rig;
  PagedEngine engine;
  BatchSession<PagedEngine> session;
  explicit Served(bool card) : rig(Pool(2), card), session(Shape(engine), 2) { session.SetUnifiedKvPool(&rig.pool); }
  static PagedEngine& Shape(PagedEngine& e) {
    e.context = 8192;
    e.prefill_rows = 4096;
    e.launch_rows = 4096;
    return e;
  }
};

ServeRequest Prompt(int salt, size_t length, int tokens = 4) {
  ServeRequest r = Request(1, tokens);
  const auto text = Text(salt, length);
  r.ids.assign(text.begin(), text.end());
  return r;
}

void Session() {
  std::vector<int> tokens[2];
  for (const bool card : {false, true}) {
    Served s(card);
    const auto& slab = s.rig.slab;
    const auto end = [&] { CHECK(!s.session.TrySettlePrompt()); };  // the serve loop, after each command
    s.session.Open(1, Prompt(1, 1000), true);
    end();
    CHECK(s.session.Prefill(1).empty());  // the main part, 960 rows
    end();
    CHECK(slab.card_downloads == 0 && s.rig.pool.CardOnlyCheckpoint().has_value() == card);
    const auto first = s.session.Prefill(1);
    CHECK(first.size() == 1 && first[0].token && slab.card_downloads == 0);
    tokens[card].push_back(*first[0].token);
    end();
    CHECK(slab.card_downloads == int(card) && !s.rig.pool.CardOnlyCheckpoint());
    for (const auto& event : s.session.Step({1})) if (event.token) tokens[card].push_back(*event.token);

    // A prompt that ends between its two launches, while another one decodes.
    s.session.Open(2, Prompt(2, 1000), true);
    CHECK(s.session.Prefill(2).empty());
    end();
    s.session.Step({1});
    CHECK(slab.card_downloads == int(card));
    s.session.Close(2);
    end();
    CHECK(slab.card_downloads == 2 * int(card) && !s.rig.pool.CardOnlyCheckpoint());

    // The follow-up turn loads from the card. One token only: the request ends with it.
    const auto opened = s.session.Open(3, Prompt(2, 1100, 1), true);
    CHECK(opened.at(0).cached_tokens == 960 && slab.card_restores == int(card) && slab.restore_gdn_calls == int(!card));
    while (s.session.Prefill(3).empty()) end();
    end();
    CHECK(!s.rig.pool.CardOnlyCheckpoint());
    CHECK(slab.save_gdn_calls + slab.card_downloads >= 3);
  }
  CHECK(tokens[0] == tokens[1] && tokens[0].size() >= 2);

  Served bad(true);
  bad.session.Open(1, Prompt(1, 1000), true);
  while (bad.session.Prefill(1).empty()) {}
  bad.rig.slab.fail_card_download = true;
  CHECK(bad.session.TrySettlePrompt().has_value() && bad.session.Poisoned());
  CHECK(bad.rig.pool.CheckpointStoreSizeForTest() == 0 && !bad.session.TrySettlePrompt());
}

}  // namespace

int main() {
  Lifecycle();
  SameBlock();
  HostPath();
  FailedDownload();
  Eviction();
  EvictedFromBoth();
  Disk();
  Session();
  std::puts("PASS");
}
