// SPDX-License-Identifier: Apache-2.0
// Which prompt states a paged NemoSession saves, and when. Included by test_session.cc, after HotPathPagedMock and RunTurn.
#pragma once

struct SaveMock : HotPathPagedMock {
  struct Kept {
    uint32_t state = 0;
    int end = -1;
    std::vector<int> tail;
  };
  std::array<std::vector<int>, kMaxSlots> rows;  // what the prompts wrote into the K/V rows of a slot
  std::vector<int> restored;                     // the K/V rows of the last restore
  Kept saved;                                    // the buffer that a pass and every decode pass overwrite
  bool saved_valid = false, fail = false;
  int mid_row = 0, lives = 0, mids = 0, spans = 0, host_restores = 0;

  int Downloads() const { return lives + mids; }
  bool SupportsMidPassCheckpoint() const override { return true; }
  void SetMidPassCheckpointRow(int row) override { mid_row = row; }
  void Prefill(std::span<const int> ids, int pos, int logits, bool mtp) override {
    ++spans;
    auto& b = banks[selected];
    assert(b.end == pos);
    saved_valid = false;
    if (mid_row > 0 && mid_row < int(ids.size())) {
      b.Prefill(ids.first(size_t(mid_row)), pos, 0, mtp);
      saved = {b.state, b.end, {}};
      saved_valid = true;
      b.Prefill(ids.subspan(size_t(mid_row)), pos + mid_row, logits, mtp);
    } else {
      b.Prefill(ids, pos, logits, mtp);
    }
    rows[selected].resize(size_t(pos));
    rows[selected].insert(rows[selected].end(), ids.begin(), ids.end());
  }
  void DecodeBatch(std::span<const DecodeRow> decode, const AcceptRows& accept) override {
    saved = {0xdead, -7, {}};
    HotPathPagedMock::DecodeBatch(decode, accept);
  }
  void ExtractCardState(int place, uint8_t* state, uint8_t* tail, size_t bytes) override {
    HotPathPagedMock::ExtractCardState(place, state, tail, bytes);
    Fetching();
  }
  static void Put(uint8_t* dst, const Kept& k) {
    std::memcpy(dst, &k.state, 4);
    std::memcpy(dst + 4, &k.end, 4);
  }
  void Fetching() {
    if (fail) throw Failure(CRUCIBLE_E_DEVICE, "lost device");
  }
  void ExtractGdpCheckpoint(int slot, uint8_t* dst) override {
    ++lives;
    Put(dst, {banks[slot].state, banks[slot].end, {}});
    Fetching();  // after some bytes have changed
  }
  void ExtractMidPassCheckpoint(int slot, uint8_t* dst) override {
    assert(slot == selected && std::exchange(saved_valid, false));
    ++mids;
    Put(dst, saved);
    Fetching();
  }
  void RestoreGdpCheckpoint(int slot, const uint8_t* src) override {
    ++host_restores;
    HotPathPagedMock::RestoreGdpCheckpoint(slot, src);
  }
  std::vector<int> TailRows(int slot, int page, int rem) const {
    std::vector<int> tail(size_t(rem), -1);  // -1: a row that decode wrote
    for (int i = 0; i < rem; ++i)
      if (const size_t at = size_t(page * 64 + i); at < rows[slot].size()) tail[size_t(i)] = rows[slot][at];
    return tail;
  }
  void TransferPartialTail(int slot, int page, int rem, uint8_t* host, bool restore, bool) override {
    if (restore) {
      restored.resize(size_t(rem));
      std::memcpy(restored.data(), host, size_t(rem) * 4);
      KeepRows(slot, page);
    } else {
      const auto tail = TailRows(slot, page, rem);
      std::memcpy(host, tail.data(), tail.size() * 4);
    }
  }
  void KeepRows(int slot, int page) {
    rows[slot].assign(size_t(page) * 64, -2);
    rows[slot].insert(rows[slot].end(), restored.begin(), restored.end());
  }
};

// A turn with thinking off: `rows` tokens of text and the thinking pair, which the history leaves out.
static OpenRequest PairTurn(int text, int salt = 0) {
  OpenRequest r;
  for (int i = 0; i < text; ++i) r.ids.push_back(100 + salt + i % 97);
  r.ids.push_back(kThinkStart);
  r.ids.push_back(kThinkEnd);
  r.cache_prefix_tokens = text;
  r.max_tokens = 6;
  r.default_stop = false;
  return r;
}
// The same tokens without any cache.
static std::vector<int> ColdTurn(const OpenRequest& r) {
  SaveMock model;
  NemoSession session(model, 2048, true, 0, false, 1, {}, {.kv_pool_pages = 64});
  return RunTurn(session, 1, r);
}
static bool TailIs(const std::vector<int>& got, const OpenRequest& r, int end) {
  return std::equal(got.begin(), got.end(), r.ids.begin() + end / 64 * 64, r.ids.begin() + end);
}

// The states that a thinking pair makes redundant are not saved, and every later prompt still finds one.
static void CheckRedundantSaves() {
  const int places = std::exchange(test_card_places, 0);
  namespace fs = std::filesystem;
  const NemoPagedOptions opts{.kv_pool_pages = 64};
  const auto first = PairTurn(300), next = PairTurn(420);
  {
    SaveMock model;
    NemoSession session(model, 2048, true, 512, true, 1, {}, opts);
    int cached = -1;
    session.Open(1, first);
    session.PrefillBatch({1});
    assert(model.spans == 2 && model.mids == 0 && model.lives == 1);  // Only the state before the pair.
    session.Close(1);
    assert(model.lives == 2);  // the end of the turn
    assert(RunTurn(session, 2, next, &cached) == ColdTurn(next) && cached == 300 && TailIs(model.restored, first, 300));
    // The same prompt again reads the pair.
    assert(RunTurn(session, 3, next, &cached) == ColdTurn(next) && cached == 420);
    model.lives = model.mids = 0;
    auto plain = next;  // Without a branch point both states stay: the one at the end can be superseded.
    plain.ids.resize(420);
    plain.ids[330] = 7;
    plain.cache_prefix_tokens = 0;
    session.Open(4, plain);
    session.PrefillBatch({4});
    assert(model.mids == 1 && model.lives == 1);
    session.Close(4);
  }
  {
    // The text ends at a page: its state is a grid checkpoint.
    SaveMock model;
    NemoSession session(model, 2048, true, 512, true, 1, {}, opts);
    const auto page = PairTurn(320);
    int cached = -1;
    session.Open(1, page);
    session.PrefillBatch({1});
    assert(model.Downloads() == 1 && session.GdpCheckpointCountForTest() == 1);
    session.Close(1);
    // No reply was written, so the release kept the whole prompt. After a reply only the state before the pair is left.
    assert(RunTurn(session, 2, page, &cached) == ColdTurn(page) && cached == 322);
    const auto other = PairTurn(320, 1000);
    assert(RunTurn(session, 3, other) == ColdTurn(other));
    assert(RunTurn(session, 4, other, &cached) == ColdTurn(other) && cached == 320);
  }
  {
    // The store cannot hold the state before the pair (no resume, no room): the grid state is kept as before.
    SaveMock model;
    NemoSession session(model, 2048, true, 1, false, 1, {}, opts);
    session.Open(1, first);
    session.PrefillBatch({1});
    assert(model.mids == 1);
    session.Close(1);
  }
  {
    // A longer tail than the pair keeps the state at the end of the prompt.
    SaveMock model;
    NemoSession session(model, 2048, true, 512, true, 1, {}, opts);
    auto tail = first;
    tail.ids.push_back(50);
    session.Open(1, tail);
    session.PrefillBatch({1});
    assert(model.lives == 2);
    session.Close(1);
  }
  {
    // Pages on disk need grid states: nothing is dropped.
    const auto dir = fs::temp_directory_path() / ("nemo-saves-" + std::to_string(getpid()));
    fs::remove_all(dir);
    auto spill = opts;
    spill.state_dir = dir.string();
    spill.state_disk_gib = 1;
    spill.state_disk_write_gib_per_day = 10;
    {
      SaveMock model;
      NemoSession session(model, 2048, true, 512, true, 1, {}, spill);
      session.SetNvmeTempOverrideForTest(40);
      session.Open(1, first);
      session.PrefillBatch({1});
      assert(model.mids == 1 && model.lives == 2);
      session.Close(1);
    }
    fs::remove_all(dir);
  }
  test_card_places = places;
  std::puts("NemoChonk redundant saves test passed");
}

// A prompt whose tokens a test can tell apart: turn `n` of a conversation keeps the text of the turn before it.
static OpenRequest ChatTurn(int salt, int text) { return PairTurn(text, salt); }
static int CardTurn(NemoSession& session, SaveMock& model, uint64_t id, const OpenRequest& r) {
  int cached = -1;
  model.restored.clear();
  assert(RunTurn(session, id, r, &cached) == ColdTurn(r));
  if (cached % 64) assert(TailIs(model.restored, r, cached));
  return cached;
}

static void CheckCardPlaces() {
  CardStates none(0), two(2);
  assert(!none.Any() && none.Oldest() == -1 && none.Find(1) == -1 && two.Any());
  two.Claim(0);
  assert(two.Oldest() == 1);
  two.Claim(1);
  assert(two.Oldest() == -1 && two.Find(0) == -1);  // No download, no ID.
  two.Keep(0, 7);
  two.Keep(1, 8);
  assert(two.Find(7) == 0 && two.Oldest() == 1);
  two.Keep(1, 7);  // A newer copy of the same checkpoint.
  assert(two.Find(7) == 1 && two.Oldest() == 0 && two.Find(8) == -1);
  two.Claim(1);  // The new state is not the old checkpoint.
  assert(two.Find(7) == -1);
  two.Keep(1, 9);
  two.Forget(9);
  assert(two.Find(9) == -1);
}

// With places on the card no state goes to the host before the first token, and none is lost or published by halves.
static void CheckCardSaves() {
  CheckCardPlaces();
  const int places = std::exchange(test_card_places, 2);
  const NemoPagedOptions opts{.kv_pool_pages = 256};
  const auto chat = [](int text) { return ChatTurn(0, text); };
  {
    SaveMock model;
    NemoSession session(model, 2048, true, 1024, true, 3, {}, opts);
    session.Open(1, chat(300));
    session.PrefillBatch({1});
    assert(model.card_saves == 1 && model.card_loads == 0);
    session.Step({1});  // The first token has left; this pass overwrites the buffers of the prompt.
    assert(model.card_loads == 0);
    session.Step({1});
    assert(model.card_loads == 1);
    session.Close(1);
    assert(model.card_loads == 2);
    assert(CardTurn(session, model, 2, chat(420)) == 300 && model.card_restores == 1);
    // Two other conversations push the first one off the card. The host store still has it.
    CardTurn(session, model, 3, ChatTurn(500, 200));
    CardTurn(session, model, 4, ChatTurn(900, 200));
    model.card_restores = 0;
    assert(CardTurn(session, model, 5, chat(500)) == 420 && model.card_restores == 0);
    // Thinking on: the state at the page border and the one at the end both wait.
    auto think = chat(600);
    think.ids.resize(600);
    think.cache_prefix_tokens = 0;
    model.card_loads = 0;
    session.Open(6, think);
    session.PrefillBatch({6});
    assert(model.mids == 1 && model.card_loads == 0);
    // A second request before the download: it finds the state.
    auto longer = think;
    longer.ids.push_back(9);
    int cached = -1;
    assert(RunTurn(session, 7, longer, &cached) == ColdTurn(longer) && cached == 600 && TailIs(model.restored, think, 600));
    session.Close(6);
  }
  {
    // A client that leaves: before the first decode pass, and in the middle of a prompt behind a branch point.
    SaveMock model;
    NemoSession session(model, 4096, true, 1024, true, 2, {}, opts);
    session.Open(1, chat(300));
    session.PrefillBatch({1});
    session.Close(1);
    assert(CardTurn(session, model, 2, chat(350)) == 300);
    auto huge = ChatTurn(500, 3000);
    huge.shared_prefix_tokens = 100;
    session.Open(3, huge);
    session.PrefillBatch({3});
    assert(model.card_loads < model.card_saves);
    session.Close(3);
    auto branch = ChatTurn(500, 3000);
    branch.ids.resize(101);
    branch.cache_prefix_tokens = 0;
    assert(CardTurn(session, model, 4, branch) == 100);
  }
  {
    // Without resume the release saves nothing itself, but it stores what waits.
    SaveMock model;
    NemoSession session(model, 2048, true, 1024, false, 1, {}, opts);
    session.Open(1, chat(300));
    session.PrefillBatch({1});
    assert(model.card_loads == 0);
    session.Close(1);
    assert(model.card_loads == 1 && CardTurn(session, model, 2, chat(350)) == 300);
  }
  {
    // A fork before the download, and the donor goes on.
    SaveMock model;
    NemoSession session(model, 2048, true, 1024, true, 3, {}, opts);
    const auto r = chat(300);
    session.Open(1, r);
    session.PrefillBatch({1});
    session.OpenFork(2, r, 1);
    assert(model.card_loads == 1);
    session.Close(2);
    session.Close(1);
    assert(CardTurn(session, model, 3, r) >= 300);
  }
  {
    // No room in the store: the state leaves the card without a trace.
    SaveMock model;
    NemoSession session(model, 2048, true, 1, false, 1, {}, opts);
    CardTurn(session, model, 1, chat(300));
    CardTurn(session, model, 2, chat(300));
    assert(session.OffGridCheckpointCountForTest() == 0);
  }
  {
    // The next request triggers the download that fails, outside a pass: the session ends, and nothing was stored.
    SaveMock model;
    NemoSession session(model, 2048, true, 1024, true, 2, {}, opts);
    session.Open(1, chat(300));
    session.PrefillBatch({1});
    model.fail = true;
    bool threw = false;
    try { session.Open(2, chat(350)); } catch (const std::exception&) { threw = true; }
    assert(threw && session.Poisoned() && session.CheckpointsForTest().OffGrid().empty());
  }
  // A download that fails, of a new state and of one that replaces a stored one.
  for (const bool refresh : {false, true}) {
    SaveMock model;
    NemoSession session(model, 2048, true, 1024, true, 2, {}, opts);
    if (refresh) {
      session.Open(1, chat(300));
      session.PrefillBatch({1});
      session.Step({1});
      session.Step({1});
      session.Close(1);
    }
    const size_t before = session.OffGridCheckpointCountForTest();
    auto r = chat(300);
    if (refresh) r.cache_control = "refresh";
    session.Open(2, r);
    session.PrefillBatch({2});
    session.Step({2});
    model.fail = true;
    bool threw = false;
    try { session.Step({2}); } catch (const std::exception&) { threw = true; }
    assert(threw && session.Poisoned());
    assert(session.CheckpointsForTest().OffGrid().size() == before - size_t(refresh));
  }
  {
    // Random conversations with new turns, repeats, edits and clients that leave, in a small store and a small pool. Every
    // reply must equal that of a cold prompt.
    std::mt19937 random(12);
    SaveMock model;
    NemoSession session(model, 2048, true, 160, true, 3, {}, {.kv_pool_pages = 48});
    std::array<int, 5> text{};
    std::map<int, std::vector<int>> cold;
    int hits = 0;
    for (uint64_t id = 1; id < 400; id += 3) {
      const int who = int(random() % text.size());
      if (random() % 4) text[size_t(who)] += 1 + int(random() % 90);
      if (text[size_t(who)] > 500 || text[size_t(who)] < 2) text[size_t(who)] = 2 + int(random() % 90);
      const auto r = ChatTurn(who * 1000, text[size_t(who)]);
      const int other = (who + 1) % int(text.size());
      const bool beside = random() % 2 && text[size_t(other)] > 1;
      if (beside) {
        session.Open(id + 1, ChatTurn(other * 1000, text[size_t(other)]));
        session.PrefillBatch({id + 1});
        if (random() % 2) session.Step({id + 1});
      }
      int cached = 0;
      auto& want = cold[who * 1000 + text[size_t(who)]];
      if (want.empty()) want = ColdTurn(r);
      model.restored.clear();
      assert(RunTurn(session, id, r, &cached) == want);
      if (cached % 64) assert(TailIs(model.restored, r, cached));
      hits += cached > 0;
      if (beside) session.Close(id + 1);
    }
    assert(hits > 50 && model.card_restores > 20 && model.host_restores > model.card_restores);
  }
  test_card_places = places;
  std::puts("NemoChonk card states test passed");
}
