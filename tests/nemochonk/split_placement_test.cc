// CPU test of the two-device weight placement: which device holds which tensor, the expert groups and the memory plan.
#undef NDEBUG
#include "../../engine/model/nemochonk/weights.h"
#include "../../engine/model/nemochonk/kernels/formats.h"
#include <bit>
#include <cassert>
#include <cstdio>
#include <map>
#include <set>

using namespace crucible::nemochonk;

namespace {
template<class F> void Rejects(F f) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  assert(false && "accepted an invalid placement");
}

bool IsExpert(const std::string& key) { return key.find(".experts.") != std::string::npos; }

// The groups in the order of the forward pass, built without the function under test.
std::map<std::string, int> TrunkExperts() {
  std::map<std::string, int> keys;
  int group = 0;
  for (size_t i = 1; i < kPattern.size(); ++i) if (kPattern[i] == 'E') {
    for (int e = 0; e < kExperts; ++e)
      for (const char* part : {".w1.weight", ".w1.weight_scale", ".w2.weight", ".w2.weight_scale"})
        keys["layers." + std::to_string(i - 1) + ".experts." + std::to_string(e) + part] = group;
    ++group;
  }
  assert(group == kMoe);
  return keys;
}

void Names(const Layout& schema) {
  const auto expected = TrunkExperts();
  size_t found = 0;
  for (const auto& [key, t] : schema) {
    const auto it = expected.find(key);
    const auto group = SplitExpertGroup(key);
    assert(group.has_value() == (it != expected.end()));
    if (!group) continue;
    assert(*group == it->second && key.starts_with("layers." + std::to_string(SplitGroupLayer(*group)) + ".experts."));
    ++found;
  }
  assert(found == expected.size());
  for (const char* key : {"", "layers.", "layers.5", "layers.5.experts.", "layers.5.experts.1", "layers.5.experts.x.w1.weight",
                          "layers.5.experts.512.w1.weight", "layers.5.shared_experts.w1.weight", "layers.0.experts.0.w1.weight",
                          "layers.71.experts.0.w1.weight", "layers.99999999999.experts.0.w1.weight",
                          "mtp_layers.0.experts.0.w1.weight", "layers.5.routed_expert_norm.weight"})
    assert(!SplitExpertGroup(key));
}

void Placement(const Layout& schema) {
  const ExpertPlacement integrated, two(true, 0, 0);
  std::vector<int> all(kMoe);
  for (int g = 0; g < kMoe; ++g) all[g] = g;
  assert(!integrated.Split() && !integrated.Reduced() && integrated.CardRows() == all && two.CardRows().empty());
  // A start with images reads other payloads but lists the same tensors, so it takes the load receipt of a text start.
  const Layout with_tower = Schema(true);
  assert(with_tower.size() == schema.size());
  for (const auto& [key, t] : with_tower) {
    assert(schema.at(key).Bytes() == t.Bytes() && schema.at(key).shape == t.shape);
    assert(schema.at(key).resident == (t.resident && !schema::IsVisionTensor(key)));
  }
  uint64_t remote = 0;
  for (const auto& [key, t] : schema) {
    assert(integrated.OnCard(key) && !integrated.OnExperts(key));
    // Every tensor on exactly one device; only trunk experts and the vision tower leave the card.
    const bool tower = schema::IsVisionTensor(key);
    assert(two.OnCard(key) != two.OnExperts(key));
    assert(two.OnExperts(key) == (tower || (IsExpert(key) && key.starts_with("layers."))));
    if (two.OnExperts(key) && !tower && !key.ends_with("_scale")) remote += Aligned(t.Bytes());
  }
  // Two matrices of 4,096 x 768 four-bit codes per expert.
  assert(remote == uint64_t(kMoe) * kExperts * 2 * (4096 * 768 / 2));
}

// Every row of both tables must find its tensors, and each stored matrix is reordered exactly once.
void Rows() {
  for (int split = 0; split < 2; ++split)
    for (int distinct = 0; distinct <= kMoe; ++distinct)
      for (int local = 0; local <= (split && distinct ? kMoe : 0); ++local) {
        const ExpertPlacement p(split, distinct, local);
        std::set<int> stored, reordered;
        for (int g = 0; g < kMoe; ++g) {
          assert(p.Loaded(p.Source(g)) && (p.Loaded(g) ? p.Source(g) == g : !p.OnCard(g) && !p.OnExperts(g)));
          if (p.RunsOnCard(g)) assert(p.OnCard(p.Source(g)));
          if (split) assert(p.OnExperts(p.Source(g)));
          if (p.OnCard(g)) stored.insert(g);
          assert(p.RunsOnCard(g) == (!split || g >= kMoe - local));
        }
        for (int g : p.CardRows()) assert(p.RunsOnCard(g) && reordered.insert(p.Source(g)).second);
        assert(stored == reordered);
      }
  Rejects([] { ExpertPlacement(true, -1, 0); });
  Rejects([] { ExpertPlacement(true, kMoe + 1, 0); });
  Rejects([] { ExpertPlacement(true, 0, 1); });
  Rejects([] { ExpertPlacement(true, 2, kMoe + 1); });
  Rejects([] { ExpertPlacement(true, 2, -1); });
  Rejects([] { ExpertPlacement(false, 2, 1); });
}

const std::string kRouters(64, 'a');
// A list with `ids` in every layer named in `layers`.
std::string List(std::initializer_list<int> layers, const std::string& ids, int experts) {
  std::string text = "crucible-hot-experts 1\n# a comment\nrouters " + kRouters + "\nexperts " + std::to_string(experts) + "\n";
  const std::set<int> in(layers);
  for (int g = 0; g < kMoe; ++g) text += std::to_string(g) + ":" + (in.count(g) ? " " + ids : "") + "\n";
  return text;
}

void HotLists() {
  const auto hot = HotExperts::Parse(List({0, 27}, "0 31 32 511", 8), "x");
  assert(hot && hot.count == 8 && hot.routers == kRouters && !HotExperts{});
  for (int g = 0; g < kMoe; ++g)
    for (int e = -2; e < kExperts + 3; ++e)
      assert(hot.Has(g, e) == ((g == 0 || g == 27) && (e == 0 || e == 31 || e == 32 || e == 511)));
  assert(!hot.Has(-1, 0) && !hot.Has(kMoe, 0));
  const auto bad = [](std::string text, const std::string& why) {
    try {
      HotExperts::Parse(text, "file");
    } catch (const std::invalid_argument& e) {
      const std::string message = e.what();
      if (message.find(why) != message.npos && message.find("hot=file, line ") != message.npos) return;
      std::fprintf(stderr, "%s\n", message.c_str());
    }
    assert(false && "accepted a bad list or gave another reason");
  };
  const auto swap = [](std::string text, const std::string& from, const std::string& to) {
    assert(text.find(from) != text.npos);
    return text.replace(text.find(from), from.size(), to);
  };
  const std::string good = List({3}, "1 2", 2);
  bad("", "ends early");
  bad("{\"format\": \"nemo-hot-experts-1\"}", "crucible-hot-experts");
  bad(swap(good, "experts 1\n", "experts 2\n"), "version 2");
  bad(swap(good, "aaaa", "AAAA"), "SHA-256");
  bad(swap(good, "routers a", "routers "), "SHA-256");
  bad(swap(good, "experts 2", "experts 3"), "hold 2 experts, not 3");
  bad(swap(good, "experts 2", "experts x"), "bad number");
  bad(swap(good, "3: 1 2", "3: 2 1"), "rising order");
  bad(swap(good, "3: 1 2", "3: 1 1"), "rising order");
  bad(swap(good, "3: 1 2", "3: 1 512"), "expert 512 of 512");
  bad(swap(good, "3: 1 2", "3: 1 -2"), "bad number");
  bad(swap(good, "3: 1 2", "3: 1  2"), "bad number");
  bad(swap(good, "3: 1 2", "3:1 2"), "one space");
  bad(swap(good, "4:\n", ""), "list of layer 4");
  bad(good.substr(0, good.size() - 4), "ends early");
  bad(good + "28: 1\n", "after the last layer");
  bad(List({}, "", 0), "is empty");
  assert(HotExperts::Parse(good + "# end\n", "x").count == 2);
}

// Every valid route is computed on exactly one device, and the merged sum has the order and so the bits of one device.
void HotRoutes() {
  const auto hot = HotExperts::Parse(List({0}, "3 64 65 500", 4), "x");
  for (int g : {0, 1})
    for (int id = 0; id <= kHotRoute; ++id) {
      const int cold = hot.layer[g].OnExperts(id), card = hot.layer[g].OnCard(id);
      const bool valid = id < kExperts, is_hot = hot.Has(g, id);
      assert((cold < kExperts) == (valid && !is_hot) && (card < kExperts) == (valid && is_hot));
      assert(cold == (is_hot ? kHotRoute : valid ? id : kExperts) && card == (is_hot ? id : kExperts));
    }
  const auto output = [](int id) { return id >= kExperts ? 0.f : float(id % 17 - 8) * 1.7f + 1e-3f / float(id + 1); };
  const auto wire = [](float x) { return kernels::format::Expand(kernels::format::Bfloat(x)); };
  const auto mix = [](const std::array<float, kTop>& out, const std::array<float, kTop>& w) {
    float sum = 0;
    for (int i = 0; i < kTop; ++i) sum = std::fma(RoundBf(out[i]), w[i], sum);
    return sum;
  };
  const std::array<int, kTop> mixed{3, 7, 64, 9, 65, 11, 500, 12, 13, 14}, none{1, 2, 4, 5, 6, 7, 8, 9, 10, 11},
      all{3, 64, 65, 500, 3, 64, 65, 500, 3, 64};
  int other_order = 0;
  for (const auto& ids : {mixed, none, all}) {
    std::array<float, kTop> w{}, one{}, two{};
    for (int i = 0; i < kTop; ++i) w[i] = .3f / float(i + 1);
    float cold_first = 0;
    for (int i = 0; i < kTop; ++i) {
      one[i] = output(ids[i]);
      const int cold = hot.layer[0].OnExperts(ids[i]);
      two[i] = cold == kHotRoute ? wire(output(hot.layer[0].OnCard(ids[i]))) : output(cold);
      if (cold != kHotRoute) cold_first = std::fma(RoundBf(one[i]), w[i], cold_first);
    }
    for (int i = 0; i < kTop; ++i) if (hot.Has(0, ids[i])) cold_first = std::fma(RoundBf(one[i]), w[i], cold_first);
    assert(std::bit_cast<uint32_t>(mix(one, w)) == std::bit_cast<uint32_t>(mix(two, w)));
    other_order += cold_first != mix(one, w);
  }
  assert(other_order);  // partial sums would not do
  // RoundBf after the wire is RoundBf, for every kind of value.
  for (uint64_t bits = 0; bits < (1ull << 32); bits += 65521 * 3) {
    const float x = std::bit_cast<float>(uint32_t(bits));
    if (!std::isnan(x)) assert(std::bit_cast<uint32_t>(RoundBf(wire(x))) == std::bit_cast<uint32_t>(RoundBf(x)));
  }
}

void HotPlacement(const Layout& schema) {
  const auto hot = HotExperts::Parse(List({0, 2, 27}, "0 5 511", 9), "x");
  const ExpertPlacement p(true, 0, 0, hot);
  assert(p.HotStored().size() == 9 && p.CardRows().empty());
  int copies = 0;
  for (const auto& [key, t] : schema) {
    const auto id = SplitExpertOf(key);
    const bool is_hot = id && hot.Has(id->group, id->expert);
    const bool tower = schema::IsVisionTensor(key);
    assert(p.OnExperts(key) == (id.has_value() || tower));  // the experts' device keeps them all
    assert(p.OnCard(key) == (is_hot || (!id && !tower)));
    copies += is_hot;
  }
  assert(copies == 9 * 4);
  // Two stored groups serve all: groups 0 and 2 share source 0, group 27 has source 1.
  const ExpertPlacement few(true, 2, 0, hot);
  assert(few.HotStored().size() == 6 && few.Hot(2, 5) && !few.Hot(4, 5));
  for (const auto& id : few.HotStored()) assert(id.group < 2);
  Rejects([&] { ExpertPlacement(false, 0, 0, hot); });
  Rejects([&] { ExpertPlacement(true, 2, 1, hot); });
}

// Rust charges this for each expert (SPLIT_HOT_EXPERT in rust/crucible-server/src/cli/nemochonk.rs).
constexpr uint64_t kHotExpertLimit = 2 * 1572864 + 71680;
uint64_t Find(const std::vector<crucible::split::Need>& needs, std::string_view what) {
  for (const auto& n : needs) if (n.what == what) return n.bytes;
  assert(false && "missing line of the memory plan");
  return 0;
}

void Budget(const Layout& schema) {
  constexpr uint64_t kTrunkScratch = (12ULL << 20) + 1024;  // trunk::kScratch of the HIP build
  const auto needs = SplitWeightNeeds(schema, ExpertPlacement(true, 0, 0), trunk::NativePrefill::kAll, kTrunkScratch);
  uint64_t card = 0, experts = 0;
  for (const auto& n : needs) {
    (n.card ? card : experts) += n.bytes;
    std::printf("%-32.*s %-8s %8.1f MiB\n", int(n.what.size()), n.what.data(), n.card ? "card" : "experts",
                double(n.bytes) / (1 << 20));
  }
  std::printf("card %.2f GiB, experts %.2f GiB\n", double(card) / (1 << 30), double(experts) / (1 << 30));
  // The arena sizes of the integrated v0.59 loader with the full-k54 trunk.
  assert(Find(needs, "grouped projections, heads, MTP") == 952386048);
  assert(Find(needs, "prompt weights MXFP8") == 1271660544);
  assert(Find(needs, "prompt weights GDP") == 1197ULL << 20);
  assert(Find(needs, "trunk experts") == uint64_t(kMoe) * kExperts * 2 * 1572864);
  const uint64_t dense = Find(needs, "embedding and small tensors");
  assert(dense >= 1536ULL << 20 && dense < 1544ULL << 20);
  assert(card > 9ULL << 30 && card < 11ULL << 30 && experts > 42ULL << 30 && experts < 44ULL << 30);

  // Hot experts have their own line, and no other line moves.
  const auto listed = HotExperts::Parse(List({0, 1, 2, 3}, "1 2 3 4 5 6 7 8", 32), "x");
  auto with = SplitWeightNeeds(schema, ExpertPlacement(true, 0, 0, listed), trunk::NativePrefill::kAll, kTrunkScratch);
  const uint64_t hot = Find(with, "hot trunk experts on the card");
  std::printf("32 hot experts: %.1f MiB\n", double(hot) / (1 << 20));
  assert(hot > 32ULL * 2 * 1572864 + kScaleSlabMore && hot <= 32ULL * kHotExpertLimit + kScaleSlabMore);
  std::erase_if(with, [](const auto& n) { return n.what == "hot trunk experts on the card"; });
  assert(with.size() == needs.size());
  for (size_t i = 0; i < needs.size(); ++i) assert(with[i].what == needs[i].what && with[i].bytes == needs[i].bytes);

  // The vision tower: three lines more, no other line moves. The card gets only the buffer of the image rows.
  auto images = SplitWeightNeeds(Schema(true), ExpertPlacement(true, 0, 0), trunk::NativePrefill::kAll, kTrunkScratch);
  assert(Find(images, "vision tower") == kVisionResident && Find(images, "vision scratch") == kVisionWorkspaceBytes);
  assert(Find(images, "image rows") == 1024 * (3072 * 4 + 4));
  for (const auto& n : images)
    if (n.what == "vision tower" || n.what == "vision scratch") assert(!n.card);
    else if (n.what == "image rows") assert(n.card);
  // Of a card that has just room for the text plan, images need the 12 MiB and no more.
  uint64_t more = 0;
  for (const auto& n : images) more += n.card ? n.bytes : 0;
  assert(more == card + kSplitOverrideBytes);
  std::erase_if(images, [](const auto& n) { return n.what.starts_with("vision ") || n.what == "image rows"; });
  assert(images.size() == needs.size());
  for (size_t i = 0; i < needs.size(); ++i) assert(images[i].what == needs[i].what && images[i].bytes == needs[i].bytes);

  // The stock trunk keeps its projections in the grouped arena.
  const auto stock = SplitWeightNeeds(schema, ExpertPlacement(true, 0, 0), trunk::NativePrefill::kOff, 0);
  assert(Find(stock, "grouped projections, heads, MTP") == 2960146944);

  // Two distinct groups: 3 GiB of planes, on the experts' device and, for local layers, a second time on the card.
  const uint64_t two = 2ULL * kExperts * 2 * 1572864;
  const auto small = SplitWeightNeeds(schema, ExpertPlacement(true, 2, 0), trunk::NativePrefill::kAll, kTrunkScratch);
  const auto local = SplitWeightNeeds(schema, ExpertPlacement(true, 2, 2), trunk::NativePrefill::kAll, kTrunkScratch);
  assert(Find(small, "trunk experts") == two && Find(local, "trunk experts") == two);
  assert(Find(small, "experts on the card (MTP)") == Find(needs, "experts on the card (MTP)"));
  assert(Find(local, "experts on the card (MTP)") > Find(small, "experts on the card (MTP)") + two);
}

void Wire() {
  constexpr SplitWire decode{kSplitDecodeRows}, prompt{16384};
  static_assert(decode.Ids() == 0 && decode.OutBytes(SplitWire::kFp32Row) == 32 * 3152);
  static_assert(prompt.OutBytes(SplitWire::kBf16Row) == 16384 * 1616);
  // FP32 rows of a short pass fit into a slot sized for BF16 rows.
  static_assert(kSplitShortRows * SplitWire::kFp32Row <= 2048 * SplitWire::kBf16Row);
  for (int m = 1; m <= 16384; ++m) {
    for (auto form : {PromptForm::kLongPanel, PromptForm::kShortPanel, PromptForm::kRows})
      for (int chunks : {0, 1, 2}) {
        const auto cuts = CutPrompt(m, form, chunks);
        assert(cuts.parts == 1 || (cuts.parts == 2 && chunks == 2 && form == PromptForm::kLongPanel));
        assert(cuts.at[0] == 0 && cuts.at[cuts.parts] == m);
        if (cuts.parts == 2) assert(cuts.at[1] % 128 == 0 && cuts.at[1] > kSplitShortRows && m - cuts.at[1] > kSplitShortRows);
      }
  }
  assert(CutPrompt(16384, PromptForm::kLongPanel, 2).at[1] == 8192);
  assert(CutPrompt(2048, PromptForm::kLongPanel, 2).parts == 1);
}

// The K/V pool of all slots together: segments of 65,536 tokens.
void Pool() {
  // one, least, slots, cold, room, limit
  static_assert(SplitPoolSegments(2, 2, 8, 0, 30, 256) == 16);  // room for every slot: as before
  // The prompt states on the card are smaller than a segment of 1,024 pages: 14 segments become 13 at the least, and
  // three full contexts of 262,144 tokens need 12.
  static_assert(kSplitCardStates * kSplitCardStateBytes == 64'156'160);
  static_assert(kSplitCardStates * kSplitCardStateBytes < 1024 * kSplitTailBytes);
  static_assert(SplitPoolSegments(2, 2, 8, 5, 30, 256) == 21);  // and for cold pages
  static_assert(SplitPoolSegments(2, 2, 8, 40, 30, 256) == 30);
  static_assert(SplitPoolSegments(4, 4, 8, 5, 20, 256) == 20);  // 8 x 262,144 want 32: the slots share 20
  static_assert(SplitPoolSegments(4, 4, 8, 5, 4, 256) == 4);    // the least that BudgetRefusal lets through
  static_assert(SplitPoolSegments(4, 12, 1, 0, 20, 256) == 12); // --kv-min-segments
  static_assert(SplitPoolSegments(16, 16, 16, 1000, 5000, 256) == 256);
  assert(SplitPoolText(12, 4, 262144, 8, 1284) == "K/V pool of 12 segments, room for 3 full contexts of 262144 tokens (4 "
                                                  "segments each), 8 slots, 1284 hot experts on the card");
  assert(SplitPoolText(4, 4, 262144, 8, 0).ends_with("room for 1 full context of 262144 tokens (4 segments each), 8 slots"));
}
}  // namespace

// The launch orders. The table is written out by hand: the lines of the orders 0 to 2 are what the engine did before the
// orders 3 and 4 came, so a change of theirs must fail here.
void Orders() {
  using enum MixerKind;
  constexpr auto kFused = InputAt::kFused, kSide = InputAt::kSide, kAfter = InputAt::kAfter;
  struct Line {
    int order, from, to;  // rows
    InputAt gdp;                    // GDP without experts behind it
    MixerLaunches routed, routed_hot, dsa, dsa_hot;
    MixtureLaunches mixture;  // up_rows -1: the rows of the pass
  };
  constexpr Line kTable[] = {
      {0, 1, 1, kFused, {kFused, false}, {kFused, false}, {kSide, false}, {kSide, true}, {false, 0}},
      {0, 2, 16, kSide, {kSide, false}, {kSide, true}, {kSide, false}, {kSide, true}, {false, -1}},
      {1, 1, 1, kFused, {kFused, false}, {kFused, false}, {kSide, false}, {kSide, true}, {false, 0}},
      {1, 2, 16, kSide, {kSide, false}, {kSide, true}, {kSide, false}, {kSide, true}, {true, -1}},
      {2, 1, 1, kFused, {kFused, false}, {kFused, false}, {kSide, false}, {kSide, true}, {false, 0}},
      {2, 2, 16, kSide, {kSide, true}, {kSide, true}, {kSide, false}, {kSide, true}, {true, -1}},
      {3, 1, 1, kFused, {kAfter, true}, {kAfter, true}, {kAfter, true}, {kAfter, true}, {false, 0}},
      {3, 2, 16, kAfter, {kAfter, true}, {kAfter, true}, {kAfter, true}, {kAfter, true}, {true, -1}},
      {4, 1, 1, kFused, {kAfter, true}, {kAfter, true}, {kAfter, true}, {kAfter, true}, {true, 4}},
      {4, 2, 3, kAfter, {kAfter, true}, {kAfter, true}, {kAfter, true}, {kAfter, true}, {true, 4}},
      {4, 4, 16, kAfter, {kAfter, true}, {kAfter, true}, {kAfter, true}, {kAfter, true}, {true, -1}},
  };
  int seen = 0;
  for (const Line& l : kTable)
    for (int rows = l.from; rows <= l.to; ++rows, ++seen) {
      assert((PlanMixer(l.order, rows, kGdp, false) == MixerLaunches{l.gdp, false}));
      assert(PlanMixer(l.order, rows, kGdpRouted, false) == l.routed && PlanMixer(l.order, rows, kGdpRouted, true) == l.routed_hot);
      assert(PlanMixer(l.order, rows, kDsa, false) == l.dsa && PlanMixer(l.order, rows, kDsa, true) == l.dsa_hot);
      assert((PlanMixture(l.order, rows) == MixtureLaunches{l.mixture.w2_ahead, l.mixture.up_rows < 0 ? rows : l.mixture.up_rows}));
    }
  assert(seen == 5 * 16);
}

void Drafts() {
  assert(ParseDraftPolicy("") == DraftPolicy{});
  assert(ParseDraftPolicy("53333221") == DraftPolicy{});  // the policy of one device, written out
  const auto p = ParseDraftPolicy("42100013:2.5:1.2");
  assert((p.depth == std::array<int, 9>{0, 4, 2, 1, 0, 0, 0, 1, 3}) && p.lead == 2.5f && p.bar == 1.2f);
  assert(ParseDraftPolicy("53333221:3").bar == 1);
  for (const char* bad : {"5333322", "533332211", "63333221", "54333221", "5333322x", "53333221:", "53333221::1",
                          "53333221:0", "53333221:nan", "53333221:2x", "53333221:2:1:1", ":2"}) {
    bool refused = false;
    try {
      ParseDraftPolicy(bad);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    assert(refused);
  }
  // A higher bar only removes rows. The bar of 1 is the tree of one device.
  const auto rows = [](auto... bar) {
    const auto one = [](int, int) { return DraftPair{7, 8, .6f, .3f}; };
    return PlanTree2(6, one, [&](int, int) { return std::pair{one(0, 0), one(0, 0)}; }, 3, 6, true, bar...).count;
  };
  assert(rows() == rows(1.f) && rows() > rows(1.5f) && rows(3.f) == 1);
}

int main() {
  Drafts();
  Orders();
  const auto schema = Schema();
  Names(schema);
  Placement(schema);
  Rows();
  HotLists();
  HotRoutes();
  HotPlacement(schema);
  Budget(schema);
  Wire();
  Pool();
  std::puts("split placement: ok");
}
