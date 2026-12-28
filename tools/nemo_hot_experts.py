#!/usr/bin/env python3
"""Which trunk experts of Nano to copy to the card of the two-device split, and what a decode pass would gain.

  nemo_hot_experts.py feed --port N --model NAME --dump FILE --out DIR --texts CLASS=GLOB [...] [--chats CLASS=JSONL]
        sends each text to a server that runs with CRUCIBLE_ROUTE_DUMP=FILE, one at a time, and writes DIR/manifest.json:
        the byte range of the dump that belongs to each text. Every second text of a class goes without thinking. Of the
        chats with the same first user message only one is sent. Standard library only. Prompt text is not stored.
  nemo_hot_experts.py analyze --dump FILE --manifest FILE [--card-ratio 3.5] [--card-fixed-us 50] [--merge-us 15]
                              [--gap 1.0] [--draft-ms 0.8] [--min-rows 4] [--gib 2,3,4,5,6] [--save-hot FILE --save-gib 4]
        numpy. Skew, share of the rows that the card would serve, experts left for the iGPU, modelled speed, GO or NO-GO.
        Every figure is held out. The decision uses experts chosen without the class of text they are counted on.
  nemo_hot_experts.py list HOT.json --ckpt DIR --out FILE
        writes a choice of --save-hot as the text file that hot=FILE of CRUCIBLE_SPLIT reads (HotExperts in
        engine/model/nemochonk/split_plan.h). The file holds a hash of the router biases of DIR: the engine refuses a list
        that was made for another checkpoint. Standard library only.
  nemo_hot_experts.py card LOCAL0.jsonl LOCAL28.jsonl    speed of the card's experts: two runs of nemochonk_split_live
        --distinct 2 --speed, with local=0 and local=28. Gives --card-ratio and --card-fixed-us for `analyze`.
  nemo_hot_experts.py selftest                          synthetic dumps, no GPU

Words. slot: one of the 10 routes of a row. distinct: experts that a pass reads in one layer.
Pass model: gap + draft + 28 * (s + max(g, o)). g: work of the experts' device, s: card work it waits for, o: card work
beside it. gap: last layers, head and commit, when the experts' device has nothing to do; an estimate, no trace shows it.
s, g and o come from the waits of one measured window (order=2, table PASS, no drafts) after the gap is taken out.
A hot expert takes work out of g and adds card time to o. The launch that masks the ids runs before the hop, so it adds
to s. Passes below --min-rows have no hot set. A whole layer on the card replaces max(g, o) by o + its experts there.
"""
import argparse
import contextlib
import glob
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import struct
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

LAYERS, EXPERTS, TOP = 28, 512, 10
# W1 and W2: 4096 x 768 at 4 bits each, plus one scale byte for 32 values. Packed scales are no larger than this on average.
EXPERT_BYTES = 2 * (4096 * 768 // 2 + 4096 * 768 // 32)
GIB = 1 << 30
PREFILL = 1    # flag of a record
THINKING = 8   # flag of a row: the token belongs to a thought
FILE_HEADER, RECORD = struct.Struct("<4sIII"), struct.Struct("<IHHII")
RECORD_MAGIC = 0x52434431

# rows: (pass, wait of the iGPU, wait of the card) in ms. Fixed widths, order=2, 2026-12-27, split/nanodecode 7726516.
PASS = {1: (8.00, 3.84, 1.69), 2: (11.00, 4.13, 3.06), 4: (15.67, 4.00, 7.07), 8: (24.40, 4.89, 13.49),
        16: (40.04, 6.61, 25.97)}
# Widths of the verify passes of one, four and eight users in the same window: rows -> passes.
WIDTHS = {1: {1: 38, 2: 77, 3: 71, 4: 54, 5: 7, 6: 1},
          4: {1: 3, 2: 6, 3: 10, 4: 15, 5: 27, 6: 32, 7: 34, 8: 25, 9: 16, 10: 5, 11: 3},
          8: {1: 1, 2: 4, 3: 4, 4: 2, 5: 1, 6: 1, 7: 2, 9: 1, 10: 9, 11: 20, 12: 30, 13: 29, 14: 24, 15: 10, 16: 1}}
# Shapes of the sampled passes: users -> rows. A width in between takes the nearest one. One row never has a hot set.
SHAPES = {1: (2, 3, 4, 6), 4: (4, 6, 8, 10), 8: (8, 12, 16)}
# Bursts of 8 requests of 512 tokens (window mu4, 2026-12-27): seconds in all, seconds until the last first token.
BURSTS = ((18.3, 6.4), (17.9, 6.4))
PESSIMISTIC = ((2.25, 100.0), (2.25, 150.0))  # card: speed against the iGPU, us of launches per layer
HOT_LAUNCHES = 7  # of the hot experts in one layer, estimate from the kernels; the masking launch is one more
MIN_LAUNCH_US = 7.0
GO_8_USERS, GO_1_USER = 12.0, 0.0  # percent of decode speed, for every card



# ---- Feeding a server ----

def post(port, body, timeout):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def group_of(messages):
    """Texts with the same first user message are one task."""
    first = next((m["content"] for m in messages if m["role"] == "user"), "")
    return hashlib.sha256(json.dumps(first).encode()).hexdigest()[:12]


def shorten(messages, limit):
    """Whole messages from the start, up to a user message or the last result of a tool call: the model writes next."""
    messages = list(messages)
    while len(messages) > 2 and len(json.dumps(messages)) > limit:
        messages.pop()
    while messages:
        results = 0
        while results < len(messages) and messages[-1 - results]["role"] == "tool":
            results += 1
        if messages[-1]["role"] == "user":
            break
        if results and results < len(messages) and len(messages[-1 - results].get("tool_calls") or ()) == results:
            break
        messages.pop()
    return messages


def inputs(args):
    """[{class, name, group, thinking, body}], per class in a fixed order"""
    out = []

    def add(kind, name, messages, tools=None):
        mine = [o for o in out if o["class"] == kind]
        group = group_of(messages)
        if len(mine) < args.per_class and all(o["group"] != group for o in mine):
            thinking = len(mine) % 2 == 0
            body = {"model": args.model, "messages": messages, "max_tokens": args.tokens, "temperature": 0, "stream": False,
                    "cache_control": "bypass", "enable_thinking": thinking, **({"tools": tools} if tools else {})}
            out.append({"class": kind, "name": name, "group": group, "thinking": thinking, "body": body})

    for spec in args.texts:
        kind, _, pattern = spec.partition("=")
        for path in sorted(glob.glob(pattern)):
            text = Path(path).read_text(errors="replace")[:args.max_chars]
            add(kind, Path(path).name, [{"role": "user", "content": text}])
    for spec in args.chats:
        kind, _, path = spec.partition("=")
        for i, line in enumerate(Path(path).read_text().splitlines()):
            chat = json.loads(line)
            messages = shorten(chat["messages"], 2 * args.max_chars)
            if messages:
                add(kind, f"{Path(path).stem}-{i}", messages, chat.get("tools"))
    return out


def feed(args):
    # Round robin over the classes: a window that ends early still has all of them.
    kinds = {}
    for item in inputs(args):
        kinds.setdefault(item["class"], []).append(item)
    todo = [items[i] for i in range(max(map(len, kinds.values()), default=0)) for items in kinds.values() if i < len(items)]
    if args.dry_run:
        for item in todo:
            print(f"{item['class']:7} {item['name']:18} {'think' if item['thinking'] else 'plain'} "
                  f"{len(item['body']['messages'])} messages, {len(json.dumps(item['body']))} bytes")
        return 0
    out, end = [], time.monotonic() + args.limit_s
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for item in todo:
        start = time.monotonic()
        if start > end:
            print("time limit: the rest is left out")
            break
        first = os.path.getsize(args.dump) if os.path.exists(args.dump) else 0
        error, usage = None, {}
        try:
            usage = post(args.port, item["body"], end - start + 10).get("usage") or {}
        except urllib.error.HTTPError as e:
            error = f"{e} {e.read(200).decode(errors='replace')}"
        except (OSError, ValueError) as e:
            error = str(e)[:200]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        last = os.path.getsize(args.dump) if os.path.exists(args.dump) else 0
        out.append({**{k: item[k] for k in ("class", "name", "group", "thinking")}, "start": max(first, FILE_HEADER.size),
                    "end": last, "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": cached,
                    "completion_tokens": usage.get("completion_tokens"), "error": error})
        print(f"{item['class']:7} {item['name']:18} {'think' if item['thinking'] else 'plain'} {usage.get('prompt_tokens')} "
              f"({cached or 0} cached) + {usage.get('completion_tokens')} tokens {time.monotonic() - start:5.1f} s "
              f"{error or ''}", flush=True)
        (Path(args.out) / "manifest.json").write_text(json.dumps(out, indent=1))
        if len(out) == 3 and all(o["error"] for o in out):
            print("the first three texts failed: stop")
            break
    good = {o["class"] for o in out if not o["error"]}
    print(f"{sum(not o['error'] for o in out)} of {len(todo)} texts, classes: {' '.join(sorted(good))}")
    return 0 if good == set(kinds) else 1


# ---- Dump ----

def read_routes(data, start, end):
    """(prompt, decode, thinking) of one text: expert ids [layer][row][10], and for each decode row whether its token
    belongs to a thought. Decode holds the committed rows, in text order."""
    import numpy as np
    parts, flags_of = ([[] for _ in range(LAYERS)], [[] for _ in range(LAYERS)]), []
    at = start
    while at < end:
        magic, layer, rows, flags, slots = RECORD.unpack_from(data, at)
        if magic != RECORD_MAGIC or layer >= LAYERS or slots != rows * TOP:
            raise ValueError(f"bad record or a route width other than {TOP} at byte {at}")
        if layer == 0 and not flags & PREFILL:
            flags_of.append(np.frombuffer(data, "u1", 8 * rows, at + RECORD.size).reshape(rows, 8)[:, 1])
        at += RECORD.size + 8 * rows
        ids = np.frombuffer(data, "<i4", slots, at).reshape(rows, TOP)
        at += 4 * slots
        parts[0 if flags & PREFILL else 1][layer].append(ids)
    if at != end:
        raise ValueError("a record crosses the end of its text")
    out = []
    for layers in parts:
        if len({sum(map(len, x)) for x in layers}) != 1:
            raise ValueError("the layers have different numbers of rows")
        out.append(np.stack([np.concatenate(x) if x else np.zeros((0, TOP), "<i4") for x in layers]))
    if min(o.min(initial=0) for o in out) < 0 or max(o.max(initial=0) for o in out) >= EXPERTS:
        raise ValueError("expert id out of range")
    return *out, (np.concatenate(flags_of) if flags_of else np.zeros(0, "u1")) & THINKING != 0


def load(dump, manifest):
    data = Path(dump).read_bytes()
    magic, version, layers, experts = FILE_HEADER.unpack_from(data)
    if (magic, version, layers, experts) != (b"CRTD", 1, LAYERS, EXPERTS):
        raise ValueError(f"{dump}: not a route dump of Nano")
    texts = []
    for m in json.loads(Path(manifest).read_text()):
        if m["error"] or m["end"] <= m["start"]:
            print(f"WARNING: {m['class']} {m['name']} has no routes and is left out")
            continue
        prompt, decode, thought = read_routes(data, m["start"], m["end"])
        texts.append({**{k: m[k] for k in ("class", "name", "group", "thinking")}, "prompt": prompt, "decode": decode,
                      "thought": decode[:, thought], "answer": decode[:, ~thought]})
    return texts


# ---- Placement ----

def counts(ids):
    """[layer][expert] -> slots"""
    import numpy as np
    return np.stack([np.bincount(layer.ravel(), minlength=EXPERTS) for layer in ids])


def score(texts, parts=("prompt", "decode")):
    """Use per layer and expert. Each class, and in it prompt and decode, has the same weight."""
    import numpy as np
    total = np.zeros((LAYERS, EXPERTS))
    for kind in sorted({t["class"] for t in texts}):
        for part in parts:
            c = sum(counts(t[part]) for t in texts if t["class"] == kind)
            if c.sum():
                total += c / c.sum()
    return total


def choose(use, n, how):
    """[layer][expert] -> on the card. `even`: the same number in each layer. `global`: the most used of all layers."""
    import numpy as np
    hot = np.zeros((LAYERS, EXPERTS), bool)
    if how == "even":
        for layer in range(LAYERS):
            hot[layer, np.argsort(-use[layer], kind="stable")[:n // LAYERS + (layer < n % LAYERS)]] = True
    else:
        hot.ravel()[np.argsort(-use.ravel(), kind="stable")[:n]] = True
    return hot


def served(ids, hot):
    """Share of the slots with a hot expert."""
    import numpy as np
    if not ids.size:
        return float("nan")
    return float(np.mean([hot[layer][ids[layer]].mean() for layer in range(LAYERS)]))


def sample(texts, users, rows, count, rng):
    """[pass][layer][expert] -> slots. A pass has consecutive decode rows of `users` texts. Batching does not change the
    routes of a row."""
    import numpy as np
    each = [n for n in (rows // users + (u < rows % users) for u in range(users)) if n]
    pool = [t["decode"] for t in texts if t["decode"].shape[1] > max(each)]
    out = np.zeros((count if pool else 0, LAYERS, EXPERTS), "u1")
    for table in out:
        for n in each:
            ids = pool[rng.integers(len(pool))]
            at = rng.integers(ids.shape[1] - n + 1)
            np.add.at(table, (np.arange(LAYERS)[:, None, None], ids[:, at:at + n]), 1)
    return out


def left(passes, hot):
    """Means over the passes: per layer distinct, distinct left, slots, slots left; and the same of the largest layer."""
    import numpy as np
    cold = ~hot
    table = np.stack([(passes > 0).sum(2), ((passes > 0) & cold).sum(2), passes.sum(2, dtype=int),
                      (passes * cold).sum(2, dtype=int)], 2)
    return table.mean(0), table.max(1).mean(0)


# ---- Time ----

class PassModel:
    def __init__(self, ratio, fixed_us, merge_us, gap=1.0, draft_ms=0.8, min_rows=4):
        self.ratio, self.fixed, self.merge, self.min_rows = ratio, fixed_us / 1e3, merge_us / 1e3, min_rows
        self.mask = max(fixed_us / HOT_LAUNCHES, MIN_LAUNCH_US) / 1e3
        self.gap, self.draft = gap, draft_ms
        one, two = self.at(1)[0], self.at(2)[0]
        self.launch = max(0.0, 2 * one - two)  # the part of g that does not grow with the rows

    def between(self, rows):
        """ms of a pass without drafts in which the iGPU has no work: r2-groups.md, section 1."""
        return self.gap * (1.0 + 0.05 * rows)

    def at(self, rows):
        """(g, s, o) per layer in ms"""
        known = sorted(PASS)
        low = max(r for r in known if r <= rows)
        high = min((r for r in known if r >= rows), default=low)
        w = (rows - low) / (high - low) if high > low else 0.0
        total, igpu, card = ((1 - w) * a + w * b for a, b in zip(PASS[low], PASS[high]))
        work = total - self.between(rows) - igpu
        return work / LAYERS, igpu / LAYERS, max(0.0, work - card) / LAYERS

    def now(self, rows):
        g, s, o = self.at(rows)
        return self.between(rows) + self.draft + LAYERS * (s + max(g, o))

    def hot(self, rows, kept):
        """`kept`: per layer the share of the distinct experts that the iGPU still reads."""
        if rows < self.min_rows:
            return self.now(rows)
        g, s, o = self.at(rows)
        total = self.between(rows) + self.draft
        for k in kept:
            moved = (g - self.launch) * (1 - k)
            total += s + self.mask + max(g - moved + self.merge, o + self.fixed + moved / self.ratio)
        return total

    def layers(self, rows, n):
        g, s, o = self.at(rows)
        whole = o + self.fixed + (g - self.launch) / self.ratio
        return self.now(rows) + n * min(0.0, whole - max(g, o))


def gain(model, users, after):
    """Percent of decode speed for the measured widths of 1, 4 or 8 users: the same tokens in less time."""
    now = sum(n * model.now(r) for r, n in WIDTHS[users].items())
    return 100 * (now / sum(n * after(r) for r, n in WIDTHS[users].items()) - 1)


def wall(decode_gain):
    """Percent for a burst of 8 requests, first request to last token. Only the time after the last prompt gets shorter."""
    faster = [total / (prompts + (total - prompts) / (1 + decode_gain / 100)) for total, prompts in BURSTS]
    return 100 * (statistics.mean(faster) - 1)


def modelled(model, tables):
    """{users: percent}. `tables`: [{(users, rows): kept}], each a part of the work with the same weight."""
    def after(users, rows):
        near = [min((k for k in t if k[0] == users), key=lambda k: abs(k[1] - rows)) for t in tables]
        return statistics.mean(model.hot(rows, t[k]) for t, k in zip(tables, near))
    return {u: gain(model, u, lambda r, u=u: after(u, r)) for u in WIDTHS}


# ---- Report ----

def halves(texts):
    """Both halves have all classes. Texts of one group stay together, texts with and without thinking are spread evenly.
    A class with one group is in both, which flatters it: report() names it."""
    a, b = [], []
    for kind in sorted({t["class"] for t in texts}):
        mine = [t for t in texts if t["class"] == kind]
        side, seen = {}, {True: 0, False: 0}
        for t in mine:
            if t["group"] not in side:
                side[t["group"]] = seen[t["thinking"]] % 2
                seen[t["thinking"]] += 1
        if len(set(side.values())) == 1:
            side = {g: i % 2 for i, g in enumerate(side)}
        a += [t for t in mine if side[t["group"]] == 0]
        b += [t for t in mine if side[t["group"]] == 1] or mine
    return a, b


def shares(texts, hot_of, part="decode"):
    """Percent of the slots on the card, mean of the texts that have such rows."""
    values = [served(t[part], hot_of(t)) for t in texts if t[part].size]
    return 100 * statistics.mean(values) if values else float("nan")


def passes_of(texts, count, rng):
    out = {(u, r): sample(texts, u, r, count, rng) for u, widths_ in SHAPES.items() for r in widths_}
    if any(not len(p) for p in out.values()):
        raise ValueError("a class or half has too few decode rows to build passes")
    return out


def line(gains):
    return ", ".join(f"{u} user{'s' * (u > 1)} {g:+.1f}%" for u, g in gains.items()) + \
        f" | burst of 8, first request to last token {wall(gains[8]):+.1f}%"


def report(texts, args):
    import numpy as np
    rng = np.random.default_rng(1)
    cards = [(args.card_ratio, args.card_fixed_us), *PESSIMISTIC]

    def model_of(card_, rows=args.min_rows, gap=args.gap):
        return PassModel(*card_, args.merge_us, gap, args.draft_ms, rows)
    model = model_of(cards[0])
    kinds = sorted({t["class"] for t in texts})
    for k in kinds:
        mine = [t for t in texts if t["class"] == k]
        print(f"texts: {k} {len(mine)}, {sum(t['thinking'] for t in mine)} with thinking; rows: "
              + ", ".join(f"{sum(t[p].shape[1] for t in mine)} {p}" for p in ("prompt", "thought", "answer")))
        if len({t["group"] for t in mine}) < 2:
            print(f"WARNING: class {k} has one group: it is in both halves")
    a, b = halves(texts)
    folds = ((a, b), (b, a))
    per_gib = GIB // EXPERT_BYTES

    print("\nskew: share of the slots that the most used experts of each layer take, held out")
    sizes = (16, 32, 64, 128, 256)
    print("experts/layer " + " ".join(f"{n:>6}" for n in sizes))
    skew = {(f, n): choose(score(folds[f][0]), n * LAYERS, "even") for f in (0, 1) for n in sizes}
    for part in ("decode", "thought", "answer", "prompt"):
        row = [statistics.mean(shares(folds[f][1], lambda t, f=f, n=n: skew[f, n], part) for f in (0, 1)) for n in sizes]
        print(f"{part:13} " + " ".join(f"{v:5.1f}%" for v in row))
    print("uniform       " + " ".join(f"{100 * n / EXPERTS:5.1f}%" for n in sizes))

    pooled = [passes_of(te, args.passes, rng) for _, te in folds]
    of = {k: [t for t in texts if t["class"] == k] for k in kinds}
    by_class = {k: passes_of(of[k], args.passes, rng) for k in kinds} if len(kinds) > 1 else {}
    kinds_of_rows = ("thought", "answer")
    best, verdicts = None, []
    for gib in args.gib:
        n = int(gib * per_gib)
        whole = n // EXPERTS
        print(f"\n== {gib} GiB: {n} experts, {n / LAYERS:.0f} of {EXPERTS} per layer, or {whole} whole layers")
        for how in ("even", "global"):
            hot = [choose(score(tr), n, how) for tr, _ in folds]
            fold = {id(t): f for f in (0, 1) for t in folds[f][1]}
            print(f"-- {how}: both halves choose the same {100 * (hot[0] & hot[1]).sum() / max(1, n):.0f}%")
            print("slots on the card, held-out texts: " + ", ".join(
                f"{k} {shares(of[k], lambda t: hot[fold[id(t)]]):.1f}%" for k in kinds) + "; " + ", ".join(
                f"{p} rows {shares(texts, lambda t: hot[fold[id(t)]], p):.1f}%" for p in kinds_of_rows))
            both = [{shape: left(p, hot[f]) for shape, p in pooled[f].items()} for f in (0, 1)]
            tables = [{shape: layer[:, 1] / layer[:, 0] for shape, (layer, _) in t.items()} for t in both]
            print("  users rows | largest layer: distinct, slots | mean layer: distinct, slots | pass ms, model")
            for u, r in pooled[0]:
                top = np.mean([t[u, r][1] for t in both], 0)
                mean = np.mean([t[u, r][0].mean(0) for t in both], 0)
                now, then = model.now(r), statistics.mean(model.hot(r, t[u, r]) for t in tables)
                print(f"  {u:5} {r:4} | {top[0]:5.1f} -> {top[1]:5.1f}  {top[2]:4.0f} -> {top[3]:5.1f} | "
                      f"{mean[0]:5.1f} -> {mean[1]:5.1f}  {mean[2]:4.0f} -> {mean[3]:5.1f} | {now:5.1f} -> {then:5.1f} "
                      f"({100 * (now / then - 1):+.1f}%)")
            print("  decode speed, model: " + line(modelled(model, tables)))
            if not by_class:
                continue
            # The decision: a new kind of text, for which the list was not made.
            other = {k: choose(score([t for t in texts if t["class"] != k]), n, how) for k in kinds}
            print("  CHOSEN WITHOUT THE CLASS IT IS COUNTED ON. slots on the card: " + ", ".join(
                f"{k} {shares(of[k], lambda t: other[k]):.1f}%" for k in kinds) + "; " + ", ".join(
                f"{p} rows {shares(texts, lambda t: other[t['class']], p):.1f}%" for p in kinds_of_rows))
            kept = {}
            for k in kinds:
                kept[k] = {shape: (lambda m: m[:, 1] / m[:, 0])(left(p, other[k])[0]) for shape, p in by_class[k].items()}
                print(f"  {k:7} distinct experts taken from the iGPU: " + ", ".join(
                    f"{r} rows {100 * (1 - kept[k][8, r].mean()):.1f}%" for r in SHAPES[8]) +
                    f" | {line(modelled(model, [kept[k]]))}")
            decided = {}
            for card_ in cards:
                for rows in sorted({2, 3, args.min_rows}):
                    gains = modelled(model_of(card_, rows), list(kept.values()))
                    print(f"  card {card_[0]:.2f}x {card_[1]:3.0f} us, from {rows} rows: {line(gains)}")
                    if rows == args.min_rows:
                        decided[card_] = gains
            for gap in (0.6, 1.6):
                print(f"  gap factor {gap} instead of {args.gap}, first card: "
                      f"{line(modelled(model_of(cards[0], gap=gap), list(kept.values())))}")
            eight, one = min(g[8] for g in decided.values()), min(g[1] for g in decided.values())
            go = eight >= GO_8_USERS and one >= GO_1_USER
            verdicts.append(f"{gib} GiB {how:6} from {args.min_rows} rows, worst card: 8 users {eight:+.1f}% decode, "
                            f"{wall(eight):+.1f}% burst; 1 user {one:+.1f}% -> {'GO' if go else 'NO-GO'}")
            if gib == args.save_gib and (best is None or (eight, one) > best[0]):
                best = ((eight, one), how, choose(score(texts), n, how))
        print(f"-- {whole} whole layers, model: " +
              ", ".join(f"{u} users {gain(model, u, lambda r: model.layers(r, whole)):+.1f}%" for u in WIDTHS))
        # The routes of the prompt are known before the first decode pass, and a copy may change between two passes.
        own = shares(texts, lambda t: choose(score([t], ("prompt",)), n, "even"))
        print(f"-- chosen on the prompt of the same text (a set that follows the conversation): {own:.1f}% of the slots")
    print(f"\nDECISION, chosen without the class it is counted on. GO: 8 users {GO_8_USERS:+.0f}% decode or more and "
          f"1 user no loss, for every card ({', '.join(f'{r:.2f}x {f:.0f} us' for r, f in cards)})")
    print("\n".join(verdicts) or "none: the choice without a class needs two classes")
    if args.save_hot and best:
        lists = [[int(e) for e in np.flatnonzero(layer)] for layer in best[2]]
        Path(args.save_hot).write_text(json.dumps({"format": "nemo-hot-experts-1", "how": best[1], "gib": args.save_gib,
                                                   "layers": lists}))
        print(f"{args.save_hot}: {sum(map(len, lists))} experts, {best[1]}")
    return 0


def widths(path):
    """{rows: median ms} of the speed-arN cases, without the first pass of each."""
    out = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("case", "").startswith("speed-ar"):
            rows = int(r["case"][8:])
            ms = [t for width, t in r["passes"][1:] if width == rows]
            if ms:
                out[rows] = statistics.median(ms)
    return out


def card(args):
    """All experts beside the mixer on one device or behind it on the card: the difference gives the card's expert time."""
    remote, local = widths(args.remote), widths(args.local)
    model = PassModel(1, 0, 0)
    points = []
    print("rows | pass ms, experts on the iGPU, on the card | per layer: iGPU ms, card ms, times faster")
    for rows in sorted(remote.keys() & local.keys() & PASS.keys()):
        g, s, o = model.at(rows)
        g += (remote[rows] - PASS[rows][0]) / LAYERS  # this text is not the text of the table
        e = (local[rows] - model.between(rows)) / LAYERS - s - o
        points.append((g - model.launch, e))
        print(f"{rows:4} | {remote[rows]:8.2f} {local[rows]:8.2f} | {g:.3f} {e:.3f} {g / e if e > 0 else float('nan'):5.2f}")
    if len(points) < 2:
        raise ValueError("the runs share fewer than two speed-arN cases")
    slope, fixed = statistics.linear_regression(*zip(*points))
    if slope <= 0:
        raise ValueError("the card's time does not grow with the rows: the model does not hold")
    print(f"--card-ratio {1 / slope:.2f} --card-fixed-us {max(0.0, 1e3 * fixed):.0f}")
    print("Probably too fast: s has the latency of the hop, which the second run lacks, and there the experts also overlap "
          "with the mixer. Above 8 rows it is extrapolated. `analyze` therefore adds slower cards.")
    return 0


# ---- Selftest ----

# ---- The list for the engine ----

def router_hash(ckpt):
    """SHA-256 of the router biases of the trunk layers, F32, in layer order. The same bytes as CheckHotList reads."""
    ckpt, found = Path(ckpt), {}
    index = json.loads((ckpt / "consolidated.safetensors.index.json").read_text())["weight_map"]
    headers = {}
    for name, shard in index.items():
        layer = name.removeprefix("layers.").removesuffix(".router_biases")
        if name != f"layers.{layer}.router_biases" or not layer.isdigit():
            continue
        with open(ckpt / shard, "rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            if shard not in headers:
                headers[shard] = json.loads(f.read(size))
            tensor = headers[shard][name]
            start, end = tensor["data_offsets"]
            if tensor["dtype"] != "F32" or end - start != 4 * EXPERTS:
                raise ValueError(f"{name}: not {EXPERTS} F32 values")
            f.seek(8 + size + start)
            found[int(layer)] = f.read(end - start)
    if len(found) != LAYERS:
        raise ValueError(f"{ckpt}: {len(found)} trunk layers with router biases, not {LAYERS}")
    return hashlib.sha256(b"".join(found[k] for k in sorted(found))).hexdigest()


def write_list(source, ckpt, out):
    hot = json.loads(Path(source).read_text())
    layers = hot.get("layers", [])
    if hot.get("format") != "nemo-hot-experts-1" or len(layers) != LAYERS:
        raise ValueError(f"{source}: not a file of --save-hot")
    for ids in layers:
        if sorted(set(ids)) != ids or (ids and not 0 <= ids[0] <= ids[-1] < EXPERTS):
            raise ValueError(f"{source}: a layer without distinct experts in rising order")
    count = sum(map(len, layers))
    text = "\n".join(["crucible-hot-experts 1", f"# {hot['gib']:g} GiB, chosen {hot['how']}", f"routers {router_hash(ckpt)}",
                      f"experts {count}", *(" ".join([f"{g}:", *map(str, ids)]) for g, ids in enumerate(layers))])
    Path(out).write_text(text + "\n")
    print(f"{out}: {count} experts, {count * EXPERT_BYTES / GIB:.2f} GiB")
    return 0


def fake_dump(path, texts, zipf, seed=0, own=()):
    """texts: [(class, prompt rows, decode rows)]. Returns the manifest. zipf 0: all experts alike. Every second text of a
    class has no thinking; the others think in the first half of their decode rows. Classes in `own` use other experts."""
    import numpy as np
    rng = np.random.default_rng(seed)
    orders = {k: np.stack([np.random.default_rng(100 + layer + 1000 * (k in own) * (1 + i)).permutation(EXPERTS)
                           for layer in range(LAYERS)]) for i, k in enumerate(sorted({t[0] for t in texts}))}
    weight = np.log(1.0 / np.arange(1, EXPERTS + 1) ** zipf)
    manifest = []
    with open(path, "wb") as f:
        f.write(FILE_HEADER.pack(b"CRTD", 1, LAYERS, EXPERTS))
        for i, (kind, prompt, decode) in enumerate(texts):
            start, order = f.tell(), orders[kind]
            thinking = sum(m["class"] == kind for m in manifest) % 2 == 0
            for at, (rows, flags) in enumerate([(prompt, PREFILL)] + [(3, 0)] * (decode // 3)):
                thought = THINKING if thinking and at <= decode // 6 else 0
                for layer in range(LAYERS):
                    ids = order[layer][np.argsort(-(weight + rng.gumbel(size=(rows, EXPERTS))), 1)[:, :TOP]]
                    f.write(RECORD.pack(RECORD_MAGIC, layer, rows, flags, rows * TOP))
                    f.write(struct.pack("<BBHi", TOP, thought, 0, 5) * rows)
                    f.write(ids.astype("<i4").tobytes())
            manifest.append({"class": kind, "name": str(i), "group": str(i), "thinking": thinking, "start": start,
                             "end": f.tell(), "error": None})
    return manifest


class Selftest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def texts(self, zipf, own=()):
        spec = [(k, 300, 60) for k in ("code", "prose") for _ in range(4)]
        (self.dir / "m").write_text(json.dumps(fake_dump(self.dir / "d", spec, zipf, own=own)))
        return load(self.dir / "d", self.dir / "m")

    def analyze(self, *more):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["analyze", "--dump", str(self.dir / "d"), "--manifest", str(self.dir / "m"),
                                   "--gib", "4", "--passes", "40", *more]), 0)
        return out.getvalue()

    def test_reads_the_rows(self):
        texts = self.texts(0)
        self.assertEqual((texts[0]["prompt"].shape, texts[7]["decode"].shape), ((LAYERS, 300, TOP), (LAYERS, 60, TOP)))
        self.assertEqual([(t["thinking"], t["thought"].shape[1], t["answer"].shape[1]) for t in texts[:2]],
                         [(True, 30, 30), (False, 0, 60)])
        data = bytearray((self.dir / "d").read_bytes())
        data[FILE_HEADER.size] ^= 1
        (self.dir / "d").write_bytes(data)
        with self.assertRaises(ValueError):
            load(self.dir / "d", self.dir / "m")

    def test_uniform_use_gives_the_uniform_share(self):
        a, b = halves(self.texts(0))
        for how in ("even", "global"):
            hot = choose(score(a), 50 * LAYERS, how)
            self.assertEqual(hot.sum(), 50 * LAYERS)
            share = sum(served(t["decode"], hot) for t in b) / len(b)
            self.assertAlmostEqual(share, 50 / EXPERTS, delta=0.02)

    def test_skewed_use_is_found(self):
        a, b = halves(self.texts(1.0))
        hot = choose(score(a), 50 * LAYERS, "even")
        self.assertGreater(sum(served(t["decode"], hot) for t in b) / len(b), 0.4)

    def test_left(self):
        import numpy as np
        ids = np.zeros((LAYERS, 2, TOP), int)
        ids[:, 0], ids[:, 1] = np.arange(TOP), np.arange(5, 5 + TOP)
        hot = np.zeros((LAYERS, EXPERTS), bool)
        hot[:, [5, 6]] = True  # both in both rows
        hot[3, 0] = True
        passes = np.stack([np.stack([np.bincount(layer.ravel(), minlength=EXPERTS) for layer in ids])]).astype("u1")
        mean, top = left(passes, hot)
        self.assertEqual(mean[0].tolist(), [15, 13, 20, 16])
        self.assertEqual(mean[3].tolist(), [15, 12, 20, 15])
        self.assertEqual(top.tolist(), [15, 13, 20, 16])

    def test_sample_takes_rows_of_each_user(self):
        import numpy as np
        one = np.tile(np.arange(TOP), (LAYERS, 20, 1))
        passes = sample([{"decode": one}], 8, 12, 5, np.random.default_rng(0))
        self.assertEqual(passes.shape, (5, LAYERS, EXPERTS))
        self.assertTrue((passes[:, :, :TOP] == 12).all() and not passes[:, :, TOP:].any())

    def test_halves_keep_groups_together_and_modes_apart(self):
        texts = [{"class": "agent", "group": g, "thinking": t} for g, t in
                 (("a", True), ("a", False), ("b", False), ("c", True), ("d", False), ("a", True))]
        a, b = halves(texts)
        self.assertFalse({t["group"] for t in a} & {t["group"] for t in b})
        self.assertEqual(len(a) + len(b), 6)
        texts = [{"class": "x", "group": str(i), "thinking": i % 2 == 0} for i in range(8)]
        self.assertEqual([sorted(t["thinking"] for t in h) for h in halves(texts)], [[False, False, True, True]] * 2)
        self.assertEqual(list(map(len, halves(texts[:2]))), [1, 1])  # not both in one half
        self.assertEqual(list(map(len, halves(texts[:1]))), [1, 1])

    def test_feed(self):
        user, call = {"role": "user", "content": "u"}, {"role": "assistant", "content": "", "tool_calls": [{}, {}]}
        tool, done = {"role": "tool", "content": "t"}, {"role": "assistant", "content": "x"}
        self.assertEqual(shorten([user, call, tool, tool, done], 9999), [user, call, tool, tool])
        self.assertEqual(shorten([user, call, tool], 9999), [user])  # one result of two is missing
        self.assertEqual(shorten([done], 9999), [])
        chats = [{"messages": [{"role": "user", "content": c}, *rest], "tools": []}
                 for c, rest in (("a", []), ("a", [done, user]), ("b", []), ("c", []))]
        (self.dir / "c").write_text("\n".join(map(json.dumps, chats)))
        got = inputs(argparse.Namespace(texts=[], chats=[f"agent={self.dir / 'c'}"], per_class=8, tokens=9, max_chars=99,
                                        model="m"))
        self.assertEqual([(g["name"], g["body"]["enable_thinking"]) for g in got],
                         [("c-0", True), ("c-2", False), ("c-3", True)])

    def test_model(self):
        model = PassModel(3.5, 0, 0)
        for rows, (ms, igpu, _) in PASS.items():
            g, s, o = model.at(rows)
            self.assertAlmostEqual(model.now(rows), ms + model.draft)
            self.assertAlmostEqual(LAYERS * (g + s) + model.between(rows), ms)
            self.assertAlmostEqual(LAYERS * s, igpu)
            self.assertGreater(o, 0)
            if rows < 4:
                self.assertEqual(model.hot(rows, [0.5] * LAYERS), model.now(rows))
            else:  # nothing moved: the hot path costs its masking launch
                self.assertAlmostEqual(model.hot(rows, [1.0] * LAYERS), model.now(rows) + LAYERS * MIN_LAUNCH_US / 1e3)
                self.assertLess(model.hot(rows, [0.8] * LAYERS), model.now(rows))
        # Even with no expert left on the iGPU the gap, the draft step and s stay.
        g, s, _ = model.at(16)
        self.assertGreater(PassModel(1e9, 0, 0).hot(16, [0.0] * LAYERS), model.between(16) + model.draft + LAYERS * s)
        self.assertLess(PassModel(3.5, 0, 0, gap=1.6).at(8)[0], model.at(8)[0])
        self.assertAlmostEqual(PassModel(3.5, 140, 0).mask, 0.02)
        self.assertAlmostEqual(model.layers(4, 0), model.now(4))
        self.assertLess(model.layers(16, 2), model.now(16))
        slow = PassModel(3.5, 5000, 0)  # a card that is too slow makes a hot set a loss, and no layer is moved
        self.assertGreater(slow.hot(4, [0.8] * LAYERS), slow.now(4))
        self.assertAlmostEqual(slow.layers(4, 2), slow.now(4))

    def test_wall_is_about_sixty_percent(self):
        self.assertAlmostEqual(wall(0), 0)
        for decode, burst in ((5.5, 3.5), (10, 6.3), (15, 9.2), (20, 12)):
            self.assertAlmostEqual(wall(decode), burst, delta=0.15)

    def test_card(self):
        model = PassModel(1, 0, 0)

        def run(name, ms):
            rows = [{"case": f"speed-ar{r}", "passes": [[r, 99.0]] + [[r, ms(r)]] * 3} for r in (1, 2, 4, 8)]
            (self.dir / name).write_text("\n".join(map(json.dumps, rows)))
            return str(self.dir / name)

        def on_card(rows):
            g, s, o = model.at(rows)
            return model.between(rows) + LAYERS * (s + o + 0.03 + (g - model.launch) / 2.5)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["card", run("a", lambda r: PASS[r][0]), run("b", on_card)]), 0)
        self.assertIn("--card-ratio 2.50 --card-fixed-us 30", out.getvalue())

    def test_list(self):
        layers = [[1, 5, 511]] * 3 + [[]] * 25
        source, out = self.dir / "h.json", self.dir / "h.txt"
        names, body, header, shard = {}, b"", {}, "consolidated-00001-of-00001.safetensors"
        order = sorted(range(1, 1 + 2 * LAYERS, 2), key=str)  # stored as 1, 11, 13, ..., 3, 31: not in layer order
        for i in order:
            name = f"layers.{i}.router_biases"
            header[name] = {"dtype": "F32", "shape": [EXPERTS], "data_offsets": [len(body), len(body) + 4 * EXPERTS]}
            names[name] = shard
            body += struct.pack("<f", i) * EXPERTS
        names["mtp_layers.0.router_biases"] = shard  # not a trunk layer
        (self.dir / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
        head = json.dumps(header).encode()
        (self.dir / shard).write_bytes(struct.pack("<Q", len(head)) + head + body)
        write = lambda **more: source.write_text(json.dumps({"format": "nemo-hot-experts-1", "how": "global", "gib": 4.0,
                                                             "layers": layers, **more}))
        command = ["list", str(source), "--ckpt", str(self.dir), "--out", str(out)]
        write()
        self.assertEqual(main(command), 0)
        want = hashlib.sha256(b"".join(struct.pack("<f", i) * EXPERTS for i in sorted(order))).hexdigest()
        lines = out.read_text().splitlines()
        self.assertEqual(lines[:5], ["crucible-hot-experts 1", "# 4 GiB, chosen global", f"routers {want}", "experts 9",
                                     "0: 1 5 511"])
        self.assertEqual((lines[7], len(lines)), ("3:", 4 + LAYERS))
        for bad in ({"layers": layers[1:]}, {"layers": [[5, 1]] + layers[1:]}, {"layers": [[512]] + layers[1:]}, {"format": "x"}):
            write(**bad)
            self.assertEqual(main(command), 2)

    def test_decision(self):
        self.texts(0)
        text = self.analyze()
        self.assertEqual((text.count("-> NO-GO"), text.count("-> GO")), (2, 0))
        self.texts(1.0)  # the same experts are popular in all classes
        text = self.analyze("--save-hot", str(self.dir / "h"))
        self.assertEqual((text.count("-> NO-GO"), text.count("-> GO")), (0, 2))
        for part in ("card 2.25x 100 us, from 2 rows", "card 2.25x 150 us, from 3 rows", "card 3.50x  50 us, from 4 rows"):
            self.assertIn(part, text)
        self.assertEqual(sum(map(len, json.loads((self.dir / "h").read_text())["layers"])), 4 * (GIB // EXPERT_BYTES))
        self.texts(1.0, own=("code", "prose"))  # each class has its own: held-out texts look good, a new class does not
        text = self.analyze()
        self.assertEqual((text.count("-> NO-GO"), text.count("-> GO")), (2, 0))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("feed")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--texts", nargs="*", default=[])
    p.add_argument("--chats", nargs="*", default=[])
    for flag in ("model", "dump", "out"):
        p.add_argument("--" + flag, required=True)
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--max-chars", type=int, default=16000, help="of a text; a chat may have twice as many")
    p.add_argument("--per-class", type=int, default=8)
    p.add_argument("--limit-s", type=int, default=240)
    p.add_argument("--dry-run", action="store_true", help="list the texts, send nothing")
    p = sub.add_parser("analyze")
    p.add_argument("--dump", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--card-ratio", type=float, default=3.5, help="speed of the card's experts against the iGPU's")
    p.add_argument("--card-fixed-us", type=float, default=50,
                   help="launches of the hot experts, per layer, without the masking launch")
    p.add_argument("--merge-us", type=float, default=15, help="wait and merge on the iGPU, per layer")
    p.add_argument("--gap", type=float, default=1.0, help="factor of the iGPU's idle time between passes: 0.6 to 1.6")
    p.add_argument("--draft-ms", type=float, default=0.8, help="draft step of a pass")
    p.add_argument("--min-rows", type=int, default=4, help="narrower passes have no hot set; 2 and 3 are printed too")
    p.add_argument("--gib", type=lambda s: [float(x) for x in s.split(",")], default=[2, 3, 4, 5, 6])
    p.add_argument("--passes", type=int, default=200)
    p.add_argument("--save-hot")
    p.add_argument("--save-gib", type=float, default=4)
    p = sub.add_parser("list")
    p.add_argument("source")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("card")
    p.add_argument("remote")
    p.add_argument("local")
    sub.add_parser("selftest")
    args = parser.parse_args(argv)
    if args.command == "selftest":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Selftest)
        return 0 if unittest.TextTestRunner().run(suite).wasSuccessful() else 1
    try:
        if args.command == "list":
            return write_list(args.source, args.ckpt, args.out)
        if args.command == "card":
            return card(args)
        return feed(args) if args.command == "feed" else report(load(args.dump, args.manifest), args)
    except (OSError, ValueError) as e:
        print(f"nemo_hot_experts: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
