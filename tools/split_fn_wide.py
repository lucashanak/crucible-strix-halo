#!/usr/bin/env python3
"""Clients and verdicts of the GPU windows for queues=own and wide=1 (engine/split/plan.h). tools/split_fn_wide.sh runs
them in a window; no command here starts one.

  exact OUT --split OPTIONS      full model without the server, row hashes on: prompts of one lane, then a long prompt, each
                                 alone and beside three decoders, and the next turn of each
  compare A B                    tokens and hashes of two such runs
  queue OUT --port N --model M --prompts DIR    one 105K prompt, then eight prompts at once (greedy)
  queue-verdict DIR              every leg in DIR against the leg `today`
  speed OUT --port N ...         a 30K prompt beside four running users, twice
  speed-verdict DIR              the legs `narrow` and `wide`
  c8 OUT --port N ...            eight prompts at once, twice: first tokens and tok/s (for sched=N of the burst package)
  mu-verdict DIR --new KEYS      the legs `base*` against the legs `new*` of mb.py, stress.py and long.py

A verdict fails when the server log does not show that the new path ran. Standard library only.
"""
import argparse
import http.client
import json
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interleave_check  # noqa: E402
import split_fn_ref as ref  # noqa: E402
from split_fn_ref import CheckError  # noqa: E402

LANE = 4096
WIDE = 3 * LANE           # one launch with chunks=3
SLOW_LAUNCH = 4.5         # s: a launch of 12,288 rows takes 3.7 s, and 8 s and more in the slow mode
EVERY = 5                 # --prefill-interleave of the production entry
PASSES = 9                # decode passes in one launch of 48 layers with that interval
GROUPS = ((3008, 4096, 2500), (3003, 4095, 1100))  # lane batches: unequal, a full lane, tails of 1 to 63 rows
LONG = (30000, 14000)


# ---- Exactness: the batch protocol, one process for each setting

class Batch(ref.Batch):
    """Counts the decode passes inside prompt commands and keeps the cached rows of each open."""

    def __init__(self, proc):
        self.parts, self.cached, self.launches = 0, {}, {}
        super().__init__(proc)

    def _read(self):
        event = super()._read()
        if event["event"] == "batch_part":
            self.parts += 1
        elif event["event"] == "opened":
            self.cached[event["request_id"]] = event.get("cached_tokens", 0)
        return event

    def start(self, name, ids, tokens, cache="auto"):
        rid = len(self.names) + 1
        self.names[rid], self.tokens[rid], self.launches[rid] = name, [], []
        self.command("open", request_id=rid,
                     request={"ids": ids, "max_tokens": tokens, "spec": 7, "draft_head": "64k", "draft_q": 0.3,
                              "draft_adapt": 0, "stop_ids": [], "temperature": 0, "cache_control": cache})
        return rid

    def prompt(self, rid, beside=()):
        """The whole prompt, one launch per command. Keeps (rows, decode passes) of each launch."""
        at = self.cached.get(rid, 0)
        while not self.tokens[rid]:
            live, before = self.live(beside), self.parts
            if len(live) != len(beside):
                raise CheckError("a decoder ended before the prompt")
            end = self.command("prefill", request_id=rid, **({"request_ids": live, "every": EVERY} if live else {}))
            if (cursor := end.get("cursor")) is not None:
                self.launches[rid].append((cursor - at, self.parts - before))
                at = cursor


def next_turn(batch, name, rid, prompt, ids, at):
    """A turn on the state that this kind of launch left. It must find that state."""
    turn = batch.start("next_" + name, prompt + batch.tokens[rid] + ids.cut(40, at, "prose_4k"), 16)
    batch.prompt(turn)
    batch.drain("verify_step", [turn])
    if not batch.cached[turn]:
        raise CheckError(f"next_{name} found no saved state")


def drive(batch, ids, wide):
    if wide and batch.ready.get("prefill_lane_batch", 0) < 3:
        raise CheckError("this window needs three lanes (ready event)")
    decoders = [batch.start(f"decoder_{i}", ids.cut(260 + 61 * i, 700 * i, "code_5k"), 900, "bypass") for i in range(3)]
    for rid in decoders:
        batch.prompt(rid)
    # Prompts of one lane: a lane batch beside the decoders, or one after the other alone.
    for number, rows in enumerate(GROUPS):
        prompts = [ids.cut(count, 1100 * (3 * number + lane)) for lane, count in enumerate(rows)]
        group = [batch.start(f"lane_{number}_{lane}", prompt, 12) for lane, prompt in enumerate(prompts)]
        if wide:
            before = batch.parts
            batch.command("prefill_batch", request_ids=group, decoders=batch.live(decoders), every=EVERY)
            if batch.parts - before < PASSES:
                raise CheckError(f"{batch.parts - before} decode passes in a lane batch, not {PASSES}")
        else:
            for rid in group:
                batch.prompt(rid)
        batch.drain("verify_step", group)
        for lane, rid in enumerate(group):
            next_turn(batch, f"lane_{number}_{lane}", rid, prompts[lane], ids, 60 * (3 * number + lane))
    # Long prompts. The run with wide=1 saves the state of the launches beside the decoders, the other run that of the
    # launches alone. The second pass over the same prompt uses no cache.
    for number, rows in enumerate(LONG):
        prompt = ids.cut(rows, 500 * number)
        first, second = (decoders, ()) if wide else ((), decoders)
        rid = batch.start(f"long_{number}_{'beside' if wide else 'alone'}", prompt, 24)
        batch.prompt(rid, first)
        batch.drain("verify_step", [rid])
        again = batch.start(f"long_{number}_{'alone' if wide else 'beside'}", prompt, 24, "bypass")
        batch.prompt(again, second)
        batch.drain("verify_step", [again])
        next_turn(batch, f"long_{number}", rid, prompt, ids, 400 + 60 * number)
        beside, alone = (batch.launches[r] for r in ((rid, again) if wide else (again, rid)))
        widest = WIDE if wide else LANE
        if max(r for r, _ in beside) != widest or beside[0][1] < PASSES or max(r for r, _ in alone) != WIDE:
            raise CheckError(f"long_{number}: launches (rows, decode passes) {beside} beside the decoders and {alone} alone")
        print(f"USED long_{number}: launches (rows, decode passes) beside three decoders {beside}, alone {alone}")
    batch.drain("verify_step", decoders)
    batch.check_done()


def exact(args):
    args.lanes, args.deck = 3, "wide"
    ids, run = ref.Ids(args.ids), ref.Run(args, args.out)
    options, start = args.split.split(","), time.monotonic()
    command = ["serve", run.ckpt, "--streams", ref.STREAMS, "--ctx", 40960, "--prefill", ref.CHUNK,
               "--conversation-cache-mib", 4096]
    pipe = subprocess.PIPE
    with run.engine(command, {"CRUCIBLE_INTERLEAVE_CHECK": str(run.out / "rows.check")}, stdin=pipe, stdout=pipe) as proc:
        batch = Batch(proc)
        loaded = time.monotonic() - start
        drive(batch, ids, "wide=1" in options)
        proc.stdin.close()
        proc.wait()
    run.finish(proc)
    own = own_queues(run.log.read_text(errors="replace"))
    if own != ("queues=own" in options):
        raise CheckError(f"the engine log {'has' if own else 'has no'} line about own queues with {args.split}")
    if ("dlanes=2" in options) != (LANED in run.log.read_text(errors="replace")):
        raise CheckError(f"the engine log does not fit {args.split}: `{LANED}`")
    result = {batch.names[rid]: tokens for rid, tokens in batch.tokens.items()}
    (run.out / "result.json").write_text(json.dumps({"split": args.split, "ids": ids.hash, "result": result}))
    print(f"{args.split}: {len(result)} requests, load {loaded:.0f} s, work {time.monotonic() - start - loaded:.0f} s")


def compare(args):
    a, b = (json.loads((path / "result.json").read_text()) for path in (args.a, args.b))
    if a["ids"] != b["ids"] or a["result"].keys() != b["result"].keys():
        raise CheckError("the runs are not comparable")
    bad = [f"{name}: tokens differ from token {ref.first_difference(tokens, b['result'][name])}"
           for name, tokens in a["result"].items() if tokens != b["result"][name]]
    for run in (a, b):
        bad += [f"{run['split']}, long_{i}: other tokens alone than beside decoders" for i in range(len(LONG))
                if run["result"][f"long_{i}_alone"] != run["result"][f"long_{i}_beside"]]
    (ra, ca, xa), (rb, cb, xb) = (interleave_check.load(path / "rows.check") for path in (args.a, args.b))
    # A chunk hash covers the trunk stacks and logits of a launch; its key has the rows, so the launches of 12,288 rows
    # beside decoders meet the same launches alone. The narrow launches exist in one run only, and their rows are
    # compared by the row hashes that follow.
    floor = sum(len(group) for group in GROUPS) + sum(-(-rows // WIDE) for rows in LONG)
    for kind, left, right, least in (("rows", ra, rb, 0.9 * min(len(ra), len(rb))), ("chunks", ca, cb, floor)):
        shared, wrong = interleave_check.compare(left, right)
        print(f"{kind}: {len(left)} and {len(right)}, shared {shared}, different {wrong}")
        if wrong or shared < max(1, least):
            bad.append(f"{kind}: {wrong} differ, {shared} shared of at least {least:.0f}")
    if xa or xb:
        bad.append(f"conflicts within a run: {xa} and {xb}")
    for line in bad:
        print("  " + line)
    print(f"{'FAIL' if bad else 'PASS'} exact: {a['split']} against {b['split']}, {len(a['result'])} requests")
    return 1 if bad else 0


# ---- Clients of a running server

class Ask(threading.Thread):
    """One streamed greedy request. `times`: when each piece of text came. stop(): the client goes away."""

    def __init__(self, args, content, tokens):
        super().__init__(daemon=True)
        self.args, self.content, self.max_tokens = args, content, tokens
        self.text, self.times, self.usage, self.error, self.ended, self.gone = "", [], {}, None, False, False
        self.begin = time.monotonic()
        self.start()

    def stop(self):
        self.gone = True

    def run(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=240)
        try:
            body = {"model": self.args.model, "messages": [{"role": "user", "content": self.content}],
                    "max_tokens": self.max_tokens, "temperature": 0, "stream": True,
                    "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
            connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            reply = connection.getresponse()
            if reply.status != 200:
                raise CheckError(f"HTTP {reply.status} {reply.read(300).decode(errors='replace')}")
            while not self.gone and (line := reply.readline()):
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise CheckError(str(event["error"])[:300])
                self.usage = event.get("usage") or self.usage
                piece = "".join(c.get("delta", {}).get("content") or "" for c in event.get("choices", []))
                if piece:
                    self.text += piece
                    self.times.append(time.monotonic())
            self.ended = not self.gone
        except (OSError, CheckError, http.client.HTTPException, json.JSONDecodeError) as error:
            self.error = repr(error)
        finally:
            connection.close()

    def record(self):
        if self.error or not self.times:
            raise CheckError(f"a request failed: {self.error or 'no text'}")
        return {"ttft_s": round(self.times[0] - self.begin, 2), "s": round(self.times[-1] - self.begin, 2),
                "prompt": self.usage.get("prompt_tokens"), "tokens": self.usage.get("completion_tokens"), "text": self.text}


def text_of(args, name):
    return (args.prompts / f"{name}.txt").read_text()


def ask(args, content, tokens):
    request = Ask(args, content, tokens)
    request.join()
    return request.record()


def eight(args, tokens, salt):
    texts = [f"Run {salt}-{i}.\n\n{text_of(args, name)}" for i, name in
             enumerate(f"cc_{kind}_{n}" for n in range(4) for kind in ("code", "prose"))]
    begin = time.monotonic()
    requests = [Ask(args, text, tokens) for text in texts]
    for request in requests:
        request.join()
    rows = [request.record() for request in requests]
    ttft = sorted(row["ttft_s"] for row in rows)
    total, last = sum(row["tokens"] or 0 for row in rows), max(row["s"] for row in rows)
    print(f"C8 ttft {ttft}, median {statistics.median(ttft):.2f} s, {total / (time.monotonic() - begin):.1f} tok/s with the "
          f"prompts, {total / max(1e-6, last - ttft[-1]):.1f} tok/s over the time after the last first token", flush=True)
    return {"ttft_s": ttft, "wall_tps": total / (time.monotonic() - begin), "texts": [row["text"] for row in rows]}


def queue(args):
    ask(args, text_of(args, "code_5k"), 16)  # first launches of every shape
    source = text_of(args, "code_175k")
    long = ask(args, source[: len(source) * 3 // 5], 48)
    print(f"long prompt: {long['prompt']} tokens, first token after {long['ttft_s']} s", flush=True)
    args.out.write_text(json.dumps({"long": long, "c8": eight(args, 256, "q")}, indent=1))


def copies(args):
    ask(args, text_of(args, "code_5k"), 16)  # first launches of every shape
    source = text_of(args, "code_175k")
    long = ask(args, source[: len(source) * 2 // 5], 48)
    print(f"long prompt: {long['prompt']} tokens, first token after {long['ttft_s']} s", flush=True)
    args.out.write_text(json.dumps({"long": long}, indent=1))


LANED = "split: first decode pass in two lanes"
ASSIGNED = re.compile(r"Assigned SDMA engine to VirtualGPU \S+: mask=(0x[0-9a-f]+), engine_type=(\d), valid_mask=0x3,")


def copy_engines(log):
    """Of each launch of WIDE rows: its seconds and the engines of `out` (the first device-to-host copy, type 1) and of
    `back` (the next host-to-device copy, type 2). valid_mask 0x3 is the card; the integrated GPU has one engine."""
    result, engines, last = [], [], {}
    for line in log.splitlines():
        if found := ASSIGNED.search(line):
            engines.append((int(found[2]), int(found[1], 16)))
        elif line.startswith("crucible_prefill "):
            event = json.loads(line.split(" ", 1)[1])
            seconds = event["elapsed_s"] - last.get(event["request_id"], 0)
            last[event["request_id"]] = event["elapsed_s"]
            if event["chunk_rows"] == WIDE:
                at = next((i for i, (kind, _) in enumerate(engines) if kind == 1), len(engines))
                back = [mask for kind, mask in engines[at + 1:] if kind == 2][:1]
                result.append((seconds, engines[at][1], back[0]) if back else (seconds, 0, 0))
            engines = []
    return result


def copies_verdict(args):
    """The effect needs only the times: `today` has slow launches and copies=own has none. The cause needs the engines that
    HIP names at log level 3. The run of 2026-12-28 has no such line, so it proves the first without the second."""
    cause, slows, wrong = False, {}, False
    _, today = leg_files(args.dir, "today")
    for leg in ("today", "copies"):
        log, data = leg_files(args.dir, leg)
        seen = copy_engines(log.read_text(errors="replace"))
        for seconds, out, back in seen:
            print(f"{leg}: {seconds:.2f} s, out on engine {out:#x}, back on {back:#x}")
        if len(seen) < 4 or any(not out for _, out, _ in seen):
            print(f"{leg}: {len(seen)} launches, or HIP named no engines")
        if len(seen) < 4:
            wrong = True
        fits = all(out and (out == back) == (seconds > SLOW_LAUNCH) for seconds, out, back in seen)
        slow = sum(seconds > SLOW_LAUNCH for seconds, _, _ in seen)
        if leg == "today":
            cause = fits and 0 < slow < len(seen)
        slows[leg] = slow
        if data["long"]["text"] != today["long"]["text"]:
            print(f"{leg}: other greedy tokens than today")
            wrong = True
    print("cause: " + ("PROVED, slow exactly when out and back share an engine" if cause else "NOT PROVED"))
    print("copies=own: " + ("GO" if slows["today"] and not slows["copies"] and not wrong else "NO-GO") +
          f", launches above {SLOW_LAUNCH} s: {slows['today']} today, {slows['copies']} with the key")
    return 1 if wrong else 0


def speed(args):
    ask(args, text_of(args, "code_5k"), 16)
    more = "\n\nThen explain every step again in full detail. Write at least 6000 words and do not stop early."
    users = [Ask(args, f"User {i}.\n\n{text_of(args, name)}{more}", 6000)
             for i, name in enumerate(("cc_code_0", "cc_prose_0", "cc_code_1", "cc_prose_1"))]
    waited = time.monotonic()
    while any(len(user.times) < 20 for user in users):
        if time.monotonic() - waited > 60 or any(user.error or user.ended for user in users):
            raise CheckError(f"the four users did not start: {[(len(u.times), u.error) for u in users]}")
        time.sleep(0.05)
    result = []
    for i in range(2):
        long = Ask(args, f"Question {i}.\n\n{text_of(args, 'prose_31k')}", 16)
        long.join()
        row = long.record()
        end = long.times[0]
        if any(user.error or user.ended for user in users):
            raise CheckError("a user ended before the long prompt: no measure")
        gaps, tokens = [], 0
        for user in users:
            stamps = [t for t in list(user.times) if t <= end]
            before = [t for t in stamps if t <= long.begin][-1:]
            inside = [t for t in stamps if t > long.begin]
            gaps.append(max(b - a for a, b in zip(before + inside, inside + [end])) if inside else end - long.begin)
            tokens += len(inside)
        row |= {"longest_pause_s": round(max(gaps), 3), "pauses_s": [round(g, 3) for g in gaps],
                "pieces_of_users": tokens, "pieces_per_s": round(tokens / row["ttft_s"], 1)}
        result.append(row)
        print(f"long prompt {i}: {row['prompt']} tokens, first token after {row['ttft_s']} s, longest pause of a user "
              f"{row['longest_pause_s']} s, users got {tokens} pieces ({row['pieces_per_s']} a second)", flush=True)
        time.sleep(1)
    for user in users:
        user.stop()
    args.out.write_text(json.dumps(result, indent=1))


def c8(args):
    args.out.write_text(json.dumps([eight(args, 256, f"s{i}") for i in range(2)], indent=1))


# ---- Verdicts from the server logs

def launches(path):
    """{request: [(rows, seconds, rows of the whole prompt)]} from the lines crucible_prefill."""
    found, before = {}, {}
    for line in Path(path).read_text(errors="replace").splitlines():
        if not line.startswith("crucible_prefill {"):
            continue
        row = json.loads(line.split(" ", 1)[1])
        if "chunk_rows" not in row:
            continue
        key = row["request_id"]
        found.setdefault(key, []).append((row["chunk_rows"], row["elapsed_s"] - before.get(key, 0), row["total"]))
        before[key] = row["elapsed_s"]
    return found


def own_queues(log):
    return "has queues of its own on the card, stream priority -" in log


def leg_files(folder, leg):
    log = folder / f"{leg}.srv.log"
    data = folder / f"{leg}.json"
    if not log.is_file() or not data.is_file():
        raise CheckError(f"no complete leg {leg} in {folder}")
    return log, json.loads(data.read_text())


def queue_verdict(args):
    legs = [p.name.removesuffix(".json") for p in sorted(args.dir.glob("*.json"))]
    _, today = leg_files(args.dir, "today")
    slow_today, wrong = False, False
    for leg in sorted(legs, key=lambda name: name != "today"):
        log, data = leg_files(args.dir, leg)
        times = [round(s, 2) for rows in launches(log).values() for n, s, _ in rows if n == WIDE]
        facts, bad = [], []
        if len(times) < 8:
            bad.append(f"only {len(times)} launches of {WIDE} rows")
        if own_queues(log.read_text(errors="replace")) != (leg == "own"):
            bad.append("NOT PROVED: the line about own queues " + ("is missing" if leg == "own" else "should not be there"))
        seen = args.dir / f"{leg}.env"
        env = "GPU_MAX_HW_QUEUES=8" in (seen.read_text() if seen.is_file() else "")
        if env != (leg == "env"):
            bad.append("NOT PROVED: GPU_MAX_HW_QUEUES=8 " + ("did not reach the engine" if leg == "env" else "is set"))
        same = data["long"]["text"] == today["long"]["text"] and data["c8"]["texts"] == today["c8"]["texts"]
        if not same:
            bad.append("other greedy tokens than today")
        slow = [t for t in times if t > SLOW_LAUNCH]
        vram = args.dir / f"{leg}.vram"
        facts.append(f"{len(times)} launches of {WIDE} rows, longest {max(times, default=0)} s, {len(slow)} above {SLOW_LAUNCH} s")
        facts.append(f"card memory at most {vram.read_text().strip() if vram.is_file() else '?'} MiB")
        if leg == "today":
            slow_today = bool(slow)
            state = "BAD" if bad else "slow mode seen" if slow else "no slow launch in this start"
        else:
            state = "NO-GO" if bad or slow else "GO" if slow_today else "no slow launch, but none today either: no proof"
        wrong |= bool(bad)
        print(f"{leg}: {state}. " + ", ".join(facts + bad))
    print("NOT OK" if wrong else "CHECKS OK")
    return 1 if wrong else 0


def speed_verdict(args):
    rows, bad = {}, []
    for leg in ("narrow", "wide"):
        log, data = leg_files(args.dir, leg)
        rows[leg] = data
        longs = [r for r in launches(log).values() if r[0][2] > 20000]
        sizes = sorted({n for r in longs for n, _, _ in r}, reverse=True)
        print(f"{leg}: launches of the long prompts {sizes}")
        if len(longs) != len(data) or any(row["pieces_of_users"] == 0 for row in data):
            bad.append(f"NOT PROVED: {leg} has {len(longs)} long prompts in the log, or users without text beside them")
        elif leg == "wide" and any(r[0][0] != WIDE for r in longs):
            bad.append(f"NOT PROVED: no launch of {WIDE} rows beside the users with wide=1")
        elif leg == "narrow" and sizes[0] > LANE:
            bad.append(f"a launch of {sizes[0]} rows beside the users without wide=1")
    for i, (a, b) in enumerate(zip(rows["narrow"], rows["wide"])):
        if a["text"] != b["text"]:
            bad.append(f"long prompt {i}: other greedy tokens with wide=1")
        for name in ("ttft_s", "longest_pause_s", "pieces_per_s"):
            print(f"long prompt {i}, {name}: {a[name]} without, {b[name]} with wide=1")
    print("\n".join(bad) + "\nNOT OK" if bad else "CHECKS OK, wide=1 was used")
    return 1 if bad else 0


def sched_proof(args):
    """Lines of the burst package. C8 has no short follow-up behind a long prompt, so it shows bit 0 only."""
    groups = [json.loads(line.split(" ", 1)[1]) for line in Path(args.log).read_text(errors="replace").splitlines()
              if line.startswith("crucible_sched {")]
    batches = [len(g["request_ids"]) for g in groups if g.get("op") == "lane_batch"]
    used = any(n == 3 for n in batches)
    ok = used == bool(args.sched & 1)
    print(f"{'PROVED' if ok else 'NOT PROVED'} sched={args.sched}: lane batches of {batches} prompts by the scheduler"
          + ("; bit 1 (short follow-ups) is not part of C8" if args.sched & 2 else ""))
    return 0 if ok else 1


def mu_verdict(args):
    """GO: nothing gets worse by more than 5 %, and the aim is met. With the gather (sched=1 or 3) the aim is 15 % off the
    median first token of eight users. Decode lanes: 5 % more code tok/s for one user, because one text says less than the
    window lanes-speed, which asks for 8 %. copies=own: 10 % off the median first token, and no slow launch. Else that time
    does not change, and the aim is half the slowest follow-up."""
    new = set(args.new.split(","))
    if {"sched=1", "sched=3"} & new:
        aim, most = "C8 median first token, s", 0.85
    elif "dlanes=2" in new:
        aim, most = "C1 code tok/s", 1 / 1.05
    elif "copies=own" in new:
        aim, most = "C8 median first token, s", 0.9
    else:
        aim, most = "slowest follow-up of the stress, s", 0.5
    base_keys = set(args.base.split(","))
    keys = {"base": base_keys, "new": base_keys | set(args.new.split(","))}
    bad, worse, sides = [], [], {"base": [], "new": []}
    for path in sorted(args.dir.glob("*.json")):
        log, data = leg_files(args.dir, path.stem)
        side = "new" if path.stem.startswith("new") else "base"
        text, said = log.read_text(errors="replace"), (args.dir / f"{path.stem}.txt").read_text()
        eight = [data["c8_0"], data["c8_1"]]
        if any(run["errors"] for run in eight) or data["code_5k"]["err"] or data["prose_4k"]["err"]:
            bad.append(f"{path.stem}: a request failed")
        gathered = any(line.startswith("crucible_sched ") and "lane_batch" in line for line in text.splitlines())
        for what, wanted, seen in (("line about own queues", {"queues=own"}, own_queues(text)),
                                   ("line about decode lanes", {"dlanes=2"}, LANED in text),
                                   ("line about wide launches", {"wide=1"}, "(wide=1)" in text),
                                   ("gathered lane batch", {"sched=1", "sched=3"}, gathered)):
            if seen != bool(wanted & keys[side]):
                bad.append(f"NOT PROVED: {path.stem} has {'a' if seen else 'no'} {what} in its log")
        times = [s for rows in launches(log).values() for n, s, _ in rows if n == WIDE]
        slow = sum(s > SLOW_LAUNCH for s in times)
        if "copies=own" in keys[side] and slow:
            worse.append(f"{path.stem} has {slow} launches above {SLOW_LAUNCH} s with copies=own")
        waits = [float(s) for s in re.findall(r"turn 1 OK .*?'ttft': ([\d.]+)", said)]
        sides[side].append({
            "C1 code tok/s": data["code_5k"]["decode_tps"], "C1 prose tok/s": data["prose_4k"]["decode_tps"],
            "C8 decode tok/s": statistics.mean(run["agg_decode_tps"] for run in eight),
            "C8 wall tok/s": statistics.mean(run["agg_tps_wall"] for run in eight),
            "C8 median first token, s": statistics.mean(run["median_ttft"] for run in eight),
            "C8 last first token, s": statistics.mean(run["max_ttft"] for run in eight)}
            | ({"slowest follow-up of the stress, s": max(waits)} if waits else {}))
        middle = statistics.median(times) if times else 0  # a first launch counts from the arrival of its prompt
        print(f"{path.stem}: {len(times)} launches of {WIDE} rows, median {middle:.2f} s, {slow} above {SLOW_LAUNCH} s")
    if not all(sides.values()):
        raise CheckError("the verdict needs a leg of each side")
    worse += [] if aim in sides["base"][0] | sides["new"][0] else [f"{aim}: not measured, run base+ and new+"]
    for name in sides["base"][0] | sides["new"][0]:
        a, b = ([leg[name] for leg in sides[side] if name in leg] for side in ("base", "new"))
        if not a or not b:
            continue
        a, b = statistics.mean(a), statistics.mean(b)
        print(f"{name}: {a:.2f} without, {b:.2f} with {args.new} ({100 * (b / a - 1):+.1f} %)")
        if name == aim:
            if name.endswith("tok/s"):
                worse += [f"{name} gains less than {1 / most - 1:.0%}"] if b * most < a else []
            else:
                worse += [f"{name} is above {most} of the time without"] if b > most * a else []
        elif b < 0.95 * a if name.endswith("tok/s") else b > max(1.05 * a, a + 0.5):
            worse.append(name + " is worse")
    print(f"{len(sides['base'])} legs without, {len(sides['new'])} with the keys")
    print("\n".join(bad + ["NOT OK"]) if bad else "NO-GO: " + ", ".join(worse) if worse else "GO")
    return 1 if bad else 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("exact")
    p.add_argument("out", type=Path)
    for name in ("split", "bin", "ckpt", "ids"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--limit", type=float, default=250)
    p = sub.add_parser("compare")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    for name in ("queue", "copies", "speed", "c8"):
        p = sub.add_parser(name)
        p.add_argument("out", type=Path)
        p.add_argument("--port", type=int, required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--prompts", type=Path, required=True)
    for name in ("queue-verdict", "copies-verdict", "speed-verdict"):
        sub.add_parser(name).add_argument("dir", type=Path)
    p = sub.add_parser("mu-verdict")
    p.add_argument("dir", type=Path)
    p.add_argument("--new", required=True)
    p.add_argument("--base", default="", help="more keys that every leg has")
    p = sub.add_parser("sched-proof")
    p.add_argument("log")
    p.add_argument("--sched", type=int, choices=(1, 2, 3), required=True)
    args = parser.parse_args(argv)
    # The engine has a session of its own. The time limit of a window signals this process too, which must end it.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    commands = {"exact": exact, "compare": compare, "queue": queue, "speed": speed, "c8": c8,
                "queue-verdict": queue_verdict, "copies": copies, "copies-verdict": copies_verdict, "speed-verdict": speed_verdict, "sched-proof": sched_proof, "mu-verdict": mu_verdict}
    try:
        return commands[args.command](args) or 0
    except (CheckError, OSError, json.JSONDecodeError) as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
