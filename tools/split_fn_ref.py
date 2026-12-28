#!/usr/bin/env python3
"""Runs, stores and compares the Flash-Next split checks (CRUCIBLE_SPLIT).

  split_fn_ref.py ids OUT --ckpt CKPT --prompts DIR
      token ids of the prompts, once (needs the Python package tokenizers)
  split_fn_ref.py run DECK OUT --bin B --ckpt C --ids IDS [--split OPTIONS] [--lanes N] [--limit S] [--tag T]
      one deck in one engine process. Without --split it is the integrated engine.
  split_fn_ref.py ref DECK REFS (the same options, no --split)
      the integrated run, stored under REFS by its key; kept when the key is already there. Prints its directory.
  split_fn_ref.py compare A B [--report]
      byte for byte: tokens, logits, state, and the hashes of CRUCIBLE_INTERLEAVE_CHECK. Exit 1 on a difference.
      --report prints the size of the logit differences instead and always exits 0 (two kinds of GPU may round
      differently: the card against the integrated engine).
  split_fn_ref.py speed OUT [--gate]     the numbers of deck "full"; --gate exits 1 when a final gate fails
  split_fn_ref.py refusals --bin B --ckpt C   the start must refuse every switch that the split does not support

Decks:
  gen    truncated or full model, one `gen --jobs` load: small passes of 1 to 8 rows, prompts of 300 to 9,000 rows
         with every tail that changes the path, MTP decode. Logits, tokens and state.
  serve  the batch protocol of one `serve --streams 8`: packed passes of 1 to 32 rows, eight streams, a prompt
         interleaved with decoders. Row and chunk hashes.
  batch  the same without the hashes, which turn off the batched prefill and the pruned last layer. Tokens only.
  lanes  prompts of 1,025 to 4,096 rows, alone and beside decoders: one lane batch for each group when the engine
         offers it, else one prompt after the other (--solo). Row and chunk hashes.
  lanes-plain  the same without the hashes, with the pruned last layer. Tokens only.
  full   speed: one stream of code and prose (512 tokens), a 31K prompt, eight streams.

The reference has the launch rows of the split (lanes * 4,096), so both sides cut a prompt into the same launches.
Standard library only.
"""
import argparse
import array
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interleave_check  # noqa: E402

CHUNK = 4096  # prefill rows, the rows of one lane
STREAMS = 8
# The switches of the production entry that the split accepts. The integrated side gets the same.
SWITCHES = {"CRUCIBLE_PLE_HOST": "1", "CRUCIBLE_PLE_FETCH": "1", "CRUCIBLE_COMPACT_STATE": "1",
            "CRUCIBLE_DRAFT_HEAD": "q2", "CRUCIBLE_DRAFT_CHAIN": "hc8"}
# What Engine::SetSplitSwitches refuses: a value, and the text that the message must contain.
REFUSED = {"CRUCIBLE_EXACT": ("1", "CRUCIBLE_EXACT=1"), "CRUCIBLE_ABLATE": ("1", "CRUCIBLE_ABLATE"),
           "CRUCIBLE_LOOP_ADAPTER": ("/nonexistent", "CRUCIBLE_LOOP_ADAPTER"),
           "CRUCIBLE_MOE_TOP_K": ("10", "CRUCIBLE_MOE_TOP_K"),
           "CRUCIBLE_UMA_OVERLAP": ("1", "CRUCIBLE_UMA_OVERLAP=1"),
           "CRUCIBLE_DRAFT_CHAIN": ("hc8,lead", "CRUCIBLE_DRAFT_CHAIN=lead"),
           "CRUCIBLE_PLE_HOST": ("0", "CRUCIBLE_PLE_HOST=0"), "CRUCIBLE_LOOKAHEAD": ("2", "CRUCIBLE_LOOKAHEAD"),
           "CRUCIBLE_PF_LAUNCH_ROWS": ("4096", "CRUCIBLE_PF_LAUNCH_ROWS"),
           "CRUCIBLE_PF_TILES": ("1", "CRUCIBLE_PF_TILES"), "CRUCIBLE_PF_PAD_H": ("0", "CRUCIBLE_PF_PAD_H=0"),
           "CRUCIBLE_PF_EXACT_SPLIT": ("1", "CRUCIBLE_PF_EXACT_SPLIT"),
           "CRUCIBLE_SPLIT": ("loopback,local=99", "local=N above the number of layers")}
GATE_CODE, GATE_PREFILL = 108.0, 2484.0
PROMPTS = ["code_5k", "prose_4k", "prose_31k"] + [f"cc_{kind}_{i}" for i in range(4) for kind in ("code", "prose")]


class CheckError(Exception):
    pass


def sha(data):
    return hashlib.sha256(data).hexdigest()


# ---- Prompts

def write_ids(args):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{args.ckpt}/tokenizer.json")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in PROMPTS:
        text = (args.prompts / f"{name}.txt").read_text()
        # The chat template with thinking off, as the speed test of the server sends it.
        chat = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = tok.encode(chat, add_special_tokens=False).ids
        (args.out / f"{name}.ids").write_text(",".join(map(str, ids)))
        print(f"{name}: {len(ids)} tokens")


class Ids:
    def __init__(self, root):
        self.root = Path(root)
        self.hash = sha(b"".join(name.encode() + b"\0" + self._raw(name) for name in PROMPTS))

    def _raw(self, name):
        path = self.root / f"{name}.ids"
        if not path.is_file():
            raise CheckError(f"no prompt ids {path}: run `split_fn_ref.py ids` first")
        return path.read_bytes()

    def prompt(self, name):
        return [int(x) for x in self._raw(name).split(b",")]

    def cut(self, rows, at=0, name="prose_31k"):
        ids = self.prompt(name)[at:at + rows]
        if len(ids) != rows:
            raise CheckError(f"{name} has no {rows} tokens from {at}")
        return ids


# ---- Decks

def gen_cases(ids):
    """(name, ids, options). The schedule cases run small passes (fN) and bulk chunks of exactly N rows."""
    cases = []
    for rows in (1, 3, 5, 6, 8):
        cases.append((f"rows_{rows}", ids.cut(8 + 3 * rows, 100 * rows),
                      ["--spec", "0", "--n", "4", "--debug-schedule", f"f8,f{rows},f{rows},f{rows}",
                       "--debug-state-at", str(8 + 2 * rows), "@state", "@steps"]))
    cases.append(("mixed", ids.cut(512 + 8 + 4096 + 3 + 700, 40),
                  ["--spec", "0", "--n", "2", "--debug-schedule", "512!,f8,4096,f3,700", "--debug-state-at", "4619",
                   "@state", "@steps"]))
    # 300: one short lane. +1, +7, +8: the tail is a pass of small rows. +9: a lane of 9 rows. 9,000: a full launch
    # and a second one. 5,000 and 8,201: a short second lane, and a tail behind two full lanes.
    for rows in (300, 4096, 4097, 4103, 4104, 4105, 5000, 8192, 8201, 9000):
        cases.append((f"prompt_{rows}", ids.cut(rows, rows % 97), ["--spec", "0", "--n", "3", "@state", "@logits"]))
    for name, rows in (("code_5k", 600), ("prose_4k", 3900), ("code_5k", 4900)):
        cases.append((f"mtp_{name}_{rows}", ids.cut(rows, 0, name), ["--spec", "7", "--n", "96", "@state", "@logits"]))
    # The first prompt again: a state that a longer prompt left behind would show here.
    cases.append(("prompt_300_again", ids.cut(300, 300 % 97), ["--spec", "0", "--n", "3", "@state", "@logits"]))
    return cases


def run_gen(run, ids):
    out, jobs, cases = run.out, [], gen_cases(ids)
    for kind in ("ids", "logs", "logits", "state"):
        (out / kind).mkdir()
    for name, tokens, options in cases:
        (out / "ids" / name).write_text(",".join(map(str, tokens)))
        args = ["--ids-file", out / "ids" / name, "--ctx", 16384, "--prefill", CHUNK]
        for option in options:
            if option == "@state":
                (out / "state" / name).mkdir()
                args += ["--dump-state", out / "state" / name]
            elif option in ("@logits", "@steps"):
                args += ["--dump-logits" if option == "@logits" else "--dump-step-logits", out / "logits" / name]
            else:
                args.append(option)
        jobs.append(json.dumps({"args": [str(a) for a in args], "stdout": str(out / "logs" / f"{name}.out"),
                                "stderr": str(out / "logs" / f"{name}.err")}))
    (out / "jobs.jsonl").write_text("\n".join(jobs) + "\n")
    with (out / "jobs.out").open("w") as log, run.engine(["gen", run.ckpt, "--jobs", out / "jobs.jsonl"],
                                                          stdout=log) as proc:
        proc.wait()
    run.finish(proc)
    result = {}
    for name, _, options in cases:
        text = (out / "logs" / f"{name}.out").read_text()
        line = re.search(r"^ids:([ \d]*)$", text, re.M)
        if not line:
            raise CheckError(f"{name}: no tokens in {out}/logs/{name}.out")
        case = {"tokens": [int(x) for x in line[1].split()], "files": {}}
        logits = out / "logits" / name
        case["files"]["logits"] = sha(logits.read_bytes())
        if not finite(logits):
            raise CheckError(f"{name}: a logit is not finite")
        state = sorted(p for p in (out / "state" / name).rglob("*") if p.is_file())
        if not state:
            raise CheckError(f"{name}: no state files")
        for path in state:
            case["files"]["state/" + str(path.relative_to(out / "state" / name))] = sha(path.read_bytes())
        result[name] = case
    shutil.rmtree(out / "state")  # large, and the hashes name the first file that differs
    a, b = result["prompt_300"], result["prompt_300_again"]
    if a != b:
        raise CheckError("prompt_300 gives other bytes after the longer prompts: a request leaves state behind")
    return result


class Batch:
    """The batch protocol of `crucible serve --streams N` on stdin and stdout, one command at a time."""

    def __init__(self, proc):
        self.proc = proc
        self.tokens, self.done, self.ops, self.names, self.first = {}, {}, [], {}, {}
        self.ready = self._read()
        if self.ready.get("event") != "ready":
            raise CheckError(f"the engine did not start: {self.ready}")

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise CheckError("the engine ended before the end of a command")
        event = json.loads(line)
        if event.get("event") in ("error", "admission_refused", "paused"):
            raise CheckError(f"engine: {event}")
        return event

    def command(self, op, **fields):
        self.proc.stdin.write(json.dumps({"op": op, **fields}) + "\n")
        self.proc.stdin.flush()
        while True:
            event = self._read()
            kind = event["event"]
            if kind == "batch_end":
                self.ops.append((op, len(fields.get("request_ids", [0])), event.get("engine_s")))
                return event
            if kind == "token":
                self.first.setdefault(event["request_id"], time.monotonic())
                self.tokens[event["request_id"]].append(event["id"])
            elif kind == "done":
                self.done[event["request_id"]] = event

    def open(self, name, ids, tokens, spec):
        rid = len(self.names) + 1
        self.names[rid], self.tokens[rid] = name, []
        self.command("open", request_id=rid,
                     request={"ids": ids, "max_tokens": tokens, "spec": spec, "draft_head": "64k", "draft_q": 0.3,
                              "draft_adapt": 0, "stop_ids": [], "temperature": 0, "cache_control": "bypass"})
        return rid

    def prefill(self, rid, beside=(), every=2):
        """The whole prompt, one launch per command. `beside`: requests that decode between the layers."""
        while not self.tokens[rid]:
            live = [r for r in beside if r not in self.done]
            self.command("prefill", request_id=rid, **({"request_ids": live, "every": every} if live else {}))

    def live(self, rids):
        return [r for r in rids if r not in self.done]

    def drain(self, op, rids):
        while self.live(rids):
            self.command(op, request_ids=self.live(rids))

    def check_done(self):
        # A finished request has left its slot, so none of them needs a close.
        for rid, name in self.names.items():
            if rid not in self.done or self.done[rid]["completion_tokens"] != len(self.tokens[rid]):
                raise CheckError(f"{name}: the request did not finish, or token events are missing")


def drive_serve(batch, ids, prefill_batch):
    # Packed passes of 1, 3, 5, 6 and 8 rows: one row for each plain request.
    plain = [batch.open(f"plain_{i}", ids.cut(200 + 37 * i, 500 * i), 24, 0) for i in range(STREAMS)]
    if prefill_batch:
        if not batch.ready.get("prefill_batch"):
            raise CheckError("this engine has no batched prefill (ready event)")
        batch.command("prefill_batch", request_ids=plain)
    for rid in plain:
        batch.prefill(rid)
    for rows in (1, 3, 5, 6, 8):
        batch.command("step", request_ids=plain[:rows])
    batch.drain("step", plain)
    # Verify passes of eight streams with drafts, up to 32 rows, while a long prompt runs in between.
    spec = [batch.open(f"spec_{i}", ids.cut(260 + 61 * i, 700 * i, "code_5k"), 48, 7) for i in range(STREAMS - 1)]
    if prefill_batch:
        batch.command("prefill_batch", request_ids=spec)
    for rid in spec:
        batch.prefill(rid)
    for _ in range(4):
        batch.command("verify_step", request_ids=batch.live(spec))
    long = batch.open("long", ids.cut(9000, 11), 16, 7)
    batch.prefill(long, beside=spec)
    batch.drain("verify_step", spec + [long])
    # One stream alone takes the solo step.
    solo = batch.open("solo", ids.cut(900, 4000), 32, 7)
    batch.prefill(solo)
    while batch.live([solo]):
        batch.command("spec_step", request_id=solo)
    batch.check_done()


# Prompt lengths of the lane batches: unequal, one chunk, one row above a packed prompt, and tails of 1 to 72 rows.
LANE_GROUPS = ((3008, 3008, 3008), (4096, 1025, 2500), (3003, 4095, 1100), (2049, 1500))


def drive_lanes(batch, ids, solo):
    lanes = 0 if solo else batch.ready.get("prefill_lane_batch", 0)
    if not solo and lanes < 2:
        raise CheckError("this engine has no lane batch (ready event); the solo run takes --solo")
    decoders, at = [], 0
    for beside in (False, True):
        if beside:
            decoders = [batch.open(f"decoder_{i}", ids.cut(260 + 61 * i, 700 * i, "code_5k"), 600, 7) for i in range(3)]
            for rid in decoders:
                batch.prefill(rid)
        for number, rows in enumerate(LANE_GROUPS):
            group = []
            for lane, count in enumerate(rows):
                # One prompt of a group ends with its first token.
                tokens = 1 if (number, lane) == (1, 0) else 12
                group.append(batch.open(f"lane_{int(beside)}_{number}_{lane}", ids.cut(count, at), tokens, 7))
                at += 1100
            live = batch.live(decoders)
            if beside and len(live) != len(decoders):
                raise CheckError("a decoder ended before the last lane batch")
            if solo:
                for rid in group:
                    batch.prefill(rid, beside=live, every=8)
            else:
                for i in range(0, len(group), lanes):
                    batch.command("prefill_batch", request_ids=group[i:i + lanes],
                                  **({"decoders": live, "every": 8} if live else {}))
            batch.drain("verify_step", group)
    batch.drain("verify_step", decoders)
    batch.check_done()


def run_serve(run, ids, args):
    hashes = args.deck in ("serve", "lanes")
    env = {"CRUCIBLE_INTERLEAVE_CHECK": str(run.out / "rows.check")} if hashes else {}
    with run.serve(16384, env) as proc:
        batch = Batch(proc)
        if args.deck.startswith("lanes"):
            drive_lanes(batch, ids, args.solo)
        else:
            drive_serve(batch, ids, prefill_batch=not hashes)
        proc.stdin.close()
        proc.wait()
    run.finish(proc)
    if hashes:
        rows, chunks, conflicts = interleave_check.load(run.out / "rows.check")
        if conflicts or not rows or not chunks:
            raise CheckError(f"{conflicts} conflicts within one run, {len(rows)} rows, {len(chunks)} chunks")
        print(f"hashes: {len(rows)} rows, {len(chunks)} chunks, no conflict within the run")
    return {batch.names[rid]: {"tokens": tokens} for rid, tokens in batch.tokens.items()}


def run_full(run, ids):
    speed = {}
    with run.serve(40960, {}) as proc:
        batch = Batch(proc)

        def one(name, prompt, tokens):
            rid = batch.open(name, prompt, tokens, 7)
            start = time.monotonic()
            batch.prefill(rid)
            while batch.live([rid]):
                batch.command("spec_step", request_id=rid)
            end, first, count = time.monotonic(), batch.first[rid], len(batch.tokens[rid])
            done = batch.done[rid]
            return {"prompt": len(prompt), "tokens": count, "ttft_s": first - start,
                    "decode_tps": (count - 1) / (end - first), "prefill_tps": len(prompt) / (first - start),
                    "steps": done.get("spec_steps"), "accepted": done.get("draft_accepted")}

        one("warm", ids.cut(4500, 9), 64)  # page faults, first launches of every shape
        speed["code"] = one("code", ids.prompt("code_5k"), 512)
        speed["prose"] = one("prose", ids.prompt("prose_4k"), 512)
        for i in range(2):
            speed[f"prefill_31k_{i}"] = one(f"prefill_{i}", ids.prompt("prose_31k"), 8)
        names = [name for name in PROMPTS if name.startswith("cc_")]
        start = time.monotonic()
        rids = [batch.open(name, ids.prompt(name), 512, 7) for name in names]
        for i, rid in enumerate(rids):
            batch.prefill(rid, beside=rids[:i], every=5)
        begin = time.monotonic()
        before = sum(len(batch.tokens[r]) for r in rids)
        batch.drain("verify_step", rids)
        end = time.monotonic()
        total = sum(len(batch.tokens[r]) for r in rids)
        speed["c8"] = {"tokens": total, "decode_tps": (total - before) / (end - begin), "wall_tps": total / (end - start)}
        batch.check_done()
        proc.stdin.close()
        proc.wait()
    run.finish(proc)
    result = {batch.names[rid]: {"tokens": tokens} for rid, tokens in batch.tokens.items()}
    result["speed"] = speed
    return result


# ---- One engine process

class Run:
    def __init__(self, args, out):
        self.bin, self.ckpt, self.split, self.out = Path(args.bin).resolve(), Path(args.ckpt), args.split, out
        self.limit, self.lanes = args.limit, args.lanes
        self.log = out / "engine.err"
        self.expired = False
        if out.exists():
            raise CheckError(f"{out} exists already")
        out.mkdir(parents=True)

    def env(self, extra):
        # CRUCIBLE_FN_LOAD passes: it says how the weights are read, never what is loaded, and saves a minute a start.
        env = {k: v for k, v in os.environ.items() if k == "CRUCIBLE_FN_LOAD" or
               not k.startswith("CRUCIBLE_") and k not in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
        env |= SWITCHES | extra
        if self.split:
            env["CRUCIBLE_SPLIT"] = split_value(self.split, self.lanes, self.out)
            env["HIP_VISIBLE_DEVICES"] = "0" if self.split.startswith("loopback") else "1,0"
        else:
            env["CRUCIBLE_PF_LAUNCH_ROWS"] = str(self.lanes * CHUNK)
            env["HIP_VISIBLE_DEVICES"] = "0"
        return env

    def engine(self, command, extra=None, **pipes):
        run = self

        class Process:
            def __enter__(self):
                with run.log.open("w") as log:
                    self.proc = subprocess.Popen([str(run.bin), *map(str, command)], env=run.env(extra or {}),
                                                 text=True, stderr=log, start_new_session=True, **pipes)
                self.timer = threading.Timer(run.limit, self.expire)
                self.timer.start()
                return self.proc

            def expire(self):
                run.expired = True
                self.kill()

            def kill(self):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            def __exit__(self, kind, error, trace):
                self.timer.cancel()
                if self.proc.poll() is None:
                    self.kill()
                    self.proc.wait()
                for pipe in (self.proc.stdin, self.proc.stdout):
                    if pipe and not pipe.closed:
                        try:
                            pipe.close()
                        except BrokenPipeError:
                            pass  # an engine that died leaves the last command in the buffer
                if error and run.expired:
                    raise CheckError(f"time limit of {run.limit:.0f} s") from error
                return False

        return Process()

    def serve(self, ctx, extra):
        return self.engine(["serve", self.ckpt, "--streams", STREAMS, "--ctx", ctx, "--prefill", CHUNK,
                            "--conversation-cache-mib", 0], extra, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def finish(self, proc):
        """The process must have ended well, and in the mode that was asked for."""
        text = self.log.read_text(errors="replace")
        if self.expired:
            raise CheckError(f"time limit of {self.limit:.0f} s")
        if proc.returncode:
            raise CheckError(f"the engine ended with {proc.returncode}")
        started = re.search(r"^split: dense on .*$", text, re.M)
        if bool(started) != bool(self.split):
            raise CheckError("CRUCIBLE_SPLIT is set, but the engine did not start the split" if self.split else
                             "the reference ran in split mode")
        if started:
            print(started[0])
            serial = "serial" in self.split.split(",")
            if ("serial" in started[0]) != serial:
                raise CheckError("the start line and the option `serial` differ")


def split_value(options, lanes, out):
    parts = [p for p in options.split(",") if p]
    if parts[0] not in ("1", "loopback") or any(p.startswith(("chunks=", "trace=")) for p in parts):
        raise CheckError("--split takes 1|loopback[,serial][,local=N][,timeout=MS]; --lanes sets the lanes")
    return ",".join(parts + [f"chunks={lanes}", f"trace={out / 'trace.txt'}"])


def trace_summary(path):
    """Waits of the receives by channel and direction. fn_decode back: the card waits for y."""
    waits, dropped = {}, 0
    if not path.is_file():
        return {}, 0
    for line in path.read_text().splitlines():
        parts = line.split()
        if line.startswith("#"):
            dropped += int(parts[1]) if "not recorded" in line else 0
        else:
            waits.setdefault(f"{parts[0]} {parts[1]}", []).append(float(parts[4]))
    table = {}
    for key, values in waits.items():
        values.sort()
        table[key] = {"receives": len(values), "sum_ms": sum(values) / 1e3, "p50_us": values[len(values) // 2],
                      "p99_us": values[min(len(values) - 1, len(values) * 99 // 100)], "max_us": values[-1]}
    return table, dropped


# ---- Keys

def manifest_hash(ckpt):
    """Config, tensor index, and the name and size of every weight file. Not the weights: 90 GB take minutes."""
    ckpt = Path(ckpt)
    parts = [f"{p.name} {p.stat().st_size}" for p in sorted(ckpt.glob("*.safetensors"))]
    if not parts:
        raise CheckError(f"no weights in {ckpt}")
    parts += [f"{p.name} {sha(p.read_bytes())}" for p in sorted(ckpt.glob("*.json"))]
    return sha("\n".join(parts).encode())


def deck_hash(deck, ids):
    if deck == "gen":
        body = json.dumps([[name, options, sha(json.dumps(tokens).encode())] for name, tokens, options in gen_cases(ids)])
        return sha(body.encode())
    source = [Batch, {"full": run_full, "lanes": drive_lanes, "lanes-plain": drive_lanes}.get(deck, drive_serve)]
    return sha("\n".join([deck, *map(inspect.getsource, source)]).encode())


def make_key(args, ids):
    """All that the output of the integrated engine depends on. The split run carries the same key."""
    return {"engine": args.tag, "model": manifest_hash(args.ckpt), "switches": SWITCHES, "lanes": args.lanes,
            "deck": args.deck, "cases": deck_hash(args.deck, ids), "ids": ids.hash}


def run_deck(args, out):
    ids = Ids(args.ids)
    key = make_key(args, ids)
    run = Run(args, out)
    start = time.monotonic()
    try:
        if args.deck == "gen":
            result = run_gen(run, ids)
        elif args.deck == "full":
            result = run_full(run, ids)
        else:
            result = run_serve(run, ids, args)
    except (CheckError, json.JSONDecodeError, OSError) as error:
        tail = run.log.read_text(errors="replace").splitlines()[-15:] if run.log.exists() else []
        reason = f"time limit of {run.limit:.0f} s" if run.expired else str(error)
        raise CheckError("\n  ".join([f"{args.deck}: {reason}; the end of {run.log}:", *tail])) from error
    record = {"key": key, "split": args.split, "binary": sha(run.bin.read_bytes()),
              "seconds": round(time.monotonic() - start, 1), "result": result}
    waits, dropped = trace_summary(out / "trace.txt")
    if waits:
        record["waits"] = waits
        for name, row in waits.items():
            print(f"waits {name}: " + ", ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}"
                                                for k, v in row.items()))
    if dropped:
        print(f"waits: {dropped} receives not recorded")
    partial = out / "result.json.new"
    partial.write_text(json.dumps(record, indent=1))
    partial.rename(out / "result.json")  # a directory with this file holds a complete run
    print(f"{args.deck} {args.split or 'integrated'}: {len(result)} cases in {record['seconds']} s, {out}")
    return record


def reference(args):
    key = make_key(args, Ids(args.ids))
    name = f"{args.deck}-{args.lanes}-{sha(json.dumps(key, sort_keys=True).encode())[:12]}"
    home = args.out / name
    if not (home / "result.json").is_file():
        work = args.out / f"{name}.run"
        for old in (work, home):
            shutil.rmtree(old, ignore_errors=True)
        run_deck(args, work)
        work.rename(home)
    else:
        print(f"reference kept, captured by binary {load(home)['binary'][:12]}")
    print(home)


# ---- Compare

def load(path):
    file = Path(path) / "result.json"
    if not file.is_file():
        raise CheckError(f"{path} holds no complete run")
    return json.loads(file.read_text())


def floats(path):
    values = array.array("f")
    values.frombytes(Path(path).read_bytes())
    return values


def finite(path):
    return all(map(math.isfinite, floats(path)))


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def compare(args):
    a, b = load(args.a), load(args.b)
    if a["key"] != b["key"]:
        names = [k for k in a["key"] if a["key"][k] != b["key"].get(k)]
        raise CheckError(f"the runs are not comparable, other {', '.join(names)}")
    deck, bad, worst, checked = a["key"]["deck"], [], 0.0, 0
    for name in a["result"]:
        x, y = a["result"][name], b["result"][name]
        if name == "speed":
            continue
        checked += 1
        if x["tokens"] != y["tokens"]:
            bad.append(f"{name}: tokens differ from token {first_difference(x['tokens'], y['tokens'])}")
        files = [f for f in x.get("files", {}) if x["files"][f] != y["files"].get(f)]
        files += [f for f in y.get("files", {}) if f not in x["files"]]
        if files:
            bad.append(f"{name}: {len(files)} of {len(x['files'])} files differ: {', '.join(files[:6])}")
        if "logits" in files:
            p, q = floats(Path(args.a) / "logits" / name), floats(Path(args.b) / "logits" / name)
            gap = max((abs(u - v) for u, v in zip(p, q)), default=0.0)
            worst = max(worst, gap)
            bad.append(f"{name}: largest logit difference {gap:.4g}" + (", other length" if len(p) != len(q) else ""))
    if deck in ("serve", "lanes"):
        (ra, ca, _), (rb, cb, _) = (interleave_check.load(Path(p) / "rows.check") for p in (args.a, args.b))
        for kind, left, right in (("rows", ra, rb), ("chunks", ca, cb)):
            shared, wrong = interleave_check.compare(left, right)
            print(f"{kind}: {len(left)} and {len(right)}, shared {shared}, different {wrong}")
            # Every launch has a partner. A row has none when only one run drafted that far, which is no error alone.
            if wrong or shared < max(len(left), len(right)) * (0.9 if kind == "rows" else 1):
                bad.append(f"{wrong} of {shared} shared {kind} differ, {len(left.keys() ^ right.keys())} not shared")
    for line in bad:
        print("  " + line)
    if args.report:
        print(f"REPORT {deck}: {checked} cases, largest logit difference {worst:.4g}")
        return 0
    if not checked:
        raise CheckError("no case was compared")
    print(f"{'FAIL' if bad else 'PASS'} {deck}: {checked} cases, {a['split'] or 'integrated'} against "
          f"{b['split'] or 'integrated'}")
    return 1 if bad else 0


def speed(args):
    record = load(args.out)
    s = record["result"]["speed"]
    prefill = sorted(s[f"prefill_31k_{i}"]["prefill_tps"] for i in range(2))
    print(f"{record['split'] or 'integrated'}, lanes {record['key']['lanes']}")
    for name in ("code", "prose"):
        row = s[name]
        steps = f", {(row['tokens'] - 1) / row['steps']:.2f} tokens per pass" if row["steps"] else ""
        print(f"  one stream, {name:5}  {row['decode_tps']:7.1f} tok/s{steps}")
    print(f"  prefill 31K        {sum(prefill) / 2:7.0f} tok/s ({prefill[0]:.0f}, {prefill[1]:.0f})")
    print(f"  eight streams      {s['c8']['decode_tps']:7.1f} tok/s decode, {s['c8']['wall_tps']:.1f} with the prompts")
    gates = [("code", s["code"]["decode_tps"], GATE_CODE), ("prefill 31K", sum(prefill) / 2, GATE_PREFILL)]
    passed = all(value > gate for _, value, gate in gates)
    for name, value, gate in gates:
        print(f"  gate {name}: {value:.1f} against {gate:g}: {'pass' if value > gate else 'below'}")
    print("  The gates count on the same day as a run of the gufo split. The final numbers come from the speed test.")
    return 0 if passed or not args.gate else 1


def refusals(args):
    """Starts with refused switches. The engine must stop before the load and name each of them. CRUCIBLE_EXACT has
    its own start, because it also changes which of the other switches count."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("CRUCIBLE_") and k != "ROCR_VISIBLE_DEVICES"}
    clean |= {"HIP_VISIBLE_DEVICES": "0", "CRUCIBLE_SPLIT": "loopback"}
    alone = {"CRUCIBLE_EXACT"}
    for names in (alone, REFUSED.keys() - alone):
        try:
            done = subprocess.run([str(args.bin), "gen", str(args.ckpt), "--ids", "1,2,3", "--n", "1", "--ctx", "8192"],
                                  env=clean | {k: REFUSED[k][0] for k in names}, text=True, capture_output=True,
                                  timeout=args.limit)
        except subprocess.TimeoutExpired as error:
            raise CheckError("the engine did not stop at the refused switches") from error
        line = next((x for x in done.stderr.splitlines() if "CRUCIBLE_SPLIT does not work with" in x), None)
        if not done.returncode or line is None:
            raise CheckError(f"no refusal of {', '.join(sorted(names))}, exit {done.returncode}: {done.stderr[-600:]}")
        missing = [REFUSED[k][1] for k in sorted(names) if REFUSED[k][1] not in line]
        if missing:
            raise CheckError(f"not refused: {', '.join(missing)} in: {line}")
    print(f"PASS refusals: {len(REFUSED)} settings named")


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ids")
    p.add_argument("out", type=Path)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompts", type=Path, required=True)
    for command in ("run", "ref"):
        p = sub.add_parser(command)
        p.add_argument("deck", choices=("gen", "serve", "batch", "lanes", "lanes-plain", "full"))
        p.add_argument("out", type=Path)
        p.add_argument("--bin", required=True)
        p.add_argument("--ckpt", required=True)
        p.add_argument("--ids", required=True)
        p.add_argument("--lanes", type=int, default=2, choices=(1, 2, 3, 4))
        p.add_argument("--limit", type=float, default=300, help="seconds until the engine is killed")
        p.add_argument("--tag", required=True, help="the engine: commit and layer count")
        p.add_argument("--solo", action="store_true", help="decks lanes: no lane batch, one prompt after the other")
        if command == "run":
            p.add_argument("--split", default="")
    p = sub.add_parser("compare")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--report", action="store_true")
    p = sub.add_parser("speed")
    p.add_argument("out", type=Path)
    p.add_argument("--gate", action="store_true")
    p = sub.add_parser("refusals")
    p.add_argument("--bin", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--limit", type=float, default=60)
    args = parser.parse_args(argv)
    if args.command == "ref":
        args.split = ""
    return args


def main(argv):
    args = parse(argv)
    try:
        if args.command == "ids":
            write_ids(args)
        elif args.command == "run":
            run_deck(args, args.out)
        elif args.command == "ref":
            reference(args)
        elif args.command == "refusals":
            refusals(args)
        else:
            return {"compare": compare, "speed": speed}[args.command](args)
    except CheckError as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
