#!/usr/bin/env python3
"""Runs and compares the two-device split of Nano (bin/nemochonk_split_live). Standard library only.

  nemo_split_check.py run --bin BIN --ckpt DIR --trunk DIR --out DIR [--modes ref,loopback,serial,two] [--distinct 2]
  nemo_split_check.py bisect --bin BIN --ckpt DIR --trunk DIR --out DIR --distinct 2 --cases NAME
  nemo_split_check.py compare REF.jsonl OTHER.jsonl     the first difference: case, stream, row, and layer with --routes
  nemo_split_check.py speed RUN.jsonl [RUN.jsonl ...]   tok/s and pass times side by side
  nemo_split_check.py decode --bin BIN --ckpt DIR --trunk DIR --out DIR --ids FILE   two devices, one load: the time of a
                                                        decode pass per width, launch orders and draft policies
  nemo_split_check.py drafts --bin BIN --ckpt DIR --trunk DIR --out DIR --prompts FILE --overlay FILE   two devices, two
                                                        loads: the stock MTP layer against a --draft-overlay file
  nemo_split_check.py orders --bin BIN --ckpt DIR --trunk DIR --out DIR --prompts FILE [--orders 2,3,4,2] [--hot LIST]
                                                        two devices, one load: the same work under each launch order, the
                                                        go rule. 1 if tokens differ or the launches were not of the order
  nemo_split_check.py trace FILE                        waits of a CRUCIBLE_SPLIT=...,trace=FILE run, per channel
  nemo_split_check.py trace FILE --need-hot RUN.jsonl   the same, and 1 if no pass of the whole model used hot experts.
                                                        RUN is the run of the trace, without the hot-x cases
  nemo_split_check.py kernels --bin-dir DIR             kernel tests on the card alone (nemochonk_split_card_tests)
  nemo_split_check.py selftest                          this script, no GPU

Modes: ref is the integrated path on the iGPU, loopback runs both sides of the split on the iGPU, serial is two devices
with a wait at each hop, two is the live mode. Each mode is one process and one model load. The reference is kept in
--out under a hash of its binary, model, inputs and options, so later rounds do not load it again; --ref-bin lets a
finished build make it. The order of the checks names the culprit (see verdict()).

Steps: kernels; run --distinct 2 (3 GiB of experts in place of 42, nonsense text); run without --distinct and with
--ids for the full model; the same with --speed --modes ref,two.
A run needs both GPUs. Agree on the window first, hold the GPU lock of the machine around the command and stop
the served models: the integrated reference alone wants about 60 GB of free memory. The card must run at 0 mV: with an
undervolt it returns rare wrong sums, which look like a bug of the split. Modes with the card check that first.
Exit codes: 0 pass, 1 a check failed, 2 a run or an input is broken.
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
import subprocess
import sys
import tempfile
import threading
import time
import unittest

SPLIT = {"ref": None, "loopback": "loopback", "serial": "1,serial", "two": "1"}
MOE_LAYERS = 28
KERNEL_TESTS = ("kernel_dsa", "kernel_gdp", "kernel_mx8", "g64", "sparse_w2", "huffman", "native_prefill", "native_wide",
                "native_scan", "native_attend", "native_select", "native_gather", "native_tile")


class Broken(Exception):
    pass


# ---- Results ----

def load(path):
    """({case: record}, meta, fault or None) of a finished run."""
    try:
        records = [json.loads(line) for line in Path(path).read_text().splitlines()]
    except (OSError, ValueError) as e:
        raise Broken(f"{path}: {e}") from e
    if not records or "meta" not in records[0] or not records[-1].get("end"):
        raise Broken(f"{path}: not a finished run")
    cases = {r["case"]: r for r in records if "case" in r}
    return cases, records[0]["meta"], next((r for r in records if "fault" in r), None)


def first_diff(a, b):
    """The first index at which two lists differ, or None."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def case_diff(ref, new):
    """What differs in one case, or None."""
    if ref["input"] != new["input"]:
        raise Broken(f"{ref['case']}: the two runs had different inputs")
    found = []
    for s, (a, b) in enumerate(zip(ref["streams"], new["streams"])):
        row, token = first_diff(a["rows"], b["rows"]), first_diff(a["tokens"], b["tokens"])
        if row is not None or token is not None:
            at = min(x for x in (row, token) if x is not None)
            what = "logits" if row == at else "token"
            found.append((at, f"stream {s}: {what} of output row {at} ({len(a['tokens'])} rows)"))
        else:
            found += [(1 << 30, f"stream {s}: same tokens, but {k} is {a[k]} and {b[k]}")
                      for k in ("cached", "proposed", "accepted") if a[k] != b[k]]
    if len(ref["streams"]) != len(new["streams"]):
        found.append((0, "another number of streams"))
    if "routes" in ref and "routes" in new:
        i = first_diff(ref["routes"], new["routes"])
        if i is not None:
            layer = [r[i][0] if i < len(r) else None for r in (ref["routes"], new["routes"])]
            found.append((-1, f"expert ids first differ in MoE layer {layer[0]} (record {i}, other run: layer {layer[1]}), "
                              "so the wrong value comes from an earlier layer"))
    return "; ".join(text for _, text in sorted(found)[:3]) if found else None


def compare(ref, new):
    """(differences, warnings) between two case tables."""
    if ref.keys() != new.keys():
        raise Broken("the two runs have different cases: " + ", ".join(sorted(ref.keys() ^ new.keys())))
    bad = [f"{name}: {d}" for name in ref if (d := case_diff(ref[name], new[name]))]
    bad += [f"{name}: a logit is not finite" for name, r in new.items() if not r["finite"]]
    return bad, coverage(ref)


def coverage(cases):
    """Paths that the cases did not reach. A pass says nothing about them."""
    streams = [s for r in cases.values() for s in r["streams"]]
    missing = []
    if not any(r["widest"] > 16 for r in cases.values()):
        missing.append("no pass had more than 16 rows")
    if not any(s["accepted"] for s in streams):
        missing.append("no draft was accepted")
    if not any(s["proposed"] > s["accepted"] for s in streams):
        missing.append("no draft was rejected")
    if not any(s["cached"] for s in streams):
        missing.append("no prompt used a cached prefix")
    hot = [r for n, r in cases.items() if n.startswith("hot-r")]
    widths = {rows for r in hot for rows, _ in r.get("passes", ())}
    missing += [f"no hot-r case had a pass of {rows} rows" for rows in (4, 8, 12, 16) if hot and rows not in widths]
    return missing


def launch_faults(cases):
    """Cases whose fused passes did not launch as their order says. The engine counts expert layers (SplitLaunches)."""
    bad = []
    for name, r in cases.items():
        n = r.get("launches")
        if n is None:
            bad.append(f"{name}: no counts of the launches")
            continue
        first = n["layers"] if r["order"] >= 3 else 0
        up4 = n["narrow"] if r["order"] >= 4 else 0
        if (n["first"], n["up4"]) != (first, up4):
            bad.append(f"{name}, order {r['order']}: {n['first']} of {n['layers']} layers routed first, {n['up4']} of "
                       f"{n['narrow']} narrow layers with the wide `up`")
    return bad


def launch_report(label, cases, order=None):
    """Prints and returns whether every fused pass used the launches of its order, and at least one pass was fused."""
    bad = launch_faults(cases)
    bad += [f"{n}: ran order {r['order']}, not {order}" for n, r in cases.items() if order is not None and r.get("order", order) != order]
    total = {k: sum(r.get("launches", {}).get(k, 0) for r in cases.values()) for k in ("layers", "first", "hot", "narrow", "up4")}
    if not total["layers"]:
        bad.append("no fused pass ran")
    print(f"{label}: launches of {total['layers']} expert layers in fused passes: {total['first']} routed first ({total['hot']} with "
          f"hot experts), {total['narrow']} of 1 to 3 rows, {total['up4']} with the wide `up`: " + ("WRONG" if bad else "as ordered"))
    for line in bad[:8]:
        print("  " + line)
    return not bad


def verdict(ok):
    """What a set of results means. `ok`: {mode: bool}, only the modes that ran."""
    if ok.get("loopback") is False:
        return "loopback differs from the integrated path: the split logic is wrong. Fix this first; it needs no card."
    if ok.get("serial") is False:
        return ("serial differs: " + ("" if "loopback" in ok else "if loopback is right, ") +
                "the arithmetic on the card (gfx1100) or a buffer on the wrong device. Run `kernels`, then `bisect`.")
    if ok.get("two") is False:
        return ("overlapped passes differ, serial is right: the order between the devices is wrong." if "serial" in ok else
                "two devices differ: run --modes serial to tell order from arithmetic.")
    return "all modes agree" if ok else "nothing was compared"


# ---- Runs ----

class Clock:
    """Writes [time, MHz, W] of the card each 50 ms while a run lasts."""
    def __init__(self, path):
        self.path, self.rows, self.stop = path, [], threading.Event()
        cards = [p for p in glob.glob("/sys/class/drm/card*/device/pp_od_clk_voltage")
                 if "OD_VDDGFX_OFFSET:" in Path(p).read_text()]
        self.dirs = [d for p in cards for d in glob.glob(str(Path(p).parent / "hwmon/hwmon*"))]
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while self.dirs and not self.stop.wait(0.05):
            try:
                mhz, watt = (int(Path(self.dirs[0], f).read_text()) / 1e6 for f in ("freq1_input", "power1_average"))
            except (OSError, ValueError):
                continue
            self.rows.append([round(time.time(), 3), round(mhz), round(watt)])

    def __enter__(self):
        self.thread.start()

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        Path(self.path).write_text(json.dumps(self.rows))


def undervolt():
    """The voltage offset in mV of the card, or None when no GPU reports one."""
    for path in sorted(glob.glob("/sys/class/drm/card*/device/pp_od_clk_voltage")):
        try:
            lines = Path(path).read_text().splitlines()
        except OSError:
            continue
        if "OD_VDDGFX_OFFSET:" in lines[:-1]:
            return int(lines[lines.index("OD_VDDGFX_OFFSET:") + 1].strip().removesuffix("mV"))
    return None


def check_voltage(args):
    if args.any_voltage:
        return
    offset = undervolt()
    if offset != 0:
        raise Broken(f"the card's voltage offset is {'unknown' if offset is None else f'{offset} mV'}, not 0 mV")


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tree_state(root):
    """Names, sizes and times of the files of a model directory: hashing 44 GiB would cost more than the run."""
    files = sorted(p for p in Path(root).iterdir() if p.is_file())
    if not files:
        raise Broken(f"{root}: no files")
    return [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]


def live_args(args):
    out = ["--distinct", str(args.distinct), "--slots", str(args.slots), "--context", str(args.context)]
    for flag in ("ids", "cases", "prompts", "orders", "overlay", "hot"):
        if getattr(args, flag, None):
            out += ["--" + flag, getattr(args, flag)]
    return out + (["--speed"] if args.speed else []) + (["--decode"] if args.decode else [])


def ref_name(args):
    key = [file_hash(args.ref_bin or args.bin), tree_state(args.ckpt), tree_state(args.trunk), live_args(args),
           file_hash(args.ids) if args.ids else "", args.routes]
    if args.hot:
        key.append(file_hash(args.hot))
    return "ref-" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]


def launch(args, mode, name, extra=""):
    """One process. Its result file gets its name only when the run is complete."""
    if args.fault_hot and (mode not in ("ref", "two") or args.fault or not args.hot or args.hot_off):
        raise Broken("--fault-hot needs --modes two and --hot, without --hot-off and --fault")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result, part, log = (out / (name + end) for end in (".jsonl", ".part", ".log"))
    env = {k: v for k, v in os.environ.items() if k not in ("CRUCIBLE_SPLIT", "CRUCIBLE_ROUTE_DUMP", "CRUCIBLE_EXACT")}
    env["CRUCIBLE_NEMO_TRUNK"] = args.trunk
    env["HIP_VISIBLE_DEVICES"] = str(args.igpu)
    if SPLIT[mode]:
        env["CRUCIBLE_SPLIT"] = SPLIT[mode] + extra + (f",chunks={args.chunks}" if args.chunks else "")
        env["CRUCIBLE_SPLIT"] += f",order={args.order}" if args.order else ""
        if args.hot and not args.hot_off:
            env["CRUCIBLE_SPLIT"] += f",hot={args.hot}" + (f",hotrows={args.hot_rows}" if args.hot_rows else "")
    if mode in ("serial", "two"):
        check_voltage(args)
        env["HIP_VISIBLE_DEVICES"] = f"{args.card},{args.igpu}"
        env["CRUCIBLE_SPLIT"] += f",timeout={args.timeout_ms}" if args.timeout_ms else ""
        if args.trace or args.fault or args.fault_hot:  # a fault names the lost hop from the trace
            (out / (name + ".trace")).unlink(missing_ok=True)  # the engine appends
            env["CRUCIBLE_SPLIT"] += f",trace={out / (name + '.trace')}"
    command = [args.ref_bin if mode == "ref" and args.ref_bin else args.bin, args.ckpt, "--out", str(part)] + live_args(args)
    if args.routes:
        command += ["--routes", str(out / (name + ".routes"))]
    fault = "--fault-hot" if args.fault_hot else "--fault" if args.fault else None
    if fault and mode != "ref":
        command.append(fault)
    start = time.monotonic()
    with open(log, "w") as f:
        try:
            code = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=args.limit_s).returncode
        except subprocess.TimeoutExpired:
            raise Broken(f"{mode}: no end after {args.limit_s} s, see {log}") from None
        except OSError as e:
            raise Broken(f"{mode}: {e}") from e
    if code:
        tail = " | ".join(log.read_text(errors="replace").splitlines()[-3:])
        raise Broken(f"{mode}: exit code {code}, see {log}: {tail}")
    _, meta, lost = load(part)
    if fault and mode != "ref" and not lost:
        raise Broken(f"{mode}: no result of {fault}, see {log}")
    if SPLIT[mode] and args.hot and not args.hot_off and not meta.get("hot_layers"):
        raise Broken(f"{mode}: the engine ran without hot experts, see {log}")
    part.rename(result)
    print(f"{mode}: {time.monotonic() - start:.0f} s, {result}")
    return result


def reference(args):
    name = ref_name(args)
    path = Path(args.out) / (name + ".jsonl")
    if path.exists():
        print(f"ref: kept, {path}")
        return path
    return launch(args, "ref", name)


def report(label, ref, path):
    """Prints and returns whether a run agrees with the reference."""
    cases, _, fault = load(path)
    bad, _ = compare(ref, cases)
    print(f"{label}: {len(cases) - len({b.split(':')[0] for b in bad})} of {len(cases)} cases agree")
    for line in bad[:12]:
        print("  " + line)
    if len(bad) > 12:
        print(f"  and {len(bad) - 12} more")
    if fault:
        print(f"  lost hop: device error after {fault['seconds']} s ({fault['message']})"
              + (f", timed out: {fault['hop']}" if fault.get("hop") else ""))
    return not bad


def run(args):
    modes = [m for m in args.modes.split(",") if m]
    if set(modes) - SPLIT.keys():
        raise Broken("--modes takes " + ",".join(SPLIT))
    ref_path = reference(args)
    ref = load(ref_path)[0]
    ok, paths = {}, [ref_path]
    if bad := [n for n, r in ref.items() if not r["finite"]]:
        raise Broken("the reference has logits that are not finite: " + ", ".join(bad))
    for mode in ("loopback", "serial", "two"):
        if mode not in modes:
            continue
        paths.append(launch(args, mode, mode))
        ok[mode] = report(mode, ref, paths[-1])
        # Order 0 to 2 as well, but only a run of order 3 or 4 proves something new.
        if args.order >= 3 and not launch_report(mode, load(paths[-1])[0], args.order):
            raise Broken(f"{mode}: the passes did not use the launches of order {args.order}")
        if not ok[mode] and not args.keep_going:
            break
    for line in coverage(ref):
        print("not covered: " + line)
    if args.speed:
        speed(paths)
    print(verdict(ok))
    return 0 if all(ok.values()) else 1


def bisect(args):
    """The first MoE layer whose trip to the other device changes the result. local=N keeps the last N on the card."""
    if not args.distinct:
        raise Broken("bisect needs --distinct: the card has no room for all expert layers")
    ref = load(reference(args))[0]

    def right(remote):
        local = MOE_LAYERS - remote
        return report(f"{remote} remote layers", ref, launch(args, args.mode, f"local{local}", f",local={local}"))

    if not right(0):
        print("wrong with all experts on the card: the dense half or the experts' arithmetic on gfx1100, not a hop")
        return 1
    if right(MOE_LAYERS):
        print("right with all experts on the other device: nothing to search")
        return 0
    good, wrong = 0, MOE_LAYERS
    while wrong - good > 1:
        middle = (good + wrong) // 2
        if right(middle):
            good = middle
        else:
            wrong = middle
    print(f"MoE layer {good} (counted from 0) is the first that goes wrong on the other device")
    return 1


def kernels(args):
    check_voltage(args)
    failed = []
    for name in KERNEL_TESTS:
        path = Path(args.bin_dir) / f"nemochonk_{name}_gpu"
        start = time.monotonic()
        try:
            done = subprocess.run([str(path)], env={**os.environ, "HIP_VISIBLE_DEVICES": str(args.card)},
                                  capture_output=True, text=True, errors="replace", timeout=args.limit_s)
            code, tail = done.returncode, (done.stdout + done.stderr).splitlines()[-3:]
        except (OSError, subprocess.TimeoutExpired) as e:
            code, tail = -1, [str(e)]
        print(f"{'ok  ' if code == 0 else 'FAIL'} {name:16} {time.monotonic() - start:6.1f} s")
        if code:
            failed.append(name)
            print("\n".join("     " + line for line in tail))
    print("all pass on the card" if not failed else "failed on the card: " + ", ".join(failed))
    return 1 if failed else 0


# ---- Tables ----

def rates(case):
    """(prefill tok/s, decode tok/s of all streams, median pass ms)"""
    prefill = case["prompt_tokens"] / case["prefill_s"] if case["prefill_s"] else 0
    return prefill, case["decode_tokens"] / case["decode_s"] if case["decode_s"] else 0, case["step_ms"]


def speed(paths):
    runs = [load(p)[0] for p in paths]
    names = [n for n in runs[0] if n.startswith("speed-") and all(n in r for r in runs)]
    if not names:
        raise Broken("no speed cases: run with --speed")
    print("prefill tok/s | decode tok/s | median pass ms")
    for i, p in enumerate(paths):
        print(f"  run {i}: {p}")
    for n in names:
        print(f"{n:14} " + "   ".join("{:7.0f} | {:6.1f} | {:7.2f}".format(*rates(r[n])) for r in runs))
    return 0


def hop_waits(path, passes):
    """[(out ms, back ms)] of the last `passes` decode passes of a trace: 28 hops each, in the order of the serials."""
    hops = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("nano_decode "):
            _, way, _, serial, wait, *_ = line.split()  # five columns before the start stamp was added
            hops.setdefault(int(serial), {})[way] = float(wait) / 1e3
    serials = sorted(hops)
    if len(serials) != MOE_LAYERS * passes:
        return None  # lost records, or passes outside the cases: the hops cannot be assigned
    return [tuple(sum(hops[s].get(way, 0) for s in serials[i:i + MOE_LAYERS]) for way in ("out", "back"))
            for i in range(0, len(serials), MOE_LAYERS)]


def decode_report(path, trace_path=None):
    cases = {n: r for n, r in load(path)[0].items() if r.get("passes")}
    waits = hop_waits(trace_path, sum(len(r["passes"]) for r in cases.values())) if trace_path else None
    print("waits per pass: " + ("from the trace" if waits else "not available"))
    print(f"{'fixed width':14} {'rows':>4} {'n':>4} {'pass ms':>8} {'iGPU waits':>10} {'card waits':>10}")
    at, wrong = 0, []
    for name, r in cases.items():
        mine, at = (waits or [])[at:at + len(r["passes"])], at + len(r["passes"])
        if not name.startswith("nd-r"):
            continue
        rows = int(name[4:].split("-")[0])
        picked = [i for i, (width, _) in enumerate(r["passes"]) if width == rows and i]
        if not picked:
            print(f"{name:14} no pass with {rows} rows")
            continue
        cells = [statistics.median(r["passes"][i][1] for i in picked)]
        cells += [statistics.median(mine[i][k] for i in picked) for k in (0, 1)] if mine else []
        print(f"{name:14} {rows:4} {len(picked):4} {cells[0]:8.2f} " + " ".join(f"{c:10.2f}" for c in cells[1:]))
    print(f"{'users, order, policy':34} {'tok/s':>7} {'change':>7} {'rows':>5} {'pass ms':>8} {'accepted':>9}")
    for name, r in cases.items():
        if not name.startswith("nd-u"):
            continue
        base = cases[name.split("-")[0] + "-" + name.split("-")[1] + "-o0-default"]
        rate, passes = rates(r)[1], r["passes"]
        proposed, accepted = (sum(s[k] for s in r["streams"]) for k in ("proposed", "accepted"))
        print(f"{name:34} {rate:7.1f} {100 * (rate / rates(base)[1] - 1):+6.1f}% {statistics.mean(p[0] for p in passes):5.1f} "
              f"{statistics.mean(p[1] for p in passes):8.2f} {accepted / max(proposed, 1):9.0%}")
    for name, r in cases.items():
        group = name.split("-")[1]
        first = next(n for n in cases if n.split("-")[1] == group)
        if [s["tokens"] for s in r["streams"]] != [s["tokens"] for s in cases[first]["streams"]]:
            wrong.append(name)
            print(f"tokens differ from {first}: {name}")
    print("tokens: " + ("all orders and policies agree" if not wrong else f"{len(wrong)} cases differ"))
    return 1 if wrong else 0


def drafts_report(stock, overlay, clock=()):
    """Only tokens of one user must agree: with more users the widths of the passes change, and with them rare tokens."""
    old, new = load(stock)[0], load(overlay)[0]
    names = [n for n in old if n.startswith("dr-") and n != "dr-warm" and n in new]
    alone = [n for n in names if n.startswith("dr-u1-")]
    if not alone:
        raise Broken("no draft cases")
    accepted = lambda r: sum(s["accepted"] for s in r["streams"]) / max(1, sum(s["proposed"] for s in r["streams"]))
    print(f"{'case':10} {'tok/s stock, overlay':>22} {'change':>7} {'tokens per pass':>17} {'accepted':>11}")
    for n in names:
        a, b = old[n], new[n]
        print(f"{n:10} {rates(a)[1]:11.1f} {rates(b)[1]:10.1f} {100 * (rates(b)[1] / rates(a)[1] - 1):+6.1f}% "
              f"{a['decode_tokens'] / a['steps']:8.2f} {b['decode_tokens'] / b['steps']:8.2f} {accepted(a):5.0%} {accepted(b):5.0%}")
    gains = [old[n]["decode_s"] / new[n]["decode_s"] - 1 for n in alone]
    total = sum(old[n]["decode_s"] for n in alone) / sum(new[n]["decode_s"] for n in alone) - 1
    print(f"one user, {len(alone)} prompts: {total:+.1%} in total, median {statistics.median(gains):+.1%}, "
          f"worst {min(gains):+.1%}, better in {sum(g > 0 for g in gains)}")
    for n in names:
        start, end = old[n].get("at", (0, 0))
        seen = [row[1:] for row in clock if start + 0.3 < row[0] < end]
        if seen and n in ("dr-r1", "dr-u8", alone[0]):
            print(f"card in {n}: median {statistics.median(m for m, _ in seen):.0f} MHz (least {min(m for m, _ in seen)}), "
                  f"{statistics.median(w for _, w in seen):.0f} W, {len(seen)} samples")
    wrong = [n for n in names if n != "dr-u8" and
             [s["tokens"] for s in old[n]["streams"]] != [s["tokens"] for s in new[n]["streams"]]]
    print("one user: " + ("the overlay changes no token" if not wrong else "TOKENS DIFFER in " + ", ".join(wrong)))
    return 1 if wrong else 0


def drafts(args):
    args.decode, out = True, Path(args.out)
    if not Path(args.overlay).is_file():
        raise Broken(f"{args.overlay}: no such file")  # before the first load
    out.mkdir(parents=True, exist_ok=True)
    overlay, args.overlay = args.overlay, None
    with Clock(out / "stock.clock"):
        stock = launch(args, "two", "stock")
    args.overlay = overlay
    with Clock(out / "overlay.clock"):
        new = launch(args, "two", "overlay")
    return drafts_report(stock, new, json.loads((out / "stock.clock").read_text()))


def decode(args):
    args.decode, args.trace, args.cases = True, True, args.cases or "nd-*"
    result = launch(args, "two", "decode")
    return decode_report(result, Path(args.out) / "decode.trace")


U8_NOISE = .02  # the most that two equal runs of eight users may differ, and the largest loss that counts as noise


def orders_report(path):
    """1: tokens differ, a run had other launches than its order, or a case is missing. The go rule is only printed."""
    cases = {n: r for n, r in load(path)[0].items() if n.startswith("or-") and not n.startswith("or-warm-")}
    works = {}  # work: [(order, record)] in the sequence of the runs
    for name, r in cases.items():
        work, _, order = name.removeprefix("or-").rpartition("-o")
        works.setdefault(work, []).append((int(order.rstrip("b")), r))
    if not works:
        raise Broken("no cases of launch orders")
    wrong = [w for w, runs in works.items() if any([s["tokens"] for s in r["streams"]] != [s["tokens"] for s in runs[0][1]["streams"]]
                                                   for _, r in runs)]
    ran = launch_report("orders", cases) and all(r["order"] == order for runs in works.values() for order, r in runs)
    base = 2 if any(order == 2 for order, _ in next(iter(works.values()))) else next(iter(works.values()))[0][0]
    tried = sorted({order for runs in works.values() for order, _ in runs})

    def seconds(names, order):
        """Decode seconds of these works: the mean of the equal runs of each."""
        return sum(statistics.mean(r["decode_s"] for o, r in works[n] if o == order) for n in names)

    def gain(names, order):
        return seconds(names, base) / seconds(names, order) - 1

    def spread(names):
        """The largest change between two runs of the base order: what a gain must exceed."""
        same = [[r["decode_s"] for o, r in works[n] if o == base] for n in names]
        return max(max(s) / min(s) - 1 for s in same)

    print(f"{'fixed width, pass ms':24}" + "".join(f"  order {o}        " for o in tried))
    for work, runs in works.items():
        if not (work[0] == "r" and work[1:].isdigit()):
            continue
        cells = []
        for order in tried:
            ms = [statistics.median([m for n, m in r["passes"][1:] if n == int(work[1:])] or [0]) for o, r in runs if o == order]
            cells.append((statistics.mean(ms), ms))
        first = cells[tried.index(base)][0]
        if not all(c[0] for c in cells):
            raise Broken(f"{work}: a run without a pass of this width")
        print(f"{work[1:] + ' rows':24}" + "".join(f"{c[0]:8.2f} {100 * (first / c[0] - 1):+6.1f}% " for c in cells)
              + "  runs " + " ".join(f"{m:.2f}" for m in cells[tried.index(base)][1]))
    kinds = {k: [w for w in works if w.startswith(k + "-")] for k in ("code", "prose", "think")}
    kinds = {**{k: v for k, v in kinds.items() if v}, **({"8 users": ["u8"]} if "u8" in works else {})}
    print(f"{'drafts, decode tok/s':24}" + "".join(f"  order {o}        " for o in tried))
    for kind, names in kinds.items():
        tokens = sum(works[n][0][1]["decode_tokens"] for n in names)
        print(f"{kind:24}" + "".join(f"{tokens / seconds(names, o):8.1f} {100 * gain(names, o):+6.1f}% " for o in tried)
              + f"  spread of order {base}: {spread(names):.1%}")
    print("tokens: " + ("all orders agree" if not wrong else "DIFFER in " + ", ".join(wrong)))
    if wrong or not ran:
        print("NO GO: " + ("tokens differ" if wrong else "the launches were not those of the orders"))
        return 1
    if base == 2 and {3, 4} & set(tried) and {"code", "prose", "8 users"} <= kinds.keys():
        # Not slower: within the spread of the two runs of order 2, but a wide spread must not excuse a real loss.
        noise = spread(["u8"])
        good = [o for o in tried if o >= 3 and gain(kinds["code"], o) >= .05 and gain(kinds["prose"], o) >= .08 and
                gain(["u8"], o) >= -min(noise, U8_NOISE)]
        alone = kinds["code"] + kinds["prose"] + kinds.get("think", [])
        pick = 4 if 4 in good and (3 not in good or gain(alone, 4) > gain(alone, 3)) else 3 if 3 in good else None
        text = f"GO with order {pick}" if pick else "NO GO"
        if noise > U8_NOISE:
            text = f"NOT DECIDED, repeat: the runs of order 2 with 8 users differ by {noise:.1%}, more than {U8_NOISE:.0%}"
        print("go rule: code +5 %, prose +8 %, 8 users not slower: " + text)
    return 0


def orders(args):
    args.decode = True
    return orders_report(launch(args, "two", "orders"))


def trace(path, hot_run=None):
    """hot_run: the result file of the same run. Then a trace without hops of nano_hot fails."""
    if hot_run and (direct := [n for n in load(hot_run)[0] if n.startswith("hot-x")]):
        raise Broken(f"{hot_run}: {direct[0]} calls the expert layers directly and makes hops of nano_hot itself. "
                     "Trace a run without the hot-x cases")
    waits, notes = {}, []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.startswith("#"):
            notes += [line] if "not recorded" in line else []
            continue
        fields = line.split()
        if len(fields) not in (5, 6, 7):  # the start of the wait and the units came later
            raise Broken(f"{path}:{number}: not a trace line")
        waits.setdefault((fields[0], fields[1]), []).append(float(fields[4]))
    if not waits:
        raise Broken(f"{path}: no receives")
    print(f"{'channel':14} {'way':5} {'hops':>8} {'sum ms':>10} {'median us':>10} {'p99 us':>10} {'max us':>10}")
    for (channel, way), w in sorted(waits.items()):
        w.sort()
        print(f"{channel:14} {way:5} {len(w):8} {sum(w) / 1e3:10.1f} {statistics.median(w):10.1f} "
              f"{w[(len(w) - 1) * 99 // 100]:10.1f} {w[-1]:10.1f}")
    print("out: the experts wait for the card. back: the card waits for the experts. nano_hot: the experts have done their "
          "own part of a pass and wait for the card's hot experts.")
    print("\n".join(notes), end="\n" if notes else "")
    if hot_run:
        hops = len(waits.get(("nano_hot", "out"), ()))
        print(f"hot experts in passes of the whole model: {hops} hops" + ("" if hops else ", NO PASS USED THEM"))
        return 0 if hops else 1
    return 0


# ---- Selftest ----

FAKE = r"""#!{python}
import json, os, sys
a = sys.argv
out, split = a[a.index("--out") + 1], os.environ.get("CRUCIBLE_SPLIT", "")
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(os.environ["HIP_VISIBLE_DEVICES"] + " " + split + "\n")
if os.environ.get("FAKE_CRASH"):
    open(out, "w").write('{{"meta":{{}}}}\n')
    sys.exit(3)
local = int(split.split("local=")[1].split(",")[0]) if "local=" in split else 0
wrong = split and os.environ.get("FAKE_BAD", "none") in split and 28 - local > 11
s = dict(cached=64, proposed=9, accepted=4, tokens=[5, 6], rows=["aa", "bb" if not wrong else "cc"])
r = dict(case="c", input="i", finite=True, streams=[s], widest=20, prompt_tokens=10, decode_tokens=1, prefill_s=1,
         decode_s=1, steps=1, step_ms=1)
if split and os.environ.get("FAKE_LAUNCHES"):
    r["order"], *n = map(int, os.environ["FAKE_LAUNCHES"].split())
    r["launches"] = dict(layers=n[0], first=n[1], hot=0, narrow=0, up4=n[2])
open(out, "w").write("\n".join(map(json.dumps, [dict(meta=dict(hot_layers=int(os.environ.get("FAKE_HOT", 0)))), r] +
     ([dict(fault=True, seconds=11.5, hop="h", message="m")] if any(x.startswith("--fault") for x in a) and
      not os.environ.get("FAKE_NO_FAULT") else []) + [dict(end=True)])) + "\n")
"""


class Selftest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        for name in ("ckpt", "trunk"):
            (self.dir / name).mkdir()
            (self.dir / name / "x").write_text(name)
        fake = self.dir / "fake"
        fake.write_text(FAKE.format(python=sys.executable))
        fake.chmod(0o755)
        for key in ("FAKE_BAD", "FAKE_CRASH", "FAKE_HOT", "FAKE_LAUNCHES", "FAKE_NO_FAULT"):
            os.environ.pop(key, None)
        os.environ["FAKE_LOG"] = str(self.dir / "log")
        self.addCleanup(os.environ.pop, "FAKE_LOG")

    def main(self, command, *extra):
        base = [command, "--bin", str(self.dir / "fake"), "--ckpt", str(self.dir / "ckpt"), "--trunk",
                str(self.dir / "trunk"), "--out", str(self.dir / "out"), "--any-voltage"]
        return main(base + list(extra))

    def calls(self):
        return (self.dir / "log").read_text().splitlines()

    def fake_env(self, key, value):
        os.environ[key] = value
        self.addCleanup(os.environ.pop, key, None)

    def test_run_keeps_the_reference(self):
        self.assertEqual(self.main("run"), 0)
        self.assertEqual(self.calls(), ["0 ", "0 loopback", "1,0 1,serial", "1,0 1"])
        self.assertEqual(self.main("run", "--modes", "two", "--chunks", "1"), 0)
        self.assertEqual(self.calls()[4:], ["1,0 1,chunks=1"])
        self.assertEqual(self.main("run", "--modes", "", "--distinct", "2"), 0)  # other options: a new reference
        self.assertEqual(self.calls()[5:], ["0 "])

    def test_hot(self):
        hot = self.dir / "hot4.txt"
        hot.write_text("a")
        more = ("--modes", "two", "--order", "2", "--hot", str(hot))
        self.assertEqual(self.main("run", *more), 2)  # an engine that ignores hot= must not pass
        self.fake_env("FAKE_HOT", "28")
        self.assertEqual(self.main("run", *more, "--hot-rows", "6"), 0)
        self.assertEqual(self.main("run", *more, "--hot-off"), 0)
        self.assertEqual(self.calls(), ["0 ", f"1,0 1,order=2,hot={hot}", f"1,0 1,order=2,hot={hot},hotrows=6", "1,0 1,order=2"])
        hot.write_text("b")  # another list, other cases: a new reference
        self.assertEqual(self.main("run", *more), 0)
        self.assertEqual(self.calls()[4], "0 ")
        case = {"hot-r4": dict(widest=20, streams=[], passes=[[4, 1.0], [8, 1.0]])}
        self.assertEqual([m for m in coverage(case) if "hot-r" in m],
                         [f"no hot-r case had a pass of {n} rows" for n in (12, 16)])

    def test_fault(self):
        hot, trace_path = self.dir / "hot4.txt", self.dir / "out" / "two.trace"
        hot.write_text("a")
        self.fake_env("FAKE_HOT", "28")
        more = ("--modes", "two", "--hot", str(hot), "--fault-hot")
        self.assertEqual(self.main("run", *more), 0)
        self.assertEqual(self.calls()[1:], [f"1,0 1,hot={hot},trace={trace_path}"])  # the hop's name needs the trace
        self.assertEqual(self.main("run", *more, "--hot-off"), 2)
        self.assertEqual(self.main("run", *more, "--fault"), 2)
        self.assertEqual(self.main("run", *more, "--modes", "serial"), 2)
        self.assertEqual(self.main("run", "--modes", "two", "--fault-hot"), 2)
        self.fake_env("FAKE_NO_FAULT", "1")
        self.assertEqual(self.main("run", *more), 2)
        self.assertEqual(self.main("run", "--modes", "two", "--fault"), 2)

    def test_order(self):
        more = ("--modes", "two", "--order", "3")
        self.fake_env("FAKE_LAUNCHES", "3 28 28 0")
        self.assertEqual(self.main("run", *more), 0)
        self.assertEqual(self.calls(), ["0 ", "1,0 1,order=3"])
        for launches in ("3 28 27 0", "2 28 0 0", "3 0 0 0", ""):  # one layer in the old order, another order, no fused pass, no counts
            self.fake_env("FAKE_LAUNCHES", launches)
            self.assertEqual(self.main("run", *more), 2)

    def test_launch_faults(self):
        def faults(order, **n):
            counts = dict(layers=56, first=0, hot=0, narrow=28, up4=0) | n
            return len(launch_faults({"c": dict(order=order, launches=counts)}))
        self.assertEqual([faults(o) for o in range(5)], [0, 0, 0, 1, 1])
        self.assertEqual([faults(o, first=56) for o in range(5)], [1, 1, 1, 0, 1])
        self.assertEqual([faults(o, first=56, up4=28) for o in range(5)], [1, 1, 1, 1, 0])
        self.assertEqual(faults(3, first=55), 1)
        self.assertEqual(faults(4, first=56, up4=27), 1)

    def test_orders_report(self):
        path = self.dir / "orders"
        def write(gains, token=5, first=None, again=0):
            """gains: {order: {kind: gain}}; the seconds of order 2 are 1, of its second run with 8 users 1 + again."""
            records = [dict(meta={})]
            for work in ("r2", "code-1", "code-9", "prose-0", "u8"):
                for i, o in enumerate((2, 3, 4, 2)):
                    s = 1 / (1 + gains.get(o, {}).get(work.split("-")[0], 0)) + (again if work == "u8" and i == 3 else 0)
                    n = dict(layers=28, first=28 if o >= 3 else 0, hot=0, narrow=28, up4=28 if o == 4 else 0)
                    if o == 3 and first is not None:
                        n["first"] = first
                    records.append(dict(case=f"or-{work}-o{o}{'b' if i == 3 else ''}", finite=True, order=o, launches=n,
                                        streams=[dict(tokens=[token if o == 4 else 5], rows=[])], decode_tokens=100, decode_s=s,
                                        passes=[[2, 99.0], [2, 10 * s], [2, 10 * s]]))
            path.write_text("\n".join(map(json.dumps, records + [dict(end=True)])))
        def run():
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                code = orders_report(path)
            return code, text.getvalue()
        enough = dict(code=.06, prose=.09, u8=0)
        write({3: enough, 4: enough | dict(prose=.12)})
        self.assertEqual(run()[0], 0)
        self.assertIn("GO with order 4", run()[1])
        write({3: enough, 4: enough})  # 4 must be better than 3
        self.assertIn("GO with order 3", run()[1])
        for short in (dict(code=.04), dict(prose=.07), dict(u8=-.02)):
            write({3: enough | short, 4: enough | short})
            self.assertIn(": NO GO", run()[1])
        for again, loss, want in ((.015, -.004, "GO with order 3"), (.015, -.03, ": NO GO"), (.08, -.09, "NOT DECIDED"),
                                  (.08, .05, "NOT DECIDED")):  # the noise of order 2 hides neither a loss nor a gain
            write({3: enough | dict(u8=loss), 4: enough | dict(u8=loss)}, again=again)
            self.assertIn(want, run()[1])
        write({3: enough, 4: enough}, token=6)
        self.assertEqual(run()[0], 1)
        self.assertIn("DIFFER", run()[1])
        write({3: enough, 4: enough}, first=27)
        self.assertEqual(run()[0], 1)

    def test_first_wrong_mode_ends_the_run(self):
        self.fake_env("FAKE_BAD", "serial")
        self.assertEqual(self.main("run"), 1)
        self.assertEqual(len(self.calls()), 3)

    def test_crash_leaves_no_result(self):
        self.fake_env("FAKE_CRASH", "1")
        self.assertEqual(self.main("run"), 2)
        self.assertEqual(list((self.dir / "out").glob("*.jsonl")), [])

    def test_bisect(self):
        self.fake_env("FAKE_BAD", "local")
        self.assertEqual(self.main("bisect"), 2)
        self.assertEqual(self.main("bisect", "--distinct", "2"), 1)
        locals_ = [int(c.split("local=")[1]) for c in self.calls() if "local=" in c]
        self.assertEqual(locals_[:2], [28, 0])
        self.assertIn(17, locals_)  # 11 remote layers are right,
        self.assertIn(16, locals_)  # 12 are wrong: layer 11

    def test_differences(self):
        def case(tokens=(1, 2, 3), rows=("a", "b", "c"), accepted=1, routes=((0, 4, "x"), (1, 4, "y"))):
            stream = dict(cached=0, proposed=3, accepted=accepted, tokens=list(tokens), rows=list(rows))
            return dict(case="c", input="i", finite=True, streams=[stream], routes=[list(r) for r in routes], widest=4)
        self.assertIsNone(case_diff(case(), case()))
        self.assertIn("logits of output row 1", case_diff(case(), case(rows=("a", "x", "c"))))
        self.assertIn("token of output row 2", case_diff(case(rows=()), case(rows=(), tokens=(1, 2, 9))))
        self.assertIn("output row 2", case_diff(case(), case(tokens=(1, 2), rows=("a", "b"))))
        self.assertIn("accepted is 1 and 2", case_diff(case(), case(accepted=2)))
        self.assertIn("MoE layer 1", case_diff(case(), case(routes=((0, 4, "x"), (1, 4, "z")))))
        with self.assertRaises(Broken):
            case_diff(case(), {**case(), "input": "other"})
        with self.assertRaises(Broken):
            compare({"c": case()}, {})
        self.assertEqual(len(coverage({"c": case()})), 2)

    def test_verdict(self):
        self.assertIn("split logic", verdict({"loopback": False}))
        self.assertIn("arithmetic", verdict({"loopback": True, "serial": False}))
        self.assertIn("order", verdict({"loopback": True, "serial": True, "two": False}))
        self.assertIn("all modes agree", verdict({"loopback": True, "serial": True, "two": True}))
        self.assertIn("nothing", verdict({}))

    def test_decode_report(self):
        def case(name, tokens, passes):
            return dict(case=name, finite=True, streams=[dict(tokens=tokens, proposed=4, accepted=3)], passes=passes,
                        prompt_tokens=1, prefill_s=1, decode_tokens=4, decode_s=1, step_ms=1)
        def write(last):
            records = [dict(meta={}), case("nd-r2-o0", [1], [[2, 9.0], [2, 7.0]]), case("nd-u1-o0-default", [5], [[3, 8.0]]),
                       case("nd-u1-o1-default", last, [[3, 8.0]]), dict(end=True)]
            path.write_text("\n".join(map(json.dumps, records)))
        path, hops = self.dir / "r", self.dir / "h"
        hops.write_text("".join(f"nano_decode {way} 0 {s} {wait}\n" for s in range(1, 1 + 4 * MOE_LAYERS)
                                for way, wait in (("out", 100), ("back", 50))))
        self.assertAlmostEqual(hop_waits(hops, 4)[3][0], 2.8)
        self.assertIsNone(hop_waits(hops, 5))
        five = hop_waits(hops, 4)
        hops.write_text("".join(line + f" {i}.25\nnano_hot out 0 {i + 1} 7 {i}.5\n"
                                for i, line in enumerate(hops.read_text().splitlines())))
        self.assertEqual(hop_waits(hops, 4), five)
        write([5])
        self.assertEqual(decode_report(path, hops), 0)
        write([6])
        self.assertEqual(decode_report(path, hops), 1)

    def test_drafts_report(self):
        def write(name, tokens, seconds):
            r = dict(finite=True, streams=[dict(tokens=tokens, proposed=4, accepted=3)], prompt_tokens=1, prefill_s=1,
                     decode_tokens=4, decode_s=seconds, steps=2, step_ms=1, at=[10, 12])
            records = [dict(meta={}), dict(case="dr-r1", **r), dict(case="dr-u1-0", **r), dict(end=True)]
            (self.dir / name).write_text("\n".join(map(json.dumps, records)))
            return self.dir / name
        stock = write("a", [5], 2)
        self.assertEqual(drafts_report(stock, write("b", [5], 1), [[11, 2400, 90]]), 0)
        self.assertEqual(drafts_report(stock, write("b", [6], 1)), 1)

    def test_trace(self):
        path = self.dir / "t"
        path.write_text("# channel way slot serial wait_us\nnano_decode out 0 1 3.5\nnano_decode back 0 1 40\n")
        self.assertEqual(main(["trace", str(path)]), 0)
        path.write_text("# channel way slot serial wait_us start_us\nnano_decode out 0 1 3.5 100.25\nnano_hot out 0 1 2 150\n")
        self.assertEqual(main(["trace", str(path)]), 0)
        run = self.dir / "run"
        def write(name):
            run.write_text("\n".join(map(json.dumps, [dict(meta={}), dict(case=name), dict(end=True)])))
        write("hot-r4-c200")
        need = ["trace", str(path), "--need-hot", str(run)]
        self.assertEqual(main(need), 0)
        write("hot-x4-all")
        self.assertEqual(main(need), 2)
        write("hot-r4-c200")
        path.write_text("nano_decode out 0 1 3.5 100.25\n")
        self.assertEqual(main(need), 1)
        path.write_text("# channel way slot serial wait_us start_us units\nnano_decode out 0 1 3.5 100.25 7\nnano_hot out 0 1 2 1 70\n")
        self.assertEqual(main(["trace", str(path)]), 0)
        path.write_text("".join(f"nano_decode {way} 0 {i + 1} 1000 5 7\n" for i in range(MOE_LAYERS) for way in ("out", "back")))
        self.assertEqual(hop_waits(path, 1), [(MOE_LAYERS, MOE_LAYERS)])
        path.write_text("nano_decode out 0 1 3.5 100.25 7 1\n")
        self.assertEqual(main(["trace", str(path)]), 2)
        path.write_text("nano_decode out 0\n")
        self.assertEqual(main(["trace", str(path)]), 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "bisect", "decode", "drafts", "orders", "kernels"):
        p = sub.add_parser(name)
        p.add_argument("--card", type=int, default=1, help="HIP index of the card without HIP_VISIBLE_DEVICES")
        p.add_argument("--limit-s", type=int, default=1800, help="stop one process after this time")
        p.add_argument("--any-voltage", action="store_true", help="do not require 0 mV")
        if name == "kernels":
            p.add_argument("--bin-dir", required=True)
            continue
        p.add_argument("--igpu", type=int, default=0, help="HIP index of the iGPU")
        for flag in ("bin", "ckpt", "trunk", "out"):
            p.add_argument("--" + flag, required=True)
        p.add_argument("--ref-bin", help="binary of the integrated reference (default: --bin)")
        p.add_argument("--distinct", type=int, default=0, help="expert groups to load, 0: all")
        p.add_argument("--ids", help="int32 tokens of real text")
        p.add_argument("--cases", help="names or prefixes with a star, comma list")
        p.add_argument("--slots", type=int, default=16 if name in ("decode", "orders") else 8)
        if name == "drafts":
            p.add_argument("--prompts", required=True, help="int32 prompts, each after its length")
            p.add_argument("--overlay", required=True, help="a file for --draft-overlay")
        if name == "orders":
            p.add_argument("--prompts", required=True, help="the 16 prompts of draft-prompts.pl")
            p.add_argument("--orders", default="2,3,4,2", help="the launch orders of each work, in this sequence")
        p.add_argument("--context", type=int, default=8192 if name in ("decode", "drafts", "orders") else 40960)
        p.set_defaults(decode=False)
        p.add_argument("--chunks", type=int, default=0, help="prompt parts per layer, 0: the engine's default")
        p.add_argument("--order", type=int, default=0, help="launch order of the split modes")
        p.add_argument("--hot", help="list of hot experts: adds the hot-* cases and hot= in the split modes")
        p.add_argument("--hot-rows", type=int, default=0, help="narrowest pass with hot experts, 0: the engine's default")
        p.add_argument("--hot-off", action="store_true", help="the cases of --hot without hot= in the split modes")
        p.add_argument("--timeout-ms", type=int, default=0, help="wait limit of a hop, 0: the engine's default")
        p.add_argument("--trace", action="store_true", help="write the waits of the two-device modes")
        p.add_argument("--routes", action="store_true", help="also compare expert ids; hides ordering bugs")
        p.add_argument("--speed", action="store_true", help="add the speed cases")
        p.add_argument("--fault", action="store_true", help="end each split run with a lost hop: the card waits")
        p.add_argument("--fault-hot", action="store_true", help="the same with --modes two: the experts wait for nano_hot")
        if name == "run":
            p.add_argument("--modes", default="loopback,serial,two")
            p.add_argument("--keep-going", action="store_true", help="run the later modes after a difference")
        elif name == "bisect":
            p.add_argument("--mode", choices=("serial", "two"), default="serial")
    p = sub.add_parser("compare")
    p.add_argument("ref")
    p.add_argument("other")
    sub.add_parser("speed").add_argument("runs", nargs="+")
    p = sub.add_parser("trace")
    p.add_argument("file")
    p.add_argument("--need-hot", metavar="RUN.jsonl", help="fail unless passes of this run used hot experts")
    sub.add_parser("selftest")
    args = parser.parse_args(argv)
    try:
        if args.command == "selftest":
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(Selftest)
            return 0 if unittest.TextTestRunner().run(suite).wasSuccessful() else 1
        if args.command == "compare":
            ref = load(args.ref)[0]
            for line in coverage(ref):
                print("not covered: " + line)
            return 0 if report(args.other, ref, args.other) else 1
        if args.command == "speed":
            return speed(args.runs)
        if args.command == "trace":
            return trace(args.file, args.need_hot)
        return {"run": run, "bisect": bisect, "decode": decode, "drafts": drafts, "orders": orders,
                "kernels": kernels}[args.command](args)
    except (Broken, OSError) as e:
        print(f"nemo_split_check: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
