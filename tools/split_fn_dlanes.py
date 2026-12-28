#!/usr/bin/env python3
"""Client and verdicts of the GPU windows for decode lanes (CRUCIBLE_SPLIT=...,dlanes=2; runtime/decode_lanes.h).
tools/split_fn_dlanes.sh runs it in a window; no command here starts one.

  speed OUT --bin B --ckpt C --ids I   the same requests in turn as one, in lanes, and in lanes with the launch of wake=1.
                                       Names the keys that pay. It ends early when lanes cannot
  exact OUT --bin B --ckpt C --ids I   every case twice in one engine, first as one pass, then in lanes, row hashes on
  verdict OUT                          reads the result of one of them again

One start of the engine serves both sides: dlanetest=FILE names a file whose first word turns the lanes on and off
between two commands. The engine counts its passes in the same file. A case fails when those counters do not show that
the lanes ran where they should and stayed off where they should. Standard library only.
"""
import argparse
import json
import mmap
import statistics
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interleave_check  # noqa: E402
import split_fn_ref as ref  # noqa: E402
import split_fn_trace  # noqa: E402
from split_fn_ref import CheckError  # noqa: E402

COUNTS = ("on", "lanes", "cut", "whole", "rows", "wakes")
LANES, NO_WAKE = 1, 2  # the bits of `on`
EXTRA = {"CRUCIBLE_KV_CACHE_DTYPE": "q8"}  # as the production entry
# Drafts of each user: a pass has the sum of them plus one row a user, at most 32.
GROUPS = {2: (7, 2), 3: (7, 1, 4), 4: (6, 0, 3, 7), 5: (0, 7, 0, 2, 1), 6: (7, 1, 3, 5, 2, 4), 7: (3, 3, 3, 3, 3, 3, 3),
          8: (7, 1, 3, 2, 1, 4, 2, 1)}
FAR = 32768 - 24  # tokens of the long prompt of the case `far`: 8,192 blocks of 4 are the most of the short selection path
FAR_ALONE = 48  # tokens that its user decodes alone, across that border, before two others join


class Page:
    def __init__(self, path):
        path.write_bytes(bytes(64))
        self.path = path
        with path.open("r+b") as file:
            self.map = mmap.mmap(file.fileno(), 64)

    def set(self, on):
        self.map[:4] = struct.pack("<I", on)

    def read(self):
        return dict(zip(COUNTS, struct.unpack("<6I", self.map[:24])))


class Client(ref.Batch):
    def ask(self, name, ids, tokens, spec, fixed):
        """`fixed`: every pass has `spec` drafts, however unlikely they are."""
        rid = len(self.names) + 1
        self.names[rid], self.tokens[rid] = name, []
        self.command("open", request_id=rid,
                     request={"ids": ids, "max_tokens": tokens, "spec": spec, "draft_head": "64k",
                              "draft_q": 0.000001 if fixed else 0.3, "draft_adapt": 0, "stop_ids": [], "temperature": 0,
                              "cache_control": "bypass", **({"lookup": 0} if fixed else {})})
        return rid


def check_counts(name, on, before, after):
    """What a leg did, or CheckError when it did not take the path it is named after."""
    did = {key: after[key] - before[key] for key in COUNTS[1:]}
    if on & NO_WAKE and did["wakes"]:
        raise CheckError(f"{name}: wake is off, but {did['wakes']} launches ran")
    on &= LANES
    # A pass of one user with more than 8 rows (copies of its prompt, CRUCIBLE_SPEC_SPAN) runs as one: the output has both.
    if on and did["lanes"] == 0:
        raise CheckError(f"{name}: lanes are on, but {did['lanes']} passes ran in lanes and {did['whole']} as one")
    if not on and (did["lanes"] or did["whole"] == 0):
        raise CheckError(f"{name}: lanes are off, but {did['lanes']} passes ran in lanes and {did['whole']} as one")
    return did


def run_leg(batch, page, case, on, tag):
    """One case. Returns the tokens of each request, the counters and the time of the decode passes."""
    name, group, op, beside = case
    page.set(on)
    before = page.read()
    rids = [batch.ask(f"{tag}/{name}/{i}", *request) for i, request in enumerate(group)]
    batch.prefill(rids[0])
    if op == "far":
        while len(batch.tokens[rids[0]]) < FAR_ALONE and batch.live(rids[:1]):
            batch.command("spec_step", request_id=rids[0])
        cut = page.read()["cut"] - before["cut"]
        if on & LANES and cut == 0:
            raise CheckError(f"{tag}/{name}: the user alone never ran in lanes")
        if len(rids) > 1 and not batch.live(rids[:1]):
            raise CheckError(f"{tag}/{name}: the long user ended before the others joined")
    for rid in rids[1:]:
        batch.prefill(rid)
    extra = []
    if beside:
        extra = [batch.ask(f"{tag}/{name}/long", *beside)]
        batch.prefill(extra[0], beside=rids)
    begin, had, passes = time.monotonic(), sum(len(batch.tokens[r]) for r in rids), 0
    if op == "spec_step":
        while batch.live(rids):
            batch.command("spec_step", request_id=rids[0])
            passes += 1
    else:
        while len(batch.live(rids + extra)) == len(rids + extra):  # the timed part has all users
            batch.command("verify_step", request_ids=rids + extra)
            passes += 1
    seconds = time.monotonic() - begin
    count = sum(len(batch.tokens[r]) for r in rids) - had
    batch.drain("verify_step", rids + extra)
    did = check_counts(f"{tag}/{name}", on, before, page.read())
    if on & LANES and op == "spec_step" and did["cut"] != did["lanes"]:
        raise CheckError(f"{tag}/{name}: one user, but {did['lanes'] - did['cut']} passes dealt whole users")
    if on & LANES and op != "spec_step" and len(group) > 1 and did["lanes"] == did["cut"]:
        raise CheckError(f"{tag}/{name}: no pass dealt whole users")
    return {"tokens": [batch.tokens[r] for r in rids + extra], "did": did, "s": seconds, "count": count, "passes": passes}


def far_case(ids):
    """One user across the border of 32,768 tokens, where the selection of attention blocks takes another path, cut in two;
    then whole users beside it, more than 8 rows as one and at most 8 in a lane, which are two more paths."""
    long = ids.cut(30900) + ids.cut(FAR - 30900, 0, "code_5k")
    return ("far", [(long, 128, 7, True), (ids.cut(300, 5000), 40, 1, True), (ids.cut(337, 9000), 40, 4, True)], "far", None)


def exact_cases(ids, most):
    """`most`: dlaneusers=N. A case with more users would run as one on both sides."""
    texts = ("cc_code_0", "cc_prose_0", "cc_code_1", "cc_prose_1")
    cases = [(f"rows_{rows}", [(ids.cut(300 + 7 * rows, 900 * rows), 64, rows - 1, True)], "spec_step", None)
             for rows in range(2, 9)]
    cases += [(f"text_{t}", [(ids.prompt(t), 192, 7, False)], "spec_step", None) for t in texts]
    for users, drafts in GROUPS.items():
        cases.append((f"users_{users}", [(ids.cut(200 + 37 * i, 500 * i + 60 * users), 40, d, True)
                                         for i, d in enumerate(drafts)], "verify_step", None))
    cases.append(("texts_4", [(ids.prompt(t), 128, 7, False) for t in texts], "verify_step", None))
    cases.append(("beside", [(ids.cut(260 + 61 * i, 700 * i, "code_5k"), 160, 7, False) for i in range(3)], "verify_step",
                  (ids.cut(9000, 11), 12, 7, False)))
    cases = [c for c in cases if len(c[1]) + bool(c[3]) <= most]
    name, group, op, beside = far_case(ids)
    return cases + [(name, group if len(group) <= most else group[:1], op, beside)]


def lane_users(split):
    keys = dict(key.split("=", 1) for key in split.split(",") if "=" in key)
    if keys.get("dlanes") != "2":
        raise CheckError(f"--split {split} has no dlanes=2")
    return int(keys.get("dlaneusers", 6))


def compare_rows(path, at):
    """Row hashes of the first side (bytes up to at) against those of the second one. Returns the shared rows."""
    data = path.read_bytes()
    sides = []
    for part, name in ((data[:at], "one"), (data[at:], "lanes")):
        cut = path.with_suffix("." + name)
        cut.write_bytes(part)
        sides.append(interleave_check.load(cut))
    shared, bad = interleave_check.compare(sides[0][0], sides[1][0])
    if any(side[2] for side in sides) or bad or not shared:
        raise CheckError(f"{bad} of {shared} rows have other logits in lanes")
    if shared < 0.95 * max(len(sides[0][0]), len(sides[1][0])):
        raise CheckError(f"only {shared} rows are in both of {len(sides[0][0])} and {len(sides[1][0])}")
    return shared


def start(args, extra):
    if "," in str(args.out):
        raise CheckError("OUT must not have a comma")
    args.split += f",dlanetest={args.out / 'lanes.page'}"
    run = ref.Run(args, args.out)
    page = Page(args.out / "lanes.page")
    return run, page, EXTRA | extra


def finish(run, batch, proc):
    batch.check_done()
    proc.stdin.close()
    proc.wait()
    run.finish(proc)
    if "split: first decode pass in two lanes" not in run.log.read_text(errors="replace"):
        raise CheckError("the engine's log does not name a pass in two lanes")


def exact(args):
    ids = ref.Ids(args.ids)
    hashes = args.out / "rows.check"
    run, page, env = start(args, {"CRUCIBLE_INTERLEAVE_CHECK": str(hashes)})
    result, shared = {}, 0
    with run.serve(49152, env) as proc:
        batch = Client(proc)
        print(f"ready after {time.monotonic() - args.begin:.0f} s", flush=True)
        cases = exact_cases(ids, lane_users(args.split))
        for case in cases:
            if time.monotonic() - args.begin > args.enough:
                raise CheckError(f"no time left for {case[0]}")
            first = hashes.stat().st_size if hashes.exists() else 0
            one = run_leg(batch, page, case, 0, "one")
            middle = hashes.stat().st_size
            lanes = run_leg(batch, page, case, 1, "lanes")
            if one["tokens"] != lanes["tokens"]:
                raise CheckError(f"{case[0]}: other tokens in lanes")
            part = args.out / f"rows.{case[0]}"
            part.write_bytes(hashes.read_bytes()[first:])
            rows = compare_rows(part, middle - first)
            shared += rows
            result[case[0]] = {"rows": rows, "lanes": lanes["did"], "one": one["did"]}
            print(f"{case[0]:16} {rows:5} rows equal, {lanes['did']['lanes']:4} passes in lanes "
                  f"({lanes['did']['cut']} of one user, {lanes['did']['whole']} not), {one['did']['whole']:4} as one", flush=True)
        page.set(1)
        finish(run, batch, proc)
    if {c[0] for c in cases} != set(result):
        raise CheckError("cases are missing")
    (args.out / "exact.json").write_text(json.dumps({"cases": result, "rows": shared}))
    if any("interleave check: solo row" in line for line in (args.out / "engine.err").read_text(errors="replace").splitlines()):
        raise CheckError("a solo row's logits do not belong to its token")
    print(f"EXACT OK: {len(result)} cases, {shared} rows with equal logits and tokens")


# ---- Speed: which keys pay

ONE, IN_LANES, WAKE = "as one", "in lanes", "with wake"
PAGE = {ONE: NO_WAKE, IN_LANES: LANES | NO_WAKE, WAKE: LANES}
SOLO_GAIN, FOUR_GAIN = 1.08, 1.10  # r6-plan.md: less than this for one user or for four is not worth the lanes
MORE_GAIN = 1.02  # two, six and eight users: an equal speed is no reason to leave today's path
WAKE_GAIN, WAKE_LOSS = 1.01, 0.99


def speed_cases(ids):
    """Two stages. The second one runs only when the first one leaves lanes for several users a chance."""
    texts = [f"cc_{kind}_{i}" for i in range(4) for kind in ("code", "prose")]
    users = {n: (f"users_{n}", [(ids.prompt(t)[-800:], 128, 7, False) for t in texts[:n]], "verify_step", None)
             for n in (2, 4, 6, 8)}
    solo = [(f"solo_{t}", [(ids.prompt(t), 160, 7, False)], "spec_step", None) for t in texts[:4]]
    three = (ONE, IN_LANES, WAKE, WAKE, IN_LANES, ONE)
    two = (ONE, IN_LANES, IN_LANES, ONE)
    return [(c, three) for c in (*solo, users[2], users[4])], [(users[6], two), (users[8], two)]


def speed(args):
    ids = ref.Ids(args.ids)
    run, page, env = start(args, {})
    legs = []
    with run.serve(16384, env) as proc:
        batch = Client(proc)
        print(f"ready after {time.monotonic() - args.begin:.0f} s", flush=True)
        first, second = speed_cases(ids)
        for case in (first[0][0], first[-1][0]):  # the first launches of every shape
            for side in (ONE, WAKE):
                run_leg(batch, page, case, PAGE[side], "warm")
        for stage in (first, second):
            for case, order in stage:
                if time.monotonic() - args.begin > args.enough:
                    raise CheckError(f"no time left for {case[0]}")
                for side in order:
                    leg = run_leg(batch, page, case, PAGE[side], side)
                    if side == WAKE and leg["did"]["wakes"] < leg["passes"] // 2:
                        raise CheckError(f"{case[0]}: {leg['did']['wakes']} wake launches in {leg['passes']} passes")
                    legs.append({"case": case[0], "side": side, "tok_s": leg["count"] / leg["s"], "tokens": leg["tokens"],
                                 "pass_ms": 1e3 * leg["s"] / leg["passes"], "did": leg["did"]})
                    if leg["tokens"] != next(x for x in legs if x["case"] == case[0])["tokens"]:
                        raise CheckError(f"{case[0]}: other tokens {side}")
            if gains(legs)["solo", IN_LANES] < SOLO_GAIN:
                break  # no later number can make it a GO
        page.set(LANES)
        finish(run, batch, proc)
    (args.out / "speed.json").write_text(json.dumps(legs))
    print("\n== hops of the same start, for information; the passes in lanes are those with and without wake=1")
    try:
        split_fn_trace.report(args.out / "trace.txt")
    except split_fn_trace.Broken as error:
        print(f"no table: {error}")
    speed_verdict(legs)


def gains(legs):
    """{(case, side): tok/s against that of the passes as one, or for WAKE against that in lanes}, and "solo", the mean."""
    speeds = {}
    for leg in legs:
        speeds.setdefault((leg["case"], leg["side"]), []).append(leg["tok_s"])
    mean = {key: statistics.mean(values) for key, values in speeds.items()}
    result = {(case, side): mean[case, side] / mean[case, {IN_LANES: ONE, WAKE: IN_LANES}[side]]
              for case, side in mean if side != ONE}
    for side in (IN_LANES, WAKE):
        result["solo", side] = statistics.geometric_mean([v for (c, x), v in result.items() if c.startswith("solo") and x == side])
    return result


def winner(gain):
    """The keys that pay, None when lanes do not."""
    lanes = {case: value for (case, side), value in gain.items() if side == IN_LANES}
    if lanes["solo"] < SOLO_GAIN:
        return None
    users = 1
    if lanes["users_2"] >= MORE_GAIN:
        users = 2
        if lanes["users_4"] >= FOUR_GAIN:
            users = 4
            for more in (6, 8):
                if users == more - 2 and lanes.get(f"users_{more}", 0) >= MORE_GAIN:
                    users = more
    wake = gain["solo", WAKE] >= WAKE_GAIN and all(gain[f"users_{n}", WAKE] >= WAKE_LOSS for n in (2, 4))
    return f"dlanes=2,dlaneusers={users}" + (",wake=1" if wake else "")


def speed_verdict(legs):
    sides = (ONE, IN_LANES, WAKE)
    print("\n" + f"{'case':18}" + "".join(f"{side:>11}" for side in sides) + " tok/s" + "".join(f"{side:>11}" for side in sides) + " ms a pass")
    for case in dict.fromkeys(leg["case"] for leg in legs):
        mine = [leg for leg in legs if leg["case"] == case]
        if any(leg["tokens"] != mine[0]["tokens"] for leg in mine):
            raise CheckError(f"{case}: the tokens of two legs differ")
        cells = [[f"{statistics.mean(x):11.2f}" if (x := [leg[key] for leg in mine if leg["side"] == side]) else f"{'-':>11}"
                  for side in sides] for key in ("tok_s", "pass_ms")]
        did = [leg["did"] for leg in mine if leg["side"] != ONE]
        lanes, whole = (sum(d[key] for d in did) for key in ("lanes", "whole"))
        print(f"{case:18}" + "".join(cells[0]) + "      " + "".join(cells[1]) + f"   {lanes / (lanes + whole):4.0%} of the passes in lanes")
    gain = gains(legs)
    for (case, side), value in gain.items():
        print(f"{case:18} {side:10} {value - 1:+7.1%} against {ONE if side == IN_LANES else IN_LANES}")
    print(f"SPEED OK: {len(legs)} legs with equal tokens, the counters show both paths")
    keys = winner(gain)
    if keys:
        print(f"GO: {keys}")
    else:
        print(f"NO-GO: one user gains less than {SOLO_GAIN - 1:.0%}" +
              (f"; four users gain {gain['users_4', IN_LANES] - 1:.0%}, but no key gives lanes to several users alone"
               if gain["users_4", IN_LANES] >= FOUR_GAIN else ""))


def verdict(args):
    if (args.out / "speed.json").is_file():
        speed_verdict(json.loads((args.out / "speed.json").read_text()))
    elif (args.out / "exact.json").is_file():
        done = json.loads((args.out / "exact.json").read_text())
        print(f"EXACT OK: {len(done['cases'])} cases, {done['rows']} rows")
    else:
        raise CheckError(f"no finished run in {args.out}")


def main(argv):
    begin = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("exact", "speed", "verdict"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--bin")
    parser.add_argument("--ckpt")
    parser.add_argument("--ids")
    parser.add_argument("--split", help="default: 1,dlanes=2,dlaneusers=8, and wake=1 for speed")
    parser.add_argument("--lanes", type=int, default=3, help="chunks=N, the lanes of a prompt")
    parser.add_argument("--limit", type=float, default=540, help="seconds before the engine is killed")
    parser.add_argument("--enough", type=float, default=480, help="seconds after which no new case starts")
    args = parser.parse_args(argv)
    args.begin = begin
    args.split = args.split or "1,dlanes=2,dlaneusers=8" + (",wake=1" if args.what == "speed" else "")
    if args.what != "verdict" and not (args.bin and args.ckpt and args.ids):
        parser.error("--bin, --ckpt and --ids are needed")
    try:
        {"exact": exact, "speed": speed, "verdict": verdict}[args.what](args)
    except (CheckError, OSError, ValueError) as error:
        print(f"DLANES FAIL {args.what}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
