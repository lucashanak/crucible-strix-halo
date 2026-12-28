#!/usr/bin/env python3
"""Reports of the GPU windows of nlanes=2 (prompt lanes of Mistral 5 Nano).

  launch ONE TWO        GO or NO-GO of the time-* cases of nemochonk_split_live --lanes --one ONE --out TWO: at least 10 %
                        faster launches, same tokens and logits, the lanes ran
  exact ONE TWO REF...  the lane-* cases of such a run, and its other cases against stored runs of the integrated engine
  overlap TRACE         only the overlap of a trace with lanes
  selftest              the rules on made-up data
"""
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAYERS = 28            # hops of one lane in a launch
GAIN = 0.10            # least gain of a launch of 16,384 rows
USUAL_16K_S = 2.70     # such a launch as one: hop trace of 28 Dec 2026
LAUNCHES = {"8k": 1, "16k": 1, "burst": 1, "100k": 6}  # launches of 8,192 rows or more in the time-* cases
WHOLE = ("lane-p8191", "lane-between-pack")  # cases that must run as one
EITHER = ("lane-between",)  # its other streams may end before the prompt does: the rest of the prompt then runs in lanes


def lanes_ran(case):
    """What is wrong with the lanes of a case of the run with nlanes=2, or None."""
    n = case["lanes"]["launches"]
    if case["case"] in WHOLE:
        return f"{n} launches in lanes, none was allowed" if n else None
    return None if n or case["case"] in EITHER else "no launch in lanes: the case proves nothing"


def checker():
    spec = importlib.util.spec_from_file_location("nemo_split_check", HERE / "nemo_split_check.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    return check


def load(path):
    return checker().load(path)[0]


def differences(one, two):
    """Faults of the lanes cases `two` against the same cases as one launch."""
    bad, _ = checker().compare(one, two)
    bad += [f"{n}: {what}" for n, c in two.items() if (what := lanes_ran(c))]
    return bad + [f"{n}: the reference used lanes" for n, c in one.items() if c["lanes"]["launches"]]


def exact(one, two, stored):
    """The lane-* cases against ONE, all others against the stored runs of the integrated engine."""
    check, a, b = checker(), load(one), load(two)
    lanes = {n: c for n, c in b.items() if n.startswith(("lane-", "time-"))}
    plain = {n: c for n, c in b.items() if n not in lanes}
    refs = {}
    for path in stored:
        refs |= {n: c for n, c in load(path).items() if n in plain}
    if not lanes or not plain:
        raise SystemExit("NO-GO exact: the run has no cases of one kind")
    bad = differences({n: c for n, c in a.items() if n in lanes}, lanes) + check.compare(refs, plain)[0]
    if not check.launch_report("two", plain, 4):
        bad.append("the decode passes did not use the launches of order 4")
    used = [n for n, c in plain.items() if c["lanes"]["launches"]]
    if not used:
        bad.append("no stored case used the lanes")
    for line in bad:
        print("NO-GO", line)
    if not bad:
        print(f"GO    exactness: {len(lanes)} cases as one launch and in lanes, {len(plain)} cases against the stored references; "
              f"lanes ran in {len(used)} of these: {' '.join(used)}")
    return 1 if bad else 0


# ---- Trace.

def hops(path):
    """The prompt hops of a trace: {way: [(lane, start_s, wait_s)]} in the order of their serials."""
    found = {"out": [], "back": []}
    for line in Path(path).read_text().splitlines():
        w = line.split()
        if not w or w[0] != "nano_prompt":
            continue
        found[w[1]].append((int(w[3]), int(w[7]) if len(w) > 7 else 0, float(w[5]) / 1e6, float(w[4]) / 1e6))
    return {way: [h[1:] for h in sorted(rows)] for way, rows in found.items()}


def launches(rows):
    """Cuts the hops of one way into launches: (lanes, [hops])."""
    out, i = [], 0
    while i < len(rows):
        n = 2 * LAYERS if rows[i][0] else LAYERS
        if len(rows) - i < n:
            break
        part = rows[i:i + n]
        if rows[i][0] and [h[0] for h in part] != [1, 2] * LAYERS:
            raise ValueError("the lanes of a launch are not in the order 1 2 1 2")
        out.append((2 if rows[i][0] else 1, part))
        i += n
    return out


def overlap(rows):
    """Share of the hops of lane B whose rows had already arrived when the experts of lane A ended (a wait below 1 ms). The
    `back` stream waits exactly until then, so such a copy ran beside that wait. Behind it, each would wait for a whole copy."""
    waits = [h[2] for n, part in launches(rows) if n == 2 for h in part[2:] if h[0] == 2]
    if not waits:
        raise ValueError("no launch in lanes in the trace")
    return sum(w < 1e-3 for w in waits) / len(waits), 1e3 * statistics.median(waits)


def show_overlap(path):
    share, wait = overlap(hops(path)["out"])
    print(f"OVERLAP {'YES' if share >= 0.25 else 'NO'}: {100 * share:.0f} % of the copies of lane B arrived while `back` of lane A "
          f"waited, median wait of the experts {wait:.2f} ms")
    return share >= 0.25


# ---- Launch times.

def launch(one, two):
    """GO or NO-GO of the first window: the time-* cases of a run with --one FILE."""
    a, b = load(one), load(two)
    bad = differences({n: c for n, c in a.items() if n.startswith("time-")}, {n: c for n, c in b.items() if n.startswith("time-")})
    gains = {}
    for kind, launches in LAUNCHES.items():
        names = [n for n in b if n.startswith(f"time-{kind}-")]
        if not names:
            raise SystemExit(f"NO-GO no case time-{kind}")
        s, t = (statistics.median(r[n]["packed_s"] or r[n]["prefill_s"] for n in names) for r in (a, b))
        gains[kind] = 1 - t / s
        print(f"{kind:6} {s:7.3f} -> {t:7.3f} s  {-100 * gains[kind]:+6.1f} %  (runs: "
              + ", ".join(f"{r[n]['packed_s'] or r[n]['prefill_s']:.3f}" for r in (a, b) for n in names) + ")")
        bad += [f"{n}: {b[n]['lanes']['launches']} launches in lanes, {launches} expected"
                for n in names if b[n]["lanes"]["launches"] < launches]
    s16 = statistics.median(a[n]["prefill_s"] for n in a if n.startswith("time-16k-"))
    if abs(s16 / USUAL_16K_S - 1) > 0.08:
        print(f"NOTE  16,384 rows as one launch took {s16:.2f} s, usually {USUAL_16K_S:.2f} s: this machine state is not the usual one")
    bad += [f"{k}: {100 * gains[k]:.1f} % faster, {100 * GAIN:.0f} % needed" for k in ("16k", "100k") if gains[k] < GAIN]
    bad += [f"{k}: {-100 * gains[k]:.1f} % slower" for k in ("8k", "burst") if gains[k] < -0.02]
    for line in bad:
        print("NO-GO", line)
    if not bad:
        print(f"GO    launches: 16K {100 * gains['16k']:.1f} %, 100K {100 * gains['100k']:.1f} % faster, same tokens and logits")
    return 1 if bad else 0


# ---- Selftest.

def selftest():
    import tempfile

    def trace(path, lanes, wait):
        lines, serial, t = ["# channel way slot serial wait_us start_us units"], 0, 0.0
        for _ in range(8):
            for _ in range(LAYERS):
                for lane in ((1, 2) if lanes else (0,)):
                    serial += 1
                    for way in ("out", "back"):
                        lines.append(f"nano_prompt {way} {serial % 2} {serial} {wait:.2f} {t:.2f} 0" + (f" {lane} 1" if lanes else ""))
                    t += 35000 if lanes else 90000
        Path(path).write_text("\n".join(lines) + "\n")

    def case(name, seconds, launches, token=5, row="aa", order=None):
        packed = seconds if "burst" in name else 0
        return {"case": name, "input": name, "finite": True, "widest": 20, "prefill_s": seconds, "packed_s": packed,
                "order": 4, "lanes": {"launches": launches, "rows": 0, "whole": 0},
                "launches": {"layers": 28, "first": 28 if order is None else 0, "hot": 0, "narrow": 0, "up4": 0},
                "streams": [{"tokens": [token], "rows": [row], "cached": 0, "proposed": 1, "accepted": 1}]}

    def write(path, cases):
        Path(path).write_text("\n".join(json.dumps(r) for r in ({"meta": {}}, *cases, {"end": True})) + "\n")

    names = ("8k-a", "16k-a", "burst-a", "8k-b", "16k-b", "burst-b", "100k-b")
    usual = {"8k": 1.35, "16k": 2.70, "burst": 2.65, "100k": 17.0}

    def times(path, factor, ran, **other):
        def one(n):
            kind = n.split("-")[0]
            return case("time-" + n, usual[kind] * factor.get(kind, 0.8), LAUNCHES[kind] if ran else 0)
        cases = [one(n) for n in names]
        cases[1] |= other
        write(path, cases)

    with tempfile.TemporaryDirectory() as d:
        a, b, r = Path(d) / "one", Path(d) / "two", Path(d) / "ref"
        base = dict.fromkeys(usual, 1.0)
        times(a, base, False)
        times(b, {}, True)
        assert launch(a, b) == 0
        for factor, other in (({"16k": 0.92}, {}), ({"100k": 0.92}, {}), ({"8k": 1.03}, {}), ({"burst": 1.03}, {}),
                              ({}, {"lanes": {"launches": 0}}), ({}, {"finite": False}),
                              ({}, {"streams": case("x", 1, 1, row="bb")["streams"]}),
                              ({}, {"streams": case("x", 1, 1, token=6)["streams"]})):
            times(b, factor, True, **other)
            assert launch(a, b) == 1, (factor, other)
        times(b, {}, False)
        assert launch(a, b) == 1  # the lanes never ran

        lane = [case("lane-p8192", 1, 1), case("lane-between", 1, 0), case("lane-between-pack", 1, 0)]
        stored = [case("p16500-s5", 1, 0), case("p129-s5", 1, 0)]
        write(a, [case("lane-p8192", 1, 0), case("lane-between", 1, 0), case("lane-between-pack", 1, 0)])
        write(r, stored + [case("unused", 1, 0)])
        good = [case("p16500-s5", 1, 1), case("p129-s5", 1, 0)]
        write(b, lane + good)
        assert exact(a, b, [r]) == 0
        write(b, [lane[0], case("lane-between", 1, 1), lane[2], *good])
        assert exact(a, b, [r]) == 0
        for wrong in ([case("lane-p8192", 1, 1, row="bb"), *lane[1:], *good], [*lane[:2], case("lane-between-pack", 1, 1), *good],
                      [*lane, case("p16500-s5", 1, 1, token=6), good[1]], [*lane, *stored],
                      [*lane, case("p16500-s5", 1, 1, order=0), good[1]]):
            write(b, wrong)
            assert exact(a, b, [r]) == 1, wrong

        trace(Path(d) / "early", True, 10.0)
        trace(Path(d) / "late", True, 4200.0)
        assert show_overlap(Path(d) / "early") and not show_overlap(Path(d) / "late")
    assert lanes_ran({"case": "lane-p8191", "lanes": {"launches": 3}})
    print("nemo_lanes_window: ok")
    return 0


def main(a):
    if a[:1] == ["launch"] and len(a) == 3:
        return launch(a[1], a[2])
    if a[:1] == ["exact"] and len(a) >= 4:
        return exact(a[1], a[2], a[3:])
    if a[:1] == ["overlap"] and len(a) == 2:
        return 0 if show_overlap(a[1]) else 1
    if a == ["selftest"]:
        return selftest()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
