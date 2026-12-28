#!/usr/bin/env python3
"""Decode passes of the Flash-Next two-device split, by users and rows, from a trace file (CRUCIBLE_SPLIT=...,trace=FILE).

  split_fn_trace.py TRACE [--layers 48] [--min-passes 5]
  split_fn_trace.py selftest

One pass has one hop of the channel fn_decode for each layer whose experts are on the integrated GPU (48 without
local=N). A pass in two decode lanes (dlanes=2) has two for each layer, lane 1 and lane 2 in turn: 96. The columns of a
hop: `units` is the row count of its lane or pass, `lane` is 0 for a pass that runs as one, `users` counts the whole pass.
An engine without dlanes=2 does not write the last two. Such passes are listed under 0 users, which means unknown: they
have a time, but no ratio, because one user's cheap rows must not stand for the half of a pass of many users.

Time of a device in a pass: from the end of each of its waits to the start of its next one. The last hop of a pass has no
next wait in the pass, so its time is not in the sum. A wait starts when its kernel starts: a pass that the host enqueues
slowly looks longer than its kernels are. `span` is the time from the end of the first wait to the end of the last one on
the integrated GPU: compare it between passes as one and passes in lanes of the same users and rows.

Eight rows of one user choose other experts than one row of each of eight users, so passes are compared only when users
and rows fit: half of a pass of one user is one user with half the rows, half of a pass of N users is N / 2 users with
half the rows. Decode lanes pay only when that half costs the integrated GPU at most 0.63 of the whole. The table has the
ratio for the passes that run as one. `~` marks a half that no pass had: its time is interpolated between the next row
counts of the same number of users.
"""
import argparse
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

GO = 0.63
CHANNEL = "fn_decode"


class Broken(Exception):
    pass


def sections(path):
    """The hops of each engine start in the file, {serial: {way: (wait us, start us, (rows, lane, users))}}, and the lost receives."""
    parts, lost, any_line = [{}], 0, False
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.startswith("#"):
            if "not recorded" in line:
                lost += int(line.split()[1])
            elif parts[-1]:
                parts.append({})  # the engine appends to the file: the serials start again
            continue
        fields = line.split()
        if len(fields) in (5, 6):
            raise Broken(f"{path}:{number}: a trace without the column `units`. An older engine wrote it")
        if len(fields) not in (7, 9) or fields[1] not in ("out", "back"):
            raise Broken(f"{path}:{number}: not a trace line")
        any_line = True
        if fields[0] == CHANNEL:
            parts[-1].setdefault(int(fields[3]), {})[fields[1]] = (float(fields[4]), float(fields[5]), tuple(map(int, fields[6:])) + (0, 0) * (len(fields) == 7))
    if not any_line:
        raise Broken(f"{path}: no receives")
    return [p for p in parts if p], lost


def busy(stamps):
    """Time between the waits, in ms. The clock of a device counts up through a pass."""
    return sum(after[1] - before[1] - before[0] for before, after in zip(stamps, stamps[1:])) / 1e3


def passes(hops, layers):
    """[((users, (rows of each lane)), iGPU ms, card ms, iGPU span ms)] of one engine start, and the number of hops
    without a whole pass at the end."""
    serials = sorted(hops)
    if serials != list(range(serials[0], serials[0] + len(serials))):
        raise Broken("hops are missing in the middle: the others cannot be assigned to passes")
    result, at = [], 0
    while at < len(serials):
        labels = {stamp[2] for stamp in hops[serials[at]].values()}
        lanes = 2 if any(label[1] for label in labels) else 1
        size = layers * lanes
        if at + size > len(serials):
            break
        group = [hops[s] for s in serials[at:at + size]]
        if any(len(h) != 2 for h in group):
            raise Broken(f"hop {serials[at]} to {serials[at + size - 1]}: a receive is missing")
        # Every layer must look like the first one: the same rows and users, and lane 1 before lane 2.
        seen = [{stamp[2] for h in group[lane::lanes] for stamp in h.values()} for lane in range(lanes)]
        first = [next(iter(labels)) for labels in seen]
        if (any(len(labels) != 1 for labels in seen) or len({f[2] for f in first}) != 1 or
                [f[1] for f in first] != ([1, 2] if lanes == 2 else [0]) or any(f[0] == 0 for f in first) or (lanes == 2 and first[0][2] == 0)):
            raise Broken(f"hop {serials[at]}: a pass of {size} hops has the rows, lanes and users "
                         f"{sorted(set().union(*seen))}. Check --layers")
        out = [h["out"] for h in group]
        span = (out[-1][1] + out[-1][0] - out[0][1] - out[0][0]) / 1e3
        result.append(((first[0][2], tuple(f[0] for f in first)), busy(out), busy([h["back"] for h in group]), span))
        at += size
    return result, len(serials) - at


def time_at(table, rows):
    """(ms, measured) for a row count: the median, or a line between the next row counts. None outside of them."""
    if rows in table:
        return table[rows], True
    below, above = max((r for r in table if r < rows), default=None), min((r for r in table if r > rows), default=None)
    if below is None or above is None:
        return None
    return table[below] + (table[above] - table[below]) * (rows - below) / (above - below), False


def report(path, layers=48, least=5):
    """Prints the tables. Returns the mean iGPU ratio over the passes that run as one, None without one."""
    parts, lost = sections(path)
    if not parts:
        raise Broken(f"{path}: no hops of {CHANNEL}")
    if lost:
        raise Broken(f"{path}: {lost} receives not recorded, so the hops cannot be assigned to passes")
    found, rest = [], 0
    for hops in parts:
        more, left = passes(hops, layers)
        found += more
        rest += left
    by_kind = {}
    for kind, *times in found:
        by_kind.setdefault(kind, []).append(times)
    laned = sum(len(kind[1]) == 2 for kind, *_ in found)
    print(f"{len(found)} decode passes, {laned} of them in two lanes, {len(parts)} engine starts" +
          (f", {rest} hops of a pass that did not end" if rest else ""))
    print(f"{'users':>5} {'rows':>7} {'passes':>7} {'iGPU ms':>9} {'card ms':>9} {'span ms':>9}   medians")
    whole, lanes = {}, {}  # (users, rows): medians
    for (users, rows), times in sorted(by_kind.items()):
        middle = [statistics.median(column) for column in zip(*times)]
        few = len(times) < least
        print(f"{users:5} {'+'.join(map(str, rows)):>7} {len(times):7} {middle[0]:9.2f} {middle[1]:9.2f} {middle[2]:9.2f}" +
              ("   too few, not used below" if few else ""))
        if not few:
            (whole if len(rows) == 1 else lanes)[users, sum(rows)] = (*middle, len(times))
    both = sorted(whole.keys() & lanes.keys())
    if both:
        print(f"\n{'users':>5} {'rows':>4} {'as one':>9} {'in lanes':>9}   span, ms")
        for kind in both:
            print(f"{kind[0]:5} {kind[1]:4} {whole[kind][2]:9.2f} {lanes[kind][2]:9.2f}   {lanes[kind][2] / whole[kind][2] - 1:+.1%}")
    print(f"\n{'users':>5} {'rows':>4} {'half':>9} {'iGPU half/all':>14} {'card half/all':>14}")
    total = weight = 0
    for (users, rows), times in sorted(whole.items()):
        if rows < 2 or not users:
            continue
        half_users, half = (users + 1) // 2, (rows + 1) // 2  # an odd pass waits for its larger half
        name = f"{half_users}u {half}r"
        shares = [(time_at({r: t[device] for (u, r), t in whole.items() if u == half_users}, half), times[device])
                  for device in (0, 1)]
        if shares[0][0] is None:
            print(f"{users:5} {rows:4} {name:>9}   no pass of so many users with so few rows")
            continue
        cells = [f"{'' if part[1] else '~'}{part[0] / all_rows:.3f}" for part, all_rows in shares]
        print(f"{users:5} {rows:4} {name:>9} {cells[0]:>14} {cells[1]:>14}")
        total += shares[0][0][0] / shares[0][1] * times[3]
        weight += times[3]
    if not weight:
        print("\nNO ANSWER: no pass that runs as one has a time for half of it")
        return None
    ratio = total / weight
    print(f"\n{'GO' if ratio <= GO else 'NO-GO'} for decode lanes: half a pass costs the iGPU {ratio:.3f} of the whole, "
          f"mean over {weight} passes (limit {GO})")
    return ratio


# ---- Selftest

class Selftest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "trace.txt"

    def write(self, kinds, cost, layers=48, header="# channel way slot serial wait_us start_us units [lane users]"):
        """A trace of passes (users, rows) or (users, (rows A, rows B)), where a hop costs cost(users, rows) us on the
        iGPU and 100 us on the card."""
        lines, serial, clock = [header], 0, [1000.0, 5000.0]
        for users, rows in kinds:
            lanes = [(rows, 0)] if isinstance(rows, int) else [(rows[0], 1), (rows[1], 2)]
            for _ in range(layers):
                for count, lane in lanes:
                    serial += 1
                    for way, spent in enumerate((cost(users, count), 100.0)):
                        lines.append(f"{CHANNEL} {('out', 'back')[way]} 0 {serial} 7.50 {clock[way]:.2f} {count}" +
                                     (f" {lane} {users}" if users else ""))
                        clock[way] += 7.5 + spent
                    lines.append(f"fn_prompt out 0 {serial} 3 4 0")
            clock = [c + 900 for c in clock]  # the host between two passes: in no sum
        return "\n".join(lines) + "\n"

    def test_ratio(self):
        self.path.write_text(self.write([(1, 4)] * 6 + [(1, 8)] * 6, lambda u, r: 100 + 10 * r))
        parts, lost = sections(self.path)
        found, rest = passes(parts[0], 48)
        self.assertEqual((len(found), rest, lost), (12, 0, 0))
        self.assertEqual(found[0][0], (1, (4,)))
        self.assertAlmostEqual(found[0][1], 47 * 0.14, places=6)
        self.assertAlmostEqual(found[0][2], 47 * 0.1, places=6)
        self.assertAlmostEqual(found[0][3], 47 * 0.1475, places=6)
        self.assertAlmostEqual(report(self.path), 140 / 180, places=6)  # 4 rows have no half

    def test_users_are_not_mixed(self):
        # The invalid 0.509 came from one user's cheap rows as the half of a pass of many users.
        cost = {(1, 8): 60.0, (4, 8): 110.0, (8, 16): 170.0}
        self.path.write_text(self.write([(1, 8)] * 9 + [(4, 8)] * 5 + [(8, 16)] * 5, lambda u, r: cost[u, r]))
        self.assertAlmostEqual(report(self.path), 110 / 170, places=6)
        self.path.write_text(self.write([(1, 8)] * 9 + [(8, 16)] * 5, lambda u, r: cost[u, r]))
        self.assertIsNone(report(self.path))

    def test_lanes(self):
        mixed = [(1, 8), (1, (4, 4)), (3, (5, 4)), (1, 8), (2, (2, 1))] * 5
        self.path.write_text(self.write(mixed, lambda u, r: 10.0 * r))
        found, rest = passes(sections(self.path)[0][0], 48)
        self.assertEqual((len(found), rest), (25, 0))
        self.assertEqual([f[0] for f in found[:5]], [(1, (8,)), (1, (4, 4)), (3, (5, 4)), (1, (8,)), (2, (2, 1))])
        self.assertAlmostEqual(found[1][1], 95 * 0.04, places=6)
        report(self.path)
        text = self.path.read_text()
        swapped = text.replace(" 4 1 1\n", " 4 9 1\n").replace(" 4 2 1\n", " 4 1 1\n").replace(" 4 9 1\n", " 4 2 1\n")
        self.path.write_text(swapped)
        self.assertEqual(main([str(self.path)]), 2)  # lane 2 before lane 1

    def test_go_and_interpolation(self):
        self.path.write_text(self.write([(1, 2)] * 5 + [(1, 6)] * 5 + [(1, 8)] * 5, lambda u, r: 10.0 * r))
        self.assertAlmostEqual(report(self.path), 0.5, places=6)  # 3 and 4 rows between 2 and 6
        self.assertEqual(time_at({2: 1.0, 6: 3.0}, 4), (2.0, False))
        self.assertEqual(time_at({2: 1.0, 6: 3.0}, 6), (3.0, True))
        self.assertIsNone(time_at({2: 1.0}, 1))
        self.assertEqual(main([str(self.path)]), 0)

    def test_two_starts_and_an_open_pass(self):
        one = self.write([(1, 4)] * 5 + [(1, 8)] * 5, lambda u, r: 10.0 * r)
        self.path.write_text(one + "\n".join(one.splitlines()[:-30]) + "\n")
        self.assertAlmostEqual(report(self.path), 0.5, places=6)

    def test_unknown_users(self):
        # The form of dlanes=1, and of the engines before it: times, no ratio.
        self.path.write_text(self.write([(0, 4)] * 5 + [(0, 8)] * 5, lambda u, r: 10.0 * r))
        found, _ = passes(sections(self.path)[0][0], 48)
        self.assertEqual(found[0][0], (0, (4,)))
        self.assertAlmostEqual(found[0][1], 47 * 0.04, places=6)
        self.assertIsNone(report(self.path))

    def test_too_few(self):
        self.path.write_text(self.write([(1, 4)] * 2 + [(1, 8)] * 5, lambda u, r: 10.0 * r))
        self.assertIsNone(report(self.path))
        self.assertEqual(main([str(self.path)]), 1)

    def test_layers(self):
        self.path.write_text(self.write([(1, 4)] * 5 + [(1, 8)] * 5, lambda u, r: 10.0 * r, layers=40))
        self.assertEqual(main([str(self.path)]), 2)
        self.assertEqual(main([str(self.path), "--layers", "40"]), 0)

    def test_broken(self):
        good = self.write([(1, 4)] * 5 + [(1, 8)] * 5, lambda u, r: 10.0 * r)
        lines = good.splitlines()
        for bad in ("", "x\n", "fn_decode out 0 1 3.5\n", "fn_decode out 0 1 3.5 100.25\n", "fn_decode out 0 1 3.5 100.25 8 1\n",
                    "fn_prompt out 0 1 3 4 0\n",
                    good + "# 464 receives not recorded: the ring was full\n", "\n".join(lines[:40] + lines[43:]) + "\n",
                    "\n".join(lines[:40] + lines[41:]) + "\n"):
            self.path.write_text(bad)
            self.assertEqual(main([str(self.path)]), 2, bad[:60])


def main(argv):
    if argv[:1] == ["selftest"]:
        tests = unittest.defaultTestLoader.loadTestsFromTestCase(Selftest)
        return 0 if unittest.TextTestRunner().run(tests).wasSuccessful() else 1
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace")
    parser.add_argument("--layers", type=int, default=48, help="layers with experts on the integrated GPU")
    parser.add_argument("--min-passes", type=int, default=5, help="passes that a row count needs")
    args = parser.parse_args(argv)
    try:
        return 1 if report(args.trace, args.layers, args.min_passes) is None else 0
    except (Broken, OSError) as error:
        print(f"split_fn_trace: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
