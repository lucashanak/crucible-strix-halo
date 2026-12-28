"""CPU test of tools/split_fn_dlanes.py and tools/split_fn_dlanes.sh against a fake engine: both sides of one start, the
counters as proof of the path, and that other tokens, other hashes and a path that did not run are found.
Run: python3 -m unittest discover -s tests/split_flashnext"""
import contextlib
import fcntl
import io
import os
import subprocess
import time
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import split_fn_dlanes  # noqa: E402
import split_fn_ref  # noqa: E402

FAKE = r'''#!@PYTHON@
"""A stand-in for `crucible serve --streams`: tokens depend on the ids only, passes count in the lanes' page."""
import hashlib, json, mmap, os, struct, sys
bad = os.environ.get("FAKE_BAD", "")
split = os.environ["CRUCIBLE_SPLIT"]
assert split.startswith("1,") and ",dlanes=2" in split and os.environ["HIP_VISIBLE_DEVICES"] == "1,0", split
assert os.environ["CRUCIBLE_KV_CACHE_DTYPE"] == "q8" and "--conversation-cache-mib" in sys.argv
print("split: dense on device 0, experts on device 1", file=sys.stderr)
if bad == "die": sys.exit("load error: no memory")
page_file = open(split.split("dlanetest=")[1].split(",")[0], "r+b")
page = mmap.mmap(page_file.fileno(), 64)
trace = open(split.split("trace=")[1], "a")
print("# channel way slot serial wait_us start_us units [lane users]", file=trace)
check = os.environ.get("CRUCIBLE_INTERLEAVE_CHECK")
most = int(split.split("dlaneusers=")[1].split(",")[0]) if "dlaneusers=" in split else 6
serial, clock = 0, 0.0
live = {}

def say(**event): print(json.dumps(event), flush=True)

def count(rows, users):
    """The page after one verify pass, and its hops."""
    global serial, clock
    on, lanes, cut, whole, total, wakes = struct.unpack("<6I", page[:24])
    wakes += "wake=1" in split and (not on & 2 or bad == "wake_on") and bad != "wake_off"
    use = (on & 1 or bad == "stuck_on") and bad != "stuck_off" and rows >= 2 and users <= most
    if use: lanes += 1; cut += users == 1; total += rows
    elif rows >= 2: whole += 1
    page[4:24] = struct.pack("<5I", lanes, cut, whole, total, wakes)
    parts = [((rows + 1) // 2, 1), (rows // 2, 2)] if use else [(rows, 0)]
    for _ in range(0 if check else 48):
        for r, lane in parts:
            serial += 1
            for way in ("out", "back"):
                print("fn_decode", way, 0, serial, "5.00", f"{clock:.2f}", r, lane, users, file=trace)
            clock += 5 + 10 * r
    return use

def emit(rid, n, lanes):
    r = live[rid]
    for _ in range(n):
        if r["at"] == r["max"]: break
        token = 1000 + hashlib.sha256(repr((r["key"], r["at"])).encode()).digest()[0]
        if lanes and bad == "tokens" and r["at"] == 20: token += 1
        if check:
            value = "beef" if lanes and bad == "hash" and r["at"] == 20 else "abcd"
            with open(check, "a") as f: print("row", r["key"][:16], r["size"] + r["at"], token, value, file=f)
        r["at"] += 1
        say(event="token", request_id=rid, id=token)
    if r["at"] == r["max"]:
        say(event="done", request_id=rid, completion_tokens=r["at"])
        del live[rid]

say(event="ready")
for line in sys.stdin:
    c = json.loads(line)
    op = c["op"]
    if op == "open":
        q = c["request"]
        live[c["request_id"]] = {"key": hashlib.sha256(repr(q["ids"]).encode()).hexdigest(), "size": len(q["ids"]), "at": 0, "max": q["max_tokens"], "spec": q["spec"]}
    elif op == "prefill":
        for rid in c.get("request_ids", []): emit(rid, 1, False)
        emit(c["request_id"], 1, False)
    else:
        rids = [c["request_id"]] if op == "spec_step" else c["request_ids"]
        lanes = count(sum(1 + live[r]["spec"] for r in rids), len(rids))
        for rid in rids: emit(rid, 3, lanes)
    say(event="batch_end", engine_s=0.001)
if struct.unpack("<5I", page[:20])[1] and bad != "silent":
    print("split: first decode pass in two lanes: 4 and 4 rows, users: 1", file=sys.stderr)
'''


class Windows(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tree = Path(folder.name)
        (self.tree / "build/bin").mkdir(parents=True)
        self.bin = self.tree / "build/bin/crucible"
        self.bin.write_text(FAKE.replace("@PYTHON@", sys.executable))
        self.bin.chmod(0o755)
        (self.tree / "src").symlink_to(TOOLS.parent)
        (self.tree / "ckpt").mkdir()
        (self.tree / "ckpt/config.json").write_text("{}")
        (self.tree / "ids").mkdir()
        for i, name in enumerate(split_fn_ref.PROMPTS):
            size = 31000 if name == "prose_31k" else 5200
            (self.tree / "ids" / f"{name}.ids").write_text(",".join(str((i * 7919 + j * 31) % 90000) for j in range(size)))

    def run_tool(self, what, out="out", bad="", *more):
        text = io.StringIO()
        with mock.patch.dict(os.environ, {"FAKE_BAD": bad}), contextlib.redirect_stdout(text):
            rc = split_fn_dlanes.main([what, str(self.tree / out), "--bin", str(self.bin), "--ckpt", str(self.tree / "ckpt"),
                                       "--ids", str(self.tree / "ids"), "--limit", "60", *more])
        return rc, text.getvalue()

    def test_exact(self):
        rc, text = self.run_tool("exact")
        self.assertEqual(rc, 0, text)
        self.assertIn("EXACT OK: 21 cases", text)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(split_fn_dlanes.main(["verdict", str(self.tree / "out")]), 0)

    def test_exact_finds_faults(self):
        for bad, why in (("tokens", "other tokens"), ("hash", "other logits"), ("stuck_off", "lanes are on, but 0"),
                         ("stuck_on", "lanes are off"), ("silent", "does not name a pass"), ("die", "ended")):
            rc, text = self.run_tool("exact", "out-" + bad, bad)
            self.assertEqual(rc, 1, bad)
            self.assertIn("DLANES FAIL", text)
            self.assertIn(why, text, bad)

    def test_exact_out_of_time(self):
        rc, text = self.run_tool("exact", "late", "", "--enough", "0")
        self.assertEqual(rc, 1)
        self.assertIn("no time left for rows_2", text)

    def test_exact_with_fewer_users(self):
        rc, text = self.run_tool("exact", "out", "", "--split", "1,copies=own,dlanes=2,dlaneusers=2,wake=1")
        self.assertEqual(rc, 0, text)
        self.assertIn("EXACT OK: 13 cases", text)  # 7 widths, 4 texts, 2 users, the long context alone
        self.assertEqual(self.run_tool("exact", "none", "", "--split", "1,copies=own")[0], 1)

    def test_speed(self):
        # The fake answers at once, so its times say nothing: only the legs and the proofs count here.
        with mock.patch.object(split_fn_dlanes, "SOLO_GAIN", 0):
            rc, text = self.run_tool("speed")
        self.assertEqual(rc, 0, text)
        self.assertIn("SPEED OK: 44 legs", text)
        self.assertRegex(text, r"\nGO: dlanes=2,dlaneusers=\d")
        self.assertRegex(text, r"decode passes, \d+ of them in two lanes")
        with mock.patch.object(split_fn_dlanes, "SOLO_GAIN", 1e9):
            rc, text = self.run_tool("speed", "early")
        self.assertEqual(rc, 0, text)
        self.assertIn("SPEED OK: 36 legs", text)
        self.assertIn("NO-GO: one user gains less", text)
        for bad, why in (("tokens", "other tokens in lanes"), ("stuck_off", "lanes are on, but 0"), ("stuck_on", "lanes are off"),
                         ("wake_off", "0 wake launches"), ("wake_on", "wake is off")):
            rc, text = self.run_tool("speed", "out-" + bad, bad)
            self.assertEqual(rc, 1, bad)
            self.assertIn(why, text)

    def test_winner(self):
        def keys(solo, two, four, six=None, eight=None, wake=(1.0, 1.0, 1.0)):
            gain = {("solo", "in lanes"): solo, ("users_2", "in lanes"): two, ("users_4", "in lanes"): four}
            gain |= {(name, "with wake"): value for name, value in zip(("solo", "users_2", "users_4"), wake)}
            gain |= {(f"users_{n}", "in lanes"): value for n, value in ((6, six), (8, eight)) if value}
            return split_fn_dlanes.winner(gain)
        self.assertIsNone(keys(1.07, 1.3, 1.3))
        self.assertEqual(keys(1.11, 1.25, 1.16, 1.1, 1.0), "dlanes=2,dlaneusers=6")
        self.assertEqual(keys(1.11, 1.25, 1.16, 1.1, 1.05), "dlanes=2,dlaneusers=8")
        self.assertEqual(keys(1.11, 1.25, 1.16, 1.0, 1.05), "dlanes=2,dlaneusers=4")
        self.assertEqual(keys(1.11, 1.25, 1.09, 1.1, 1.05), "dlanes=2,dlaneusers=2")
        self.assertEqual(keys(1.11, 1.0, 1.3, 1.1, 1.05), "dlanes=2,dlaneusers=1")
        self.assertEqual(keys(1.11, 1.25, 1.16, 1.1, 1.0, (1.02, 1.0, 1.0)), "dlanes=2,dlaneusers=6,wake=1")
        self.assertEqual(keys(1.11, 1.25, 1.16, 1.1, 1.0, (1.02, 0.98, 1.0)), "dlanes=2,dlaneusers=6")

    def window(self, what, keys="", held=True, offset="0mV", bad=""):
        card = self.tree / "sys/card0/device"
        card.mkdir(parents=True, exist_ok=True)
        (card / "device").write_text("0x744c\n")
        (card / "pp_od_clk_voltage").write_text(f"OD_VDDGFX_OFFSET:\n{offset}\n")
        env = os.environ | {"SPLIT_FN_LOCKS": str(self.tree), "SPLIT_FN_SYS": str(self.tree / "sys"), "SPLIT_FN_PVE": "",
                            "SPLIT_FN_CKPT": str(self.tree / "ckpt"), "SPLIT_FN_IDS": str(self.tree / "ids"),
                            "XDG_CACHE_HOME": str(self.tree), "FAKE_BAD": bad}
        second = int(time.time())  # the run folder is named by the second
        while int(time.time()) == second:
            time.sleep(0.02)
        with open(self.tree / "gpu.lock", "w") as lock:
            if held:
                fcntl.flock(lock, fcntl.LOCK_EX)
            done = subprocess.run(["bash", str(TOOLS / "split_fn_dlanes.sh"), what, str(self.tree), keys], env=env, text=True,
                                  capture_output=True, timeout=120)
        return done.returncode, done.stdout

    def test_window(self):
        rc, text = self.window("exact")
        self.assertEqual(rc, 0, text)
        self.assertIn("split: first decode pass in two lanes", text)
        self.assertRegex(text.splitlines()[-1], r"^DLANES END 0 exact")
        rc, text = self.window("exact", "1,copies=own,dlanes=2,dlaneusers=1")
        self.assertIn("EXACT OK: 12 cases", text)
        self.assertEqual(self.window("exact", "1,trace=/x")[0], 2)
        self.assertEqual(self.window("check", held=False)[0], 0)
        for kwargs, why in (({"held": False}, "nobody holds gpu.lock"), ({"offset": "-50mV"}, "undervolt"), ({"bad": "hash"}, "other logits")):
            rc, text = self.window("exact", **kwargs)
            self.assertNotEqual(rc, 0)
            self.assertIn(why, text)
            self.assertIn("DLANES END", text.splitlines()[-1])

    def test_commands_name_the_card(self):
        text = (TOOLS / "split_fn_dlanes.sh").read_text()
        commands = [line for line in text.splitlines() if "/opt/split-tools/q.sh" in line]
        self.assertEqual(len(commands), 2)
        for line in commands:
            self.assertTrue(line.lstrip("# ").startswith("WIN_CARD=both /opt/split-tools/q.sh lanes-"), line)


if __name__ == "__main__":
    unittest.main()
