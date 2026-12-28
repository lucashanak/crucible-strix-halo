"""CPU test of tools/split_fn_wide.py and tools/split_fn_wide.sh against a fake engine and a fake server: the windows
pass with a good one, a wrong result and a path that did not run are found, and every end gives the devices back.
Run: python3 -m unittest discover -s tests/split_flashnext"""
import contextlib
import fcntl
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import split_fn_ref  # noqa: E402
import split_fn_wide  # noqa: E402

COMMON = r'''#!@PYTHON@
import hashlib, json, os, sys, threading, time
bad = os.environ.get("FAKE_BAD", "")
split = os.environ.get("CRUCIBLE_SPLIT", "").split(",")
wide, own = "wide=1" in split, "queues=own" in split
assert os.environ["HIP_VISIBLE_DEVICES"] == "1,0" and "chunks=3" in split
print("split: dense on device 0, experts on device 1", file=sys.stderr, flush=True)
if own and bad != "unproved":
    print("split: channel fn_prompt has queues of its own on the card, stream priority -1", file=sys.stderr, flush=True)
if "dlanes=2" in split and bad != "one_pass": print("split: first decode pass in two lanes: 4 and 4 rows, users: 1", file=sys.stderr, flush=True)
if bad == "die": sys.exit("load error: no memory")
if bad == "hang": time.sleep(60)
def tokens(seed, n):
    h = hashlib.sha256(repr(seed).encode()).digest()
    return [1000 + h[i % 32] + i for i in range(n)]
'''

ENGINE = COMMON + r'''
o = dict(zip(sys.argv[3::2], sys.argv[4::2]))
assert sys.argv[1] == "serve" and o["--streams"] == "8"
check, live, saved = open(os.environ["CRUCIBLE_INTERLEAVE_CHECK"], "a"), {}, set()
open([s for s in split if s.startswith("trace=")][0][6:], "w").write(
    "# channel way slot serial wait_us start_us units\nfn_prompt out 0 1 10.00 5.00 0\n")
def say(**event): print(json.dumps(event), flush=True)
def token(rid):
    r = live[rid]
    r["made"] += 1
    t = r["want"][r["made"] - 1]
    print("row", r["key"], len(r["ids"]) + r["made"], t, "00", file=check)
    say(event="token", request_id=rid, id=t)
    if r["made"] == len(r["want"]):
        say(event="done", request_id=rid, prompt_tokens=len(r["ids"]), completion_tokens=r["made"], spec_steps=1, draft_accepted=0)
        saved.add(len(r["ids"]))
        del live[rid]
def passes(others):
    for _ in range(9 if others else 0):
        for other in others: token(other)
        say(event="batch_part", op="verify_step")
def launch(rid, most):
    r = live[rid]
    rows = min(most, len(r["ids"]) - r["at"])
    hash = "ff" if bad == "wrong" and rows == 12288 and wide and r["at"] else "aa"
    print("chunk", r["key"], r["at"], rows, hash, "bb", file=check)
    r["at"] += rows
    if r["at"] == len(r["ids"]): token(rid)
say(event="ready", context=int(o["--ctx"]), streams=8, prefill_lane_batch=3)
for line in sys.stdin:
    c = json.loads(line)
    op, rid, extra = c["op"], c.get("request_id"), {}
    if op == "open":
        r = c["request"]
        assert len(live) < 8 and len(r["ids"]) + r["max_tokens"] <= int(o["--ctx"])
        cached = 0
        if r["cache_control"] == "auto" and r["max_tokens"] == 16 and bad != "uncached":  # a next turn
            cached = max(n for n in saved if n < len(r["ids"])) // 64 * 64
        live[rid] = {"ids": r["ids"], "want": tokens(r["ids"], r["max_tokens"]), "at": cached, "made": 0,
                     "key": hashlib.sha256(repr(r["ids"]).encode()).hexdigest()[:8]}
        say(event="opened", request_id=rid, cached_tokens=cached)
    elif op == "prefill":
        others = c.get("request_ids", [])
        passes(others)
        launch(rid, 12288 if not others or (wide and bad != "narrow") else 4096)
        extra = {"cursor": live[rid]["at"]} if rid in live else {}
    elif op == "prefill_batch":
        passes(c.get("decoders", []))
        for r in c["request_ids"]: launch(r, 4096)
    else:
        for r in c.get("request_ids", [rid]): token(r)
    say(event="batch_end", op=op, engine_s=0.001, **extra)
'''

SERVER = COMMON + r'''
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sched = max([int(s[6:]) for s in split if s.startswith("sched=")], default=0)
port, busy, number, lock = int(sys.argv[sys.argv.index("--port") + 1]), [0], [0], threading.Lock()
def log(name, **row): print(name, json.dumps(row), file=sys.stderr, flush=True)
if wide: print("split: a prompt beside decoders takes launches of up to 12288 rows (wide=1)", file=sys.stderr, flush=True)
if sched & 1 and bad != "unproved": log("crucible_sched", op="lane_batch", request_ids=[1, 2, 3], decoders=0, sat_out=0)
if sched & 1 and bad != "unproved": log("crucible_sched", op="lane_batch", request_ids=[4, 5, 6], decoders=0, sat_out=3)
if sched & 2 and bad != "unproved":
    log("crucible_sched", op="short_pass", request_id=901, rows=93, behind=900, behind_rows=20000)
    for rid, done, total in ((901, 64, 93), (900, 4096, 20000), (901, 93, 93)) if bad == "late" else ((901, 64, 93), (901, 93, 93), (900, 4096, 20000)):
        log("crucible_prefill", request_id=rid, done=done, total=total, chunk_rows=64, elapsed_s=0.1)
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text, most = body["messages"][0]["content"], body["max_tokens"]
        assert body["temperature"] == 0 and body["chat_template_kwargs"] == {"enable_thinking": False}
        with lock:
            number[0] += 1
            rid, beside = number[0], busy[0]
        rows, at, clock = len(text) // 4, 0, 0.0
        step = 12288 if not beside or (wide and bad != "narrow") else 4096
        while at < rows:
            n = min(step, rows - at)
            at += n
            clock += 8.0 if bad == "slow" and n == 12288 or not own and "copies=own" not in split and "GPU_MAX_HW_QUEUES" not in os.environ and at == 36864 else n / 3300
            log("crucible_prefill", request_id=rid, done=at, total=rows, chunk_rows=n, elapsed_s=round(clock, 4))
        time.sleep(0.02 if rows < 20000 else 0.3)
        self.send_response(200); self.end_headers()
        say = lambda **e: (self.wfile.write(b"data: " + json.dumps(e).encode() + b"\n\n"), self.wfile.flush())
        with lock: busy[0] += most > 1000
        try:
            seed = (text, bad == "wrong" and (own or wide))
            for i, t in enumerate(tokens(seed, min(most, 3000))):
                say(choices=[{"delta": {"content": f" {t}"}}])
                time.sleep(0.004 if most > 1000 else 0)
            say(choices=[], usage={"prompt_tokens": rows, "completion_tokens": most})
        except OSError: pass
        finally:
            with lock: busy[0] -= most > 1000
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


# The file of mb.py, with the fields that the verdict reads (from /opt/split-tools/mu/out2/w8.json). A leg `new` is faster.
MB = r'''
import json, os, sys
new, bad = "/new" in sys.argv[3], os.environ["FAKE_BAD"]
one = {"decode_tps": 110.0 if new and bad != "same" else 100.0, "err": None}
eight = {"agg_tps_wall": 111.0, "agg_decode_tps": 80.0 if new and bad == "worse" else 119.0, "errors": 0,
         "median_ttft": 6.4 if new and bad != "same" else 9.4, "max_ttft": 9.0 if new else 15.4}
json.dump({"code_5k": one, "prose_4k": one, "c8_0": eight, "c8_1": eight}, open(sys.argv[3], "w"))
print("MB-DONE" if bad != "mb" else "")
'''


class Window:
    """A tree with a fake engine and a fake server, and the machine around a window script."""
    script = "split_fn_wide.sh"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.calls = root / "calls"
        self.calls.write_text("")
        (root / "stubs").mkdir()
        curl = next(p for p in ("/usr/bin/curl", "/bin/curl") if os.path.exists(p))
        for name, body in (("systemctl", ""), ("ssh", "while echo 90; do sleep 0.2; done"),
                           ("curl", f'case "$*" in *8081*) ;; *) exec {curl} "$@" ;; esac')):
            (root / "stubs" / name).write_text(f'#!/bin/sh\necho "{name} $*" >> {self.calls}\n{body}\n')
            (root / "stubs" / name).chmod(0o755)
        home = root / "sys" / "card1" / "device"
        home.mkdir(parents=True)
        (home / "device").write_text("0x744c\n")
        (home / "mem_info_vram_used").write_text(f"{21000 << 20}\n")
        self.volt = home / "pp_od_clk_voltage"
        self.volt.write_text("OD_VDDGFX_OFFSET:\n0mV\n")
        self.tree = root / "tree"
        for name, text in (("build/bin/crucible", ENGINE), ("run/crucible", SERVER)):
            path = self.tree / name
            path.parent.mkdir(parents=True)
            path.write_text(text.replace("@PYTHON@", sys.executable))
            path.chmod(0o755)
        (self.tree / "run" / "libcrucible_flashnext.so").write_text("x ,sched=N x")
        (self.tree / "src").mkdir()
        (self.tree / "src" / "tools").symlink_to(TOOLS)
        for name in ("ckpt", "ids", "prompts"):
            (root / name).mkdir()
        for n, name in enumerate(split_fn_ref.PROMPTS):
            rows = 31000 if name == "prose_31k" else 5000
            (root / "ids" / f"{name}.ids").write_text(",".join(str((n * 131 + i * 7) % 5003) for i in range(rows)))
            (root / "prompts" / f"{name}.txt").write_text(f"{name} " * (4 * rows // (len(name) + 1)))
        (root / "prompts" / "code_175k.txt").write_text("abcd" * 175000)
        (root / "free.sh").write_text("exit 0\n")
        (root / "mb.py").write_text(MB)
        (root / "stress.py").write_text('import os\nprint("1s agent 0 turn 1 OK", {"txt": "a", "ttft": 38.5})\n'
                                        'print("STRESS-BAD 1" if os.environ["FAKE_BAD"] == "stress" else "STRESS-OK")\n')
        (root / "long.py").write_text('print("LONG-OK")\n')
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.env = dict(os.environ, PATH=f"{root}/stubs:{os.environ['PATH']}", SPLIT_FN_LOCKS=str(root),
                        SPLIT_FN_SYS=str(root / "sys"), SPLIT_FN_CKPT=str(root / "ckpt"), SPLIT_FN_IDS=str(root / "ids"),
                        SPLIT_FN_PROMPTS=str(root / "prompts"), SPLIT_FN_WAITFREE=str(root / "free.sh"),
                        SPLIT_FN_PORT=str(port), SPLIT_FN_PAUSE="0", SPLIT_FN_MU=str(root), SPLIT_FN_CRS=str(root),
                        SPLIT_FN_PYTHON=sys.executable)
        self.lock = (root / "gpu.lock").open("w")
        self.addCleanup(self.lock.close)
        fcntl.flock(self.lock, fcntl.LOCK_EX)

    def window(self, *argv, bad="", expect=0, **env):
        done = subprocess.run(["bash", str(TOOLS / self.script), argv[0], str(self.tree), *argv[1:]], text=True,
                              env=self.env | {"FAKE_BAD": bad} | env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=120)
        self.assertEqual(done.returncode, expect, done.stdout)
        left = subprocess.run(["pgrep", "-f", str(self.tree)], text=True, capture_output=True).stdout
        self.assertEqual(left, "", done.stdout)
        return done.stdout

    def services(self):
        return [line.split()[1] for line in self.calls.read_text().splitlines()
                if line.startswith("systemctl") and "is-active" not in line]


class WideTest(Window, unittest.TestCase):
    def test_exact(self):
        text = self.window("exact")
        self.assertIn("beside three decoders [(12288, 9), (12288, 9)", text)
        self.assertIn("beside three decoders [(4096, 9)", text)
        self.assertIn("PASS exact", text)
        self.assertIn("WIDE OK exact", text)
        self.assertEqual(self.services(), ["stop", "start"])

    def test_exact_finds_faults(self):
        self.assertRegex(self.window("exact", bad="wrong", expect=1), r"chunks: \d+ differ")
        self.assertIn("launches (rows, decode passes)", self.window("exact", bad="narrow", expect=1))
        self.assertIn("line about own queues", self.window("exact", bad="unproved", expect=1))
        self.assertIn("found no saved state", self.window("exact", bad="uncached", expect=1))

    def test_against(self):
        self.window("exact")
        old = str(next((self.tree / "runs").glob("exact-*/1")))
        keys = "1,copies=own,dlanes=2,dlaneusers=6"
        text = self.window("against", keys, old)
        self.assertIn("PASS exact: 1 against " + keys, text)
        self.assertIn("WIDE OK against", text)
        self.assertIn("the engine log does not fit", self.window("against", keys, old, bad="one_pass", expect=1))
        self.assertIn("no /none/result.json", self.window("against", keys, "/none", expect=1))
        self.assertIn("against needs", self.window("against", "wide=1", old, expect=1))
        rows = Path(old, "rows.check")
        rows.write_text(rows.read_text().replace(" 00\n", " 01\n", 1))
        self.assertIn("the bits differ", self.window("against", keys, old, expect=1))

    def test_queue(self):
        text = self.window("queue")
        self.assertIn("today: slow mode seen", text)
        self.assertIn("own: GO", text)
        self.assertIn("card memory at most 21000 MiB", text)
        self.assertIn("env: GO", self.window("queue", "env"))  # the same build: today is still there
        self.assertIn("own: NO-GO", self.window("queue", "own", bad="slow"))
        self.assertIn("other greedy tokens than today", self.window("queue", "own", bad="wrong", expect=1))
        self.assertIn("NOT PROVED: the line about own queues", self.window("queue", "own", bad="unproved", expect=1))
        self.assertEqual(self.services(), ["stop", "start"] * 5)

    def test_speed(self):
        text = self.window("speed")
        self.assertIn("narrow: launches of the long prompts [4096", text)
        self.assertIn("longest_pause_s", text)
        self.assertIn("wide=1 was used", text)
        self.assertIn("NOT PROVED: no launch of 12288 rows", self.window("speed", bad="narrow", expect=1))
        self.assertIn("other greedy tokens with wide=1", self.window("speed", bad="wrong", expect=1))

    def test_sched(self):
        text = self.window("sched", BASE="queues=own")
        for n in (1, 2, 3):
            self.assertIn(f"PROVED sched={n}", text)
        self.assertIn("CRUCIBLE_SPLIT=1,chunks=3,queues=own,sched=2", text)
        self.assertIn("NOT PROVED sched=1", self.window("sched", "1", bad="unproved", expect=1))
        (self.tree / "run" / "libcrucible_flashnext.so").write_text("x")
        self.assertIn("merge the burst package", self.window("sched", expect=1))

    def test_mu(self):
        text = self.window("mu", "base+", "new+", SPLIT_FN_LIMIT="1500")
        self.assertIn("CRUCIBLE_SPLIT=1,chunks=3,queues=own,wide=1,sched=3", text)
        self.assertIn("C8 median first token, s: 9.40 without, 6.40 with", text)
        self.assertIn("slowest follow-up of the stress, s: 38.50 without", text)
        self.assertIn("\nGO\nWIDE OK mu", text)
        self.assertIn("2 legs without, 2 with the keys", self.window("mu", "base2", "new2"))
        self.assertIn("\nGO\n", self.window("mu", BASE="queues=own", NEW="sched=3"))
        self.assertEqual(self.services(), ["stop", "start"] * 3)

    def test_mu_finds_faults(self):
        self.assertIn("NO-GO: C8 median first token, s is above 0.85", self.window("mu", bad="same", NEW="wide=1,sched=1"))
        self.assertIn("NO-GO: slowest follow-up of the stress, s: not measured", self.window("mu", NEW="sched=2"))
        self.assertIn("NO-GO: slowest follow-up of the stress, s is above 0.5",
                      self.window("mu", "base+", "new+", NEW="wide=1,sched=2", SPLIT_FN_LIMIT="1500"))
        self.assertIn("NO-GO: C8 decode tok/s is worse", self.window("mu", bad="worse"))
        self.assertIn("NOT PROVED: new has no line about own", self.window("mu", bad="unproved", expect=1))
        self.assertIn("leg base+", self.window("mu", "base+", bad="stress", expect=1, SPLIT_FN_LIMIT="1500"))
        self.assertIn("leg base", self.window("mu", bad="mb", expect=1))
        self.assertIn("no time left", self.window("mu", "base+", expect=1, SPLIT_FN_LIMIT="560"))
        self.assertIn("no leg old", self.window("mu", "old", expect=1))

    def test_mu_against_an_older_run(self):
        old, keys = self.root / "old", "copies=own,dlanes=2,dlaneusers=6"
        self.window("mu", "base+", "new+", SPLIT_FN_LIMIT="1500")
        old.mkdir()
        run = next((self.tree / "runs").glob("mu-*"))
        for end in ("json", "srv.log", "txt"):
            (old / f"base.{end}").write_bytes((run / f"base.{end}").read_bytes())
        env = {"NEW": keys, "SPLIT_FN_BASELINE": str(old), "SPLIT_FN_LIMIT": "700"}
        text = self.window("mu", "new+", **env)
        self.assertIn("CRUCIBLE_SPLIT=1,chunks=3," + keys, text)
        self.assertIn("C1 code tok/s: 100.00 without, 110.00 with", text)
        self.assertIn("\nGO\nWIDE OK mu", text)
        self.assertIn("NO-GO: C1 code tok/s gains less than 5%", self.window("mu", "new+", bad="same", **env))
        self.assertIn("NOT PROVED: new has no line about decode lanes", self.window("mu", "new+", bad="one_pass", expect=1, **env))
        self.assertIn("no /none/base.json", self.window("mu", "new+", expect=1, SPLIT_FN_BASELINE="/none"))

    def test_ends(self):
        self.assertIn("load error", self.window("queue", bad="die", expect=1))
        self.assertEqual(self.services(), ["stop", "start"])
        self.volt.write_text("OD_VDDGFX_OFFSET:\n-50mV\n")
        self.assertIn("'-50mV', not 0mV", self.window("queue", expect=1))
        self.assertEqual(self.services(), ["stop", "start"])  # this window took nothing
        self.volt.write_text("OD_VDDGFX_OFFSET:\n0mV\n")
        self.assertIn("no leg 4", self.window("sched", "4", expect=1))
        self.window("other", expect=2)
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.assertIn("nobody holds gpu.lock", self.window("queue", expect=1))

    def test_low_host_memory_ends_the_window(self):
        (self.root / "stubs" / "ssh").write_text("#!/bin/sh\necho 90; sleep 1; echo 5\n")
        text = self.window("exact", bad="hang", expect=143)
        self.assertIn("memory watch: 5, before 90", text)
        self.assertEqual(self.services(), ["stop", "start"])

    def test_time_limit(self):
        text = self.window("exact", bad="hang", expect=124, SPLIT_FN_LIMIT="3")
        self.assertIn("card-models", text)
        self.assertEqual(self.services(), ["stop", "start"])

    def test_copies_verdict(self):
        def leg(name, launches, text="x"):
            lines, at = [], 0.0
            for seconds, out, back in launches:
                at += seconds
                line = ":3:rocdevice.cpp:4331: 1 us: Assigned SDMA engine to VirtualGPU 0x5: mask={:#x}, engine_type={}, valid_mask=0x{}, x"
                lines += [line.format(1, 2, 3), line.format(1, 2, 1), line.format(out, 1, 3), line.format(back, 2, 3)]
                lines += ["crucible_prefill " + json.dumps({"request_id": 2, "chunk_rows": 12288, "elapsed_s": at})]
            (self.root / f"{name}.srv.log").write_text("\n".join(lines))
            (self.root / f"{name}.json").write_text(json.dumps({"long": {"text": text}}))

        def verdict():
            tool = TOOLS / "split_fn_wide.py"
            return subprocess.run([sys.executable, "-I", tool, "copies-verdict", self.root], capture_output=True, text=True).stdout

        fast, slow = (3.6, 2, 1), (6.3, 2, 2)
        leg("today", [fast, slow] * 2)
        leg("copies", [(3.6, 1, 2)] * 5)
        self.assertIn("cause: PROVED", verdict())
        self.assertIn("copies=own: GO", verdict())
        leg("copies", [(3.6, 1, 2)] * 4 + [slow])
        self.assertIn("copies=own: NO-GO", verdict())
        leg("copies", [(3.6, 1, 2)] * 5, "y")
        self.assertIn("other greedy tokens", verdict())
        leg("today", [fast, (6.3, 2, 1)] * 2)  # slow without a shared engine
        self.assertIn("cause: NOT PROVED", verdict())

    def test_copies_window(self):
        text = self.window("copies")  # the fake server has no HIP log, as the run of 2026-12-28
        self.assertIn("CRUCIBLE_SPLIT=1,chunks=3,copies=own AMD_LOG_LEVEL=3", text)
        self.assertIn("HIP named no engines", text)
        self.assertIn("cause: NOT PROVED", text)
        self.assertIn("copies=own: GO, launches above 4.5 s: 1 today, 0 with the key", text)
        self.assertIn("copies=own: NO-GO", self.window("copies", bad="slow"))

    def test_launch_times(self):
        log = self.root / "log"
        row = '{"request_id": %d, "done": 1, "total": 31025, "chunk_rows": %d, "elapsed_s": %s}'
        log.write_text("\n".join(["other", *("crucible_prefill " + row % x for x in
                                            ((1, 12288, 3.7), (2, 4096, 1.0), (1, 12288, 11.7)))]))
        found = split_fn_wide.launches(log)
        self.assertEqual([round(s, 2) for _, s, _ in found[1]], [3.7, 8.0])
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(split_fn_wide.main(["queue-verdict", str(self.root)]), 1)
        self.assertIn("no complete leg today", err.getvalue())


if __name__ == "__main__":
    unittest.main()
