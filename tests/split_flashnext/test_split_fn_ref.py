"""CPU test of tools/split_fn_ref.py and tools/split_fn_window.sh against a fake engine: the job file, the batch
protocol, the keys, that a wrong split run is found, and that a window gives the devices back at every end.
Run: python3 -m unittest discover -s tests/split_flashnext"""
import contextlib
import fcntl
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import split_fn_ref  # noqa: E402

FAKE = r'''#!@PYTHON@
"""A stand-in for `crucible gen --jobs` and `crucible serve --streams`: every output depends only on the ids."""
import array, hashlib, json, os, pathlib, sys, time
bad = os.environ.get("FAKE_BAD", "")
split = os.environ.get("CRUCIBLE_SPLIT", "")
refused = [k for k in ("CRUCIBLE_EXACT", "CRUCIBLE_ABLATE", "CRUCIBLE_LOOP_ADAPTER", "CRUCIBLE_MOE_TOP_K",
                       "CRUCIBLE_UMA_OVERLAP", "CRUCIBLE_LOOKAHEAD", "CRUCIBLE_PF_LAUNCH_ROWS", "CRUCIBLE_PF_TILES",
                       "CRUCIBLE_PF_PAD_H", "CRUCIBLE_PF_EXACT_SPLIT") if k in os.environ]
if split and refused:
    text = {"CRUCIBLE_EXACT": "CRUCIBLE_EXACT=1", "CRUCIBLE_UMA_OVERLAP": "CRUCIBLE_UMA_OVERLAP=1",
            "CRUCIBLE_PF_PAD_H": "CRUCIBLE_PF_PAD_H=0"}
    names = [text.get(k, k) for k in refused]
    if "CRUCIBLE_EXACT" not in refused:
        names += ["local=N above the number of layers"] if "local=99" in split else []
        names += ["CRUCIBLE_DRAFT_CHAIN=lead"] + ([] if bad == "refusal" else ["CRUCIBLE_PLE_HOST=0"])
    sys.exit("CRUCIBLE_SPLIT does not work with: " + ", ".join(names))
if split and bad != "ignored":
    device = os.environ["HIP_VISIBLE_DEVICES"]
    assert device == ("0" if split.startswith("loopback") else "1,0"), device
    print("split: dense on device 0, experts on device 0" + (", serial" if ",serial" in split else ""), file=sys.stderr)
    trace = split.split("trace=")[1]
    pathlib.Path(trace).write_text("# channel way slot serial wait_us start_us units\nfn_prompt out 0 1 10.00 5.00 0\nfn_prompt out 1 2 30.00 9.00 0\n")
if not split:
    assert os.environ["CRUCIBLE_PF_LAUNCH_ROWS"] == "8192"
assert os.environ["CRUCIBLE_DRAFT_CHAIN"] == "hc8" and "ROCR_VISIBLE_DEVICES" not in os.environ
if bad == "hang": time.sleep(60)
if bad == "die": sys.exit("load error: no memory")
wrong = 1 if split and bad == "wrong" else 0

def tokens(ids, n):
    h = hashlib.sha256(repr(ids).encode()).digest()
    return [1000 + h[i % 32] + i for i in range(n)]

def gen(path):
    for number, line in enumerate(open(path)):
        job = json.loads(line)
        o = dict(zip(job["args"][::2], job["args"][1::2]))
        ids = [int(x) for x in open(o["--ids-file"]).read().split(",")]
        assert len(ids) + int(o["--n"]) <= int(o["--ctx"]) and o["--prefill"] == "4096"
        if "--debug-schedule" in o:
            rows = [int(x.strip("f!")) for x in o["--debug-schedule"].split(",")]
            assert sum(rows) == len(ids) and o["--spec"] == "0"
            assert int(o["--debug-state-at"]) in [sum(rows[:i]) for i in range(1, len(rows))], o
        out = tokens(ids, int(o["--n"]))
        logits = array.array("f", [float(x) for x in out])
        if wrong and len(ids) == 4105: logits[1] += 0.5
        if bad == "nan": logits[0] = float("nan")
        logits.tofile(open(o.get("--dump-logits") or o["--dump-step-logits"], "wb"))
        state = pathlib.Path(o["--dump-state"]) / ("at" if "--debug-state-at" in o else "")
        state.mkdir(exist_ok=True)
        (state / "gdn_0.state.f32").write_bytes(bytes(out[0] % 251 for _ in range(16)))
        open(job["stderr"], "w")
        print("ids:", *out, file=open(job["stdout"], "w"))
        print(f"job {number} done 0.001 s")

def serve(options):
    o = dict(zip(options[::2], options[1::2]))
    assert o["--streams"] == "8"
    check = os.environ.get("CRUCIBLE_INTERLEAVE_CHECK")
    check = open(check, "a") if check else None
    live = {}
    def say(**event): print(json.dumps(event), flush=True)
    def token(rid):
        r = live[rid]
        r["made"] += 1
        t = r["want"][r["made"] - 1]
        if check: print("row", r["key"], len(r["ids"]) + r["made"], t, "00" if not wrong else "ff", file=check)
        say(event="token", request_id=rid, id=t)
        if r["made"] == len(r["want"]):
            say(event="done", request_id=rid, prompt_tokens=len(r["ids"]), completion_tokens=r["made"], spec_steps=r["made"],
                draft_accepted=0)
            del live[rid]
    def prefill(rid, launch=8192):
        r = live[rid]
        rows = min(launch, len(r["ids"]) - r["at"])
        assert rows > 0
        if check: print("chunk", r["key"], r["at"], rows, "aa", "bb", file=check)
        r["at"] += rows
        if r["at"] == len(r["ids"]): token(rid)
    say(event="ready", context=int(o["--ctx"]), streams=8, **({} if check else {"prefill_batch": True}),
        **({"prefill_lane_batch": 3} if os.environ.get("CRUCIBLE_SPLIT") else {}))
    for line in sys.stdin:
        c = json.loads(line)
        op, rid = c["op"], c.get("request_id")
        if op == "open":
            r = c["request"]
            assert len(live) < 8 and len(r["ids"]) + r["max_tokens"] <= int(o["--ctx"]), len(live)
            assert r["draft_adapt"] == 0 and r["cache_control"] == "bypass"
            live[rid] = {"ids": r["ids"], "want": tokens(r["ids"], r["max_tokens"]), "at": 0, "made": 0,
                         "key": hashlib.sha256(repr(r["ids"]).encode()).hexdigest()[:8]}
            say(event="opened", request_id=rid)
        elif op == "prefill":
            assert live[rid]["made"] == 0
            for other in c.get("request_ids", []):
                assert live[other]["made"]
                token(other)
            if "request_ids" in c: say(event="batch_part", op="verify_step")
            prefill(rid)
        elif op == "prefill_batch":
            for other in c.get("decoders", []):
                assert live[other]["made"] and c["every"] and 1 <= len(c["request_ids"]) <= 3
                token(other)
            if "decoders" in c: say(event="batch_part", op="verify_step")
            for r in c["request_ids"]: prefill(r)
        elif op in ("step", "verify_step", "spec_step"):
            for r in c.get("request_ids", [rid]):
                assert live[r]["made"], "a step before the end of the prompt"
                token(r)
        else:
            say(event="error", error=op)
        say(event="batch_end", op=op, engine_s=0.001)

if sys.argv[1] == "gen": gen(sys.argv[4])
else: serve(sys.argv[3:])
'''


class FakeEngineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bin = self.root / "crucible"
        self.bin.write_text(FAKE.replace("@PYTHON@", sys.executable))
        self.bin.chmod(0o755)
        self.ckpt = self.root / "ckpt"
        self.ckpt.mkdir()
        (self.ckpt / "config.json").write_text("{}")
        (self.ckpt / "model.safetensors").write_text("weights")
        self.ids = self.root / "ids"
        self.ids.mkdir()
        for n, name in enumerate(split_fn_ref.PROMPTS):
            rows = 31000 if name == "prose_31k" else 5000
            (self.ids / f"{name}.ids").write_text(",".join(str((n * 131 + i * 7) % 5000) for i in range(rows)))


class SplitFnRefTest(FakeEngineTest):
    def call(self, *argv, bad="", expect=0):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"FAKE_BAD": bad, "CRUCIBLE_PROFILE": "1", "ROCR_VISIBLE_DEVICES": "3"}), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = split_fn_ref.main([str(a) for a in argv])
        text = out.getvalue() + err.getvalue()
        self.assertEqual(code, expect, text)
        return text

    def engine(self, *argv, tag="abc-8", **kw):
        return self.call(*argv, "--bin", self.bin, "--ckpt", self.ckpt, "--ids", self.ids, "--tag", tag, **kw)

    def reference(self, deck, **kw):
        return Path(self.engine("ref", deck, self.root / "refs", **kw).splitlines()[-1])

    def test_only_the_way_of_loading_passes_from_the_environment(self):
        args = mock.Mock(bin="b", ckpt="c", split="1,copies=own", limit=1, lanes=3)
        with mock.patch.dict(os.environ, {"CRUCIBLE_FN_LOAD": "fast,receipt=r", "CRUCIBLE_PROFILE": "1"}):
            env = split_fn_ref.Run(args, self.root / "run").env({})
        self.assertEqual(env["CRUCIBLE_FN_LOAD"], "fast,receipt=r")
        self.assertNotIn("CRUCIBLE_PROFILE", env)

    def test_loopback_equals_the_reference(self):
        for deck in ("gen", "serve", "batch"):
            ref = self.reference(deck)
            text = self.engine("run", deck, self.root / deck, "--split", "loopback")
            self.assertIn("waits fn_prompt out: receives 2", text)
            self.assertIn(f"PASS {deck}", self.call("compare", ref, self.root / deck))
        self.assertFalse((self.root / "gen" / "state").exists())

    def test_lane_batches_equal_the_solo_prompts(self):
        for deck in ("lanes", "lanes-plain"):
            solo, batch = self.root / f"{deck}-solo", self.root / deck
            self.engine("run", deck, solo, "--split", "1", "--solo")
            self.engine("run", deck, batch, "--split", "1")
            self.assertIn(f"PASS {deck}: 25 cases", self.call("compare", solo, batch))
        self.engine("run", "lanes", self.root / "wrong", "--split", "1", bad="wrong")
        self.assertIn("shared rows differ", self.call("compare", self.root / "lanes-solo", self.root / "wrong", expect=1))
        # The integrated engine has no lanes: it only runs the prompts one after the other.
        self.assertIn("no lane batch", self.engine("run", "lanes", self.root / "none", expect=1))
        self.engine("ref", "lanes", self.root / "refs", "--solo")

    def test_a_wrong_split_is_found(self):
        for deck, words in (("gen", ("prompt_4105: 1 of 2 files differ: logits", "largest logit difference 0.5")),
                            ("serve", ("shared rows differ",))):
            ref = self.reference(deck)
            self.engine("run", deck, self.root / deck, "--split", "loopback", bad="wrong")
            text = self.call("compare", ref, self.root / deck, expect=1)
            for word in words:
                self.assertIn(word, text)
            self.assertIn(f"REPORT {deck}", self.call("compare", ref, self.root / deck, "--report"))

    def test_serial_against_overlapped(self):
        for name, options in (("a", "1"), ("b", "1,serial")):
            self.engine("run", "gen", self.root / name, "--split", options)
        self.assertIn("PASS gen", self.call("compare", self.root / "a", self.root / "b"))

    def test_reference_is_kept_until_its_key_changes(self):
        first = self.reference("gen")
        stamp = (first / "result.json").stat().st_mtime_ns
        self.assertIn("reference kept", self.engine("ref", "gen", self.root / "refs"))
        self.assertEqual((first / "result.json").stat().st_mtime_ns, stamp)
        self.assertNotEqual(self.reference("gen", tag="abd-8"), first)
        (self.ckpt / "config.json").write_text('{"x": 1}')
        self.assertNotEqual(self.reference("gen"), first)

    def test_other_keys_do_not_compare(self):
        self.engine("run", "gen", self.root / "a", "--split", "1")
        self.engine("run", "gen", self.root / "b", "--split", "1", tag="other")
        self.assertIn("not comparable, other engine", self.call("compare", self.root / "a", self.root / "b", expect=1))

    def test_failed_runs(self):
        for bad, word in (("ignored", "did not start the split"), ("die", "load error: no memory"),
                          ("nan", "not finite"), ("hang", "time limit of 1 s")):
            for deck in ("gen", "serve"):
                if bad == "nan" and deck == "serve":
                    continue
                out = self.root / f"{bad}-{deck}"
                text = self.engine("run", deck, out, "--split", "loopback", "--limit", 1 if bad == "hang" else 60,
                                   bad=bad, expect=1)
                self.assertIn(word, text)
                self.assertFalse((out / "result.json").exists())

    def test_speed(self):
        self.engine("run", "full", self.root / "full", "--split", "1", "--lanes", 3)
        text = self.call("speed", self.root / "full", "--gate")
        self.assertIn("lanes 3", text)
        path = self.root / "full" / "result.json"
        record = json.loads(path.read_text())
        # Both gates must pass: a fast answer does not make up for a slow prompt.
        for code, prefill, expect in ((109, 2485, 0), (109, 2484, 1), (108, 2600, 1)):
            speed = record["result"]["speed"]
            speed["code"]["decode_tps"] = code
            speed["prefill_31k_0"]["prefill_tps"] = speed["prefill_31k_1"]["prefill_tps"] = prefill
            path.write_text(json.dumps(record))
            self.call("speed", self.root / "full", "--gate", expect=expect)

    def test_refusals(self):
        args = ("refusals", "--bin", self.bin, "--ckpt", self.ckpt)
        self.assertIn("13 settings named", self.call(*args))
        self.assertIn("not refused: CRUCIBLE_PLE_HOST=0", self.call(*args, bad="refusal", expect=1))


@unittest.skipUnless(shutil.which("flock") and shutil.which("pkill"), "needs flock and pkill")
class SplitFnWindowTest(FakeEngineTest):
    def setUp(self):
        super().setUp()
        self.calls = self.root / "calls"
        self.calls.write_text("")
        stubs = self.root / "stubs"
        stubs.mkdir()
        for name in ("ssh", "systemctl", "curl"):
            (stubs / name).write_text(f'#!/bin/sh\necho "{name} $*" >> {self.calls}\n')
            (stubs / name).chmod(0o755)
        for card, (device, volt) in enumerate((("0x1586", None), ("0x744c", "0mV"))):
            home = self.root / "sys" / f"card{card}" / "device"
            home.mkdir(parents=True)
            (home / "device").write_text(device + "\n")
            (home / "mem_info_gtt_used").write_text("100\n")
            (home / "mem_info_vram_used").write_text("100\n")
            if volt:
                (home / "pp_od_clk_voltage").write_text(f"OD_RANGE:\nVDDGFX_OFFSET:  -450mv  0mv\nOD_VDDGFX_OFFSET:\n{volt}\n")
        (self.ids / "done").write_text("today")
        binaries = self.root / "b8" / "build" / "bin"
        binaries.mkdir(parents=True)
        self.bin.rename(binaries / "crucible")
        (binaries / "split_fn_gpu_test").write_text('#!/bin/sh\necho "$HIP_VISIBLE_DEVICES $CRUCIBLE_SPLIT $*"\n')
        (binaries / "split_fn_gpu_test").chmod(0o755)
        (self.root / "b8" / "src").mkdir()
        (self.root / "b8" / "src" / "tools").symlink_to(TOOLS)
        self.tag("abc-8")
        self.env = dict(os.environ, PATH=f"{stubs}:{os.environ['PATH']}", SPLIT_FN_WINDOW="1", SPLIT_FN_ROOT=str(self.root),
                        SPLIT_FN_SLOTS=str(self.root / "slot"), SPLIT_FN_LOCKS=str(self.root), SPLIT_FN_PVE="guard-host",
                        SPLIT_FN_SYS=str(self.root / "sys"), SPLIT_FN_CKPT=str(self.ckpt))
        self.lock = (self.root / "gpu.lock").open("w")
        self.addCleanup(self.lock.close)
        fcntl.flock(self.lock, fcntl.LOCK_EX)

    def tag(self, text):
        (self.root / "b8" / "tag").write_text(text + "\n")

    def window(self, name, *lanes, expect=0, bad="", limit=60):
        done = subprocess.run(["timeout", "-k", "20", str(limit), "bash", str(TOOLS / "split_fn_window.sh"), "run", name,
                               "b8", *lanes], env=self.env | {"FAKE_BAD": bad}, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
        self.assertEqual(done.returncode, expect, done.stdout)
        left = subprocess.run(["pgrep", "-f", f"{self.root}/b8/build/bin/"], text=True, capture_output=True).stdout
        self.assertEqual(left, "")
        return done.stdout

    def xtx(self):
        return [line for line in self.calls.read_text().splitlines()
                if line in ("systemctl stop card-models", "systemctl start card-models")]

    BOTH = ["systemctl stop card-models", "systemctl start card-models"]

    def test_windows_pass(self):
        text = self.window("loop")
        for deck in ("gen", "serve", "batch"):
            self.assertIn(f"PASS {deck}", text)
        self.assertIn("SPLIT-FN PASS loop b8", text)
        self.assertEqual(self.xtx(), [])  # the iGPU windows leave the card's services alone
        text = self.window("two")
        self.assertIn("1,serial against 1", text)
        self.assertIn("REPORT gen", text)
        self.assertEqual(self.xtx(), self.BOTH)
        self.assertIn("1,0 1,serial --only decode,prompt,lanes --passes 5", self.window("synth"))
        self.assertIn("PASS lanes-plain: 25 cases, 1 against 1", self.window("lanes"))
        self.assertIn("touch /run/split-fn-guard.stop", self.calls.read_text())

    def test_first_failure_ends_the_window(self):
        text = self.window("loop", bad="wrong", expect=1)
        self.assertIn("SPLIT-FN FAIL compare gen, 2 lanes", text)
        self.assertNotIn("reference serve", text)
        self.window("two", bad="die", expect=1)
        self.assertEqual(self.xtx(), self.BOTH)

    def test_time_limit_gives_the_devices_back(self):
        text = self.window("two", bad="hang", expect=124, limit=3)
        self.assertIn("devices released", text)
        self.assertEqual(self.xtx(), self.BOTH)

    def test_undervolt_stops_a_window_with_the_card(self):
        volt = self.root / "sys" / "card1" / "device" / "pp_od_clk_voltage"
        volt.write_text(volt.read_text().replace("\n0mV", "\n-50mV"))
        self.assertIn("undervolt is '-50mV'", self.window("two", expect=1))
        self.assertEqual(self.xtx(), [])
        self.window("loop")

    def test_wrong_build_or_no_lock(self):
        self.assertIn("needs the full build", self.window("full", expect=1))
        self.tag("abc-48")
        self.assertIn("needs a truncated build", self.window("loop", expect=1))
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.assertIn("nobody holds the GPU lock", self.window("full", expect=1))
        self.tag("")
        self.assertIn("no finished build", self.window("full", expect=1))

    def test_full_window_gives_a_verdict_on_the_gates(self):
        self.tag("abc-48")
        text = self.window("full", "2", "3")  # the fake engine is fast
        self.assertIn("GATES passed with lanes: 2 3", text)


if __name__ == "__main__":
    unittest.main()
