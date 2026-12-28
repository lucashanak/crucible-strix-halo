"""CPU test of tools/split_fn_sched.py against the fake engine of test_split_fn_ref: the commands, the ready fields, that a
wrong or an unused new path is found, and the proof from a server log. tools/split_fn_sched.sh needs the GPU machine.
Run: python3 -m unittest discover -s tests/split_flashnext"""
import contextlib
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_split_fn_ref as base  # noqa: E402
import test_split_fn_wide as wide  # noqa: E402
import split_fn_sched  # noqa: E402


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# A launch of 8,192 rows, a pass of the decoders for each `every` layers of 48, and saved states.
FAKE = swap(base.FAKE, 'and r["cache_control"] == "bypass"', 'and r["cache_control"] == "auto"')
FAKE = swap(FAKE, 'say(event="opened", request_id=rid)',
            'say(event="opened", request_id=rid, cached_tokens=0 if len(r["ids"]) in (3008, 4096, 1025, 2500, 3003, 4095, 30000, 43, 700) '
            'or bad == "uncached" else 1024)')
FAKE = swap(FAKE, '{"prefill_lane_batch": 3} if os.environ.get("CRUCIBLE_SPLIT") else {}',
            '{"prefill_lane_batch": 3} | ({"prefill_lane_gather": True, "prefill_short_pass": 1024} '
            'if "sched=3" in split and bad != "old" else {})')
FAKE = swap(FAKE, '''            for other in c.get("decoders", []):
                assert live[other]["made"] and c["every"] and 1 <= len(c["request_ids"]) <= 3
                token(other)
            if "decoders" in c: say(event="batch_part", op="verify_step")
''', '''            for _ in range(48 // c["every"] if "decoders" in c and bad != "alone" else 0):
                for other in c["decoders"]:
                    if other in live: token(other)
                say(event="batch_part", op="verify_step")
''')


# The cut at the last page of a prompt. A lane batch reads the rest in the same command.
FAKE = swap(FAKE, "def prefill(rid, launch=8192):", "def prefill(rid, launch=8192, op=''):")
FAKE = swap(FAKE, '            prefill(rid)\n', '            prefill(rid, op=op)\n')
FAKE = swap(FAKE, '''        rows = min(launch, len(r["ids"]) - r["at"])
''', '''        rows = min(launch, len(r["ids"]) - r["at"])
        cut = (len(r["ids"]) - 9) // 64 * 64 - r["at"]
        if op == "prefill" and bad != "uncut" and rows == len(r["ids"]) - r["at"] and len(r["ids"]) % 64 and cut >= 64: rows = cut
''')
FAKE = swap(FAKE, 'live[rid] = {"ids": r["ids"], "want": tokens(r["ids"], r["max_tokens"]), "at": 0,',
            'live[rid] = {"ids": r["ids"], "want": tokens(r["ids"], r["max_tokens"]), '
            '"at": max(0, len(r["ids"]) - 129) // 64 * 64 if 2700 < len(r["ids"]) < 2900 else 0,')


class SplitFnSchedTest(base.FakeEngineTest):
    def setUp(self):
        with mock.patch.object(base, "FAKE", FAKE):
            super().setUp()

    def call(self, *argv, bad="", expect=0):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"FAKE_BAD": bad}), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            code = split_fn_sched.main([str(a) for a in argv])
        self.assertEqual(code, expect, out.getvalue())
        return out.getvalue()

    def leg(self, name, split, **kw):
        return self.call("exact", self.root / name, "--split", split, "--bin", self.bin, "--ckpt", self.ckpt, "--ids",
                         self.ids, **kw)

    def test_the_new_commands_equal_the_solo_run(self):
        self.assertNotIn("USED lane", self.leg("a", "1"))
        self.assertEqual(self.leg("b", "1,sched=3").count("USED"), 3)
        self.assertIn("PASS exact", self.call("compare", self.root / "a", self.root / "b"))
        self.assertEqual(self.leg("c", "1,queues=own,wide=1,sched=3").count("USED"), 3)
        self.assertIn("PASS exact", self.call("compare", self.root / "a", self.root / "c"))

    def test_other_bits_are_found(self):
        self.leg("a", "1")
        self.leg("b", "1,sched=3", bad="wrong")
        self.assertIn("rows: ", self.call("compare", self.root / "a", self.root / "b", expect=1))

    def test_an_unused_path_fails(self):
        self.assertIn("prefill_lane_gather None", self.leg("a", "1,sched=3", bad="old", expect=1))
        self.assertIn("0 decode passes", self.leg("b", "1,sched=3", bad="alone", expect=1))
        self.assertIn("no saved state", self.leg("c", "1,sched=3", bad="uncached", expect=1))
        self.assertIn("follow took 1 launches, not 2", self.leg("d", "1,sched=3", bad="uncut", expect=1))

    def test_proof_reads_the_server_log(self):
        def note(**fields):
            return "crucible_sched " + json.dumps(fields) + "\n"
        batch = note(op="lane_batch", request_ids=[1, 2, 3], decoders=0, sat_out=0)
        waited = note(op="lane_batch", request_ids=[4, 5, 6], decoders=0, sat_out=3)
        def launch(rid, done, total):
            return "crucible_prefill " + json.dumps({"request_id": rid, "done": done, "total": total}) + "\n"
        note_9 = note(op="short_pass", request_id=9, rows=93, behind=7, behind_rows=20000)
        long = launch(7, 12288, 20000)
        passed = long + note_9 + launch(9, 64, 93) + launch(9, 93, 93) + launch(7, 19968, 20000)
        once = long + note_9 + launch(9, 93, 93) + launch(7, 19968, 20000)
        late = passed + note_9 + launch(9, 64, 93) + launch(7, 19968, 20000) + launch(9, 93, 93)
        log = self.root / "server.log"
        for text, sched, proved in ((batch + waited + passed, 3, True), (batch + waited, 1, True), (passed, 2, True),
                                    ("crucible_prefill {}\n", 0, True), (batch + passed, 3, False),
                                    (batch + waited, 3, False), (passed, 0, False), ("", 2, False), (once, 2, False),
                                    (late, 2, False)):
            log.write_text(text)
            said = self.call("proof", log, "--sched", sched, expect=0 if proved else 1)
            self.assertEqual(said.count("NOT PROVED"), 0 if proved else 1, said)




# app.speedtest of the speed test, as far as `speed` needs it.
SPEEDTEST = r'''
import json, urllib.request
_CONC_PROMPTS, _SHORT_QUESTION = [f"p{i}" for i in range(8)], "Why?"
def load_prompt(case): return {"text": "abcd" * {"prose_31k": 31000, "code_5k": 5000}.get(case, 3000)}
def _nonce_run(text): return "Run id: x\n\n" + text
def stream_chat(base, model, content, tokens):
    messages = [{"role": "user", "content": content}] if isinstance(content, str) else content
    assert [m["role"] for m in messages] in (["user"], ["user", "assistant", "user"])
    body = {"model": model, "messages": messages, "max_tokens": tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode())).read()
    return {"ttft": 1.0, "err": None, "_reply": {"role": "assistant", "content": "ok"}}
def _conc_leg(base, model, texts, tokens):
    return {"errors": 0, "agg_decode_tps": 100.0, "per": [stream_chat(base, model, t, tokens) for t in texts]}
'''


class SchedWindowTest(wide.Window, unittest.TestCase):
    """tools/split_fn_sched.sh with a fake engine, server and speed test."""
    script = "split_fn_sched.sh"

    def setUp(self):
        super().setUp()
        (self.root / "app").mkdir()
        (self.root / "app" / "speedtest.py").write_text(SPEEDTEST)
        self.env["SPLIT_FN_SPEED_ARGS"] = f"--wait 0 --gap 0.02 --speedtest {self.root}"

    def test_exact_window(self):
        (self.tree / "build" / "bin" / "crucible").write_text(FAKE.replace("@PYTHON@", sys.executable))
        text = self.window("exact")
        self.assertIn("PASS exact: 1 against 1,sched=3", text)
        self.assertIn("SCHED OK exact", text)
        self.assertIn("PASS exact: 1 against 1,queues=own,wide=1,sched=3", self.window("exact", KEYS="queues=own,wide=1"))
        self.assertIn("prefill_lane_gather None", self.window("exact", bad="old", expect=1))
        self.assertEqual(self.services(), ["stop", "start"] * 3)

    def test_speed_window(self):
        text = self.window("speed")
        self.assertIn("\nPROVED sched=0", text)
        self.assertIn("\nPROVED sched=2", text)
        self.assertNotIn("sched=3", text)
        text = self.window("speed", QUEUE_FIX="queues=own")
        self.assertIn("\nPROVED sched=3", text)
        self.assertIn("1,chunks=3,queues=own", text)
        self.assertIn("waited for a second long launch", self.window("speed", bad="late", expect=1))
        self.assertIn("NOT PROVED sched=2", self.window("speed", bad="unproved", expect=1))

    def test_ends(self):
        self.assertIn("the server with sched=0 ended", self.window("speed", bad="die", expect=1))
        self.assertEqual(self.services(), ["stop", "start"])
        self.volt.write_text("OD_VDDGFX_OFFSET:\n-50mV\n")
        self.assertIn("'-50mV', not 0mV", self.window("speed", expect=1))
        self.assertEqual(self.services(), ["stop", "start"])
