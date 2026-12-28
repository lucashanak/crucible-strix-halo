#!/usr/bin/env python3
"""Checks of sched=N (engine/split/plan.h) on the real Flash-Next model. tools/split_fn_sched.sh runs them in a window.

  exact OUT --split 1            the prompts one after the other, as today
  exact OUT --split 1,sched=3    the same prompts with the commands that the scheduler sends for sched=3; more keys may
                                 stand before sched=3 (1,queues=own,wide=1,sched=3)
  compare A B                    tokens and row hashes of the two runs
  speed OUT --port N --model M
                                 bursts of eight, then short follow-ups behind long prompts, against a running server
  proof LOG --sched N            the server log must show that the scheduler took the new paths, or for 0 that it did not

`exact` talks to the engine without the server: the server removes the switch that writes the hashes. So `exact` proves the
bits, and `speed` with `proof` proves that the real scheduler sends these commands.
"""
import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interleave_check  # noqa: E402
import split_fn_ref as ref  # noqa: E402
from split_fn_ref import CheckError  # noqa: E402

BURST = (3008, 3008, 3008, 4096, 1025, 2500, 3003, 4095)
LONG, SHORT, NEXT = 30000, 43, 40
COLD, TAIL = 700, 29  # a cold question, and a follow-up of 100 rows or more that ends TAIL rows behind a page
EVERY = 15  # three times --prefill-interleave 5
FOLLOW_UP = ("Now explain the part that you find the hardest to follow. Say first what it reads and what it changes, then which "
             "inputs would break it, and then how you would test it with as little code as possible. Name each function that "
             "takes part, in the order in which a request reaches it, and say for each one what happens when it fails halfway "
             "through its work and who cleans up after it. Use short sentences. Leave out all praise, and do not repeat the "
             "code. At the end, name the single change that would make this part easier to read.")
PASSES = 3  # of 48 layers with that interval (interleave_passes)


class Batch(ref.Batch):
    """Counts the decode passes inside prompt commands, and keeps the cached rows of each open."""

    def __init__(self, proc):
        self.parts, self.cached = 0, {}
        super().__init__(proc)

    def _read(self):
        event = super()._read()
        if event["event"] == "batch_part":
            self.parts += 1
        elif event["event"] == "opened":
            self.cached[event["request_id"]] = event.get("cached_tokens", 0)
        return event

    def open_cached(self, name, ids, tokens):
        rid = len(self.names) + 1
        self.names[rid], self.tokens[rid] = name, []
        self.command("open", request_id=rid,
                     request={"ids": ids, "max_tokens": tokens, "spec": 7, "draft_head": "64k", "draft_q": 0.3,
                              "draft_adapt": 0, "stop_ids": [], "temperature": 0, "cache_control": "auto"})
        return rid


def pass_long(batch, rid, long, launches):
    """The whole short prompt between two launches of the long one, as the scheduler sends it."""
    count = 0
    while not batch.tokens[rid]:
        batch.command("prefill", request_id=rid)
        count += 1
    if batch.tokens[long]:
        raise CheckError("the long prompt ended before the short ones")
    if count != launches:
        raise CheckError(f"{batch.names[rid]} took {count} launches, not {launches}")


def drive(batch, ids, sched):
    gather, short_pass = batch.ready.get("prefill_lane_gather"), batch.ready.get("prefill_short_pass")
    if (gather, short_pass) != ((True, 1024) if sched else (None, None)):
        raise CheckError(f"the ready event has prefill_lane_gather {gather} and prefill_short_pass {short_pass}")
    prompts = [ids.cut(rows, 1100 * i) for i, rows in enumerate(BURST)]
    burst = [batch.open_cached(f"burst_{i}", prompt, 200) for i, prompt in enumerate(prompts)]
    if sched:
        if batch.ready.get("prefill_lane_batch", 0) < 3:
            raise CheckError("this window needs three lanes")
        batch.command("prefill_batch", request_ids=burst[:3])
        batch.command("prefill_batch", request_ids=burst[3:6])  # the first three have a token each and sit out
        batch.command("verify_step", request_ids=batch.live(burst[:6]))
        beside, before = batch.live(burst[:6]), batch.parts
        if len(beside) != 6:
            raise CheckError("a stream ended before the last lane batch")
        batch.command("prefill_batch", request_ids=burst[6:], decoders=beside, every=EVERY)
        passes = batch.parts - before
        if passes < PASSES:
            raise CheckError(f"{passes} decode passes in the last lane batch, not {PASSES} or more")
        print(f"USED lane batches of 3, 3 (3 streams sat out) and 2 (6 streams, every {EVERY}, {passes} passes)")
    else:
        for rid in burst:
            batch.prefill(rid)
    batch.drain("verify_step", burst)
    long_ids, short_ids = ids.cut(LONG, 500), ids.cut(SHORT, 200, "code_5k")
    history = prompts[5] + batch.tokens[burst[5]]
    follow_ids = history + ids.cut(100 + (TAIL - len(history) - 100) % 64, 1500, "prose_4k")
    long, short = batch.open_cached("long", long_ids, 24), batch.open_cached("short", short_ids, 200)
    follow = batch.open_cached("follow", follow_ids, 24)
    cold = batch.open_cached("cold", ids.cut(COLD, 2500, "code_5k"), 24)
    if not batch.cached[follow]:
        raise CheckError("the follow-up found no saved state")
    if sched:
        batch.command("prefill", request_id=long)
        pass_long(batch, short, long, 1)
        batch.command("prefill", request_id=long, request_ids=[short], every=5)
        pass_long(batch, follow, long, 2)
        batch.command("prefill", request_id=long, request_ids=batch.live([short, follow]), every=5)
        pass_long(batch, cold, long, 2)
        print(f"USED {SHORT}, {len(follow_ids) - batch.cached[follow]} (behind {batch.cached[follow]}) and {COLD} rows passed "
              f"between launches of {LONG}, each up to its first token")
        batch.prefill(long, beside=[short, follow, cold], every=5)
    else:
        for rid in (long, short, follow, cold):
            batch.prefill(rid)
    batch.drain("verify_step", [long, short, follow, cold])
    # The next turn reads the state that each kind of launch saved.
    turns = []
    for i, (rid, prompt) in enumerate([(burst[0], prompts[0]), (burst[3], prompts[3]), (burst[7], prompts[7]),
                                       (long, long_ids)]):
        turn = batch.open_cached(f"next_{i}", prompt + batch.tokens[rid] + ids.cut(NEXT, 300 * i, "prose_4k"), 24)
        batch.prefill(turn)
        turns.append(turn)
    cached = [batch.cached[turn] for turn in turns]
    if not all(cached):
        raise CheckError(f"a next turn found no saved state: {cached} cached rows")
    print(f"USED saved states, cached rows {cached}")
    batch.drain("verify_step", turns)
    batch.check_done()


def exact(args):
    args.lanes, args.deck = 3, "sched"
    ids, run = ref.Ids(args.ids), ref.Run(args, args.out)
    start = time.monotonic()
    command = ["serve", run.ckpt, "--streams", ref.STREAMS, "--ctx", 40960, "--prefill", ref.CHUNK,
               "--conversation-cache-mib", 4096]
    pipe = ref.subprocess.PIPE
    with run.engine(command, {"CRUCIBLE_INTERLEAVE_CHECK": str(run.out / "rows.check")}, stdin=pipe, stdout=pipe) as proc:
        batch = Batch(proc)
        loaded = time.monotonic() - start
        drive(batch, ids, "sched=3" in args.split.split(","))
        proc.stdin.close()
        proc.wait()
    run.finish(proc)
    result = {batch.names[rid]: tokens for rid, tokens in batch.tokens.items()}
    (run.out / "result.json").write_text(json.dumps({"split": args.split, "ids": ids.hash, "result": result}))
    print(f"{args.split}: {len(result)} requests, load {loaded:.0f} s, work {time.monotonic() - start - loaded:.0f} s")


def compare(args):
    a, b = (json.loads((path / "result.json").read_text()) for path in (args.a, args.b))
    if a["ids"] != b["ids"] or a["result"].keys() != b["result"].keys():
        raise CheckError("the runs are not comparable")
    bad = [f"{name}: tokens differ from token {ref.first_difference(tokens, b['result'][name])}"
           for name, tokens in a["result"].items() if tokens != b["result"][name]]
    (ra, ca, xa), (rb, cb, xb) = (interleave_check.load(path / "rows.check") for path in (args.a, args.b))
    # Every prompt of the burst has the launch of its solo run. The long prompt has others beside the short one.
    for kind, left, right, floor in (("rows", ra, rb, 0.9 * min(len(ra), len(rb))), ("chunks", ca, cb, len(BURST))):
        shared, wrong = interleave_check.compare(left, right)
        print(f"{kind}: {len(left)} and {len(right)}, shared {shared}, different {wrong}")
        if wrong or shared < max(1, floor):
            bad.append(f"{kind}: {wrong} differ, {shared} shared of at least {floor:.0f}")
    if xa or xb:
        bad.append(f"conflicts within a run: {xa} and {xb}")
    for line in bad:
        print("  " + line)
    print(f"{'FAIL' if bad else 'PASS'} exact: {a['split']} against {b['split']}, {len(a['result'])} requests")
    return 1 if bad else 0


def lines(path, name):
    prefix = name + " "
    with open(path, errors="replace") as log:
        return [json.loads(line[len(prefix):]) for line in log if line.startswith(prefix)]


def speed(args):
    sys.path.insert(0, args.speedtest)
    from app import speedtest as st
    base, out = f"http://127.0.0.1:{args.port}", {}
    code = st.load_prompt("code_5k")["text"]
    st.stream_chat(base, args.model, st._nonce_run(code), 16)  # first launches of every shape
    texts = [st.load_prompt(case)["text"] for case in st._CONC_PROMPTS]
    for i in range(args.bursts):
        leg = st._conc_leg(base, args.model, texts, 256)
        ttft = sorted(round(x["ttft"] or 0, 2) for x in leg["per"])
        out[f"burst_{i}"] = {k: v for k, v in leg.items() if k != "per"} | {"ttft": ttft}
        print(f"BURST {i} errors {leg['errors']} ttft {ttft} median {statistics.median(ttft):.2f} max {ttft[-1]:.2f}, "
              f"decode {leg.get('agg_decode_tps') or 0:.0f} tok/s", flush=True)
    # Two conversations for follow-ups. Their question is longer than a page, so the engine reads it in two launches.
    talks = []
    for _ in range(2):
        talk = [{"role": "user", "content": st._nonce_run(code)}]
        first = st.stream_chat(base, args.model, talk, 32)
        if first.get("err"):
            raise CheckError(f"no conversation: {first['err']}")
        talks.append(talk + [first["_reply"], {"role": "user", "content": FOLLOW_UP}])
    cold = st.load_prompt("prose_4k")["text"][:2800]  # about 700 tokens
    asks = [talks[0], st._nonce_run(cold), st._nonce_run(st._SHORT_QUESTION), talks[1]]
    # Prompts of about 20K tokens wait for each other until they are overdue. Short questions arrive between them.
    prose, short, long = st.load_prompt("prose_31k")["text"], [], []
    ask = lambda content, tokens, to: to.append(st.stream_chat(base, args.model, content, tokens))
    threads = [threading.Thread(target=ask, args=(st._nonce_run(prose[: len(prose) * 2 // 3]), 8, long))
               for _ in range(args.long)]
    for thread in threads:
        thread.start()
    begin = time.monotonic()
    while any(thread.is_alive() for thread in threads):
        if time.monotonic() - begin > args.wait and len(threads) < args.long + len(asks):
            threads.append(threading.Thread(target=ask, args=(asks[len(threads) - args.long], 8, short)))
            threads[-1].start()
            time.sleep(args.gap)
        time.sleep(min(0.2, args.gap))
    waits = {name: sorted(round(r["ttft"] or 0, 2) for r in rows) for name, rows in (("short", short), ("long", long))}
    errors = [r["err"] for r in short + long if r.get("err")]
    out["follow_ups"] = waits | {"errors": errors}
    print(f"FOLLOW-UPS errors {len(errors)} short ttft {waits['short']} long ttft {waits['long']}")
    args.out.write_text(json.dumps(out, indent=1))
    if errors or len(short) < len(asks) or any(out[f"burst_{i}"]["errors"] for i in range(args.bursts)):
        raise CheckError("a request failed or did not run")


def broken_passes(path):
    """(launches of each short prompt that passed, those whose first token came after the next long launch)."""
    counts, broken, now = [], [], None
    for line in Path(path).read_text(errors="replace").splitlines():
        name, _, body = line.partition(" ")
        if name not in ("crucible_sched", "crucible_prefill"):
            continue
        row = json.loads(body)
        if row.get("op") == "short_pass":
            now = {"id": row["request_id"], "behind": row["behind"], "count": 0}
        elif name == "crucible_prefill" and now and row["request_id"] == now["id"]:
            now["count"] += 1
            if row["done"] >= row["total"]:
                counts.append(now["count"])
                now = None
        elif name == "crucible_prefill" and now and row["request_id"] == now["behind"]:
            broken.append(now["id"])
            now = None
    return counts, broken


def proof(args):
    notes = lines(args.server_log, "crucible_sched")
    groups = [(len(n["request_ids"]), n["decoders"], n["sat_out"]) for n in notes if n["op"] == "lane_batch"]
    passes = [(n["rows"], n["behind_rows"]) for n in notes if n["op"] == "short_pass"]
    print(f"lane batches (prompts, decoders, sat out): {groups}")
    counts, broken = broken_passes(args.server_log)
    print(f"short passes (rows, rows of the overdue prompt): {passes}, launches up to the first token {counts}")
    wanted = {"a lane batch of three": (args.sched & 1, any(g[0] == 3 for g in groups)),
              "a launch that new streams sat out": (args.sched & 1, any(g[0] > 1 and g[2] for g in groups)),
              "a short prompt that passed": (args.sched & 2, bool(passes)),
              "a short prompt that passed in two launches": (args.sched & 2, any(n >= 2 for n in counts)),
              "a short prompt that waited for a second long launch": (0, bool(broken))}
    bad = [f"{'no' if want else 'unexpected'}: {what}" for what, (want, seen) in wanted.items() if bool(want) != seen]
    print(f"NOT PROVED sched={args.sched}, {'; '.join(bad)}" if bad else f"PROVED sched={args.sched}")
    return 1 if bad else 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("exact")
    p.add_argument("out", type=Path)
    p.add_argument("--split", required=True)
    for name in ("bin", "ckpt", "ids"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--limit", type=float, default=240)
    p = sub.add_parser("compare")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p = sub.add_parser("speed")
    p.add_argument("out", type=Path)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--bursts", type=int, default=2)
    p.add_argument("--long", type=int, default=5)
    p.add_argument("--wait", type=float, default=14, help="s before the first short prompt")
    p.add_argument("--gap", type=float, default=3, help="s between two short prompts")
    p.add_argument("--speedtest", default="/opt/speedtest")
    p = sub.add_parser("proof")
    p.add_argument("server_log")
    p.add_argument("--sched", type=int, choices=(0, 1, 2, 3), required=True)
    args = parser.parse_args(argv)
    try:
        return {"exact": exact, "compare": compare, "speed": speed, "proof": proof}[args.command](args) or 0
    except (CheckError, OSError, json.JSONDecodeError) as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
