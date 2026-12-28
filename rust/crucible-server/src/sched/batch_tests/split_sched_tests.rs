//! `sched=N` of the split (Flash-Next): a gathered burst (bit 1), short prompts that pass an overdue long one (bit 2),
//! and the commands of an engine that asks for neither.
use super::*;
use std::collections::HashMap;

/// One command: op, prompts or stepped streams, decoders, every, and its start time.
#[derive(Clone, Debug, PartialEq)]
struct Sent {
    op: String,
    ids: Vec<u64>,
    decoders: Vec<u64>,
    every: i64,
    at: f64,
}

/// A model engine: 3,000 prompt rows a second, 12,288 rows a launch without decoders and one chunk beside them, 30 ms for
/// each decode pass. A `prefill` that would end the prompt stops at its last 64-row page first (PagedPrefillCut).
struct Bench {
    s: Scripted,
    sent: Arc<Mutex<Vec<Sent>>>,
    left: Arc<Mutex<HashMap<u64, (i64, i64)>>>,
    next: u64,
    pages: Arc<Mutex<bool>>,
}

fn id_list(command: &Value, key: &str) -> Vec<u64> {
    let list = command.get(key).and_then(Value::as_list).into_iter().flatten();
    list.filter_map(|id| int_of(Some(id)).map(|id| id as u64)).collect()
}

/// The rows of a launch of at most `limit`: a page cut leaves 9 to 72 rows for the launch after it.
fn launch_rows(total: i64, done: i64, limit: i64) -> i64 {
    let page = total / 64 * 64;
    let cut = if total - page <= 8 { page - 64 } else { page };
    let paged = done + limit >= total && total % 64 != 0 && cut - done >= 64;
    if paged { cut - done } else { limit.min(total - done) }
}

fn bench(chunk: i64) -> Bench {
    let mut s = backend_with(&[]);
    s.batch.streams = 8;
    s.batch.free_contexts = vec![262_144; 8];
    s.batch.prefill_rows = Some(chunk);
    s.batch.prefill_batch_op = true;
    s.batch.prefill_batch_rows = Some(16_384);
    s.batch.prefill_interleave = 5;
    s.clock.set(0.0);
    let sent = Arc::new(Mutex::new(vec![]));
    let left: Arc<Mutex<HashMap<u64, (i64, i64)>>> = Arc::default();
    let pages = Arc::new(Mutex::new(true));
    let (log, rows, clock, cuts) = (sent.clone(), left.clone(), s.clock.clone(), pages.clone());
    s.link.respond(move |command| {
        let op = command.get("op").and_then(Value::as_str).unwrap_or("").to_string();
        let one = int_of(command.get("request_id")).map(|id| id as u64);
        if op == "open" {
            let id = one.expect("open");
            let opened = format!(
                r#"{{"event":"opened","request_id":{id},"slot_generation":{id},"slot_context":262144,"cached_tokens":0}}"#
            );
            return vec![v(&opened), batch_end("open")];
        }
        if op == "close" {
            return vec![batch_end("close")];
        }
        let ids = one.map_or_else(|| id_list(command, "request_ids"), |id| vec![id]);
        let decoders = match op.as_str() {
            "prefill" => id_list(command, "request_ids"),
            "prefill_batch" => id_list(command, "decoders"),
            _ => vec![],
        };
        let every = int_of(command.get("every")).unwrap_or(0);
        lock(&log).push(Sent { op: op.clone(), ids: ids.clone(), decoders: decoders.clone(), every, at: clock.monotonic_now() });
        let mut events = vec![];
        if !op.starts_with("prefill") {
            clock.advance(0.03);
            events.extend(ids.iter().map(|id| token(*id, *id, 7)));
            events.push(batch_end(&op));
            return events;
        }
        for _ in 0..if decoders.is_empty() { 0 } else { interleave_passes(every, 48) } {
            clock.advance(0.03);
            events.extend(decoders.iter().map(|id| token(*id, *id, 7)));
            events.push(v(r#"{"event":"batch_part","op":"verify_step","pass_rows":1}"#));
        }
        let limit = if op == "prefill_batch" || decoders.is_empty() { 12_288 } else { chunk };
        let mut cursor = 0;
        for id in ids {
            let mut rows = lock(&rows);
            let (total, done) = rows.get_mut(&id).expect("prompt");
            let paged = op == "prefill" && *lock(&cuts);
            let run = if paged { launch_rows(*total, *done, limit) } else { limit.min(*total - *done) };
            *done += run;
            cursor = *done;
            clock.advance(run as f64 / 3000.0);
            if done == total {
                events.push(token(id, id, 5));
            }
        }
        events.push(match op.as_str() {
            "prefill" => v(&format!(r#"{{"event":"batch_end","op":"prefill","cursor":{cursor}}}"#)),
            _ => batch_end(&op),
        });
        events
    });
    Bench { s, sent, left, next: 1, pages }
}

/// Three prompt lanes, with these bits of `sched`.
fn split_bench(sched: i64) -> Bench {
    let mut b = bench(4096);
    b.s.batch.prefill_lane_batch = 3;
    b.s.batch.prefill_lane_gather = sched & 1 != 0;
    b.s.batch.prefill_short_pass = if sched & 2 != 0 { 1024 } else { 0 };
    b
}

impl Bench {
    /// A follow-up turn: `rows` new rows behind a cached prefix.
    fn add_behind(&mut self, cached: i64, rows: i64) -> u64 {
        let id = self.add(cached + rows);
        lock(&self.left).insert(id, (cached + rows, cached));
        let entry = &mut self.s.batch.active[&id];
        (entry.prefilled, entry.initial_prefill_rows) = (cached, Some(rows));
        id
    }

    /// The prompt of each prefill command.
    fn prompts(&self) -> Vec<u64> {
        self.sent().iter().filter(|c| c.op.starts_with("prefill")).flat_map(|c| c.ids.clone()).collect()
    }

    fn add(&mut self, rows: i64) -> u64 {
        let id = self.next;
        self.next += 1;
        let payload = d(&format!(r#"{{"ids": {}, "max_tokens": 100000, "spec": 0}}"#, range_ids(rows)));
        let mut entry = live(job_with(payload, 200_000));
        entry.slot_context = 262_144;
        entry.admitted_at = self.s.clock.monotonic_now();
        entry.job.turn_set("request_id", Value::Int(id as i64));
        self.s.batch.active.insert(id, entry);
        lock(&self.left).insert(id, (rows, 0));
        self.s.batch.free_contexts.pop();
        self.s
            .batch
            .command(d(&format!(r#"{{"op": "open", "request_id": {id}, "request": {{}}}}"#)), None)
            .expect("open");
        id
    }

    /// The worker loop with these (time, rows) arrivals, for `commands` commands or until nothing is left to do.
    fn run(&mut self, arrivals: &[(f64, i64)], commands: usize, mut check: impl FnMut(&Bench, &[u64], &Sent)) {
        let mut arrivals = arrivals.iter().copied().peekable();
        let target = lock(&self.sent).len() + commands;
        while lock(&self.sent).len() < target {
            let now = self.s.clock.monotonic_now();
            if let Some((_, rows)) = arrivals.next_if(|(at, _)| *at <= now) {
                self.add(rows);
            }
            let next = arrivals.peek().map(|(at, _)| *at);
            if next.is_some_and(|at| at <= now) {
                continue;
            }
            if let Some(wait) = self.s.batch.cold_burst_wait() {
                self.s.clock.set(next.map_or(now + wait, |at| at.min(now + wait)));
                continue;
            }
            let ready = self.s.batch.ready().expect("ready");
            if self.s.batch.schedule().expect("schedule") {
                let sent = lock(&self.sent).last().cloned().expect("command");
                check(self, &ready, &sent);
            } else if let Some(at) = next {
                self.s.clock.set(at);
            } else {
                return;
            }
        }
    }

    fn sent(&self) -> Vec<Sent> {
        lock(&self.sent).clone()
    }

    fn notes(&self, op: &str) -> Vec<Value> {
        let all = self.s.sink.bodies("crucible_sched").into_iter();
        all.filter(|line| line.get("op").and_then(Value::as_str) == Some(op)).collect()
    }
}

fn digest(b: &Bench) -> (usize, u64) {
    let sent = b.sent();
    let text: Vec<String> =
        sent.iter().map(|c| format!("{} {:?} {:?} {} {:.4}", c.op, c.ids, c.decoders, c.every, c.at)).collect();
    let hash = text
        .join("\n")
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, byte| (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3));
    (sent.len(), hash)
}

/// A burst, a long prompt, short follow-ups and mid-size prompts.
const MIXED: [(f64, i64); 8] =
    [(0.0, 3000), (0.004, 2900), (0.009, 119_547), (0.5, 3100), (2.0, 700), (30.0, 43), (60.0, 5000), (90.0, 300)];
const BURST: [(f64, i64); 8] = [
    (0.0, 3000),
    (0.004, 3000),
    (0.008, 3000),
    (0.012, 3000),
    (0.016, 3000),
    (0.02, 3000),
    (0.024, 3000),
    (0.028, 3000),
];

/// (commands, digest) for MIXED and BURST with lanes, with packed passes, and with neither.
const GOLDEN: [(usize, u64); 6] = [
    (400, 13_779_299_956_342_341_917),
    (400, 4_963_839_449_465_276_437),
    (400, 2_032_714_074_328_732_065),
    (400, 9_577_530_224_095_502_833),
    (400, 16_199_323_838_071_967_040),
    (400, 14_144_988_549_140_817_610),
];

#[test]
fn without_the_fields_the_commands_are_those_of_the_version_before() {
    // The digests come from the same test on 8274b56, the commit before these fields.
    let mut got = vec![];
    for arrivals in [MIXED, BURST] {
        for family in ["lanes", "pack", "plain"] {
            let mut b = bench(if family == "pack" { 2048 } else { 4096 });
            *lock(&b.pages) = false; // as in the run that gave the digests
            b.s.batch.prefill_lane_batch = if family == "lanes" { 3 } else { 0 };
            b.s.batch.prefill_pack = (family == "pack").then_some(PACK);
            b.run(&arrivals, 400, |_, _, _| {});
            assert!(b.s.sink.bodies("crucible_sched").is_empty());
            got.push(digest(&b));
        }
    }
    assert_eq!(got, GOLDEN);
}

#[test]
fn ready_fields_reach_the_check() {
    // (fields, gather, rows of a short pass)
    for (fields, gather, pass) in [
        ("", false, 0),
        (r#","prefill_lane_batch":3"#, false, 0),
        (r#","prefill_lane_batch":3,"prefill_lane_gather":true"#, true, 0),
        (r#","prefill_lane_batch":3,"prefill_short_pass":1024"#, false, 1024),
        (r#","prefill_lane_batch":3,"prefill_lane_gather":true,"prefill_short_pass":1024"#, true, 1024),
        (r#","prefill_lane_gather":true"#, false, 0),
        (r#","prefill_lane_batch":3,"prefill_lane_gather":1,"prefill_short_pass":true"#, false, 0),
        (r#","prefill_short_pass":0"#, false, 0),
        (r#","prefill_short_pass":4097"#, false, 0),
    ] {
        let (mut check, mut config) = ready_check(128, 1);
        let ready = format!(
            r#"{{"event":"ready","protocol":"batch-v1","context":128,"streams":1,"slot_contexts":[128],"prefill_rows":64,"prefill_batch":true{fields}}}"#
        );
        check.validate(&mut config, &v(&ready)).expect("ready");
        assert_eq!((check.prefill_lane_gather, check.prefill_short_pass), (gather, pass), "{fields}");
    }
}

#[test]
fn a_gathered_burst_of_eight_runs_as_three_three_two() {
    let mut b = split_bench(1);
    b.run(&BURST, 5, |_, _, _| {});
    let sent = b.sent();
    let seen: Vec<_> = sent.iter().map(|c| (c.op.as_str(), c.ids.clone(), c.decoders.len(), c.every)).collect();
    let all = |n: u64| (1..=n).collect::<Vec<u64>>();
    assert_eq!(
        seen,
        [
            ("prefill_batch", vec![1, 2, 3], 0, 0),
            ("prefill_batch", vec![4, 5, 6], 0, 0), // 1, 2 and 3 have one token each and sit out
            ("verify_step", all(6), 0, 0),
            ("prefill_batch", vec![7, 8], 6, 15),
            ("verify_step", all(8), 0, 0),
        ]
    );
    assert!((sent[0].at - 0.008).abs() < 1e-9, "starts with the third prompt: {}", sent[0].at);
    let notes = b.notes("lane_batch");
    let want = [
        r#"{"op":"lane_batch","request_ids":[1,2,3],"decoders":0,"sat_out":0}"#,
        r#"{"op":"lane_batch","request_ids":[4,5,6],"decoders":0,"sat_out":3}"#,
        r#"{"op":"lane_batch","request_ids":[7,8],"decoders":6,"sat_out":0}"#,
    ];
    assert_eq!(notes.len(), want.len());
    for (note, want) in notes.iter().zip(want) {
        assert!(crucible_chat::value::py_eq(note, &v(want)), "{note:?}");
    }
    // Today the first prompt runs alone.
    let mut today = split_bench(0);
    today.run(&BURST, 1, |_, _, _| {});
    assert_eq!((today.sent()[0].op.as_str(), today.sent()[0].at), ("prefill", 0.0));
}

#[test]
fn a_lone_prompt_waits_eight_milliseconds_and_full_lanes_do_not() {
    let start = |arrivals: &[(f64, i64)]| {
        let mut b = split_bench(1);
        b.run(arrivals, 1, |_, _, _| {});
        let first = b.sent()[0].clone();
        ((first.at * 1e6).round() as i64, first.ids)
    };
    assert_eq!(start(&[(0.0, 3000)]), (8000, vec![1]));
    assert_eq!(start(&[(0.0, 3000), (0.0, 3000), (0.0, 3000), (0.0, 3000)]), (0, vec![1, 2, 3]));
    assert_eq!(start(&[(0.0, 3000), (0.007, 3000)]), (15_000, vec![1, 2]));
    // A short, a longer and a cold prompt beside one of them start at once.
    for rows in [500, 4097] {
        assert_eq!(start(&[(0.0, rows)]).0, 0, "{rows}");
        assert_eq!(start(&[(0.0, 3000), (0.0, rows)]).0, 0, "{rows}");
    }
}

#[test]
fn the_gather_ends_thirty_milliseconds_after_the_first_prompt() {
    let near = |left: Option<f64>, want: f64| assert!((left.expect("wait") - want).abs() < 1e-9, "{left:?} {want}");
    let mut b = split_bench(1);
    b.s.batch.prefill_lane_batch = 4;
    b.add(3000);
    near(b.s.batch.cold_burst_wait(), 0.008);
    b.s.clock.set(0.025);
    b.add(3000);
    near(b.s.batch.cold_burst_wait(), 0.005);
    b.s.clock.set(0.03);
    assert_eq!(b.s.batch.cold_burst_wait(), None);
    // Within the time: a decoder, a cancelled prompt, no free slot, a waiting job, or the field missing.
    b.s.clock.set(0.026);
    b.s.batch.active[&1].ready = true;
    assert_eq!(b.s.batch.cold_burst_wait(), None);
    b.s.batch.active[&1].ready = false;
    near(b.s.batch.cold_burst_wait(), 0.004);
    let free = std::mem::take(&mut b.s.batch.free_contexts);
    assert_eq!(b.s.batch.cold_burst_wait(), None);
    b.s.batch.free_contexts = free;
    b.s.batch.waiting.push_back(job(r#"{"ids":[1],"max_tokens":4}"#));
    assert_eq!(b.s.batch.cold_burst_wait(), None);
    b.s.batch.waiting.clear();
    b.s.batch.prefill_lane_gather = false;
    assert_eq!(b.s.batch.cold_burst_wait(), None);
    b.s.batch.prefill_lane_gather = true;
    b.s.batch.active[&2].job.cancel_job();
    assert_eq!(b.s.batch.cold_burst_wait(), None);
}

/// Prompts 1 and 2 pending, and fresh streams 3 and 4.
fn two_and_two() -> Bench {
    let mut b = split_bench(1);
    for rows in [3000, 3000, 2000, 2000] {
        b.add(rows);
    }
    for id in [3, 4] {
        let entry = &mut b.s.batch.active[&id];
        (entry.ready, entry.count, entry.prefilled, entry.last_step) = (true, 1, 2000, Some(0.0));
        lock(&b.left).insert(id, (2000, 2000));
    }
    b
}

#[test]
fn an_established_decoder_never_sits_out() {
    let batch = |b: &mut Bench| {
        let pending = b.s.batch.pending_prefills();
        b.s.batch.lane_batch_candidates(1, &pending).unwrap()
    };
    let along = Some((vec![1, 2], vec![3, 4]));
    assert_eq!(batch(&mut two_and_two()), Some((vec![1, 2], vec![])));
    let established: [fn(&mut LiveRequest); 5] = [
        |e| e.stepped = true,
        |e| e.already_emitted = 40,
        |e| e.initial_prefill_rows = Some(100),
        |e| e.last_step = Some(-0.25),
        |e| {
            e.job = SchedJob::from_parts(crate::sched::job::JobParts {
                after: Some(job(r#"{"ids":[1],"max_tokens":4}"#)),
                capacity: 1000,
                ..crate::sched::job::JobParts::new(d(r#"{"ids":[1],"max_tokens":100}"#), 0.0)
            })
        },
    ];
    for (case, change) in established.into_iter().enumerate() {
        let mut b = two_and_two();
        change(&mut b.s.batch.active[&4]);
        assert_eq!(batch(&mut b), along, "{case}");
        // Without room for its passes there is no lane batch, as today.
        b.s.batch.prefill_interleave = 0;
        assert_eq!(batch(&mut b), None, "{case}");
    }
    // Without a peer nobody sits out. Without the field the fresh streams go along.
    let mut b = two_and_two();
    b.s.batch.active[&2].prefilled = 64;
    assert_eq!(batch(&mut b), None);
    let mut b = two_and_two();
    b.s.batch.prefill_lane_gather = false;
    assert_eq!(batch(&mut b), along);
}

#[test]
fn streams_that_sat_out_decode_before_any_other_prompt() {
    // The launch takes 1 s, and the drain of short prompts beside fresh streams may take 1.5 s.
    let mut b = two_and_two();
    b.add(3000);
    lock(&b.left).insert(1, (3000, 2990));
    lock(&b.left).insert(2, (3000, 2990));
    assert!(b.s.batch.schedule().unwrap());
    assert_eq!(b.sent().last().unwrap().ids, [1, 2, 5]);
    assert!(b.s.batch.active[&3].sat_out && b.s.batch.active[&4].sat_out);
    let short = b.add(500);
    assert!(b.s.batch.schedule().unwrap());
    let step = b.sent().last().cloned().unwrap();
    assert_eq!((step.op.as_str(), step.ids), ("verify_step", vec![1, 2, 3, 4, 5]));
    assert!(!b.s.batch.active[&3].sat_out && b.s.batch.active[&3].stepped);
    assert!(b.s.batch.schedule().unwrap());
    assert_eq!(b.sent().last().unwrap().ids, [short]);
}

#[test]
fn a_gathered_lane_batch_runs_fewer_passes_than_its_reserved_room() {
    for interleave in 1..=47 {
        for gather in [true, false] {
            let mut b = two_and_two();
            b.s.batch.prefill_lane_gather = gather;
            b.s.batch.prefill_interleave = interleave;
            b.s.batch.active[&3].stepped = true;
            let pending = b.s.batch.pending_prefills();
            let (ids, decoders) = b.s.batch.lane_batch_candidates(1, &pending).unwrap().expect("lane batch");
            b.s.batch.prefill_batch(&ids, &decoders).unwrap();
            let every = b.sent().last().unwrap().every;
            assert_eq!(every, if gather { (3 * interleave).min(47) } else { interleave });
            assert!(interleave_passes(every, 48) <= interleave_passes(interleave, 48), "{interleave}");
        }
    }
}

#[test]
fn cancel_and_pause_in_a_gathered_launch_end_as_today() {
    // One prompt runs out of K/V pages and pauses, one is cancelled while the launch runs.
    let mut s = lane_backend(&[3000, 2000, 2500, 40]);
    s.batch.prefill_lane_gather = true;
    s.batch.active[&4].ready = true;
    s.batch.active[&4].stepped = true;
    let part = || v(r#"{"event":"batch_part","op":"verify_step","pass_rows":1}"#);
    s.link.push([token(4, 4, 5), v(r#"{"event":"paused","request_id":3,"slot_generation":3}"#), part()]);
    s.link.push([token(1, 1, 5), token(2, 2, 6), batch_end("prefill_batch")]);
    s.batch.active[&2].job.cancel_job();
    s.batch.prefill_batch(&[1, 2, 3], &[4]).expect("lane batch");
    assert_eq!((s.batch.active[&4].count, s.batch.paused.len()), (1, 1));
    assert!(s.batch.active[&1].ready && !s.batch.active.contains_key(&3));
    answer_boundaries(&s);
    assert!(s.batch.cancelled().expect("cancelled"));
    assert!(!s.batch.active.contains_key(&2) && s.batch.active.contains_key(&1));

    // A stream that sat out is cancelled in the launch: the others decode, and nothing waits for it.
    let mut b = two_and_two();
    assert!(b.s.batch.schedule().unwrap());
    b.s.batch.active[&3].job.cancel_job();
    assert!(b.s.batch.cancelled().unwrap());
    assert!(b.s.batch.schedule().unwrap());
    assert_eq!(b.sent().last().map(|c| (c.op.clone(), c.ids.clone())), Some(("verify_step".into(), vec![1, 2, 4])));
    // Both are cancelled: the prompts that are left go on.
    let mut b = two_and_two();
    b.add(3000);
    b.add(3000);
    assert!(b.s.batch.schedule().unwrap());
    for id in [3, 4, 1, 2, 5] {
        b.s.batch.active[&id].job.cancel_job();
    }
    assert!(b.s.batch.cancelled().unwrap());
    assert!(b.s.batch.schedule().unwrap());
    assert_eq!(b.sent().last().map(|c| (c.op.clone(), c.ids.clone())), Some(("prefill".into(), vec![6])));
}

/// The grammar of one prompt of a launch reaches a dead end at the first token: that prompt opens again, the others go on.
#[test]
fn an_implicit_dead_end_in_a_gathered_launch_reopens_that_prompt_only() {
    let mut s = lane_backend(&[3000, 2000, 2500]);
    s.batch.prefill_lane_gather = true;
    let payload = d(r#"{"ids": [1, 2, 3], "max_tokens": 9, "constraint": {"kind": "structural_tag"}, "constraint_from": 2}"#);
    let mut parts = crate::sched::job::JobParts::new(payload, 0.0);
    parts.implicit_constraint = true;
    let job = SchedJob::from_parts(parts);
    s.batch.active[&2].job = job.clone();
    let free = s.batch.free_contexts.len();
    let text = crate::sched::constraint::DEAD_END_TEXT;
    let dead = crate::dict! {"event" => "error", "request_id" => 2i64, "slot_generation" => 2i64, "error" => text, "recoverable" => true};
    s.link.push([token(1, 1, 5), Value::Dict(dead), token(3, 3, 6), batch_end("prefill_batch")]);
    s.batch.prefill_batch(&[1, 2, 3], &[]).expect("lane batch");
    assert!(s.batch.active[&1].ready && s.batch.active[&3].ready && !s.batch.active.contains_key(&2));
    assert_eq!((s.batch.paused.len(), s.batch.free_contexts.len()), (1, free + 1));
    assert!(job.constraint_dropped() && super::state_order_tests::events(&job).is_empty());
}

#[test]
fn a_refused_or_cancelled_prompt_does_not_hold_the_gather() {
    // The jobs come through the queue. The engine refuses the second open.
    for (refuse, cancel) in [(true, false), (false, true), (false, false)] {
        let mut s = lane_backend(&[]);
        s.batch.prefill_lane_gather = true;
        s.batch.free_contexts = vec![262_144; 8];
        s.clock.set(1.0);
        s.link.respond(move |command| {
            let op = command.get("op").and_then(Value::as_str).unwrap_or("");
            let id = int_of(command.get("request_id")).unwrap_or(0);
            let mut events: Vec<Value> = id_list(command, "request_ids").iter().map(|id| token(*id, *id, 5)).collect();
            if op == "open" && refuse && id == 2 {
                events.push(v(r#"{"event":"error","request_id":2,"recoverable":true,"error":"bad request"}"#));
            } else if op == "open" {
                events.push(v(&format!(
                    r#"{{"event":"opened","request_id":{id},"slot_generation":{id},"slot_context":262144,"cached_tokens":0}}"#
                )));
            }
            events.push(batch_end(op));
            events
        });
        let jobs: Vec<_> =
            (0..3).map(|_| job(&format!(r#"{{"ids": {}, "max_tokens": 100, "spec": 0}}"#, range_ids(3000)))).collect();
        for job in &jobs {
            s.batch.shared.add_pending(job.reserved_tokens());
            assert!(s.batch.shared.jobs.put_nowait(job.clone()).is_ok());
        }
        if cancel {
            jobs[1].cancel_job();
        }
        assert!(s.batch.work_once().expect("work"));
        let commands = s.link.commands();
        let launch = commands.iter().find(|c| c.get("op").and_then(Value::as_str) == Some("prefill_batch"));
        let prompts = id_list(launch.expect("one launch"), "request_ids").len();
        assert_eq!(prompts, if refuse || cancel { 2 } else { 3 }, "{commands:?}");
        assert_eq!(s.batch.active.len(), prompts);
    }
}

#[test]
fn a_short_follow_up_passes_after_one_launch_of_an_overdue_prompt() {
    // The measured case: 43 rows behind 119,547.
    let run = |sched: i64| {
        let mut b = split_bench(sched);
        b.add(119_547);
        b.s.clock.set(300.0); // overdue at 1 s + 2 x 119,547 rows / 1,000
        let short = b.add(43);
        b.run(&[], 14, |_, _, _| {});
        (b.sent().iter().position(|c| c.op == "prefill" && c.ids == [short]), b)
    };
    let (at, b) = run(2);
    assert_eq!(at, Some(1));
    let note = v(r#"{"op":"short_pass","request_id":2,"rows":43,"behind":1,"behind_rows":107259}"#);
    let notes = b.notes("short_pass");
    assert!(notes.len() == 1 && crucible_chat::value::py_eq(&notes[0], &note), "{notes:?}");
    let (at, b) = run(1);
    assert!(at.is_some_and(|at| at > 9), "{at:?}");
    assert!(b.notes("short_pass").is_empty());
}

#[test]
fn a_prompt_that_passes_gets_its_first_token_before_the_next_long_launch() {
    // (cached rows, new rows, launches): the follow-ups r27, r28, r30 and r29 of w8.srv.log, a cold question, an agent step.
    let cases = [
        (105_280, 93, 2),
        (106_048, 89, 2),
        (119_488, 85, 2),
        (112_640, 43, 1),
        (0, 700, 2),
        (0, 900, 2),
        (105_280, 1024, 1),
        (105_280, 1000, 2),
        (0, 24, 1),
    ];
    for (cached, rows, launches) in cases {
        let mut b = split_bench(2);
        b.add(119_547);
        b.s.clock.set(300.0);
        let short = b.add_behind(cached, rows);
        let other = b.add(1024); // may pass only after the next launch of the long prompt
        let mut done = None;
        b.run(&[], 40, |b, _, _| {
            if done.is_none() && b.s.batch.active[&short].ready {
                done = Some(b.prompts());
            }
        });
        let mut want = vec![1];
        want.resize(1 + launches, short);
        assert_eq!(done, Some(want.clone()), "{cached} {rows}");
        want.extend([1, other]);
        assert_eq!(b.prompts()[..want.len()], want, "{cached} {rows}");
    }
}

#[test]
fn a_prompt_that_passes_and_ends_early_gives_the_turn_back() {
    // Between its two launches it is cancelled, or its client stops reading, or a decode step is due.
    for case in 0..3 {
        let mut b = split_bench(2);
        b.add(119_547);
        b.s.clock.set(300.0);
        let short = b.add_behind(105_280, 93);
        b.run(&[], 2, |_, _, _| {});
        assert_eq!((b.prompts(), b.s.batch.short_pass), (vec![1, short], Some(short)));
        let mut want = vec![1, short, 1];
        match case {
            0 => {
                b.s.batch.active[&short].job.cancel_job();
                assert!(b.s.batch.cancelled().unwrap());
            }
            1 => {
                let events = &b.s.batch.active[&short].job.events;
                while events.qsize() + 2 <= events.maxsize() {
                    assert!(events.put_nowait(batch_end("fill")).is_ok());
                }
            }
            _ => {
                let decoder = b.add(2000);
                let entry = &mut b.s.batch.active[&decoder];
                (entry.ready, entry.count, entry.prefilled, entry.stepped) = (true, 1, 2000, true);
                entry.last_step = Some(0.0);
                lock(&b.left).insert(decoder, (2000, 2000));
                want = vec![1, short, short, 1];
            }
        }
        for _ in 0..12 {
            if b.prompts().len() < want.len() {
                assert!(b.s.batch.schedule().unwrap(), "{case}");
            }
        }
        assert_eq!(b.prompts(), want, "{case}");
        assert_eq!(b.s.batch.short_pass, None, "{case}");
    }
}

#[test]
fn a_long_prompt_runs_between_any_two_short_ones_that_pass() {
    let mut b = split_bench(2);
    b.add(119_547);
    b.s.clock.set(300.0);
    for _ in 0..6 {
        b.add(900);
    }
    b.run(&[], 60, |_, _, _| {});
    // 900 rows are 832 and 68.
    assert_eq!(b.prompts()[..19], [1, 2, 2, 1, 3, 3, 1, 4, 4, 1, 5, 5, 1, 6, 6, 1, 7, 7, 1]);
    assert_eq!(b.notes("short_pass").len(), 6);
    // An encoder slice is no launch, and more than 1,024 rows are not short.
    let mut b = split_bench(2);
    b.add(119_547);
    b.s.clock.set(300.0);
    b.add(1025);
    b.run(&[], 2, |_, _, _| {});
    assert_eq!(b.sent().iter().flat_map(|c| c.ids.clone()).collect::<Vec<_>>(), [1, 1]);
    b.s.batch.active[&1].vision_slices = 2;
    b.s.batch.active[&1].admitted_at = -1000.0;
    b.s.batch.overdue_launch = true;
    b.s.batch.command_stub = Some(Box::new(|_, _| (0.0, 0.0)));
    assert!(b.s.batch.schedule().unwrap());
    assert_eq!((b.s.batch.active[&1].vision_slices, b.s.batch.overdue_launch), (1, false));
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config { cases: 48, failure_persistence: None, ..Default::default() })]

    #[test]
    fn no_stream_misses_two_launches_and_every_prompt_ends(
        prompts in proptest::collection::vec((0.0f64..6.0, 0usize..4, 0i64..1000), 1..9), sched in 1i64..=3,
    ) {
        let mut arrivals: Vec<(f64, i64)> =
            prompts.iter().map(|(at, kind, n)| (*at, [20, 1100, 3000, 60_000][*kind] + n)).collect();
        arrivals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut b = split_bench(sched);
        let mut missed: HashMap<u64, u32> = HashMap::new();
        let mut owed = false;
        b.run(&arrivals, 200, |b, ready, sent| {
            if owed {
                assert!(sent.op.ends_with("step"), "{sent:?}");
            }
            owed = false;
            let lanes = sent.op == "prefill_batch" && lock(&b.left)[&sent.ids[0]].0 > 1024;
            for id in ready.iter().filter(|id| lanes && !sent.decoders.contains(id)) {
                assert!(sched & 1 != 0 && !b.s.batch.active[id].stepped, "{id} {sent:?}");
                let count = missed.entry(*id).or_insert(0);
                *count += 1;
                assert_eq!(*count, 1, "{id} {sent:?}");
                owed = true;
            }
        });
        // Between two passes of short prompts there is a launch of a longer one.
        let shorts = b.notes("short_pass").len();
        let launches = b.sent().iter().filter(|c| c.op.starts_with("prefill") && lock(&b.left)[&c.ids[0]].0 > 1024).count();
        proptest::prop_assert!(shorts <= launches && (sched & 2 != 0 || shorts == 0));
        proptest::prop_assert!(b.s.batch.active.values().all(|entry| entry.ready));
        proptest::prop_assert_eq!(b.s.batch.active.len(), arrivals.len());
    }
}
