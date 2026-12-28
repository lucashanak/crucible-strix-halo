// Changed in 2026 by the two-GPU split fork, not by the Crucible authors. See docs/SPLIT.md.
//! Round planning, prefill/decode step dispatch, prefill batching, and Nano tail burst coordination.
use super::{
    id_value, ids_value, protocol, Batch, LiveRequest, AR_DECODERS, CAP_HOLD_SECONDS, LANE_BATCH_LAUNCHES,
    NANO_BURST_SECONDS, NANO_BURST_STEPS, NANO_CONTENDED_ROWS, NANO_FULL_ROWS, NANO_TAIL_TOKENS, SMALL_ROW_CHUNK,
};
use crate::sched::backend::{dumps_line, error_event, Shared, OUTPUT_TIMED_OUT};
use crate::sched::error::SchedResult;
use crate::sched::job::SchedJob;
use crate::sched::lines;
use crate::sched::prefill_adapt;
use crate::sched::scheduler::{
    choose_with, encoder_rows, interleave_passes, is_overdue, packed_mode, Action, ChooseOptions, PendingPrefill,
    BURST_SHORT_ROWS, DECODE_MAX_SECONDS, ENCODER_SLICE_BAND,
};
use crate::sched::sync::lock;
use crucible_chat::{Dict, Value};
use std::collections::VecDeque;
use std::sync::Arc;

/// The prompts of a packed pass start at a multiple of this many rows (PromptPack in the engine).
const PACK_PANEL_ROWS: i64 = 128;
/// A packed pass (or gathered lane batch) of several prompts runs a third of the decode passes. Each one stops both
/// devices, and every prompt of the pass waits for it.
const PACK_EVERY_FACTOR: i64 = 3;
/// The most layers between two decode passes that the engine accepts.
const EVERY_MAX: i64 = 47;
/// An idle engine waits this long after a packable prompt for the next one, and never longer than PACK_GATHER_SECONDS
/// after the first. A prompt that comes alone starts this much later: about 1 % of its own pass.
const PACK_QUIET_SECONDS: f64 = 0.008;
const PACK_GATHER_SECONDS: f64 = 0.03;

/// Row limits of an engine that reads several prompts in one pass: without decoders, beside decoders, and per prompt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillPack {
    pub rows: i64,
    pub contended: i64,
    pub prompt: i64,
    /// The engine also packs the rest of a prompt behind a cached prefix.
    pub warm: bool,
}

impl PrefillPack {
    /// The optional fields of `ready`. None without all three, or with limits that no prompt can meet.
    pub fn from_ready(ready: &Value) -> Option<Self> {
        let field = |key: &str| match ready.get(key) {
            Some(Value::Int(n)) if (1..=32768).contains(n) => Some(*n),
            _ => None,
        };
        let pack = Self {
            rows: field("prefill_pack_rows")?,
            contended: field("prefill_pack_contended")?,
            prompt: field("prefill_pack_prompt")?,
            warm: matches!(ready.get("prefill_pack_warm"), Some(Value::Bool(true))),
        };
        (BURST_SHORT_ROWS < pack.prompt && pack.prompt < pack.contended && pack.contended <= pack.rows).then_some(pack)
    }
}

impl Batch {
    fn check_output_room_parts(
        shared: &Shared,
        job: &Arc<SchedJob>,
        paused_since: &mut Option<f64>,
        room: usize,
        output_timeout: f64,
        now: f64,
    ) -> SchedResult<bool> {
        let events = &job.events;
        if events.qsize() + room <= events.maxsize() {
            *paused_since = None;
            return Ok(true);
        }
        if paused_since.is_none() {
            *paused_since = Some(now);
        } else if paused_since.is_some_and(|since| now - since >= output_timeout) {
            // At least one slot stays free while paused, so the terminal error needs no network wait.
            if !shared.try_deliver(job, error_event(OUTPUT_TIMED_OUT)) {
                return protocol("The batch output queue exceeded its reserved capacity.");
            }
            job.cancel_job();
        }
        Ok(false)
    }

    /// Enforce output_timeout across active (including held) and LIFO-paused consumers.
    /// Timed-out paused jobs are evicted immediately; timed-out active jobs are cancelled so the
    /// caller closes and removes them in the same `work_once` pass.
    pub fn expire_output_timeouts(&mut self) -> SchedResult<bool> {
        let now = self.mono();
        let pass_budget = self.pass_event_budget();
        let timeout = self.output_timeout;
        let mut expired = false;
        for entry in self.active.values_mut() {
            if entry.job.is_cancelled() {
                continue;
            }
            let room = if Self::speculative(entry) { pass_budget } else { 3 };
            let _ = Self::check_output_room_parts(&self.shared, &entry.job, &mut entry.paused_since, room, timeout, now)?;
            if entry.job.is_cancelled() {
                expired = true;
            }
        }
        let mut kept = VecDeque::with_capacity(self.paused.len());
        let mut forgot = Vec::new();
        while let Some(mut pj) = self.paused.pop_front() {
            if pj.job.is_cancelled() {
                kept.push_back(pj);
                continue;
            }
            let room = if Self::job_speculative(&pj.job) { pass_budget } else { 3 };
            let _ = Self::check_output_room_parts(&self.shared, &pj.job, &mut pj.paused_since, room, timeout, now)?;
            if pj.job.is_cancelled() {
                forgot.push(pj.job);
                expired = true;
            } else {
                kept.push_back(pj);
            }
        }
        self.paused = kept;
        if !forgot.is_empty() {
            self.kv_pool_blocked = false;
            for job in forgot {
                self.forget_job(&job);
            }
        }
        Ok(expired)
    }

    /// server/batch_backend.py: _ready. The ready decoders with output room; a paused client that stays full for
    /// output_timeout gets the terminal error and its job is cancelled.
    pub fn ready(&mut self) -> SchedResult<Vec<u64>> {
        let mut ready = Vec::with_capacity(self.active.len());
        let now = self.mono();
        let pass_budget = self.pass_event_budget();
        let timeout = self.output_timeout;
        for (&id, entry) in &mut self.active {
            if entry.job.is_cancelled() {
                continue;
            }
            // Room for one step's tokens plus done; a speculative step can publish up to pass_event_budget().
            let room = if Self::speculative(entry) { pass_budget } else { 3 };
            let has_room =
                Self::check_output_room_parts(&self.shared, &entry.job, &mut entry.paused_since, room, timeout, now)?;
            if has_room && entry.ready && entry.held.is_none() {
                ready.push(id);
            }
        }
        Ok(ready)
    }

    /// server/batch_backend.py: _pending_prefills
    pub fn pending_prefills(&self) -> Vec<PendingPrefill> {
        self.active
            .iter()
            .filter(|(_, entry)| {
                !entry.ready
                    && !entry.job.is_cancelled()
                    && entry.job.events.qsize() + 2 <= entry.job.events.maxsize()
            })
            .map(|(id, entry)| {
                let rem = entry.effective_prompt_len() - entry.prefilled + self.encoder_rows_of(entry);
                let init = entry.initial_prefill_rows.map_or(rem, |v| v.max(rem));
                PendingPrefill {
                    initial_remaining: init,
                    credit_s: entry.prefill_credit_s,
                    last_progress_at: entry.last_prefill_at,
                    progress_credit_s: entry.credit_since_prefill_s,
                    continuation: entry.job.after.is_some() || entry.already_emitted > 0,
                    ..PendingPrefill::new(*id, rem, entry.admitted_at)
                }
            })
            .collect()
    }

    /// server/batch_backend.py: _encoder_rows
    fn encoder_rows_of(&self, entry: &LiveRequest) -> i64 {
        if entry.vision_slices == 0 {
            return 0;
        }
        encoder_rows(entry.vision_slices, self.encoder_slice_seconds, self.prefill_rate)
    }

    /// server/batch_backend.py: _prefill. One prompt chunk (or one encoder slice), with the decoders that can decode
    /// inside it.
    pub fn prefill(&mut self, id: u64) -> SchedResult<()> {
        // A terminal reply releases its job immediately. Only these scalars feed the rate estimate.
        let (total, prefilled, head, vision_slices) = {
            let entry = self.entry(id)?;
            (entry.effective_prompt_len(), entry.prefilled, entry.restored, entry.vision_slices)
        };
        let mut rows = 0;
        if let Some(grid) = self.prefill_rows {
            // Rows 0 is the engine's small-row path, which uses kMaxRows chunks.
            let chunk = if grid == 0 { SMALL_ROW_CHUNK } else { grid };
            rows = chunk.min(total - prefilled).max(0);
        }
        let mut payload = crate::dict! {"op" => "prefill", "request_id" => id_value(id)};
        let decoders = self.interleave_decoders(id, rows)?;
        if !decoders.is_empty() {
            payload.insert("request_ids".into(), ids_value(&decoders));
            payload.insert("every".into(), Value::Int(self.interleave_every(prefilled)));
            // Only an interleaved chunk can shrink: without decoders the engine keeps its own grid.
            if let Some(cap) = self.adapted_chunk(prefilled) {
                payload.insert("rows".into(), Value::Int(cap));
                rows = rows.min(cap);
            }
        }
        self.prefill_cursor = None;
        self.prefill_copied = 0;
        // Decoders that this chunk holds back (not the ones that decode inside it): they wait for the whole chunk.
        let waiting: Vec<Arc<SchedJob>> = self
            .active
            .iter()
            .filter(|(other_id, other)| {
                **other_id != id && other.ready && !decoders.contains(other_id) && !other.job.is_cancelled()
            })
            .map(|(_, other)| other.job.clone())
            .collect();
        let (start, end) = self.command(payload, self.prefill_rows.map(|_| rows))?;
        let elapsed = end - start;
        for job in &waiting {
            job.with_turn(|turn| {
                let before = match turn.get("stall_s") {
                    Some(Value::Float(f)) => *f,
                    Some(Value::Int(i)) => *i as f64,
                    _ => 0.0,
                };
                turn.insert("stall_s".into(), Value::Float(before + elapsed));
            });
        }
        let measured = self.prefill_cursor.is_some();
        let alive = self.active.contains_key(&id);
        if let Some(cursor) = self.prefill_cursor {
            rows = cursor - prefilled - self.prefill_copied;
        } else if self.prefill_copied != 0 {
            rows = 0; // the copy already moved the progress (_copied_rows)
        } else if vision_slices != 0 {
            // A command without a cursor ran one encoder slice and no prompt row.
            if let Some(entry) = self.active.get_mut(&id) {
                entry.vision_slices -= 1;
            }
            rows = 0;
            // One slice, about 76 ms. A command with decoders attached or a failed slice is no slice time (review-vs).
            if elapsed > 0.0 && decoders.is_empty() && alive {
                let sample = elapsed.clamp(ENCODER_SLICE_BAND.0, ENCODER_SLICE_BAND.1);
                self.encoder_slice_seconds = 0.7 * self.encoder_slice_seconds + 0.3 * sample;
            }
        }
        if let Some(entry) = self.active.get_mut(&id) {
            entry.set_prefilled(entry.prefilled + rows);
            entry.restored = false;
            let (job, done, eff_total) = (entry.job.clone(), entry.prefilled, entry.effective_prompt_len());
            // Without an engine cursor, rows are scheduled prompt rows: a restored tail's head chunk runs fewer.
            let first_id = job.after.as_ref().map(|first| first.turn_get("request_id").unwrap_or(Value::Null));
            let chunk_rows = (measured || self.prefill_copied != 0 || vision_slices != 0).then_some(rows);
            let line =
                lines::prefill_line_with_rows(&lock(&job.turn), done, eff_total, end, first_id.as_ref(), chunk_rows);
            self.emit(&line);
        }
        // The rate feeds aging deadlines for bulk chunks. A small head chunk, or a head chunk of unknown size,
        // would skew it (an 8-row head counted as 4096 rows reads as 40K tok/s).
        let small = rows <= SMALL_ROW_CHUNK && self.prefill_rows.is_some_and(|r| r != 0);
        if alive && rows > 0 && elapsed > 0.0 && !small && (measured || !head) {
            self.prefill_rate = 0.7 * self.prefill_rate + 0.3 * (rows as f64 / elapsed).max(1.0);
        }
        Ok(())
    }

    // Measure decoder wait from the end of the round. If the round itself takes longer than
    // decode_max, timing from its start would make every next choice another decode.
    pub(super) fn finish_decode_round(&mut self, ids: impl IntoIterator<Item = u64>) {
        self.last_step = self.mono();
        for id in ids {
            if let Some(entry) = self.active.get_mut(&id) {
                entry.last_step = Some(self.last_step);
                entry.stepped = true;
                entry.sat_out = false;
            }
        }
    }

    /// server/batch_backend.py: _step_clock. The last step of the ready decoder that waited longest: decode_max
    /// counts from there (train 13 audit L2).
    pub fn step_clock(&self, ready: &[u64]) -> f64 {
        let clocks: Vec<f64> = ready.iter().filter_map(|id| self.active.get(id).and_then(|e| e.last_step)).collect();
        if clocks.is_empty() {
            return self.last_step;
        }
        clocks.into_iter().fold(f64::INFINITY, f64::min)
    }

    /// The adaptive floor in rows, 0 when the setting is off or the family is not NemoChonk.
    pub fn adapt_floor(&self) -> i64 {
        if self.prefill_adapt == 0 || !self.shared.config().policy().validates_nano_ready_layout {
            return 0;
        }
        self.prefill_adapt
    }

    fn interleave_every(&self, pos: i64) -> i64 {
        match self.adapt_floor() {
            0 => self.prefill_interleave,
            _ => prefill_adapt::interleave_every(self.prefill_interleave, pos),
        }
    }

    /// The smaller chunk for an interleaved prefill at prefix length `pos`, if the setting asks for one.
    fn adapted_chunk(&self, pos: i64) -> Option<i64> {
        let floor = self.adapt_floor();
        let grid = self.prefill_rows?;
        // Never below --interleave-min-rows: that would take the decoders out of the chunk.
        let least = (self.interleave_min_rows + 127) / 128 * 128;
        let rows = prefill_adapt::chunk_rows(grid, pos, floor).max(least).min(grid);
        (floor != 0 && rows < grid).then_some(rows)
    }

    /// server/batch_backend.py: _interleave_decoders. Ready decoders that can decode inside this chunk, each with
    /// output room for every pass of it.
    pub fn interleave_decoders(&mut self, id: u64, rows: i64) -> SchedResult<Vec<u64>> {
        self.interleave_launches(id, rows, 1)
    }

    /// The same for a command that can run `launches` interleaved launches.
    fn interleave_launches(&mut self, id: u64, rows: i64, launches: usize) -> SchedResult<Vec<u64>> {
        if self.prefill_interleave == 0 || rows <= SMALL_ROW_CHUNK || rows < self.interleave_min_rows {
            return Ok(vec![]);
        }
        // Multi-pass layer-boundary interleave needs queue room for every pass of this chunk.
        // Only the legacy 512-row exact/fallback Nano grid runs a single pre-chunk verify pass.
        let nano_single_pass = self.shared.config().policy().single_pass_interleave(self.prefill_rows);
        let per_pass = self.pass_event_budget();
        let every = self.interleave_every(self.active.get(&id).map_or(0, |entry| entry.prefilled));
        let need = if nano_single_pass {
            per_pass
        } else {
            per_pass * interleave_passes(every, self.model_layers) * launches
        };
        let ready = self.ready()?;
        let decoders: Vec<u64> = ready
            .into_iter()
            .filter(|r| *r != id)
            .filter(|r| {
                let events = &self.active[r].job.events;
                events.qsize() + need <= events.maxsize()
            })
            .take(SMALL_ROW_CHUNK as usize)
            .collect();
        Ok(decoders)
    }

    /// The prompt rows of a cold stock request, which can share a prefill command with others.
    fn cold_batch_rows(&self, entry: &LiveRequest) -> Option<i64> {
        self.batch_rows(entry).filter(|_| entry.prefilled == 0 && !entry.restored)
    }

    /// The prompt rows that are left of a stock request, cold or behind a cached prefix.
    fn batch_rows(&self, entry: &LiveRequest) -> Option<i64> {
        if entry.ready
            || entry.job.is_cancelled()
            || entry.vision_slices != 0
            || entry.already_emitted > 0
            || entry.prefix_cut != 0
            || entry.job.after.is_some()
            // BatchSession runs routed prompts and non-stock addons in individual passes.
            || entry.job.thinking_routes().is_some()
            || entry.job.loop_passes() != 0
            || entry.job.payload.fields.get(crate::ablation::ENGINE_FIELD).is_some_and(Value::truthy)
            || entry.job.payload.fields.get("lora_ids").is_some_and(Value::truthy)
            || entry.job.payload.fields.get("steer_ids").is_some_and(Value::truthy)
            || entry.job.payload.fields.get("images").is_some_and(Value::truthy)
        {
            return None;
        }
        Some(entry.effective_prompt_len() - entry.prefilled)
    }

    fn prefill_batch_eligible(&self, entry: &LiveRequest) -> Option<i64> {
        self.cold_batch_rows(entry).filter(|rem| *rem > SMALL_ROW_CHUNK && *rem <= BURST_SHORT_ROWS)
    }

    /// The rows that a prompt takes in a packed pass, which starts every prompt at a panel.
    fn pack_eligible(&self, entry: &LiveRequest) -> Option<i64> {
        let pack = self.prefill_pack?;
        let left = if pack.warm { self.batch_rows(entry) } else { self.cold_batch_rows(entry) };
        let rows = left.filter(|rem| *rem > BURST_SHORT_ROWS && *rem <= pack.prompt)?;
        Some((rows + PACK_PANEL_ROWS - 1) / PACK_PANEL_ROWS * PACK_PANEL_ROWS)
    }

    /// False for a prompt with a checkpoint inside the rows that are left. The engine reads such a prompt alone, also in
    /// a command with others (`PackCut`), and the others would only wait for it.
    pub(in crate::sched) fn shares_pass(&self, entry: &LiveRequest) -> bool {
        let fields = &entry.job.payload.fields;
        let inside = |key| {
            lines::int_of(fields.get(key)).is_some_and(|cut| entry.prefilled < cut && cut < entry.effective_prompt_len())
        };
        !inside("cache_prefix_tokens")
            && !inside("shared_prefix_tokens")
            && !fields.get("cache_breakpoints").is_some_and(Value::truthy)
    }

    /// A new stream that has only its first token and got it a moment ago. Not fresh: a stream after a decode step, a
    /// resumed one, the continuation of a think cap, and a follow-up turn, which read only the rest of its prompt.
    /// Their clients are in the middle of a reply or of an agent loop.
    fn fresh(&self, id: u64) -> bool {
        let entry = &self.active[&id];
        !entry.stepped
            && entry.already_emitted == 0
            && entry.job.after.is_none()
            && entry.initial_prefill_rows.is_none_or(|rows| rows >= entry.effective_prompt_len())
            && entry.last_step.is_none_or(|at| self.mono() - at < DECODE_MAX_SECONDS)
    }

    /// Packed pass: `target` and other cold prompts longer than a short one, with the decoders that run between the
    /// layers. Beside decoders one prompt is enough: it takes one launch instead of a contended chunk and its rest.
    /// Fresh decoders sit out one full pass: the rest of a burst gets its first tokens sooner, and then all decode
    /// together. `step_clock` counts that wait, so a decode step follows and they are established from then on.
    /// None when an established decoder would have to wait for the whole launch.
    pub fn pack_candidates(
        &mut self,
        target: u64,
        pending: &[PendingPrefill],
    ) -> SchedResult<Option<(Vec<u64>, Vec<u64>)>> {
        let Some(pack) = self.prefill_pack else { return Ok(None) };
        let Some(mut rows) = self.active.get(&target).and_then(|e| self.pack_eligible(e)) else {
            return Ok(None);
        };
        let ready = self.ready()?;
        let mut peers = self.batch_peers(target, pending, Self::pack_eligible);
        let mut alone = ready.is_empty();
        if !alone && self.shares_pass(&self.active[&target]) && ready.iter().all(|id| self.fresh(*id)) {
            let share = |(rem, id): &(i64, u64)| rows + rem <= pack.rows && self.shares_pass(&self.active[id]);
            if peers.iter().any(share) {
                peers.retain(share);
                alone = true;
            }
        }
        let ready = ready.len();
        let budget = if alone { pack.rows } else { pack.contended };
        let mut ids = vec![target];
        for (rem, id) in peers {
            if rows + rem <= budget {
                ids.push(id);
                rows += rem;
            }
        }
        if alone {
            return Ok((ids.len() >= 2).then_some((ids, vec![])));
        }
        let decoders = self.interleave_decoders(target, rows)?;
        Ok((decoders.len() == ready).then_some((ids, decoders)))
    }

    /// The rows of a prompt that takes a prompt lane of its own: longer than a packed short prompt, one chunk at most.
    fn lane_batch_eligible(&self, entry: &LiveRequest) -> Option<i64> {
        // Each breakpoint ends a launch, and a command keeps output room for LANE_BATCH_LAUNCHES of them.
        if entry.job.payload.fields.get("cache_breakpoints").is_some_and(Value::truthy) {
            return None;
        }
        let grid = self.prefill_rows?;
        self.cold_batch_rows(entry).filter(|rem| *rem > BURST_SHORT_ROWS && *rem <= grid)
    }

    /// Lane batch: `target` and other cold prompts of 1,025 rows to one chunk, at most one for each lane of the engine,
    /// with the decoders that run between the layers. With `prefill_lane_gather`, decoders that are all fresh sit out one
    /// launch, as in `pack_candidates`. None when fewer than two prompts fit, or when an established decoder would have
    /// to wait for the whole launch.
    pub fn lane_batch_candidates(
        &mut self,
        target: u64,
        pending: &[PendingPrefill],
    ) -> SchedResult<Option<(Vec<u64>, Vec<u64>)>> {
        if !self.prefill_batch_op || self.prefill_lane_batch < 2 {
            return Ok(None);
        }
        let Some(target_rows) = self.active.get(&target).and_then(|e| self.lane_batch_eligible(e)) else {
            return Ok(None);
        };
        let others = self.batch_peers(target, pending, Self::lane_batch_eligible);
        if others.is_empty() {
            return Ok(None);
        }
        let mut ids = vec![target];
        let mut rows = target_rows;
        for (rem, id) in others.into_iter().take(self.prefill_lane_batch - 1) {
            ids.push(id);
            rows += rem;
        }
        let ready = self.ready()?;
        if self.prefill_lane_gather && !ready.is_empty() && ready.iter().all(|id| self.fresh(*id)) {
            return Ok(Some((ids, vec![])));
        }
        let ready = ready.len();
        let decoders = if ready == 0 { vec![] } else { self.interleave_launches(target, rows, LANE_BATCH_LAUNCHES)? };
        Ok((decoders.len() == ready).then_some((ids, decoders)))
    }

    /// The other pending cold prompts that `eligible` takes, with their rows: the shortest first, then the oldest.
    fn batch_peers(
        &self,
        target: u64,
        pending: &[PendingPrefill],
        eligible: fn(&Self, &LiveRequest) -> Option<i64>,
    ) -> Vec<(i64, u64)> {
        let mut others: Vec<(i64, f64, u64)> = pending
            .iter()
            .filter(|item| item.request_id != target && !item.continuation)
            .filter_map(|item| {
                let rem = self.active.get(&item.request_id).and_then(|e| eligible(self, e))?;
                Some((rem, item.admitted_at, item.request_id))
            })
            .collect();
        others.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
        others.into_iter().map(|(rem, _, id)| (rem, id)).collect()
    }

    fn prefill_batch_budget(&self) -> Option<i64> {
        if !self.prefill_batch_op {
            return None;
        }
        let grid = self.prefill_rows.filter(|g| *g >= 64)?;
        Some(self.prefill_batch_rows.filter(|r| *r >= grid).unwrap_or_else(|| grid.min(4096)))
    }

    /// Packs short cold pending prefills starting with `target` into one engine prefill_batch command when at least
    /// two fit inside the engine's prefill launch row budget and no decode interleave is due.
    pub fn prefill_batch_candidates(&mut self, target: u64, pending: &[PendingPrefill]) -> SchedResult<Vec<u64>> {
        let Some(mut row_budget) = self.prefill_batch_budget() else { return Ok(vec![]) };
        let Some(target_rows) = self.active.get(&target).and_then(|e| self.prefill_batch_eligible(e)) else {
            return Ok(vec![]);
        };
        // A multi-slot prefill cannot run decode passes. Bound the whole command, even when a peer
        // has room for one step but not for all the passes of an interleaved chunk.
        if self.prefill_interleave != 0 && !self.ready()?.is_empty() {
            row_budget = row_budget.min(self.interleave_min_rows - 1);
        }
        if target_rows >= row_budget {
            return Ok(vec![]);
        }
        let slot_cap = (self.streams.max(1) as usize).min(32);
        let mut ids = vec![target];
        let mut total = target_rows;
        for (rem, id) in self.batch_peers(target, pending, Self::prefill_batch_eligible) {
            if ids.len() >= slot_cap {
                break;
            }
            if total + rem <= row_budget {
                ids.push(id);
                total += rem;
            }
        }
        if ids.len() < 2 { Ok(vec![]) } else { Ok(ids) }
    }

    /// Runs one multi-slot prefill batch command over `ids`: single-chunk cold short prompts, or a packed pass or lane batch
    /// of longer ones, whose `decoders` decode between the layers.
    pub fn prefill_batch(&mut self, ids: &[u64], decoders: &[u64]) -> SchedResult<()> {
        let mut planned: Vec<(u64, i64)> = Vec::with_capacity(ids.len());
        let mut total_rows = 0i64;
        for &id in ids {
            let entry = self.entry(id)?;
            let rows = (entry.effective_prompt_len() - entry.prefilled).max(0);
            planned.push((id, rows));
            total_rows += rows;
        }
        let waiting: Vec<Arc<SchedJob>> = self
            .active
            .iter()
            .filter(|(other_id, other)| {
                !ids.contains(other_id) && !decoders.contains(other_id) && other.ready && !other.job.is_cancelled()
            })
            .map(|(_, other)| other.job.clone())
            .collect();
        let mut payload = crate::dict! {"op" => "prefill_batch", "request_ids" => ids_value(ids)};
        if !decoders.is_empty() {
            // Fewer passes than interleave_launches kept output room for.
            let every = if (self.prefill_pack.is_some() || self.prefill_lane_gather) && ids.len() >= 2 {
                (self.prefill_interleave * PACK_EVERY_FACTOR).min(EVERY_MAX)
            } else {
                self.prefill_interleave
            };
            payload.insert("decoders".into(), ids_value(decoders));
            payload.insert("every".into(), Value::Int(every));
        }
        let (start, end) = self.command(payload, Some(total_rows))?;
        let elapsed = end - start;
        for job in &waiting {
            job.with_turn(|turn| {
                let before = match turn.get("stall_s") {
                    Some(Value::Float(f)) => *f,
                    Some(Value::Int(i)) => *i as f64,
                    _ => 0.0,
                };
                turn.insert("stall_s".into(), Value::Float(before + elapsed));
            });
        }
        for (id, rows) in planned {
            if let Some(entry) = self.active.get_mut(&id) {
                entry.set_prefilled(entry.prefilled + rows);
                entry.restored = false;
                let (job, done, eff_total) = (entry.job.clone(), entry.prefilled, entry.effective_prompt_len());
                let first_id = job.after.as_ref().map(|first| first.turn_get("request_id").unwrap_or(Value::Null));
                let line =
                    lines::prefill_line_with_rows(&lock(&job.turn), done, eff_total, end, first_id.as_ref(), Some(rows));
                self.emit(&line);
            }
        }
        if total_rows > 0 && elapsed > 0.0 {
            self.prefill_rate = 0.7 * self.prefill_rate + 0.3 * (total_rows as f64 / elapsed).max(1.0);
        }
        Ok(())
    }

    // Let a short solo Nano decoder finish in a bounded burst so waiting long prompts can resume
    // uncontended 4096-row chunks, while rechecking cancellation, pauses, output room and new arrivals.
    fn nano_tail(&self, ready: &[u64], pending: &[PendingPrefill]) -> bool {
        let [id] = ready else { return false };
        if pending.is_empty()
            || self.prefill_interleave == 0
            || !matches!(self.prefill_rows, Some(NANO_CONTENDED_ROWS | 2048))
            || self.interleave_min_rows > self.prefill_rows.unwrap_or(0)
            || !self.shared.config().policy().supports_short_decoder_tail_burst
            // A decoder with a full output queue still keeps the engine on the contended grid.
            || self.active.iter().any(|(peer, entry)| peer != id && entry.ready && !entry.job.is_cancelled())
            || pending.iter().any(|p| p.continuation || p.remaining <= NANO_FULL_ROWS)
        {
            return false;
        }
        let entry = &self.active[id];
        (1..=NANO_TAIL_TOKENS).contains(&(entry.effective_max_tokens() - entry.count))
    }

    fn take_nano_step(&mut self, now: f64) -> bool {
        let (deadline, left) = self.nano_burst.get_or_insert((now + NANO_BURST_SECONDS, NANO_BURST_STEPS));
        if now >= *deadline || *left == 0 {
            return false;
        }
        *left -= 1;
        true
    }

    /// server/batch_backend.py: _schedule. One command: a prefill chunk or a decode step.
    pub fn schedule(&mut self) -> SchedResult<bool> {
        let mut ready = self.ready()?;
        let pending = self.pending_prefills();
        let burst_fresh = !ready.is_empty() && ready.iter().all(|id| !self.active[id].stepped);
        let burst_short_rows = self.prefill_rows.filter(|g| *g >= 64).map_or(0, |g| g.min(BURST_SHORT_ROWS));
        let short_pass_rows = if self.overdue_launch { self.prefill_short_pass } else { 0 };
        // It ends with the prompt: first token, cancel, pause or a client that does not read.
        self.short_pass = self.short_pass.filter(|id| pending.iter().any(|item| item.request_id == *id));
        let passing = self.short_pass;
        let options = ChooseOptions { burst_fresh, burst_short_rows, short_pass_rows, passing, ..Default::default() };
        let now = self.mono();
        let nano_tail = self.nano_tail(&ready, &pending);
        // A slow step can exceed the normal decode deadline. The interleaved chunk already gives
        // this decoder a pass, so do not let that deadline postpone the chunk past the burst limit.
        // Slow clients can read in turns, so each round leaves out a decoder that comes back with an old clock. After a
        // round that a prompt waited for, the end of that round counts for all decoders: the prompt gets one chunk.
        let last_step = match (nano_tail, self.prompt_waited) {
            (true, _) => now,
            (_, true) => self.last_step,
            _ => self.step_clock(&ready),
        };
        // A stream that sat out a lane batch decodes before any other prompt runs, however short the launch was.
        let action = if ready.iter().any(|id| self.active[id].sat_out) {
            Some(Action::Step(ready.clone()))
        } else {
            choose_with(now, &ready, &pending, last_step, self.prefill_rate, options)
        };
        let Some(mut action) = action else { return Ok(false) };
        if let Action::Prefill(target) | Action::ShortPass { id: target, .. } = action {
            if self.entry(target)?.job.after.is_none() && self.awaiting_continuation() {
                // A held chunk leaves the device to the ready decoders; the capped job does not step.
                ready.retain(|id| !self.holding(&self.active[id]));
                if ready.is_empty() {
                    return Ok(false);
                }
                action = Action::Step(std::mem::take(&mut ready));
            } else if nano_tail && self.take_nano_step(now) {
                action = Action::Step(std::mem::take(&mut ready));
            }
        }
        match action {
            Action::Prefill(target) => {
                self.nano_burst = None;
                self.prompt_waited = false;
                self.overdue_launch = self.prefill_short_pass > 0
                    && self.entry(target)?.vision_slices == 0 // else the command runs one encoder slice and no launch
                    && pending.iter().any(|item| {
                        item.request_id == target
                            && !item.continuation
                            && item.remaining > self.prefill_short_pass
                            && is_overdue(item, now, self.prefill_rate, &options)
                    });
                let batch = self.prefill_batch_candidates(target, &pending)?;
                if batch.len() >= 2 {
                    self.prefill_batch(&batch, &[])?;
                } else if let Some((ids, decoders)) = self.pack_candidates(target, &pending)? {
                    self.prefill_batch(&ids, &decoders)?;
                } else if let Some((ids, decoders)) = self.lane_batch_candidates(target, &pending)? {
                    if self.prefill_lane_gather {
                        self.note_lane_batch(&ids, &decoders, &ready);
                    }
                    self.prefill_batch(&ids, &decoders)?;
                } else {
                    self.prefill(target)?;
                }
            }
            Action::ShortPass { id, behind } => {
                self.nano_burst = None;
                self.overdue_launch = false;
                self.prompt_waited = false;
                if self.short_pass != Some(id) {
                    self.short_pass = Some(id);
                    let rows = |id| pending.iter().find(|item| item.request_id == id).map_or(0, |item| item.remaining);
                    self.emit_sched(crate::dict! {
                        "op" => "short_pass",
                        "request_id" => self.log_id(id),
                        "rows" => Value::Int(rows(id)),
                        "behind" => self.log_id(behind),
                        "behind_rows" => Value::Int(rows(behind)),
                    });
                }
                self.prefill(id)?;
            }
            Action::Step(target) => {
                let decoders =
                    self.active.values().filter(|e| e.ready && e.held.is_none() && !e.job.is_cancelled()).count();
                self.packed = packed_mode(self.packed, decoders, self.pack_enter);
                if self.packed {
                    let op = self.packed_op.clone();
                    self.command(crate::dict! {"op" => op, "request_ids" => ids_value(&target)}, None)?;
                } else {
                    // Plain decoders share one packed pass; each speculative decoder runs its own solo step.
                    let plain: Vec<u64> =
                        target.iter().copied().filter(|id| !Self::speculative(&self.active[id])).collect();
                    if !plain.is_empty() {
                        self.command(crate::dict! {"op" => "step", "request_ids" => ids_value(&plain)}, None)?;
                    }
                    for &id in &target {
                        if self.active.get(&id).is_some_and(Self::speculative) {
                            self.command(crate::dict! {"op" => "spec_step", "request_id" => id_value(id)}, None)?;
                        }
                    }
                }
                self.finish_decode_round(target);
                self.prompt_waited = !pending.is_empty();
            }
        }
        self.sync_count();
        Ok(true)
    }

    /// The request ID of the other log lines.
    fn log_id(&self, id: u64) -> Value {
        self.active.get(&id).and_then(|entry| entry.job.turn_get("request_id")).unwrap_or(Value::Null)
    }

    /// A line for each command that only `sched=N` of the split sends.
    fn emit_sched(&self, fields: Dict) {
        if let Some(body) = dumps_line(&Value::Dict(fields), false) {
            self.emit(&format!("crucible_sched {}", body.trim_end()));
        }
    }

    /// Logs a lane batch with `prefill_lane_gather`, and marks the streams of `ready` that it leaves out.
    fn note_lane_batch(&mut self, ids: &[u64], decoders: &[u64], ready: &[u64]) {
        let mut sat_out = 0;
        for id in ready.iter().filter(|id| !decoders.contains(id)) {
            if let Some(entry) = self.active.get_mut(id) {
                entry.sat_out = true;
                sat_out += 1;
            }
        }
        self.emit_sched(crate::dict! {
            "op" => "lane_batch",
            "request_ids" => Value::List(ids.iter().map(|id| self.log_id(*id)).collect()),
            "decoders" => Value::Int(decoders.len() as i64),
            "sat_out" => Value::Int(sat_out),
        });
    }

    /// server/batch_backend.py: _awaiting_continuation
    pub fn awaiting_continuation(&self) -> bool {
        self.active.values().any(|e| self.holding(e))
    }

    /// server/batch_backend.py: _holding
    pub fn holding(&self, entry: &LiveRequest) -> bool {
        entry.capped_at.is_some_and(|c| self.mono() - c < CAP_HOLD_SECONDS) && entry.job.think_cap_value().is_some()
    }

    // Starting one cold prefill just before its peers arrive makes the rest wait
    // for that command. Once a decoder is ready, the interleave budget also limits
    // each subsequent batch. Bound the entire gather from the first admission.
    pub(in crate::sched) fn cold_burst_wait(&self) -> Option<f64> {
        const PROBE_SECONDS: f64 = 0.001;
        const BURST_SECONDS: f64 = 0.008;
        if self.free_contexts.is_empty()
            || !self.waiting.is_empty()
            || !self.kept.is_empty()
            || self.shared.closed.is_set()
        {
            return None;
        }
        if let Some(wait) = self.pack_burst_wait() {
            return Some(wait);
        }
        if let Some(wait) = self.lane_burst_wait() {
            return Some(wait);
        }
        if self.streams <= AR_DECODERS {
            return None;
        }
        let first = self.active.first()?.1.admitted_at;
        let mut room = self.prefill_batch_budget()?;
        for entry in self.active.values() {
            room -= self.prefill_batch_eligible(entry)?;
        }
        if room <= SMALL_ROW_CHUNK {
            return None;
        }
        let limit = if self.active.len() == 1 { PROBE_SECONDS } else { BURST_SECONDS };
        let left = limit - (self.mono() - first);
        (left > 0.0).then_some(left)
    }

    /// The same for packable prompts: until no other came for a moment, or no other fits. None unless every active
    /// request is such a prompt, so nothing else waits for it.
    fn pack_burst_wait(&self) -> Option<f64> {
        let mut room = self.prefill_pack?.rows;
        for entry in self.active.values() {
            room -= self.pack_eligible(entry).filter(|_| self.shares_pass(entry))?;
        }
        if room <= BURST_SHORT_ROWS {
            return None;
        }
        self.gather_left()
    }

    /// The same for the prompts of a lane batch, until each lane has one.
    fn lane_burst_wait(&self) -> Option<f64> {
        let gather = self.prefill_lane_gather && self.prefill_batch_op && self.active.len() < self.prefill_lane_batch;
        if !gather || self.active.values().any(|entry| self.lane_batch_eligible(entry).is_none()) {
            return None;
        }
        self.gather_left()
    }

    /// The rest of the wait for more prompts of a burst: PACK_QUIET_SECONDS after the last, PACK_GATHER_SECONDS at most.
    fn gather_left(&self) -> Option<f64> {
        let first = self.active.first()?.1.admitted_at;
        let last = self.active.last()?.1.admitted_at;
        let left = (last + PACK_QUIET_SECONDS).min(first + PACK_GATHER_SECONDS) - self.mono();
        (left > 0.0).then_some(left)
    }
}
