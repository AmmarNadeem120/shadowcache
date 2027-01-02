//! Zero-dependency, safe Rust core for ShadowCache (Coordinated Counterfactual Caching).
//!
//! Designed for direct embedding into high-throughput Rust inference routers
//! (such as NVIDIA Dynamo's KvIndexer or Envoy/vLLM semantic gateways):
//! - Zero-copy fixed-size ring buffer (RollingWindow) with online recurring-key tracking
//! - Exact exhaustive (evaluate_full_ring) and O(W log B + kW) splinter-aware sampled
//!   (evaluate_sampled_ring) counterfactual LRU prefix-replay kernels
//! - Online damped (P, R) latency physics calibrator (DampedPhysicsCalibrator) with
//!   automatic short-context (P/R < 1) hit-rate preservation fallback
//! - Strict zero-resurrection 1-for-1 eviction (ShadowCachePolicy)
//! - Live downstream KV block event ingestion (KvBlockEvent::Store / Remove)

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};

/// Compact request event recorded in the sliding replay ring buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplayEvent {
    pub document_id: i32,
    pub key_id: i32,
    pub prefix_cost: f64,
    pub base_cost: f64,
}

/// Real-time KV-block event emitted by downstream inference routers (e.g. NVIDIA Dynamo NATS/ZMQ).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBlockEvent {
    Store { document_id: i32 },
    Remove { document_id: i32 },
}

/// Exact LRU shadow model of downstream vLLM Automatic Prefix Caching (or synced via KvBlockEvent).
#[derive(Debug, Clone)]
pub struct PrefixCacheLru {
    capacity: usize,
    items: Vec<i32>,
}

impl PrefixCacheLru {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            items: Vec::with_capacity(capacity),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn contains(&self, doc_id: i32) -> bool {
        self.items.contains(&doc_id)
    }

    /// Access doc_id; returns true on warm prefix hit, false on cold miss.
    pub fn access(&mut self, doc_id: i32) -> bool {
        if self.capacity == 0 {
            return false;
        }
        if let Some(pos) = self.items.iter().position(|&d| d == doc_id) {
            if pos != 0 {
                let val = self.items.remove(pos);
                self.items.insert(0, val);
            }
            return true;
        }
        if self.items.len() >= self.capacity {
            self.items.pop();
        }
        self.items.insert(0, doc_id);
        false
    }

    /// Apply a live downstream router KV event (for NVIDIA Dynamo / SGLang event-stream integration).
    pub fn apply_event(&mut self, event: KvBlockEvent) {
        match event {
            KvBlockEvent::Store { document_id } => {
                let _ = self.access(document_id);
            }
            KvBlockEvent::Remove { document_id } => {
                if let Some(pos) = self.items.iter().position(|&d| d == document_id) {
                    self.items.remove(pos);
                }
            }
        }
    }

    pub fn snapshot(&self) -> &[i32] {
        &self.items
    }
}

/// Borrowed zero-copy ring buffer slices `(docs, keys, p_costs, r_costs, start_idx, size)`.
pub type RingSlices<'a> = (&'a [i32], &'a [i32], &'a [f64], &'a [f64], usize, usize);

/// Fixed-size zero-copy ring buffer with strictly online recurring-key and per-document counts.
#[derive(Debug, Clone)]
pub struct RollingWindow {
    max_len: usize,
    docs: Vec<i32>,
    keys: Vec<i32>,
    p_costs: Vec<f64>,
    r_costs: Vec<f64>,
    write_idx: usize,
    size: usize,
    pub key_counts: HashMap<i32, usize>,
    pub key_to_doc: HashMap<i32, i32>,
    pub doc_recurring_counts: HashMap<i32, usize>,
}

impl RollingWindow {
    pub fn new(max_len: usize) -> Self {
        assert!(max_len > 0, "window size must be > 0");
        Self {
            max_len,
            docs: vec![0; max_len],
            keys: vec![0; max_len],
            p_costs: vec![0.0; max_len],
            r_costs: vec![0.0; max_len],
            write_idx: 0,
            size: 0,
            key_counts: HashMap::new(),
            key_to_doc: HashMap::new(),
            doc_recurring_counts: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    pub fn start_idx(&self) -> usize {
        if self.size == self.max_len {
            self.write_idx
        } else {
            0
        }
    }

    pub fn clear(&mut self) {
        self.write_idx = 0;
        self.size = 0;
        self.key_counts.clear();
        self.key_to_doc.clear();
        self.doc_recurring_counts.clear();
    }

    pub fn append(&mut self, ev: ReplayEvent) {
        if self.size == self.max_len {
            let old_key = self.keys[self.write_idx];
            let old_doc = self.docs[self.write_idx];
            let prev_old = self.key_counts.get(&old_key).copied().unwrap_or(0);
            if prev_old <= 1 {
                self.key_counts.remove(&old_key);
                self.key_to_doc.remove(&old_key);
            } else {
                self.key_counts.insert(old_key, prev_old - 1);
            }
            if prev_old >= 3 {
                if let Some(c) = self.doc_recurring_counts.get_mut(&old_doc) {
                    *c = c.saturating_sub(1);
                }
            } else if prev_old == 2 {
                if let Some(c) = self.doc_recurring_counts.get_mut(&old_doc) {
                    *c = c.saturating_sub(2);
                }
            }
            if self.doc_recurring_counts.get(&old_doc).copied().unwrap_or(0) == 0 {
                self.doc_recurring_counts.remove(&old_doc);
            }
        } else {
            self.size += 1;
        }

        self.docs[self.write_idx] = ev.document_id;
        self.keys[self.write_idx] = ev.key_id;
        self.p_costs[self.write_idx] = ev.prefix_cost;
        self.r_costs[self.write_idx] = ev.base_cost;

        let prev_new = self.key_counts.get(&ev.key_id).copied().unwrap_or(0);
        let new_cnt = prev_new + 1;
        self.key_counts.insert(ev.key_id, new_cnt);
        self.key_to_doc.insert(ev.key_id, ev.document_id);
        if new_cnt == 2 {
            *self.doc_recurring_counts.entry(ev.document_id).or_insert(0) += 2;
        } else if new_cnt > 2 {
            *self.doc_recurring_counts.entry(ev.document_id).or_insert(0) += 1;
        }

        self.write_idx = (self.write_idx + 1) % self.max_len;
    }

    pub fn ring_slices(&self) -> RingSlices<'_> {
        (
            &self.docs,
            &self.keys,
            &self.p_costs,
            &self.r_costs,
            self.start_idx(),
            self.size,
        )
    }

    pub fn mean_prefix_cost(&self) -> f64 {
        if self.size == 0 {
            return 0.0;
        }
        let sum: f64 = if self.size < self.max_len {
            self.p_costs[..self.size].iter().sum()
        } else {
            self.p_costs.iter().sum()
        };
        sum / (self.size as f64)
    }

    pub fn mean_base_cost(&self) -> f64 {
        if self.size == 0 {
            return 0.0;
        }
        let sum: f64 = if self.size < self.max_len {
            self.r_costs[..self.size].iter().sum()
        } else {
            self.r_costs.iter().sum()
        };
        sum / (self.size as f64)
    }
}

#[inline(always)]
fn lru_step(lru: &mut [i32], lru_len: &mut usize, prefix_cap: usize, doc: i32) -> bool {
    if prefix_cap == 0 {
        return false;
    }
    let len = *lru_len;
    for i in 0..len {
        if lru[i] == doc {
            for j in (1..=i).rev() {
                lru[j] = lru[j - 1];
            }
            lru[0] = doc;
            return true;
        }
    }
    if len < prefix_cap {
        for j in (1..=len).rev() {
            lru[j] = lru[j - 1];
        }
        lru[0] = doc;
        *lru_len = len + 1;
    } else {
        for j in (1..prefix_cap).rev() {
            lru[j] = lru[j - 1];
        }
        lru[0] = doc;
    }
    false
}

/// Direct-only counterfactual evaluation (V_indirect = 0).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_direct_ring(
    ring_docs: &[i32],
    ring_keys: &[i32],
    ring_p: &[f64],
    ring_r: &[f64],
    start_idx: usize,
    size: usize,
    cache_keys: &[i32],
    cand_key: i32,
    prefix_cap: usize,
) -> (f64, f64, Vec<f64>) {
    let buf_len = ring_docs.len();
    let k = cache_keys.len();
    let mut baseline_cost = 0.0;
    let mut direct_cand_gain = 0.0;
    let mut direct_evict_losses = vec![0.0; k];
    let mut lru = vec![0_i32; prefix_cap.max(1)];
    let mut lru_len = 0_usize;

    let mut idx = start_idx;
    for _ in 0..size {
        let wk = ring_keys[idx];
        let doc = ring_docs[idx];
        let p_val = ring_p[idx];
        let r_val = ring_r[idx];
        idx += 1;
        if idx == buf_len {
            idx = 0;
        }

        let mut s: isize = -1;
        if wk == cand_key {
            s = k as isize;
        } else {
            for (j, &ck) in cache_keys.iter().enumerate() {
                if ck == wk {
                    s = j as isize;
                    break;
                }
            }
        }

        if s >= 0 && (s as usize) < k {
            let in_lru = lru[..lru_len].contains(&doc);
            direct_evict_losses[s as usize] += if in_lru { r_val } else { p_val + r_val };
            continue;
        }

        let hit = lru_step(&mut lru, &mut lru_len, prefix_cap, doc);
        let step_cost = if hit { r_val } else { p_val + r_val };
        baseline_cost += step_cost;
        if s == k as isize {
            direct_cand_gain += step_cost;
        }
    }

    (baseline_cost, direct_cand_gain, direct_evict_losses)
}

/// Exact exhaustive counterfactual ring-buffer replay (V_direct + V_indirect).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_full_ring(
    ring_docs: &[i32],
    ring_keys: &[i32],
    ring_p: &[f64],
    ring_r: &[f64],
    start_idx: usize,
    size: usize,
    cache_keys: &[i32],
    cand_key: i32,
    prefix_cap: usize,
) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let buf_len = ring_docs.len();
    let k = cache_keys.len();

    let mut win_docs = vec![0_i32; size];
    let mut win_slots = vec![-1_isize; size];
    let mut win_p = vec![0.0_f64; size];
    let mut win_r = vec![0.0_f64; size];

    let mut idx = start_idx;
    for t in 0..size {
        let wk = ring_keys[idx];
        win_docs[t] = ring_docs[idx];
        win_p[t] = ring_p[idx];
        win_r[t] = ring_r[idx];
        idx += 1;
        if idx == buf_len {
            idx = 0;
        }
        if wk == cand_key {
            win_slots[t] = k as isize;
        } else {
            for (j, &ck) in cache_keys.iter().enumerate() {
                if ck == wk {
                    win_slots[t] = j as isize;
                    break;
                }
            }
        }
    }

    let mut baseline_cost = 0.0;
    let mut direct_cand_gain = 0.0;
    let mut direct_evict_losses = vec![0.0; k];
    let mut lru = vec![0_i32; prefix_cap.max(1)];
    let mut lru_len = 0_usize;

    for t in 0..size {
        let s = win_slots[t];
        let doc = win_docs[t];
        if s >= 0 && (s as usize) < k {
            let in_lru = lru[..lru_len].contains(&doc);
            direct_evict_losses[s as usize] += if in_lru { win_r[t] } else { win_p[t] + win_r[t] };
            continue;
        }
        let hit = lru_step(&mut lru, &mut lru_len, prefix_cap, doc);
        let step_cost = if hit { win_r[t] } else { win_p[t] + win_r[t] };
        baseline_cost += step_cost;
        if s == k as isize {
            direct_cand_gain += step_cost;
        }
    }

    let mut full_costs = vec![0.0; k];
    for (evict_idx, slot_cost) in full_costs.iter_mut().enumerate() {
        let mut c_cost = 0.0;
        lru_len = 0;
        for t in 0..size {
            let s = win_slots[t];
            if s >= 0 && (s as usize) != evict_idx {
                continue;
            }
            let hit = lru_step(&mut lru, &mut lru_len, prefix_cap, win_docs[t]);
            c_cost += if hit { win_r[t] } else { win_p[t] + win_r[t] };
        }
        *slot_cost = c_cost;
    }

    (baseline_cost, direct_cand_gain, direct_evict_losses, full_costs)
}

/// O(W log B + m*W) sampled counterfactual ring-buffer replay using binary search over
/// sorted_cache_keys. Exact parity with evaluate_full_ring on every evaluated slot.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_sampled_ring(
    ring_docs: &[i32],
    ring_keys: &[i32],
    ring_p: &[f64],
    ring_r: &[f64],
    start_idx: usize,
    size: usize,
    sorted_cache_keys: &[i32],
    cand_evict_slots: &[usize],
    cand_key: i32,
    prefix_cap: usize,
) -> (f64, Vec<f64>) {
    let buf_len = ring_docs.len();
    let b = sorted_cache_keys.len();

    let mut win_docs = vec![0_i32; size];
    let mut win_slots = vec![-1_isize; size];
    let mut win_p = vec![0.0_f64; size];
    let mut win_r = vec![0.0_f64; size];

    let mut idx = start_idx;
    for t in 0..size {
        let wk = ring_keys[idx];
        win_docs[t] = ring_docs[idx];
        win_p[t] = ring_p[idx];
        win_r[t] = ring_r[idx];
        idx += 1;
        if idx == buf_len {
            idx = 0;
        }
        if wk == cand_key {
            win_slots[t] = b as isize;
        } else if let Ok(pos) = sorted_cache_keys.binary_search(&wk) {
            win_slots[t] = pos as isize;
        }
    }

    let mut lru = vec![0_i32; prefix_cap.max(1)];
    let mut lru_len = 0_usize;
    let mut baseline_cost = 0.0;
    for t in 0..size {
        let s = win_slots[t];
        if s >= 0 && (s as usize) < b {
            continue;
        }
        let hit = lru_step(&mut lru, &mut lru_len, prefix_cap, win_docs[t]);
        baseline_cost += if hit { win_r[t] } else { win_p[t] + win_r[t] };
    }

    let mut sampled_costs = vec![0.0; cand_evict_slots.len()];
    for (ci, &evict_idx) in cand_evict_slots.iter().enumerate() {
        let mut c_cost = 0.0;
        lru_len = 0;
        for t in 0..size {
            let s = win_slots[t];
            if s >= 0 && (s as usize) != evict_idx {
                continue;
            }
            let hit = lru_step(&mut lru, &mut lru_len, prefix_cap, win_docs[t]);
            c_cost += if hit { win_r[t] } else { win_p[t] + win_r[t] };
        }
        sampled_costs[ci] = c_cost;
    }

    (baseline_cost, sampled_costs)
}

/// Evaluate exact (total_cost, llm_calls, prefix_misses) for an arbitrary semantic cache set.
#[allow(clippy::too_many_arguments)]
pub fn eval_cache_set_ring(
    ring_docs: &[i32],
    ring_keys: &[i32],
    ring_p: &[f64],
    ring_r: &[f64],
    start_idx: usize,
    size: usize,
    candidate_keys: &[i32],
    prefix_cap: usize,
) -> (f64, usize, usize) {
    let buf_len = ring_docs.len();
    let mut lru = vec![0_i32; prefix_cap.max(1)];
    let mut lru_len = 0_usize;
    let mut total_cost = 0.0;
    let mut llm_calls = 0_usize;
    let mut prefix_misses = 0_usize;

    let mut idx = start_idx;
    for _ in 0..size {
        let wk = ring_keys[idx];
        let doc = ring_docs[idx];
        let p_val = ring_p[idx];
        let r_val = ring_r[idx];
        idx += 1;
        if idx == buf_len {
            idx = 0;
        }
        if candidate_keys.contains(&wk) {
            continue;
        }
        llm_calls += 1;
        let hit = lru_step(&mut lru, &mut lru_len, prefix_cap, doc);
        if hit {
            total_cost += r_val;
        } else {
            prefix_misses += 1;
            total_cost += p_val + r_val;
        }
    }

    (total_cost, llm_calls, prefix_misses)
}

/// Damped online (P, R) hardware physics calibrator with neutral 1:1 prior.
#[derive(Debug, Clone)]
pub struct DampedPhysicsCalibrator {
    pub auto_calibrate: bool,
    pub default_p_per_1k: f64,
    pub default_r: f64,
    pub ema_min_alpha: f64,
    pub window_len: usize,
    pub ema_cold_sec_per_1k: Option<f64>,
    pub ema_base_r_sec: Option<f64>,
    pub n_warm_obs: usize,
    pub n_cold_obs: usize,
    warm_sec_per_tok: Vec<f64>,
    warm_out_toks: Vec<usize>,
    warm_raw_lat: Vec<f64>,
    cold_samples: Vec<(f64, f64, usize)>,
    sec_per_out_tok: Option<f64>,
}

impl DampedPhysicsCalibrator {
    pub fn new(auto_calibrate: bool, ema_min_alpha: f64) -> Self {
        Self {
            auto_calibrate,
            default_p_per_1k: 1.0,
            default_r: 1.0,
            ema_min_alpha: ema_min_alpha.clamp(0.005, 0.5),
            window_len: 64,
            ema_cold_sec_per_1k: None,
            ema_base_r_sec: None,
            n_warm_obs: 0,
            n_cold_obs: 0,
            warm_sec_per_tok: Vec::new(),
            warm_out_toks: Vec::new(),
            warm_raw_lat: Vec::new(),
            cold_samples: Vec::new(),
            sec_per_out_tok: None,
        }
    }

    fn quantile(vals: &[f64], q: f64) -> f64 {
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let idx = ((q * ((s.len() - 1) as f64)).round() as usize).min(s.len() - 1);
        s[idx]
    }

    fn recompute(&mut self) {
        if !self.warm_sec_per_tok.is_empty() && !self.warm_out_toks.is_empty() {
            let rate = Self::quantile(&self.warm_sec_per_tok, 0.20).max(1e-6);
            let out_f: Vec<f64> = self.warm_out_toks.iter().map(|&x| x as f64).collect();
            let med_out = Self::quantile(&out_f, 0.50).max(1.0);
            self.sec_per_out_tok = Some(rate);
            self.ema_base_r_sec = Some((rate * med_out).max(1e-4));
        } else if !self.warm_raw_lat.is_empty() {
            self.sec_per_out_tok = None;
            self.ema_base_r_sec = Some(Self::quantile(&self.warm_raw_lat, 0.20).max(1e-4));
        }
        if !self.cold_samples.is_empty() {
            if let Some(base_r) = self.ema_base_r_sec {
                let mut p_vals = Vec::with_capacity(self.cold_samples.len());
                for &(lat, tok_k, out_t) in &self.cold_samples {
                    let r_req = match (self.sec_per_out_tok, out_t) {
                        (Some(rate), o) if o > 0 => rate * (o as f64),
                        _ => base_r,
                    };
                    p_vals.push((lat - r_req).max(1e-4) / tok_k);
                }
                self.ema_cold_sec_per_1k = Some(Self::quantile(&p_vals, 0.50).max(1e-4));
            }
        }
    }

    pub fn estimate_pr(&self, prompt_tokens: usize) -> (f64, f64) {
        let tok_k = ((prompt_tokens.max(1) as f64) / 1024.0).max(0.25);
        if !self.auto_calibrate {
            return ((tok_k * self.default_p_per_1k).max(1e-4), self.default_r.max(1e-4));
        }
        match (self.ema_cold_sec_per_1k, self.ema_base_r_sec) {
            (Some(p_1k), Some(r_sec)) => ((tok_k * p_1k).max(1e-4), r_sec.max(1e-4)),
            _ => (1.0, 1.0),
        }
    }

    pub fn observe(&mut self, latency_sec: f64, prompt_tokens: usize, prefix_hit: bool) {
        self.observe_with_output(latency_sec, prompt_tokens, prefix_hit, 0);
    }

    pub fn observe_with_output(
        &mut self,
        latency_sec: f64,
        prompt_tokens: usize,
        prefix_hit: bool,
        output_tokens: usize,
    ) {
        if !self.auto_calibrate || latency_sec <= 0.0 {
            return;
        }
        let tok_k = ((prompt_tokens.max(1) as f64) / 1024.0).max(0.25);
        if prefix_hit {
            self.n_warm_obs += 1;
            self.warm_raw_lat.push(latency_sec.max(1e-4));
            if self.warm_raw_lat.len() > self.window_len {
                self.warm_raw_lat.remove(0);
            }
            if output_tokens > 0 {
                self.warm_sec_per_tok
                    .push((latency_sec / (output_tokens as f64)).max(1e-6));
                self.warm_out_toks.push(output_tokens);
                if self.warm_sec_per_tok.len() > self.window_len {
                    self.warm_sec_per_tok.remove(0);
                    self.warm_out_toks.remove(0);
                }
            }
            self.recompute();
        } else {
            self.n_cold_obs += 1;
            self.cold_samples.push((latency_sec, tok_k, output_tokens));
            if self.cold_samples.len() > self.window_len {
                self.cold_samples.remove(0);
            }
            self.recompute();
        }
    }
}

#[derive(Debug, Clone)]
pub struct PolicyConfig {
    pub semantic_cap: usize,
    pub prefix_cap: usize,
    pub window_size: usize,
    pub margin_p_mult: f64,
    pub eval_interval: usize,
    pub sample_k: Option<usize>,
    pub require_recent_nonharm: bool,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            semantic_cap: 256,
            prefix_cap: 8,
            window_size: 512,
            margin_p_mult: 1.0,
            eval_interval: 1,
            sample_k: Some(16),
            require_recent_nonharm: false,
        }
    }
}

/// Outcome of ShadowCachePolicy::on_miss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissDecision {
    pub admitted: bool,
    pub evicted_key: Option<i32>,
}

/// Full ShadowCache Version C eviction controller in safe Rust.
#[derive(Debug, Clone)]
pub struct ShadowCachePolicy {
    pub cfg: PolicyConfig,
    /// Active cache mapping key_id -> document_id (ordered deterministically via BTreeMap).
    pub cache: BTreeMap<i32, i32>,
    pub window: RollingWindow,
    pub decisions_made: usize,
    pub swaps_made: usize,
    miss_counter: usize,
}

impl ShadowCachePolicy {
    pub fn new(cfg: PolicyConfig) -> Self {
        let win = RollingWindow::new(cfg.window_size);
        Self {
            cfg,
            cache: BTreeMap::new(),
            window: win,
            decisions_made: 0,
            swaps_made: 0,
            miss_counter: 0,
        }
    }

    pub fn is_hit(&self, key_id: i32) -> bool {
        self.cache.contains_key(&key_id)
    }

    pub fn on_hit(&mut self, ev: ReplayEvent) {
        self.window.append(ev);
    }

    pub fn on_miss(&mut self, ev: ReplayEvent) -> MissDecision {
        self.window.append(ev);
        if self.cfg.semantic_cap == 0 {
            return MissDecision {
                admitted: false,
                evicted_key: None,
            };
        }
        if self.cache.contains_key(&ev.key_id) {
            return MissDecision {
                admitted: true,
                evicted_key: None,
            };
        }
        if self.cache.len() < self.cfg.semantic_cap {
            self.cache.insert(ev.key_id, ev.document_id);
            return MissDecision {
                admitted: true,
                evicted_key: None,
            };
        }

        self.miss_counter += 1;
        let cand_freq = self.window.key_counts.get(&ev.key_id).copied().unwrap_or(0);

        // Proposition 1 boundary guard: when P < R (decode/reasoning-dominated),
        // fall back to O(1) windowed LFU admission without waiting on eval_interval.
        let mean_p_guard = self.window.mean_prefix_cost();
        let mean_r_guard = self.window.mean_base_cost();
        if mean_p_guard < mean_r_guard {
            if let Some((&min_k, _)) = self
                .cache
                .iter()
                .min_by_key(|(k, _)| (self.window.key_counts.get(k).copied().unwrap_or(0), **k))
            {
                let min_freq = self.window.key_counts.get(&min_k).copied().unwrap_or(0);
                if cand_freq > min_freq {
                    self.cache.remove(&min_k);
                    self.cache.insert(ev.key_id, ev.document_id);
                    self.swaps_made += 1;
                    return MissDecision {
                        admitted: true,
                        evicted_key: Some(min_k),
                    };
                }
            }
            return MissDecision {
                admitted: false,
                evicted_key: None,
            };
        }

        if self.cfg.eval_interval > 1 && !self.miss_counter.is_multiple_of(self.cfg.eval_interval) {
            return MissDecision {
                admitted: false,
                evicted_key: None,
            };
        }

        self.decisions_made += 1;
        let has_stale = self
            .cache
            .keys()
            .any(|k| self.window.key_counts.get(k).copied().unwrap_or(0) == 0);
        if cand_freq <= 1 && !has_stale {
            return MissDecision {
                admitted: false,
                evicted_key: None,
            };
        }

        let (r_docs, r_keys, r_p, r_r, start_idx, size) = self.window.ring_slices();
        if size == 0 {
            return MissDecision {
                admitted: false,
                evicted_key: None,
            };
        }

        let sorted_keys: Vec<i32> = self.cache.keys().copied().collect();
        let (baseline_cost, best_cost, best_victim): (f64, f64, Option<i32>) =
            if let Some(sk) = self.cfg.sample_k.filter(|&k| k > 0 && sorted_keys.len() > k) {
                let mut by_doc: BTreeMap<i32, Vec<i32>> = BTreeMap::new();
                for (&k, &d) in &self.cache {
                    by_doc.entry(d).or_default().push(k);
                }
                let mut doc_order: Vec<(i32, Vec<i32>)> = by_doc.into_iter().collect();
                doc_order.sort_by_key(|(d, ks)| {
                    let sum_f: usize = ks
                        .iter()
                        .map(|k| self.window.key_counts.get(k).copied().unwrap_or(0))
                        .sum();
                    (ks.len(), sum_f, *d)
                });

                let mut chosen: Vec<i32> = Vec::with_capacity(sk);
                let mut chosen_set: HashSet<i32> = HashSet::with_capacity(sk);
                let half_budget = (sk / 2).max(1);
                for (_, d_keys) in &doc_order {
                    if chosen.len() >= half_budget {
                        break;
                    }
                    if let Some(&coldest) = d_keys
                        .iter()
                        .min_by_key(|k| (self.window.key_counts.get(k).copied().unwrap_or(0), **k))
                    {
                        chosen.push(coldest);
                        chosen_set.insert(coldest);
                    }
                }
                if chosen.len() < sk {
                    let mut rest: Vec<i32> = sorted_keys
                        .iter()
                        .copied()
                        .filter(|k| !chosen_set.contains(k))
                        .collect();
                    rest.sort_by_key(|k| (self.window.key_counts.get(k).copied().unwrap_or(0), *k));
                    for k in rest.into_iter().take(sk - chosen.len()) {
                        chosen.push(k);
                    }
                }

                let cand_slots: Vec<usize> = chosen
                    .iter()
                    .map(|k| sorted_keys.binary_search(k).expect("key in sorted_keys"))
                    .collect();
                let (base, costs) = evaluate_sampled_ring(
                    r_docs,
                    r_keys,
                    r_p,
                    r_r,
                    start_idx,
                    size,
                    &sorted_keys,
                    &cand_slots,
                    ev.key_id,
                    self.cfg.prefix_cap,
                );
                let (best_pos, &best_c) = costs
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .expect("non-empty costs");
                (base, best_c, (best_c < base).then_some(chosen[best_pos]))
            } else {
                let (base, _, _, full_costs) = evaluate_full_ring(
                    r_docs,
                    r_keys,
                    r_p,
                    r_r,
                    start_idx,
                    size,
                    &sorted_keys,
                    ev.key_id,
                    self.cfg.prefix_cap,
                );
                let (best_pos, &best_c) = full_costs
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .expect("non-empty full_costs");
                (base, best_c, (best_c < base).then_some(sorted_keys[best_pos]))
            };

        let mean_p = self.window.mean_prefix_cost();
        let mean_r = self.window.mean_base_cost();
        let scale = ((size.max(1) as f64) / ((32 * self.cfg.semantic_cap.max(1)) as f64)).sqrt();
        let threshold = self.cfg.margin_p_mult * mean_p.max(mean_r) * scale;

        let victim = match best_victim {
            Some(v) if (baseline_cost - best_cost) > threshold => v,
            _ => {
                return MissDecision {
                    admitted: false,
                    evicted_key: None,
                };
            }
        };

        let min_recent = (self.cfg.window_size / 2).clamp(64, 256);
        if self.cfg.require_recent_nonharm && size >= min_recent {
            let half = size / 2;
            let recent_start = (start_idx + (size - half)) % r_docs.len();
            let mut next_keys: Vec<i32> = sorted_keys
                .iter()
                .copied()
                .filter(|&k| k != victim)
                .collect();
            next_keys.push(ev.key_id);
            let (base_recent, _, _) = eval_cache_set_ring(
                r_docs,
                r_keys,
                r_p,
                r_r,
                recent_start,
                half,
                &sorted_keys,
                self.cfg.prefix_cap,
            );
            let (cand_recent, _, _) = eval_cache_set_ring(
                r_docs,
                r_keys,
                r_p,
                r_r,
                recent_start,
                half,
                &next_keys,
                self.cfg.prefix_cap,
            );
            if cand_recent > base_recent {
                return MissDecision {
                    admitted: false,
                    evicted_key: None,
                };
            }
        }

        self.cache.remove(&victim);
        self.cache.insert(ev.key_id, ev.document_id);
        self.swaps_made += 1;
        MissDecision {
            admitted: true,
            evicted_key: Some(victim),
        }
    }

    pub fn doc_hhi(&self) -> f64 {
        let total = self.cache.len();
        if total == 0 {
            return 0.0;
        }
        let mut counts: HashMap<i32, usize> = HashMap::new();
        for &d in self.cache.values() {
            *counts.entry(d).or_insert(0) += 1;
        }
        counts
            .values()
            .map(|&c| {
                let p = (c as f64) / (total as f64);
                p * p
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    #[test]
    fn sampled_direct_and_full_ring_parity() {
        let mut win = RollingWindow::new(64);
        let mut rng = 123_u64;
        for _ in 0..95 {
            let doc = (lcg_next(&mut rng) % 8) as i32;
            let q = (lcg_next(&mut rng) % 4) as i32;
            win.append(ReplayEvent {
                document_id: doc,
                key_id: doc * 10 + q + 1,
                prefix_cost: 6.0 + ((doc % 3) as f64),
                base_cost: 1.0,
            });
        }
        let (docs, keys, ps, rs, start, size) = win.ring_slices();
        let cache_keys = vec![1, 2, 11, 12, 21, 31, 41, 51];
        let cand_key = 3;
        let prefix_cap = 3;

        let (f_base, f_dc, f_de, f_costs) =
            evaluate_full_ring(docs, keys, ps, rs, start, size, &cache_keys, cand_key, prefix_cap);
        let (d_base, d_dc, d_de) =
            evaluate_direct_ring(docs, keys, ps, rs, start, size, &cache_keys, cand_key, prefix_cap);
        assert!((f_base - d_base).abs() < 1e-9);
        assert!((f_dc - d_dc).abs() < 1e-9);
        for (a, b) in f_de.iter().zip(d_de.iter()) {
            assert!((a - b).abs() < 1e-9);
        }

        let sample_slots = vec![0, 2, 5, 7];
        let (s_base, s_costs) = evaluate_sampled_ring(
            docs,
            keys,
            ps,
            rs,
            start,
            size,
            &cache_keys,
            &sample_slots,
            cand_key,
            prefix_cap,
        );
        assert!((s_base - f_base).abs() < 1e-9);
        for (&slot, &sc) in sample_slots.iter().zip(s_costs.iter()) {
            assert!((sc - f_costs[slot]).abs() < 1e-9);
        }

        let (set_cost, _, _) =
            eval_cache_set_ring(docs, keys, ps, rs, start, size, &cache_keys, prefix_cap);
        assert!((set_cost - f_base).abs() < 1e-9);
    }

    #[test]
    fn shadowcache_concentrates_and_beats_lfu_under_high_pr() {
        let mut rng = 7_u64;
        let mut stream = Vec::with_capacity(1200);
        while stream.len() < 1200 {
            let d = (lcg_next(&mut rng) % 8) as i32;
            let q0 = (lcg_next(&mut rng) % 4) as i32;
            for k in 0..3 {
                let q = (q0 + k) % 4;
                stream.push((d, d * 100 + q + 1));
            }
        }

        let mut lfu_cache: HashMap<i32, i32> = HashMap::new();
        let mut lfu_win = RollingWindow::new(256);
        let mut lfu_lru = PrefixCacheLru::new(4);
        let mut lfu_cost = 0.0;
        for (t, &(d, kid)) in stream.iter().enumerate() {
            let ev = ReplayEvent {
                document_id: d,
                key_id: kid,
                prefix_cost: 8.0,
                base_cost: 1.0,
            };
            if lfu_cache.contains_key(&kid) {
                lfu_win.append(ev);
            } else {
                let hit = lfu_lru.access(d);
                lfu_win.append(ev);
                if lfu_cache.len() < 16 {
                    lfu_cache.insert(kid, d);
                } else {
                    let cand_f = lfu_win.key_counts.get(&kid).copied().unwrap_or(0);
                    if let Some((&min_k, min_f)) = lfu_cache
                        .keys()
                        .map(|k| (k, lfu_win.key_counts.get(k).copied().unwrap_or(0)))
                        .min_by_key(|&(_, f)| f)
                    {
                        if cand_f > min_f {
                            lfu_cache.remove(&min_k);
                            lfu_cache.insert(kid, d);
                        }
                    }
                }
                if t >= 300 {
                    lfu_cost += if hit { 1.0 } else { 9.0 };
                }
            }
        }

        let mut policy = ShadowCachePolicy::new(PolicyConfig {
            semantic_cap: 16,
            prefix_cap: 4,
            window_size: 256,
            margin_p_mult: 1.0,
            eval_interval: 1,
            sample_k: None,
            require_recent_nonharm: false,
        });
        let mut sc_lru = PrefixCacheLru::new(4);
        let mut sc_cost = 0.0;
        for (t, &(d, kid)) in stream.iter().enumerate() {
            let ev = ReplayEvent {
                document_id: d,
                key_id: kid,
                prefix_cost: 8.0,
                base_cost: 1.0,
            };
            if policy.is_hit(kid) {
                policy.on_hit(ev);
            } else {
                let hit = sc_lru.access(d);
                let _ = policy.on_miss(ev);
                assert!(policy.cache.len() <= 16);
                if t >= 300 {
                    sc_cost += if hit { 1.0 } else { 9.0 };
                }
            }
        }

        assert!(
            sc_cost < lfu_cost,
            "Expected ShadowCache cost ({sc_cost:.1}) < LFU cost ({lfu_cost:.1})"
        );
        assert!(
            policy.doc_hhi() >= 0.22,
            "Expected strong doc concentration HHI, got {}",
            policy.doc_hhi()
        );
    }

    #[test]
    fn calibrator_detects_high_and_low_pr_regimes() {
        let mut cal = DampedPhysicsCalibrator::new(true, 0.05);
        assert_eq!(cal.estimate_pr(4096), (1.0, 1.0));
        for _ in 0..15 {
            cal.observe(0.10, 4096, true);
            cal.observe(1.10, 4096, false);
        }
        let (p, r) = cal.estimate_pr(4096);
        assert!(p / r > 8.0);

        let mut cal_short = DampedPhysicsCalibrator::new(true, 0.05);
        for _ in 0..15 {
            cal_short.observe(0.10, 1024, true);
            cal_short.observe(0.13, 1024, false);
        }
        let (ps, rs) = cal_short.estimate_pr(1024);
        assert!(ps / rs < 0.6);
    }

    #[test]
    fn kv_router_event_ingestion_works() {
        let mut lru = PrefixCacheLru::new(2);
        lru.apply_event(KvBlockEvent::Store { document_id: 10 });
        lru.apply_event(KvBlockEvent::Store { document_id: 20 });
        assert_eq!(lru.snapshot(), &[20, 10]);
        lru.apply_event(KvBlockEvent::Remove { document_id: 20 });
        assert_eq!(lru.snapshot(), &[10]);
    }
}
