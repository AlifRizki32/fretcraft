//! Two-Stage "Verify-Before-Display" Beginner Precision Engine & Acoustic CQT-Chroma
//! Cross-Verifier (`RFC-0010`).
//!
//! Designed strictly for the Live Mic learning path without touching `shared/LOCKS.json`,
//! ONNX weights, `FactoredHsmm`, `LiveDecoder::step`, or the 300/300 Golden Vectors:
//! 1. **Stage 1 (Strum-Event & Sustain Accumulator):** Detects fresh strums or open-gate onset,
//!    skips the initial pick transient (`skip_attack_hops = 2`, ~93 ms), and accumulates
//!    harmonicity*RMS-weighted 133-state neural posteriors, 13-class bass posteriors, `1.0x`
//!    Mauch-Dixon whitened CQT-Chroma (12-bin, 0 extra FFTs), and `1.0x` CQT envelopes over
//!    `window_hops = 7` (~325 ms). Emits `Analyzing` without leaking mid-transition chords (`D5/A`).
//! 2. **Stage 2 (Strict Dual-Evidence Verification Gate):** Requires BOTH strong neural consensus
//!    (`P_root >= 0.72`, `margin >= 0.20`, `frame_consistency >= 0.75`) AND acoustic CQT-Chroma
//!    agreement (Top-2 / within `<= 0.06` of Top-1 acoustic cosine match, `in_chord_energy >= 0.62`,
//!    and direct 3rd polarity `Maj` vs `Min` verification) before latching & publishing a chord.
//! 3. **Anti-Decay Refire & Result Latching:** Once verified, locks against sympathetic-string
//!    decay refire (`C -> C/E -> C`) until a fresh strum onset or sustained new Root occurs, and
//!    retains the last verified chord cleanly across `N / Hening` gaps until replaced or `reset_latch()`.

use serde::{Deserialize, Serialize};

use crate::noise_gate::{
    compute_whitened_cqt_1x, is_maj7_likely_third_overtone, verify_octave_order_slash_bass,
};
use crate::viterbi::{decode_chord_state, ChordLabel, ChordQuality, LiveVocabMode};
use crate::{
    NO_CHORD_STATE, NUM_BASS_CLASSES, NUM_CHORD_STATES, NUM_CQT_BINS, NUM_QUALITIES, NUM_ROOTS,
};

/// Number of CQT semitones folded into 12-bin Power CQT-Chroma (`D2..A#5`, `44` semitones × `2` bins/st).
const CHROMA_FOLD_SEMIS: usize = 44;

/// State machine status reported by [`TwoStageChordVerifier::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TwoStageState {
    Idle,
    Analyzing,
    Verified,
    RejectedUncertain,
}

/// Configuration for [`TwoStageChordVerifier`] (`RFC-0010`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TwoStageConfig {
    /// Active chord complexity tier (`Simple` default for beginner zero-slash accuracy).
    pub vocab_mode: LiveVocabMode,
    /// Attack transient hops skipped after a fresh strum onset (`2` ≈ 93 ms).
    pub skip_attack_hops: u8,
    /// Sustain evidence window length in hops (`7` ≈ 325 ms, valid `6..=8`).
    pub window_hops: u8,
    /// Minimum hops accepted when gate closes early on a brisk staccato strum (`4` ≈ 186 ms).
    pub min_window_hops: u8,
    /// Minimum accumulated Root-family probability `P_root(r*)` (`0.72`).
    pub min_root_prob: f32,
    /// Minimum Root probability lead `P_root(r*) - P_root(r2)` (`0.20`).
    pub min_root_margin: f32,
    /// Minimum per-frame Root win consistency inside the sustain window (`0.75`).
    pub min_frame_consistency: f32,
    /// Minimum fraction of L1-normalized 12-bin CQT-Chroma energy lying on chord tones (`0.62`).
    pub min_in_chord_energy: f32,
    /// Maximum allowed cosine similarity gap below the Top-1 acoustic template (`0.06`).
    pub max_chroma_gap_from_top1: f32,
    /// Strict log-prior penalty for chord-tone slash inversions in `Standard`/`Pro` (`-1.25`).
    pub slash_chord_tone_prior: f64,
    /// Strict log-prior penalty for non-chord bass notes (`-3.20`).
    pub slash_non_chord_prior: f64,
    /// Minimum penalized log-prob margin over Root required to emit a slash bass (`0.18`).
    pub min_slash_margin: f64,
    /// Positive 1-hop RMS jump (dB) treated as a fresh strum onset (`5.5`).
    pub onset_rms_jump_db: f32,
    /// Positive spectral flux threshold assisting strum onset detection (`0.90`).
    pub onset_flux_threshold: f32,
    /// Consecutive strong hops on a distinct Root required to re-arm without an attack jump (`6`).
    pub rearm_stable_root_hops: u8,
    /// RMS decay drop (dB below window peak) that finalizes early once `min_window_hops` is met (`9.5`).
    pub early_decay_drop_db: f32,
}

impl Default for TwoStageConfig {
    fn default() -> Self {
        Self {
            vocab_mode: LiveVocabMode::Simple,
            skip_attack_hops: 2,
            window_hops: 7,
            min_window_hops: 4,
            min_root_prob: 0.72,
            min_root_margin: 0.20,
            min_frame_consistency: 0.75,
            min_in_chord_energy: 0.62,
            max_chroma_gap_from_top1: 0.06,
            slash_chord_tone_prior: -1.25,
            slash_non_chord_prior: -3.20,
            min_slash_margin: 0.18,
            onset_rms_jump_db: 5.5,
            onset_flux_threshold: 0.90,
            rearm_stable_root_hops: 6,
            early_decay_drop_db: 9.5,
        }
    }
}

/// Per-hop output produced by [`TwoStageChordVerifier::step`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwoStageDecision {
    pub stage_state: TwoStageState,
    pub newly_verified: bool,
    pub latched_state: usize,
    pub latched_bass: Option<u8>,
    pub latched_symbol: String,
    pub verified_confidence: f32,
    pub chroma_agreement: f32,
    pub in_chord_energy_ratio: f32,
    pub rejected_count: u32,
    pub verified_count: u32,
    pub window_progress: f32,
    pub gate_open: bool,
    pub is_latched: bool,
    pub last_reject_reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerifierPhase {
    Idle,
    SkippingAttack {
        remaining: u8,
    },
    Accumulating,
    Locked {
        verified_root: u8,
        diff_root_streak: u8,
        diff_root_id: u8,
        cooldown_hops: u8,
    },
}

/// Extracts an L1-normalized 12-bin CQT-Chroma (`C..B`, `0..11`) directly from `1.0x` pre-AGC
/// `raw_log_cqt` using [`compute_whitened_cqt_1x`] (`< 0.01 ms`, zero extra FFTs).
#[must_use]
pub fn extract_cqt_chroma_12(raw_log_cqt_1x: &[f32; NUM_CQT_BINS]) -> [f32; NUM_ROOTS] {
    let whitened = compute_whitened_cqt_1x(raw_log_cqt_1x);
    let mut semi = [0.0_f32; CHROMA_FOLD_SEMIS];
    let mut max_semi = 0.0_f32;

    for (s, slot) in semi.iter_mut().enumerate() {
        let cb = s * 2;
        let peak = whitened[cb].max(whitened[cb + 1]);
        *slot = peak;
        if peak > max_semi {
            max_semi = peak;
        }
    }

    if max_semi <= 1e-6 {
        return [0.0_f32; NUM_ROOTS];
    }

    // Attenuate predicted 3rd (+19 st) and 5th (+28 st) overtones from lower prominent
    // fundamentals so upper partials of `C`/`E` don't inflate non-chord notes (`B`/`D`).
    let raw_semi = semi;
    for (s, &fund) in raw_semi.iter().enumerate() {
        if fund <= 0.25 * max_semi {
            continue;
        }
        if s + 19 < CHROMA_FOLD_SEMIS {
            semi[s + 19] = (semi[s + 19] - 0.50 * fund).max(0.0);
        }
        if s + 28 < CHROMA_FOLD_SEMIS {
            semi[s + 28] = (semi[s + 28] - 0.35 * fund).max(0.0);
        }
    }

    let floor = 0.16 * max_semi;
    let mut chroma = [0.0_f32; NUM_ROOTS];
    for (s, &mag) in semi.iter().enumerate() {
        if mag < floor {
            continue;
        }
        let pc = (s + 2) % NUM_ROOTS; // bin 0 = D2 -> s=0 is pitch class D (2)
        let oct_w = if s < 36 { 1.0_f32 } else { 0.50_f32 };
        chroma[pc] += (mag * mag) * oct_w;
    }

    let sum: f32 = chroma.iter().sum();
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for c in &mut chroma {
            *c *= inv;
        }
    }
    chroma
}

fn normalize_l1_12(v: &[f32; NUM_ROOTS]) -> [f32; NUM_ROOTS] {
    let sum: f32 = v.iter().sum();
    if sum <= 1e-9 {
        return [0.0_f32; NUM_ROOTS];
    }
    let inv = 1.0 / sum;
    let mut out = [0.0_f32; NUM_ROOTS];
    for i in 0..NUM_ROOTS {
        out[i] = v[i] * inv;
    }
    out
}

fn build_chord_template_l2(root: u8, quality: ChordQuality) -> [f32; NUM_ROOTS] {
    let mut tpl = [0.0_f32; NUM_ROOTS];
    let intervals = quality.intervals();
    for (idx, &iv) in intervals.iter().enumerate() {
        let pc = (usize::from(root) + usize::from(iv)) % NUM_ROOTS;
        let w = match idx {
            0 => 1.15_f32, // Root anchor
            1 => 1.00_f32, // 3rd or suspended/5th color tone
            2 => 0.90_f32, // 5th / altered 5th
            _ => 0.80_f32, // 7th extension
        };
        tpl[pc] = tpl[pc].max(w);
    }
    let norm = tpl.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-9 {
        let inv = 1.0 / norm;
        for x in &mut tpl {
            *x *= inv;
        }
    }
    tpl
}

fn cosine_sim_12(a: &[f32; NUM_ROOTS], b_unit: &[f32; NUM_ROOTS]) -> f32 {
    let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a <= 1e-9 {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b_unit.iter()).map(|(x, y)| x * y).sum();
    (dot / norm_a).clamp(0.0, 1.0)
}

fn quality_allowed_in_vocab(q: ChordQuality, vocab: LiveVocabMode) -> bool {
    match vocab {
        LiveVocabMode::Simple => matches!(
            q,
            ChordQuality::Maj | ChordQuality::Min | ChordQuality::Power5
        ),
        LiveVocabMode::Standard => matches!(
            q,
            ChordQuality::Maj
                | ChordQuality::Min
                | ChordQuality::Dom7
                | ChordQuality::Maj7
                | ChordQuality::Min7
                | ChordQuality::Power5
        ),
        LiveVocabMode::Pro => true,
    }
}

/// Causal Two-Stage "Verify-Before-Display" Live Mic precision verifier (`RFC-0010`).
#[derive(Debug, Clone)]
pub struct TwoStageChordVerifier {
    config: TwoStageConfig,
    phase: VerifierPhase,
    prev_gate_open: bool,
    prev_rms_db: f32,
    peak_rms_db: f32,
    weight_sum: f64,
    accum_hops: u8,
    root_win_counts: [u8; NUM_ROOTS],
    acc_probs133: [f64; NUM_CHORD_STATES],
    acc_bass_probs: [f64; NUM_BASS_CLASSES],
    acc_chroma12: [f64; NUM_ROOTS],
    acc_cqt_1x: [f64; NUM_CQT_BINS],
    latched_state: usize,
    latched_bass: Option<u8>,
    latched_symbol: String,
    verified_confidence: f32,
    chroma_agreement: f32,
    in_chord_energy_ratio: f32,
    verified_count: u32,
    rejected_count: u32,
    last_reject_reason: String,
}

impl Default for TwoStageChordVerifier {
    fn default() -> Self {
        Self::new(TwoStageConfig::default())
    }
}

impl TwoStageChordVerifier {
    /// Creates a new [`TwoStageChordVerifier`] initialized to unlatched `N` (`Idle`).
    #[must_use]
    pub fn new(mut config: TwoStageConfig) -> Self {
        config.window_hops = config.window_hops.clamp(4, 12);
        config.min_window_hops = config.min_window_hops.clamp(2, config.window_hops);
        Self {
            config,
            phase: VerifierPhase::Idle,
            prev_gate_open: false,
            prev_rms_db: -96.0,
            peak_rms_db: -96.0,
            weight_sum: 0.0,
            accum_hops: 0,
            root_win_counts: [0; NUM_ROOTS],
            acc_probs133: [0.0; NUM_CHORD_STATES],
            acc_bass_probs: [0.0; NUM_BASS_CLASSES],
            acc_chroma12: [0.0; NUM_ROOTS],
            acc_cqt_1x: [0.0; NUM_CQT_BINS],
            latched_state: NO_CHORD_STATE,
            latched_bass: None,
            latched_symbol: "N".to_string(),
            verified_confidence: 0.0,
            chroma_agreement: 0.0,
            in_chord_energy_ratio: 0.0,
            verified_count: 0,
            rejected_count: 0,
            last_reject_reason: "none".to_string(),
        }
    }

    /// Updates vocabulary complexity tier (`Simple`, `Standard`, `Pro`) live without dropping latch.
    pub fn set_vocab_mode(&mut self, vocab_mode: LiveVocabMode) {
        self.config.vocab_mode = vocab_mode;
        if vocab_mode == LiveVocabMode::Simple {
            if let Some((root, _)) = decode_chord_state(self.latched_state) {
                if self.latched_bass != Some(root) {
                    self.latched_bass = Some(root);
                    self.latched_symbol =
                        ChordLabel::from_state(self.latched_state, Some(root)).to_symbol();
                }
            }
        }
    }

    /// Returns the active [`TwoStageConfig`].
    #[must_use]
    pub const fn config(&self) -> TwoStageConfig {
        self.config
    }

    /// Manually clears only the latched chord back to `"N"` (keeps verification counters clean if called via reset_latch).
    pub fn reset_latch(&mut self) {
        self.latched_state = NO_CHORD_STATE;
        self.latched_bass = None;
        self.latched_symbol = "N".to_string();
        self.verified_confidence = 0.0;
        self.chroma_agreement = 0.0;
        self.in_chord_energy_ratio = 0.0;
        self.phase = VerifierPhase::Idle;
        self.clear_accumulators();
    }

    /// Full reset including verification/rejection counters and gate history.
    pub fn reset(&mut self) {
        self.reset_latch();
        self.prev_gate_open = false;
        self.prev_rms_db = -96.0;
        self.verified_count = 0;
        self.rejected_count = 0;
        self.last_reject_reason = "none".to_string();
    }

    fn clear_accumulators(&mut self) {
        self.peak_rms_db = -96.0;
        self.weight_sum = 0.0;
        self.accum_hops = 0;
        self.root_win_counts = [0; NUM_ROOTS];
        self.acc_probs133 = [0.0; NUM_CHORD_STATES];
        self.acc_bass_probs = [0.0; NUM_BASS_CLASSES];
        self.acc_chroma12 = [0.0; NUM_ROOTS];
        self.acc_cqt_1x = [0.0; NUM_CQT_BINS];
    }

    fn build_decision(
        &self,
        stage_state: TwoStageState,
        newly_verified: bool,
        window_progress: f32,
        gate_open: bool,
    ) -> TwoStageDecision {
        TwoStageDecision {
            stage_state,
            newly_verified,
            latched_state: self.latched_state,
            latched_bass: self.latched_bass,
            latched_symbol: self.latched_symbol.clone(),
            verified_confidence: self.verified_confidence,
            chroma_agreement: self.chroma_agreement,
            in_chord_energy_ratio: self.in_chord_energy_ratio,
            rejected_count: self.rejected_count,
            verified_count: self.verified_count,
            window_progress: window_progress.clamp(0.0, 1.0),
            gate_open,
            is_latched: self.latched_state < NO_CHORD_STATE,
            last_reject_reason: self.last_reject_reason.clone(),
        }
    }

    fn start_attack_cycle(&mut self, rms_db: f32) {
        self.clear_accumulators();
        self.peak_rms_db = rms_db;
        match self.config.skip_attack_hops {
            0 | 1 => {
                // Hop `0` itself is either accumulated immediately (`0`) or counts as the 1 skipped hop (`1`).
                self.phase = VerifierPhase::Accumulating;
            }
            k => {
                self.phase = VerifierPhase::SkippingAttack { remaining: k - 1 };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_hop(
        &mut self,
        probs133: &[f32; NUM_CHORD_STATES],
        bass_probs: &[f32; NUM_BASS_CLASSES],
        raw_log_cqt_1x: &[f32; NUM_CQT_BINS],
        rms_db: f32,
        harmonicity: f32,
    ) {
        let rms_weight = ((rms_db + 55.0) / 35.0).clamp(0.15, 1.0);
        let w = f64::from(harmonicity.clamp(0.20, 1.0) * rms_weight);
        self.weight_sum += w;
        self.accum_hops = self.accum_hops.saturating_add(1);
        self.peak_rms_db = self.peak_rms_db.max(rms_db);

        let sum_p: f64 = probs133.iter().map(|&v| f64::from(v.max(0.0))).sum();
        let inv_p = if sum_p > 1e-12 { 1.0 / sum_p } else { 0.0 };
        for (dst, &src) in self.acc_probs133.iter_mut().zip(probs133.iter()) {
            *dst += w * (f64::from(src.max(0.0)) * inv_p);
        }

        let sum_b: f64 = bass_probs.iter().map(|&v| f64::from(v.max(0.0))).sum();
        let inv_b = if sum_b > 1e-12 { 1.0 / sum_b } else { 0.0 };
        for (dst, &src) in self.acc_bass_probs.iter_mut().zip(bass_probs.iter()) {
            *dst += w * (f64::from(src.max(0.0)) * inv_b);
        }

        let chroma = extract_cqt_chroma_12(raw_log_cqt_1x);
        for (dst, &src) in self.acc_chroma12.iter_mut().zip(chroma.iter()) {
            *dst += w * f64::from(src);
        }

        for (dst, &src) in self.acc_cqt_1x.iter_mut().zip(raw_log_cqt_1x.iter()) {
            *dst += w * f64::from(src.max(0.0));
        }

        // Track per-hop winning Root (conditional on chord presence) for consistency consensus
        let mut best_r = 0_usize;
        let mut best_r_mass = -1.0_f64;
        for r in 0..NUM_ROOTS {
            let base = r * NUM_QUALITIES;
            let mass: f64 = self.acc_probs133_frame_root(probs133, base);
            if mass > best_r_mass {
                best_r_mass = mass;
                best_r = r;
            }
        }
        let p_n = f64::from(probs133[NO_CHORD_STATE].max(0.0)) * inv_p;
        if p_n < 0.70 && best_r_mass > 0.0 {
            self.root_win_counts[best_r] = self.root_win_counts[best_r].saturating_add(1);
        }
    }

    fn acc_probs133_frame_root(&self, probs133: &[f32; NUM_CHORD_STATES], base: usize) -> f64 {
        let mut m = 0.0_f64;
        for q in 0..NUM_QUALITIES {
            m += f64::from(probs133[base + q].max(0.0));
        }
        m
    }

    fn verify_accumulated_window(
        &mut self,
        from_locked_rearm: bool,
        gate_open: bool,
    ) -> TwoStageDecision {
        if self.weight_sum <= 1e-12 || self.accum_hops == 0 {
            self.clear_accumulators();
            if !from_locked_rearm {
                self.phase = VerifierPhase::Idle;
            }
            return self.build_decision(TwoStageState::Idle, false, 0.0, gate_open);
        }

        let inv_w = 1.0 / self.weight_sum;
        let mut mean_probs = [0.0_f64; NUM_CHORD_STATES];
        for (dst, &acc) in mean_probs.iter_mut().zip(self.acc_probs133.iter()) {
            *dst = acc * inv_w;
        }
        let mut mean_bass = [0.0_f64; NUM_BASS_CLASSES];
        for (dst, &acc) in mean_bass.iter_mut().zip(self.acc_bass_probs.iter()) {
            *dst = (acc * inv_w).max(1e-12);
        }
        let mut mean_chroma_raw = [0.0_f32; NUM_ROOTS];
        for (dst, &acc) in mean_chroma_raw.iter_mut().zip(self.acc_chroma12.iter()) {
            *dst = (acc * inv_w) as f32;
        }
        let chroma_l1 = normalize_l1_12(&mean_chroma_raw);

        let mut mean_cqt_1x = [0.0_f32; NUM_CQT_BINS];
        for (dst, &acc) in mean_cqt_1x.iter_mut().zip(self.acc_cqt_1x.iter()) {
            *dst = (acc * inv_w) as f32;
        }
        let whitened_mean = compute_whitened_cqt_1x(&mean_cqt_1x);

        // Stage 2a: Neural Consensus projected onto active `vocab_mode`
        let mut root_masses = [0.0_f64; NUM_ROOTS];
        let mut qual_weights_by_root = [[0.0_f64; NUM_QUALITIES]; NUM_ROOTS];

        for r in 0..NUM_ROOTS {
            let base = r * NUM_QUALITIES;
            let p_maj = mean_probs[base];
            let p_min = mean_probs[base + 1];
            let p_7 = mean_probs[base + 2];
            let p_maj7 = mean_probs[base + 3];
            let p_min7 = mean_probs[base + 4];
            let p_hdim7 = mean_probs[base + 5];
            let p_dim = mean_probs[base + 6];
            let p_aug = mean_probs[base + 7];
            let p_sus2 = mean_probs[base + 8];
            let p_sus4 = mean_probs[base + 9];
            let p_5 = mean_probs[base + 10];
            let maj7_overtone = is_maj7_likely_third_overtone(&whitened_mean, r as u8);

            let mut w = [0.0_f64; NUM_QUALITIES];
            match self.config.vocab_mode {
                LiveVocabMode::Simple => {
                    w[0] = p_maj + p_7 + p_maj7 + p_aug + p_sus2 + p_sus4;
                    w[1] = p_min + p_min7 + p_hdim7 + p_dim;
                    w[10] = p_5;
                }
                LiveVocabMode::Standard => {
                    w[0] = p_maj + p_aug + 0.35 * (p_sus2 + p_sus4);
                    w[1] = p_min + p_hdim7 + p_dim;
                    w[2] = p_7 * (-0.45_f64).exp();
                    let m7_pen: f64 = if maj7_overtone { 0.45 + 0.70 } else { 0.45 };
                    w[3] = p_maj7 * (-m7_pen).exp();
                    w[4] = p_min7 * (-0.45_f64).exp();
                    w[10] = p_5 * (-0.25_f64).exp();
                }
                LiveVocabMode::Pro => {
                    w[0] = p_maj;
                    w[1] = p_min;
                    w[2] = p_7 * (-0.28_f64).exp();
                    let m7_pen: f64 = if maj7_overtone { 0.28 + 0.60 } else { 0.28 };
                    w[3] = p_maj7 * (-m7_pen).exp();
                    w[4] = p_min7 * (-0.28_f64).exp();
                    let ext_pen = (-1.10_f64).exp();
                    w[5] = p_hdim7 * ext_pen;
                    w[6] = p_dim * ext_pen;
                    w[7] = p_aug * ext_pen;
                    w[8] = p_sus2 * ext_pen;
                    w[9] = p_sus4 * ext_pen;
                    w[10] = p_5;
                }
            }

            qual_weights_by_root[r] = w;
            // Raw root family probability mass for P_root threshold & margin
            root_masses[r] = (0..NUM_QUALITIES).map(|q| mean_probs[base + q]).sum();
        }

        let (mut r1, mut p_r1) = (0_usize, -1.0_f64);
        let (mut r2, mut p_r2) = (1_usize, -1.0_f64);
        for (r, &m) in root_masses.iter().enumerate() {
            if m > p_r1 {
                r2 = r1;
                p_r2 = p_r1;
                r1 = r;
                p_r1 = m;
            } else if m > p_r2 {
                r2 = r;
                p_r2 = m;
            }
        }
        let _ = r2;

        let mut best_q = 0_usize;
        let mut best_qw = -1.0_f64;
        for (q, &qw) in qual_weights_by_root[r1].iter().enumerate() {
            if qw > best_qw {
                best_qw = qw;
                best_q = q;
            }
        }
        let cand_quality = ChordQuality::from_index(best_q).unwrap_or(ChordQuality::Maj);
        let cand_state = r1 * NUM_QUALITIES + best_q;
        let p_n = mean_probs[NO_CHORD_STATE];
        let consistency = f32::from(self.root_win_counts[r1]) / f32::from(self.accum_hops.max(1));

        let neural_ok = (p_r1 as f32) >= self.config.min_root_prob
            && ((p_r1 - p_r2) as f32) >= self.config.min_root_margin
            && consistency >= self.config.min_frame_consistency
            && p_n < 0.35;

        // Strict slash verification (`Simple` disabled; `Standard`/`Pro` heavily gated + octave-order)
        let cand_bass = match self.config.vocab_mode {
            LiveVocabMode::Simple => Some(r1 as u8),
            LiveVocabMode::Standard | LiveVocabMode::Pro => {
                let intervals = cand_quality.intervals();
                let root_score = mean_bass[r1].ln().max(mean_bass[NUM_ROOTS].ln() - 0.30);
                let mut best_b = r1;
                let mut best_score = root_score;
                for (b, &bp) in mean_bass[..NUM_ROOTS].iter().enumerate() {
                    if b == r1 {
                        continue;
                    }
                    let rel = ((b + NUM_ROOTS - r1) % NUM_ROOTS) as u8;
                    let prior = if intervals.contains(&rel) {
                        self.config.slash_chord_tone_prior
                    } else {
                        self.config.slash_non_chord_prior
                    };
                    let sc = bp.ln() + prior;
                    if sc > best_score + self.config.min_slash_margin
                        && verify_octave_order_slash_bass(&whitened_mean, r1 as u8, b as u8)
                    {
                        best_score = sc;
                        best_b = b;
                    }
                }
                Some(best_b as u8)
            }
        };

        // Stage 2b: Acoustic 12-bin CQT-Chroma Cross-Verification
        let mut top1_sim = 0.0_f32;
        let mut top1_name = String::new();
        let mut top2_sim = 0.0_f32;
        let mut top2_name = String::new();
        let mut cand_sim = 0.0_f32;

        for rr in 0..NUM_ROOTS {
            for &qq in &ChordQuality::ALL {
                if !quality_allowed_in_vocab(qq, self.config.vocab_mode) {
                    continue;
                }
                let tpl = build_chord_template_l2(rr as u8, qq);
                let sim = cosine_sim_12(&chroma_l1, &tpl);
                if rr == r1 && qq == cand_quality {
                    cand_sim = sim;
                }
                let nm = ChordLabel::from_state(rr * NUM_QUALITIES + qq as usize, None).to_symbol();
                if sim > top1_sim {
                    top2_sim = top1_sim;
                    top2_name = top1_name.clone();
                    top1_sim = sim;
                    top1_name = nm;
                } else if sim > top2_sim {
                    top2_sim = sim;
                    top2_name = nm;
                }
            }
        }

        let in_chord_energy_ratio: f32 = cand_quality
            .intervals()
            .iter()
            .map(|&iv| chroma_l1[(r1 + usize::from(iv)) % NUM_ROOTS])
            .sum::<f32>()
            .clamp(0.0, 1.0);

        let third_polarity_ok = match cand_quality {
            ChordQuality::Maj | ChordQuality::Dom7 | ChordQuality::Maj7 | ChordQuality::Aug => {
                let e_maj3 = chroma_l1[(r1 + 4) % NUM_ROOTS];
                let e_min3 = chroma_l1[(r1 + 3) % NUM_ROOTS];
                e_maj3 >= 0.06 && e_maj3 >= e_min3 * 0.80
            }
            ChordQuality::Min | ChordQuality::Min7 | ChordQuality::Dim | ChordQuality::Hdim7 => {
                let e_min3 = chroma_l1[(r1 + 3) % NUM_ROOTS];
                let e_maj3 = chroma_l1[(r1 + 4) % NUM_ROOTS];
                e_min3 >= 0.06 && e_min3 >= e_maj3 * 0.80
            }
            ChordQuality::Power5 => {
                let e_r5 = chroma_l1[r1] + chroma_l1[(r1 + 7) % NUM_ROOTS];
                e_r5 >= 0.55
            }
            ChordQuality::Sus2 | ChordQuality::Sus4 => true,
        };

        let chroma_rank_ok = cand_sim >= top2_sim - 1e-6
            || (top1_sim - cand_sim) <= self.config.max_chroma_gap_from_top1;
        let acoustic_ok = chroma_rank_ok
            && in_chord_energy_ratio >= self.config.min_in_chord_energy
            && third_polarity_ok;

        self.clear_accumulators();

        if neural_ok && acoustic_ok {
            self.latched_state = cand_state;
            self.latched_bass = cand_bass;
            self.latched_symbol = ChordLabel::from_state(cand_state, cand_bass).to_symbol();
            self.verified_confidence = (p_r1 as f32).clamp(0.0, 1.0);
            self.chroma_agreement = cand_sim;
            self.in_chord_energy_ratio = in_chord_energy_ratio;
            self.verified_count = self.verified_count.saturating_add(1);
            self.last_reject_reason = "none".to_string();
            self.phase = if gate_open {
                VerifierPhase::Locked {
                    verified_root: r1 as u8,
                    diff_root_streak: 0,
                    diff_root_id: r1 as u8,
                    cooldown_hops: 3,
                }
            } else {
                VerifierPhase::Idle
            };
            self.build_decision(TwoStageState::Verified, true, 1.0, gate_open)
        } else {
            self.rejected_count = self.rejected_count.saturating_add(1);
            let cand_sym = ChordLabel::from_state(cand_state, cand_bass).to_symbol();
            self.last_reject_reason = format!(
                "cand={cand_sym} p_r1={p_r1:.3} margin={:.3} cons={consistency:.2} pn={p_n:.3} n_ok={neural_ok} rank_ok={chroma_rank_ok} sim={cand_sim:.3} top1={top1_name}:{top1_sim:.3} top2={top2_name}:{top2_sim:.3} ice={in_chord_energy_ratio:.3} pol={third_polarity_ok}",
                p_r1 - p_r2
            );
            self.phase = if from_locked_rearm && gate_open {
                let prev_r = decode_chord_state(self.latched_state)
                    .map(|(r, _)| r)
                    .unwrap_or(0);
                VerifierPhase::Locked {
                    verified_root: prev_r,
                    diff_root_streak: 0,
                    diff_root_id: prev_r,
                    cooldown_hops: 2,
                }
            } else {
                VerifierPhase::Idle
            };
            self.build_decision(TwoStageState::RejectedUncertain, false, 0.0, gate_open)
        }
    }

    /// Processes one causal hop (`46.44 ms`) through the Stage 1 / Stage 2 state machine.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        probs133: &[f32; NUM_CHORD_STATES],
        bass_probs: &[f32; NUM_BASS_CLASSES],
        raw_log_cqt_1x: &[f32; NUM_CQT_BINS],
        gate_open: bool,
        rms_db: f32,
        harmonicity: f32,
        positive_flux: f32,
    ) -> TwoStageDecision {
        let delta_rms = rms_db - self.prev_rms_db;
        let strum_jump = gate_open
            && self.prev_gate_open
            && (delta_rms >= self.config.onset_rms_jump_db
                || (positive_flux >= self.config.onset_flux_threshold && delta_rms >= 2.2));

        self.prev_rms_db = rms_db;
        self.prev_gate_open = gate_open;

        if !gate_open {
            return match self.phase {
                VerifierPhase::Accumulating if self.accum_hops >= self.config.min_window_hops => {
                    self.verify_accumulated_window(false, false)
                }
                VerifierPhase::Accumulating | VerifierPhase::SkippingAttack { .. } => {
                    self.clear_accumulators();
                    self.phase = VerifierPhase::Idle;
                    self.build_decision(TwoStageState::Idle, false, 0.0, false)
                }
                VerifierPhase::Locked { .. } | VerifierPhase::Idle => {
                    self.phase = VerifierPhase::Idle;
                    self.build_decision(TwoStageState::Idle, false, 0.0, false)
                }
            };
        }

        // Gate is OPEN
        match self.phase {
            VerifierPhase::Idle => {
                self.start_attack_cycle(rms_db);
                if self.config.skip_attack_hops == 0 {
                    self.accumulate_hop(probs133, bass_probs, raw_log_cqt_1x, rms_db, harmonicity);
                }
                let prog = f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                self.build_decision(TwoStageState::Analyzing, false, prog, true)
            }
            VerifierPhase::SkippingAttack { remaining } => {
                if strum_jump {
                    self.start_attack_cycle(rms_db);
                } else if remaining <= 1 {
                    self.phase = VerifierPhase::Accumulating;
                } else {
                    self.phase = VerifierPhase::SkippingAttack {
                        remaining: remaining - 1,
                    };
                }
                self.build_decision(TwoStageState::Analyzing, false, 0.0, true)
            }
            VerifierPhase::Accumulating => {
                if strum_jump && self.accum_hops > 0 {
                    // Fresh strum mid-window (e.g. after 150 ms messy transition): flush transition frames!
                    self.start_attack_cycle(rms_db);
                    return self.build_decision(TwoStageState::Analyzing, false, 0.0, true);
                }
                self.accumulate_hop(probs133, bass_probs, raw_log_cqt_1x, rms_db, harmonicity);
                let early_decay = self.accum_hops >= self.config.min_window_hops
                    && (self.peak_rms_db - rms_db) >= self.config.early_decay_drop_db;
                if self.accum_hops >= self.config.window_hops || early_decay {
                    self.verify_accumulated_window(false, true)
                } else {
                    let prog =
                        f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                    self.build_decision(TwoStageState::Analyzing, false, prog, true)
                }
            }
            VerifierPhase::Locked {
                verified_root,
                diff_root_streak,
                diff_root_id,
                cooldown_hops,
            } => {
                let next_cd = cooldown_hops.saturating_sub(1);
                if cooldown_hops == 0 && strum_jump {
                    self.start_attack_cycle(rms_db);
                    return self.build_decision(TwoStageState::Analyzing, false, 0.0, true);
                }

                // Check if a completely different sustained Root has overtaken cleanly without sharp onset
                let mut hop_r = verified_root as usize;
                let mut hop_r_mass = 0.0_f32;
                for r in 0..NUM_ROOTS {
                    let base = r * NUM_QUALITIES;
                    let m: f32 = probs133[base..base + NUM_QUALITIES].iter().sum();
                    if m > hop_r_mass {
                        hop_r_mass = m;
                        hop_r = r;
                    }
                }
                let p_n = probs133[NO_CHORD_STATE];
                let strong_distinct_root = p_n < 0.35
                    && harmonicity >= 0.55
                    && hop_r_mass >= 0.68
                    && (hop_r as u8) != verified_root;

                if next_cd == 0 && strong_distinct_root {
                    let new_streak = if (hop_r as u8) == diff_root_id {
                        diff_root_streak.saturating_add(1)
                    } else {
                        1
                    };
                    if new_streak >= self.config.rearm_stable_root_hops {
                        self.clear_accumulators();
                        self.peak_rms_db = rms_db;
                        self.phase = VerifierPhase::Accumulating;
                        self.accumulate_hop(
                            probs133,
                            bass_probs,
                            raw_log_cqt_1x,
                            rms_db,
                            harmonicity,
                        );
                        let prog =
                            f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                        return self.build_decision(TwoStageState::Analyzing, false, prog, true);
                    }
                    self.phase = VerifierPhase::Locked {
                        verified_root,
                        diff_root_streak: new_streak,
                        diff_root_id: hop_r as u8,
                        cooldown_hops: next_cd,
                    };
                } else {
                    self.phase = VerifierPhase::Locked {
                        verified_root,
                        diff_root_streak: 0,
                        diff_root_id: verified_root,
                        cooldown_hops: next_cd,
                    };
                }

                self.build_decision(TwoStageState::Verified, false, 1.0, true)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise_gate::pitch_class_octave_to_cqt_bin;
    use crate::viterbi::encode_chord_state;

    fn make_probs_for_chord(
        root: u8,
        quality: ChordQuality,
        root_mass: f32,
        other_root: u8,
        other_mass: f32,
    ) -> [f32; NUM_CHORD_STATES] {
        let mut p = [1e-4_f32; NUM_CHORD_STATES];
        let s_main = encode_chord_state(root, quality);
        p[s_main] = root_mass;
        let s_other = encode_chord_state(other_root, ChordQuality::Maj);
        p[s_other] = other_mass;
        p[NO_CHORD_STATE] = (1.0 - root_mass - other_mass).max(0.01);
        let sum: f32 = p.iter().sum();
        for v in &mut p {
            *v /= sum;
        }
        p
    }

    fn make_bass_probs(bass_pc: u8, bass_prob: f32, root_pc: u8) -> [f32; NUM_BASS_CLASSES] {
        let mut b = [0.005_f32; NUM_BASS_CLASSES];
        b[usize::from(bass_pc)] = bass_prob;
        if bass_pc != root_pc {
            b[usize::from(root_pc)] = (1.0 - bass_prob - 0.05).max(0.05);
        }
        let sum: f32 = b.iter().sum();
        for v in &mut b {
            *v /= sum;
        }
        b
    }

    fn make_cqt_from_notes(notes_pc_oct: &[(u8, usize, f32)]) -> [f32; NUM_CQT_BINS] {
        let mut lin = [0.002_f32; NUM_CQT_BINS];
        for &(pc, oct, amp) in notes_pc_oct {
            let b = pitch_class_octave_to_cqt_bin(pc, oct);
            if b < NUM_CQT_BINS {
                lin[b] = lin[b].max(amp);
            }
        }
        let mut log_cqt = [0.0_f32; NUM_CQT_BINS];
        for (i, &m) in lin.iter().enumerate() {
            log_cqt[i] = m.ln_1p();
        }
        log_cqt
    }

    #[test]
    fn test_rejects_short_2hop_transition_d5_over_a() {
        let mut verifier = TwoStageChordVerifier::default();
        let d5_probs = make_probs_for_chord(2, ChordQuality::Power5, 0.85, 9, 0.05);
        let bass_a = make_bass_probs(9, 0.85, 2);
        let d5_cqt = make_cqt_from_notes(&[(9, 0, 1.4), (2, 1, 1.5), (9, 1, 1.1)]);

        // Open gate for only 3 hops (2 skipped attack + 1 accumulated < min_window_hops=4) then close gate
        for _ in 0..3 {
            let dec = verifier.step(&d5_probs, &bass_a, &d5_cqt, true, -24.0, 1.6, 0.5);
            assert_eq!(dec.stage_state, TwoStageState::Analyzing);
            assert_eq!(dec.latched_symbol, "N");
        }
        let closed = verifier.step(&d5_probs, &bass_a, &d5_cqt, false, -60.0, 0.4, 0.0);
        assert_eq!(closed.verified_count, 0);
        assert_eq!(closed.latched_symbol, "N");
        assert!(!closed.is_latched);
    }

    #[test]
    fn test_rejects_neural_hallucination_mismatched_with_cqt_chroma() {
        let mut verifier = TwoStageChordVerifier::default();
        // Neural says strong G major (0.90), BUT acoustic CQT clearly plays C major (C3, E3, G3)!
        let g_probs = make_probs_for_chord(7, ChordQuality::Maj, 0.90, 0, 0.03);
        let bass_g = make_bass_probs(7, 0.90, 7);
        let c_maj_cqt = make_cqt_from_notes(&[(0, 0, 2.2), (4, 1, 2.0), (7, 1, 1.7), (0, 1, 1.8)]);

        let mut last = None;
        for _ in 0..9 {
            last = Some(verifier.step(&g_probs, &bass_g, &c_maj_cqt, true, -18.0, 1.8, 0.2));
        }
        let dec = last.unwrap();
        assert_eq!(dec.stage_state, TwoStageState::RejectedUncertain);
        assert_eq!(dec.rejected_count, 1);
        assert_eq!(dec.verified_count, 0);
        assert_eq!(dec.latched_symbol, "N");
    }

    #[test]
    fn test_single_c_strum_with_open_e2_decay_verifies_once_without_slash() {
        let mut verifier = TwoStageChordVerifier::default();
        // Strong C major with sympathetic E2 (bass head mildly leans to E=4 at 0.55)
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.88, 4, 0.05);
        let bass_symp_e = make_bass_probs(4, 0.55, 0);
        // Acoustic notes: open E2 resonance + C3, E3, G3, C4, E4
        let c_with_e2 = make_cqt_from_notes(&[
            (4, 0, 0.65),
            (0, 0, 1.8),
            (4, 1, 1.6),
            (7, 1, 1.4),
            (0, 1, 1.6),
        ]);

        let mut newly_verified_total = 0_u32;
        for hop in 0..35 {
            let rms_db = -17.0 - (hop as f32) * 0.45; // smooth strum decay
            let dec = verifier.step(&c_probs, &bass_symp_e, &c_with_e2, true, rms_db, 1.65, 0.1);
            if dec.newly_verified {
                newly_verified_total += 1;
            }
        }
        assert_eq!(
            newly_verified_total, 1,
            "Single strum + decay must verify exactly once"
        );
        let last = verifier.step(&c_probs, &bass_symp_e, &c_with_e2, true, -34.0, 1.4, 0.0);
        assert_eq!(last.latched_symbol, "C");
        assert_eq!(last.verified_count, 1);
    }

    #[test]
    fn test_standard_mode_strict_slash_prior_blocks_sympathetic_e6_allows_real_d_over_fsharp() {
        // Part A: Standard mode must reject sympathetic C/E when bass only edges C slightly
        let mut cfg = TwoStageConfig {
            vocab_mode: LiveVocabMode::Standard,
            ..TwoStageConfig::default()
        };
        let mut v_symp = TwoStageChordVerifier::new(cfg);
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.88, 9, 0.04);
        let bass_e_weak = make_bass_probs(4, 0.60, 0); // ln(0.60) - 1.25 = -1.76 < ln(0.35) = -1.05
        let c_cqt = make_cqt_from_notes(&[(4, 0, 0.8), (0, 0, 1.8), (7, 1, 1.5), (0, 1, 1.6)]);
        for _ in 0..9 {
            v_symp.step(&c_probs, &bass_e_weak, &c_cqt, true, -18.0, 1.7, 0.1);
        }
        assert_eq!(
            v_symp.latched_symbol, "C",
            "Weak sympathetic E2 must NOT create C/E"
        );

        // Part B: Genuine dominant F#2 under D/F# passes both strict -1.25 prior & octave-order check
        cfg.slash_chord_tone_prior = -1.25;
        let mut v_real_slash = TwoStageChordVerifier::new(cfg);
        let d_probs = make_probs_for_chord(2, ChordQuality::Maj, 0.89, 6, 0.04);
        let bass_fsharp_strong = make_bass_probs(6, 0.90, 2); // ln(0.90)-1.25 = -1.355 > ln(0.05) = -2.99
        let d_slash_fsharp_cqt = make_cqt_from_notes(&[
            (6, 0, 2.1), // F#2 lowest fundamental!
            (2, 1, 1.8), // D3
            (9, 1, 1.6), // A3
            (2, 2, 1.5), // D4
            (6, 2, 1.4), // F#4
        ]);
        for _ in 0..9 {
            v_real_slash.step(
                &d_probs,
                &bass_fsharp_strong,
                &d_slash_fsharp_cqt,
                true,
                -18.0,
                1.8,
                0.1,
            );
        }
        assert_eq!(v_real_slash.latched_symbol, "D/F#");
    }

    #[test]
    fn test_maj_vs_min_third_polarity_cross_check() {
        let mut verifier = TwoStageChordVerifier::default();
        // Neural says Am (root=9, Min), but CQT plays A MAJOR (C#3 instead of C3)!
        let am_probs = make_probs_for_chord(9, ChordQuality::Min, 0.88, 0, 0.04);
        let bass_a = make_bass_probs(9, 0.90, 9);
        let a_maj_cqt = make_cqt_from_notes(&[
            (9, 0, 2.0), // A2
            (4, 1, 1.7), // E3
            (9, 1, 1.8), // A3
            (1, 2, 1.9), // C#4 (major 3rd!)
            (4, 2, 1.5), // E4
        ]);
        let mut dec = verifier.step(&am_probs, &bass_a, &a_maj_cqt, true, -18.0, 1.8, 0.1);
        for _ in 0..8 {
            dec = verifier.step(&am_probs, &bass_a, &a_maj_cqt, true, -18.0, 1.8, 0.1);
        }
        assert_eq!(dec.stage_state, TwoStageState::RejectedUncertain);
        assert_eq!(dec.latched_symbol, "N");

        // Now genuine Am CQT (C4 natural = pc 0) passes cleanly!
        let a_min_cqt = make_cqt_from_notes(&[
            (9, 0, 2.0), // A2
            (4, 1, 1.7), // E3
            (9, 1, 1.8), // A3
            (0, 2, 1.9), // C4 (minor 3rd!)
            (4, 2, 1.5), // E4
        ]);
        for _ in 0..9 {
            dec = verifier.step(&am_probs, &bass_a, &a_min_cqt, true, -18.0, 1.8, 0.1);
        }
        assert_eq!(dec.stage_state, TwoStageState::Verified);
        assert_eq!(dec.latched_symbol, "Am");
    }

    #[test]
    fn test_latch_persists_through_silence_and_reset_clears() {
        let mut verifier = TwoStageChordVerifier::default();
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.89, 7, 0.03);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_cqt_from_notes(&[(0, 0, 2.0), (4, 1, 1.8), (7, 1, 1.6), (0, 1, 1.7)]);

        for _ in 0..9 {
            verifier.step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.8, 0.1);
        }
        assert_eq!(verifier.latched_symbol, "C");

        let silent_p = make_probs_for_chord(0, ChordQuality::Maj, 0.02, 7, 0.02);
        let silent_cqt = [0.001_f32; NUM_CQT_BINS];
        let mut closed = verifier.step(&silent_p, &bass_c, &silent_cqt, false, -70.0, 0.2, 0.0);
        for _ in 0..40 {
            closed = verifier.step(&silent_p, &bass_c, &silent_cqt, false, -70.0, 0.2, 0.0);
        }
        assert!(closed.is_latched);
        assert_eq!(closed.latched_symbol, "C");
        assert!(!closed.gate_open);

        verifier.reset_latch();
        let after_reset = verifier.step(&silent_p, &bass_c, &silent_cqt, false, -70.0, 0.2, 0.0);
        assert!(!after_reset.is_latched);
        assert_eq!(after_reset.latched_symbol, "N");
    }
}
