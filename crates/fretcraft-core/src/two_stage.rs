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
    compute_whitened_cqt_1x, is_maj7_likely_third_overtone, lowest_prominent_pitch_class,
    verify_octave_order_slash_bass,
};
use crate::viterbi::{decode_chord_state, ChordLabel, ChordQuality, LiveVocabMode};
use crate::{
    NO_CHORD_STATE, NUM_BASS_CLASSES, NUM_CHORD_STATES, NUM_CQT_BINS, NUM_QUALITIES, NUM_ROOTS,
};

/// Number of CQT semitones folded into 12-bin Power CQT-Chroma (`D2..A#5`, `44` semitones × `2` bins/st).
const CHROMA_FOLD_SEMIS: usize = 44;

/// Acoustic Characteristic-Tone Rescue (ACTR) thresholds (`RFC-0012`).
/// Calibrated at midpoints (>= 0.02 margin each side) on 12 realistic multi-harmonic guitar voicings
/// through `CqtEngine(HybridAsymVqt{2.0, 0.25})`.
const ACTR_T_PRESENT: f32 = 0.060;
const ACTR_T_ABSENT: f32 = 0.030;
const ACTR_T_FIFTH: f32 = 0.045;
const ACTR_T_7: f32 = 0.045;
const ACTR_T_7_STRONG: f32 = 0.055;
const ACTR_N_7: f64 = 0.08;
const ACTR_K_LEAK: f32 = 0.60;
const ACTR_K_ALT: f32 = 2.00;
const ACTR_T_SUS: f32 = 0.030;
const ACTR_MIN_ALT_SIM: f32 = 0.72;
const ACTR_MIN_ALT_SIM_ADV: f32 = 0.025;

/// Local RMS rebound (dB) above running post-lock minimum indicating a fresh pluck rather than a
/// monotonic decay tail (`1.0 dB` sits below `soft_onset_rms_db = 2.5 dB` so soft legato plucks
/// still rebound, while staying above per-hop RMS jitter on a decaying ring, `RFC-0013` §4.1).
const TAIL_REBOUND_DB: f32 = 1.0;
/// Deep-tail depth below `tail_peak_db` (dB) beyond which comb-reverb ripples require a stronger
/// rebound (`TAIL_DEEP_REBOUND_DB = 2.0 dB`) before clearing `decay_tail` (Stage 06N).
const TAIL_DEEP_DEPTH_DB: f32 = 4.5;
const TAIL_DEEP_REBOUND_DB: f32 = 2.0;
/// Shallow decay drop (dB below `tail_peak_db`) beyond which non-boundary, non-rebound same-root
/// quality divergence is blocked so a single decaying strum never double-emits (`["Am", "Am7"]`).
const SAME_ROOT_QUAL_DECAY_DB: f32 = 1.5;
/// Minimum acoustic chroma delta vs `latched_chroma12` required for non-rebound same-root quality
/// shifts (proves an added/removed pitch class actually changed since lock, not border jitter).
const SAME_ROOT_QUAL_CHROMA_DELTA: f32 = 0.045;
/// Half-power drop (`3.0 dB`) below post-lock RMS reference indicating monotonic decay (`RFC-0013` §4.1).
const TAIL_DROP_DB: f32 = 3.0;

/// Chow (1970) optimal reject log-odds `ln(tau / (1 - tau))` (`= 0.9445` at `tau = 0.72`, `t = 0.28`, `RFC-0013` §4.1).
#[must_use]
pub fn chow_log_odds(tau: f32) -> f64 {
    let t = f64::from(tau).clamp(0.01, 0.99);
    (t / (1.0 - t)).ln()
}

/// Multinomial chroma likelihood crossover `e_x*(eps)` at which adding a 4th pitch class to a
/// 3-tone triad breaks even in log-likelihood (`= 0.0652` at `eps = 0.05`, equivalent to `-4.57 dB`
/// for 1 string in a 5-string voicing — safely above `-9 dB` bleed `2.46%`, `RFC-0013` §4.1).
#[must_use]
pub fn ext_presence_threshold(eps: f32) -> f32 {
    let e = f64::from(eps).clamp(1e-4, 0.5);
    let mu3 = (1.0 - e) / 3.0 + e / 12.0;
    let mu4 = (1.0 - e) / 4.0 + e / 12.0;
    let mu_bg = e / 12.0;
    let a = (mu3 / mu4).ln();
    let b = (mu4 / mu_bg).ln();
    (a / (a + b)) as f32
}

fn pcs_mask_for(root: usize, quality: ChordQuality) -> u16 {
    let mut mask = 0_u16;
    for &iv in quality.intervals() {
        mask |= 1_u16 << ((root + usize::from(iv)) % NUM_ROOTS);
    }
    mask
}

#[derive(Debug, Clone, Copy)]
struct PcsClass {
    pcs_mask: u16,
    card: usize,
    members: [(usize, ChordQuality); 3],
    member_len: usize,
    p_theta: f64,
    ll: f64,
    f_score: f64,
    p_f: f64,
}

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
    /// Consecutive strong hops on a distinct Root required to re-arm without an attack jump (`4`).
    pub rearm_stable_root_hops: u8,
    /// RMS decay drop (dB below window peak) that finalizes early once `min_window_hops` is met (`9.5`).
    pub early_decay_drop_db: f32,
    /// Hard upper bound on consecutive hops in `Analyzing` before watchdog forces finalization (`14`).
    pub max_analyzing_hops: u8,
    /// Minimum per-hop Root probability required for legato divergence streak (`0.55`).
    pub rearm_min_root_mass: f32,
    /// Minimum hops between distinct onset triggers to avoid double-triggering on slow sweeps (`2`).
    pub onset_refractory_hops: u8,
    /// High neural consensus threshold enabling controlled acoustic energy relaxation (`0.85`).
    pub relaxed_min_root_prob: f32,
    /// High frame-win consistency required alongside `relaxed_min_root_prob` (`0.85`).
    pub relaxed_min_consistency: f32,
    /// Relaxed CQT-Chroma in-chord energy threshold under dominant neural consensus (`0.55`).
    pub relaxed_min_in_chord_energy: f32,
    /// Minimum normalized chroma share on the winning Root required for relaxation (`0.08`).
    pub relaxed_min_root_chroma: f32,
    /// Window peak RMS (dBFS) below which a Stage-2 rejection is labeled `too_quiet` (`-38.0`).
    pub quiet_peak_db: f32,
    /// Soft 1-hop RMS rise (dB) treated as onset only when Root switches cleanly (`2.5`).
    pub soft_onset_rms_db: f32,
    /// Dual-evidence high-agreement corridor minimum Root probability (`0.65`).
    pub corridor_min_root_prob: f32,
    /// Dual-evidence high-agreement corridor minimum frame-win consistency (`0.90`).
    pub corridor_min_consistency: f32,
    /// Dual-evidence high-agreement corridor minimum Root probability margin (`0.45`).
    pub corridor_min_margin: f32,
    /// Dual-evidence high-agreement corridor minimum Top-1 acoustic cosine similarity (`0.82`).
    pub corridor_min_chroma_sim: f32,
    /// Dual-evidence high-agreement corridor minimum acoustic in-chord energy ratio (`0.85`).
    pub corridor_min_in_chord_energy: f32,
    /// Enables verified slash/inversion bass annotations in `Standard`/`Pro` (`false` default in beginner mode).
    pub slash_enabled: bool,
    /// Log-linear acoustic chroma fusion weight `alpha` (`4.0`, midpoint of dev-optimal plateau `α ∈ {2, 4, 8}`, `RFC-0013` §4.1).
    pub fusion_alpha: f32,
    /// Multinomial chroma background leakage floor `eps` (`0.05`, pure-triad floor `0–3.2%` + `-9 dB` bleed `2.46%`, `RFC-0013` §4.1).
    pub fusion_eps: f32,
    /// Post-fusion softmax calibration temperature `T` (`1.0`, calibrated on dev suite for `ECE <= 0.05`, Guo 2017 / `RFC-0013` §4.1).
    pub fusion_temperature: f32,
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
            rearm_stable_root_hops: 4,
            early_decay_drop_db: 9.5,
            max_analyzing_hops: 14,
            rearm_min_root_mass: 0.55,
            onset_refractory_hops: 2,
            relaxed_min_root_prob: 0.85,
            relaxed_min_consistency: 0.85,
            relaxed_min_in_chord_energy: 0.55,
            relaxed_min_root_chroma: 0.08,
            quiet_peak_db: -38.0,
            soft_onset_rms_db: 2.5,
            corridor_min_root_prob: 0.65,
            corridor_min_consistency: 0.90,
            corridor_min_margin: 0.45,
            corridor_min_chroma_sim: 0.82,
            corridor_min_in_chord_energy: 0.85,
            slash_enabled: false,
            fusion_alpha: 4.0,
            fusion_eps: 0.05,
            fusion_temperature: 1.0,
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
    pub reject_code: String,
    pub reject_seq: u32,
    pub cycle_hops: u8,
    pub cycle_restarts: u8,
    pub watchdog_count: u32,
    pub last_rearm: String,
    pub verify_path: String,
    pub quality_path: String,
    pub eval_candidate: String,
    pub eval_p_root: f32,
    pub eval_margin: f32,
    pub eval_consistency: f32,
    pub eval_chroma_sim: f32,
    pub eval_in_chord_energy: f32,
    pub eval_peak_rms_db: f32,
    pub eval_fused_post: f32,
    pub eval_llr_margin: f32,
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
        let c = whitened[cb];
        let cl = if s > 0 { whitened[cb - 2] } else { 0.0 };
        let cr = whitened[cb + 2];
        let lo = if s > 0 { whitened[cb - 1] } else { 0.0 };
        let ro = whitened[cb + 1];
        let val = c + lo * c / (c + cl + 1e-9) + ro * c / (c + cr + 1e-9);
        *slot = val;
        if val > max_semi {
            max_semi = val;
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

fn quality_family(q: ChordQuality) -> u8 {
    match q {
        ChordQuality::Power5 => 2,
        ChordQuality::Min | ChordQuality::Min7 | ChordQuality::Dim | ChordQuality::Hdim7 => 1,
        _ => 0,
    }
}

fn dominant_root_and_family(probs133: &[f32; NUM_CHORD_STATES]) -> (usize, f32, u8) {
    let mut best_r = 0_usize;
    let mut best_mass = -1.0_f32;
    for r in 0..NUM_ROOTS {
        let base = r * NUM_QUALITIES;
        let mass: f32 = probs133[base..base + NUM_QUALITIES]
            .iter()
            .map(|v| v.max(0.0))
            .sum();
        if mass > best_mass {
            best_mass = mass;
            best_r = r;
        }
    }
    let base = best_r * NUM_QUALITIES;
    let maj_sum = probs133[base].max(0.0)
        + probs133[base + 2].max(0.0)
        + probs133[base + 3].max(0.0)
        + probs133[base + 7].max(0.0)
        + probs133[base + 8].max(0.0)
        + probs133[base + 9].max(0.0);
    let min_sum = probs133[base + 1].max(0.0)
        + probs133[base + 4].max(0.0)
        + probs133[base + 5].max(0.0)
        + probs133[base + 6].max(0.0);
    let pow_sum = probs133[base + 10].max(0.0);
    let family = if pow_sum > maj_sum && pow_sum > min_sum {
        2
    } else if min_sum > maj_sum {
        1
    } else {
        0
    };
    (best_r, best_mass.max(0.0), family)
}

fn dominant_allowed_quality_for_root(
    probs133: &[f32; NUM_CHORD_STATES],
    root: usize,
    vocab: LiveVocabMode,
) -> (ChordQuality, f32, f32) {
    let sum_p: f32 = probs133.iter().map(|&v| v.max(0.0)).sum();
    let inv_p = if sum_p > 1e-12 { 1.0 / sum_p } else { 0.0 };
    let base = root * NUM_QUALITIES;
    let mut best_q = ChordQuality::Maj;
    let mut best_p = -1.0_f32;
    for q_idx in 0..NUM_QUALITIES {
        let Some(q) = ChordQuality::from_index(q_idx) else {
            continue;
        };
        if !quality_allowed_in_vocab(q, vocab) {
            continue;
        }
        let p = probs133[base + q_idx].max(0.0) * inv_p;
        if p > best_p {
            best_p = p;
            best_q = q;
        }
    }
    (best_q, best_p.max(0.0), inv_p)
}

struct ActrRescueResult {
    root: usize,
    quality: ChordQuality,
    path: &'static str,
    reassign_stats: Option<(f64, f64)>,
}

/// Causal Two-Stage "Verify-Before-Display" Live Mic precision verifier (`RFC-0010` / `RFC-0011`).
#[derive(Debug, Clone)]
pub struct TwoStageChordVerifier {
    config: TwoStageConfig,
    phase: VerifierPhase,
    prev_gate_open: bool,
    prev_rms_db: f32,
    prev2_rms_db: f32,
    hops_since_onset: u8,
    cycle_hops: u8,
    cycle_restarts: u8,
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
    latched_family: u8,
    verified_confidence: f32,
    chroma_agreement: f32,
    in_chord_energy_ratio: f32,
    verified_count: u32,
    rejected_count: u32,
    reject_seq: u32,
    watchdog_count: u32,
    last_reject_reason: String,
    reject_code: String,
    last_rearm: String,
    verify_path: String,
    quality_path: String,
    eval_candidate: String,
    eval_p_root: f32,
    eval_margin: f32,
    eval_consistency: f32,
    eval_chroma_sim: f32,
    eval_in_chord_energy: f32,
    eval_peak_rms_db: f32,
    eval_fused_post: f32,
    eval_llr_margin: f32,
    tail_peak_db: f32,
    tail_min_db: f32,
    tail_rebounded: bool,
    boundary_streak: u8,
    boundary_peak: f32,
    latched_chroma12: [f32; NUM_ROOTS],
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
        let min_analyzing = config
            .skip_attack_hops
            .saturating_add(config.window_hops)
            .saturating_add(1);
        config.max_analyzing_hops = config.max_analyzing_hops.max(min_analyzing);
        Self {
            config,
            phase: VerifierPhase::Idle,
            prev_gate_open: false,
            prev_rms_db: -96.0,
            prev2_rms_db: -96.0,
            hops_since_onset: 255,
            cycle_hops: 0,
            cycle_restarts: 0,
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
            latched_family: 0,
            verified_confidence: 0.0,
            chroma_agreement: 0.0,
            in_chord_energy_ratio: 0.0,
            verified_count: 0,
            rejected_count: 0,
            reject_seq: 0,
            watchdog_count: 0,
            last_reject_reason: "none".to_string(),
            reject_code: "none".to_string(),
            last_rearm: "none".to_string(),
            verify_path: "none".to_string(),
            quality_path: "none".to_string(),
            eval_candidate: "N".to_string(),
            eval_p_root: 0.0,
            eval_margin: 0.0,
            eval_consistency: 0.0,
            eval_chroma_sim: 0.0,
            eval_in_chord_energy: 0.0,
            eval_peak_rms_db: -96.0,
            eval_fused_post: 0.0,
            eval_llr_margin: 0.0,
            tail_peak_db: -96.0,
            tail_min_db: 96.0,
            tail_rebounded: false,
            boundary_streak: 0,
            boundary_peak: 0.0,
            latched_chroma12: [0.0; NUM_ROOTS],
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

    /// Toggles verified slash/inversion bass annotations (`Standard`/`Pro`) live without dropping latch.
    pub fn set_slash_enabled(&mut self, enabled: bool) {
        self.config.slash_enabled = enabled;
        if !enabled {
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

    /// Updates probabilistic fusion parameters (`alpha`, `eps`, `temperature`) for `Standard`/`Pro` (`RFC-0013`).
    pub fn set_fusion_params(&mut self, alpha: f32, eps: f32, temperature: f32) {
        self.config.fusion_alpha = alpha.clamp(0.0, 32.0);
        self.config.fusion_eps = eps.clamp(0.005, 0.5);
        self.config.fusion_temperature = temperature.clamp(0.1, 10.0);
    }

    /// Manually clears only the latched chord back to `"N"` while keeping monotonic counters intact.
    pub fn reset_latch(&mut self) {
        self.latched_state = NO_CHORD_STATE;
        self.latched_bass = None;
        self.latched_symbol = "N".to_string();
        self.latched_family = 0;
        self.latched_chroma12 = [0.0; NUM_ROOTS];
        self.verified_confidence = 0.0;
        self.chroma_agreement = 0.0;
        self.in_chord_energy_ratio = 0.0;
        self.phase = VerifierPhase::Idle;
        self.cycle_hops = 0;
        self.cycle_restarts = 0;
        self.last_rearm = "none".to_string();
        self.reject_code = "none".to_string();
        self.verify_path = "none".to_string();
        self.quality_path = "none".to_string();
        self.eval_candidate = "N".to_string();
        self.eval_p_root = 0.0;
        self.eval_margin = 0.0;
        self.eval_consistency = 0.0;
        self.eval_chroma_sim = 0.0;
        self.eval_in_chord_energy = 0.0;
        self.eval_peak_rms_db = -96.0;
        self.eval_fused_post = 0.0;
        self.eval_llr_margin = 0.0;
        self.clear_accumulators();
    }

    /// Full reset including verification/rejection counters and gate history.
    pub fn reset(&mut self) {
        self.reset_latch();
        self.prev_gate_open = false;
        self.prev_rms_db = -96.0;
        self.prev2_rms_db = -96.0;
        self.hops_since_onset = 255;
        self.verified_count = 0;
        self.rejected_count = 0;
        self.reject_seq = 0;
        self.watchdog_count = 0;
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
        self.tail_peak_db = -96.0;
        self.tail_min_db = 96.0;
        self.tail_rebounded = false;
        self.boundary_streak = 0;
        self.boundary_peak = 0.0;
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
            reject_code: self.reject_code.clone(),
            reject_seq: self.reject_seq,
            cycle_hops: self.cycle_hops,
            cycle_restarts: self.cycle_restarts,
            watchdog_count: self.watchdog_count,
            last_rearm: self.last_rearm.clone(),
            verify_path: self.verify_path.clone(),
            quality_path: self.quality_path.clone(),
            eval_candidate: self.eval_candidate.clone(),
            eval_p_root: self.eval_p_root,
            eval_margin: self.eval_margin,
            eval_consistency: self.eval_consistency,
            eval_chroma_sim: self.eval_chroma_sim,
            eval_in_chord_energy: self.eval_in_chord_energy,
            eval_peak_rms_db: self.eval_peak_rms_db,
            eval_fused_post: self.eval_fused_post,
            eval_llr_margin: self.eval_llr_margin,
        }
    }

    fn leading_accumulated_root(&self) -> Option<usize> {
        let mut best_r = 0_usize;
        let mut best_cnt = 0_u8;
        for (r, &c) in self.root_win_counts.iter().enumerate() {
            if c > best_cnt {
                best_cnt = c;
                best_r = r;
            }
        }
        if best_cnt == 0 {
            None
        } else {
            Some(best_r)
        }
    }

    fn lock_or_idle(&mut self, gate_open: bool) {
        self.boundary_streak = 0;
        self.boundary_peak = 0.0;
        if self.latched_state < NO_CHORD_STATE && gate_open {
            let prev_r = decode_chord_state(self.latched_state)
                .map(|(r, _)| r)
                .unwrap_or(0);
            self.phase = VerifierPhase::Locked {
                verified_root: prev_r,
                diff_root_streak: 0,
                diff_root_id: prev_r * 3 + self.latched_family,
                cooldown_hops: 2,
            };
        } else {
            self.phase = VerifierPhase::Idle;
        }
    }

    fn start_attack_cycle(&mut self, rms_db: f32, rearm_kind: &str) {
        self.clear_accumulators();
        self.peak_rms_db = rms_db;
        self.cycle_hops = 1;
        self.cycle_restarts = 0;
        self.last_rearm = rearm_kind.to_string();
        match self.config.skip_attack_hops {
            0 | 1 => {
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
        // Late-sustain ramp weighting (`0.45 -> 1.00`): down-weights early post-attack hops
        // contaminated by `D2` VQT `181 ms` past memory & ringing prior-chord tails without adding latency.
        let hop_pos = f64::from(self.accum_hops.saturating_add(1))
            / f64::from(self.config.window_hops.max(1));
        let hop_ramp = (0.45 + 0.55 * hop_pos).clamp(0.45, 1.0);
        let w = f64::from(harmonicity.clamp(0.20, 1.0) * rms_weight) * hop_ramp;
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

    fn reject_too_short(
        &mut self,
        gate_open: bool,
        return_state: TwoStageState,
    ) -> TwoStageDecision {
        self.clear_accumulators();
        self.reject_seq = self.reject_seq.saturating_add(1);
        self.reject_code = "too_short".to_string();
        self.verify_path = "none".to_string();
        self.quality_path = "none".to_string();
        self.cycle_hops = 0;
        self.cycle_restarts = 0;
        self.lock_or_idle(gate_open);
        self.build_decision(return_state, false, 0.0, gate_open)
    }

    #[allow(clippy::too_many_arguments)]
    fn acoustic_quality_rescue(
        &self,
        chroma_l1: &[f32; NUM_ROOTS],
        whitened_mean: &[f32; NUM_CQT_BINS],
        mean_probs: &[f64; NUM_CHORD_STATES],
        root_masses: &[f64; NUM_ROOTS],
        r1: usize,
        r2: usize,
        neural_q: ChordQuality,
        p_n: f64,
        consistency: f32,
    ) -> Option<ActrRescueResult> {
        if self.config.vocab_mode == LiveVocabMode::Simple {
            return None;
        }
        let e = |root: usize, iv: usize| -> f32 { chroma_l1[(root + iv) % NUM_ROOTS] };

        // (c) Pro-only Altered Rescue (`Aug`, `Dim`, `Hdim7`, `Sus2`, `Sus4`) on [bass_root, r1, r2]
        if self.config.vocab_mode == LiveVocabMode::Pro {
            let bass_root = lowest_prominent_pitch_class(whitened_mean);
            let mut cand_roots = [usize::MAX; 3];
            let mut n_roots = 0_usize;
            if let Some(br) = bass_root {
                cand_roots[n_roots] = usize::from(br);
                n_roots += 1;
            }
            for rr in [r1, r2] {
                if !cand_roots[..n_roots].contains(&rr) {
                    cand_roots[n_roots] = rr;
                    n_roots += 1;
                }
            }

            let neural_tpl_sim =
                cosine_sim_12(chroma_l1, &build_chord_template_l2(r1 as u8, neural_q));

            let mut best_alt: Option<(f32, ActrRescueResult)> = None;

            for &r in &cand_roots[..n_roots] {
                let mut qualities = [None; 3];
                let mut q_cnt = 0_usize;

                // Aug: {0, 4, 8} with weak/absent perfect 5th (+7)
                if e(r, 4) >= ACTR_T_PRESENT
                    && e(r, 8) >= ACTR_T_PRESENT
                    && e(r, 7) <= ACTR_T_ABSENT
                    && e(r, 8) >= ACTR_K_ALT * e(r, 7)
                    && e(r, 3) <= 0.5 * e(r, 4)
                {
                    qualities[q_cnt] = Some(ChordQuality::Aug);
                    q_cnt += 1;
                }

                // Dim / Hdim7: {0, 3, 6} (+10 for Hdim7) with weak/absent perfect 5th (+7)
                if e(r, 3) >= ACTR_T_PRESENT
                    && e(r, 6) >= ACTR_T_PRESENT
                    && e(r, 7) <= ACTR_T_ABSENT
                    && e(r, 6) >= ACTR_K_ALT * e(r, 7)
                    && e(r, 4) <= 0.5 * e(r, 3)
                {
                    if e(r, 10) >= ACTR_T_7 {
                        qualities[q_cnt] = Some(ChordQuality::Hdim7);
                        q_cnt += 1;
                    } else if e(r, 10) <= ACTR_T_ABSENT {
                        qualities[q_cnt] = Some(ChordQuality::Dim);
                        q_cnt += 1;
                    }
                }

                // Sus4 / Sus2: strong 4th or 2nd + 5th, both 3rds absent; reject if both qualify
                let sus4_ok = e(r, 5) >= ACTR_T_SUS
                    && e(r, 7) >= ACTR_T_FIFTH
                    && e(r, 3) <= ACTR_T_ABSENT
                    && e(r, 4) <= ACTR_T_ABSENT;
                let sus2_ok = e(r, 2) >= ACTR_T_SUS
                    && e(r, 7) >= ACTR_T_FIFTH
                    && e(r, 3) <= ACTR_T_ABSENT
                    && e(r, 4) <= ACTR_T_ABSENT;
                if sus4_ok && !sus2_ok {
                    qualities[q_cnt] = Some(ChordQuality::Sus4);
                    q_cnt += 1;
                } else if sus2_ok && !sus4_ok {
                    qualities[q_cnt] = Some(ChordQuality::Sus2);
                    q_cnt += 1;
                }

                for q in qualities[..q_cnt].iter().flatten().copied() {
                    let sim = cosine_sim_12(chroma_l1, &build_chord_template_l2(r as u8, q));
                    let same_altered_needs_sym_consensus = r == r1
                        && q == neural_q
                        && root_masses[r1] < f64::from(self.config.min_root_prob);
                    if sim < ACTR_MIN_ALT_SIM
                        || (!same_altered_needs_sym_consensus
                            && sim < neural_tpl_sim + ACTR_MIN_ALT_SIM_ADV)
                    {
                        continue;
                    }
                    if r == r1 {
                        let mut in_tones = [false; NUM_ROOTS];
                        for &iv in q.intervals() {
                            in_tones[(r + usize::from(iv)) % NUM_ROOTS] = true;
                        }
                        let mut tone_sum = 0.0_f64;
                        let mut max_outside = 0.0_f64;
                        let mut in_tone_wins = 0_u32;
                        for (pc, &mass) in root_masses.iter().enumerate() {
                            if in_tones[pc] {
                                tone_sum += mass;
                                in_tone_wins += u32::from(self.root_win_counts[pc]);
                            } else if mass > max_outside {
                                max_outside = mass;
                            }
                        }
                        let tone_cons = (in_tone_wins as f32 / f32::from(self.accum_hops.max(1)))
                            .max(consistency);
                        let sym_stats = if bass_root == Some(r as u8)
                            && tone_sum >= f64::from(self.config.min_root_prob)
                            && (tone_sum - max_outside) >= f64::from(self.config.min_root_margin)
                            && p_n < 0.35
                            && tone_cons >= self.config.min_frame_consistency
                        {
                            Some((tone_sum, tone_sum - max_outside))
                        } else {
                            None
                        };
                        if same_altered_needs_sym_consensus && sym_stats.is_none() {
                            continue;
                        }
                        let better = best_alt.as_ref().is_none_or(|(bs, _)| sim > *bs + 1e-4);
                        if better {
                            best_alt = Some((
                                sim,
                                ActrRescueResult {
                                    root: r,
                                    quality: q,
                                    path: "acoustic_rescue",
                                    reassign_stats: sym_stats,
                                },
                            ));
                        }
                    } else {
                        let is_bass = bass_root == Some(r as u8);
                        let mut in_tones = [false; NUM_ROOTS];
                        for &iv in q.intervals() {
                            in_tones[(r + usize::from(iv)) % NUM_ROOTS] = true;
                        }
                        if q == ChordQuality::Dim && e(r, 8) <= ACTR_T_ABSENT {
                            in_tones[(r + 8) % NUM_ROOTS] = true;
                        }
                        if !is_bass || !in_tones[r1] {
                            continue;
                        }
                        let mut tone_sum = 0.0_f64;
                        let mut max_outside = 0.0_f64;
                        let mut in_tone_wins = 0_u32;
                        for (pc, &mass) in root_masses.iter().enumerate() {
                            if in_tones[pc] {
                                tone_sum += mass;
                                in_tone_wins += u32::from(self.root_win_counts[pc]);
                            } else if mass > max_outside {
                                max_outside = mass;
                            }
                        }
                        let tone_cons = (in_tone_wins as f32 / f32::from(self.accum_hops.max(1)))
                            .max(consistency);
                        let reassign_ok = tone_sum >= f64::from(self.config.min_root_prob)
                            && (tone_sum - max_outside) >= f64::from(self.config.min_root_margin)
                            && p_n < 0.35
                            && tone_cons >= self.config.min_frame_consistency;
                        if reassign_ok {
                            let better = best_alt.as_ref().is_none_or(|(bs, _)| sim > *bs + 1e-4);
                            if better {
                                best_alt = Some((
                                    sim,
                                    ActrRescueResult {
                                        root: r,
                                        quality: q,
                                        path: "root_reassign",
                                        reassign_stats: Some((tone_sum, tone_sum - max_outside)),
                                    },
                                ));
                            }
                        }
                    }
                }
            }

            if let Some((_, res)) = best_alt {
                return Some(res);
            }
        }

        // One-directional `(a) triad_fallback` (`ACTR_T_ABSENT`) removed in `RFC-0013` §4.1:
        // extension back-off is now handled symmetrically by multinomial chroma fusion + hierarchical back-off.
        let maj7_ot = is_maj7_likely_third_overtone(whitened_mean, r1 as u8);

        // (b) Seventh Rescue (Standard + Pro) when neural base collapsed to a triad on r1
        if matches!(neural_q, ChordQuality::Maj | ChordQuality::Min) {
            let base_maj = e(r1, 4) >= ACTR_T_PRESENT && e(r1, 4) >= e(r1, 3);
            let base_min = e(r1, 3) >= ACTR_T_PRESENT && e(r1, 3) > e(r1, 4);
            let fifth_ok = e(r1, 7) >= ACTR_T_FIFTH;
            if fifth_ok {
                let rm = root_masses[r1].max(1e-9);
                let nratio =
                    |q: ChordQuality| -> f64 { mean_probs[r1 * NUM_QUALITIES + q as usize] / rm };
                if base_maj
                    && e(r1, 10) >= ACTR_T_7
                    && e(r1, 11) <= 0.5 * e(r1, 10)
                    && (nratio(ChordQuality::Dom7) >= ACTR_N_7 || e(r1, 10) >= ACTR_T_7_STRONG)
                {
                    return Some(ActrRescueResult {
                        root: r1,
                        quality: ChordQuality::Dom7,
                        path: "acoustic_rescue",
                        reassign_stats: None,
                    });
                }
                if base_min
                    && e(r1, 10) >= ACTR_T_7
                    && e(r1, 11) <= 0.5 * e(r1, 10)
                    && e(r1, 10) >= ACTR_K_LEAK * e(r1, 3)
                    && (nratio(ChordQuality::Min7) >= ACTR_N_7 || e(r1, 10) >= ACTR_T_7_STRONG)
                {
                    return Some(ActrRescueResult {
                        root: r1,
                        quality: ChordQuality::Min7,
                        path: "acoustic_rescue",
                        reassign_stats: None,
                    });
                }
                if base_maj
                    && e(r1, 11) >= ACTR_T_7
                    && !maj7_ot
                    && e(r1, 10) <= 0.5 * e(r1, 11)
                    && (nratio(ChordQuality::Maj7) >= ACTR_N_7 || e(r1, 11) >= ACTR_T_7_STRONG)
                {
                    return Some(ActrRescueResult {
                        root: r1,
                        quality: ChordQuality::Maj7,
                        path: "acoustic_rescue",
                        reassign_stats: None,
                    });
                }
            }
        }

        None
    }

    /// Probabilistic pitch-class-set fusion decoder (`RFC-0013` Pillar 1) for `Standard` & `Pro`.
    /// Replaces cosine Top-2, strict third polarity, and fixed Occam exponents with:
    /// - P1.1 Pitch-class-set equivalence pooling (`aug` × 3, `sus2(r) <-> sus4(r+7)`)
    /// - P1.2 Multinomial chroma likelihood (`eps = 0.05`) + LLR veto (`-ln(0.72/0.28) / alpha`)
    /// - P1.3 Log-linear Kittler product fusion (`alpha = 4.0`, calibrated `T`)
    /// - P1.4a–c Nested-hypothesis guards (third-protection, superset presence `e_x*`, N-guard)
    /// - P1.5 Chow acceptance (`P_f >= 0.72`) + hierarchical back-off (`|S'| >= 3`) + ICE (`>= 0.62`).
    fn verify_fused(&mut self, gate_open: bool) -> TwoStageDecision {
        let peak_rms_db = self.peak_rms_db;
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

        // Step 2: Vocab-folded neural state masses (zero fixed Occam exponents)
        let mut root_masses = [0.0_f64; NUM_ROOTS];
        let mut folded = [[0.0_f64; NUM_QUALITIES]; NUM_ROOTS];
        let mut maj7_overtone = [false; NUM_ROOTS];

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
            maj7_overtone[r] = is_maj7_likely_third_overtone(&whitened_mean, r as u8);

            match self.config.vocab_mode {
                LiveVocabMode::Standard => {
                    folded[r][0] = p_maj + p_aug + 0.35 * (p_sus2 + p_sus4);
                    folded[r][1] = p_min + p_hdim7 + p_dim;
                    folded[r][2] = p_7;
                    folded[r][3] = p_maj7;
                    folded[r][4] = p_min7;
                    folded[r][10] = p_5;
                }
                LiveVocabMode::Pro | LiveVocabMode::Simple => {
                    folded[r].copy_from_slice(&mean_probs[base..base + NUM_QUALITIES]);
                }
            }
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

        let mut raw_r = r1;
        let mut raw_q = ChordQuality::Maj;
        let mut raw_p = -1.0_f64;
        for (r, row) in folded.iter().enumerate() {
            for &q in &ChordQuality::ALL {
                if !quality_allowed_in_vocab(q, self.config.vocab_mode) {
                    continue;
                }
                let p = row[q as usize];
                if p > raw_p {
                    raw_p = p;
                    raw_r = r;
                    raw_q = q;
                }
            }
        }

        let mut best_q_r1 = ChordQuality::Maj;
        let mut best_qw_r1 = -1.0_f64;
        for &q in &ChordQuality::ALL {
            if !quality_allowed_in_vocab(q, self.config.vocab_mode) {
                continue;
            }
            let qw = folded[r1][q as usize];
            if qw > best_qw_r1 {
                best_qw_r1 = qw;
                best_q_r1 = q;
            }
        }

        let p_n = mean_probs[NO_CHORD_STATE];
        let r1_consistency =
            f32::from(self.root_win_counts[r1]) / f32::from(self.accum_hops.max(1));

        // Step 3: Pitch-class-set equivalence classes (Pro: 112 classes; Standard: 72 singletons)
        let mut classes = [PcsClass {
            pcs_mask: 0,
            card: 0,
            members: [(0, ChordQuality::Maj); 3],
            member_len: 0,
            p_theta: 0.0,
            ll: 0.0,
            f_score: 0.0,
            p_f: 0.0,
        }; 112];
        let mut n_classes = 0_usize;

        for (r, row) in folded.iter().enumerate() {
            for &q in &ChordQuality::ALL {
                if !quality_allowed_in_vocab(q, self.config.vocab_mode) {
                    continue;
                }
                let mask = pcs_mask_for(r, q);
                let mut found = None;
                for (idx, cl) in classes[..n_classes].iter().enumerate() {
                    if cl.pcs_mask == mask {
                        found = Some(idx);
                        break;
                    }
                }
                let idx = match found {
                    Some(i) => i,
                    None => {
                        let i = n_classes;
                        classes[i].pcs_mask = mask;
                        classes[i].card = mask.count_ones() as usize;
                        n_classes += 1;
                        i
                    }
                };
                let cl = &mut classes[idx];
                if cl.member_len < 3 {
                    cl.members[cl.member_len] = (r, q);
                    cl.member_len += 1;
                }
                cl.p_theta += row[q as usize];
            }
        }

        let alpha = f64::from(self.config.fusion_alpha);
        let eps = f64::from(self.config.fusion_eps).clamp(1e-4, 0.5);
        let temp = f64::from(self.config.fusion_temperature).max(1e-3);
        let tau = f64::from(self.config.min_root_prob);
        let chow_odds = chow_log_odds(self.config.min_root_prob);
        let ext_thr = ext_presence_threshold(self.config.fusion_eps);

        let ln_out = (eps / 12.0).ln();
        let ot_pen_val = if self.config.vocab_mode == LiveVocabMode::Pro {
            -0.60_f64
        } else {
            -0.70_f64
        };

        let mut max_ft = f64::NEG_INFINITY;
        for cl in &mut classes[..n_classes] {
            let mu_in = (1.0 - eps) / (cl.card as f64) + eps / 12.0;
            let ln_in = mu_in.ln();
            let mut ll = 0.0_f64;
            for (pc, &c_val) in chroma_l1.iter().enumerate() {
                let w_ln = if (cl.pcs_mask & (1_u16 << pc)) != 0 {
                    ln_in
                } else {
                    ln_out
                };
                ll += f64::from(c_val) * w_ln;
            }
            cl.ll = ll;
            let mut ot_pen = 0.0_f64;
            if cl.member_len == 1 {
                let (mr, mq) = cl.members[0];
                if mq == ChordQuality::Maj7 && maj7_overtone[mr] {
                    ot_pen = ot_pen_val;
                }
            }
            cl.f_score = cl.p_theta.max(1e-12).ln() + alpha * ll + ot_pen;
            max_ft = max_ft.max(cl.f_score / temp);
        }

        let chroma_sum: f64 = chroma_l1.iter().map(|&v| f64::from(v)).sum();
        let ll_n = chroma_sum * (1.0_f64 / 12.0_f64).ln();
        let f_n = p_n.max(1e-12).ln() + alpha * ll_n;
        max_ft = max_ft.max(f_n / temp);

        let mut z_sum = ((f_n / temp) - max_ft).exp();
        for cl in &mut classes[..n_classes] {
            let ex = ((cl.f_score / temp) - max_ft).exp();
            cl.p_f = ex;
            z_sum += ex;
        }
        let inv_z = 1.0 / z_sum.max(1e-30);
        let p_f_n = ((f_n / temp) - max_ft).exp() * inv_z;
        for cl in &mut classes[..n_classes] {
            cl.p_f *= inv_z;
        }

        // Step 4: Neural argmax class S_nn + P1.4c N-Guard
        let mut s_nn_idx = 0_usize;
        let mut s_nn_p = -1.0_f64;
        for (idx, cl) in classes[..n_classes].iter().enumerate() {
            if cl.p_theta > s_nn_p {
                s_nn_p = cl.p_theta;
                s_nn_idx = idx;
            }
        }
        let m_nn = classes[s_nn_idx].pcs_mask;

        if p_n >= 0.35 || p_n >= s_nn_p {
            let code = if peak_rms_db < self.config.quiet_peak_db {
                "too_quiet"
            } else {
                "neural_uncertain"
            };
            let best_chord_post = (1.0 - p_f_n).clamp(0.0, 1.0) as f32;
            self.eval_candidate = "N".to_string();
            self.eval_p_root = p_r1 as f32;
            self.eval_margin = (p_r1 - p_r2) as f32;
            self.eval_consistency = r1_consistency;
            self.eval_chroma_sim = 0.0;
            self.eval_in_chord_energy = 0.0;
            self.eval_peak_rms_db = peak_rms_db;
            self.eval_fused_post = best_chord_post;
            self.eval_llr_margin = 0.0;
            self.clear_accumulators();
            self.cycle_hops = 0;
            self.cycle_restarts = 0;
            self.rejected_count = self.rejected_count.saturating_add(1);
            self.reject_seq = self.reject_seq.saturating_add(1);
            self.reject_code = code.to_string();
            self.verify_path = "none".to_string();
            self.quality_path = "none".to_string();
            self.last_reject_reason = format!(
                "code={code} cand=N p_r1={p_r1:.3} margin={:.3} cons={r1_consistency:.2} pn={p_n:.3} rms={peak_rms_db:.1} fpost={best_chord_post:.3} llr=0.000 src=n_guard",
                p_r1 - p_r2
            );
            self.lock_or_idle(gate_open);
            return self.build_decision(TwoStageState::RejectedUncertain, false, 0.0, gate_open);
        }

        let passes_superset_presence = |cand_mask: u16| -> bool {
            let is_strict_superset = cand_mask != m_nn && (m_nn & cand_mask) == m_nn;
            if !is_strict_superset {
                return true;
            }
            let added = cand_mask & !m_nn;
            for (pc, &c_val) in chroma_l1.iter().enumerate() {
                if (added & (1_u16 << pc)) != 0 && c_val < ext_thr {
                    return false;
                }
            }
            true
        };

        // Step 5: Candidate Source A (ACTR altered + 7th rescue, subject to P1.4b)
        let mut source_a: Option<(usize, ActrRescueResult)> = None;
        if let Some(res) = self.acoustic_quality_rescue(
            &chroma_l1,
            &whitened_mean,
            &mean_probs,
            &root_masses,
            r1,
            r2,
            best_q_r1,
            p_n,
            r1_consistency,
        ) {
            let mask = pcs_mask_for(res.root, res.quality);
            if let Some(idx) = classes[..n_classes].iter().position(|c| c.pcs_mask == mask) {
                if passes_superset_presence(mask) {
                    source_a = Some((idx, res));
                }
            }
        }

        // Step 6: Candidate Source B (Probabilistic Fusion + Hierarchical Back-off)
        let (
            cand_cls_idx,
            mut cand_root,
            mut cand_quality,
            cand_quality_path,
            reassign_stats,
            fused_post,
            direct_fusion,
            src_label,
        ) = if let Some((cls_idx, res)) = source_a {
            (
                cls_idx,
                res.root,
                res.quality,
                res.path,
                res.reassign_stats,
                classes[cls_idx].p_f,
                false,
                "actr",
            )
        } else {
            let mut best_sf_idx = s_nn_idx;
            let mut best_sf_p = -1.0_f64;
            for (idx, cl) in classes[..n_classes].iter().enumerate() {
                // P1.4a Third-Protection: `X5` subset of `S_nn` allowed iff neural log-odds <= Chow log-odds
                let is_x5_subset =
                    cl.card == 2 && cl.pcs_mask != m_nn && (cl.pcs_mask & m_nn) == cl.pcs_mask;
                if is_x5_subset && (s_nn_p.max(1e-12).ln() - cl.p_theta.max(1e-12).ln()) > chow_odds
                {
                    continue;
                }
                // P1.4b Superset Presence
                if !passes_superset_presence(cl.pcs_mask) {
                    continue;
                }
                if cl.p_f > best_sf_p {
                    best_sf_p = cl.p_f;
                    best_sf_idx = idx;
                }
            }

            let (chosen_idx, chosen_post, is_direct, src_lbl) = if best_sf_p >= tau {
                (best_sf_idx, best_sf_p, true, "fusion")
            } else {
                // Hierarchical Back-off: largest-cardinality S' subset of S_f (|S'| >= 3) with M(S') >= tau,
                // preferring same-root subsets (`mr == raw_r`) over cross-root relative triads (`G#`/`C`).
                let m_sf = classes[best_sf_idx].pcs_mask;
                let mut best_bo: Option<(usize, usize, bool, f64)> = None;
                for (j, cl_j) in classes[..n_classes].iter().enumerate() {
                    if cl_j.card < 3 || (cl_j.pcs_mask & m_sf) != cl_j.pcs_mask {
                        continue;
                    }
                    if !passes_superset_presence(cl_j.pcs_mask) {
                        continue;
                    }
                    let mut mass = 0.0_f64;
                    for cl_u in &classes[..n_classes] {
                        if (cl_j.pcs_mask & cl_u.pcs_mask) == cl_j.pcs_mask {
                            mass += cl_u.p_f;
                        }
                    }
                    if mass >= tau {
                        let same_root = cl_j.members[..cl_j.member_len]
                            .iter()
                            .any(|&(mr, _)| mr == raw_r);
                        let better = best_bo.is_none_or(|(_, bc, bsr, bm)| {
                            cl_j.card > bc
                                || (cl_j.card == bc && same_root && !bsr)
                                || (cl_j.card == bc && same_root == bsr && mass > bm + 1e-12)
                        });
                        if better {
                            best_bo = Some((j, cl_j.card, same_root, mass));
                        }
                    }
                }

                if let Some((bo_idx, _, _, bo_mass)) = best_bo {
                    (bo_idx, bo_mass, false, "backoff")
                } else {
                    // Reject immediately: fused posterior and hierarchical back-off both < tau
                    let cl = &classes[best_sf_idx];
                    let (mut br, mut bq) = cl.members[0];
                    let mut bs = f64::NEG_INFINITY;
                    for &(mr, mq) in &cl.members[..cl.member_len] {
                        let sc =
                            folded[mr][mq as usize].max(1e-12).ln() + mean_bass[mr].max(1e-12).ln();
                        if sc > bs {
                            bs = sc;
                            br = mr;
                            bq = mq;
                        }
                    }
                    let cand_sym =
                        ChordLabel::from_state(br * NUM_QUALITIES + bq as usize, Some(br as u8))
                            .to_symbol();
                    let code = if peak_rms_db < self.config.quiet_peak_db {
                        "too_quiet"
                    } else {
                        "neural_uncertain"
                    };
                    let cand_sim =
                        cosine_sim_12(&chroma_l1, &build_chord_template_l2(br as u8, bq));
                    let ice: f32 = bq
                        .intervals()
                        .iter()
                        .map(|&iv| chroma_l1[(br + usize::from(iv)) % NUM_ROOTS])
                        .sum::<f32>()
                        .clamp(0.0, 1.0);
                    self.eval_candidate = cand_sym.clone();
                    self.eval_p_root = p_r1 as f32;
                    self.eval_margin = (p_r1 - p_r2) as f32;
                    self.eval_consistency = r1_consistency;
                    self.eval_chroma_sim = cand_sim;
                    self.eval_in_chord_energy = ice;
                    self.eval_peak_rms_db = peak_rms_db;
                    self.eval_fused_post = best_sf_p.max(0.0) as f32;
                    self.eval_llr_margin = 0.0;
                    self.clear_accumulators();
                    self.cycle_hops = 0;
                    self.cycle_restarts = 0;
                    self.rejected_count = self.rejected_count.saturating_add(1);
                    self.reject_seq = self.reject_seq.saturating_add(1);
                    self.reject_code = code.to_string();
                    self.verify_path = "none".to_string();
                    self.quality_path = "none".to_string();
                    self.last_reject_reason = format!(
                            "code={code} cand={cand_sym} p_r1={p_r1:.3} margin={:.3} cons={r1_consistency:.2} pn={p_n:.3} ice={ice:.3} rms={peak_rms_db:.1} fpost={best_sf_p:.3} llr=0.000 src=fusion_low_post",
                            p_r1 - p_r2
                        );
                    self.lock_or_idle(gate_open);
                    return self.build_decision(
                        TwoStageState::RejectedUncertain,
                        false,
                        0.0,
                        gate_open,
                    );
                }
            };

            // Step 7: Root disambiguation inside equivalence class using bass head
            let cl = &classes[chosen_idx];
            let (mut br, mut bq) = cl.members[0];
            let mut bs = f64::NEG_INFINITY;
            for &(mr, mq) in &cl.members[..cl.member_len] {
                let sc = folded[mr][mq as usize].max(1e-12).ln() + mean_bass[mr].max(1e-12).ln();
                if sc > bs {
                    bs = sc;
                    br = mr;
                    bq = mq;
                }
            }

            // Step 9 quality_path classification for Source B
            let raw_mask = pcs_mask_for(raw_r, raw_q);
            let cand_mask = cl.pcs_mask;
            let qpath = if br == raw_r && bq == raw_q && raw_p >= tau {
                "neural"
            } else if br != raw_r {
                "root_reassign"
            } else if cand_mask != raw_mask && (cand_mask & raw_mask) == cand_mask {
                "triad_fallback"
            } else {
                "acoustic_rescue"
            };

            (
                chosen_idx,
                br,
                bq,
                qpath,
                None,
                chosen_post,
                is_direct,
                src_lbl,
            )
        };

        // RFC-0013 P1.1: Inside a pitch-class-set equivalence class (`aug` orbits, `sus2`/`sus4` pairs),
        // chroma likelihood is identical across every member. Under the root-position assumption,
        // `lowest_prominent_pitch_class` provides direct acoustic bass evidence; `P_bass` (`ln folded
        // + ln mean_bass`, or ACTR's root) serves as fallback when the lowest prominent pitch is not a member root.
        if classes[cand_cls_idx].member_len > 1 {
            if let Some(lp) = lowest_prominent_pitch_class(&whitened_mean) {
                let lp_idx = usize::from(lp);
                for &(mr, mq) in &classes[cand_cls_idx].members[..classes[cand_cls_idx].member_len]
                {
                    if mr == lp_idx {
                        cand_root = mr;
                        cand_quality = mq;
                        break;
                    }
                }
            }
        }

        let cand_state = cand_root * NUM_QUALITIES + cand_quality as usize;

        // Slash bass selection (identical to existing; disabled when !slash_enabled)
        let cand_bass = if !self.config.slash_enabled {
            Some(cand_root as u8)
        } else {
            let intervals = cand_quality.intervals();
            let root_score = mean_bass[cand_root]
                .ln()
                .max(mean_bass[NUM_ROOTS].ln() - 0.30);
            let mut best_b = cand_root;
            let mut best_score = root_score;
            for (b, &bp) in mean_bass[..NUM_ROOTS].iter().enumerate() {
                if b == cand_root {
                    continue;
                }
                let rel = ((b + NUM_ROOTS - cand_root) % NUM_ROOTS) as u8;
                let prior = if intervals.contains(&rel) {
                    self.config.slash_chord_tone_prior
                } else {
                    self.config.slash_non_chord_prior
                };
                let sc = bp.ln() + prior;
                if sc > best_score + self.config.min_slash_margin
                    && verify_octave_order_slash_bass(&whitened_mean, cand_root as u8, b as u8)
                {
                    best_score = sc;
                    best_b = b;
                }
            }
            Some(best_b as u8)
        };

        // Step 8: Final Gates — Class-Root Consistency/Family + P1.2 LLR Veto + ICE
        let cand_cl = &classes[cand_cls_idx];
        let mut class_roots_mask = 0_u16;
        for &(mr, _) in &cand_cl.members[..cand_cl.member_len] {
            class_roots_mask |= 1_u16 << mr;
        }
        let mut fam = 0.0_f64;
        let mut max_outside = 0.0_f64;
        let mut class_wins = 0_u32;
        for (r, &m) in root_masses.iter().enumerate() {
            if (class_roots_mask & (1_u16 << r)) != 0 {
                fam += m;
                class_wins += u32::from(self.root_win_counts[r]);
            } else if m > max_outside {
                max_outside = m;
            }
        }
        let class_cons = class_wins as f32 / f32::from(self.accum_hops.max(1));

        let (eff_p_root, eff_margin, eff_cons, neural_ok) = if let Some((ts, tm)) = reassign_stats {
            (ts, tm, class_cons.max(r1_consistency), true)
        } else if direct_fusion {
            (
                fam,
                fam - max_outside,
                class_cons,
                fused_post >= tau && class_cons >= self.config.min_frame_consistency,
            )
        } else {
            let ok = (fam as f32) >= self.config.min_root_prob
                && ((fam - max_outside) as f32) >= self.config.min_root_margin
                && class_cons >= self.config.min_frame_consistency;
            (fam, fam - max_outside, class_cons, ok)
        };

        // P1.2 LLR Veto against non-subset, non-superset competitors across all roots
        let m_cand = cand_cl.pcs_mask;
        let mut max_comp_ll = f64::NEG_INFINITY;
        for cl_u in &classes[..n_classes] {
            let m_u = cl_u.pcs_mask;
            let is_sub = (m_u & m_cand) == m_u;
            let is_sup = (m_cand & m_u) == m_cand;
            if is_sub || is_sup {
                continue;
            }
            // Exclude Power5 (`card == 2`) from vetoing `card >= 3` candidates (`P1.4a` already guards `X5`).
            if cl_u.card == 2 && cand_cl.card >= 3 {
                continue;
            }
            // Exclude lower-cardinality non-subset ghost competitors (`c.card < cand_cl.card`) whose
            // non-shared pitch classes (`m_u & !m_cand`) lack real acoustic chroma presence (`>= ext_thr`).
            if cl_u.card < cand_cl.card {
                let non_shared = m_u & !m_cand;
                let mut non_shared_energy = 0.0_f32;
                for (pc, &c_val) in chroma_l1.iter().enumerate() {
                    if (non_shared & (1_u16 << pc)) != 0 {
                        non_shared_energy += c_val;
                    }
                }
                if non_shared_energy < ext_thr {
                    continue;
                }
            }
            let mut comp_ll = cl_u.ll;
            if alpha > 1e-6 && cl_u.member_len == 1 {
                let (mr, mq) = cl_u.members[0];
                if mq == ChordQuality::Maj7 && maj7_overtone[mr] {
                    comp_ll += ot_pen_val / alpha;
                }
            }
            if comp_ll > max_comp_ll {
                max_comp_ll = comp_ll;
            }
        }
        let llr_margin = if max_comp_ll.is_finite() {
            cand_cl.ll - max_comp_ll
        } else {
            0.0
        };
        let llr_thr = if alpha > 1e-6 {
            -chow_odds / alpha
        } else {
            f64::NEG_INFINITY
        };
        let llr_ok = llr_margin >= llr_thr;

        let in_chord_energy_ratio: f32 = cand_quality
            .intervals()
            .iter()
            .map(|&iv| chroma_l1[(cand_root + usize::from(iv)) % NUM_ROOTS])
            .sum::<f32>()
            .clamp(0.0, 1.0);
        let ice_ok = in_chord_energy_ratio >= self.config.min_in_chord_energy;

        // Safe OOV `dim7` Guard (`Pro` mode only): reject 4-note symmetric diminished-7th chords
        // (`{r, r+3, r+6, r+9}`) so they never falsely latch as a truncated/wrong-root `dim` triad,
        // while keeping true 3-note `dim` (`e9 ~= 0`) and `m7b5` (`Hdim7`, `e10 >> e9`) 100% intact.
        let is_oov_dim7 =
            self.config.vocab_mode == LiveVocabMode::Pro && cand_quality == ChordQuality::Dim && {
                let e0 = chroma_l1[cand_root];
                let e3 = chroma_l1[(cand_root + 3) % NUM_ROOTS];
                let e6 = chroma_l1[(cand_root + 6) % NUM_ROOTS];
                let e9 = chroma_l1[(cand_root + 9) % NUM_ROOTS];
                let e10 = chroma_l1[(cand_root + 10) % NUM_ROOTS];
                let dim7_sum = e0 + e3 + e6 + e9;
                let dim7_min = e0.min(e3).min(e6).min(e9);
                e9 >= ACTR_T_ABSENT && dim7_min >= ACTR_T_ABSENT && dim7_sum >= 0.75 && e9 > e10
            };
        let acoustic_ok = llr_ok && ice_ok && !is_oov_dim7;
        let effective_src = if is_oov_dim7 {
            "dim7_oov_guard"
        } else {
            src_label
        };

        let cand_sim = cosine_sim_12(
            &chroma_l1,
            &build_chord_template_l2(cand_root as u8, cand_quality),
        );
        let cand_sym = ChordLabel::from_state(cand_state, cand_bass).to_symbol();

        self.eval_candidate = cand_sym.clone();
        self.eval_p_root = eff_p_root as f32;
        self.eval_margin = eff_margin as f32;
        self.eval_consistency = eff_cons;
        self.eval_chroma_sim = cand_sim;
        self.eval_in_chord_energy = in_chord_energy_ratio;
        self.eval_peak_rms_db = peak_rms_db;
        self.eval_fused_post = fused_post.clamp(0.0, 1.0) as f32;
        self.eval_llr_margin = llr_margin as f32;

        self.clear_accumulators();
        self.cycle_hops = 0;
        self.cycle_restarts = 0;

        if neural_ok && acoustic_ok {
            self.latched_state = cand_state;
            self.latched_bass = cand_bass;
            self.latched_symbol = cand_sym;
            self.latched_family = quality_family(cand_quality);
            self.latched_chroma12 = chroma_l1;
            self.verified_confidence = if src_label == "actr" {
                (eff_p_root as f32).clamp(0.0, 1.0)
            } else {
                (fused_post as f32).clamp(0.0, 1.0)
            };
            self.chroma_agreement = cand_sim;
            self.in_chord_energy_ratio = in_chord_energy_ratio;
            self.verified_count = self.verified_count.saturating_add(1);
            self.reject_code = "none".to_string();
            self.last_reject_reason = "none".to_string();
            self.verify_path = "main".to_string();
            self.quality_path = cand_quality_path.to_string();
            if gate_open {
                self.tail_peak_db = peak_rms_db;
                self.tail_min_db = peak_rms_db;
                self.tail_rebounded = false;
                self.phase = VerifierPhase::Locked {
                    verified_root: cand_root as u8,
                    diff_root_streak: 0,
                    diff_root_id: (cand_root as u8) * 3 + self.latched_family,
                    cooldown_hops: 3,
                };
            } else {
                self.phase = VerifierPhase::Idle;
            }
            self.build_decision(TwoStageState::Verified, true, 1.0, gate_open)
        } else {
            let code = if peak_rms_db < self.config.quiet_peak_db {
                "too_quiet"
            } else if neural_ok && !acoustic_ok {
                "chroma_mismatch"
            } else {
                "neural_uncertain"
            };
            self.rejected_count = self.rejected_count.saturating_add(1);
            self.reject_seq = self.reject_seq.saturating_add(1);
            self.reject_code = code.to_string();
            self.verify_path = "none".to_string();
            self.quality_path = "none".to_string();
            self.last_reject_reason = format!(
                "code={code} cand={cand_sym} p_r1={eff_p_root:.3} margin={eff_margin:.3} cons={eff_cons:.2} pn={p_n:.3} n_ok={neural_ok} llr_ok={llr_ok} ice={in_chord_energy_ratio:.3} rms={peak_rms_db:.1} qpath={cand_quality_path} fpost={fused_post:.3} llr={llr_margin:.3} src={effective_src}"
            );
            self.lock_or_idle(gate_open);
            self.build_decision(TwoStageState::RejectedUncertain, false, 0.0, gate_open)
        }
    }

    fn verify_accumulated_window(&mut self, gate_open: bool) -> TwoStageDecision {
        if self.weight_sum <= 1e-12 || self.accum_hops == 0 {
            self.clear_accumulators();
            self.cycle_hops = 0;
            self.cycle_restarts = 0;
            self.verify_path = "none".to_string();
            self.quality_path = "none".to_string();
            self.eval_fused_post = 0.0;
            self.eval_llr_margin = 0.0;
            self.lock_or_idle(gate_open);
            return self.build_decision(TwoStageState::Idle, false, 0.0, gate_open);
        }

        if self.config.vocab_mode != LiveVocabMode::Simple {
            return self.verify_fused(gate_open);
        }

        let peak_rms_db = self.peak_rms_db;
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
        let neural_quality = ChordQuality::from_index(best_q).unwrap_or(ChordQuality::Maj);
        let p_n = mean_probs[NO_CHORD_STATE];
        let consistency = f32::from(self.root_win_counts[r1]) / f32::from(self.accum_hops.max(1));

        // Simple-mode Power5 acoustic third-protection (`RFC-0015`):
        // A 5/6-string acoustic triad doubles Root + 5th on 4 strings, so models with strong
        // `Power5` recall (`v1.3-AcousticPro`) can transiently favor `X5` during detuned/soft
        // early sustain even while the 3rd string rings clearly in `1.0x` CQT-chroma.
        // Upgrade `Power5` -> `Maj`/`Min` iff one 3rd is acoustically prominent (`>= ACTR_T_PRESENT`,
        // `>= 2x` opposite 3rd) and corroborated by neural triad mass (`>= 0.05 * p_r1`) or strong
        // chroma (`>= 0.09`), while keeping genuine 2-PC power chords (`E5`/`A5`) intact.
        let (cand_root, cand_quality, cand_quality_path) = if neural_quality == ChordQuality::Power5
        {
            let e_maj3 = chroma_l1[(r1 + 4) % NUM_ROOTS];
            let e_min3 = chroma_l1[(r1 + 3) % NUM_ROOTS];
            let w_maj = qual_weights_by_root[r1][ChordQuality::Maj as usize];
            let w_min = qual_weights_by_root[r1][ChordQuality::Min as usize];
            let rm = p_r1.max(1e-9);
            let strong_r1 = (p_r1 as f32) >= self.config.relaxed_min_root_prob
                && consistency >= self.config.relaxed_min_consistency;
            let third_floor = if strong_r1 {
                ACTR_T_ABSENT
            } else {
                ACTR_T_PRESENT
            };
            let maj3_clear = e_maj3 >= third_floor
                && e_maj3 >= 2.0 * e_min3
                && (w_maj >= 0.05 * rm || e_maj3 >= 0.09);
            let min3_clear = e_min3 >= third_floor
                && e_min3 >= 2.0 * e_maj3
                && (w_min >= 0.05 * rm || e_min3 >= 0.09);
            if min3_clear {
                (r1, ChordQuality::Min, "acoustic_rescue")
            } else if maj3_clear {
                (r1, ChordQuality::Maj, "acoustic_rescue")
            } else {
                (r1, neural_quality, "neural")
            }
        } else {
            (r1, neural_quality, "neural")
        };
        let cand_state = cand_root * NUM_QUALITIES + cand_quality as usize;
        let (eff_p_root, eff_margin) = (p_r1, p_r1 - p_r2);

        let main_neural_ok = (p_r1 as f32) >= self.config.min_root_prob
            && ((p_r1 - p_r2) as f32) >= self.config.min_root_margin
            && consistency >= self.config.min_frame_consistency
            && p_n < 0.35;

        // Strict slash verification (disabled in `Simple` or when `!slash_enabled`; heavily gated + octave-order otherwise)
        let cand_bass =
            if self.config.vocab_mode == LiveVocabMode::Simple || !self.config.slash_enabled {
                Some(cand_root as u8)
            } else {
                let intervals = cand_quality.intervals();
                let root_score = mean_bass[cand_root]
                    .ln()
                    .max(mean_bass[NUM_ROOTS].ln() - 0.30);
                let mut best_b = cand_root;
                let mut best_score = root_score;
                for (b, &bp) in mean_bass[..NUM_ROOTS].iter().enumerate() {
                    if b == cand_root {
                        continue;
                    }
                    let rel = ((b + NUM_ROOTS - cand_root) % NUM_ROOTS) as u8;
                    let prior = if intervals.contains(&rel) {
                        self.config.slash_chord_tone_prior
                    } else {
                        self.config.slash_non_chord_prior
                    };
                    let sc = bp.ln() + prior;
                    if sc > best_score + self.config.min_slash_margin
                        && verify_octave_order_slash_bass(&whitened_mean, cand_root as u8, b as u8)
                    {
                        best_score = sc;
                        best_b = b;
                    }
                }
                Some(best_b as u8)
            };

        // Stage 2b: Acoustic 12-bin CQT-Chroma Cross-Verification
        let mut top1_sim = 0.0_f32;
        let mut top1_name = String::new();
        let mut top2_sim = 0.0_f32;
        let mut top2_name = String::new();
        let mut top1_comp_sim = 0.0_f32;
        let mut top2_comp_sim = 0.0_f32;
        let mut cand_sim = 0.0_f32;
        let cand_ivs = cand_quality.intervals();

        for rr in 0..NUM_ROOTS {
            for &qq in &ChordQuality::ALL {
                if !quality_allowed_in_vocab(qq, self.config.vocab_mode) {
                    continue;
                }
                let tpl = build_chord_template_l2(rr as u8, qq);
                let sim = cosine_sim_12(&chroma_l1, &tpl);
                if rr == cand_root && qq == cand_quality {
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
                let is_same_root_subset = rr == cand_root
                    && qq != cand_quality
                    && qq.intervals().iter().all(|iv| cand_ivs.contains(iv));
                if !is_same_root_subset {
                    if sim > top1_comp_sim {
                        top2_comp_sim = top1_comp_sim;
                        top1_comp_sim = sim;
                    } else if sim > top2_comp_sim {
                        top2_comp_sim = sim;
                    }
                }
            }
        }

        let in_chord_energy_ratio: f32 = cand_quality
            .intervals()
            .iter()
            .map(|&iv| chroma_l1[(cand_root + usize::from(iv)) % NUM_ROOTS])
            .sum::<f32>()
            .clamp(0.0, 1.0);

        let (rank_top1, rank_top2) =
            if matches!(cand_quality_path, "acoustic_rescue" | "root_reassign") {
                (top1_comp_sim, top2_comp_sim)
            } else {
                (top1_sim, top2_sim)
            };
        let chroma_rank_ok = cand_sim >= rank_top2 - 1e-6
            || (rank_top1 - cand_sim) <= self.config.max_chroma_gap_from_top1;
        let strong_neural = (eff_p_root as f32) >= self.config.relaxed_min_root_prob
            && consistency >= self.config.relaxed_min_consistency;

        let third_polarity_ok = match cand_quality {
            ChordQuality::Maj | ChordQuality::Dom7 | ChordQuality::Maj7 | ChordQuality::Aug => {
                let e_maj3 = chroma_l1[(cand_root + 4) % NUM_ROOTS];
                let e_min3 = chroma_l1[(cand_root + 3) % NUM_ROOTS];
                let strict_ok = e_maj3 >= 0.06 && e_maj3 >= e_min3 * 0.80;
                let weak_uncontradicted_ok =
                    strong_neural && chroma_rank_ok && e_maj3 >= 0.015 && e_min3 <= 0.5 * e_maj3;
                strict_ok || weak_uncontradicted_ok
            }
            ChordQuality::Min | ChordQuality::Min7 | ChordQuality::Dim | ChordQuality::Hdim7 => {
                let e_min3 = chroma_l1[(cand_root + 3) % NUM_ROOTS];
                let e_maj3 = chroma_l1[(cand_root + 4) % NUM_ROOTS];
                let strict_ok = e_min3 >= 0.06 && e_min3 >= e_maj3 * 0.80;
                let weak_uncontradicted_ok =
                    strong_neural && chroma_rank_ok && e_min3 >= 0.015 && e_maj3 <= 0.5 * e_min3;
                strict_ok || weak_uncontradicted_ok
            }
            ChordQuality::Power5 => {
                let e_r5 = chroma_l1[cand_root] + chroma_l1[(cand_root + 7) % NUM_ROOTS];
                e_r5 >= 0.55
            }
            ChordQuality::Sus2 | ChordQuality::Sus4 => true,
        };

        let strong_neural_relaxed = strong_neural
            && third_polarity_ok
            && chroma_rank_ok
            && chroma_l1[cand_root] >= self.config.relaxed_min_root_chroma;
        let ice_threshold = if strong_neural_relaxed {
            self.config.relaxed_min_in_chord_energy
        } else {
            self.config.min_in_chord_energy
        };
        let acoustic_ok =
            chroma_rank_ok && in_chord_energy_ratio >= ice_threshold && third_polarity_ok;

        let cand_is_top1 = cand_sim >= top1_sim - 1e-6;
        let corridor_ok = !main_neural_ok
            && (p_r1 as f32) >= self.config.corridor_min_root_prob
            && p_n < 0.35
            && consistency >= self.config.corridor_min_consistency
            && ((p_r1 - p_r2) as f32) >= self.config.corridor_min_margin
            && cand_is_top1
            && cand_sim >= self.config.corridor_min_chroma_sim
            && in_chord_energy_ratio >= self.config.corridor_min_in_chord_energy
            && third_polarity_ok;
        let neural_ok = main_neural_ok || corridor_ok;

        let cand_sym = ChordLabel::from_state(cand_state, cand_bass).to_symbol();
        self.eval_candidate = cand_sym.clone();
        self.eval_p_root = eff_p_root as f32;
        self.eval_margin = eff_margin as f32;
        self.eval_consistency = consistency;
        self.eval_chroma_sim = cand_sim;
        self.eval_in_chord_energy = in_chord_energy_ratio;
        self.eval_peak_rms_db = peak_rms_db;
        self.eval_fused_post = 0.0;
        self.eval_llr_margin = 0.0;

        self.clear_accumulators();
        self.cycle_hops = 0;
        self.cycle_restarts = 0;

        if neural_ok && acoustic_ok {
            self.latched_state = cand_state;
            self.latched_bass = cand_bass;
            self.latched_symbol = cand_sym;
            self.latched_family = quality_family(cand_quality);
            self.latched_chroma12 = chroma_l1;
            self.verified_confidence = (eff_p_root as f32).clamp(0.0, 1.0);
            self.chroma_agreement = cand_sim;
            self.in_chord_energy_ratio = in_chord_energy_ratio;
            self.verified_count = self.verified_count.saturating_add(1);
            self.reject_code = "none".to_string();
            self.last_reject_reason = "none".to_string();
            self.verify_path = if corridor_ok {
                "corridor".to_string()
            } else {
                "main".to_string()
            };
            self.quality_path = cand_quality_path.to_string();
            if gate_open {
                self.tail_peak_db = peak_rms_db;
                self.tail_min_db = peak_rms_db;
                self.tail_rebounded = false;
                self.phase = VerifierPhase::Locked {
                    verified_root: cand_root as u8,
                    diff_root_streak: 0,
                    diff_root_id: (cand_root as u8) * 3 + self.latched_family,
                    cooldown_hops: 3,
                };
            } else {
                self.phase = VerifierPhase::Idle;
            }
            self.build_decision(TwoStageState::Verified, true, 1.0, gate_open)
        } else {
            let code = if peak_rms_db < self.config.quiet_peak_db {
                "too_quiet"
            } else if neural_ok && !third_polarity_ok {
                "polarity_conflict"
            } else if neural_ok && !acoustic_ok {
                "chroma_mismatch"
            } else {
                "neural_uncertain"
            };
            self.rejected_count = self.rejected_count.saturating_add(1);
            self.reject_seq = self.reject_seq.saturating_add(1);
            self.reject_code = code.to_string();
            self.verify_path = "none".to_string();
            self.quality_path = "none".to_string();
            self.last_reject_reason = format!(
                "code={code} cand={cand_sym} p_r1={eff_p_root:.3} margin={eff_margin:.3} cons={consistency:.2} pn={p_n:.3} n_ok={neural_ok} rank_ok={chroma_rank_ok} sim={cand_sim:.3} top1={top1_name}:{top1_sim:.3} top2={top2_name}:{top2_sim:.3} ice={in_chord_energy_ratio:.3} thr={ice_threshold:.2} pol={third_polarity_ok} rms={peak_rms_db:.1} path=none qpath={cand_quality_path} corridor={corridor_ok}"
            );
            self.lock_or_idle(gate_open);
            self.build_decision(TwoStageState::RejectedUncertain, false, 0.0, gate_open)
        }
    }

    fn update_onset_history(
        &mut self,
        gate_open: bool,
        rms_db: f32,
        positive_flux: f32,
    ) -> (bool, bool) {
        let d1 = rms_db - self.prev_rms_db;
        let d2 = rms_db - self.prev2_rms_db;
        let refractory_ok = self.hops_since_onset >= self.config.onset_refractory_hops;
        let raw_onset = gate_open
            && self.prev_gate_open
            && (d1 >= self.config.onset_rms_jump_db
                || (d1 >= 1.5 && d2 >= self.config.onset_rms_jump_db)
                || (positive_flux >= self.config.onset_flux_threshold && d1 >= 2.2));
        let strum_jump = raw_onset && refractory_ok;
        let soft_rise = gate_open
            && self.prev_gate_open
            && !strum_jump
            && refractory_ok
            && d1 >= self.config.soft_onset_rms_db;
        if (gate_open && !self.prev_gate_open) || strum_jump {
            self.hops_since_onset = 0;
        } else {
            self.hops_since_onset = self.hops_since_onset.saturating_add(1);
        }
        self.prev2_rms_db = self.prev_rms_db;
        self.prev_rms_db = rms_db;
        self.prev_gate_open = gate_open;
        (strum_jump, soft_rise)
    }

    fn handle_gate_closed(&mut self) -> TwoStageDecision {
        match self.phase {
            VerifierPhase::Accumulating if self.accum_hops >= self.config.min_window_hops => {
                self.verify_accumulated_window(false)
            }
            VerifierPhase::Accumulating if self.accum_hops >= 2 => {
                self.reject_too_short(false, TwoStageState::Idle)
            }
            VerifierPhase::Accumulating | VerifierPhase::SkippingAttack { .. } => {
                self.clear_accumulators();
                self.cycle_hops = 0;
                self.cycle_restarts = 0;
                self.verify_path = "none".to_string();
                self.quality_path = "none".to_string();
                self.phase = VerifierPhase::Idle;
                self.build_decision(TwoStageState::Idle, false, 0.0, false)
            }
            VerifierPhase::Locked { .. } | VerifierPhase::Idle => {
                self.cycle_hops = 0;
                self.cycle_restarts = 0;
                self.verify_path = "none".to_string();
                self.quality_path = "none".to_string();
                self.phase = VerifierPhase::Idle;
                self.build_decision(TwoStageState::Idle, false, 0.0, false)
            }
        }
    }

    fn check_analyzing_watchdog(&mut self, decision: TwoStageDecision) -> TwoStageDecision {
        if matches!(
            self.phase,
            VerifierPhase::SkippingAttack { .. } | VerifierPhase::Accumulating
        ) && decision.stage_state == TwoStageState::Analyzing
            && self.cycle_hops >= self.config.max_analyzing_hops
        {
            self.watchdog_count = self.watchdog_count.saturating_add(1);
            if self.accum_hops >= self.config.min_window_hops {
                return self.verify_accumulated_window(true);
            }
            return self.reject_too_short(true, TwoStageState::RejectedUncertain);
        }
        decision
    }

    /// Advances cycle bookkeeping & watchdog on coalesced intermediate hops where ONNX inference was skipped.
    pub fn observe_skipped_hop(&mut self, gate_open: bool, rms_db: f32) -> TwoStageDecision {
        let _ = self.update_onset_history(gate_open, rms_db, 0.0);
        self.boundary_streak = 0;
        self.boundary_peak = 0.0;
        if !gate_open {
            return self.handle_gate_closed();
        }
        match self.phase {
            VerifierPhase::SkippingAttack { remaining } => {
                self.cycle_hops = self.cycle_hops.saturating_add(1);
                if remaining <= 1 {
                    self.phase = VerifierPhase::Accumulating;
                } else {
                    self.phase = VerifierPhase::SkippingAttack {
                        remaining: remaining - 1,
                    };
                }
                let prog = f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                let dec = self.build_decision(TwoStageState::Analyzing, false, prog, true);
                self.check_analyzing_watchdog(dec)
            }
            VerifierPhase::Accumulating => {
                self.cycle_hops = self.cycle_hops.saturating_add(1);
                let prog = f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                let dec = self.build_decision(TwoStageState::Analyzing, false, prog, true);
                self.check_analyzing_watchdog(dec)
            }
            VerifierPhase::Locked { .. } => {
                self.build_decision(TwoStageState::Verified, false, 1.0, true)
            }
            VerifierPhase::Idle => self.build_decision(TwoStageState::Idle, false, 0.0, true),
        }
    }

    /// Processes one causal hop (`46.44 ms`) through the self-healing Stage 1 / Stage 2 state machine.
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
        self.step_with_boundary(
            probs133,
            bass_probs,
            raw_log_cqt_1x,
            gate_open,
            rms_db,
            harmonicity,
            positive_flux,
            0.0,
        )
    }

    /// Processes one causal hop (`46.44 ms`) with calibrated ONNX `boundary_prob` awareness (Stage 06N).
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_boundary(
        &mut self,
        probs133: &[f32; NUM_CHORD_STATES],
        bass_probs: &[f32; NUM_BASS_CLASSES],
        raw_log_cqt_1x: &[f32; NUM_CQT_BINS],
        gate_open: bool,
        rms_db: f32,
        harmonicity: f32,
        positive_flux: f32,
        boundary_prob: f32,
    ) -> TwoStageDecision {
        let bnd = if boundary_prob.is_finite() {
            boundary_prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let prev1_rms = self.prev_rms_db;
        let prev2_rms = self.prev2_rms_db;
        let (strum_jump, soft_rise) = self.update_onset_history(gate_open, rms_db, positive_flux);

        if !gate_open {
            return self.handle_gate_closed();
        }

        // Gate is OPEN
        match self.phase {
            VerifierPhase::Idle => {
                self.start_attack_cycle(rms_db, "gate_open");
                if self.config.skip_attack_hops == 0 {
                    self.accumulate_hop(probs133, bass_probs, raw_log_cqt_1x, rms_db, harmonicity);
                }
                let prog = f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                let dec = self.build_decision(TwoStageState::Analyzing, false, prog, true);
                self.check_analyzing_watchdog(dec)
            }
            VerifierPhase::SkippingAttack { remaining } => {
                self.cycle_hops = self.cycle_hops.saturating_add(1);
                self.peak_rms_db = self.peak_rms_db.max(rms_db);
                if strum_jump {
                    self.phase = match self.config.skip_attack_hops {
                        0 | 1 => VerifierPhase::Accumulating,
                        k => VerifierPhase::SkippingAttack { remaining: k - 1 },
                    };
                } else if remaining <= 1 {
                    self.phase = VerifierPhase::Accumulating;
                } else {
                    self.phase = VerifierPhase::SkippingAttack {
                        remaining: remaining - 1,
                    };
                }
                let prog = f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                let dec = self.build_decision(TwoStageState::Analyzing, false, prog, true);
                self.check_analyzing_watchdog(dec)
            }
            VerifierPhase::Accumulating => {
                let sum_p_acc: f32 = probs133.iter().map(|&v| v.max(0.0)).sum();
                let p_n_acc = if sum_p_acc > 1e-12 {
                    probs133[NO_CHORD_STATE].max(0.0) / sum_p_acc
                } else {
                    1.0
                };
                let boundary_flush = bnd >= 0.50
                    && self.accum_hops >= 1
                    && self.accum_hops < self.config.min_window_hops
                    && self.hops_since_onset >= self.config.onset_refractory_hops.max(3)
                    && p_n_acc < 0.35
                    && harmonicity >= 0.65;
                if strum_jump || soft_rise || boundary_flush {
                    if soft_rise || boundary_flush {
                        self.hops_since_onset = 0;
                    }
                    let (hop_root, _, _) = dominant_root_and_family(probs133);
                    let lead_root = self.leading_accumulated_root();
                    // Only preserve accumulated frames for a same-chord re-strum when NOT
                    // contradicted by a strong neural chord-boundary probability (`bnd < 0.50`).
                    if !boundary_flush && bnd < 0.50 && lead_root == Some(hop_root) {
                        // Same chord re-strummed: preserve valid sustain frames & skip pick attack
                        self.cycle_hops = self.cycle_hops.saturating_add(1);
                        self.peak_rms_db = self.peak_rms_db.max(rms_db);
                        self.phase = match self.config.skip_attack_hops {
                            0 | 1 => VerifierPhase::Accumulating,
                            k => VerifierPhase::SkippingAttack { remaining: k - 1 },
                        };
                        let prog =
                            f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                        let dec = self.build_decision(TwoStageState::Analyzing, false, prog, true);
                        return self.check_analyzing_watchdog(dec);
                    }
                    if self.accum_hops >= self.config.min_window_hops {
                        let dec = self.verify_accumulated_window(true);
                        self.start_attack_cycle(
                            rms_db,
                            if strum_jump || soft_rise {
                                "onset"
                            } else {
                                "boundary"
                            },
                        );
                        return dec;
                    }
                    // Messy mid-transition onset or chord boundary before minimum window: flush
                    // polluted prior-chord buffers while preserving `cycle_hops` for watchdog safety.
                    let next_chops = self.cycle_hops.saturating_add(1);
                    let next_restarts = self.cycle_restarts.saturating_add(1);
                    self.clear_accumulators();
                    self.peak_rms_db = rms_db;
                    self.cycle_hops = next_chops;
                    self.cycle_restarts = next_restarts;
                    self.last_rearm = if strum_jump || soft_rise {
                        "onset".to_string()
                    } else {
                        "boundary".to_string()
                    };
                    self.phase = match self.config.skip_attack_hops {
                        0 | 1 => VerifierPhase::Accumulating,
                        k => VerifierPhase::SkippingAttack { remaining: k - 1 },
                    };
                    let dec = self.build_decision(TwoStageState::Analyzing, false, 0.0, true);
                    return self.check_analyzing_watchdog(dec);
                }

                self.cycle_hops = self.cycle_hops.saturating_add(1);
                self.accumulate_hop(probs133, bass_probs, raw_log_cqt_1x, rms_db, harmonicity);
                let early_decay = self.accum_hops >= self.config.min_window_hops
                    && (self.peak_rms_db - rms_db) >= self.config.early_decay_drop_db;
                if self.accum_hops >= self.config.window_hops || early_decay {
                    self.verify_accumulated_window(true)
                } else {
                    let prog =
                        f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                    let dec = self.build_decision(TwoStageState::Analyzing, false, prog, true);
                    self.check_analyzing_watchdog(dec)
                }
            }
            VerifierPhase::Locked {
                verified_root,
                diff_root_streak,
                diff_root_id,
                cooldown_hops,
            } => {
                let next_cd = cooldown_hops.saturating_sub(1);
                // Anti-phantom decay-tail guard (`RFC-0013` + Stage 06N deep-tail ripple guard):
                // applies strictly to the uninterrupted decay of the chord that was just locked.
                // Within `4.5 dB` of `tail_peak_db`, a `+1.0 dB` rebound still clears `decay_tail`
                // so soft legato plucks re-arm cleanly; deeper than `4.5 dB` below peak, require a
                // `+2.0 dB` rebound so comb-reverb decay ripples (`+1.08 dB`) never unlock `decay_tail`.
                if self.tail_peak_db <= -95.0 {
                    self.tail_peak_db = rms_db;
                    self.tail_min_db = rms_db;
                }
                let rebound_thresh_db = if self.tail_min_db < self.tail_peak_db - TAIL_DEEP_DEPTH_DB
                {
                    TAIL_DEEP_REBOUND_DB
                } else {
                    TAIL_REBOUND_DB
                };
                let rebound = rms_db > self.tail_min_db + rebound_thresh_db
                    || positive_flux >= 0.5 * self.config.onset_flux_threshold;
                if rebound {
                    self.tail_rebounded = true;
                } else {
                    self.tail_min_db = self.tail_min_db.min(rms_db);
                }
                let monotonic_drop = rms_db < prev1_rms - 0.05 && prev1_rms < prev2_rms - 0.05;
                let decay_tail = !self.tail_rebounded
                    && (rms_db <= self.tail_peak_db - TAIL_DROP_DB || monotonic_drop);

                let (hop_r, hop_r_mass, hop_family) = dominant_root_and_family(probs133);
                let sum_p_lock: f32 = probs133.iter().map(|&v| v.max(0.0)).sum();
                let p_n = if sum_p_lock > 1e-12 {
                    probs133[NO_CHORD_STATE].max(0.0) / sum_p_lock
                } else {
                    1.0
                };
                let same_root_diff_family = (hop_r as u8) == verified_root
                    && hop_family != self.latched_family
                    && hop_family != 2
                    && self.latched_family != 2;

                // Same-root quality shift (`C -> Cmaj7`, `G -> Gsus4`, `D -> Dsus4 -> Dsus2`) in
                // `Standard`/`Pro` only: requires strong neural quality margin AND direct acoustic
                // chroma corroboration aligned with `ext_presence_threshold(eps)` + Maj7 overtone
                // guard so steady triads / `D@-9 dB` tails never flicker.
                let mut same_root_diff_quality = false;
                let mut hop_best_q = ChordQuality::Maj;
                if self.config.vocab_mode != LiveVocabMode::Simple
                    && (hop_r as u8) == verified_root
                    && !same_root_diff_family
                    && p_n < 0.35
                    && hop_r_mass >= self.config.rearm_min_root_mass
                {
                    if let Some((latched_r, latched_q)) = decode_chord_state(self.latched_state) {
                        if latched_r == verified_root && latched_q != ChordQuality::Power5 {
                            let (best_q, best_q_p, inv_p) = dominant_allowed_quality_for_root(
                                probs133,
                                hop_r,
                                self.config.vocab_mode,
                            );
                            let latched_q_p =
                                probs133[hop_r * NUM_QUALITIES + (latched_q as usize)].max(0.0)
                                    * inv_p;
                            if best_q != latched_q
                                && best_q != ChordQuality::Power5
                                && best_q_p >= 0.40
                                && best_q_p >= latched_q_p + 0.15
                            {
                                let chroma_hop = extract_cqt_chroma_12(raw_log_cqt_1x);
                                let ext_thr = ext_presence_threshold(self.config.fusion_eps);
                                let m_new = pcs_mask_for(hop_r, best_q);
                                let m_old = pcs_mask_for(hop_r, latched_q);
                                let added = m_new & !m_old;
                                let removed = m_old & !m_new;
                                let acoustic_confirms = if added != 0 {
                                    let mut all_added_present = true;
                                    let mut added_sum = 0.0_f32;
                                    for (pc, &c_val) in chroma_hop.iter().enumerate() {
                                        if (added & (1_u16 << pc)) != 0 {
                                            let jumped_since_lock = self.tail_rebounded
                                                || c_val
                                                    >= self.latched_chroma12[pc]
                                                        + SAME_ROOT_QUAL_CHROMA_DELTA;
                                            if c_val < ext_thr || !jumped_since_lock {
                                                all_added_present = false;
                                                break;
                                            }
                                            added_sum += c_val;
                                        }
                                    }
                                    let mut removed_sum = 0.0_f32;
                                    for (pc, &c_val) in chroma_hop.iter().enumerate() {
                                        if (removed & (1_u16 << pc)) != 0 {
                                            removed_sum += c_val;
                                        }
                                    }
                                    all_added_present && added_sum > removed_sum
                                } else if removed != 0 {
                                    let mut all_removed_absent = true;
                                    for (pc, &c_val) in chroma_hop.iter().enumerate() {
                                        if (removed & (1_u16 << pc)) != 0 {
                                            let dropped_since_lock = self.tail_rebounded
                                                || self.latched_chroma12[pc]
                                                    >= c_val + SAME_ROOT_QUAL_CHROMA_DELTA;
                                            if c_val >= ext_thr || !dropped_since_lock {
                                                all_removed_absent = false;
                                                break;
                                            }
                                        }
                                    }
                                    all_removed_absent
                                } else {
                                    false
                                };
                                let maj7_ot_block = best_q == ChordQuality::Maj7
                                    && latched_q == ChordQuality::Maj
                                    && is_maj7_likely_third_overtone(
                                        &compute_whitened_cqt_1x(raw_log_cqt_1x),
                                        verified_root,
                                    );
                                if acoustic_confirms && !maj7_ot_block {
                                    same_root_diff_quality = true;
                                    hop_best_q = best_q;
                                }
                            }
                        }
                    }
                }

                let trigger_soft_onset = cooldown_hops == 0
                    && !strum_jump
                    && soft_rise
                    && (hop_r as u8) != verified_root
                    && hop_r_mass >= self.config.rearm_min_root_mass;
                if (cooldown_hops == 0 && strum_jump) || trigger_soft_onset {
                    if trigger_soft_onset {
                        self.hops_since_onset = 0;
                    }
                    self.start_attack_cycle(rms_db, "onset");
                    if self.config.skip_attack_hops == 0 {
                        self.accumulate_hop(
                            probs133,
                            bass_probs,
                            raw_log_cqt_1x,
                            rms_db,
                            harmonicity,
                        );
                    }
                    let prog =
                        f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                    let dec = self.build_decision(TwoStageState::Analyzing, false, prog, true);
                    return self.check_analyzing_watchdog(dec);
                }

                // Calibrated ONNX `boundary_prob` re-arm (Stage 06N): catches loud-tail chord
                // changes & same-root legato extensions where ringing tails compress `d1` & flux,
                // while guarding against single-frame spikes, percussive knocks, & deep decay tails.
                if cooldown_hops == 0
                    && bnd >= 0.35
                    && p_n < 0.35
                    && rms_db > -44.0
                    && harmonicity >= 0.75
                {
                    self.boundary_streak = self.boundary_streak.saturating_add(1);
                    self.boundary_peak = self.boundary_peak.max(bnd);
                } else {
                    self.boundary_streak = 0;
                    self.boundary_peak = 0.0;
                }
                let d1_lock = rms_db - prev1_rms;
                let boundary_tail_ok = !decay_tail
                    || (rms_db >= self.tail_peak_db - 4.0
                        && (bnd >= 0.55 || positive_flux >= 0.12 || d1_lock >= 0.3));
                let boundary_active = cooldown_hops == 0
                    && p_n < 0.35
                    && rms_db > -44.0
                    && harmonicity >= 0.75
                    && boundary_tail_ok;
                let chord_diverged = ((hop_r as u8) != verified_root
                    && hop_r_mass >= self.config.rearm_min_root_mass)
                    || same_root_diff_family
                    || same_root_diff_quality;
                let trigger_boundary = boundary_active
                    && (bnd >= 0.55
                        || (self.boundary_streak >= 2 && self.boundary_peak >= 0.38)
                        || (bnd >= 0.38 && chord_diverged));
                if trigger_boundary {
                    self.hops_since_onset = 0;
                    self.start_attack_cycle(rms_db, "boundary");
                    if self.config.skip_attack_hops == 0 {
                        self.accumulate_hop(
                            probs133,
                            bass_probs,
                            raw_log_cqt_1x,
                            rms_db,
                            harmonicity,
                        );
                    }
                    let prog =
                        f32::from(self.accum_hops) / f32::from(self.config.window_hops.max(1));
                    let dec = self.build_decision(TwoStageState::Analyzing, false, prog, true);
                    return self.check_analyzing_watchdog(dec);
                }

                // Divergence re-arm (legato root, non-power polarity, or corroborated same-root quality change).
                // For non-boundary, non-rebound same-root quality divergence, also require a non-decaying
                // shallow envelope (`> tail_peak_db - 1.5 dB`) so a single decaying strum (`Am -> Am7`)
                // never double-emits after `triad_fallback`.
                let same_root_qual_div_ok = same_root_diff_quality
                    && (self.tail_rebounded
                        || (!monotonic_drop
                            && rms_db > self.tail_peak_db - SAME_ROOT_QUAL_DECAY_DB));
                let qualifies = !decay_tail
                    && p_n < 0.35
                    && hop_r_mass >= self.config.rearm_min_root_mass
                    && ((hop_r as u8) != verified_root
                        || same_root_diff_family
                        || same_root_qual_div_ok);

                if next_cd == 0 && qualifies {
                    let key = if (hop_r as u8) == verified_root
                        && !same_root_diff_family
                        && same_root_diff_quality
                    {
                        128_u8 + (hop_best_q as u8)
                    } else {
                        (hop_r as u8) * 3 + hop_family
                    };
                    let new_streak = if diff_root_streak == 0 || key != diff_root_id {
                        1
                    } else {
                        diff_root_streak.saturating_add(1)
                    };
                    if new_streak >= self.config.rearm_stable_root_hops {
                        self.clear_accumulators();
                        self.peak_rms_db = rms_db;
                        self.cycle_hops = 1;
                        self.cycle_restarts = 0;
                        self.last_rearm = "divergence".to_string();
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
                        let dec = self.build_decision(TwoStageState::Analyzing, false, prog, true);
                        return self.check_analyzing_watchdog(dec);
                    }
                    self.phase = VerifierPhase::Locked {
                        verified_root,
                        diff_root_streak: new_streak,
                        diff_root_id: key,
                        cooldown_hops: next_cd,
                    };
                } else {
                    let decayed = if next_cd == 0 {
                        diff_root_streak.saturating_sub(1)
                    } else {
                        0
                    };
                    self.phase = VerifierPhase::Locked {
                        verified_root,
                        diff_root_streak: decayed,
                        diff_root_id,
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
        cfg.slash_enabled = true;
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

    fn make_probs_mix(entries: &[(usize, f32)]) -> [f32; NUM_CHORD_STATES] {
        let mut p = [1e-4_f32; NUM_CHORD_STATES];
        let mut used = 0.0_f32;
        for &(st, mass) in entries {
            p[st] = mass;
            used += mass;
        }
        p[NO_CHORD_STATE] = (1.0 - used).max(0.01);
        let sum: f32 = p.iter().sum();
        for v in &mut p {
            *v /= sum;
        }
        p
    }

    fn make_c_maj_cqt() -> [f32; NUM_CQT_BINS] {
        make_cqt_from_notes(&[(0, 0, 1.9), (4, 1, 1.7), (7, 1, 1.5), (0, 1, 1.6)])
    }

    fn make_a_min_cqt() -> [f32; NUM_CQT_BINS] {
        make_cqt_from_notes(&[
            (9, 0, 1.9),
            (4, 1, 1.6),
            (9, 1, 1.8),
            (0, 2, 1.8),
            (4, 2, 1.5),
        ])
    }

    #[test]
    fn test_06i_fast_strum_every_6_hops_never_stalls() {
        let mut verifier = TwoStageChordVerifier::default();
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.88, 7, 0.04);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();

        let mut rms = -34.0_f32;
        let mut verified_by_20 = 0_u32;
        let mut cur_consec_analyzing = 0_usize;
        let mut max_consec_analyzing = 0_usize;
        let mut last = None;

        for hop in 0..40_usize {
            if hop > 0 {
                if hop.is_multiple_of(6) {
                    rms = (rms + 7.0).min(-12.0);
                } else {
                    rms -= 0.6;
                }
            }
            let dec = verifier.step(&c_probs, &bass_c, &c_cqt, true, rms, 1.7, 0.25);
            if dec.stage_state == TwoStageState::Analyzing {
                cur_consec_analyzing += 1;
                max_consec_analyzing = max_consec_analyzing.max(cur_consec_analyzing);
            } else {
                cur_consec_analyzing = 0;
            }
            if hop == 20 {
                verified_by_20 = dec.verified_count;
            }
            last = Some(dec);
        }

        let last_dec = last.unwrap();
        assert!(
            verified_by_20 >= 1,
            "Fast 6-hop strums must still verify by hop 20 (got verified_count={verified_by_20})"
        );
        assert!(
            max_consec_analyzing <= 14,
            "Consecutive Analyzing must stay <= 14 (got {max_consec_analyzing})"
        );
        assert_eq!(last_dec.latched_symbol, "C");
    }

    #[test]
    fn test_06i_legato_change_without_onset_rearms() {
        let mut verifier = TwoStageChordVerifier::default();
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.89, 7, 0.03);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();

        for _ in 0..9 {
            verifier.step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.7, 0.1);
        }
        assert_eq!(
            verifier
                .step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.7, 0.1)
                .latched_symbol,
            "C"
        );

        let s_am = encode_chord_state(9, ChordQuality::Min);
        let s_c = encode_chord_state(0, ChordQuality::Maj);
        let am_strong = make_probs_mix(&[(s_am, 0.85), (s_c, 0.05)]);
        let am_dip = make_probs_mix(&[(s_am, 0.50), (s_c, 0.25)]);
        let bass_a = make_bass_probs(9, 0.90, 9);
        let am_cqt = make_a_min_cqt();

        let mut last = None;
        for hop in 0..24_usize {
            let p = if hop % 4 == 3 { &am_dip } else { &am_strong };
            last = Some(verifier.step(p, &bass_a, &am_cqt, true, -18.0, 1.7, 0.1));
        }
        assert_eq!(
            last.unwrap().latched_symbol,
            "Am",
            "Legato transition with occasional probability dips must re-arm and latch Am"
        );
    }

    #[test]
    fn test_06i_split_attack_two_hop_rise_rearms() {
        let mut verifier = TwoStageChordVerifier::default();
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.89, 7, 0.03);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();

        for _ in 0..9 {
            verifier.step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.7, 0.1);
        }
        for _ in 0..6 {
            verifier.step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.7, 0.1);
        }

        let s_am = encode_chord_state(9, ChordQuality::Min);
        let s_c = encode_chord_state(0, ChordQuality::Maj);
        let am_attack = make_probs_mix(&[(s_am, 0.60), (s_c, 0.30)]);
        let am_strong = make_probs_mix(&[(s_am, 0.85), (s_c, 0.05)]);
        let am_dip = make_probs_mix(&[(s_am, 0.50), (s_c, 0.25)]);
        let bass_a = make_bass_probs(9, 0.90, 9);
        let am_cqt = make_a_min_cqt();

        let mut latched_at: Option<usize> = None;
        for h in 0..15_usize {
            let (rms, p) = match h {
                0 => (-14.5_f32, &am_attack),
                1 => (-11.0_f32, &am_attack),
                k => {
                    let s_idx = k - 2;
                    let pr = if s_idx % 4 == 3 { &am_dip } else { &am_strong };
                    (-11.0 - 0.3 * (s_idx as f32), pr)
                }
            };
            let dec = verifier.step(p, &bass_a, &am_cqt, true, rms, 1.7, 0.1);
            if dec.latched_symbol == "Am" && latched_at.is_none() {
                latched_at = Some(h);
            }
        }
        assert!(
            latched_at.is_some(),
            "Two-hop +3.5/+3.5 dB split attack must re-arm and latch Am within 15 hops"
        );
    }

    #[test]
    fn test_06i_detuned_minus22c_quiet_soft_c_verifies() {
        let mut engine = crate::cqt::CqtEngine::new(crate::cqt::CqtConfig {
            window: crate::cqt::CausalWindow::HybridAsymVqt {
                gamma_hz: 2.0,
                rho: 0.25,
            },
            hop_size: crate::HOP_SIZE,
        })
        .unwrap();

        let sr = crate::TARGET_SAMPLE_RATE as f64;
        let n_samples = (sr * 1.1) as usize;
        let detune = 2.0_f64.powf(-22.0 / 1200.0);
        let midi_to_hz = |m: f64| 440.0 * 2.0_f64.powf((m - 69.0) / 12.0) * detune;
        // C3, E3, G3, C4, E4 + sympathetic open E2 at 0.30
        let voices = [
            (midi_to_hz(48.0), 1.0_f64),
            (midi_to_hz(52.0), 0.95_f64),
            (midi_to_hz(55.0), 0.90_f64),
            (midi_to_hz(60.0), 0.85_f64),
            (midi_to_hz(64.0), 0.75_f64),
            (midi_to_hz(40.0), 0.30_f64),
        ];

        let mut pcm = vec![0.0_f32; n_samples];
        for (i, slot) in pcm.iter_mut().enumerate() {
            let t = i as f64 / sr;
            let mut s = 0.0_f64;
            for &(f0, amp) in &voices {
                s += amp
                    * ((2.0 * std::f64::consts::PI * f0 * t).sin()
                        + 0.45 * (2.0 * std::f64::consts::PI * 2.0 * f0 * t).sin()
                        + 0.25 * (2.0 * std::f64::consts::PI * 3.0 * f0 * t).sin());
            }
            *slot = s as f32;
        }
        // Normalize active signal strictly to -33 dBFS
        let cur_rms_db = crate::noise_gate::compute_rms_db(&pcm);
        let scale = 10.0_f32.powf((-33.0 - cur_rms_db) / 20.0);
        for v in &mut pcm {
            *v *= scale;
        }

        let frames = engine.compute_batch_log1p(&pcm);
        assert!(frames.len() >= 14);
        let tail = &frames[frames.len() - 12..];

        let mut verifier = TwoStageChordVerifier::default();
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.86, 4, 0.04);
        let bass_c = make_bass_probs(0, 0.85, 0);
        let mut last = None;
        for frame in tail {
            last = Some(verifier.step(&c_probs, &bass_c, frame, true, -33.0, 1.45, 0.1));
        }
        let dec = last.unwrap();
        assert_eq!(
            dec.latched_symbol, "C",
            "Detuned -22c quiet (-33 dBFS) real-CQT C major must verify cleanly (reject={})",
            dec.last_reject_reason
        );
    }

    #[test]
    fn test_06i_short_gate_cut_then_normal_strum() {
        let mut verifier = TwoStageChordVerifier::default();
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.89, 7, 0.03);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();
        let silent_cqt = [0.001_f32; NUM_CQT_BINS];

        // 3 open hops (too short), 1 closed hop, then 12 normal C hops
        for _ in 0..3 {
            let d = verifier.step(&c_probs, &bass_c, &c_cqt, true, -20.0, 1.6, 0.2);
            assert_eq!(d.stage_state, TwoStageState::Analyzing);
        }
        let closed = verifier.step(&c_probs, &bass_c, &silent_cqt, false, -65.0, 0.2, 0.0);
        assert_ne!(closed.stage_state, TwoStageState::Analyzing);

        let mut last = None;
        for _ in 0..12 {
            let d = verifier.step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.7, 0.2);
            last = Some(d);
        }
        let dec = last.unwrap();
        assert_eq!(dec.latched_symbol, "C");
        assert!(dec.verified_count >= 1);
    }

    #[test]
    fn test_06i_locked_reject_does_not_loop() {
        let mut verifier = TwoStageChordVerifier::default();
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.89, 7, 0.03);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();
        for _ in 0..9 {
            verifier.step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.7, 0.1);
        }

        let s_c = encode_chord_state(0, ChordQuality::Maj);
        let s_g = encode_chord_state(7, ChordQuality::Maj);
        let ambig = make_probs_mix(&[(s_c, 0.40), (s_g, 0.38)]);
        let mut last = None;
        for h in 0..40_usize {
            let rms = if h > 0 && h.is_multiple_of(10) {
                -18.0_f32
            } else {
                -24.5 - 0.1 * ((h % 10) as f32)
            };
            last = Some(verifier.step(&ambig, &bass_c, &c_cqt, true, rms, 1.6, 0.1));
        }
        let dec = last.unwrap();
        assert_eq!(dec.latched_symbol, "C");
        assert!(
            dec.rejected_count <= 4,
            "Locked ambiguous hops must only reject at onset boundaries, not loop (got rejected_count={})",
            dec.rejected_count
        );
    }

    #[test]
    fn test_06i_fuzz_5000_hops_bounded_analyzing() {
        let mut verifier = TwoStageChordVerifier::default();
        let mut rng = 0x5EED_0610_u64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };

        let mut cur_consec_analyzing = 0_usize;
        let mut max_consec_analyzing = 0_usize;

        for _ in 0..5000 {
            let gate_open = (next_u32(&mut rng) % 10) < 8;
            let rms = if gate_open {
                -36.0 + ((next_u32(&mut rng) % 24) as f32)
            } else {
                -70.0
            };
            let root = (next_u32(&mut rng) % NUM_ROOTS as u32) as u8;
            let alt = (root + 5) % NUM_ROOTS as u8;
            let mass = 0.45 + ((next_u32(&mut rng) % 45) as f32) * 0.01;
            let probs =
                make_probs_for_chord(root, ChordQuality::Maj, mass, alt, (0.95 - mass).max(0.02));
            let bass = make_bass_probs(root, 0.85, root);
            let cqt = make_cqt_from_notes(&[
                (root, 0, 1.9),
                ((root + 4) % 12, 1, 1.6),
                ((root + 7) % 12, 1, 1.5),
            ]);
            let harm = 0.9 + ((next_u32(&mut rng) % 10) as f32) * 0.1;
            let flux = ((next_u32(&mut rng) % 20) as f32) * 0.1;

            let dec = verifier.step(&probs, &bass, &cqt, gate_open, rms, harm, flux);
            if dec.stage_state == TwoStageState::Analyzing {
                cur_consec_analyzing += 1;
                max_consec_analyzing = max_consec_analyzing.max(cur_consec_analyzing);
            } else {
                cur_consec_analyzing = 0;
            }
        }

        assert!(
            max_consec_analyzing <= 14,
            "Fuzzed 5000 hops must keep max consecutive Analyzing <= 14 (got {max_consec_analyzing})"
        );
    }

    #[test]
    fn test_06i_decision_exposes_reject_codes() {
        // Case A: quiet uncertain window (< quiet_peak_db = -38.0) exposes `too_quiet`
        let mut v_quiet = TwoStageChordVerifier::default();
        let s_c = encode_chord_state(0, ChordQuality::Maj);
        let s_g = encode_chord_state(7, ChordQuality::Maj);
        let weak_p = make_probs_mix(&[(s_c, 0.55), (s_g, 0.25)]);
        let bass_c = make_bass_probs(0, 0.85, 0);
        let c_cqt = make_c_maj_cqt();
        let mut q_dec = None;
        for _ in 0..9 {
            q_dec = Some(v_quiet.step(&weak_p, &bass_c, &c_cqt, true, -42.0, 1.4, 0.1));
        }
        let d_q = q_dec.unwrap();
        assert_eq!(d_q.stage_state, TwoStageState::RejectedUncertain);
        assert_eq!(d_q.reject_code, "too_quiet");
        assert!(d_q.reject_seq >= 1);
        assert!(d_q.eval_peak_rms_db < -38.0);
        assert_eq!(d_q.eval_candidate, "C");

        // Case B: Am neural vs A major CQT at -18 dBFS exposes `polarity_conflict`
        let mut v_pol = TwoStageChordVerifier::default();
        let am_probs = make_probs_for_chord(9, ChordQuality::Min, 0.88, 0, 0.04);
        let bass_a = make_bass_probs(9, 0.90, 9);
        let a_maj_cqt = make_cqt_from_notes(&[
            (9, 0, 2.0),
            (4, 1, 1.7),
            (9, 1, 1.8),
            (1, 2, 1.9),
            (4, 2, 1.5),
        ]);
        let mut p_dec = None;
        for _ in 0..9 {
            p_dec = Some(v_pol.step(&am_probs, &bass_a, &a_maj_cqt, true, -18.0, 1.8, 0.1));
        }
        let d_p = p_dec.unwrap();
        assert_eq!(d_p.stage_state, TwoStageState::RejectedUncertain);
        assert_eq!(d_p.reject_code, "polarity_conflict");
        assert!(d_p.eval_p_root >= 0.72);
    }

    #[test]
    fn test_06i_watchdog_counts() {
        let mut verifier = TwoStageChordVerifier::default();
        let roots = [0_u8, 7, 2, 9, 4, 5, 11];
        let mut rms = -44.0_f32;
        let mut max_consec_analyzing = 0_usize;
        let mut cur_consec = 0_usize;
        let mut last = None;

        for hop in 0..20_usize {
            let phase = hop % 3;
            if hop > 0 {
                if phase == 0 {
                    rms += 6.5;
                } else {
                    rms -= 0.8;
                }
            }
            let r = roots[(hop / 3) % roots.len()];
            let p = make_probs_for_chord(r, ChordQuality::Maj, 0.86, (r + 5) % 12, 0.04);
            let b = make_bass_probs(r, 0.85, r);
            let cqt =
                make_cqt_from_notes(&[(r, 0, 1.9), ((r + 4) % 12, 1, 1.6), ((r + 7) % 12, 1, 1.5)]);
            let dec = verifier.step(&p, &b, &cqt, true, rms, 1.7, 0.3);
            if dec.stage_state == TwoStageState::Analyzing {
                cur_consec += 1;
                max_consec_analyzing = max_consec_analyzing.max(cur_consec);
            } else {
                cur_consec = 0;
            }
            last = Some(dec);
        }

        let d = last.unwrap();
        assert!(
            d.watchdog_count >= 1,
            "Watchdog must trigger after >= 14 hops of transition restarts (got {})",
            d.watchdog_count
        );
        assert!(
            max_consec_analyzing <= 13,
            "Consecutive Analyzing outputs must stay <= 13 (got {max_consec_analyzing})"
        );
    }

    #[test]
    fn test_06i_observe_skipped_hop_keeps_bound() {
        let mut verifier = TwoStageChordVerifier::default();
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.88, 7, 0.04);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();

        // Enter Analyzing and advance to Accumulating with 3 hops
        for _ in 0..4 {
            let d = verifier.step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.7, 0.1);
            assert_eq!(d.stage_state, TwoStageState::Analyzing);
        }
        let mut consec = 4_usize;
        let mut max_consec = 4_usize;
        let mut saw_watchdog = false;
        for _ in 0..16 {
            let d = verifier.observe_skipped_hop(true, -18.5);
            if d.stage_state == TwoStageState::Analyzing {
                consec += 1;
                max_consec = max_consec.max(consec);
            } else {
                consec = 0;
            }
            if d.watchdog_count >= 1 {
                saw_watchdog = true;
            }
        }
        assert!(
            saw_watchdog,
            "observe_skipped_hop must enforce analyzing watchdog"
        );
        assert!(
            max_consec <= 13,
            "Skipped hops must still obey <= 13 consecutive Analyzing bound (got {max_consec})"
        );
        let closed = verifier.observe_skipped_hop(false, -68.0);
        assert_eq!(closed.stage_state, TwoStageState::Idle);
    }

    #[test]
    fn test_06i_liveness_any_state_then_24_clean_hops_of_new_chord_latches_it() {
        let mut verifier = TwoStageChordVerifier::default();
        let mut rng = 0x5EED_0610_u64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };

        let mut last_latched_state = NO_CHORD_STATE;
        for _ in 0..5000 {
            let gate_open = (next_u32(&mut rng) % 10) < 8;
            let rms = if gate_open {
                -36.0 + ((next_u32(&mut rng) % 24) as f32)
            } else {
                -70.0
            };
            let root = (next_u32(&mut rng) % NUM_ROOTS as u32) as u8;
            let alt = (root + 5) % NUM_ROOTS as u8;
            let mass = 0.45 + ((next_u32(&mut rng) % 45) as f32) * 0.01;
            let probs =
                make_probs_for_chord(root, ChordQuality::Maj, mass, alt, (0.95 - mass).max(0.02));
            let bass = make_bass_probs(root, 0.85, root);
            let cqt = make_cqt_from_notes(&[
                (root, 0, 1.9),
                ((root + 4) % 12, 1, 1.6),
                ((root + 7) % 12, 1, 1.5),
            ]);
            let harm = 0.9 + ((next_u32(&mut rng) % 10) as f32) * 0.1;
            let flux = ((next_u32(&mut rng) % 20) as f32) * 0.1;

            let dec = verifier.step(&probs, &bass, &cqt, gate_open, rms, harm, flux);
            last_latched_state = dec.latched_state;
        }

        let target = decode_chord_state(last_latched_state)
            .map(|(r, _)| (r + 5) % (NUM_ROOTS as u8))
            .unwrap_or(5);
        let t_probs =
            make_probs_for_chord(target, ChordQuality::Maj, 0.90, (target + 7) % 12, 0.03);
        let t_bass = make_bass_probs(target, 0.90, target);
        let t_cqt = make_cqt_from_notes(&[
            (target, 0, 1.9),
            ((target + 4) % 12, 1, 1.7),
            ((target + 7) % 12, 1, 1.5),
            (target, 1, 1.6),
        ]);

        let mut last = None;
        for _ in 0..24 {
            last = Some(verifier.step(&t_probs, &t_bass, &t_cqt, true, -18.0, 1.7, 0.1));
        }
        let dec = last.unwrap();
        assert_eq!(
            decode_chord_state(dec.latched_state).map(|(r, _)| r),
            Some(target),
            "Any fuzzed state must recover and latch distinct target chord within 24 clean hops"
        );
        assert!(!dec.latched_symbol.contains('/'));
    }

    #[test]
    fn test_06i_split_attack_reports_onset_rearm() {
        let mut verifier = TwoStageChordVerifier::default();
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.89, 7, 0.03);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();

        for _ in 0..15 {
            verifier.step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.7, 0.1);
        }

        let s_am = encode_chord_state(9, ChordQuality::Min);
        let s_c = encode_chord_state(0, ChordQuality::Maj);
        let am_attack = make_probs_mix(&[(s_am, 0.60), (s_c, 0.30)]);
        let am_strong = make_probs_mix(&[(s_am, 0.85), (s_c, 0.05)]);
        let am_dip = make_probs_mix(&[(s_am, 0.50), (s_c, 0.25)]);
        let bass_a = make_bass_probs(9, 0.90, 9);
        let am_cqt = make_a_min_cqt();

        let mut saw_onset_rearm = false;
        let mut latched_am = false;
        for h in 0..15_usize {
            let (rms, p) = match h {
                0 => (-14.5_f32, &am_attack),
                1 => (-11.0_f32, &am_attack),
                k => {
                    let s_idx = k - 2;
                    let pr = if s_idx % 4 == 3 { &am_dip } else { &am_strong };
                    (-11.0 - 0.3 * (s_idx as f32), pr)
                }
            };
            let dec = verifier.step(p, &bass_a, &am_cqt, true, rms, 1.7, 0.1);
            if dec.stage_state == TwoStageState::Analyzing && dec.last_rearm == "onset" {
                saw_onset_rearm = true;
            }
            if dec.latched_symbol == "Am" {
                latched_am = true;
            }
        }
        assert!(
            saw_onset_rearm,
            "Two-hop attack rise must explicitly re-arm via 'onset' on attack hop 2"
        );
        assert!(latched_am);
    }

    #[test]
    fn test_06i_weak_uncontradicted_minor_third_verifies_open_em() {
        let em_cqt = make_cqt_from_notes(&[
            (4, 0, 2.0),  // E2
            (11, 0, 1.8), // B2
            (4, 1, 1.9),  // E3
            (7, 1, 0.72), // soft G3 (minor 3rd)
            (11, 1, 1.6), // B3
            (4, 2, 1.7),  // E4
        ]);
        let chroma = extract_cqt_chroma_12(&em_cqt);
        let g_share = chroma[7];
        assert!(
            (0.015..0.06).contains(&g_share),
            "Test setup must place G minor-3rd share in [0.015, 0.06) (got {g_share})"
        );

        let mut verifier = TwoStageChordVerifier::default();
        let em_probs = make_probs_for_chord(4, ChordQuality::Min, 0.93, 7, 0.02);
        let bass_e = make_bass_probs(4, 0.92, 4);
        let mut last = None;
        for _ in 0..9 {
            last = Some(verifier.step(&em_probs, &bass_e, &em_cqt, true, -20.0, 1.8, 0.1));
        }
        let dec = last.unwrap();
        assert_eq!(dec.stage_state, TwoStageState::Verified);
        assert_eq!(dec.latched_symbol, "Em");
    }

    #[test]
    fn test_06i_soft_root_change_onset_rearms_from_locked() {
        let mut verifier = TwoStageChordVerifier::default();
        let g_probs = make_probs_for_chord(7, ChordQuality::Maj, 0.89, 0, 0.03);
        let bass_g = make_bass_probs(7, 0.90, 7);
        let g_cqt = make_cqt_from_notes(&[(7, 0, 2.0), (11, 0, 1.7), (2, 1, 1.7), (7, 1, 1.8)]);

        for _ in 0..14 {
            verifier.step(&g_probs, &bass_g, &g_cqt, true, -35.0, 1.7, 0.1);
        }

        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.88, 7, 0.04);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();

        let first = verifier.step(&c_probs, &bass_c, &c_cqt, true, -31.0, 1.7, 0.1);
        assert_eq!(first.stage_state, TwoStageState::Analyzing);
        assert_eq!(first.last_rearm, "onset");

        let mut latched_c = false;
        for _ in 0..11 {
            let d = verifier.step(&c_probs, &bass_c, &c_cqt, true, -31.5, 1.7, 0.1);
            if d.latched_symbol == "C" {
                latched_c = true;
            }
        }
        assert!(
            latched_c,
            "Soft +4.0 dB root-change rise must latch C within 12 hops"
        );
    }

    #[test]
    fn test_06i_soft_rise_same_root_does_not_refire() {
        let mut verifier = TwoStageChordVerifier::default();
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.89, 7, 0.03);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();

        for _ in 0..14 {
            verifier.step(&c_probs, &bass_c, &c_cqt, true, -24.0, 1.7, 0.1);
        }

        let bump = verifier.step(&c_probs, &bass_c, &c_cqt, true, -21.0, 1.7, 0.1);
        assert_eq!(bump.stage_state, TwoStageState::Verified);
        let verified_before = bump.verified_count;

        for _ in 0..10 {
            let d = verifier.step(&c_probs, &bass_c, &c_cqt, true, -21.5, 1.7, 0.1);
            assert_eq!(d.stage_state, TwoStageState::Verified);
            assert_eq!(d.verified_count, verified_before);
        }
    }

    #[test]
    fn test_06i_corridor_accepts_high_agreement_below_main_threshold() {
        let mut verifier = TwoStageChordVerifier::default();
        let s_c = encode_chord_state(0, ChordQuality::Maj);
        let s_g = encode_chord_state(7, ChordQuality::Maj);
        let c_corridor_probs = make_probs_mix(&[(s_c, 0.68), (s_g, 0.10)]);
        let bass_c = make_bass_probs(0, 0.90, 0);
        // Full 5-string open C major guitar voicing: C3, E3, G3, C4, E4
        let c_open_cqt = make_cqt_from_notes(&[
            (0, 0, 1.9),
            (4, 1, 1.8),
            (7, 1, 1.7),
            (0, 1, 1.6),
            (4, 2, 1.6),
        ]);

        let mut last = None;
        for _ in 0..9 {
            last = Some(verifier.step(
                &c_corridor_probs,
                &bass_c,
                &c_open_cqt,
                true,
                -20.0,
                1.7,
                0.1,
            ));
        }
        let dec = last.unwrap();
        assert_eq!(
            dec.stage_state,
            TwoStageState::Verified,
            "High-agreement corridor must verify clean C major (reject={})",
            dec.last_reject_reason
        );
        assert_eq!(dec.latched_symbol, "C");
        assert_eq!(dec.verify_path, "corridor");
        assert!(dec.eval_p_root >= 0.65 && dec.eval_p_root < 0.72);
        assert!(dec.eval_margin >= 0.45);
        assert!(dec.eval_consistency >= 0.90);
        assert!(dec.eval_chroma_sim >= 0.82);
        assert!(dec.eval_in_chord_energy >= 0.85);
    }

    #[test]
    fn test_06i_corridor_rejects_when_any_condition_fails() {
        let s_c = encode_chord_state(0, ChordQuality::Maj);
        let s_g = encode_chord_state(7, ChordQuality::Maj);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_open_cqt = make_cqt_from_notes(&[
            (0, 0, 1.9),
            (4, 1, 1.8),
            (7, 1, 1.7),
            (0, 1, 1.6),
            (4, 2, 1.6),
        ]);

        // (a) Margin fails (< 0.45): C=0.68, G=0.25 -> margin ~ 0.43
        let mut v_margin = TwoStageChordVerifier::default();
        let low_margin_p = make_probs_mix(&[(s_c, 0.68), (s_g, 0.25)]);
        let mut d_margin = None;
        for _ in 0..9 {
            d_margin =
                Some(v_margin.step(&low_margin_p, &bass_c, &c_open_cqt, true, -20.0, 1.7, 0.1));
        }
        let dm = d_margin.unwrap();
        assert_eq!(dm.stage_state, TwoStageState::RejectedUncertain);
        assert_eq!(dm.latched_symbol, "N");
        assert_eq!(dm.verified_count, 0);
        assert_eq!(dm.verify_path, "none");
        assert!(dm.eval_margin < 0.45);

        // (b) Acoustic chroma Top-1 differs (neural says C=0.68/G=0.10, acoustic plays Am)
        let mut v_top1 = TwoStageChordVerifier::default();
        let high_margin_p = make_probs_mix(&[(s_c, 0.68), (s_g, 0.10)]);
        let am_cqt = make_a_min_cqt();
        let mut d_top1 = None;
        for _ in 0..9 {
            d_top1 = Some(v_top1.step(&high_margin_p, &bass_c, &am_cqt, true, -20.0, 1.7, 0.1));
        }
        let dt = d_top1.unwrap();
        assert_eq!(dt.stage_state, TwoStageState::RejectedUncertain);
        assert_eq!(dt.latched_symbol, "N");
        assert_eq!(dt.verified_count, 0);
        assert_eq!(dt.verify_path, "none");

        // (c) In-chord energy fails (< 0.85) even while C stays Top-1 with sim >= 0.82 & polarity ok
        let mut v_ice = TwoStageChordVerifier::default();
        let noisy_c_cqt = make_cqt_from_notes(&[
            (0, 0, 1.9),   // C3
            (4, 1, 1.8),   // E3
            (7, 1, 1.7),   // G3
            (0, 1, 1.6),   // C4
            (4, 2, 1.6),   // E4
            (6, 1, 2.40),  // F#3 (in-band non-chord tone)
            (10, 1, 2.40), // Bb3 (in-band non-chord tone)
        ]);
        let mut d_ice = None;
        for _ in 0..9 {
            d_ice = Some(v_ice.step(&high_margin_p, &bass_c, &noisy_c_cqt, true, -20.0, 1.7, 0.1));
        }
        let di = d_ice.unwrap();
        assert_eq!(di.stage_state, TwoStageState::RejectedUncertain);
        assert_eq!(di.latched_symbol, "N");
        assert_eq!(di.verified_count, 0);
        assert_eq!(di.verify_path, "none");
        assert!(
            di.eval_chroma_sim >= 0.82,
            "Setup must keep C chroma sim >= 0.82 (got {}; reject={})",
            di.eval_chroma_sim,
            di.last_reject_reason
        );
        assert!(
            di.eval_in_chord_energy < 0.85,
            "Setup must place in_chord_energy < 0.85 (got {}; reject={})",
            di.eval_in_chord_energy,
            di.last_reject_reason
        );

        // (d) Frame consistency fails (< 0.90): 6/7 = 0.857 hops C + 1 hop G in sustain window
        let mut v_cons = TwoStageChordVerifier::default();
        let g_blip_p = make_probs_mix(&[(s_g, 0.70), (s_c, 0.10)]);
        let mut d_cons = None;
        for hop in 0..9_usize {
            let p = if hop == 5 { &g_blip_p } else { &high_margin_p };
            d_cons = Some(v_cons.step(p, &bass_c, &c_open_cqt, true, -20.0, 1.7, 0.1));
        }
        let dc = d_cons.unwrap();
        assert_eq!(dc.stage_state, TwoStageState::RejectedUncertain);
        assert_eq!(dc.latched_symbol, "N");
        assert_eq!(dc.verified_count, 0);
        assert_eq!(dc.verify_path, "none");
        assert!(dc.eval_consistency < 0.90);
    }

    fn synth_voicing_cqt_frames(
        notes: &[(f64, f64)],
        extra_harm3: bool,
    ) -> Vec<[f32; NUM_CQT_BINS]> {
        let mut engine = crate::cqt::CqtEngine::new(crate::cqt::CqtConfig {
            window: crate::cqt::CausalWindow::HybridAsymVqt {
                gamma_hz: 2.0,
                rho: 0.25,
            },
            hop_size: crate::HOP_SIZE,
        })
        .unwrap();
        let sr = crate::TARGET_SAMPLE_RATE as f64;
        let n_samples = (sr * 1.1) as usize;
        let midi_to_hz = |m: f64| 440.0 * 2.0_f64.powf((m - 69.0) / 12.0);
        let h3_mul = if extra_harm3 { 1.6_f64 } else { 1.0_f64 };
        let partials = [
            (1.0_f64, 1.0_f64),
            (2.0_f64, 0.50_f64),
            (3.0_f64, 0.35_f64 * h3_mul),
            (4.0_f64, 0.20_f64),
            (5.0_f64, 0.12_f64),
        ];
        let mut pcm = vec![0.0_f32; n_samples];
        for (i, slot) in pcm.iter_mut().enumerate() {
            let t = i as f64 / sr;
            let mut s = 0.0_f64;
            for &(midi, amp) in notes {
                let f0 = midi_to_hz(midi);
                // Mild string-dependent decay (higher strings decay slightly faster)
                let tau = (2.6 - 0.028 * (midi - 40.0)).max(0.75);
                let env = (-t / tau).exp();
                for &(h, ha) in &partials {
                    let fh = f0 * h;
                    if fh < sr * 0.45 {
                        s += amp * env * ha * (2.0 * std::f64::consts::PI * fh * t).sin();
                    }
                }
            }
            *slot = s as f32;
        }
        let cur_rms_db = crate::noise_gate::compute_rms_db(&pcm);
        let scale = 10.0_f32.powf((-20.0 - cur_rms_db) / 20.0);
        for v in &mut pcm {
            *v *= scale;
        }
        let frames = engine.compute_batch_log1p(&pcm);
        frames[frames.len() - 12..].to_vec()
    }

    #[test]
    #[ignore = "Calibration inspection helper (RFC-0012); run manually with --ignored --nocapture"]
    fn test_06j_print_voicing_chroma_calibration() {
        type CalibCase<'a> = (&'a str, usize, ChordQuality, &'a [(f64, f64)], bool);
        let cases: &[CalibCase<'_>] = &[
            (
                "G7(320001)",
                7,
                ChordQuality::Dom7,
                &[
                    (43.0, 1.0),
                    (47.0, 0.9),
                    (50.0, 0.9),
                    (55.0, 0.9),
                    (59.0, 0.85),
                    (65.0, 0.95),
                ],
                false,
            ),
            (
                "Cmaj7(x32000)",
                0,
                ChordQuality::Maj7,
                &[
                    (48.0, 1.0),
                    (52.0, 0.95),
                    (55.0, 0.9),
                    (59.0, 0.95),
                    (64.0, 0.85),
                ],
                false,
            ),
            (
                "Am7(x02010)",
                9,
                ChordQuality::Min7,
                &[
                    (45.0, 1.0),
                    (52.0, 0.95),
                    (55.0, 0.95),
                    (60.0, 0.9),
                    (64.0, 0.85),
                ],
                false,
            ),
            (
                "Caug(x3211x)",
                0,
                ChordQuality::Aug,
                &[(48.0, 1.0), (52.0, 0.95), (56.0, 0.95), (60.0, 0.9)],
                false,
            ),
            (
                "Bdim(x2343x)",
                11,
                ChordQuality::Dim,
                &[(47.0, 1.0), (53.0, 0.95), (59.0, 0.9), (62.0, 0.95)],
                false,
            ),
            (
                "Bm7b5(x2323x)",
                11,
                ChordQuality::Hdim7,
                &[(47.0, 1.0), (53.0, 0.95), (57.0, 0.95), (62.0, 0.95)],
                false,
            ),
            (
                "Dsus4(xx0233)",
                2,
                ChordQuality::Sus4,
                &[(50.0, 1.0), (57.0, 0.95), (62.0, 0.9), (67.0, 0.95)],
                false,
            ),
            (
                "Asus2(x02200)",
                9,
                ChordQuality::Sus2,
                &[
                    (45.0, 1.0),
                    (52.0, 0.95),
                    (57.0, 0.9),
                    (59.0, 0.95),
                    (64.0, 0.85),
                ],
                false,
            ),
            (
                "C_pure+h3+E2",
                0,
                ChordQuality::Maj,
                &[
                    (40.0, 0.2),
                    (48.0, 1.0),
                    (52.0, 0.95),
                    (55.0, 0.9),
                    (60.0, 0.9),
                    (64.0, 0.85),
                ],
                true,
            ),
            (
                "Am_pure",
                9,
                ChordQuality::Min,
                &[
                    (45.0, 1.0),
                    (52.0, 0.95),
                    (57.0, 0.9),
                    (60.0, 0.9),
                    (64.0, 0.85),
                ],
                false,
            ),
            (
                "Dm_pure+A2",
                2,
                ChordQuality::Min,
                &[
                    (45.0, 0.2),
                    (50.0, 1.0),
                    (57.0, 0.95),
                    (62.0, 0.9),
                    (65.0, 0.9),
                ],
                false,
            ),
            (
                "G_pure(320003)",
                7,
                ChordQuality::Maj,
                &[
                    (43.0, 1.0),
                    (47.0, 0.95),
                    (50.0, 0.9),
                    (55.0, 0.9),
                    (59.0, 0.85),
                    (67.0, 0.85),
                ],
                false,
            ),
        ];
        println!("NAME | bass | m7ot | sim(q) | e0 e2 e3 e4 e5 e6 e7 e8 e10 e11");
        for &(name, root, qual, notes, h3) in cases {
            let frames = synth_voicing_cqt_frames(notes, h3);
            let mut mean_c = [0.0_f32; NUM_ROOTS];
            let mut mean_cqt = [0.0_f32; NUM_CQT_BINS];
            for fr in &frames[2..9] {
                let c = extract_cqt_chroma_12(fr);
                for i in 0..NUM_ROOTS {
                    mean_c[i] += c[i] / 7.0;
                }
                for b in 0..NUM_CQT_BINS {
                    mean_cqt[b] += fr[b] / 7.0;
                }
            }
            let c1 = normalize_l1_12(&mean_c);
            let w = compute_whitened_cqt_1x(&mean_cqt);
            let br = lowest_prominent_pitch_class(&w);
            let m7ot = is_maj7_likely_third_overtone(&w, root as u8);
            let sim_q = cosine_sim_12(&c1, &build_chord_template_l2(root as u8, qual));
            let sim_triad = cosine_sim_12(
                &c1,
                &build_chord_template_l2(
                    root as u8,
                    if matches!(
                        qual,
                        ChordQuality::Min
                            | ChordQuality::Min7
                            | ChordQuality::Dim
                            | ChordQuality::Hdim7
                    ) {
                        ChordQuality::Min
                    } else {
                        ChordQuality::Maj
                    },
                ),
            );
            let e = |iv: usize| c1[(root + iv) % NUM_ROOTS];
            println!(
                "{name:<15} | {br:?} | {m7ot:<5} | {sim_q:.3}/{sim_triad:.3} | e0={:.3} e2={:.3} e3={:.3} e4={:.3} e5={:.3} e6={:.3} e7={:.3} e8={:.3} e10={:.3} e11={:.3}",
                e(0), e(2), e(3), e(4), e(5), e(6), e(7), e(8), e(10), e(11)
            );
        }
    }

    fn run_verifier_on_frames(
        vocab: LiveVocabMode,
        slash_enabled: bool,
        probs: &[f32; NUM_CHORD_STATES],
        bass: &[f32; NUM_BASS_CLASSES],
        frames: &[[f32; NUM_CQT_BINS]],
    ) -> TwoStageDecision {
        let cfg = TwoStageConfig {
            vocab_mode: vocab,
            slash_enabled,
            ..TwoStageConfig::default()
        };
        let mut v = TwoStageChordVerifier::new(cfg);
        let mut last = None;
        for fr in frames.iter().take(9) {
            last = Some(v.step(probs, bass, fr, true, -20.0, 1.75, 0.1));
        }
        last.unwrap()
    }

    #[test]
    fn test_06j_pro_mode_rescues_all_8_altered_and_seventh_chords() {
        // Adversarial neural posteriors collapsing altered/7th chords to triads or relative roots
        let g7_frames = synth_voicing_cqt_frames(
            &[
                (43.0, 1.0),
                (47.0, 0.9),
                (50.0, 0.9),
                (55.0, 0.9),
                (59.0, 0.85),
                (65.0, 0.95),
            ],
            false,
        );
        let d_g7 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &make_probs_for_chord(7, ChordQuality::Maj, 0.80, 0, 0.05),
            &make_bass_probs(7, 0.90, 7),
            &g7_frames,
        );
        assert_eq!(
            d_g7.latched_symbol, "G7",
            "reject={}",
            d_g7.last_reject_reason
        );
        assert_eq!(d_g7.quality_path, "acoustic_rescue");

        let cmaj7_frames = synth_voicing_cqt_frames(
            &[
                (48.0, 1.0),
                (52.0, 0.95),
                (55.0, 0.9),
                (59.0, 0.95),
                (64.0, 0.85),
            ],
            false,
        );
        let d_cmaj7 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &make_probs_for_chord(0, ChordQuality::Maj, 0.80, 4, 0.05),
            &make_bass_probs(0, 0.90, 0),
            &cmaj7_frames,
        );
        assert_eq!(
            d_cmaj7.latched_symbol, "Cmaj7",
            "reject={}",
            d_cmaj7.last_reject_reason
        );
        assert_eq!(d_cmaj7.quality_path, "acoustic_rescue");

        let am7_frames = synth_voicing_cqt_frames(
            &[
                (45.0, 1.0),
                (52.0, 0.95),
                (55.0, 0.95),
                (60.0, 0.9),
                (64.0, 0.85),
            ],
            false,
        );
        let d_am7 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &make_probs_for_chord(9, ChordQuality::Min, 0.80, 0, 0.05),
            &make_bass_probs(9, 0.90, 9),
            &am7_frames,
        );
        assert_eq!(
            d_am7.latched_symbol, "Am7",
            "reject={}",
            d_am7.last_reject_reason
        );
        assert_eq!(d_am7.quality_path, "acoustic_rescue");

        // Caug: symmetric pitch set causes neural split between C maj (0.55) and E maj (0.25)
        let caug_frames = synth_voicing_cqt_frames(
            &[(48.0, 1.0), (52.0, 0.95), (56.0, 0.95), (60.0, 0.9)],
            false,
        );
        let caug_probs = make_probs_mix(&[
            (encode_chord_state(0, ChordQuality::Maj), 0.55),
            (encode_chord_state(4, ChordQuality::Maj), 0.25),
        ]);
        let d_caug = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &caug_probs,
            &make_bass_probs(0, 0.85, 0),
            &caug_frames,
        );
        assert_eq!(
            d_caug.latched_symbol, "Caug",
            "reject={}",
            d_caug.last_reject_reason
        );

        // Bdim: neural splits G maj (0.45) + B min (0.35) -> rescued via root_reassign to bass B
        let bdim_frames = synth_voicing_cqt_frames(
            &[(47.0, 1.0), (53.0, 0.95), (59.0, 0.9), (62.0, 0.95)],
            false,
        );
        let bdim_probs = make_probs_mix(&[
            (encode_chord_state(7, ChordQuality::Maj), 0.45),
            (encode_chord_state(11, ChordQuality::Min), 0.35),
        ]);
        let d_bdim = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &bdim_probs,
            &make_bass_probs(11, 0.85, 11),
            &bdim_frames,
        );
        assert_eq!(
            d_bdim.latched_symbol, "Bdim",
            "reject={}",
            d_bdim.last_reject_reason
        );
        assert_eq!(d_bdim.quality_path, "root_reassign");

        // Bm7b5: neural splits D min (0.50) + B min (0.30) -> rescued via root_reassign to bass B
        let bm7b5_frames = synth_voicing_cqt_frames(
            &[(47.0, 1.0), (53.0, 0.95), (57.0, 0.95), (62.0, 0.95)],
            false,
        );
        let bm7b5_probs = make_probs_mix(&[
            (encode_chord_state(2, ChordQuality::Min), 0.50),
            (encode_chord_state(11, ChordQuality::Min), 0.30),
        ]);
        let d_bm7b5 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &bm7b5_probs,
            &make_bass_probs(11, 0.85, 11),
            &bm7b5_frames,
        );
        assert_eq!(
            d_bm7b5.latched_symbol, "Bm7b5",
            "reject={}",
            d_bm7b5.last_reject_reason
        );
        assert_eq!(d_bm7b5.quality_path, "root_reassign");

        let dsus4_frames = synth_voicing_cqt_frames(
            &[(50.0, 1.0), (57.0, 0.95), (62.0, 0.9), (67.0, 0.95)],
            false,
        );
        let d_dsus4 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &make_probs_for_chord(2, ChordQuality::Maj, 0.80, 7, 0.05),
            &make_bass_probs(2, 0.90, 2),
            &dsus4_frames,
        );
        assert_eq!(
            d_dsus4.latched_symbol, "Dsus4",
            "reject={}",
            d_dsus4.last_reject_reason
        );
        assert_eq!(d_dsus4.quality_path, "acoustic_rescue");

        let asus2_frames = synth_voicing_cqt_frames(
            &[
                (45.0, 1.0),
                (52.0, 0.95),
                (57.0, 0.9),
                (59.0, 0.95),
                (64.0, 0.85),
            ],
            false,
        );
        let d_asus2 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &make_probs_for_chord(9, ChordQuality::Maj, 0.80, 4, 0.05),
            &make_bass_probs(9, 0.90, 9),
            &asus2_frames,
        );
        assert_eq!(
            d_asus2.latched_symbol, "Asus2",
            "reject={}",
            d_asus2.last_reject_reason
        );
        assert_eq!(d_asus2.quality_path, "acoustic_rescue");

        // Symmetric neural Aug split (`C:aug=0.455`, `G#:aug=0.302`, `E:aug=0.220`):
        // neural already predicts `Caug`, so tone-set consensus must rescue it cleanly without
        // requiring an impossible `sim >= sim + 0.025` advantage over itself.
        let caug_sym_frames = synth_voicing_cqt_frames(
            &[(48.0, 1.0), (52.0, 0.95), (56.0, 0.95), (60.0, 0.9)],
            false,
        );
        let caug_sym_probs = make_probs_mix(&[
            (encode_chord_state(0, ChordQuality::Aug), 0.455),
            (encode_chord_state(8, ChordQuality::Aug), 0.302),
            (encode_chord_state(4, ChordQuality::Aug), 0.220),
        ]);
        let d_caug_sym = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &caug_sym_probs,
            &make_bass_probs(0, 0.90, 0),
            &caug_sym_frames,
        );
        assert_eq!(
            d_caug_sym.latched_symbol, "Caug",
            "reject={}",
            d_caug_sym.last_reject_reason
        );
        assert_eq!(d_caug_sym.quality_path, "acoustic_rescue");
    }

    #[test]
    fn test_06j_standard_mode_rescues_sevenths_and_keeps_altered_as_triads() {
        let g7_frames = synth_voicing_cqt_frames(
            &[
                (43.0, 1.0),
                (47.0, 0.9),
                (50.0, 0.9),
                (55.0, 0.9),
                (59.0, 0.85),
                (65.0, 0.95),
            ],
            false,
        );
        assert_eq!(
            run_verifier_on_frames(
                LiveVocabMode::Standard,
                false,
                &make_probs_for_chord(7, ChordQuality::Maj, 0.80, 0, 0.05),
                &make_bass_probs(7, 0.90, 7),
                &g7_frames,
            )
            .latched_symbol,
            "G7"
        );

        let cmaj7_frames = synth_voicing_cqt_frames(
            &[
                (48.0, 1.0),
                (52.0, 0.95),
                (55.0, 0.9),
                (59.0, 0.95),
                (64.0, 0.85),
            ],
            false,
        );
        assert_eq!(
            run_verifier_on_frames(
                LiveVocabMode::Standard,
                false,
                &make_probs_for_chord(0, ChordQuality::Maj, 0.80, 4, 0.05),
                &make_bass_probs(0, 0.90, 0),
                &cmaj7_frames,
            )
            .latched_symbol,
            "Cmaj7"
        );

        let am7_frames = synth_voicing_cqt_frames(
            &[
                (45.0, 1.0),
                (52.0, 0.95),
                (55.0, 0.95),
                (60.0, 0.9),
                (64.0, 0.85),
            ],
            false,
        );
        assert_eq!(
            run_verifier_on_frames(
                LiveVocabMode::Standard,
                false,
                &make_probs_for_chord(9, ChordQuality::Min, 0.80, 0, 0.05),
                &make_bass_probs(9, 0.90, 9),
                &am7_frames,
            )
            .latched_symbol,
            "Am7"
        );

        // In Standard mode, Caug stays triad C (not Caug)
        let caug_frames = synth_voicing_cqt_frames(
            &[(48.0, 1.0), (52.0, 0.95), (56.0, 0.95), (60.0, 0.9)],
            false,
        );
        let d_std_aug = run_verifier_on_frames(
            LiveVocabMode::Standard,
            false,
            &make_probs_for_chord(0, ChordQuality::Maj, 0.82, 4, 0.05),
            &make_bass_probs(0, 0.90, 0),
            &caug_frames,
        );
        assert_ne!(d_std_aug.latched_symbol, "Caug");
    }

    #[test]
    fn test_06j_pure_triads_never_leak_extensions_and_triad_fallback_works() {
        let c_pure = synth_voicing_cqt_frames(
            &[
                (40.0, 0.2),
                (48.0, 1.0),
                (52.0, 0.95),
                (55.0, 0.9),
                (60.0, 0.9),
                (64.0, 0.85),
            ],
            true,
        );
        let am_pure = synth_voicing_cqt_frames(
            &[
                (45.0, 1.0),
                (52.0, 0.95),
                (57.0, 0.9),
                (60.0, 0.9),
                (64.0, 0.85),
            ],
            false,
        );
        let dm_pure = synth_voicing_cqt_frames(
            &[
                (45.0, 0.2),
                (50.0, 1.0),
                (57.0, 0.95),
                (62.0, 0.9),
                (65.0, 0.9),
            ],
            false,
        );
        let g_pure = synth_voicing_cqt_frames(
            &[
                (43.0, 1.0),
                (47.0, 0.95),
                (50.0, 0.9),
                (55.0, 0.9),
                (59.0, 0.85),
                (67.0, 0.85),
            ],
            false,
        );

        for vocab in [LiveVocabMode::Standard, LiveVocabMode::Pro] {
            let dc = run_verifier_on_frames(
                vocab,
                false,
                &make_probs_for_chord(0, ChordQuality::Maj, 0.86, 4, 0.04),
                &make_bass_probs(4, 0.65, 0),
                &c_pure,
            );
            assert_eq!(
                dc.latched_symbol, "C",
                "vocab={vocab:?} reject={}",
                dc.last_reject_reason
            );

            let dam = run_verifier_on_frames(
                vocab,
                false,
                &make_probs_for_chord(9, ChordQuality::Min, 0.86, 0, 0.04),
                &make_bass_probs(4, 0.65, 9),
                &am_pure,
            );
            assert_eq!(
                dam.latched_symbol, "Am",
                "vocab={vocab:?} reject={}",
                dam.last_reject_reason
            );

            let ddm = run_verifier_on_frames(
                vocab,
                false,
                &make_probs_for_chord(2, ChordQuality::Min, 0.86, 9, 0.04),
                &make_bass_probs(9, 0.65, 2),
                &dm_pure,
            );
            assert_eq!(
                ddm.latched_symbol, "Dm",
                "vocab={vocab:?} reject={}",
                ddm.last_reject_reason
            );

            let dg = run_verifier_on_frames(
                vocab,
                false,
                &make_probs_for_chord(7, ChordQuality::Maj, 0.86, 0, 0.04),
                &make_bass_probs(7, 0.90, 7),
                &g_pure,
            );
            assert_eq!(
                dg.latched_symbol, "G",
                "vocab={vocab:?} reject={}",
                dg.last_reject_reason
            );

            // Neural falsely prefers Cmaj7 (0.60) on pure C CQT -> triad_fallback back to C!
            let fake_cmaj7 = make_probs_mix(&[
                (encode_chord_state(0, ChordQuality::Maj7), 0.60),
                (encode_chord_state(0, ChordQuality::Maj), 0.25),
            ]);
            let d_fb = run_verifier_on_frames(
                vocab,
                false,
                &fake_cmaj7,
                &make_bass_probs(0, 0.90, 0),
                &c_pure,
            );
            assert_eq!(
                d_fb.latched_symbol, "C",
                "vocab={vocab:?} reject={}",
                d_fb.last_reject_reason
            );
            assert_eq!(d_fb.quality_path, "triad_fallback");
        }
    }

    #[test]
    fn test_06j_slash_toggle_decouples_slash_from_standard_and_pro() {
        let d_probs = make_probs_for_chord(2, ChordQuality::Maj, 0.89, 6, 0.04);
        let bass_fsharp = make_bass_probs(6, 0.90, 2);
        let d_over_fs_cqt = make_cqt_from_notes(&[
            (6, 0, 2.1),
            (2, 1, 1.8),
            (9, 1, 1.6),
            (2, 2, 1.5),
            (6, 2, 1.4),
        ]);
        let frames = [d_over_fs_cqt; 9];

        let off_dec = run_verifier_on_frames(
            LiveVocabMode::Standard,
            false,
            &d_probs,
            &bass_fsharp,
            &frames,
        );
        assert_eq!(off_dec.latched_symbol, "D");

        let on_dec = run_verifier_on_frames(
            LiveVocabMode::Standard,
            true,
            &d_probs,
            &bass_fsharp,
            &frames,
        );
        assert_eq!(on_dec.latched_symbol, "D/F#");
    }

    #[test]
    fn test_06k_ext_presence_and_chow_log_odds_math() {
        let ex = ext_presence_threshold(0.05);
        assert!(
            (ex - 0.0652336).abs() < 1e-4,
            "ext_presence_threshold(0.05) must equal 0.06523 (got {ex})"
        );
        let co = chow_log_odds(0.72);
        assert!(
            (co - 0.9444616).abs() < 1e-4,
            "chow_log_odds(0.72) must equal 0.94446 (got {co})"
        );
    }

    #[test]
    fn test_06k_aug_triple_split_verifies_via_fusion() {
        let caug_frames = synth_voicing_cqt_frames(
            &[(48.0, 1.0), (52.0, 0.95), (56.0, 0.95), (60.0, 0.9)],
            false,
        );
        // Per-hop oscillating winners near the theoretical 1/3 symmetric ceiling (`C / E / G#`)
        let p_c = make_probs_mix(&[
            (encode_chord_state(0, ChordQuality::Aug), 0.36),
            (encode_chord_state(4, ChordQuality::Aug), 0.32),
            (encode_chord_state(8, ChordQuality::Aug), 0.30),
        ]);
        let p_e = make_probs_mix(&[
            (encode_chord_state(4, ChordQuality::Aug), 0.36),
            (encode_chord_state(8, ChordQuality::Aug), 0.32),
            (encode_chord_state(0, ChordQuality::Aug), 0.30),
        ]);
        let p_gs = make_probs_mix(&[
            (encode_chord_state(8, ChordQuality::Aug), 0.36),
            (encode_chord_state(0, ChordQuality::Aug), 0.32),
            (encode_chord_state(4, ChordQuality::Aug), 0.30),
        ]);
        let cycle = [&p_c, &p_e, &p_gs];

        let mut v_c = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        let bass_c = make_bass_probs(0, 0.85, 0);
        let mut last_c = None;
        for (h, fr) in caug_frames.iter().take(9).enumerate() {
            last_c = Some(v_c.step(cycle[h % 3], &bass_c, fr, true, -20.0, 1.75, 0.1));
        }
        let dc = last_c.unwrap();
        assert_eq!(
            dc.stage_state,
            TwoStageState::Verified,
            "reject={}",
            dc.last_reject_reason
        );
        assert_eq!(dc.latched_symbol, "Caug");
        assert!(
            dc.eval_fused_post >= 0.72,
            "eval_fused_post={}",
            dc.eval_fused_post
        );

        // Same pitch-class set with E bass resolves to Eaug
        let eaug_frames = synth_voicing_cqt_frames(
            &[(52.0, 1.0), (56.0, 0.95), (60.0, 0.95), (64.0, 0.9)],
            false,
        );
        let mut v_e = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        let bass_e = make_bass_probs(4, 0.85, 4);
        let mut last_e = None;
        for (h, fr) in eaug_frames.iter().take(9).enumerate() {
            last_e = Some(v_e.step(cycle[h % 3], &bass_e, fr, true, -20.0, 1.75, 0.1));
        }
        let de = last_e.unwrap();
        assert_eq!(
            de.stage_state,
            TwoStageState::Verified,
            "reject={}",
            de.last_reject_reason
        );
        assert_eq!(de.latched_symbol, "Eaug");
    }

    #[test]
    fn test_06k_sus2_sus4_equivalence_resolves_by_bass() {
        // {C, D, G}: Csus2 (x30033) vs Gsus4 (355533) under split neural posteriors (< 0.72 each)
        let csus2_frames = synth_voicing_cqt_frames(
            &[
                (48.0, 1.0),
                (50.0, 0.9),
                (55.0, 0.95),
                (62.0, 0.9),
                (67.0, 0.85),
            ],
            false,
        );
        let split_probs = make_probs_mix(&[
            (encode_chord_state(0, ChordQuality::Sus2), 0.48),
            (encode_chord_state(7, ChordQuality::Sus4), 0.42),
        ]);
        let d_csus2 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &split_probs,
            &make_bass_probs(0, 0.88, 0),
            &csus2_frames,
        );
        assert_eq!(
            d_csus2.latched_symbol, "Csus2",
            "reject={}",
            d_csus2.last_reject_reason
        );
        assert!(d_csus2.eval_fused_post >= 0.72);

        let gsus4_frames = synth_voicing_cqt_frames(
            &[
                (43.0, 1.0),
                (50.0, 0.95),
                (55.0, 0.95),
                (60.0, 0.95),
                (67.0, 0.85),
            ],
            false,
        );
        let d_gsus4 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &split_probs,
            &make_bass_probs(7, 0.88, 7),
            &gsus4_frames,
        );
        assert_eq!(
            d_gsus4.latched_symbol, "Gsus4",
            "reject={}",
            d_gsus4.last_reject_reason
        );
        assert!(d_gsus4.eval_fused_post >= 0.72);
    }

    #[test]
    fn test_06k_five_of_twelve_x5_voicings_pass_fusion() {
        // The exact 5/12 RFC-0012 calibration voicings where `X5` beat the true chord under cosine
        type Case<'a> = (&'a str, usize, ChordQuality, &'a [(f64, f64)]);
        let cases: &[Case<'_>] = &[
            (
                "Am7",
                9,
                ChordQuality::Min7,
                &[
                    (45.0, 1.0),
                    (52.0, 0.95),
                    (55.0, 0.95),
                    (60.0, 0.9),
                    (64.0, 0.85),
                ],
            ),
            (
                "Dsus4",
                2,
                ChordQuality::Sus4,
                &[(50.0, 1.0), (57.0, 0.95), (62.0, 0.9), (67.0, 0.95)],
            ),
            (
                "Asus2",
                9,
                ChordQuality::Sus2,
                &[
                    (45.0, 1.0),
                    (52.0, 0.95),
                    (57.0, 0.9),
                    (59.0, 0.95),
                    (64.0, 0.85),
                ],
            ),
            (
                "Am",
                9,
                ChordQuality::Min,
                &[
                    (45.0, 1.0),
                    (52.0, 0.95),
                    (57.0, 0.9),
                    (60.0, 0.9),
                    (64.0, 0.85),
                ],
            ),
            (
                "Dm",
                2,
                ChordQuality::Min,
                &[
                    (45.0, 0.2),
                    (50.0, 1.0),
                    (57.0, 0.95),
                    (62.0, 0.9),
                    (65.0, 0.9),
                ],
            ),
        ];
        for &(sym, root, qual, notes) in cases {
            let frames = synth_voicing_cqt_frames(notes, false);
            let mut mean_c = [0.0_f32; NUM_ROOTS];
            for fr in &frames[2..9] {
                let c = extract_cqt_chroma_12(fr);
                for i in 0..NUM_ROOTS {
                    mean_c[i] += c[i] / 7.0;
                }
            }
            let c1 = normalize_l1_12(&mean_c);
            let sim_true = cosine_sim_12(&c1, &build_chord_template_l2(root as u8, qual));
            let sim_x5 = cosine_sim_12(
                &c1,
                &build_chord_template_l2(root as u8, ChordQuality::Power5),
            );
            assert!(
                sim_x5 > sim_true,
                "{sym}: expected X5 cosine ({sim_x5:.3}) > true ({sim_true:.3})"
            );

            let probs = make_probs_for_chord(root as u8, qual, 0.86, (root as u8 + 5) % 12, 0.04);
            let bass = make_bass_probs(root as u8, 0.90, root as u8);
            let dec = run_verifier_on_frames(LiveVocabMode::Pro, false, &probs, &bass, &frames);
            assert_eq!(
                dec.stage_state,
                TwoStageState::Verified,
                "{sym} rejected: {}",
                dec.last_reject_reason
            );
            assert_eq!(dec.latched_symbol, sym);
        }
    }

    #[test]
    fn test_06k_seventh_and_dim_preserved_when_extension_chroma_weak() {
        // Previously destroyed by one-directional ACTR triad_fallback (`ACTR_T_ABSENT = 0.030`):
        // neural predicts true 7th/dim (`0.84`), acoustic 7th/dim5th is weak (`~0.015..0.025`).
        type WeakExtCase<'a> = (&'a str, usize, ChordQuality, &'a [(u8, usize, f32)]);
        let cases: &[WeakExtCase<'_>] = &[
            (
                "Em7",
                4,
                ChordQuality::Min7,
                &[
                    (4, 0, 2.0),
                    (11, 0, 1.8),
                    (4, 1, 1.9),
                    (7, 1, 1.5),
                    (2, 1, 0.35),
                ],
            ),
            (
                "A7",
                9,
                ChordQuality::Dom7,
                &[
                    (9, 0, 2.0),
                    (4, 1, 1.8),
                    (9, 1, 1.7),
                    (1, 2, 1.5),
                    (7, 1, 0.35),
                ],
            ),
            (
                "Am7",
                9,
                ChordQuality::Min7,
                &[
                    (9, 0, 2.0),
                    (4, 1, 1.8),
                    (9, 1, 1.7),
                    (0, 2, 1.5),
                    (7, 1, 0.35),
                ],
            ),
            (
                "Ddim",
                2,
                ChordQuality::Dim,
                &[(2, 1, 2.0), (5, 1, 1.6), (8, 1, 0.42), (2, 2, 1.6)],
            ),
        ];

        for &(sym, root, qual, notes) in cases {
            let cqt = make_cqt_from_notes(notes);
            let frames = [cqt; 9];
            let probs = make_probs_mix(&[
                (encode_chord_state(root as u8, qual), 0.84),
                (
                    encode_chord_state(
                        root as u8,
                        if matches!(qual, ChordQuality::Dom7) {
                            ChordQuality::Maj
                        } else {
                            ChordQuality::Min
                        },
                    ),
                    0.06,
                ),
            ]);
            let bass = make_bass_probs(root as u8, 0.90, root as u8);
            let dec = run_verifier_on_frames(LiveVocabMode::Pro, false, &probs, &bass, &frames);
            assert_eq!(
                dec.stage_state,
                TwoStageState::Verified,
                "{sym} rejected: {}",
                dec.last_reject_reason
            );
            assert_eq!(
                dec.latched_symbol, sym,
                "{sym} collapsed to {}",
                dec.latched_symbol
            );
        }
    }

    #[test]
    fn test_06k_triad_bleed_m15_to_m6_db_never_hijacked_up_to_m9_db() {
        // Pure C triad + open B3 (59) bleed & Am triad + open G3 (55) bleed across -15..-6 dB
        let bleed_levels = [-15.0_f64, -12.0, -9.0, -6.0];
        for &db in &bleed_levels {
            let bleed_amp = 10.0_f64.powf(db / 20.0);
            let c_frames = synth_voicing_cqt_frames(
                &[
                    (48.0, 1.0),
                    (52.0, 0.95),
                    (55.0, 0.90),
                    (60.0, 0.90),
                    (64.0, 0.85),
                    (59.0, bleed_amp),
                ],
                false,
            );
            let c_probs = make_probs_mix(&[
                (encode_chord_state(0, ChordQuality::Maj), 0.78),
                (encode_chord_state(0, ChordQuality::Maj7), 0.12),
            ]);
            let dc = run_verifier_on_frames(
                LiveVocabMode::Pro,
                false,
                &c_probs,
                &make_bass_probs(0, 0.90, 0),
                &c_frames,
            );
            if db <= -9.0 {
                assert_eq!(
                    dc.latched_symbol, "C",
                    "C + B3@{db}dB must stay pure C (got {}, reject={})",
                    dc.latched_symbol, dc.last_reject_reason
                );
            } else {
                assert_ne!(
                    dc.latched_symbol, "C5",
                    "C + B3@-6dB must never collapse to C5"
                );
            }

            let am_frames = synth_voicing_cqt_frames(
                &[
                    (45.0, 1.0),
                    (52.0, 0.95),
                    (57.0, 0.90),
                    (60.0, 0.90),
                    (64.0, 0.85),
                    (55.0, bleed_amp),
                ],
                false,
            );
            let am_probs = make_probs_mix(&[
                (encode_chord_state(9, ChordQuality::Min), 0.78),
                (encode_chord_state(9, ChordQuality::Min7), 0.12),
            ]);
            let dam = run_verifier_on_frames(
                LiveVocabMode::Pro,
                false,
                &am_probs,
                &make_bass_probs(9, 0.90, 9),
                &am_frames,
            );
            if db <= -9.0 {
                assert_eq!(
                    dam.latched_symbol, "Am",
                    "Am + G3@{db}dB must stay pure Am (got {}, reject={})",
                    dam.latched_symbol, dam.last_reject_reason
                );
            } else {
                assert_ne!(
                    dam.latched_symbol, "A5",
                    "Am + G3@-6dB must never collapse to A5"
                );
            }
        }
    }

    #[test]
    fn test_06k_noise_n_guard_blocks_chroma_hijack_and_setter_works() {
        let c_frames = synth_voicing_cqt_frames(
            &[
                (48.0, 1.0),
                (52.0, 0.95),
                (55.0, 0.90),
                (60.0, 0.90),
                (64.0, 0.85),
            ],
            false,
        );
        // Neural says N (0.48), even though CQT chroma is a textbook C major chord
        let mut noise_probs = [1e-4_f32; NUM_CHORD_STATES];
        noise_probs[encode_chord_state(0, ChordQuality::Maj)] = 0.22;
        noise_probs[encode_chord_state(7, ChordQuality::Maj)] = 0.10;
        noise_probs[NO_CHORD_STATE] = 0.65;
        let sum: f32 = noise_probs.iter().sum();
        for v in &mut noise_probs {
            *v /= sum;
        }
        let bass_c = make_bass_probs(0, 0.80, 0);

        for vocab in [LiveVocabMode::Standard, LiveVocabMode::Pro] {
            let dec = run_verifier_on_frames(vocab, false, &noise_probs, &bass_c, &c_frames);
            assert_eq!(dec.stage_state, TwoStageState::RejectedUncertain);
            assert_eq!(dec.reject_code, "neural_uncertain");
            assert_eq!(dec.latched_symbol, "N");
            assert_eq!(dec.verified_count, 0);
            assert!(dec.last_reject_reason.contains("src=n_guard"));
        }

        // Verify set_fusion_params updates config and Simple keeps eval_fused_post == 0.0
        let mut v = TwoStageChordVerifier::default();
        v.set_fusion_params(3.5, 0.06, 1.25);
        assert!((v.config().fusion_alpha - 3.5).abs() < 1e-6);
        assert!((v.config().fusion_eps - 0.06).abs() < 1e-6);
        assert!((v.config().fusion_temperature - 1.25).abs() < 1e-6);

        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.89, 7, 0.03);
        let mut last = None;
        for fr in c_frames.iter().take(9) {
            last = Some(v.step(&c_probs, &bass_c, fr, true, -20.0, 1.75, 0.1));
        }
        let d_simple = last.unwrap();
        assert_eq!(d_simple.latched_symbol, "C");
        assert_eq!(d_simple.eval_fused_post, 0.0);
        assert_eq!(d_simple.eval_llr_margin, 0.0);
    }

    #[test]
    fn test_06k_csus4_vs_fsus2_resolved_by_lowest_prominent_bass() {
        let split_probs = make_probs_mix(&[
            (encode_chord_state(5, ChordQuality::Sus2), 0.50),
            (encode_chord_state(0, ChordQuality::Sus4), 0.40),
        ]);
        let bass_favors_f = make_bass_probs(5, 0.55, 0);

        let csus4_frames = synth_voicing_cqt_frames(
            &[
                (48.0, 1.0),
                (53.0, 0.95),
                (55.0, 0.90),
                (60.0, 0.90),
                (65.0, 0.85),
            ],
            false,
        );
        let d_csus4 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &split_probs,
            &bass_favors_f,
            &csus4_frames,
        );
        assert_eq!(
            d_csus4.stage_state,
            TwoStageState::Verified,
            "Csus4 failed: {}",
            d_csus4.last_reject_reason
        );
        assert_eq!(
            d_csus4.latched_symbol, "Csus4",
            "Csus4 x33011 must resolve to Csus4 via lowest prominent bass C3 (reject={})",
            d_csus4.last_reject_reason
        );

        let fsus2_frames = synth_voicing_cqt_frames(
            &[
                (41.0, 1.0),
                (48.0, 0.95),
                (53.0, 0.90),
                (55.0, 0.90),
                (60.0, 0.85),
            ],
            false,
        );
        let d_fsus2 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &split_probs,
            &bass_favors_f,
            &fsus2_frames,
        );
        assert_eq!(
            d_fsus2.stage_state,
            TwoStageState::Verified,
            "Fsus2 failed: {}",
            d_fsus2.last_reject_reason
        );
        assert_eq!(
            d_fsus2.latched_symbol, "Fsus2",
            "Fsus2 with F2 bass must resolve to Fsus2 (reject={})",
            d_fsus2.last_reject_reason
        );
    }

    #[test]
    fn test_06k_decay_tail_d_with_b3_bleed_never_rearms_to_bm7() {
        let d_probs = make_probs_for_chord(2, ChordQuality::Maj, 0.89, 7, 0.03);
        let bass_d = make_bass_probs(2, 0.90, 2);
        let d_cqt = make_cqt_from_notes(&[
            (2, 1, 2.0),
            (9, 1, 1.7),
            (2, 2, 1.6),
            (6, 2, 1.4),
            (11, 1, 0.5),
        ]);

        let bm7_probs = make_probs_mix(&[
            (encode_chord_state(11, ChordQuality::Min7), 0.80),
            (encode_chord_state(2, ChordQuality::Maj), 0.10),
        ]);
        let bass_b = make_bass_probs(11, 0.85, 2);
        let bm7_tail_cqt =
            make_cqt_from_notes(&[(11, 1, 1.9), (2, 2, 1.2), (6, 2, 1.0), (9, 1, 0.9)]);

        for vocab in [LiveVocabMode::Simple, LiveVocabMode::Pro] {
            let mut verifier = TwoStageChordVerifier::new(TwoStageConfig {
                vocab_mode: vocab,
                ..TwoStageConfig::default()
            });
            for _ in 0..9 {
                verifier.step(&d_probs, &bass_d, &d_cqt, true, -18.0, 1.75, 0.1);
            }
            assert_eq!(verifier.latched_symbol, "D", "vocab={vocab:?}");
            assert_eq!(verifier.verified_count, 1, "vocab={vocab:?}");

            for h in 0..30_usize {
                let rms = -18.5 - 0.35 * (h as f32);
                let dec = verifier.step(&bm7_probs, &bass_b, &bm7_tail_cqt, true, rms, 1.6, 0.05);
                assert_eq!(
                    dec.latched_symbol, "D",
                    "Monotonic decay tail must not re-arm into Bm7 (vocab={vocab:?}, hop={h})"
                );
                assert_eq!(
                    dec.verified_count, 1,
                    "Monotonic decay tail must not emit extra verification (vocab={vocab:?}, hop={h})"
                );
            }
        }
    }

    #[test]
    fn test_06k_soft_legato_change_after_decay_still_rearms() {
        let d_probs = make_probs_for_chord(2, ChordQuality::Maj, 0.89, 7, 0.03);
        let bass_d = make_bass_probs(2, 0.90, 2);
        let d_cqt = make_cqt_from_notes(&[(2, 1, 2.0), (9, 1, 1.7), (2, 2, 1.6), (6, 2, 1.4)]);

        let mut verifier = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        for _ in 0..9 {
            verifier.step(&d_probs, &bass_d, &d_cqt, true, -18.0, 1.75, 0.1);
        }
        assert_eq!(verifier.latched_symbol, "D");

        // Decay 10 hops (-0.35 dB/hop -> reaches -21.65 dBFS, well below -18 - 3 = -21 dBFS)
        let mut last_rms = -18.0_f32;
        for h in 0..10_usize {
            last_rms = -18.5 - 0.35 * (h as f32);
            verifier.step(&d_probs, &bass_d, &d_cqt, true, last_rms, 1.65, 0.05);
        }

        // Now soft legato Am pluck: +1.5 dB rebound (below soft_onset_rms_db=2.5, still softer than -18.0 peak!)
        let am_strong = make_probs_mix(&[
            (encode_chord_state(9, ChordQuality::Min), 0.85),
            (encode_chord_state(2, ChordQuality::Maj), 0.05),
        ]);
        let bass_a = make_bass_probs(9, 0.90, 9);
        let am_cqt = make_a_min_cqt();
        let am_rms = last_rms + 1.5;

        let mut latched_am = false;
        for _ in 0..20 {
            let dec = verifier.step(&am_strong, &bass_a, &am_cqt, true, am_rms, 1.7, 0.1);
            if dec.latched_symbol == "Am" {
                latched_am = true;
            }
        }
        assert!(
            latched_am,
            "Soft legato Am (+1.5 dB rebound after decay) must still re-arm and latch Am"
        );
    }

    #[test]
    fn test_06k_post_lock_pluck_rebound_then_settle_still_rearms() {
        // Mirrors Scenario 14 W2 (`G -> C` at -33 dBFS): after locking G at -35 dBFS, a fresh C
        // pluck peaks at -30.4 dBFS on a transitioning attack hop then settles -3..4 dB into its
        // sustain body (-33.4..-34.7 dBFS). Sticky `tail_rebounded` must allow divergence re-arm.
        let mut verifier = TwoStageChordVerifier::default();
        let g_probs = make_probs_for_chord(7, ChordQuality::Maj, 0.89, 0, 0.03);
        let bass_g = make_bass_probs(7, 0.90, 7);
        let g_cqt = make_cqt_from_notes(&[(7, 0, 2.0), (11, 0, 1.7), (2, 1, 1.7), (7, 1, 1.8)]);

        for _ in 0..14 {
            verifier.step(&g_probs, &bass_g, &g_cqt, true, -35.0, 1.7, 0.1);
        }
        assert_eq!(verifier.latched_symbol, "G");

        let c_attack = make_probs_mix(&[
            (encode_chord_state(0, ChordQuality::Maj), 0.45),
            (encode_chord_state(7, ChordQuality::Maj), 0.35),
        ]);
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.88, 7, 0.04);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();
        let rms_seq = [
            -30.4_f32, -30.8, -32.2, -33.3, -32.7, -33.4, -33.6, -33.6, -34.3, -33.6, -34.7, -34.0,
            -34.6, -34.1,
        ];

        let mut latched_c = false;
        for (i, &rms) in rms_seq.iter().enumerate() {
            let p = if i == 0 { &c_attack } else { &c_probs };
            let dec = verifier.step(p, &bass_c, &c_cqt, true, rms, 1.7, 0.1);
            if dec.latched_symbol == "C" {
                latched_c = true;
            }
        }
        assert!(
            latched_c,
            "Post-lock pluck rebound (-30.4) followed by sustain settle (-33.4..-34.7) must still latch C"
        );
    }

    #[test]
    fn test_06k_decay_tail_uses_strum_peak_reference_with_comb_ripple() {
        // Replays the exact D@-9dB RT60=0.40s forensic trace (`RFC-0013` Fix #3 attempt 3):
        // strum peaks at -16.77 dB during early sustain, verifies D at -18.53 dB, then decays
        // through reverb comb ripples (+0.04..+0.23 dB) while neural drifts to Bm7 (root 11).
        // Preserving `peak_rms_db = -16.77` as `tail_peak_db` keeps `decay_tail` active from
        // -20.05 dB onward so Bm7 never re-arms.
        let d_probs = make_probs_for_chord(2, ChordQuality::Maj, 0.74, 11, 0.20);
        let bass_d = make_bass_probs(2, 0.88, 2);
        let d_b3_m9_cqt = make_cqt_from_notes(&[
            (2, 1, 2.0),
            (9, 1, 1.7),
            (2, 2, 1.6),
            (6, 2, 1.4),
            (11, 1, 0.60),
        ]);

        let mut verifier = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });

        let attack_and_sustain = [
            (-17.88_f32, 1.908_f32),
            (-17.24, 8.843),
            (-16.77, 0.188),
            (-17.44, 0.077),
            (-17.88, 0.072),
            (-17.59, 0.058),
            (-17.82, 0.055),
            (-17.91, 0.047),
            (-18.53, 0.057),
        ];
        let mut last_dec = None;
        for &(rms, flux) in &attack_and_sustain {
            last_dec = Some(verifier.step(&d_probs, &bass_d, &d_b3_m9_cqt, true, rms, 1.72, flux));
        }
        let d0 = last_dec.unwrap();
        assert_eq!(d0.stage_state, TwoStageState::Verified);
        assert!(d0.newly_verified);
        assert_eq!(d0.latched_symbol, "D");

        let locked_trace = [
            (-18.25_f32, 0.049_f32, false, 0.0_f32),
            (-18.08, 0.042, false, 0.0),
            (-18.75, 0.043, false, 0.0),
            (-18.81, 0.052, false, 0.0),
            (-18.79, 0.045, false, 0.0),
            (-18.91, 0.037, true, 0.60),
            (-19.13, 0.023, true, 0.60),
            (-19.37, 0.060, true, 0.66),
            (-19.65, 0.044, true, 0.65),
            (-19.42, 0.040, true, 0.69),
            (-20.05, 0.036, true, 0.74),
            (-20.01, 0.065, true, 0.79),
            (-20.25, 0.034, true, 0.81),
            (-20.63, 0.037, true, 0.81),
            (-20.48, 0.027, true, 0.80),
            (-21.20, 0.076, true, 0.82),
            (-21.25, 0.019, true, 0.84),
            (-21.12, 0.023, true, 0.89),
            (-21.84, 0.033, true, 0.90),
            (-21.72, 0.056, true, 0.90),
            (-22.48, 0.014, true, 0.90),
            (-22.07, 0.028, true, 0.87),
        ];
        for (i, &(rms, flux, drift_bm7, bm7_mass)) in locked_trace.iter().enumerate() {
            let probs = if drift_bm7 {
                make_probs_for_chord(
                    11,
                    ChordQuality::Min7,
                    bm7_mass,
                    2,
                    (0.95 - bm7_mass).max(0.03),
                )
            } else {
                d_probs
            };
            let dec = verifier.step(&probs, &bass_d, &d_b3_m9_cqt, true, rms, 1.65, flux);
            assert_eq!(
                dec.latched_symbol, "D",
                "Comb-rippled D@-9dB decay tail must stay locked on D at locked hop {i} (got {}, rearm={})",
                dec.latched_symbol, dec.last_rearm
            );
            assert!(
                !dec.newly_verified,
                "Comb-rippled D@-9dB decay tail must not verify Bm7 at locked hop {i}"
            );
        }
    }

    #[test]
    fn test_06m_fix1_llr_veto_excludes_power5_and_ghost_triads_while_keeping_real_mismatch() {
        // 1. Ghost lower-cardinality triad veto regression (`F7` with dominant C+A, weak F/Eb,
        //    0.000 energy on F#/E): `F#dim`/`Am` (card=3) must NOT veto `F7` (card=4).
        let f7_skewed_cqt = make_cqt_from_notes(&[
            (0, 1, 2.0), // C3 strong
            (9, 1, 2.2), // A3 strong
            (5, 0, 0.45),
            (3, 1, 0.45),
        ]);
        let f7_frames = [f7_skewed_cqt; 9];
        let f7_probs = make_probs_mix(&[
            (encode_chord_state(5, ChordQuality::Dom7), 0.78),
            (encode_chord_state(5, ChordQuality::Maj), 0.12),
        ]);
        let bass_f = make_bass_probs(5, 0.90, 5);
        let d_f7 =
            run_verifier_on_frames(LiveVocabMode::Pro, false, &f7_probs, &bass_f, &f7_frames);
        assert_eq!(
            d_f7.stage_state,
            TwoStageState::Verified,
            "Skewed F7 must not be vetoed by ghost F#dim/Am triad: {}",
            d_f7.last_reject_reason
        );
        assert_eq!(d_f7.latched_symbol, "F7");

        // 2. Non-subset Power5 (`C5 = {C, G}`) must NOT veto `F7` (`card=4`) via card=2 bonus.
        let f7_g_bleed_cqt = make_cqt_from_notes(&[
            (0, 1, 2.2), // C3 strong
            (7, 1, 1.5), // G3 bleed (~25% chroma)
            (5, 1, 1.2), // F3
            (9, 1, 1.0), // A3
            (3, 1, 1.0), // Eb3
        ]);
        let f7_g_frames = [f7_g_bleed_cqt; 9];
        let d_f7_p5 =
            run_verifier_on_frames(LiveVocabMode::Pro, false, &f7_probs, &bass_f, &f7_g_frames);
        assert_eq!(
            d_f7_p5.stage_state,
            TwoStageState::Verified,
            "Non-subset Power5 C5 must not veto F7: {}",
            d_f7_p5.last_reject_reason
        );
        assert_eq!(d_f7_p5.latched_symbol, "F7");

        // 3. Genuine acoustic mismatch (neural says F7, acoustic plays C major {C, E, G})
        //    must STILL be rejected cleanly because `{E, G}` carries real chroma energy >> 0.0652.
        let c_maj_frames = [make_c_maj_cqt(); 9];
        let d_mismatch =
            run_verifier_on_frames(LiveVocabMode::Pro, false, &f7_probs, &bass_f, &c_maj_frames);
        assert_eq!(d_mismatch.stage_state, TwoStageState::RejectedUncertain);
        assert_eq!(d_mismatch.latched_symbol, "N");
        assert!(
            d_mismatch.reject_code == "chroma_mismatch"
                || d_mismatch.reject_code == "neural_uncertain",
            "Expected mismatch rejection, got {}",
            d_mismatch.last_reject_reason
        );

        // 4. Maj7 overtone penalty applies consistently to a Maj7 competitor challenging F7:
        //    F3 + A3 + C4 + Eb4 + strong 3rd harmonic of A3 at E5 (no E3/E4 fundamental).
        let f7_ot_e_cqt = make_cqt_from_notes(&[
            (5, 1, 1.6), // F3
            (9, 1, 2.2), // A3 (maj3 of F)
            (0, 2, 1.5), // C4
            (3, 1, 0.7), // Eb3
            (4, 3, 2.0), // E5 (3rd harmonic of A3 -> triggers maj7_overtone[F])
        ]);
        let f7_ot_frames = [f7_ot_e_cqt; 9];
        let d_ot =
            run_verifier_on_frames(LiveVocabMode::Pro, false, &f7_probs, &bass_f, &f7_ot_frames);
        assert_eq!(
            d_ot.stage_state,
            TwoStageState::Verified,
            "Overtone-flagged Fmaj7 competitor must be penalized in LLR veto: {}",
            d_ot.last_reject_reason
        );
        assert_eq!(d_ot.latched_symbol, "F7");
    }

    #[test]
    fn test_06m_fix2_backoff_prefers_same_root_over_cross_root_relative_triad() {
        // Fm7 ({F, G#, C, D#}) where G#+C dominate and D# slightly exceeds F (`e(D#)~0.094 > e(F)~0.077`),
        // while neural favors root F (`Fm7=0.50, Fm=0.24 -> root_masses[F]=0.74 >= 0.72`) over `G#=0.22`.
        // Here `best_sf_p = p_f(Fm7) ~ 0.60 < 0.72`, and `M(G#) > M(Fm) >= 0.72`.
        // Without same-root priority, Hierarchical Back-off picks cross-root `G#` (`root_reassign`)
        // and crashes into Step 8 rejection (`root_masses[G#]=0.22 < 0.72`).
        // With Fix #2, Back-off prefers same-root `Fm` (`triad_fallback`) and verifies cleanly.
        let fm7_cqt = make_cqt_from_notes(&[
            (5, 1, 0.62), // F3 (~3.6% power chroma, < ext_thr=0.0652)
            (8, 1, 2.2),  // G#3 (~46%)
            (0, 1, 2.2),  // C4 (~46%)
            (3, 2, 0.68), // D#4 (~4.4%, slightly louder than F so M(G#) > M(Fm) >= 0.72)
        ]);
        let frames = [fm7_cqt; 9];
        let probs = make_probs_mix(&[
            (encode_chord_state(5, ChordQuality::Min7), 0.56),
            (encode_chord_state(5, ChordQuality::Min), 0.20),
            (encode_chord_state(8, ChordQuality::Maj), 0.22),
        ]);
        let bass_f = make_bass_probs(5, 0.85, 5);
        let dec = run_verifier_on_frames(LiveVocabMode::Pro, false, &probs, &bass_f, &frames);
        assert_eq!(
            dec.stage_state,
            TwoStageState::Verified,
            "Same-root backoff should rescue Fm instead of dead-ending on G#: {}",
            dec.last_reject_reason
        );
        assert_eq!(dec.latched_symbol, "Fm");
        assert_eq!(dec.quality_path, "triad_fallback");

        // When no same-root subset reaches 0.72, cross-root fallback still executes and is safely
        // rejected by Step 8 when neural root mass on G# is tiny.
        let fm7_missing_f_cqt = make_cqt_from_notes(&[
            (5, 1, 0.55), // very weak F -> M(Fm) < 0.72, M(G#) > 0.90
            (8, 1, 2.1),
            (0, 2, 2.0),
            (3, 2, 2.0),
        ]);
        let frames_low = [fm7_missing_f_cqt; 9];
        let probs_low_fm = make_probs_mix(&[
            (encode_chord_state(5, ChordQuality::Min7), 0.54),
            (encode_chord_state(5, ChordQuality::Min), 0.24),
            (encode_chord_state(8, ChordQuality::Maj), 0.16),
        ]);
        let dec_low = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &probs_low_fm,
            &bass_f,
            &frames_low,
        );
        assert_eq!(dec_low.stage_state, TwoStageState::RejectedUncertain);
        assert_eq!(dec_low.latched_symbol, "N");
        assert!(dec_low.last_reject_reason.contains("cand=G#"));
        assert!(dec_low.last_reject_reason.contains("src=backoff"));
    }

    #[test]
    fn test_06m_fix3_oov_dim7_guard_blocks_dim7_while_preserving_true_dim_and_hdim7() {
        // 1. OOV Ddim7 (xx0101 -> D3=50, G#3=56, B3=59, F4=65): all 4 symmetric dim7 pitch classes
        //    present -> Pro mode must reject cleanly with `src=dim7_oov_guard` instead of latching
        //    a wrong-root `G#dim` or truncated `Ddim`.
        let ddim7_frames = synth_voicing_cqt_frames(
            &[(50.0, 1.0), (56.0, 0.95), (59.0, 0.95), (65.0, 0.90)],
            false,
        );
        for &target_root in &[8_u8, 2_u8] {
            let probs = make_probs_mix(&[
                (encode_chord_state(target_root, ChordQuality::Dim), 0.80),
                (encode_chord_state(5, ChordQuality::Dim), 0.12),
            ]);
            let bass = make_bass_probs(2, 0.85, 2);
            let dec =
                run_verifier_on_frames(LiveVocabMode::Pro, false, &probs, &bass, &ddim7_frames);
            assert_eq!(
                dec.stage_state,
                TwoStageState::RejectedUncertain,
                "OOV Ddim7 must be rejected (root={target_root}, latched={})",
                dec.latched_symbol
            );
            assert_eq!(dec.latched_symbol, "N");
            assert!(
                dec.last_reject_reason.contains("src=dim7_oov_guard"),
                "Expected src=dim7_oov_guard, got {}",
                dec.last_reject_reason
            );
            assert!(
                dec.reject_code == "chroma_mismatch" || dec.reject_code == "neural_uncertain",
                "reject_code must stay contract-safe, got {}",
                dec.reject_code
            );
        }

        // 2. True 3-note Ddim (xx0131 -> D3=50, G#3=56, D4=62, F4=65) must still verify as Ddim!
        let ddim_frames = synth_voicing_cqt_frames(
            &[(50.0, 1.0), (56.0, 0.95), (62.0, 0.90), (65.0, 0.90)],
            false,
        );
        let ddim_probs = make_probs_for_chord(2, ChordQuality::Dim, 0.90, 5, 0.04);
        let d_ddim = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &ddim_probs,
            &make_bass_probs(2, 0.90, 2),
            &ddim_frames,
        );
        assert_eq!(
            d_ddim.stage_state,
            TwoStageState::Verified,
            "True Ddim must pass: {}",
            d_ddim.last_reject_reason
        );
        assert_eq!(d_ddim.latched_symbol, "Ddim");

        // 3. True Bdim (x2343x -> B2=47, F3=53, B3=59, D4=62) must still verify as Bdim!
        let bdim_frames = synth_voicing_cqt_frames(
            &[(47.0, 1.0), (53.0, 0.95), (59.0, 0.90), (62.0, 0.95)],
            false,
        );
        let bdim_probs = make_probs_for_chord(11, ChordQuality::Dim, 0.90, 2, 0.04);
        let d_bdim = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &bdim_probs,
            &make_bass_probs(11, 0.90, 11),
            &bdim_frames,
        );
        assert_eq!(
            d_bdim.stage_state,
            TwoStageState::Verified,
            "True Bdim must pass: {}",
            d_bdim.last_reject_reason
        );
        assert_eq!(d_bdim.latched_symbol, "Bdim");

        // 4. True Bm7b5 (x2323x -> B2=47, F3=53, A3=57, D4=62) must still verify as Bm7b5!
        let bm7b5_frames = synth_voicing_cqt_frames(
            &[(47.0, 1.0), (53.0, 0.95), (57.0, 0.95), (62.0, 0.95)],
            false,
        );
        let bm7b5_probs = make_probs_for_chord(11, ChordQuality::Hdim7, 0.90, 2, 0.04);
        let d_bm7b5 = run_verifier_on_frames(
            LiveVocabMode::Pro,
            false,
            &bm7b5_probs,
            &make_bass_probs(11, 0.90, 11),
            &bm7b5_frames,
        );
        assert_eq!(
            d_bm7b5.stage_state,
            TwoStageState::Verified,
            "True Bm7b5 must pass: {}",
            d_bm7b5.last_reject_reason
        );
        assert_eq!(d_bm7b5.latched_symbol, "Bm7b5");
    }

    #[test]
    fn test_06n_fix_a_boundary_rearm_loud_tail_same_root_legato_and_false_guard() {
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.88, 7, 0.04);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();

        let g_probs = make_probs_for_chord(7, ChordQuality::Maj, 0.88, 0, 0.04);
        let bass_g = make_bass_probs(7, 0.90, 7);
        let g_cqt = make_cqt_from_notes(&[(7, 0, 2.0), (11, 0, 1.7), (2, 1, 1.7), (7, 1, 1.8)]);

        // 1. Loud-tail soft transition (`C -> G`): `d1 = +0.7 dB < 5.5`, suppressed `flux = 0.20 < 0.90`,
        //    yet `boundary_prob = 0.62` immediately re-arms with `last_rearm = "boundary"` and latches G.
        let mut v_tail = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        for _ in 0..9 {
            v_tail.step_with_boundary(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.75, 0.10, 0.02);
        }
        assert_eq!(v_tail.latched_symbol, "C");
        // Clear 3-hop lock cooldown while C rings gently (`-18.5 .. -20.5 dB`, within 4 dB of peak)
        for &rms in &[-18.6_f32, -19.2, -19.8, -20.5] {
            let dec =
                v_tail.step_with_boundary(&c_probs, &bass_c, &c_cqt, true, rms, 1.65, 0.04, 0.04);
            assert_eq!(dec.stage_state, TwoStageState::Verified);
        }
        // Soft G strum over ringing C tail: small d1 (+0.7 dB), suppressed flux, strong boundary_prob
        let rearm =
            v_tail.step_with_boundary(&c_probs, &bass_g, &g_cqt, true, -19.8, 1.60, 0.20, 0.62);
        assert_eq!(rearm.stage_state, TwoStageState::Analyzing);
        assert_eq!(rearm.last_rearm, "boundary");
        let mut latched_g = false;
        for _ in 0..9 {
            let dec =
                v_tail.step_with_boundary(&g_probs, &bass_g, &g_cqt, true, -19.5, 1.70, 0.06, 0.05);
            if dec.latched_symbol == "G" && dec.newly_verified {
                latched_g = true;
            }
        }
        assert!(
            latched_g,
            "Boundary-triggered loud-tail re-arm must latch G"
        );

        // 2. Same-root legato (`C -> Cmaj7`) in Pro mode:
        //    (a) With moderate `boundary_prob = 0.42` + corroborated `Cmaj7` -> immediate `"boundary"` re-arm.
        //    (b) With `boundary_prob = 0.0` (pure legato divergence) -> `"divergence"` re-arm latches `Cmaj7`.
        //    (c) Steady pure `C` triad where neural wrongly predicts `Cmaj7` -> ZERO flicker!
        let cmaj7_probs = make_probs_mix(&[
            (encode_chord_state(0, ChordQuality::Maj7), 0.78),
            (encode_chord_state(0, ChordQuality::Maj), 0.12),
        ]);
        let cmaj7_cqt = make_cqt_from_notes(&[(0, 1, 2.0), (4, 1, 1.7), (7, 1, 1.6), (11, 1, 1.4)]);

        let mut v_leg_bnd = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        for _ in 0..13 {
            v_leg_bnd.step_with_boundary(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.75, 0.05, 0.02);
        }
        assert_eq!(v_leg_bnd.latched_symbol, "C");
        let bnd_rearm = v_leg_bnd.step_with_boundary(
            &cmaj7_probs,
            &bass_c,
            &cmaj7_cqt,
            true,
            -18.2,
            1.70,
            0.08,
            0.42,
        );
        assert_eq!(bnd_rearm.stage_state, TwoStageState::Analyzing);
        assert_eq!(bnd_rearm.last_rearm, "boundary");
        let mut latched_cmaj7_bnd = false;
        for _ in 0..9 {
            let dec = v_leg_bnd.step_with_boundary(
                &cmaj7_probs,
                &bass_c,
                &cmaj7_cqt,
                true,
                -18.3,
                1.72,
                0.04,
                0.03,
            );
            if dec.latched_symbol == "Cmaj7" && dec.newly_verified {
                latched_cmaj7_bnd = true;
            }
        }
        assert!(
            latched_cmaj7_bnd,
            "C -> Cmaj7 with boundary_prob=0.42 must latch Cmaj7"
        );

        let mut v_leg_div = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        for _ in 0..13 {
            v_leg_div.step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.75, 0.05);
        }
        assert_eq!(v_leg_div.latched_symbol, "C");
        let mut latched_cmaj7_div = false;
        for _ in 0..16 {
            let dec = v_leg_div.step(&cmaj7_probs, &bass_c, &cmaj7_cqt, true, -18.2, 1.70, 0.05);
            if dec.latched_symbol == "Cmaj7" && dec.newly_verified {
                latched_cmaj7_div = true;
            }
        }
        assert!(
            latched_cmaj7_div,
            "Same-root legato C -> Cmaj7 must re-arm via corroborated quality divergence"
        );

        // Steady pure C triad with neural bias toward Cmaj7 (acoustic e(B) == 0) must NOT flicker
        let mut v_steady = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        for _ in 0..9 {
            v_steady.step(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.75, 0.05);
        }
        assert_eq!(v_steady.latched_symbol, "C");
        assert_eq!(v_steady.verified_count, 1);
        for _ in 0..20 {
            let dec = v_steady.step(&cmaj7_probs, &bass_c, &c_cqt, true, -18.1, 1.72, 0.04);
            assert_eq!(dec.latched_symbol, "C");
            assert_eq!(
                dec.verified_count, 1,
                "Pure C triad with neural Cmaj7 bias must never flicker/re-arm"
            );
        }

        // 3. Safety guards: single-frame boundary spike, low-harmonicity knock, and deep decay tail
        //    must all be ignored without re-arming.
        let mut v_guard = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        for _ in 0..13 {
            v_guard.step_with_boundary(&c_probs, &bass_c, &c_cqt, true, -18.0, 1.75, 0.05, 0.02);
        }
        assert_eq!(v_guard.verified_count, 1);
        // (a) Single-frame 0.48 boundary glitch on same chord -> ignored
        let d_glitch =
            v_guard.step_with_boundary(&c_probs, &bass_c, &c_cqt, true, -18.1, 1.72, 0.05, 0.48);
        assert_eq!(d_glitch.stage_state, TwoStageState::Verified);
        // Reset streak with a normal frame
        v_guard.step_with_boundary(&c_probs, &bass_c, &c_cqt, true, -18.2, 1.72, 0.04, 0.03);
        // (b) Percussive knock (low harmonicity = 0.45, high bnd = 0.85) -> ignored
        let d_knock =
            v_guard.step_with_boundary(&g_probs, &bass_g, &g_cqt, true, -18.0, 0.45, 0.25, 0.85);
        assert_eq!(d_knock.stage_state, TwoStageState::Verified);
        // (c) Deep decay tail (-24.0 dB = 6 dB below -18 peak, drifting to G with bnd = 0.80) -> ignored
        for h in 0..8_usize {
            let rms = -19.5 - 0.8 * (h as f32);
            let bnd = if rms < -22.5 { 0.80 } else { 0.05 };
            let dec =
                v_guard.step_with_boundary(&g_probs, &bass_g, &g_cqt, true, rms, 1.60, 0.04, bnd);
            assert_eq!(
                dec.stage_state,
                TwoStageState::Verified,
                "Deep decay tail at {rms} dB must ignore boundary_prob={bnd}"
            );
            assert_eq!(dec.latched_symbol, "C");
            assert_eq!(dec.verified_count, 1);
        }
    }

    #[test]
    fn test_06n_fix_b_late_sustain_ramp_and_accumulating_boundary_flush() {
        // 1. Late-sustain ramp beats early Chord A (`G`) tail contamination during `G -> Am`:
        //    First 2 accumulated hops have ringing `G` (`Am7` acoustic+neural bleed), next 5 hops
        //    are clean `Am` sustain. Late-sustain ramp (`0.45 -> 1.00`) down-weights the tail hops
        //    so `verify_fused` cleanly latches `Am` instead of hybrid `Am7`.
        let am7_tail_cqt = make_cqt_from_notes(&[
            (9, 0, 1.7), // A2
            (4, 1, 1.5), // E3
            (0, 1, 1.5), // C4
            (7, 1, 1.1), // ringing G3 tail from prior G chord
        ]);
        let am_clean_cqt = make_a_min_cqt();
        let am7_tail_probs = make_probs_mix(&[
            (encode_chord_state(9, ChordQuality::Min7), 0.55),
            (encode_chord_state(9, ChordQuality::Min), 0.35),
        ]);
        let am_clean_probs = make_probs_mix(&[
            (encode_chord_state(9, ChordQuality::Min), 0.82),
            (encode_chord_state(9, ChordQuality::Min7), 0.10),
        ]);
        let bass_a = make_bass_probs(9, 0.90, 9);

        let mut v_ramp = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        // 2 skipped attack hops
        for _ in 0..2 {
            v_ramp.step_with_boundary(
                &am7_tail_probs,
                &bass_a,
                &am7_tail_cqt,
                true,
                -17.5,
                1.7,
                0.2,
                0.05,
            );
        }
        // 2 early tail-contaminated hops (louder RMS = -17.5 dB, where pure rms_weight would overweight them!)
        for _ in 0..2 {
            v_ramp.step_with_boundary(
                &am7_tail_probs,
                &bass_a,
                &am7_tail_cqt,
                true,
                -17.5,
                1.7,
                0.06,
                0.04,
            );
        }
        // 5 clean Am sustain hops (slightly softer RMS = -21.0 dB)
        let mut last = None;
        for _ in 0..5 {
            last = Some(v_ramp.step_with_boundary(
                &am_clean_probs,
                &bass_a,
                &am_clean_cqt,
                true,
                -21.0,
                1.7,
                0.04,
                0.02,
            ));
        }
        let d_ramp = last.unwrap();
        assert_eq!(d_ramp.stage_state, TwoStageState::Verified);
        assert_eq!(
            d_ramp.latched_symbol, "Am",
            "Late-sustain ramp should reject early G-tail Am7 hybrid and verify Am"
        );

        // 2. Accumulating boundary flush guard: while Accumulating C (`accum_hops = 2 < min_window_hops=4`),
        //    a new G chord arrives with smeared `hop_root == C` (`lead_root == Some(0)`) AND
        //    `boundary_prob = 0.62`. Buffer MUST flush instead of retaining polluted C frames!
        let c_probs = make_probs_for_chord(0, ChordQuality::Maj, 0.88, 7, 0.04);
        let bass_c = make_bass_probs(0, 0.90, 0);
        let c_cqt = make_c_maj_cqt();
        let g_probs = make_probs_for_chord(7, ChordQuality::Maj, 0.88, 0, 0.04);
        let bass_g = make_bass_probs(7, 0.90, 7);
        let g_cqt = make_cqt_from_notes(&[(7, 0, 2.0), (11, 0, 1.7), (2, 1, 1.7), (7, 1, 1.8)]);

        let mut v_flush = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        // 2 skip hops + 2 accumulated C hops (`accum_hops = 2`, `hops_since_onset = 3`)
        for _ in 0..4 {
            v_flush.step_with_boundary(&c_probs, &bass_c, &c_cqt, true, -20.0, 1.70, 0.05, 0.02);
        }
        // New G chord onset with smeared neural still saying C, plus strong boundary_prob = 0.62
        let flushed =
            v_flush.step_with_boundary(&c_probs, &bass_g, &g_cqt, true, -13.5, 1.70, 0.80, 0.62);
        assert_eq!(flushed.stage_state, TwoStageState::Analyzing);
        assert_eq!(
            flushed.window_progress, 0.0,
            "Polluted C accumulator must be flushed when boundary_prob >= 0.50"
        );
        assert!(flushed.cycle_restarts >= 1);

        // Subsequent clean G frames verify cleanly as G
        let mut latched_g = false;
        for _ in 0..9 {
            let dec = v_flush
                .step_with_boundary(&g_probs, &bass_g, &g_cqt, true, -15.0, 1.72, 0.05, 0.03);
            if dec.latched_symbol == "G" && dec.newly_verified {
                latched_g = true;
            }
        }
        assert!(
            latched_g,
            "Clean G frames after boundary flush must latch G cleanly"
        );
    }

    #[test]
    fn test_06n_fix_c_deep_tail_comb_ripple_blocked_while_fresh_strum_rearms() {
        // Replays deep comb-reverb ripple on `D@-9 dB`: peak `-16.77 dB`, decays past `-21.27 dB`
        // (`> 4.5 dB` below peak) to `-23.95 dB`, then ripples `+1.08 dB` (`-22.87 dB`) while neural
        // drifts to `Bm7`. Deep-tail rebound threshold (`2.0 dB`) MUST keep `decay_tail` active so
        // `Bm7` never re-arms; a genuine `+2.5 dB` fresh strum (`-21.45 dB`) MUST still re-arm `Am`.
        let d_probs = make_probs_for_chord(2, ChordQuality::Maj, 0.86, 11, 0.08);
        let bass_d = make_bass_probs(2, 0.88, 2);
        let d_cqt = make_cqt_from_notes(&[(2, 1, 2.0), (9, 1, 1.7), (2, 2, 1.6), (6, 2, 1.4)]);
        let bm7_probs = make_probs_for_chord(11, ChordQuality::Min7, 0.88, 2, 0.06);
        let bass_b = make_bass_probs(11, 0.85, 2);
        let bm7_cqt = make_cqt_from_notes(&[(11, 1, 1.9), (2, 2, 1.2), (6, 2, 1.0), (9, 1, 0.9)]);

        let mut verifier = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        for &rms in &[
            -17.8_f32, -17.2, -16.77, -17.4, -17.8, -17.9, -18.0, -18.2, -18.5,
        ] {
            verifier.step(&d_probs, &bass_d, &d_cqt, true, rms, 1.72, 0.06);
        }
        assert_eq!(verifier.latched_symbol, "D");
        assert_eq!(verifier.verified_count, 1);

        // Decay monotonically down to -23.95 dB (> 4.5 dB below -16.77 dB peak), then +1.08 dB comb ripple
        let deep_tail_rms = [
            -19.2_f32, -20.1, -21.0, -22.0, -23.0, -23.95, -22.87, -23.20, -22.90, -23.40, -23.10,
            -23.50, -23.30, -23.60, -23.80,
        ];
        for (i, &rms) in deep_tail_rms.iter().enumerate() {
            let dec = verifier.step(&bm7_probs, &bass_b, &bm7_cqt, true, rms, 1.60, 0.04);
            assert_eq!(
                dec.latched_symbol, "D",
                "Deep-tail +1.08 dB comb ripple must not unlock Bm7 at hop {i} (rms={rms})"
            );
            assert_eq!(dec.verified_count, 1);
        }

        // Now a genuine fresh Am strum (`+2.5 dB` above `-23.95` -> `-21.45 dB`) unlocks and latches Am
        let am_probs = make_probs_for_chord(9, ChordQuality::Min, 0.88, 2, 0.04);
        let bass_a = make_bass_probs(9, 0.90, 9);
        let am_cqt = make_a_min_cqt();
        let mut latched_am = false;
        for _ in 0..16 {
            let dec = verifier.step(&am_probs, &bass_a, &am_cqt, true, -21.45, 1.70, 0.12);
            if dec.latched_symbol == "Am" && dec.newly_verified {
                latched_am = true;
            }
        }
        assert!(
            latched_am,
            "Genuine +2.5 dB strum after deep decay must still unlock decay_tail and latch Am"
        );
    }

    #[test]
    fn test_06n_single_strum_am7_triad_fallback_never_double_emits() {
        // Reproduces Playwright Scenario 15 Window 3 (`Am7 x02010`, single strum, NO re-strum):
        // Window 1 has borderline `e(G) ~ 0.058 < ext_thr = 0.0652`, so `triad_fallback` latches
        // `"Am"`. 3..15 hops later during the same single strum's decaying sustain (with `bnd < 0.25`
        // and NO rebound), open G3 decays slower so `e(G)` rises slightly (`0.058 -> 0.082`) while
        // neural strongly predicts `Am7` (`0.78`). Must NEVER double-emit `["Am", "Am7"]`!
        let am7_probs = make_probs_mix(&[
            (encode_chord_state(9, ChordQuality::Min7), 0.78),
            (encode_chord_state(9, ChordQuality::Min), 0.14),
        ]);
        let bass_a = make_bass_probs(9, 0.90, 9);
        // Borderline G3 (~5.4% chroma -> triad_fallback latches Am)
        let am7_initial_cqt = make_cqt_from_notes(&[
            (9, 0, 2.0),  // A2
            (4, 1, 1.8),  // E3
            (9, 1, 1.7),  // A3
            (0, 2, 1.7),  // C4
            (7, 1, 0.62), // G3 borderline (< 0.0652)
        ]);
        // Settling sustain of the SAME strum: G3 slightly stronger (~8.2% chroma, delta ~ +0.028 < 0.045)
        let am7_sustain_cqt = make_cqt_from_notes(&[
            (9, 0, 1.9),
            (4, 1, 1.7),
            (9, 1, 1.6),
            (0, 2, 1.6),
            (7, 1, 0.78),
        ]);

        let mut verifier = TwoStageChordVerifier::new(TwoStageConfig {
            vocab_mode: LiveVocabMode::Pro,
            ..TwoStageConfig::default()
        });
        let mut verified_syms: Vec<String> = Vec::new();

        // Single strum attack + sustain window (9 hops, peak -17.8 dB)
        for &rms in &[
            -18.2_f32, -17.8, -18.0, -18.3, -18.6, -18.8, -19.0, -19.2, -19.4,
        ] {
            let dec = verifier.step_with_boundary(
                &am7_probs,
                &bass_a,
                &am7_initial_cqt,
                true,
                rms,
                1.72,
                0.08,
                0.05,
            );
            if dec.newly_verified {
                verified_syms.push(dec.latched_symbol.clone());
            }
        }
        assert_eq!(
            verified_syms,
            vec!["Am"],
            "Setup: borderline Am7 window should latch Am via triad_fallback"
        );

        // Next 25 hops of the SAME single decaying strum (including shallow comb ripples & bnd=0.18)
        let sustain_rms = [
            -19.5_f32, -19.4, -19.7, -19.6, -19.9, -19.8, -20.1, -20.0, -20.3, -20.4, -20.6, -20.5,
            -20.9, -21.2, -21.5, -21.8, -22.1, -22.5, -22.9, -23.3, -23.7, -24.1, -24.5, -24.9,
            -25.3,
        ];
        for (i, &rms) in sustain_rms.iter().enumerate() {
            let dec = verifier.step_with_boundary(
                &am7_probs,
                &bass_a,
                &am7_sustain_cqt,
                true,
                rms,
                1.68,
                0.04,
                0.18,
            );
            if dec.newly_verified {
                verified_syms.push(dec.latched_symbol.clone());
            }
            assert_eq!(
                dec.latched_symbol, "Am",
                "Single-strum Am7 sustain must NEVER double-emit Am7 at hop {i} (rms={rms}, rearm={})",
                dec.last_rearm
            );
        }
        assert_eq!(
            verified_syms.len(),
            1,
            "Must emit exactly 1 verification, got {verified_syms:?}"
        );
    }

    #[test]
    fn test_rfc0015_simple_mode_power5_third_protection_rescues_detuned_am_and_g() {
        // Reproduces Scenario 14 W2 (`-22c` detuned `Am x02210`): `v1.3-AcousticPro` briefly ranks
        // `A5` above `Am` during early sustain while C4 (minor 3rd) clearly rings in `1.0x` CQT.
        let detune = -0.22_f64;
        let am_detuned_frames = synth_voicing_cqt_frames(
            &[
                (45.0 + detune, 1.0), // A2
                (52.0 + detune, 0.9), // E3
                (57.0 + detune, 0.9), // A3
                (60.0 + detune, 0.9), // C4 (minor 3rd)
                (64.0 + detune, 0.8), // E4
            ],
            false,
        );
        let am_p5_probs = make_probs_mix(&[
            (encode_chord_state(9, ChordQuality::Power5), 0.56),
            (encode_chord_state(9, ChordQuality::Min), 0.34),
            (encode_chord_state(0, ChordQuality::Maj), 0.04),
        ]);
        let bass_a = make_bass_probs(9, 0.90, 9);
        let d_am = run_verifier_on_frames(
            LiveVocabMode::Simple,
            false,
            &am_p5_probs,
            &bass_a,
            &am_detuned_frames,
        );
        assert_eq!(
            d_am.stage_state,
            TwoStageState::Verified,
            "Detuned Am in Simple mode must verify cleanly: {}",
            d_am.last_reject_reason
        );
        assert_eq!(d_am.latched_symbol, "Am");
        assert_eq!(d_am.quality_path, "acoustic_rescue");

        // Same protection for Major triad (`G 320003`) when neural transiently leans `G5`:
        let g_frames = synth_voicing_cqt_frames(
            &[
                (43.0, 1.0),  // G2
                (47.0, 0.9),  // B2 (major 3rd)
                (50.0, 0.9),  // D3
                (55.0, 0.9),  // G3
                (59.0, 0.85), // B3 (major 3rd)
                (67.0, 0.8),  // G4
            ],
            false,
        );
        let g_p5_probs = make_probs_mix(&[
            (encode_chord_state(7, ChordQuality::Power5), 0.58),
            (encode_chord_state(7, ChordQuality::Maj), 0.30),
        ]);
        let bass_g = make_bass_probs(7, 0.90, 7);
        let d_g = run_verifier_on_frames(
            LiveVocabMode::Simple,
            false,
            &g_p5_probs,
            &bass_g,
            &g_frames,
        );
        assert_eq!(
            d_g.stage_state,
            TwoStageState::Verified,
            "G triad in Simple mode must verify cleanly: {}",
            d_g.last_reject_reason
        );
        assert_eq!(d_g.latched_symbol, "G");
    }

    #[test]
    fn test_rfc0015_simple_mode_preserves_genuine_power5_chords() {
        // Genuine 2-PC power chords (`E5 = E2+B2+E3`, `A5 = A2+E3+A3`) have NO played 3rd
        // and MUST still verify strictly as `E5` / `A5` in `Simple` mode.
        let e5_frames = synth_voicing_cqt_frames(&[(40.0, 1.0), (47.0, 0.95), (52.0, 0.90)], false);
        let e5_probs = make_probs_mix(&[
            (encode_chord_state(4, ChordQuality::Power5), 0.82),
            (encode_chord_state(4, ChordQuality::Maj), 0.08),
            (encode_chord_state(4, ChordQuality::Min), 0.05),
        ]);
        let bass_e = make_bass_probs(4, 0.90, 4);
        let d_e5 =
            run_verifier_on_frames(LiveVocabMode::Simple, false, &e5_probs, &bass_e, &e5_frames);
        assert_eq!(
            d_e5.stage_state,
            TwoStageState::Verified,
            "Genuine E5 must verify cleanly: {}",
            d_e5.last_reject_reason
        );
        assert_eq!(d_e5.latched_symbol, "E5");
        assert_eq!(d_e5.quality_path, "neural");

        let a5_frames = synth_voicing_cqt_frames(&[(45.0, 1.0), (52.0, 0.95), (57.0, 0.90)], false);
        let a5_probs = make_probs_mix(&[
            (encode_chord_state(9, ChordQuality::Power5), 0.84),
            (encode_chord_state(9, ChordQuality::Min), 0.08),
        ]);
        let bass_a = make_bass_probs(9, 0.90, 9);
        let d_a5 =
            run_verifier_on_frames(LiveVocabMode::Simple, false, &a5_probs, &bass_a, &a5_frames);
        assert_eq!(
            d_a5.stage_state,
            TwoStageState::Verified,
            "Genuine A5 must verify cleanly: {}",
            d_a5.last_reject_reason
        );
        assert_eq!(d_a5.latched_symbol, "A5");
        assert_eq!(d_a5.quality_path, "neural");
    }
}
