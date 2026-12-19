//! Offline File Studio Song Decoder (`Stage 06O`, 0-GPU).
//!
//! Strictly additive and isolated from [`crate::viterbi::FactoredHsmm`] so that `shared/LOCKS.json`,
//! `300/300` Golden Vectors, and offline `P1/P2/P3` parity remain 100% bit-exact untouched.
//!
//! Combines two validated 0-GPU pillars (no K-S key prior, no Pass-2 ONNX re-inference):
//! 1. **Fix 1 — Boundary-Coupled Margin-Adaptive Emission-Scaled Song HSMM:**
//!    - Projects emissions cleanly into `Simple` / `Standard` / `Pro` vocabulary tiers.
//!    - Scales overlapping `W=32` emissions by `gamma_em = 0.34`, adapts the non-boundary wall
//!      `lambda_nb` to the song's median active root log-odds margin (supporting both sharper
//!      Track B and softer KD Track A without swallowing fast `1.0 s` 2-beat bars), uses a smooth
//!      state-agnostic song duration prior (`d < 10` short-chip ramp, broad `14..=64` plateau,
//!      `p_tail = 0.96`), absorbs `< 10`-frame non-boundary blips, and splits clean `>= 14`-frame
//!      verified bass walks (`G -> G/B`) inside sustained chords.
//! 2. **Fix 2 — Segment-Interior Tail-Free Rescore + Cardinality-Neutral Chroma + `P1.4a` Guard +
//!    Verified Bass-Root Coherence:**
//!    - Pools the tail-free interior `[t_c0, t_c1)` with a `0.5 -> 1.0` ramp.
//!    - Scores allowed chords with cardinality-neutral acoustic penalties (`-1.6 * ooc - 2.0 * miss`),
//!      `P1.4a` Third-Protection against `Maj/Min -> Power5` collapse, `maj7` 3rd-overtone guard,
//!      verified bass-root coherence (`+0.55` root match, `-1.20` exotic `hdim7/dim/aug/5` inversions),
//!      key-agnostic mild rare-quality regularizer, and strict `p_bass >= 0.65` + Octave-Order slash
//!      emission, followed by adjacent identical-segment coalescing.

use serde::{Deserialize, Serialize};

use crate::noise_gate::{
    compute_whitened_cqt_1x, is_maj7_likely_third_overtone, lowest_prominent_pitch_class,
    verify_octave_order_slash_bass,
};
use crate::two_stage::extract_cqt_chroma_12;
use crate::viterbi::{
    decode_chord_state, decode_conditioned_bass, encode_chord_state, ChordQuality, ChordSegment,
    HsmmDecodeResult,
};
use crate::{
    FretCraftError, HOP_SIZE, NO_CHORD_STATE, NUM_BASS_CLASSES, NUM_CHORD_STATES, NUM_CQT_BINS,
    NUM_QUALITIES, NUM_ROOTS, TARGET_SAMPLE_RATE,
};

/// Reference hop duration at `22_050 Hz / 1024` (~`46.44 ms`).
const REF_HOP_SEC: f32 = (HOP_SIZE as f32) / (TARGET_SAMPLE_RATE as f32);

/// Geometric duration tail factor (`p_tail = 0.985`) starting at `d_plateau` (`14` frames):
/// nearly flat across `14..120+` frames (`-0.12 nats` @ 22fr, `-1.53 nats` @ 115fr ballad bars)
/// while keeping exact Semi-Markov DP under `< 20 ms` for a 5706-frame song in release WASM.
const SONG_P_TAIL: f64 = 0.985;

/// Emission autocorrelation scale accounting for `W = 32` overlapping Conformer windows.
const GAMMA_EM: f64 = 0.30;

/// Mild contrastive boundary reward (nats) applied at strong boundary peaks (`b_eff -> 1.0`):
/// kept small (`0.5`) so noisy transition blips (`G#aug:7fr`, `E7:8fr`) stay blocked while
/// fast `1.0 s` 2-beat chord changes pass cleanly via margin-adaptive `lambda_nb`.
const LAMBDA_BND_BOOST: f64 = 0.5;

/// Cardinality-neutral acoustic out-of-chord penalty weight.
const W_OOC: f64 = 1.6;

/// Cardinality-neutral acoustic missing-required-tone deficit penalty weight.
const W_MISS: f64 = 2.0;

/// Per-tone chroma energy floor below which a required chord tone is treated as missing.
const MISS_FLOOR: f32 = 0.055;

/// `P1.4a` Third-Protection chroma floor preventing `Power5` from overriding a neural `Maj`/`Min`
/// winner whenever the chord's 3rd is audibly present.
const POWER5_THIRD_FLOOR: f32 = 0.025;

/// `maj7` 3rd-harmonic overtone guard penalty (nats).
const MAJ7_OT_PENALTY: f64 = 0.85;

/// Verified bass-root coherence bonus when `root == verified_bass` (nats).
const BETA_BASS: f64 = 0.55;

/// Penalty applied to exotic `hdim7`/`dim`/`aug`/`5` slash inversions (`root != verified_bass`).
const EXOTIC_INV_PENALTY: f64 = 1.20;

/// Minimum interior bass probability required for bass-root coherence.
const BASS_COHERENCE_MIN_PROB: f64 = 0.55;

/// Strict minimum interior bass probability required to emit a slash bass (`bass != root`).
const SLASH_EMIT_MIN_PROB: f64 = 0.65;

/// File Studio vocabulary complexity tier (`Simple` / `Standard` / `Pro`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudioVocabMode {
    /// Beginner UG-style triads (`Maj`, `Min`, `Power5`, `N`; no slash inversions).
    Simple,
    /// Pop/rock standard (`Maj`, `Min`, `7`, `maj7`, `m7`, `sus2`, `sus4`, `5`, `N`; excludes `dim/hdim7/aug`).
    Standard,
    /// Full 133-state chord vocabulary (default for backward compatibility).
    #[default]
    Pro,
}

impl StudioVocabMode {
    /// Parses a UI / WASM vocabulary mode string (supports English and Indonesian aliases).
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "simple" | "beginner" | "dasar" | "pemula" => Self::Simple,
            "standard" | "standar" | "intermediate" | "menengah" => Self::Standard,
            _ => Self::Pro,
        }
    }
}

#[inline]
fn is_quality_allowed(q: ChordQuality, mode: StudioVocabMode) -> bool {
    match mode {
        StudioVocabMode::Simple => matches!(
            q,
            ChordQuality::Maj | ChordQuality::Min | ChordQuality::Power5
        ),
        StudioVocabMode::Standard => !matches!(
            q,
            ChordQuality::Hdim7 | ChordQuality::Dim | ChordQuality::Aug
        ),
        StudioVocabMode::Pro => true,
    }
}

/// Maps any chord quality to its allowed parent quality in `mode` for clean probability folding.
#[inline]
fn map_quality_to_vocab(q: ChordQuality, mode: StudioVocabMode) -> ChordQuality {
    match mode {
        StudioVocabMode::Pro => q,
        StudioVocabMode::Standard => match q {
            ChordQuality::Hdim7 => ChordQuality::Min7,
            ChordQuality::Dim => ChordQuality::Min,
            ChordQuality::Aug => ChordQuality::Maj,
            other => other,
        },
        StudioVocabMode::Simple => match q {
            ChordQuality::Min | ChordQuality::Min7 | ChordQuality::Hdim7 | ChordQuality::Dim => {
                ChordQuality::Min
            }
            ChordQuality::Power5 => ChordQuality::Power5,
            ChordQuality::Maj
            | ChordQuality::Dom7
            | ChordQuality::Maj7
            | ChordQuality::Aug
            | ChordQuality::Sus2
            | ChordQuality::Sus4 => ChordQuality::Maj,
        },
    }
}

#[inline]
fn rare_quality_penalty(q: ChordQuality) -> f64 {
    match q {
        ChordQuality::Hdim7 | ChordQuality::Dim | ChordQuality::Aug => -0.45,
        ChordQuality::Sus2 | ChordQuality::Sus4 | ChordQuality::Power5 => -0.15,
        ChordQuality::Maj
        | ChordQuality::Min
        | ChordQuality::Dom7
        | ChordQuality::Maj7
        | ChordQuality::Min7 => 0.0,
    }
}

#[inline]
fn sanitize_lp(v: f32) -> f64 {
    if v.is_finite() {
        f64::from(v)
    } else {
        -30.0
    }
}

fn log_softmax_slice(src: &[f64], dst: &mut [f64]) {
    let mut max_v = f64::NEG_INFINITY;
    for &v in src {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        let uni = -(src.len().max(1) as f64).ln();
        dst.fill(uni);
        return;
    }
    let mut sum_exp = 0.0_f64;
    for &v in src {
        if v.is_finite() {
            sum_exp += (v - max_v).exp();
        }
    }
    let log_norm = max_v + sum_exp.max(1e-30).ln();
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = if v.is_finite() {
            v - log_norm
        } else {
            f64::NEG_INFINITY
        };
    }
}

/// Computes the song's median active-frame top1-vs-top2 **root** log-odds margin on the raw
/// unprojected 133-state log-probs so `lambda_nb` adapts cleanly to model temperature (`Track B`
/// vs softer KD `Track A`) without depending on `vocab_mode`.
fn compute_median_active_root_margin(raw_log_probs_flat: &[f32], num_frames: usize) -> f64 {
    let mut margins = Vec::with_capacity(num_frames);
    let mut root_mass = [0.0_f64; NUM_ROOTS];

    for t in 0..num_frames {
        let row = &raw_log_probs_flat[t * NUM_CHORD_STATES..(t + 1) * NUM_CHORD_STATES];
        let mut max_v = f64::NEG_INFINITY;
        let mut best_s = NO_CHORD_STATE;
        for (s, &v) in row.iter().enumerate() {
            let fv = sanitize_lp(v);
            if fv > max_v {
                max_v = fv;
                best_s = s;
            }
        }
        if best_s == NO_CHORD_STATE || !max_v.is_finite() {
            continue;
        }
        root_mass.fill(0.0);
        for (r, slot) in root_mass.iter_mut().enumerate() {
            let base = r * NUM_QUALITIES;
            let mut acc = 0.0_f64;
            for q in 0..NUM_QUALITIES {
                let diff = sanitize_lp(row[base + q]) - max_v;
                if diff > -16.0 {
                    acc += diff.exp();
                }
            }
            *slot = acc;
        }
        let mut top1 = 0.0_f64;
        let mut top2 = 0.0_f64;
        for &m in &root_mass {
            if m > top1 {
                top2 = top1;
                top1 = m;
            } else if m > top2 {
                top2 = m;
            }
        }
        if top1 > 1e-12 {
            let m_t = (top1 / top2.max(1e-12)).ln();
            if m_t.is_finite() {
                margins.push(m_t);
            }
        }
    }

    if margins.is_empty() {
        return 3.2;
    }
    margins.sort_by(|a, b| a.total_cmp(b));
    let mid = margins.len() / 2;
    if margins.len() % 2 == 1 {
        margins[mid]
    } else {
        0.5 * (margins[mid - 1] + margins[mid])
    }
}

/// Projects each frame's 133-state log-probs cleanly into `vocab_mode`, returning a flat
/// `[T * 133]` log-probability table and the list of active state indices.
fn project_emissions_to_vocab(
    raw_log_probs_flat: &[f32],
    num_frames: usize,
    vocab_mode: StudioVocabMode,
) -> (Vec<f64>, Vec<usize>) {
    let mut active_states = Vec::with_capacity(NUM_CHORD_STATES);
    let mut state_map = [NO_CHORD_STATE; NUM_CHORD_STATES];
    for r in 0..NUM_ROOTS {
        for q_idx in 0..NUM_QUALITIES {
            let s = r * NUM_QUALITIES + q_idx;
            let q = ChordQuality::from_index(q_idx).unwrap_or(ChordQuality::Maj);
            let mapped_q = map_quality_to_vocab(q, vocab_mode);
            state_map[s] = encode_chord_state(r as u8, mapped_q);
            if is_quality_allowed(q, vocab_mode) {
                active_states.push(s);
            }
        }
    }
    active_states.push(NO_CHORD_STATE);

    let mut out = vec![f64::NEG_INFINITY; num_frames * NUM_CHORD_STATES];
    if vocab_mode == StudioVocabMode::Pro {
        for t in 0..num_frames {
            let src = &raw_log_probs_flat[t * NUM_CHORD_STATES..(t + 1) * NUM_CHORD_STATES];
            let mut max_v = f64::NEG_INFINITY;
            for &v in src {
                let fv = sanitize_lp(v);
                if fv > max_v {
                    max_v = fv;
                }
            }
            let mut sum_exp = 0.0_f64;
            for &v in src {
                let diff = sanitize_lp(v) - max_v;
                if diff > -16.0 {
                    sum_exp += diff.exp();
                }
            }
            let log_norm = max_v + sum_exp.max(1e-30).ln();
            let dst = &mut out[t * NUM_CHORD_STATES..(t + 1) * NUM_CHORD_STATES];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = sanitize_lp(v) - log_norm;
            }
        }
        return (out, active_states);
    }

    let mut folded = [0.0_f64; NUM_CHORD_STATES];
    for t in 0..num_frames {
        let src = &raw_log_probs_flat[t * NUM_CHORD_STATES..(t + 1) * NUM_CHORD_STATES];
        let mut max_v = f64::NEG_INFINITY;
        for &v in src {
            let fv = sanitize_lp(v);
            if fv > max_v {
                max_v = fv;
            }
        }
        folded.fill(0.0);
        let mut sum_p = 0.0_f64;
        for (s, &v) in src.iter().enumerate() {
            let diff = sanitize_lp(v) - max_v;
            if diff > -16.0 {
                let p = diff.exp();
                folded[state_map[s]] += p;
                sum_p += p;
            }
        }
        let inv_sum = 1.0 / sum_p.max(1e-30);
        let dst = &mut out[t * NUM_CHORD_STATES..(t + 1) * NUM_CHORD_STATES];
        for &s in &active_states {
            dst[s] = (folded[s] * inv_sum).max(1e-30).ln();
        }
    }
    (out, active_states)
}

/// Fast `< 0.5 ms` per-frame 12-bin chroma folded directly from raw `log1p` CQT (`D2..A#5`) for
/// causal-free boundary novelty detection (`1 - cos(prev_4, next_4)`).
fn compute_effective_boundaries(
    boundary_probs: &[f32],
    raw_log_cqt_flat: &[f32],
    num_frames: usize,
) -> Vec<f64> {
    // 1. Fold 44 semitones (88 bins, D2..A#5) into L2-ready 12-bin chroma per frame (zero exp_m1)
    let mut chroma = vec![[0.0_f32; NUM_ROOTS]; num_frames];
    for (t, ch) in chroma.iter_mut().enumerate() {
        let row = &raw_log_cqt_flat[t * NUM_CQT_BINS..(t + 1) * NUM_CQT_BINS];
        for s in 0..44_usize {
            let cb = s * 2;
            let v = row[cb];
            if v > 0.0 && v.is_finite() {
                let pc = (s + 2) % NUM_ROOTS; // bin 0 = D2 (pc = 2)
                ch[pc] += v * v;
            }
        }
    }

    // 2. Acoustic chroma novelty: `1 - cos(mean_c[t-4..t], mean_c[t..t+4])` clamped to `[0, 1]`
    const WIN: usize = 4;
    let mut nov = vec![0.0_f64; num_frames];
    for (t, slot) in nov.iter_mut().enumerate() {
        if t == 0 || t >= num_frames {
            continue;
        }
        let lo = t.saturating_sub(WIN);
        let hi = (t + WIN).min(num_frames);
        if lo == t || hi == t {
            continue;
        }
        let mut a = [0.0_f64; NUM_ROOTS];
        let mut b = [0.0_f64; NUM_ROOTS];
        for fr in &chroma[lo..t] {
            for pc in 0..NUM_ROOTS {
                a[pc] += f64::from(fr[pc]);
            }
        }
        for fr in &chroma[t..hi] {
            for pc in 0..NUM_ROOTS {
                b[pc] += f64::from(fr[pc]);
            }
        }
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for pc in 0..NUM_ROOTS {
            dot += a[pc] * b[pc];
            na += a[pc] * a[pc];
            nb += b[pc] * b[pc];
        }
        if na > 1e-10 && nb > 1e-10 {
            let cos = (dot / (na * nb).sqrt()).clamp(-1.0, 1.0);
            *slot = (1.0 - cos).clamp(0.0, 1.0);
        }
    }

    // 3. `b_eff[t] = max(max_pool_±1(boundary_probs)[t], 0.5 * nov[t])` clamped `[0, 1]`
    let mut b_eff = vec![0.0_f64; num_frames];
    for t in 0..num_frames {
        let b0 = if boundary_probs[t].is_finite() {
            f64::from(boundary_probs[t]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut mp = b0;
        if t > 0 && boundary_probs[t - 1].is_finite() {
            mp = mp.max(f64::from(boundary_probs[t - 1]).clamp(0.0, 1.0));
        }
        if t + 1 < num_frames && boundary_probs[t + 1].is_finite() {
            mp = mp.max(f64::from(boundary_probs[t + 1]).clamp(0.0, 1.0));
        }
        b_eff[t] = mp.max(0.5 * nov[t]).clamp(0.0, 1.0);
    }
    b_eff
}

/// Smooth state-agnostic song duration log-prior (`d_max = d_plateau`, `p_tail = 0.985`):
/// strong short-duration penalty for `d < d_short` (`10` frames ≈ `0.46 s`), gentle ramp
/// `10..d_plateau`, and exact near-flat geometric tail `p_tail = 0.985` for `d >= d_plateau` so
/// both `18–24`-frame 2-beat bars and `115`-frame ballad bars stay intact in `< 20 ms`.
fn build_smooth_song_duration_log_prior(d_short: usize, d_plateau: usize) -> (Vec<f64>, f64) {
    let ds = d_short.max(2);
    let dp = d_plateau.max(ds + 1);
    let mut raw = vec![1.0_f64; dp];
    for (idx, slot) in raw.iter_mut().enumerate() {
        let d = idx + 1;
        if d < ds {
            let deficit = (ds - d) as f64 / (ds - 1) as f64;
            *slot = (-4.0 * deficit * deficit).exp();
        } else if d < dp {
            let frac = (d - ds) as f64 / (dp - ds) as f64;
            *slot = 0.82 + 0.18 * frac;
        } else {
            *slot = 1.0;
        }
    }
    let prefix_mass: f64 = raw[..dp - 1].iter().sum();
    let total_mass = prefix_mass + raw[dp - 1] / (1.0 - SONG_P_TAIL);
    let log_d: Vec<f64> = raw.iter().map(|&v| (v / total_mass).ln()).collect();
    (log_d, SONG_P_TAIL.ln())
}

/// Adaptive tail-free interior `[ic0, ic1)` inside segment `[start, start + dur)`.
fn clean_interior_range(start: usize, dur: usize) -> (usize, usize) {
    if dur <= 4 {
        return (start, start + dur);
    }
    let front_skip = if dur >= 36 {
        24.min(dur / 2)
    } else if dur >= 20 {
        dur / 3
    } else {
        3.min(dur / 4)
    };
    let back_skip = if dur >= 16 { 2 } else { 0 };
    let ic0 = start + front_skip;
    let ic1 = (start + dur).saturating_sub(back_skip).max(ic0 + 1);
    (ic0, ic1)
}

/// Fix 1: Exact `O(T * S_active * d_plateau)` boundary-coupled emission-scaled Song HSMM with
/// precomputed `entry - prefix` and unit-stride L1-cache-friendly inner loops (`< 20 ms` on 5706
/// frames in release WASM).
fn decode_boundary_hsmm(
    proj_lp_flat: &[f64],
    active_states: &[usize],
    b_eff: &[f64],
    lambda_nb: f64,
    d_short: usize,
    d_plateau: usize,
) -> (f64, Vec<ChordSegment>) {
    let t_len = b_eff.len();
    let s_act = active_states.len();
    let (log_d, log_p_tail) = build_smooth_song_duration_log_prior(d_short, d_plateau);
    let d_max = log_d.len();
    let log_init = -(NUM_CHORD_STATES as f64).ln();
    let log_base_trans = -((NUM_CHORD_STATES - 1) as f64).ln();

    // Compact prefix sums strictly over `active_states` so `Simple` (37) / `Standard` (97) /
    // `Pro` (133) all run with 100% unit-stride contiguous slices.
    let mut prefix = vec![0.0_f64; (t_len + 1) * s_act];
    for t in 0..t_len {
        let p_prev = t * s_act;
        let p_cur = (t + 1) * s_act;
        let e_off = t * NUM_CHORD_STATES;
        for (si, &s) in active_states.iter().enumerate() {
            prefix[p_cur + si] = prefix[p_prev + si] + GAMMA_EM * proj_lp_flat[e_off + s];
        }
    }

    // `emp[t * s_act + si] = entry[t * s_act + si] - prefix[t * s_act + si]` eliminates one
    // memory stream and subtraction from the inner duration loop.
    let mut emp = vec![f64::NEG_INFINITY; t_len * s_act];
    let mut entry_prev = vec![0_u16; t_len * s_act];
    let mut exit = vec![f64::NEG_INFINITY; t_len * s_act];
    let mut best_dur = vec![1_u16; t_len * s_act];

    let mut prev_tail = vec![f64::NEG_INFINITY; s_act];
    let mut prev_tail_len = vec![0_u16; s_act];
    let mut cur_tail = vec![f64::NEG_INFINITY; s_act];
    let mut cur_tail_len = vec![0_u16; s_act];

    let mut best_sc_row = vec![f64::NEG_INFINITY; s_act];
    let mut best_d_row = vec![1_u16; s_act];

    for t in 0..t_len {
        // 1. O(S_act) Entry step (uniform inter-segment transition + contrastive boundary term)
        let cur_off = t * s_act;
        let pref_cur = &prefix[cur_off..cur_off + s_act];
        if t == 0 {
            let emp_cur = &mut emp[cur_off..cur_off + s_act];
            for si in 0..s_act {
                emp_cur[si] = log_init - pref_cur[si];
            }
        } else {
            let prev_row = &exit[(t - 1) * s_act..t * s_act];
            let mut best1_val = f64::NEG_INFINITY;
            let mut best1_si = 0_usize;
            let mut best2_val = f64::NEG_INFINITY;
            let mut best2_si = 1_usize.min(s_act.saturating_sub(1));
            for (si, &v) in prev_row.iter().enumerate() {
                if v > best1_val {
                    best2_val = best1_val;
                    best2_si = best1_si;
                    best1_val = v;
                    best1_si = si;
                } else if v > best2_val {
                    best2_val = v;
                    best2_si = si;
                }
            }
            let wall = LAMBDA_BND_BOOST * b_eff[t] - lambda_nb * (1.0 - b_eff[t]);
            let trans_bonus = log_base_trans + wall;
            let v1 = best1_val + trans_bonus;
            let v2 = best2_val + trans_bonus;
            let emp_cur = &mut emp[cur_off..cur_off + s_act];
            let prev_cur = &mut entry_prev[cur_off..cur_off + s_act];
            for si in 0..s_act {
                if si != best1_si {
                    emp_cur[si] = v1 - pref_cur[si];
                    prev_cur[si] = best1_si as u16;
                } else {
                    emp_cur[si] = v2 - pref_cur[si];
                    prev_cur[si] = best2_si as u16;
                }
            }
        }

        // 2. Geometric tail step (`d >= d_max`)
        cur_tail.fill(f64::NEG_INFINITY);
        cur_tail_len.fill(0);
        let p_end_row = &prefix[(t + 1) * s_act..(t + 2) * s_act];
        if t + 1 >= d_max {
            let start_d = t + 1 - d_max;
            let emp_start = &emp[start_d * s_act..(start_d + 1) * s_act];
            let p_prev_row = &prefix[t * s_act..(t + 1) * s_act];
            let dmax_log = log_d[d_max - 1];
            let can_ext = t >= d_max;
            for si in 0..s_act {
                let cand_at = emp_start[si] + dmax_log + p_end_row[si];
                let cand_ext = if can_ext && usize::from(prev_tail_len[si]) >= d_max {
                    prev_tail[si] + log_p_tail + (p_end_row[si] - p_prev_row[si])
                } else {
                    f64::NEG_INFINITY
                };
                if cand_at >= cand_ext {
                    cur_tail[si] = cand_at;
                    cur_tail_len[si] = d_max as u16;
                } else {
                    cur_tail[si] = cand_ext;
                    cur_tail_len[si] = prev_tail_len[si].saturating_add(1);
                }
            }
        }

        // 3. Unit-stride L1-cache-friendly exit step (`d` outer `1..13`, `si` inner)
        let max_exp = (t + 1).min(d_max - 1);
        best_sc_row.fill(f64::NEG_INFINITY);
        best_d_row.fill(1);
        for d in 1..=max_exp {
            let start = t + 1 - d;
            let ld = log_d[d - 1];
            let emp_row = &emp[start * s_act..(start + 1) * s_act];
            let d_u16 = d as u16;
            for si in 0..s_act {
                let sc = emp_row[si] + ld;
                if sc > best_sc_row[si] {
                    best_sc_row[si] = sc;
                    best_d_row[si] = d_u16;
                }
            }
        }
        for si in 0..s_act {
            best_sc_row[si] += p_end_row[si];
        }
        if t + 1 >= d_max {
            for si in 0..s_act {
                if cur_tail[si] > best_sc_row[si] {
                    best_sc_row[si] = cur_tail[si];
                    best_d_row[si] = cur_tail_len[si];
                }
            }
        }
        exit[cur_off..cur_off + s_act].copy_from_slice(&best_sc_row);
        best_dur[cur_off..cur_off + s_act].copy_from_slice(&best_d_row);

        std::mem::swap(&mut prev_tail, &mut cur_tail);
        std::mem::swap(&mut prev_tail_len, &mut cur_tail_len);
    }

    // Backtrack
    let last_row = &exit[(t_len - 1) * s_act..t_len * s_act];
    let mut cur_si = 0_usize;
    let mut total_score = f64::NEG_INFINITY;
    for (si, &v) in last_row.iter().enumerate() {
        if v > total_score {
            total_score = v;
            cur_si = si;
        }
    }

    let mut segments = Vec::new();
    let mut cur_end = t_len;
    while cur_end > 0 {
        let t_idx = cur_end - 1;
        let d = usize::from(best_dur[t_idx * s_act + cur_si])
            .max(1)
            .min(cur_end);
        let start = cur_end - d;
        segments.push(ChordSegment {
            state: active_states[cur_si],
            start_frame: start,
            duration: d,
            bass: None,
        });
        if start > 0 {
            cur_si = usize::from(entry_prev[start * s_act + cur_si]);
        }
        cur_end = start;
    }
    segments.reverse();
    (total_score, segments)
}

/// Absorbs residual `< blip_max_frames` non-`N` segments whose both edges have `b_eff < 0.42`
/// into the better-matching neighbor, then coalesces adjacent identical states.
fn merge_non_boundary_blips(
    mut segments: Vec<ChordSegment>,
    proj_lp_flat: &[f64],
    b_eff: &[f64],
    blip_max_frames: usize,
) -> Vec<ChordSegment> {
    let t_len = b_eff.len();
    let mut merged: Vec<ChordSegment> = Vec::with_capacity(segments.len());

    let mut i = 0;
    while i < segments.len() {
        let seg = segments[i];
        let has_prev = !merged.is_empty();
        let has_next = i + 1 < segments.len();
        if seg.state != NO_CHORD_STATE && seg.duration < blip_max_frames && has_prev && has_next {
            let b_start = b_eff[seg.start_frame];
            let b_end = b_eff[(seg.start_frame + seg.duration).min(t_len - 1)];
            if b_start < 0.42 && b_end < 0.42 {
                let prev_state = merged[merged.len() - 1].state;
                let next_state = segments[i + 1].state;
                let mut s_prev = 0.0_f64;
                let mut s_next = 0.0_f64;
                for f in seg.start_frame..seg.start_frame + seg.duration {
                    let off = f * NUM_CHORD_STATES;
                    s_prev += proj_lp_flat[off + prev_state];
                    s_next += proj_lp_flat[off + next_state];
                }
                if s_prev >= s_next {
                    merged.last_mut().unwrap().duration += seg.duration;
                } else {
                    segments[i + 1].start_frame = seg.start_frame;
                    segments[i + 1].duration += seg.duration;
                }
                i += 1;
                continue;
            }
        }
        if let Some(last) = merged.last_mut() {
            if last.state == seg.state {
                last.duration += seg.duration;
                i += 1;
                continue;
            }
        }
        merged.push(seg);
        i += 1;
    }
    merged
}

/// Checks whether a sub-range `[f0, f1)` has strong verified bass consistency on `bass_pc`
/// (`mean p_bass >= 0.65` and Octave-Order verified when `bass_pc != root_pc`).
fn verify_half_bass(
    f0: usize,
    f1: usize,
    root_pc: u8,
    bass_pc: u8,
    bass_log_probs_flat: &[f32],
    raw_log_cqt_flat: &[f32],
) -> bool {
    let cnt = f1.saturating_sub(f0);
    if cnt == 0 {
        return false;
    }
    let mut avg_bass = [0.0_f64; NUM_BASS_CLASSES];
    for f in f0..f1 {
        let row = &bass_log_probs_flat[f * NUM_BASS_CLASSES..(f + 1) * NUM_BASS_CLASSES];
        for (a, &v) in avg_bass.iter_mut().zip(row.iter()) {
            *a += sanitize_lp(v);
        }
    }
    let inv = 1.0 / cnt as f64;
    for a in &mut avg_bass {
        *a *= inv;
    }
    let mut norm = [0.0_f64; NUM_BASS_CLASSES];
    log_softmax_slice(&avg_bass, &mut norm);
    let p_b = norm[usize::from(bass_pc)].exp();
    if p_b < SLASH_EMIT_MIN_PROB {
        return false;
    }
    if bass_pc == root_pc {
        return true;
    }
    let mut mean_cqt = [0.0_f32; NUM_CQT_BINS];
    for f in f0..f1 {
        let row = &raw_log_cqt_flat[f * NUM_CQT_BINS..(f + 1) * NUM_CQT_BINS];
        for (m, &v) in mean_cqt.iter_mut().zip(row.iter()) {
            if v.is_finite() {
                *m += v;
            }
        }
    }
    let inv_f = 1.0 / cnt as f32;
    for m in &mut mean_cqt {
        *m *= inv_f;
    }
    let whitened = compute_whitened_cqt_1x(&mean_cqt);
    verify_octave_order_slash_bass(&whitened, root_pc, bass_pc)
}

/// Post-HSMM Bass-Walk Split (`G -> G/B`): splits any non-`N` segment (`L >= min_seg_frames`)
/// when `vocab_mode != Simple` and the verified bass pitch class (`p_bass >= 0.65` + Octave-Order
/// verified) shifts cleanly and holds for `>= min_half_frames` on both sides.
fn split_bass_walks_recursive(
    seg: ChordSegment,
    bass_log_probs_flat: &[f32],
    raw_log_cqt_flat: &[f32],
    b_eff: &[f64],
    min_seg_frames: usize,
    min_half_frames: usize,
    out: &mut Vec<ChordSegment>,
) {
    if seg.state >= NO_CHORD_STATE || seg.duration < min_seg_frames {
        out.push(seg);
        return;
    }
    let Some((root_pc, _)) = decode_chord_state(seg.state) else {
        out.push(seg);
        return;
    };

    let len = seg.duration;
    let mut frame_vb: Vec<Option<u8>> = Vec::with_capacity(len);
    let mut bass_buf = [0.0_f64; NUM_BASS_CLASSES];
    let mut bass_norm = [0.0_f64; NUM_BASS_CLASSES];
    let mut cqt_arr = [0.0_f32; NUM_CQT_BINS];

    for off in 0..len {
        let f = seg.start_frame + off;
        let row = &bass_log_probs_flat[f * NUM_BASS_CLASSES..(f + 1) * NUM_BASS_CLASSES];
        for (d, &v) in bass_buf.iter_mut().zip(row.iter()) {
            *d = sanitize_lp(v);
        }
        log_softmax_slice(&bass_buf, &mut bass_norm);
        let mut best_b = 0_usize;
        let mut best_p = 0.0_f64;
        for (b, &lp) in bass_norm[..NUM_ROOTS].iter().enumerate() {
            let p = lp.exp();
            if p > best_p {
                best_p = p;
                best_b = b;
            }
        }
        let vb = if best_p >= SLASH_EMIT_MIN_PROB {
            let b_u8 = best_b as u8;
            if b_u8 == root_pc {
                Some(root_pc)
            } else {
                cqt_arr
                    .copy_from_slice(&raw_log_cqt_flat[f * NUM_CQT_BINS..(f + 1) * NUM_CQT_BINS]);
                let whitened = compute_whitened_cqt_1x(&cqt_arr);
                if verify_octave_order_slash_bass(&whitened, root_pc, b_u8) {
                    Some(b_u8)
                } else {
                    None
                }
            }
        } else {
            None
        };
        frame_vb.push(vb);
    }

    // Prefix counts `[len + 1][12]` for O(len * 12) optimal changepoint search
    let mut pref = vec![[0_u32; NUM_ROOTS]; len + 1];
    for (i, &vb) in frame_vb.iter().enumerate() {
        pref[i + 1] = pref[i];
        if let Some(b) = vb {
            pref[i + 1][usize::from(b)] += 1;
        }
    }

    let min_votes = ((min_half_frames as f64) * 0.72).ceil() as u32;
    let mut best_split: Option<(usize, u8, u8, f64)> = None;

    for sp in min_half_frames..=(len - min_half_frames) {
        let mut bl = 0_usize;
        let mut cl = 0_u32;
        let mut br = 0_usize;
        let mut cr = 0_u32;
        for (b, (&vl, &v_tot)) in pref[sp].iter().zip(pref[len].iter()).enumerate() {
            if vl > cl {
                cl = vl;
                bl = b;
            }
            let vr = v_tot - vl;
            if vr > cr {
                cr = vr;
                br = b;
            }
        }
        if bl == br || cl < min_votes || cr < min_votes {
            continue;
        }
        let ratio_l = f64::from(cl) / (sp as f64);
        let ratio_r = f64::from(cr) / ((len - sp) as f64);
        if ratio_l < 0.65 || ratio_r < 0.65 {
            continue;
        }
        let sc = f64::from(cl + cr) + 2.0 * b_eff[seg.start_frame + sp];
        let replace = match best_split {
            None => true,
            Some((_, _, _, prev_sc)) => sc > prev_sc,
        };
        if replace {
            best_split = Some((sp, bl as u8, br as u8, sc));
        }
    }

    if let Some((sp, bl, br, _)) = best_split {
        let left_ok = verify_half_bass(
            seg.start_frame,
            seg.start_frame + sp,
            root_pc,
            bl,
            bass_log_probs_flat,
            raw_log_cqt_flat,
        );
        let right_ok = verify_half_bass(
            seg.start_frame + sp,
            seg.start_frame + len,
            root_pc,
            br,
            bass_log_probs_flat,
            raw_log_cqt_flat,
        );
        if left_ok && right_ok {
            let left = ChordSegment {
                state: seg.state,
                start_frame: seg.start_frame,
                duration: sp,
                bass: None,
            };
            let right = ChordSegment {
                state: seg.state,
                start_frame: seg.start_frame + sp,
                duration: len - sp,
                bass: None,
            };
            split_bass_walks_recursive(
                left,
                bass_log_probs_flat,
                raw_log_cqt_flat,
                b_eff,
                min_seg_frames,
                min_half_frames,
                out,
            );
            split_bass_walks_recursive(
                right,
                bass_log_probs_flat,
                raw_log_cqt_flat,
                b_eff,
                min_seg_frames,
                min_half_frames,
                out,
            );
            return;
        }
    }

    out.push(seg);
}

/// Fix 2: Segment-Interior Tail-Free Rescore + Cardinality-Neutral Chroma + `P1.4a` Third
/// Protection + Verified Bass-Root Coherence + Strict Slash Emission + Adjacent Coalesce.
fn rescore_segments_interior(
    segments: &[ChordSegment],
    proj_lp_flat: &[f64],
    bass_log_probs_flat: &[f32],
    raw_log_cqt_flat: &[f32],
    vocab_mode: StudioVocabMode,
) -> Vec<ChordSegment> {
    let mut rescored: Vec<ChordSegment> = Vec::with_capacity(segments.len());

    let mut nn_chord_lp = [0.0_f64; NUM_CHORD_STATES];
    let mut nn_norm = [0.0_f64; NUM_CHORD_STATES];
    let mut nn_bass_lp = [0.0_f64; NUM_BASS_CLASSES];
    let mut bass_norm = [0.0_f64; NUM_BASS_CLASSES];
    let mut mean_raw = [0.0_f32; NUM_CQT_BINS];

    for seg in segments {
        if seg.state >= NO_CHORD_STATE {
            rescored.push(ChordSegment {
                state: NO_CHORD_STATE,
                start_frame: seg.start_frame,
                duration: seg.duration,
                bass: None,
            });
            continue;
        }

        let (ic0, ic1) = clean_interior_range(seg.start_frame, seg.duration);
        let span = ic1.saturating_sub(ic0).max(1);

        nn_chord_lp.fill(0.0);
        nn_bass_lp.fill(0.0);
        mean_raw.fill(0.0);
        let mut w_sum = 0.0_f64;

        for f in ic0..ic1 {
            let frac = if span > 1 {
                (f - ic0) as f64 / (span - 1) as f64
            } else {
                1.0
            };
            let w = 0.5 + 0.5 * frac;
            w_sum += w;

            let c_off = f * NUM_CHORD_STATES;
            for s in 0..NUM_CHORD_STATES {
                let v = proj_lp_flat[c_off + s];
                if v.is_finite() {
                    nn_chord_lp[s] += w * v;
                } else {
                    nn_chord_lp[s] = f64::NEG_INFINITY;
                }
            }
            let b_off = f * NUM_BASS_CLASSES;
            for b in 0..NUM_BASS_CLASSES {
                nn_bass_lp[b] += w * sanitize_lp(bass_log_probs_flat[b_off + b]);
            }
            let r_off = f * NUM_CQT_BINS;
            let w_f32 = w as f32;
            for k in 0..NUM_CQT_BINS {
                let v = raw_log_cqt_flat[r_off + k];
                if v.is_finite() {
                    mean_raw[k] += w_f32 * v;
                }
            }
        }

        let inv_w = 1.0 / w_sum.max(1e-9);
        for v in &mut nn_chord_lp {
            if v.is_finite() {
                *v *= inv_w;
            }
        }
        for v in &mut nn_bass_lp {
            *v *= inv_w;
        }
        let inv_w_f32 = inv_w as f32;
        for v in &mut mean_raw {
            *v *= inv_w_f32;
        }

        log_softmax_slice(&nn_chord_lp, &mut nn_norm);
        log_softmax_slice(&nn_bass_lp, &mut bass_norm);

        let whitened = compute_whitened_cqt_1x(&mean_raw);
        let chroma = extract_cqt_chroma_12(&mean_raw);
        let chroma_sum: f32 = chroma.iter().copied().sum();

        // Neural winner among allowed non-N chord states (for P1.4a Third-Protection)
        let mut nn_best_state = seg.state;
        let mut nn_best_lp = f64::NEG_INFINITY;
        for (s, &lp) in nn_norm[..NO_CHORD_STATE].iter().enumerate() {
            if !lp.is_finite() {
                continue;
            }
            let q = ChordQuality::from_index(s % NUM_QUALITIES).unwrap_or(ChordQuality::Maj);
            if !is_quality_allowed(q, vocab_mode) {
                continue;
            }
            if lp > nn_best_lp {
                nn_best_lp = lp;
                nn_best_state = s;
            }
        }
        let (nn_best_root, _nn_best_q) =
            decode_chord_state(nn_best_state).unwrap_or((0, ChordQuality::Maj));

        // Verified interior bass pitch class (`p_bass >= 0.55` AND lowest prominent CQT bass PC)
        let mut top_bass_pc = 0_usize;
        let mut top_bass_prob = 0.0_f64;
        for (b, &lp) in bass_norm[..NUM_ROOTS].iter().enumerate() {
            let p = lp.exp();
            if p > top_bass_prob {
                top_bass_prob = p;
                top_bass_pc = b;
            }
        }
        let low_cqt_pc = lowest_prominent_pitch_class(&whitened);
        let verified_bass_pc =
            if top_bass_prob >= BASS_COHERENCE_MIN_PROB && low_cqt_pc == Some(top_bass_pc as u8) {
                Some(top_bass_pc)
            } else {
                None
            };

        let mut maj7_ot = [false; NUM_ROOTS];
        for (r, slot) in maj7_ot.iter_mut().enumerate() {
            *slot = is_maj7_likely_third_overtone(&whitened, r as u8);
        }

        let mut best_state = nn_best_state;
        let mut best_score = f64::NEG_INFINITY;

        for (s, &lp) in nn_norm.iter().enumerate().take(NO_CHORD_STATE) {
            if !lp.is_finite() {
                continue;
            }
            let r = s / NUM_QUALITIES;
            let q = ChordQuality::from_index(s % NUM_QUALITIES).unwrap_or(ChordQuality::Maj);
            if !is_quality_allowed(q, vocab_mode) {
                continue;
            }

            // `P1.4a` Third-Protection Guard: never let `Power5` win on `nn_best_root` when a
            // close sibling `Maj`/`Min`/`7`/`Maj7`/`Min7` (`nn_norm >= nn_best_lp - 0.80`) has an
            // audibly present 3rd (`>= POWER5_THIRD_FLOOR`), preventing `A -> A5` collapse even
            // when neural `Power5` barely edges `Maj`.
            if q == ChordQuality::Power5 && r == usize::from(nn_best_root) {
                let base = r * NUM_QUALITIES;
                let mut third_protected = false;
                for sib_q in [
                    ChordQuality::Maj,
                    ChordQuality::Min,
                    ChordQuality::Dom7,
                    ChordQuality::Maj7,
                    ChordQuality::Min7,
                ] {
                    if !is_quality_allowed(sib_q, vocab_mode) {
                        continue;
                    }
                    let sib_lp = nn_norm[base + (sib_q as usize)];
                    if sib_lp.is_finite() && sib_lp >= nn_best_lp - 0.80 {
                        let third_iv = if matches!(sib_q, ChordQuality::Min | ChordQuality::Min7) {
                            3_usize
                        } else {
                            4_usize
                        };
                        if chroma_sum <= 0.5
                            || chroma[(r + third_iv) % NUM_ROOTS] >= POWER5_THIRD_FLOOR
                        {
                            third_protected = true;
                            break;
                        }
                    }
                }
                if third_protected {
                    continue;
                }
            }

            let mut sc = lp;

            // Cardinality-neutral acoustic score (`-1.6 * ooc - 2.0 * missing_required_deficit`)
            if chroma_sum > 0.5 {
                let mut ice = 0.0_f32;
                for &iv in q.intervals() {
                    ice += chroma[(r + usize::from(iv)) % NUM_ROOTS];
                }
                let ooc = f64::from((1.0 - ice).max(0.0));
                let mut miss = 0.0_f64;
                for &iv in q.required_intervals() {
                    let e = chroma[(r + usize::from(iv)) % NUM_ROOTS];
                    if e < MISS_FLOOR {
                        miss += f64::from((MISS_FLOOR - e) / MISS_FLOOR);
                    }
                }
                sc -= W_OOC * ooc + W_MISS * miss;
            }

            // `maj7` 3rd-harmonic overtone guard
            if q == ChordQuality::Maj7 && maj7_ot[r] {
                sc -= MAJ7_OT_PENALTY;
            }

            // Verified bass-root coherence (`D#m7b5/F# -> F#m`, `D#dim/A -> A`; preserves `G/B`)
            if let Some(vb) = verified_bass_pc {
                if r == vb {
                    sc += BETA_BASS;
                } else if matches!(
                    q,
                    ChordQuality::Hdim7
                        | ChordQuality::Dim
                        | ChordQuality::Aug
                        | ChordQuality::Power5
                ) {
                    sc -= EXOTIC_INV_PENALTY;
                }
            }

            // Key-agnostic mild rare-quality regularizer (NO key prior!)
            sc += rare_quality_penalty(q);

            if sc > best_score {
                best_score = sc;
                best_state = s;
            }
        }

        // Strict final slash emission (`p_bass >= 0.65` AND Octave-Order verified; none in Simple)
        let best_root = (best_state / NUM_QUALITIES) as u8;
        let final_bass = if vocab_mode == StudioVocabMode::Simple {
            Some(best_root)
        } else {
            let mut bass_f32 = [0.0_f32; NUM_BASS_CLASSES];
            for (d, &v) in bass_f32.iter_mut().zip(nn_bass_lp.iter()) {
                *d = v as f32;
            }
            match decode_conditioned_bass(best_state, &bass_f32) {
                Some(b_pc) if b_pc != best_root => {
                    let p_b = bass_norm[usize::from(b_pc)].exp();
                    if p_b >= SLASH_EMIT_MIN_PROB
                        && verify_octave_order_slash_bass(&whitened, best_root, b_pc)
                    {
                        Some(b_pc)
                    } else {
                        Some(best_root)
                    }
                }
                Some(b_pc) => Some(b_pc),
                None => Some(best_root),
            }
        };

        // Adjacent identical `(state, bass)` coalescing
        if let Some(prev) = rescored.last_mut() {
            if prev.state == best_state && prev.bass == final_bass {
                prev.duration += seg.duration;
                continue;
            }
        }
        rescored.push(ChordSegment {
            state: best_state,
            start_frame: seg.start_frame,
            duration: seg.duration,
            bass: final_bass,
        });
    }

    rescored
}

/// Offline File Studio Song Decoder (`Stage 06O`).
///
/// Decodes `T` frames of ONNX 133-state chord log-probs, 13-class bass log-probs, calibrated
/// `boundary_probs`, and 144-bin `raw_log_cqt` into clean, bar-aligned [`HsmmDecodeResult`]
/// segments without touching [`crate::viterbi::FactoredHsmm`].
pub fn decode_studio_song(
    raw_log_probs_flat: &[f32],
    bass_log_probs_flat: &[f32],
    boundary_probs: &[f32],
    raw_log_cqt_flat: &[f32],
    hop_sec: f32,
    vocab_mode: StudioVocabMode,
) -> Result<HsmmDecodeResult, FretCraftError> {
    let t_len = boundary_probs.len();
    if raw_log_probs_flat.len() != t_len * NUM_CHORD_STATES {
        return Err(FretCraftError::InvalidArgument(format!(
            "raw_log_probs_flat length {} != {} * {NUM_CHORD_STATES}",
            raw_log_probs_flat.len(),
            t_len
        )));
    }
    if bass_log_probs_flat.len() != t_len * NUM_BASS_CLASSES {
        return Err(FretCraftError::InvalidArgument(format!(
            "bass_log_probs_flat length {} != {} * {NUM_BASS_CLASSES}",
            bass_log_probs_flat.len(),
            t_len
        )));
    }
    if raw_log_cqt_flat.len() != t_len * NUM_CQT_BINS {
        return Err(FretCraftError::InvalidArgument(format!(
            "raw_log_cqt_flat length {} != {} * {NUM_CQT_BINS}",
            raw_log_cqt_flat.len(),
            t_len
        )));
    }
    if t_len == 0 {
        return Ok(HsmmDecodeResult {
            total_score: 0.0,
            frame_states: Vec::new(),
            segments: Vec::new(),
        });
    }

    let hop_eff = if hop_sec.is_finite() && hop_sec > 0.0 {
        hop_sec.clamp(0.005, 0.25)
    } else {
        REF_HOP_SEC
    };
    let hop_scale = f64::from(REF_HOP_SEC / hop_eff);
    let scale_frames = |base: usize, lo: usize, hi: usize| -> usize {
        ((base as f64) * hop_scale)
            .round()
            .clamp(lo as f64, hi as f64) as usize
    };
    let d_short = scale_frames(10, 4, 24);
    let d_plateau = scale_frames(14, d_short + 1, 32);
    let blip_max = scale_frames(10, 4, 24);
    let walk_min_seg = scale_frames(32, 16, 64);
    let walk_min_half = scale_frames(14, 7, 30);

    // 1. Margin-adaptive `lambda_nb` computed strictly on raw unprojected 133-state log-probs
    let m_med_root = compute_median_active_root_margin(raw_log_probs_flat, t_len);
    let lambda_nb = (1.85 * m_med_root).clamp(5.0, 7.2);

    // 2. Project emissions cleanly into `vocab_mode`
    let (proj_lp_flat, active_states) =
        project_emissions_to_vocab(raw_log_probs_flat, t_len, vocab_mode);

    // 3. Boundary-coupled effective boundary curve (`boundary_probs` + acoustic chroma novelty)
    let b_eff = compute_effective_boundaries(boundary_probs, raw_log_cqt_flat, t_len);

    // 4. Fix 1: Boundary-coupled emission-scaled Song HSMM + non-boundary blip merge
    let (total_score, raw_segs) = decode_boundary_hsmm(
        &proj_lp_flat,
        &active_states,
        &b_eff,
        lambda_nb,
        d_short,
        d_plateau,
    );
    let merged_segs = merge_non_boundary_blips(raw_segs, &proj_lp_flat, &b_eff, blip_max);

    // 5. Post-HSMM Bass-Walk Split (`G -> G/B`) for `Standard`/`Pro`
    let walked_segs = if vocab_mode == StudioVocabMode::Simple {
        merged_segs
    } else {
        let mut split_out = Vec::with_capacity(merged_segs.len());
        for seg in merged_segs {
            split_bass_walks_recursive(
                seg,
                bass_log_probs_flat,
                raw_log_cqt_flat,
                &b_eff,
                walk_min_seg,
                walk_min_half,
                &mut split_out,
            );
        }
        split_out
    };

    // 6. Fix 2: Segment-interior tail-free rescore + cardinality-neutral chroma + P1.4a + bass coherence
    let segments = rescore_segments_interior(
        &walked_segs,
        &proj_lp_flat,
        bass_log_probs_flat,
        raw_log_cqt_flat,
        vocab_mode,
    );

    let mut frame_states = vec![NO_CHORD_STATE; t_len];
    for seg in &segments {
        let end = (seg.start_frame + seg.duration).min(t_len);
        for slot in &mut frame_states[seg.start_frame..end] {
            *slot = seg.state;
        }
    }

    Ok(HsmmDecodeResult {
        total_score,
        frame_states,
        segments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise_gate::pitch_class_octave_to_cqt_bin;
    use crate::viterbi::ChordLabel;

    fn make_cqt_from_notes(notes_pc_oct: &[(u8, usize, f32)]) -> [f32; NUM_CQT_BINS] {
        let mut lin = [0.001_f32; NUM_CQT_BINS];
        for &(pc, oct, amp) in notes_pc_oct {
            let b = pitch_class_octave_to_cqt_bin(pc, oct);
            if b < NUM_CQT_BINS {
                lin[b] = lin[b].max(amp);
            }
        }
        let mut log_cqt = [0.0_f32; NUM_CQT_BINS];
        for (dst, &m) in log_cqt.iter_mut().zip(lin.iter()) {
            *dst = m.ln_1p();
        }
        log_cqt
    }

    fn make_chord_lp_mix(entries: &[(usize, f32)]) -> [f32; NUM_CHORD_STATES] {
        let mut p = [1e-4_f32; NUM_CHORD_STATES];
        let mut assigned = 0.0_f32;
        for &(s, w) in entries {
            p[s] = w;
            assigned += w;
        }
        p[NO_CHORD_STATE] = (1.0 - assigned).max(0.005);
        let sum: f32 = p.iter().sum();
        let mut lp = [0.0_f32; NUM_CHORD_STATES];
        for (d, &v) in lp.iter_mut().zip(p.iter()) {
            *d = (v / sum).max(1e-12).ln();
        }
        lp
    }

    fn make_bass_lp(
        bass_pc: u8,
        prob: f32,
        second_pc: u8,
        second_prob: f32,
    ) -> [f32; NUM_BASS_CLASSES] {
        let mut p = [0.003_f32; NUM_BASS_CLASSES];
        p[usize::from(bass_pc)] = prob;
        if second_pc != bass_pc {
            p[usize::from(second_pc)] = second_prob;
        }
        let sum: f32 = p.iter().sum();
        let mut lp = [0.0_f32; NUM_BASS_CLASSES];
        for (d, &v) in lp.iter_mut().zip(p.iter()) {
            *d = (v / sum).max(1e-12).ln();
        }
        lp
    }

    struct SequenceBuilder {
        chord_lp: Vec<f32>,
        bass_lp: Vec<f32>,
        bnd: Vec<f32>,
        cqt: Vec<f32>,
    }

    impl SequenceBuilder {
        fn new() -> Self {
            Self {
                chord_lp: Vec::new(),
                bass_lp: Vec::new(),
                bnd: Vec::new(),
                cqt: Vec::new(),
            }
        }

        fn push_frames(
            &mut self,
            n: usize,
            chord: &[f32; NUM_CHORD_STATES],
            bass: &[f32; NUM_BASS_CLASSES],
            cqt: &[f32; NUM_CQT_BINS],
            bnd_first: f32,
            bnd_rest: f32,
        ) {
            for i in 0..n {
                self.chord_lp.extend_from_slice(chord);
                self.bass_lp.extend_from_slice(bass);
                self.cqt.extend_from_slice(cqt);
                self.bnd.push(if i == 0 { bnd_first } else { bnd_rest });
            }
        }

        fn decode(&self, mode: StudioVocabMode) -> HsmmDecodeResult {
            decode_studio_song(
                &self.chord_lp,
                &self.bass_lp,
                &self.bnd,
                &self.cqt,
                REF_HOP_SEC,
                mode,
            )
            .expect("decode_studio_song should succeed")
        }
    }

    fn seg_symbols(res: &HsmmDecodeResult) -> Vec<String> {
        res.segments
            .iter()
            .map(|s| ChordLabel::from_state(s.state, s.bass).to_symbol())
            .collect()
    }

    #[test]
    fn test_06o_midbar_26fr_b_tail_collapse_dsharp_m7b5_over_fsharp_to_fsharpm() {
        // Paramore `B (56 fr) -> F#m (52 fr)`: during first 26 frames of F#m, W=32 B-tail causes
        // neural to favor `D#m7b5` (root 3, Hdim7) while bass is `F#` (pc 6) and acoustic CQT
        // plays clean F#m `{F#, A, C#, E}` (`boundary_prob` spikes ONLY at frame 56, NOT frame 82!).
        let s_b = encode_chord_state(11, ChordQuality::Maj);
        let s_dsharp_hdim7 = encode_chord_state(3, ChordQuality::Hdim7);
        let s_fsharpm = encode_chord_state(6, ChordQuality::Min);
        let s_fsharpm7 = encode_chord_state(6, ChordQuality::Min7);

        let lp_b = make_chord_lp_mix(&[(s_b, 0.90), (s_fsharpm, 0.03)]);
        // Smeared front 26 frames of F#m bar: D#m7b5 leads moderately while F#m7 is runner-up
        let lp_smear = make_chord_lp_mix(&[
            (s_dsharp_hdim7, 0.56),
            (s_fsharpm7, 0.28),
            (s_fsharpm, 0.10),
        ]);
        // Clean back 26 frames once B exits the W=32 window
        let lp_fsharpm = make_chord_lp_mix(&[(s_fsharpm7, 0.55), (s_fsharpm, 0.35)]);

        let bass_b = make_bass_lp(11, 0.90, 6, 0.04);
        let bass_fsharp = make_bass_lp(6, 0.88, 3, 0.04);

        let cqt_b = make_cqt_from_notes(&[(11, 0, 2.0), (3, 1, 1.7), (6, 1, 1.8), (11, 1, 1.6)]);
        let cqt_fsharpm =
            make_cqt_from_notes(&[(6, 0, 2.0), (9, 1, 1.7), (1, 1, 1.7), (4, 1, 1.3)]);

        let mut sb = SequenceBuilder::new();
        sb.push_frames(56, &lp_b, &bass_b, &cqt_b, 0.85, 0.02);
        // True bar change at frame 56 (`bnd = 0.82`)
        sb.push_frames(26, &lp_smear, &bass_fsharp, &cqt_fsharpm, 0.82, 0.02);
        // Mid-bar frame 82 (`bnd = 0.02`, NO chord change!)
        sb.push_frames(26, &lp_fsharpm, &bass_fsharp, &cqt_fsharpm, 0.02, 0.02);

        let res = sb.decode(StudioVocabMode::Pro);
        let syms = seg_symbols(&res);
        assert_eq!(
            res.segments.len(),
            2,
            "Mid-bar 26fr W=32 split must collapse into 2 bars (B, F#m/F#m7), got {syms:?}"
        );
        assert_eq!(syms[0], "B");
        assert!(
            syms[1] == "F#m" || syms[1] == "F#m7",
            "Expected F#m or F#m7 after interior tail-free rescore, got {syms:?}"
        );
    }

    #[test]
    fn test_06o_fsharpm7b5_and_adim_missing_tone_acoustic_veto() {
        // Neural hallucinates `F#m7b5` (requires C-nat, pc 0) on clean F#m7 `{F#, A, C#, E}` AND
        // `Adim` (requires C-nat + D#) on clean A `{A, C#, E}`. Cardinality-neutral Fix 2 MUST
        // veto both in favor of `F#m7`/`F#m` and `A`.
        let s_fsharpm7b5 = encode_chord_state(6, ChordQuality::Hdim7);
        let s_fsharpm7 = encode_chord_state(6, ChordQuality::Min7);
        let s_adim = encode_chord_state(9, ChordQuality::Dim);
        let s_amaj = encode_chord_state(9, ChordQuality::Maj);

        let lp_fsharp_hal = make_chord_lp_mix(&[(s_fsharpm7b5, 0.65), (s_fsharpm7, 0.25)]);
        let lp_a_hal = make_chord_lp_mix(&[(s_adim, 0.65), (s_amaj, 0.25)]);

        let bass_fs = make_bass_lp(6, 0.90, 9, 0.03);
        let bass_a = make_bass_lp(9, 0.90, 1, 0.03);

        let cqt_fsharpm7 =
            make_cqt_from_notes(&[(6, 0, 2.0), (9, 1, 1.7), (1, 1, 1.7), (4, 1, 1.5)]);
        let cqt_a = make_cqt_from_notes(&[(9, 0, 2.0), (1, 1, 1.8), (4, 1, 1.7), (9, 1, 1.6)]);

        let mut sb = SequenceBuilder::new();
        sb.push_frames(48, &lp_fsharp_hal, &bass_fs, &cqt_fsharpm7, 0.80, 0.02);
        sb.push_frames(48, &lp_a_hal, &bass_a, &cqt_a, 0.85, 0.02);

        let res = sb.decode(StudioVocabMode::Pro);
        let syms = seg_symbols(&res);
        assert_eq!(
            syms,
            vec!["F#m7", "A"],
            "Out-of-key hdim7/dim must be vetoed acoustically"
        );
    }

    #[test]
    fn test_06o_p14a_third_protection_blocks_a_to_a5_while_allowing_true_e5() {
        // 1. A major where neural `A5` (`0.44`) barely edges `A` (`0.38`, Δ=0.15 <= 0.80) AND
        //    acoustic C# is weak (`0.025 <= e(C#) < 0.055`): MUST keep `A`, NOT `A5`!
        let s_a = encode_chord_state(9, ChordQuality::Maj);
        let s_a5 = encode_chord_state(9, ChordQuality::Power5);
        let lp_a = make_chord_lp_mix(&[(s_a5, 0.44), (s_a, 0.38)]);
        let bass_a = make_bass_lp(9, 0.90, 4, 0.04);
        let cqt_a_weak_3rd =
            make_cqt_from_notes(&[(9, 0, 2.2), (4, 1, 2.0), (9, 1, 1.8), (1, 1, 0.56)]);
        let ch = extract_cqt_chroma_12(&cqt_a_weak_3rd);
        assert!(
            ch[1] >= POWER5_THIRD_FLOOR && ch[1] < MISS_FLOOR,
            "Test setup requires 0.025 <= e(C#) < 0.055, got {}",
            ch[1]
        );

        // 2. True muted E5 power chord (`e(G#)=0, e(G)=0`) where neural favors E5 -> MUST emit E5!
        let s_e5 = encode_chord_state(4, ChordQuality::Power5);
        let s_e = encode_chord_state(4, ChordQuality::Maj);
        let lp_e5 = make_chord_lp_mix(&[(s_e5, 0.72), (s_e, 0.18)]);
        let bass_e = make_bass_lp(4, 0.92, 11, 0.03);
        let cqt_e5 = make_cqt_from_notes(&[(4, 0, 2.2), (11, 0, 2.0), (4, 1, 1.9)]);

        let mut sb = SequenceBuilder::new();
        sb.push_frames(44, &lp_a, &bass_a, &cqt_a_weak_3rd, 0.80, 0.02);
        sb.push_frames(44, &lp_e5, &bass_e, &cqt_e5, 0.85, 0.02);

        let res = sb.decode(StudioVocabMode::Pro);
        let syms = seg_symbols(&res);
        assert_eq!(
            syms,
            vec!["A", "E5"],
            "P1.4a must protect A from A5 while keeping true E5"
        );
    }

    #[test]
    fn test_06o_fast_22fr_track_a_soft_logits_preserved() {
        // Simulates softer KD Track A logits (`m_med_root ~ 2.0..2.4`) on fast 22-frame (`1.0 s`)
        // 2-beat progression `G (22) -> D (22) -> Em (22) -> C (22)` with moderate boundaries (`0.45`).
        let s_g = encode_chord_state(7, ChordQuality::Maj);
        let s_d = encode_chord_state(2, ChordQuality::Maj);
        let s_em = encode_chord_state(4, ChordQuality::Min);
        let s_c = encode_chord_state(0, ChordQuality::Maj);

        let lp_g = make_chord_lp_mix(&[
            (s_g, 0.58),
            (encode_chord_state(7, ChordQuality::Maj7), 0.16),
            (encode_chord_state(7, ChordQuality::Dom7), 0.08),
            (encode_chord_state(11, ChordQuality::Min), 0.08),
            (s_d, 0.04),
        ]);
        let lp_d = make_chord_lp_mix(&[
            (s_d, 0.58),
            (encode_chord_state(2, ChordQuality::Dom7), 0.16),
            (encode_chord_state(2, ChordQuality::Sus4), 0.08),
            (encode_chord_state(9, ChordQuality::Maj), 0.08),
            (s_g, 0.04),
        ]);
        let lp_em = make_chord_lp_mix(&[
            (s_em, 0.58),
            (encode_chord_state(4, ChordQuality::Min7), 0.16),
            (encode_chord_state(4, ChordQuality::Power5), 0.08),
            (encode_chord_state(11, ChordQuality::Min), 0.08),
            (s_g, 0.04),
        ]);
        let lp_c = make_chord_lp_mix(&[
            (s_c, 0.58),
            (encode_chord_state(0, ChordQuality::Maj7), 0.16),
            (encode_chord_state(0, ChordQuality::Sus2), 0.08),
            (encode_chord_state(9, ChordQuality::Min), 0.08),
            (s_g, 0.04),
        ]);

        let cqt_g = make_cqt_from_notes(&[(7, 0, 2.0), (11, 0, 1.7), (2, 1, 1.7), (7, 1, 1.6)]);
        let cqt_d = make_cqt_from_notes(&[(2, 0, 2.0), (9, 0, 1.7), (2, 1, 1.7), (6, 1, 1.6)]);
        let cqt_em = make_cqt_from_notes(&[(4, 0, 2.0), (11, 0, 1.7), (4, 1, 1.7), (7, 1, 1.6)]);
        let cqt_c = make_cqt_from_notes(&[(0, 1, 2.0), (4, 1, 1.7), (7, 1, 1.7), (0, 2, 1.6)]);

        let mut sb = SequenceBuilder::new();
        sb.push_frames(
            22,
            &lp_g,
            &make_bass_lp(7, 0.85, 2, 0.05),
            &cqt_g,
            0.55,
            0.03,
        );
        sb.push_frames(
            22,
            &lp_d,
            &make_bass_lp(2, 0.85, 7, 0.05),
            &cqt_d,
            0.45,
            0.03,
        );
        sb.push_frames(
            22,
            &lp_em,
            &make_bass_lp(4, 0.85, 7, 0.05),
            &cqt_em,
            0.45,
            0.03,
        );
        sb.push_frames(
            22,
            &lp_c,
            &make_bass_lp(0, 0.85, 4, 0.05),
            &cqt_c,
            0.45,
            0.03,
        );

        let res = sb.decode(StudioVocabMode::Pro);
        let syms = seg_symbols(&res);
        assert_eq!(
            syms,
            vec!["G", "D", "Em", "C"],
            "Margin-adaptive lambda_nb must preserve fast 22-frame bars even on soft Track A logits"
        );
    }

    #[test]
    fn test_06o_bass_walk_split_g_to_g_over_b() {
        // Continuous G major (26 fr) walking cleanly into G/B (26 fr): same 133-state chord `G`,
        // bass switches cleanly from G2 to B2 strictly below G3 -> MUST split into `["G", "G/B"]`!
        let s_g = encode_chord_state(7, ChordQuality::Maj);
        let lp_g = make_chord_lp_mix(&[
            (s_g, 0.88),
            (encode_chord_state(2, ChordQuality::Maj), 0.04),
        ]);
        let bass_g = make_bass_lp(7, 0.90, 11, 0.04);
        let bass_b = make_bass_lp(11, 0.88, 7, 0.06);

        // G root-position: G2 (pc 7, oct 0) is lowest; G/B: B2 (pc 11, oct 0) is strictly below G3 (pc 7, oct 1)
        let cqt_g = make_cqt_from_notes(&[(7, 0, 2.0), (11, 0, 1.5), (2, 1, 1.6), (7, 1, 1.7)]);
        let cqt_g_over_b =
            make_cqt_from_notes(&[(11, 0, 2.0), (2, 1, 1.6), (7, 1, 1.8), (11, 1, 1.4)]);

        let mut sb = SequenceBuilder::new();
        sb.push_frames(26, &lp_g, &bass_g, &cqt_g, 0.80, 0.02);
        sb.push_frames(26, &lp_g, &bass_b, &cqt_g_over_b, 0.30, 0.02);

        let res_pro = sb.decode(StudioVocabMode::Pro);
        assert_eq!(
            seg_symbols(&res_pro),
            vec!["G", "G/B"],
            "Post-HSMM bass-walk split must separate G -> G/B in Pro mode"
        );

        let res_simple = sb.decode(StudioVocabMode::Simple);
        assert_eq!(
            seg_symbols(&res_simple),
            vec!["G"],
            "Simple mode must keep G unified with no slash chords"
        );
    }

    #[test]
    fn test_06o_strict_slash_gating_keeps_verified_g_over_b_strips_low_conf_c_over_e() {
        // Segment 1: Genuine `G/B` (`p_bass(B) = 0.82 >= 0.65`, B2 below G3) -> KEPT as `G/B`.
        // Segment 2: Spurious `C/E` (`p_bass(E) = 0.56 < 0.65`, or E above C3) -> STRIPPED to `C`.
        let s_g = encode_chord_state(7, ChordQuality::Maj);
        let s_c = encode_chord_state(0, ChordQuality::Maj);
        let lp_g = make_chord_lp_mix(&[(s_g, 0.88), (s_c, 0.04)]);
        let lp_c = make_chord_lp_mix(&[(s_c, 0.88), (s_g, 0.04)]);

        let bass_b_strong = make_bass_lp(11, 0.82, 7, 0.12);
        let bass_e_weak = make_bass_lp(4, 0.56, 0, 0.36);

        let cqt_g_over_b =
            make_cqt_from_notes(&[(11, 0, 2.0), (2, 1, 1.6), (7, 1, 1.8), (11, 1, 1.4)]);
        // C3 (oct 1, bin 20) below E3 (oct 1, bin 28) AND low bass prob 0.56 < 0.65
        let cqt_c_root = make_cqt_from_notes(&[(0, 1, 2.0), (4, 1, 1.7), (7, 1, 1.7), (0, 2, 1.5)]);

        let mut sb = SequenceBuilder::new();
        sb.push_frames(40, &lp_g, &bass_b_strong, &cqt_g_over_b, 0.85, 0.02);
        sb.push_frames(40, &lp_c, &bass_e_weak, &cqt_c_root, 0.85, 0.02);

        let res = sb.decode(StudioVocabMode::Pro);
        assert_eq!(
            seg_symbols(&res),
            vec!["G/B", "C"],
            "Strict slash gate must preserve octave-verified G/B while stripping spurious C/E"
        );
    }

    #[test]
    fn test_06o_vocab_tiers_simple_standard_pro_projection() {
        // Progression: `Emaj7 (40) -> F#m7 (40) -> Bm7b5 (40)`
        // - `Pro`:      ["Emaj7", "F#m7", "Bm7b5"]
        // - `Standard`: ["Emaj7", "F#m7", "Bm7"]  (hdim7 marginalized cleanly to Min7)
        // - `Simple`:   ["E", "F#m", "Bm"]        (extensions marginalized cleanly to Maj/Min triads)
        let s_emaj7 = encode_chord_state(4, ChordQuality::Maj7);
        let s_fsm7 = encode_chord_state(6, ChordQuality::Min7);
        let s_bm7b5 = encode_chord_state(11, ChordQuality::Hdim7);

        let lp_emaj7 = make_chord_lp_mix(&[
            (s_emaj7, 0.84),
            (encode_chord_state(4, ChordQuality::Maj), 0.08),
        ]);
        let lp_fsm7 = make_chord_lp_mix(&[
            (s_fsm7, 0.84),
            (encode_chord_state(6, ChordQuality::Min), 0.08),
        ]);
        let lp_bm7b5 = make_chord_lp_mix(&[
            (s_bm7b5, 0.86),
            (encode_chord_state(11, ChordQuality::Min7), 0.06),
        ]);

        let cqt_emaj7 = make_cqt_from_notes(&[(4, 0, 2.0), (8, 0, 1.6), (11, 0, 1.6), (3, 1, 1.5)]);
        let cqt_fsm7 = make_cqt_from_notes(&[(6, 0, 2.0), (9, 1, 1.6), (1, 1, 1.6), (4, 1, 1.5)]);
        let cqt_bm7b5 = make_cqt_from_notes(&[(11, 0, 2.0), (2, 1, 1.6), (5, 1, 1.6), (9, 1, 1.5)]);

        let mut sb = SequenceBuilder::new();
        sb.push_frames(
            40,
            &lp_emaj7,
            &make_bass_lp(4, 0.90, 8, 0.03),
            &cqt_emaj7,
            0.85,
            0.02,
        );
        sb.push_frames(
            40,
            &lp_fsm7,
            &make_bass_lp(6, 0.90, 9, 0.03),
            &cqt_fsm7,
            0.85,
            0.02,
        );
        sb.push_frames(
            40,
            &lp_bm7b5,
            &make_bass_lp(11, 0.90, 2, 0.03),
            &cqt_bm7b5,
            0.85,
            0.02,
        );

        assert_eq!(
            seg_symbols(&sb.decode(StudioVocabMode::Pro)),
            vec!["Emaj7", "F#m7", "Bm7b5"]
        );
        assert_eq!(
            seg_symbols(&sb.decode(StudioVocabMode::Standard)),
            vec!["Emaj7", "F#m7", "Bm7"]
        );
        assert_eq!(
            seg_symbols(&sb.decode(StudioVocabMode::Simple)),
            vec!["E", "F#m", "Bm"]
        );
    }
}
