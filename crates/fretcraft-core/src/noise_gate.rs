//! Live Mic Anti-Noise & Input Gain-Invariance Stack (`RFC-0006` + `RFC-0008`):
//! 1. 2nd-order Butterworth High-Pass Filter (`fc = 60 Hz`, below Drop-D `D2 = 73.42 Hz`).
//! 2. Branch-isolated Causal Soft Input Pre-AGC ([`LivePreAgc`]) with Noise-Floor Freeze (`RFC-0008`),
//!    applied exclusively to the CQT feature branch while keeping `raw_rms_db` & VU unboosted.
//! 3. Parallel Log-Harmonic Product Spectrum (**Log-HPS**, `p25` floor + warm-guitar harmonic rescue)
//!    on `hybrid_asym_vqt` (`24 bpo`, `144` bins, offsets `Δ = {0, 24, 38, 48}` across `D2..E5`) +
//!    **Spectral Flatness** (`geometric_mean / arithmetic_mean`) with zero extra FFT.
//! 4. Adaptive RMS Noise Gate with Hysteresis (`close_db = open_db - 6 dB`), 200 ms sustain hangover,
//!    and 2-second room-noise calibration (`<= -34 dBFS` safety ceiling + contamination guard).

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use serde::{Deserialize, Serialize};

use crate::{HOP_SIZE, NUM_CQT_BINS, TARGET_SAMPLE_RATE};

/// Constant log-frequency harmonic offsets in `24 bpo` (`f0`, `2*f0`, `3*f0`, `4*f0`).
pub const LOG_HPS_OFFSETS: [usize; 4] = [0, 24, 38, 48];

/// Highest fundamental candidate bin (`E5` = 38 semitones above `D2` = bin 76; `76 + 49 = 125 < 144`).
pub const LOG_HPS_MAX_FUND_BIN: usize = 76;

/// Upper bin (exclusive) used for median noise-floor and spectral flatness estimation (`D2..E7`).
const ACTIVE_BAND_END_BIN: usize = 126;

/// Number of CQT bins covered by the causal HPR and chroma side-channel (`D2..F#6`).
const SIDE_BAND_BINS: usize = 108;

/// Upper CQT bin (exclusive) inspected by the Octave-Order low-bass guard (`D2..G#4`).
const LOW_BASS_END_BIN: usize = 66;

/// Trailing temporal history depth (`L_t = 5` frames) for Causal HPR knock/scrape filtering.
const HPR_HISTORY_LEN: usize = 5;

/// Vertical median filter aperture (`L_f = 11` bins) for Causal HPR percussive-ridge detection.
const HPR_VERT_KERNEL: usize = 11;

/// Numerical epsilon preventing `ln(0)` and division by zero on digital silence.
const MAG_EPS: f64 = 1e-5;

/// Minimum in-band CQT linear peak required to consider a frame harmonically active.
/// `CqtEngine` normalizes sine amplitude `A*cos(wt) -> A`, so `-42 dBFS` tails yield ~`0.003–0.006`.
const MIN_INBAND_CQT_PEAK: f32 = 0.0012;

/// 2nd-order Butterworth High-Pass Biquad Filter (`Direct Form II Transposed` in `f64`).
///
/// Used exclusively on the Live Mic streaming path (`fc = 60 Hz`, `Q = 1/sqrt(2)`) to attenuate
/// DC offset, rumble, and 50/60 Hz mains hum while preserving Drop-D (`D2 = 73.42 Hz`) and standard
/// guitar fundamentals. Disabled by default on offline/Golden Vector paths for 100% bit parity.
#[derive(Debug, Clone)]
pub struct BiquadHpf60 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl BiquadHpf60 {
    /// Creates a 2nd-order Butterworth high-pass biquad at `cutoff_hz` for `sample_rate_hz`.
    #[must_use]
    pub fn new(sample_rate_hz: f64, cutoff_hz: f64) -> Self {
        let sr = sample_rate_hz.max(1000.0);
        let fc = cutoff_hz.clamp(10.0, 0.45 * sr);
        let omega = 2.0 * PI * fc / sr;
        let cos_w = omega.cos();
        let sin_w = omega.sin();
        let q = FRAC_1_SQRT_2; // Exact 2nd-order Butterworth Q = 1 / sqrt(2)
        let alpha = sin_w / (2.0 * q);

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w) * 0.5) / a0;
        let b1 = -(1.0 + cos_w) / a0;
        let b2 = ((1.0 + cos_w) * 0.5) / a0;
        let a1 = (-2.0 * cos_w) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Standard `60 Hz` Butterworth HPF at internal DSP rate (`22_050 Hz`).
    #[must_use]
    pub fn new_default_60hz() -> Self {
        Self::new(f64::from(TARGET_SAMPLE_RATE), 60.0)
    }

    /// Processes one sample in-place with zero heap allocation.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let x64 = f64::from(x);
        let y = self.b0 * x64 + self.z1;
        self.z1 = self.b1 * x64 - self.a1 * y + self.z2;
        self.z2 = self.b2 * x64 - self.a2 * y;
        y as f32
    }

    /// Filters a slice of mono samples into a new `Vec<f32>`.
    pub fn process_slice(&mut self, input: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(input.len());
        for &s in input {
            out.push(self.process_sample(s));
        }
        out
    }

    /// Resets filter delay memory to zero.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Spectral harmonicity summary derived directly from a `144`-bin raw `log1p` CQT frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HarmonicityMetrics {
    /// Peak 4-harmonic Log-HPS prominence above frame spectral median (scale-invariant).
    pub harmonicity_score: f32,
    /// Spectral flatness (`geometric_mean / arithmetic_mean`) in `[0, 1]` (noise -> ~1, chord -> low).
    pub spectral_flatness: f32,
    /// Peak linear magnitude in the guitar CQT band `D2..E7`.
    pub cqt_peak_linear: f32,
    /// Fundamental bin index (`0..=76`) that achieved `harmonicity_score`.
    pub best_fund_bin: usize,
}

#[inline]
fn compute_log_hps_and_flatness_from_linear(
    lin: &[f64; NUM_CQT_BINS],
    peak_lin: f64,
) -> HarmonicityMetrics {
    if peak_lin < 1e-6 {
        return HarmonicityMetrics {
            harmonicity_score: 0.0,
            spectral_flatness: 1.0,
            cqt_peak_linear: 0.0,
            best_fund_bin: 0,
        };
    }

    // 1. Frame 35th-percentile (`p35`) in active band `0..ACTIVE_BAND_END_BIN` for scale-invariant
    // prominence without dense 6-string polyphonic self-masking (`RFC-0008`).
    let mut sorted = [0.0_f64; ACTIVE_BAND_END_BIN];
    sorted.copy_from_slice(&lin[..ACTIVE_BAND_END_BIN]);
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p35_idx = (ACTIVE_BAND_END_BIN * 35) / 100;
    let p35_lin = 0.5 * (sorted[p35_idx - 1] + sorted[p35_idx]);
    let ref_floor = p35_lin.max(MAG_EPS);

    // 2. Spectral Flatness = exp(mean(ln(m + eps))) / mean(m + eps) over active band.
    let mut sum_lin = 0.0_f64;
    let mut sum_log = 0.0_f64;
    let mut log_prom = [0.0_f64; NUM_CQT_BINS];
    for (k, &m_raw) in lin.iter().enumerate() {
        let m = m_raw + MAG_EPS;
        log_prom[k] = (m / ref_floor).ln();
        if k < ACTIVE_BAND_END_BIN {
            sum_lin += m;
            sum_log += m.ln();
        }
    }
    let n_band = ACTIVE_BAND_END_BIN as f64;
    let arith_mean = sum_lin / n_band;
    let geom_mean = (sum_log / n_band).exp();
    let flatness = (geom_mean / arith_mean.max(MAG_EPS)).clamp(0.0, 1.0);

    // 3. Log-HPS across Δ = {0, 24, 38, 48} for guitar fundamentals `D2..E5` (`0..=76`).
    // Preserves warm nylon / quiet / 4 kHz-LPF laptop-mic guitars via 2-strongest upper harmonic
    // support while still blocking single-tone 50 Hz hum / whistles (`c2 ≈ 0, c3 ≈ 0`).
    let mut best_score = f64::NEG_INFINITY;
    let mut best_bin = 0_usize;
    for b in 0..=LOG_HPS_MAX_FUND_BIN {
        let c1 = log_prom[b + LOG_HPS_OFFSETS[0]].clamp(-1.5, 4.5);
        let c2 = log_prom[b + LOG_HPS_OFFSETS[1]].clamp(-1.5, 4.5);
        let b3 = b + LOG_HPS_OFFSETS[2];
        let c3 = log_prom[b3].max(log_prom[b3 + 1]).clamp(-1.5, 4.5);
        let b4 = b + LOG_HPS_OFFSETS[3];
        let c4 = log_prom[b4].max(log_prom[b4 + 1]).clamp(-1.5, 4.5);

        let u2 = c2.max(0.0);
        let u3 = c3.max(0.0);
        let u4 = c4.max(0.0);
        let upper_avg3 = (u2 + u3 + u4) / 3.0;
        let min_u = u2.min(u3).min(u4);
        let upper_best2 = (u2 + u3 + u4 - min_u) * 0.5;

        let raw_hps4 = 0.25 * (c1 + c2 + c3 + c4);
        let warm_hps3 = 0.40 * c1 + 0.38 * c2 + 0.22 * c3.max(c4);
        // Require genuine 2nd-harmonic (`2*f0 <= 1.32 kHz`) or multi-harmonic coincidence so
        // 50 Hz step-onset skirts / pure single tones cannot masquerade as guitar chords.
        let octave_guard = if u2 < 0.20 {
            upper_avg3 * 1.35
        } else {
            (upper_avg3 * 1.55).max(upper_best2 * 1.28)
        };
        let hps = raw_hps4.max(warm_hps3 * 0.90).min(octave_guard);
        if hps > best_score {
            best_score = hps;
            best_bin = b;
        }
    }

    HarmonicityMetrics {
        harmonicity_score: best_score.max(0.0) as f32,
        spectral_flatness: flatness as f32,
        cqt_peak_linear: peak_lin as f32,
        best_fund_bin: best_bin,
    }
}

#[inline]
fn decode_unscaled_linear_cqt(
    raw_log_cqt: &[f32; NUM_CQT_BINS],
    agc_gain_db: f32,
) -> ([f64; NUM_CQT_BINS], f64) {
    let agc_lin = if agc_gain_db > 1e-4 {
        10.0_f64.powf(f64::from(agc_gain_db) / 20.0)
    } else {
        1.0
    };
    let inv_agc = 1.0 / agc_lin.max(1.0);
    let mut lin = [0.0_f64; NUM_CQT_BINS];
    let mut peak_lin = 0.0_f64;

    for (k, &v) in raw_log_cqt.iter().enumerate() {
        let m = if v > 0.0 && v.is_finite() {
            (f64::from(v).exp_m1().max(0.0)) * inv_agc
        } else {
            0.0
        };
        lin[k] = m;
        if k < ACTIVE_BAND_END_BIN && m > peak_lin {
            peak_lin = m;
        }
    }
    (lin, peak_lin)
}

/// Computes Log-HPS harmonicity (`Δ = {0, 24, 38, 48}`) and Spectral Flatness directly on a
/// `144`-bin `raw_log_cqt` (`ln(1 + |X|)`) frame with zero extra FFT.
#[must_use]
pub fn compute_log_hps_and_flatness(raw_log_cqt: &[f32; NUM_CQT_BINS]) -> HarmonicityMetrics {
    let (lin, peak_lin) = decode_unscaled_linear_cqt(raw_log_cqt, 0.0);
    compute_log_hps_and_flatness_from_linear(&lin, peak_lin)
}

/// Maps `(pitch_class, octave)` (`D2 = bin 0`, `24 bpo`) to its nominal CQT bin index.
#[inline]
#[must_use]
pub const fn pitch_class_octave_to_cqt_bin(pitch_class: u8, octave: usize) -> usize {
    let semitone_above_d = ((pitch_class as usize) + 10) % 12;
    2 * semitone_above_d + 24 * octave
}

/// Pools `[bin - 1, bin, bin + 1]` (`±50¢` quarter-tone tolerance) safely within `0..end_bin`.
#[inline]
fn pool_quarter_tone_peak(
    spectrum: &[f32; NUM_CQT_BINS],
    center_bin: usize,
    end_bin: usize,
) -> f32 {
    if center_bin >= end_bin {
        return 0.0;
    }
    let lo = center_bin.saturating_sub(1);
    let hi = (center_bin + 1).min(end_bin - 1);
    let mut p = 0.0_f32;
    for &v in &spectrum[lo..=hi] {
        p = p.max(v);
    }
    p
}

/// Intra-frame Mauch-Dixon spectral whitening (`±12` CQT bins, `0 ms` latency) on a `1.0x` pre-AGC
/// `raw_log_cqt` frame (`< 0.01 ms`).
#[must_use]
pub fn compute_whitened_cqt_1x(raw_log_cqt_1x: &[f32; NUM_CQT_BINS]) -> [f32; NUM_CQT_BINS] {
    let mut lin = [0.0_f64; NUM_CQT_BINS];
    for (k, &v) in raw_log_cqt_1x.iter().enumerate() {
        lin[k] = if v > 0.0 && v.is_finite() {
            f64::from(v).exp_m1().max(0.0)
        } else {
            0.0
        };
    }

    let mut prefix = [0.0_f64; NUM_CQT_BINS + 1];
    for (k, &m) in lin.iter().enumerate() {
        prefix[k + 1] = prefix[k] + m;
    }

    let mut whitened = [0.0_f32; NUM_CQT_BINS];
    for k in 0..NUM_CQT_BINS {
        let lo = k.saturating_sub(12);
        let hi = (k + 12).min(NUM_CQT_BINS - 1);
        let count = (hi - lo + 1) as f64;
        let local_mean = (prefix[hi + 1] - prefix[lo]) / count;
        let val = (lin[k] - 0.50 * local_mean).max(0.0) / (local_mean + 2e-4);
        whitened[k] = val as f32;
    }
    whitened
}

/// Checks on `1.0x` whitened CQT whether elevated `+11` semitone (`maj7`) energy for `root_pc`
/// stems from the 3rd harmonic (`+19` st) of the chord's own lowest Major 3rd rather than a plucked
/// `maj7` chord string (`RFC-0009`).
#[must_use]
pub fn is_maj7_likely_third_overtone(whitened_1x: &[f32; NUM_CQT_BINS], root_pc: u8) -> bool {
    let maj3_pc = (root_pc + 4) % 12;
    let maj7_pc = (root_pc + 11) % 12;

    let max_low = whitened_1x[..72].iter().copied().fold(0.0_f32, f32::max);
    if max_low <= 1e-5 {
        return false;
    }

    // Lowest prominent Major-3rd peak inside `bins 0..72` (D2..C#5)
    let mut b_maj3: Option<usize> = None;
    let mut e_maj3 = 0.0_f32;
    for oct in 0..3 {
        let b = pitch_class_octave_to_cqt_bin(maj3_pc, oct);
        if b >= 72 {
            break;
        }
        let e = pool_quarter_tone_peak(whitened_1x, b, 72);
        if e >= 0.25 * max_low {
            b_maj3 = Some(b);
            e_maj3 = e;
            break;
        }
    }

    let Some(b_m3) = b_maj3 else {
        return false;
    };
    let b_harm3 = b_m3 + 38; // 3 * f(maj3) (+19 st)
    if b_harm3 >= NUM_CQT_BINS {
        return false;
    }

    let fund_cutoff = b_harm3.saturating_sub(3).max(2);
    let mut e_maj7_fund = 0.0_f32;
    let mut e_maj7_ot = 0.0_f32;
    for oct in 0..6 {
        let b7 = pitch_class_octave_to_cqt_bin(maj7_pc, oct);
        if b7 >= NUM_CQT_BINS {
            break;
        }
        let e = pool_quarter_tone_peak(whitened_1x, b7, NUM_CQT_BINS);
        if b7 < fund_cutoff {
            e_maj7_fund = e_maj7_fund.max(e);
        } else {
            e_maj7_ot = e_maj7_ot.max(e);
        }
    }

    e_maj7_fund < 0.25 * e_maj3 && e_maj7_ot > 1.35 * e_maj7_fund.max(1e-4)
}

/// Octave-Order low-CQT fundamental guard (`bins 0..66`, `D2..G#4`, `±50¢` pooling) rejecting
/// false slash chord inversions `X/Y` when pitch class `Y` lacks a prominent bass fundamental
/// strictly below Root `X`'s lowest fundamental (`RFC-0009`).
#[must_use]
pub fn verify_octave_order_slash_bass(
    whitened_1x: &[f32; NUM_CQT_BINS],
    root_pc: u8,
    cand_bass_pc: u8,
) -> bool {
    let root = root_pc % 12;
    let cand = cand_bass_pc % 12;
    if cand == root {
        return true;
    }

    let max_low = whitened_1x[..LOW_BASS_END_BIN]
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);
    if max_low <= 1e-5 {
        return false;
    }

    let lowest_prominent_bin = |pc: u8| -> Option<usize> {
        let mut peaks = [(0_usize, 0.0_f32); 3];
        let mut count = 0_usize;
        let mut max_pc = 0.0_f32;
        for oct in 0..3 {
            let b = pitch_class_octave_to_cqt_bin(pc, oct);
            if b >= LOW_BASS_END_BIN {
                break;
            }
            let e = pool_quarter_tone_peak(whitened_1x, b, LOW_BASS_END_BIN);
            peaks[count] = (b, e);
            count += 1;
            max_pc = max_pc.max(e);
        }
        if max_pc < 0.22 * max_low {
            return None;
        }
        for &(b, e) in &peaks[..count] {
            if e >= 0.22 * max_low && e >= 0.30 * max_pc {
                return Some(b);
            }
        }
        None
    };

    let Some(lowest_y) = lowest_prominent_bin(cand) else {
        return false;
    };
    match lowest_prominent_bin(root) {
        Some(lowest_x) => lowest_y + 2 <= lowest_x,
        None => true,
    }
}

/// Returns the lowest prominent bass pitch class (`0..11`, `C..B`) inside `bins 0..66` (`D2..G#4`)
/// using local-peak detection at the `0.22 * max_low` prominence floor so quarter-tone skirts never
/// alias down by one semitone (`RFC-0012`).
#[must_use]
pub fn lowest_prominent_pitch_class(whitened_1x: &[f32; NUM_CQT_BINS]) -> Option<u8> {
    let max_low = whitened_1x[..LOW_BASS_END_BIN]
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);
    if max_low <= 1e-5 {
        return None;
    }
    let thresh = 0.22 * max_low;

    for b in 0..LOW_BASS_END_BIN {
        let e = whitened_1x[b];
        if e < thresh {
            continue;
        }
        let prev = if b > 0 { whitened_1x[b - 1] } else { 0.0 };
        let next = if b + 1 < LOW_BASS_END_BIN {
            whitened_1x[b + 1]
        } else {
            0.0
        };
        if e >= prev && e >= next {
            // Map local peak bin `b` (2 bins/st, bin 0 = D2) to its nearest semitone `s`
            let semi = if b % 2 == 0 {
                b / 2
            } else if next > prev {
                b.div_ceil(2)
            } else {
                b / 2
            };
            return Some(((semi + 2) % 12) as u8);
        }
    }

    None
}

/// Real-time `< 0.05 ms` side-channel diagnostics extracted strictly from `1.0x` pre-AGC CQT (`RFC-0009`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LiveSideChannelMetrics {
    /// Inverse Simpson polyphony index `N_eff = 1 / sum(p_c^2)` across 12 whitened chroma classes (`1..12`).
    pub n_eff: f32,
    /// Consecutive open-gate hops with monophonic `N_eff < 1.85`.
    pub solo_streak: u32,
    /// True only after `> 6` consecutive monophonic hops while `gate_open == true` (NEVER closes gate).
    pub solo_likely: bool,
    /// Bitmask (`1 << r`) of roots whose `+11` semitone energy matches Major-3rd 3rd-harmonic overtone.
    pub maj7_overtone_mask: u16,
    /// Per-root bitmask (`[u16; 12]`, bit `1 << bass_pc`) of Octave-Order verified bass pitch classes.
    pub slash_bass_allowed_by_root: [u16; 12],
}

/// Evaluates the `< 0.05 ms` causal Live Mic acoustic side-channel on `1.0x` `raw_log_cqt`.
#[must_use]
pub fn evaluate_live_side_channel(
    raw_log_cqt_1x: &[f32; NUM_CQT_BINS],
    gate_open: bool,
    prev_solo_streak: u32,
) -> LiveSideChannelMetrics {
    let whitened = compute_whitened_cqt_1x(raw_log_cqt_1x);

    // 1. Chroma polyphony index N_eff from unwhitened 1.0x linear CQT peaks (`bins 0..92`, C2..G5)
    //    using local-max peak picking + non-octave harmonic subtraction (3*f0 at +19 st, 5*f0 at +28 st)
    //    so a single plucked steel string never fakes multi-note polyphony from its own overtones.
    const NEFF_BINS: usize = 92; // 46 semitones * 2 bins/st
    const NEFF_SEMIS: usize = NEFF_BINS / 2;
    let (lin_1x, _) = decode_unscaled_linear_cqt(raw_log_cqt_1x, 0.0);
    let mut semi_amp = [0.0_f64; NEFF_SEMIS];
    let mut max_semi = 0.0_f64;
    for (s, amp_slot) in semi_amp.iter_mut().enumerate().take(NEFF_SEMIS) {
        let cb = s * 2;
        let lo = cb.saturating_sub(1);
        let hi = (cb + 1).min(NEFF_BINS - 1);
        let mut best_pk = 0.0_f64;
        for b in lo..=hi {
            let prev = if b > 0 { lin_1x[b - 1] } else { 0.0 };
            let next = if b + 1 < NUM_CQT_BINS {
                lin_1x[b + 1]
            } else {
                0.0
            };
            if lin_1x[b] >= prev && lin_1x[b] >= next && lin_1x[b] > best_pk {
                best_pk = lin_1x[b];
            }
        }
        *amp_slot = best_pk;
        if best_pk > max_semi {
            max_semi = best_pk;
        }
    }

    // Subtract 3rd (+19 st) and 5th (+28 st) harmonics predicted by lower fundamental peaks,
    // plus suppress weak < 14% sidelobes before squaring to power.
    let raw_semi = semi_amp;
    for s in 0..NEFF_SEMIS {
        let fund = raw_semi[s];
        if fund <= 0.18 * max_semi {
            continue;
        }
        if s + 19 < NEFF_SEMIS {
            semi_amp[s + 19] = (semi_amp[s + 19] - 0.78 * fund).max(0.0);
        }
        if s + 28 < NEFF_SEMIS {
            semi_amp[s + 28] = (semi_amp[s + 28] - 0.55 * fund).max(0.0);
        }
    }

    let mut chroma = [0.0_f64; 12];
    let mut chroma_sum = 0.0_f64;
    let floor_amp = 0.14 * max_semi;
    for (s, &amp_val) in semi_amp.iter().enumerate().take(NEFF_SEMIS) {
        let a = if amp_val >= floor_amp { amp_val } else { 0.0 };
        let pc = (s + 2) % 12; // bin 0 = D2 -> s=0 is D2 (pc=2)
        let e = a * a;
        if e > chroma[pc] {
            chroma[pc] = e;
        }
    }
    for &c in &chroma {
        chroma_sum += c;
    }

    let n_eff = if chroma_sum > 1e-5 {
        let mut sum_sq = 0.0_f64;
        for &c in &chroma {
            let p = c / chroma_sum;
            sum_sq += p * p;
        }
        (1.0 / sum_sq.max(1e-6)).clamp(1.0, 12.0) as f32
    } else {
        1.0
    };

    let solo_streak = if !gate_open {
        0
    } else if n_eff < 1.85 {
        prev_solo_streak.saturating_add(1).min(12)
    } else {
        prev_solo_streak.saturating_sub(4)
    };
    let solo_likely = gate_open && solo_streak > 6;

    // 2. Overtone-aware maj7 mask (bit per root 0..12)
    let mut maj7_overtone_mask = 0_u16;
    for r in 0..12_u8 {
        if is_maj7_likely_third_overtone(&whitened, r) {
            maj7_overtone_mask |= 1_u16 << r;
        }
    }

    // 3. Octave-order slash bass bitmask per root (0..12)
    let mut slash_bass_allowed_by_root = [0_u16; 12];
    for r in 0..12_u8 {
        let mut mask = 1_u16 << r;
        for b in 0..12_u8 {
            if b != r && verify_octave_order_slash_bass(&whitened, r, b) {
                mask |= 1_u16 << b;
            }
        }
        slash_bass_allowed_by_root[usize::from(r)] = mask;
    }

    LiveSideChannelMetrics {
        n_eff,
        solo_streak,
        solo_likely,
        maj7_overtone_mask,
        slash_bass_allowed_by_root,
    }
}

/// Computes frame RMS level in dBFS (`[-120, 0]`).
#[must_use]
pub fn compute_rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let mut sum_sq = 0.0_f64;
    for &s in samples {
        let v = f64::from(s);
        sum_sq += v * v;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if rms <= 1e-6 {
        -120.0
    } else {
        (20.0 * rms.log10()).clamp(-120.0, 0.0) as f32
    }
}

/// Preset profile names for the Live Mic Anti-Noise stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NoiseGatePreset {
    Quiet,
    Normal,
    Noisy,
}

/// Configuration for [`LiveNoiseGate`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseGateConfig {
    /// Gate open threshold in dBFS (default `-44.0`).
    pub open_db: f32,
    /// Hysteresis offset in dB (`close_db = open_db - hysteresis_db`, default `6.0`).
    pub hysteresis_db: f32,
    /// Minimum Log-HPS prominence score to open gate (default `1.25`).
    pub min_harmonicity: f32,
    /// Maximum spectral flatness allowed for harmonic guitar content (default `0.62`).
    pub max_spectral_flatness: f32,
    /// Hangover release duration in ms to protect quiet guitar sustain tails (default `200.0`).
    pub hangover_ms: f32,
    /// Hop duration in ms (default `46.4399`).
    pub hop_ms: f32,
    /// Enable Log-HPS + Spectral Flatness harmonic gating (default `true`).
    pub harmonic_gate_enabled: bool,
    /// Master gate enable switch (`false` = passthrough for A/B testing).
    pub enabled: bool,
}

impl Default for NoiseGateConfig {
    fn default() -> Self {
        Self::from_preset(NoiseGatePreset::Normal)
    }
}

impl NoiseGateConfig {
    /// Builds a calibrated configuration for one of the 3 UI quick presets.
    #[must_use]
    pub fn from_preset(preset: NoiseGatePreset) -> Self {
        let hop_ms = (HOP_SIZE as f64 / f64::from(TARGET_SAMPLE_RATE) * 1000.0) as f32;
        match preset {
            NoiseGatePreset::Quiet => Self {
                open_db: -50.0,
                hysteresis_db: 6.0,
                min_harmonicity: 0.92,
                max_spectral_flatness: 0.68,
                hangover_ms: 220.0,
                hop_ms,
                harmonic_gate_enabled: true,
                enabled: true,
            },
            NoiseGatePreset::Normal => Self {
                open_db: -44.0,
                hysteresis_db: 6.0,
                min_harmonicity: 1.08,
                max_spectral_flatness: 0.62,
                hangover_ms: 200.0,
                hop_ms,
                harmonic_gate_enabled: true,
                enabled: true,
            },
            NoiseGatePreset::Noisy => Self {
                open_db: -36.0,
                hysteresis_db: 6.0,
                min_harmonicity: 1.32,
                max_spectral_flatness: 0.54,
                hangover_ms: 180.0,
                hop_ms,
                harmonic_gate_enabled: true,
                enabled: true,
            },
        }
    }

    /// Closing RMS threshold (`open_db - hysteresis_db`).
    #[must_use]
    pub fn close_db(&self) -> f32 {
        self.open_db - self.hysteresis_db.max(0.0)
    }
}

/// Operating phase of [`LiveNoiseGate`]'s 2-phase zero-click automatic room calibration (`S9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoCalPhase {
    Off,
    StartupLock,
    Tracking,
    ManualOverride,
}

/// Per-frame output of [`LiveNoiseGate::process_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseGateDecision {
    /// True when the frame passes both RMS hysteresis/hangover and harmonicity gating.
    pub gate_open: bool,
    /// Post-HPF frame RMS level in dBFS.
    pub rms_db: f32,
    /// Log-HPS peak harmonic prominence score.
    pub harmonicity_score: f32,
    /// Spectral flatness in `[0, 1]`.
    pub spectral_flatness: f32,
    /// Active gate open threshold in dBFS.
    pub open_db: f32,
    /// Estimated room noise floor in dBFS (updated by auto-calibration or 2s manual calibration).
    pub noise_floor_db: f32,
    /// Active automatic room calibration phase.
    pub auto_cal_phase: AutoCalPhase,
    /// True when user explicitly overrode threshold/preset in Advanced settings.
    pub manual_override: bool,
}

/// Summary returned after finishing a 2-second room-noise calibration window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoomCalibrationResult {
    /// Estimated ambient room noise floor in dBFS.
    pub noise_floor_db: f32,
    /// 90th-percentile ambient Log-HPS score observed during silence.
    pub ambient_harmonicity_p90: f32,
    /// Adaptive `open_db` applied (`clamp(noise_floor_db + 10 dB, -56, -34)`).
    pub adapted_open_db: f32,
    /// Adaptive `min_harmonicity` applied (`clamp(ambient_harmonicity_p90 + 0.25, 0.92, 1.55)`).
    pub adapted_min_harmonicity: f32,
    /// Number of ambient frames measured.
    pub frames_measured: usize,
    /// True if plucking/speech (`> -32 dBFS` or transient jump) contaminated the 2s calibration.
    pub contamination_detected: bool,
}

/// Configuration for the Branch-Isolated Causal Soft Input Pre-AGC (`RFC-0008`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LiveAgcConfig {
    /// Master enable flag (`false` by default in `StreamProcessor` to preserve 100% Golden Vector parity).
    pub enabled: bool,
    /// Target active guitar RMS level in dBFS matching `P2_LPO` training manifold (`-20.0`).
    pub target_rms_db: f32,
    /// Maximum automatic upward gain in dB (`+22.0`).
    pub max_boost_db: f32,
    /// Minimum automatic downward trim in dB for hot audio interfaces (`-6.0`).
    pub min_gain_db: f32,
    /// Additional user manual input boost trim in dB (`0.0..+18.0`).
    pub manual_boost_db: f32,
    /// Estimated room noise floor in dBFS; signals below `max(noise_floor_db + 6, -52)` freeze/relax to `0 dB`.
    pub noise_floor_db: f32,
}

impl Default for LiveAgcConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            target_rms_db: -20.0,
            max_boost_db: 22.0,
            min_gain_db: -6.0,
            manual_boost_db: 0.0,
            noise_floor_db: -54.0,
        }
    }
}

/// Causal sub-block envelope follower & soft Pre-AGC (`22_050 Hz`) with Noise-Floor Freeze.
///
/// Applied ONLY to the signal branch entering `CqtEngine` so `raw_rms_db`, VU meter, and
/// [`LiveNoiseGate`] threshold checks never suffer from noise pumping (`RFC-0008` Guardrail #1).
#[derive(Debug, Clone)]
pub struct LivePreAgc {
    config: LiveAgcConfig,
    env_sq: f64,
    env_initialized: bool,
    current_gain_db: f32,
}

impl Default for LivePreAgc {
    fn default() -> Self {
        Self::new(LiveAgcConfig::default())
    }
}

impl LivePreAgc {
    const SUBBLOCK_LEN: usize = 64;

    /// Constructs a new [`LivePreAgc`].
    #[must_use]
    pub fn new(config: LiveAgcConfig) -> Self {
        Self {
            config,
            env_sq: 0.0,
            env_initialized: false,
            current_gain_db: 0.0,
        }
    }

    /// Returns the active [`LiveAgcConfig`].
    #[must_use]
    pub const fn config(&self) -> LiveAgcConfig {
        self.config
    }

    /// Updates [`LiveAgcConfig`] smoothly without audio clicks.
    pub fn set_config(&mut self, config: LiveAgcConfig) {
        self.config = config;
        if !config.enabled && config.manual_boost_db.abs() < 1e-4 {
            self.current_gain_db = 0.0;
        }
    }

    /// Updates the tracked ambient room noise floor used by the noise-floor freeze detector.
    pub fn set_noise_floor_db(&mut self, noise_floor_db: f32) {
        self.config.noise_floor_db = noise_floor_db.clamp(-90.0, -20.0);
    }

    /// Returns whether either automatic Pre-AGC or manual input boost is active.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.config.enabled || self.config.manual_boost_db.abs() > 1e-4
    }

    /// Current applied gain in dB.
    #[must_use]
    pub const fn current_gain_db(&self) -> f32 {
        self.current_gain_db
    }

    /// Resets envelope and gain state cleanly.
    pub fn reset(&mut self) {
        self.env_sq = 0.0;
        self.env_initialized = false;
        self.current_gain_db = 0.0;
    }

    #[inline]
    fn soft_limit(x: f32) -> f32 {
        let a = x.abs();
        if a <= 0.85 {
            x
        } else {
            let excess = (a - 0.85) / 0.13;
            let limited = 0.85 + 0.13 * excess.tanh();
            x.signum() * limited
        }
    }

    #[inline]
    fn step_subblock_gain_db(
        &mut self,
        blk: &[f32],
        sr: f64,
        freeze_thr_db: f32,
        min_g: f32,
        max_g: f32,
    ) -> (f32, f32) {
        let dt = blk.len() as f64 / sr;
        let mut sum_sq = 0.0_f64;
        for &s in blk {
            let v = f64::from(s);
            sum_sq += v * v;
        }
        let blk_sq = sum_sq / blk.len().max(1) as f64;

        if !self.env_initialized {
            self.env_sq = blk_sq;
            self.env_initialized = true;
        } else {
            let tau_env = if blk_sq >= self.env_sq { 0.035 } else { 0.065 };
            let a_env = 1.0 - (-dt / tau_env).exp();
            self.env_sq += a_env * (blk_sq - self.env_sq);
        }

        let env_rms_db = if self.env_sq <= 1e-12 {
            -120.0_f32
        } else {
            (10.0 * self.env_sq.log10()).clamp(-120.0, 0.0) as f32
        };

        let prev_gain_db = self.current_gain_db;
        let desired_gain_db = if env_rms_db > freeze_thr_db {
            if self.config.enabled {
                (self.config.target_rms_db - env_rms_db + self.config.manual_boost_db)
                    .clamp(min_g, max_g)
            } else {
                self.config.manual_boost_db.clamp(min_g, max_g)
            }
        } else {
            0.0
        };

        let is_decaying_sustain = blk_sq < self.env_sq && prev_gain_db >= 3.5;
        let tau_gain = if env_rms_db <= freeze_thr_db {
            0.480
        } else if desired_gain_db < prev_gain_db {
            0.020
        } else if is_decaying_sustain {
            0.650
        } else {
            0.040
        };
        let a_gain = (1.0 - (-dt / tau_gain).exp()) as f32;
        let next_gain_db = prev_gain_db + a_gain * (desired_gain_db - prev_gain_db);
        self.current_gain_db = next_gain_db;
        (prev_gain_db, next_gain_db)
    }

    /// Tracks causal soft Pre-AGC gain (dB) on unboosted `22_050 Hz` PCM without mutating audio
    /// entering `CqtEngine`, returning one hop-mean gain per completed `hop_size` (`RFC-0009` 1.0x
    /// CQT isolation).
    #[must_use]
    pub fn track_hop_gains_db(&mut self, unboosted_22k: &[f32], hop_size: usize) -> Vec<f32> {
        let hop = hop_size.max(1);
        let n_hops = unboosted_22k.len() / hop;
        if unboosted_22k.is_empty() {
            return Vec::new();
        }
        if !self.is_active() {
            self.current_gain_db = 0.0;
            return vec![0.0; n_hops.max(1)];
        }

        let sr = f64::from(TARGET_SAMPLE_RATE);
        let freeze_thr_db = (self.config.noise_floor_db + 7.5).max(-50.0);
        let min_g = self.config.min_gain_db.min(0.0);
        let max_g =
            (self.config.max_boost_db + self.config.manual_boost_db.max(0.0)).clamp(0.0, 30.0);

        let mut hop_gains = Vec::with_capacity(n_hops.max(1));
        let mut hop_acc = 0.0_f64;
        let mut hop_sub_cnt = 0_usize;
        let mut samples_in_hop = 0_usize;
        let mut offset = 0_usize;

        while offset < unboosted_22k.len() {
            let rem_hop = hop - samples_in_hop;
            let step = Self::SUBBLOCK_LEN
                .min(rem_hop)
                .min(unboosted_22k.len() - offset);
            let blk = &unboosted_22k[offset..offset + step];
            let (_, next_g) = self.step_subblock_gain_db(blk, sr, freeze_thr_db, min_g, max_g);
            hop_acc += f64::from(next_g);
            hop_sub_cnt += 1;
            samples_in_hop += step;
            offset += step;
            if samples_in_hop >= hop {
                hop_gains.push((hop_acc / hop_sub_cnt.max(1) as f64) as f32);
                hop_acc = 0.0;
                hop_sub_cnt = 0;
                samples_in_hop = 0;
            }
        }
        if hop_gains.is_empty() {
            hop_gains.push(self.current_gain_db);
        }
        hop_gains
    }

    /// Processes a slice of post-HPF `22_050 Hz` PCM samples into a new CQT-branch buffer and
    /// returns `(boosted_pcm, mean_applied_gain_db)`.
    #[must_use]
    pub fn process_cqt_branch(&mut self, unboosted_22k: &[f32]) -> (Vec<f32>, f32) {
        if unboosted_22k.is_empty() {
            return (Vec::new(), self.current_gain_db);
        }
        if !self.is_active() {
            self.current_gain_db = 0.0;
            return (unboosted_22k.to_vec(), 0.0);
        }

        let sr = f64::from(TARGET_SAMPLE_RATE);
        let mut out = Vec::with_capacity(unboosted_22k.len());
        let mut gain_db_acc = 0.0_f64;
        let mut sub_cnt = 0_usize;

        let freeze_thr_db = (self.config.noise_floor_db + 7.5).max(-50.0);
        let min_g = self.config.min_gain_db.min(0.0);
        let max_g =
            (self.config.max_boost_db + self.config.manual_boost_db.max(0.0)).clamp(0.0, 30.0);

        let mut offset = 0;
        while offset < unboosted_22k.len() {
            let end = (offset + Self::SUBBLOCK_LEN).min(unboosted_22k.len());
            let blk = &unboosted_22k[offset..end];
            let (prev_gain_db, next_gain_db) =
                self.step_subblock_gain_db(blk, sr, freeze_thr_db, min_g, max_g);

            let g0 = 10.0_f32.powf(prev_gain_db / 20.0);
            let g1 = 10.0_f32.powf(next_gain_db / 20.0);
            let inv_len = 1.0 / blk.len().max(1) as f32;
            for (i, &s) in blk.iter().enumerate() {
                let frac = (i + 1) as f32 * inv_len;
                let g = g0 + (g1 - g0) * frac;
                out.push(Self::soft_limit(s * g));
            }

            gain_db_acc += f64::from(next_gain_db);
            sub_cnt += 1;
            offset = end;
        }

        let mean_gain_db = if sub_cnt > 0 {
            (gain_db_acc / sub_cnt as f64) as f32
        } else {
            self.current_gain_db
        };
        (out, mean_gain_db)
    }
}

const AUTO_STARTUP_MAX_HOPS: usize = 22;

/// Stateful Adaptive RMS + Log-HPS Harmonicity Gate with Hysteresis, Hangover, Causal HPR,
/// 2-Phase Zero-Click Auto-Calibration (`S9`), & 2s Manual Calibration.
#[derive(Debug, Clone)]
pub struct LiveNoiseGate {
    config: NoiseGateConfig,
    is_open: bool,
    hangover_remaining: usize,
    noise_floor_db: f32,
    calibrating: bool,
    cal_rms_samples: Vec<f32>,
    cal_harm_samples: Vec<f32>,
    hpr_ring: [[f32; SIDE_BAND_BINS]; HPR_HISTORY_LEN],
    hpr_pos: usize,
    hpr_filled: usize,
    auto_calibrate: bool,
    manual_override: bool,
    auto_phase: AutoCalPhase,
    auto_open_ceiling_db: f32,
    startup_rms: [f32; AUTO_STARTUP_MAX_HOPS],
    startup_harm: [f32; AUTO_STARTUP_MAX_HOPS],
    startup_clean_count: usize,
    startup_total_hops: usize,
    prev_rms_db: f32,
    has_prev_rms: bool,
    closed_cooldown_hops: u32,
    upward_persist_hops: u32,
    ambient_harm_ema: f32,
    slew_hops_remaining: u8,
    slew_target_floor_db: f32,
    slew_target_harm: f32,
}

impl LiveNoiseGate {
    /// Constructs a new [`LiveNoiseGate`] with the given configuration (`auto_calibrate = false`
    /// by default to preserve 100% parity with existing offline/unit tests; Web Live Mic opts in
    /// via [`Self::set_auto_calibrate`]).
    #[must_use]
    pub fn new(config: NoiseGateConfig) -> Self {
        let init_floor = (config.open_db - 10.0).max(-90.0);
        Self {
            noise_floor_db: init_floor,
            config,
            is_open: false,
            hangover_remaining: 0,
            calibrating: false,
            cal_rms_samples: Vec::new(),
            cal_harm_samples: Vec::new(),
            hpr_ring: [[0.0; SIDE_BAND_BINS]; HPR_HISTORY_LEN],
            hpr_pos: 0,
            hpr_filled: 0,
            auto_calibrate: false,
            manual_override: false,
            auto_phase: AutoCalPhase::Off,
            auto_open_ceiling_db: -34.0,
            startup_rms: [-54.0; AUTO_STARTUP_MAX_HOPS],
            startup_harm: [0.83; AUTO_STARTUP_MAX_HOPS],
            startup_clean_count: 0,
            startup_total_hops: 0,
            prev_rms_db: -60.0,
            has_prev_rms: false,
            closed_cooldown_hops: 0,
            upward_persist_hops: 0,
            ambient_harm_ema: (config.min_harmonicity - 0.25).clamp(0.65, 1.25),
            slew_hops_remaining: 0,
            slew_target_floor_db: init_floor,
            slew_target_harm: (config.min_harmonicity - 0.25).clamp(0.65, 1.25),
        }
    }

    /// Returns the active [`NoiseGateConfig`].
    #[must_use]
    pub const fn config(&self) -> NoiseGateConfig {
        self.config
    }

    /// Returns the active automatic room calibration phase.
    #[must_use]
    pub const fn auto_cal_phase(&self) -> AutoCalPhase {
        self.auto_phase
    }

    /// Returns whether manual threshold/preset override is active.
    #[must_use]
    pub const fn is_manual_override(&self) -> bool {
        self.manual_override
    }

    /// Enables or disables 2-phase zero-click automatic room calibration (`S9`).
    pub fn set_auto_calibrate(&mut self, enabled: bool) {
        self.auto_calibrate = enabled;
        if !enabled {
            self.auto_phase = if self.manual_override {
                AutoCalPhase::ManualOverride
            } else {
                AutoCalPhase::Off
            };
            self.slew_hops_remaining = 0;
        } else if self.manual_override {
            self.auto_phase = AutoCalPhase::ManualOverride;
        } else if self.auto_phase == AutoCalPhase::Off {
            self.arm_startup_lock();
        }
    }

    /// Updates only master gate & harmonic-gate switches without clobbering auto-calibrated
    /// thresholds or learned `noise_floor_db` (`S8`).
    pub fn set_switches(&mut self, enabled: bool, harmonic_gate_enabled: bool) {
        self.config.enabled = enabled;
        self.config.harmonic_gate_enabled = harmonic_gate_enabled;
        if !enabled {
            self.is_open = true;
        }
    }

    /// Explicitly applies manual threshold/preset overrides from Advanced settings, giving manual
    /// control 100% precedence until [`Self::clear_manual_override`] is called (`S8`).
    pub fn apply_manual_override(
        &mut self,
        open_db: f32,
        min_harmonicity: f32,
        max_spectral_flatness: f32,
    ) {
        self.manual_override = true;
        self.auto_phase = AutoCalPhase::ManualOverride;
        self.slew_hops_remaining = 0;
        self.config.open_db = open_db.clamp(-80.0, -6.0);
        self.config.min_harmonicity = min_harmonicity.clamp(0.5, 3.0);
        self.config.max_spectral_flatness = max_spectral_flatness.clamp(0.25, 0.95);
    }

    /// Clears manual override and re-arms Phase 1 startup lock when `auto_calibrate` is enabled.
    pub fn clear_manual_override(&mut self) {
        self.manual_override = false;
        if self.auto_calibrate {
            self.arm_startup_lock();
        } else {
            self.auto_phase = AutoCalPhase::Off;
        }
    }

    /// Sets the upper ceiling (`[-48.0, -34.0]` dBFS) for automatic `open_db` adaptation
    /// (defaults to `-34.0`; OS APO detection lowers this to `-44.0`).
    pub fn set_auto_open_ceiling_db(&mut self, ceiling_db: f32) {
        self.auto_open_ceiling_db = ceiling_db.clamp(-48.0, -34.0);
        if self.auto_calibrate && !self.manual_override {
            self.apply_auto_derived_params();
        }
    }

    fn arm_startup_lock(&mut self) {
        self.auto_phase = AutoCalPhase::StartupLock;
        self.startup_clean_count = 0;
        self.startup_total_hops = 0;
        self.upward_persist_hops = 0;
        self.slew_hops_remaining = 0;
    }

    fn apply_auto_derived_params(&mut self) {
        self.noise_floor_db = self.noise_floor_db.clamp(-75.0, -34.0);
        self.config.open_db = (self.noise_floor_db + 10.0).clamp(-48.0, self.auto_open_ceiling_db);
        self.config.min_harmonicity = (self.ambient_harm_ema + 0.25).clamp(1.05, 1.48);
        let t = ((self.noise_floor_db - (-58.0)) / (-42.0 - (-58.0))).clamp(0.0, 1.0);
        self.config.max_spectral_flatness = 0.68 + t * (0.54 - 0.68);
        self.config.hangover_ms = 220.0 + t * (180.0 - 220.0);
    }

    fn step_auto_calibration(
        &mut self,
        raw_rms_db: f32,
        hm: HarmonicityMetrics,
        unboosted_peak_lin: f32,
        percussive_blocked: bool,
    ) {
        if !self.auto_calibrate || self.manual_override || self.calibrating || !self.config.enabled
        {
            return;
        }
        let quiet_closed = !self.is_open && self.hangover_remaining == 0;
        if quiet_closed {
            self.closed_cooldown_hops = self.closed_cooldown_hops.saturating_add(1);
        } else {
            self.closed_cooldown_hops = 0;
            self.upward_persist_hops = 0;
        }

        let delta_abs = if self.has_prev_rms {
            (raw_rms_db - self.prev_rms_db).abs()
        } else {
            0.0
        };
        let rms_in_ambient_band = raw_rms_db > -88.0 && raw_rms_db <= -32.0;

        match self.auto_phase {
            AutoCalPhase::StartupLock => {
                self.startup_total_hops = self.startup_total_hops.saturating_add(1);
                let cooldown_ok = self.startup_total_hops <= AUTO_STARTUP_MAX_HOPS
                    || self.closed_cooldown_hops >= 6;
                let eligible = quiet_closed
                    && cooldown_ok
                    && rms_in_ambient_band
                    && hm.harmonicity_score < 0.95
                    && (hm.spectral_flatness >= 0.40
                        || unboosted_peak_lin < MIN_INBAND_CQT_PEAK * 1.5)
                    && !percussive_blocked
                    && delta_abs <= 4.0;

                if eligible && self.startup_clean_count < AUTO_STARTUP_MAX_HOPS {
                    self.startup_rms[self.startup_clean_count] = raw_rms_db;
                    self.startup_harm[self.startup_clean_count] = hm.harmonicity_score;
                    self.startup_clean_count += 1;
                }

                let n = self.startup_clean_count;
                let should_lock =
                    n >= 14 || (self.startup_total_hops >= AUTO_STARTUP_MAX_HOPS && n >= 8);
                if should_lock {
                    let mut rms_s = self.startup_rms;
                    rms_s[..n].sort_by(|a, b| a.total_cmp(b));
                    let mut harm_s = self.startup_harm;
                    harm_s[..n].sort_by(|a, b| a.total_cmp(b));
                    let p25_rms = rms_s[(n / 4).min(n - 1)];
                    let p70_rms = rms_s[((n * 7) / 10).min(n - 1)];
                    let p90_rms = rms_s[((n * 9) / 10).min(n - 1)];
                    let p50_harm = harm_s[(n / 2).min(n - 1)];
                    let p85_harm = harm_s[((n * 85) / 100).min(n - 1)];

                    let unstable = (p90_rms - p25_rms) > 8.0;
                    self.slew_target_floor_db =
                        (if unstable { p25_rms } else { p70_rms }).clamp(-75.0, -34.0);
                    self.slew_target_harm =
                        (if unstable { p50_harm } else { p85_harm }).clamp(0.5, 1.35);
                    self.slew_hops_remaining = 6;
                    self.auto_phase = AutoCalPhase::Tracking;
                    self.step_startup_slew();
                }
            }
            AutoCalPhase::Tracking => {
                if self.slew_hops_remaining > 0 {
                    self.step_startup_slew();
                    return;
                }

                let eligible = quiet_closed
                    && self.closed_cooldown_hops >= 8
                    && rms_in_ambient_band
                    && hm.harmonicity_score < 0.92
                    && (hm.spectral_flatness >= 0.42
                        || unboosted_peak_lin < MIN_INBAND_CQT_PEAK * 1.5)
                    && !percussive_blocked
                    && delta_abs <= 3.5;

                if eligible {
                    let dt = (self.config.hop_ms / 1000.0).clamp(0.01, 0.25);
                    if raw_rms_db < self.noise_floor_db {
                        self.upward_persist_hops = 0;
                        let a_down = 1.0 - (-dt / 2.5).exp();
                        let step =
                            ((raw_rms_db - self.noise_floor_db) * a_down).clamp(-(2.5 * dt), 0.0);
                        self.noise_floor_db += step;
                    } else {
                        self.upward_persist_hops = self.upward_persist_hops.saturating_add(1);
                        if self.upward_persist_hops >= 16 {
                            let a_up = 1.0 - (-dt / 4.0).exp();
                            let step =
                                ((raw_rms_db - self.noise_floor_db) * a_up).clamp(0.0, 2.0 * dt);
                            self.noise_floor_db += step;
                        }
                    }
                    let a_harm = 1.0 - (-dt / 3.0).exp();
                    self.ambient_harm_ema +=
                        a_harm * (hm.harmonicity_score - self.ambient_harm_ema);
                    self.apply_auto_derived_params();
                } else if raw_rms_db <= self.noise_floor_db {
                    self.upward_persist_hops = 0;
                }
            }
            AutoCalPhase::Off | AutoCalPhase::ManualOverride => {}
        }
    }

    fn step_startup_slew(&mut self) {
        if self.slew_hops_remaining == 0 {
            return;
        }
        let rem = f32::from(self.slew_hops_remaining);
        let floor_delta = (self.slew_target_floor_db - self.noise_floor_db) / rem;
        self.noise_floor_db += floor_delta.clamp(-2.0, 2.0);
        self.ambient_harm_ema += (self.slew_target_harm - self.ambient_harm_ema) / rem;
        self.slew_hops_remaining -= 1;
        if self.slew_hops_remaining == 0 {
            self.noise_floor_db = self.slew_target_floor_db;
            self.ambient_harm_ema = self.slew_target_harm;
        }
        self.apply_auto_derived_params();
    }

    /// Updates the gate configuration without losing the learned room noise floor.
    pub fn set_config(&mut self, config: NoiseGateConfig) {
        self.config = config;
        if !self.config.enabled {
            self.is_open = true;
        }
    }

    /// Resets dynamic gate state (hysteresis, hangover, causal HPR ring, calibration buffer).
    pub fn reset(&mut self) {
        self.is_open = false;
        self.hangover_remaining = 0;
        self.calibrating = false;
        self.cal_rms_samples.clear();
        self.cal_harm_samples.clear();
        self.hpr_ring = [[0.0; SIDE_BAND_BINS]; HPR_HISTORY_LEN];
        self.hpr_pos = 0;
        self.hpr_filled = 0;
        self.has_prev_rms = false;
        self.closed_cooldown_hops = 0;
        self.upward_persist_hops = 0;
        self.slew_hops_remaining = 0;
        if self.auto_calibrate && !self.manual_override {
            self.arm_startup_lock();
        }
    }

    /// Begins a 2-second ambient room-noise calibration capture.
    pub fn begin_calibration(&mut self) {
        self.calibrating = true;
        self.cal_rms_samples.clear();
        self.cal_harm_samples.clear();
    }

    /// Finalizes ambient room-noise calibration and adapts `open_db` (`<= -34 dBFS`) & `min_harmonicity`.
    pub fn finish_calibration(&mut self) -> RoomCalibrationResult {
        self.calibrating = false;
        let n = self.cal_rms_samples.len();
        if n == 0 {
            return RoomCalibrationResult {
                noise_floor_db: self.noise_floor_db,
                ambient_harmonicity_p90: 0.85,
                adapted_open_db: self.config.open_db,
                adapted_min_harmonicity: self.config.min_harmonicity,
                frames_measured: 0,
                contamination_detected: false,
            };
        }

        let mut rms_sorted = self.cal_rms_samples.clone();
        rms_sorted.sort_by(|a, b| a.total_cmp(b));
        let p25_rms = rms_sorted[(n / 4).min(n - 1)];
        let p75_rms = rms_sorted[((n * 3) / 4).min(n - 1)];
        let p90_rms = rms_sorted[((n * 9) / 10).min(n - 1)];
        let max_rms = rms_sorted[n - 1];

        let mut harm_sorted = self.cal_harm_samples.clone();
        harm_sorted.sort_by(|a, b| a.total_cmp(b));
        let p50_harm = harm_sorted[(n / 2).min(n - 1)];
        let p90_harm = harm_sorted[((n * 9) / 10).min(n - 1)];

        // Detect accidental guitar strum or loud speech during the 2-second silent calibration
        let contamination_detected =
            max_rms > -32.0 || ((p90_rms - p25_rms) > 9.0 && p90_harm > 1.35);

        let noise_floor_db = if contamination_detected {
            p25_rms
        } else {
            p75_rms
        };
        let ambient_harm_ref = if contamination_detected {
            p50_harm
        } else {
            p90_harm
        };

        // Guardrail #4: cap automatic room calibration at `-34.0 dBFS` while manual slider stays unrestricted
        let adapted_open_db = (noise_floor_db + 10.0).clamp(-56.0, -34.0);
        let adapted_min_harmonicity = (ambient_harm_ref + 0.25).clamp(0.92, 1.48);

        self.noise_floor_db = noise_floor_db;
        self.ambient_harm_ema = ambient_harm_ref.clamp(0.5, 1.35);
        self.slew_hops_remaining = 0;
        self.config.open_db = adapted_open_db;
        self.config.min_harmonicity = adapted_min_harmonicity;
        self.is_open = false;
        self.hangover_remaining = 0;
        if self.auto_calibrate && !self.manual_override {
            self.auto_phase = AutoCalPhase::Tracking;
        }

        RoomCalibrationResult {
            noise_floor_db,
            ambient_harmonicity_p90: ambient_harm_ref,
            adapted_open_db,
            adapted_min_harmonicity,
            frames_measured: n,
            contamination_detected,
        }
    }

    /// Updates the `L_t = 5` HPR ring on `1.0x` linear bins and checks whether an unopened frame
    /// resembles a broadband percussive knock / pick scrape (`L_f = 11` vertical median ridge
    /// lacking sustained harmonic continuity & weak Log-HPS).
    fn check_broadband_percussive_reject(
        &mut self,
        lin_1x: &[f64; NUM_CQT_BINS],
        harmonicity_score: f32,
    ) -> bool {
        let slot = &mut self.hpr_ring[self.hpr_pos];
        for (dst, &v) in slot.iter_mut().zip(lin_1x[..SIDE_BAND_BINS].iter()) {
            *dst = v as f32;
        }
        self.hpr_pos = (self.hpr_pos + 1) % HPR_HISTORY_LEN;
        if self.hpr_filled < HPR_HISTORY_LEN {
            self.hpr_filled += 1;
        }

        if self.is_open || !self.config.harmonic_gate_enabled {
            return false;
        }

        let half_v = HPR_VERT_KERNEL / 2;
        let mut sum_lin = 0.0_f64;
        let mut sum_vert_med = 0.0_f64;
        let mut sum_temp_med = 0.0_f64;

        let mut vert_win = [0.0_f32; HPR_VERT_KERNEL];
        let mut temp_win = [0.0_f32; HPR_HISTORY_LEN];

        for b in 0..SIDE_BAND_BINS {
            let cur_v = lin_1x[b].max(0.0);
            sum_lin += cur_v;

            for (wi, offset) in (-(half_v as isize)..=(half_v as isize)).enumerate() {
                let idx = (b as isize + offset).clamp(0, (SIDE_BAND_BINS - 1) as isize) as usize;
                vert_win[wi] = lin_1x[idx] as f32;
            }
            vert_win.sort_by(|a, b| a.total_cmp(b));
            let p_vert = f64::from(vert_win[half_v]);
            sum_vert_med += p_vert;

            let tf = self.hpr_filled;
            for (t, tw_slot) in temp_win.iter_mut().enumerate().take(tf) {
                *tw_slot = self.hpr_ring[t][b];
            }
            temp_win[..tf].sort_by(|a, b| a.total_cmp(b));
            let h_temp = f64::from(temp_win[tf / 2]);
            sum_temp_med += h_temp;
        }

        if sum_lin <= 1e-6 {
            return false;
        }
        let broadband_fill = sum_vert_med / sum_lin;
        let temporal_harm_ratio = sum_temp_med / (sum_temp_med + sum_vert_med + 1e-9);

        broadband_fill > 0.46
            && temporal_harm_ratio < 0.35
            && harmonicity_score < self.config.min_harmonicity * 1.35
    }

    /// Evaluates one CQT frame + unboosted post-HPF RMS level through the adaptive gate state machine.
    pub fn process_frame(
        &mut self,
        rms_db: f32,
        raw_log_cqt: &[f32; NUM_CQT_BINS],
    ) -> NoiseGateDecision {
        self.process_frame_with_agc(rms_db, raw_log_cqt, 0.0)
    }

    /// Branch-isolated evaluation (`RFC-0008` + `RFC-0009`): unscales ALL `144` linear CQT bins by
    /// `agc_gain_db` before computing Log-HPS, Spectral Flatness, `MIN_INBAND_CQT_PEAK`, and Causal
    /// HPR so Pre-AGC never pumps ambient noise or scrapes to open the gate.
    pub fn process_frame_with_agc(
        &mut self,
        raw_rms_db: f32,
        raw_log_cqt: &[f32; NUM_CQT_BINS],
        agc_gain_db: f32,
    ) -> NoiseGateDecision {
        let (lin_1x, unboosted_peak_lin64) = decode_unscaled_linear_cqt(raw_log_cqt, agc_gain_db);
        let hm = compute_log_hps_and_flatness_from_linear(&lin_1x, unboosted_peak_lin64);
        let unboosted_peak_lin = unboosted_peak_lin64 as f32;
        let percussive_blocked =
            self.check_broadband_percussive_reject(&lin_1x, hm.harmonicity_score);

        if self.calibrating {
            self.cal_rms_samples.push(raw_rms_db);
            self.cal_harm_samples.push(hm.harmonicity_score);
        }

        if !self.config.enabled {
            self.is_open = true;
            self.prev_rms_db = raw_rms_db;
            self.has_prev_rms = true;
            return NoiseGateDecision {
                gate_open: true,
                rms_db: raw_rms_db,
                harmonicity_score: hm.harmonicity_score,
                spectral_flatness: hm.spectral_flatness,
                open_db: self.config.open_db,
                noise_floor_db: self.noise_floor_db,
                auto_cal_phase: self.auto_phase,
                manual_override: self.manual_override,
            };
        }

        let hangover_frames = (self.config.hangover_ms / self.config.hop_ms.max(1.0))
            .round()
            .max(1.0) as usize;
        let close_db = self.config.close_db();

        let harmonic_ok_open = if self.config.harmonic_gate_enabled {
            let sfm_limit = if hm.harmonicity_score >= self.config.min_harmonicity * 1.40 {
                (self.config.max_spectral_flatness + 0.08).min(0.74)
            } else {
                self.config.max_spectral_flatness
            };
            !percussive_blocked
                && unboosted_peak_lin >= MIN_INBAND_CQT_PEAK
                && hm.harmonicity_score >= self.config.min_harmonicity
                && hm.spectral_flatness <= sfm_limit
        } else {
            true
        };

        let harmonic_ok_hold = if self.config.harmonic_gate_enabled {
            unboosted_peak_lin >= MIN_INBAND_CQT_PEAK * 0.4
                && hm.harmonicity_score >= self.config.min_harmonicity * 0.75
                && hm.spectral_flatness <= (self.config.max_spectral_flatness + 0.14).min(0.78)
        } else {
            true
        };

        if !self.is_open {
            if raw_rms_db >= self.config.open_db && harmonic_ok_open {
                self.is_open = true;
                self.hangover_remaining = hangover_frames;
            }
        } else if raw_rms_db >= close_db && harmonic_ok_hold {
            self.hangover_remaining = hangover_frames;
        } else if self.hangover_remaining > 0 && raw_rms_db >= close_db - 6.0 {
            // Preserve guitar decay tails and ride through brief pick/strum transients (~200 ms max)
            self.hangover_remaining -= 1;
        } else {
            self.is_open = false;
            self.hangover_remaining = 0;
        }

        self.step_auto_calibration(raw_rms_db, hm, unboosted_peak_lin, percussive_blocked);
        self.prev_rms_db = raw_rms_db;
        self.has_prev_rms = true;

        NoiseGateDecision {
            gate_open: self.is_open,
            rms_db: raw_rms_db,
            harmonicity_score: hm.harmonicity_score,
            spectral_flatness: hm.spectral_flatness,
            open_db: self.config.open_db,
            noise_floor_db: self.noise_floor_db,
            auto_cal_phase: self.auto_phase,
            manual_override: self.manual_override,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cqt::{CausalWindow, CqtConfig, CqtEngine};
    use crate::stream::{StreamConfig, StreamProcessor};
    use crate::tuning::TuningConfig;

    fn lcg_next(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = f64::from(*state >> 8) / 16_777_216.0;
        (2.0 * u - 1.0) as f32
    }

    fn scale_to_dbfs(samples: &mut [f32], target_dbfs: f64) {
        let sum_sq: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let rms = (sum_sq / samples.len().max(1) as f64).sqrt();
        if rms > 1e-9 {
            let target_rms = 10.0_f64.powf(target_dbfs / 20.0);
            let gain = (target_rms / rms) as f32;
            for s in samples.iter_mut() {
                *s *= gain;
            }
        }
    }

    fn synth_karplus_chord(sr: u32, midi_notes: &[u8], dur_sec: f64, seed: u32) -> Vec<f32> {
        let n_samp = (sr as f64 * dur_sec) as usize;
        let mut out = vec![0.0_f32; n_samp];
        let mut rng = seed;
        let gain = 0.7 / (midi_notes.len() as f32).sqrt();

        for (s_idx, &midi) in midi_notes.iter().enumerate() {
            let freq = 440.0 * 2.0_f64.powf((f64::from(midi) - 69.0) / 12.0);
            let period = ((f64::from(sr) / freq).round() as usize).max(8);
            let mut ring = vec![0.0_f32; period];
            let mut lp = 0.0_f32;
            for (i, slot) in ring.iter_mut().enumerate() {
                lp = 0.65 * lp + 0.35 * lcg_next(&mut rng);
                let fund = 0.35 * ((2.0 * PI * i as f64 / period as f64).sin() as f32);
                *slot = (lp + fund) * gain;
            }
            let onset = (s_idx as f64 * 0.004 * f64::from(sr)) as usize;
            let mut idx = 0_usize;
            for sample in out.iter_mut().skip(onset) {
                let cur = ring[idx];
                let next = ring[(idx + 1) % period];
                ring[idx] = 0.9978 * 0.5 * (cur + next);
                idx = (idx + 1) % period;
                *sample += cur;
            }
        }
        out
    }

    #[test]
    fn butterworth_60hz_hpf_attenuates_50hz_while_preserving_guitar_d2() {
        let sr = f64::from(TARGET_SAMPLE_RATE);
        let measure_gain_db = |freq_hz: f64| -> f64 {
            let mut hpf = BiquadHpf60::new(sr, 60.0);
            let n = 22_050;
            let mut in_sq = 0.0_f64;
            let mut out_sq = 0.0_f64;
            for i in 0..n {
                let x = (2.0 * PI * freq_hz * i as f64 / sr).sin() as f32;
                let y = hpf.process_sample(x);
                if i >= n / 2 {
                    in_sq += f64::from(x) * f64::from(x);
                    out_sq += f64::from(y) * f64::from(y);
                }
            }
            10.0 * (out_sq / in_sq).log10()
        };

        let g_20 = measure_gain_db(20.0);
        let g_50 = measure_gain_db(50.0);
        let g_60 = measure_gain_db(60.0);
        let g_d2 = measure_gain_db(73.42);
        let g_a3 = measure_gain_db(220.0);

        assert!(
            g_20 < -18.0,
            "20 Hz rumble should drop >18 dB, got {g_20:.2}"
        );
        assert!(g_50 < -4.2, "50 Hz hum should drop >4.2 dB, got {g_50:.2}");
        assert!(
            (g_60 + 3.01).abs() < 0.15,
            "60 Hz cutoff must be -3.01 dB, got {g_60:.2}"
        );
        assert!(
            g_d2 > -1.8,
            "Drop-D D2 (73.42 Hz) must stay mostly intact, got {g_d2:.2}"
        );
        assert!(
            g_a3 > -0.1,
            "Guitar mid-band (220 Hz) must be flat, got {g_a3:.2}"
        );
    }

    #[test]
    fn noise_gate_blocks_hum_pink_noise_knocks_and_passes_guitar_chords_with_decay() {
        let sr = TARGET_SAMPLE_RATE;
        let run_gate_ratio = |pcm: &[f32], cfg: NoiseGateConfig| -> (f32, f32, f32) {
            let mut proc = StreamProcessor::new(StreamConfig {
                input_sample_rate: sr,
                cqt: CqtConfig {
                    window: CausalWindow::hybrid_asym_vqt_default(),
                    hop_size: HOP_SIZE,
                },
                tuning: TuningConfig::default(),
                enable_tuning_compensation: true,
            })
            .unwrap();
            proc.set_live_hpf(true);
            let mut gate = LiveNoiseGate::new(cfg);
            let frames = proc.push(pcm).unwrap();
            assert!(frames.len() >= 10);
            let mut open_cnt = 0_usize;
            let mut sum_h = 0.0_f32;
            let mut sum_f = 0.0_f32;
            for fr in &frames {
                let dec = gate.process_frame(fr.rms_db, &fr.raw_log_cqt);
                if dec.gate_open {
                    open_cnt += 1;
                }
                sum_h += dec.harmonicity_score;
                sum_f += dec.spectral_flatness;
            }
            let n = frames.len() as f32;
            (open_cnt as f32 / n, sum_h / n, sum_f / n)
        };

        let cfg = NoiseGateConfig::from_preset(NoiseGatePreset::Normal);

        // (a) Silence + 50 Hz electrical mains hum (-35 dBFS)
        let mut hum: Vec<f32> = (0..(sr as usize * 3))
            .map(|i| (2.0 * PI * 50.0 * i as f64 / f64::from(sr)).sin() as f32)
            .collect();
        scale_to_dbfs(&mut hum, -35.0);
        let (hum_open, hum_h, _) = run_gate_ratio(&hum, cfg);
        assert!(
            hum_open <= 0.05,
            "50 Hz hum must be >=95% blocked (open_ratio={hum_open:.3}, harm={hum_h:.2})"
        );

        // (b) Room fan pink/white noise (-32 dBFS) via Paul Kellet pink filter
        let mut rng = 12345_u32;
        let (mut b0, mut b1, mut b2) = (0.0_f32, 0.0_f32, 0.0_f32);
        let mut pink: Vec<f32> = (0..(sr as usize * 3))
            .map(|_| {
                let w = lcg_next(&mut rng);
                b0 = 0.99765 * b0 + w * 0.099_046;
                b1 = 0.96300 * b1 + w * 0.296_516_4;
                b2 = 0.57000 * b2 + w * 1.052_691_3;
                b0 + b1 + b2 + w * 0.1848
            })
            .collect();
        scale_to_dbfs(&mut pink, -32.0);
        let (pink_open, pink_h, pink_sfm) = run_gate_ratio(&pink, cfg);
        assert!(
            pink_open <= 0.05,
            "Pink noise (-32 dBFS) must be >=95% blocked (open={pink_open:.3}, harm={pink_h:.2}, sfm={pink_sfm:.2})"
        );

        // (c) Non-harmonic percussive knocks / body taps
        let mut knocks = vec![0.0_f32; sr as usize * 3];
        let mut k_rng = 777_u32;
        for tap in 0..6 {
            let start = tap * (sr as usize / 2) + 2000;
            for j in 0..220 {
                let env = (-(j as f32) / 35.0).exp();
                knocks[start + j] = lcg_next(&mut k_rng) * env * 0.35;
            }
        }
        let (knock_open, knock_h, knock_sfm) = run_gate_ratio(&knocks, cfg);
        assert!(
            knock_open <= 0.05,
            "Percussive knocks must be >=95% blocked (open={knock_open:.3}, harm={knock_h:.2}, sfm={knock_sfm:.2})"
        );

        // (d) Polyphonic guitar chord progression (C, G, Am, F) including quiet decay (-42 dBFS)
        let chords: &[&[u8]] = &[
            &[48, 52, 55, 60, 64],     // C
            &[43, 47, 50, 55, 59, 67], // G
            &[45, 52, 57, 60, 64],     // Am
            &[41, 48, 53, 57, 60, 65], // F
        ];
        let mut prog = Vec::new();
        for (idx, notes) in chords.iter().enumerate() {
            let mut seg = synth_karplus_chord(sr, notes, 1.4, 900 + idx as u32);
            scale_to_dbfs(&mut seg, -22.0);
            prog.extend_from_slice(&seg);
        }
        let (guitar_open, guitar_h, guitar_sfm) = run_gate_ratio(&prog, cfg);
        assert!(
            guitar_open >= 0.90,
            "Polyphonic guitar chords must stay >=90% open (open={guitar_open:.3}, harm={guitar_h:.2}, sfm={guitar_sfm:.2})"
        );

        // Soft decay-only guitar chord scaled down to -42 dBFS must retain strong Log-HPS
        let mut soft_c = synth_karplus_chord(sr, &[48, 52, 55, 60, 64], 1.5, 555);
        scale_to_dbfs(&mut soft_c, -42.0);
        let mut cqt = CqtEngine::new(CqtConfig {
            window: CausalWindow::hybrid_asym_vqt_default(),
            hop_size: HOP_SIZE,
        })
        .unwrap();
        let soft_frames = cqt.compute_batch_log1p(&soft_c);
        let mid_hm = compute_log_hps_and_flatness(&soft_frames[soft_frames.len() / 2]);
        assert!(
            mid_hm.harmonicity_score >= 1.35,
            "Log-HPS must remain strong on soft -42 dBFS guitar tail, got {:.2}",
            mid_hm.harmonicity_score
        );
    }

    #[test]
    fn room_calibration_adapts_thresholds_from_ambient_frames() {
        let mut gate = LiveNoiseGate::new(NoiseGateConfig::default());
        gate.begin_calibration();
        let quiet_frame = [0.001_f32; NUM_CQT_BINS];
        for i in 0..43 {
            let rms = -52.0 + (i % 5) as f32 * 0.5;
            let _ = gate.process_frame(rms, &quiet_frame);
        }
        let res = gate.finish_calibration();
        assert_eq!(res.frames_measured, 43);
        assert!(!res.contamination_detected);
        assert!(res.noise_floor_db > -52.5 && res.noise_floor_db < -49.0);
        assert!((res.adapted_open_db - (res.noise_floor_db + 10.0)).abs() < 0.01);
        assert!((gate.config().open_db - res.adapted_open_db).abs() < 0.01);
    }

    #[test]
    fn room_calibration_enforces_minus_34dbfs_ceiling_and_detects_strum_contamination() {
        let mut gate = LiveNoiseGate::new(NoiseGateConfig::default());
        gate.begin_calibration();
        let quiet_frame = [0.001_f32; NUM_CQT_BINS];
        // Loud AC room at -38 dBFS -> adapted_open_db must cap at -34.0 dBFS (not -28 dBFS)
        for _ in 0..40 {
            let _ = gate.process_frame(-38.0, &quiet_frame);
        }
        let res_loud = gate.finish_calibration();
        assert!((res_loud.adapted_open_db - (-34.0)).abs() < 1e-4);

        // Accidental guitar pluck (-22 dBFS) mid-calibration -> flagged & falls back to quiet quartile
        gate.begin_calibration();
        for _ in 0..32 {
            let _ = gate.process_frame(-50.0, &quiet_frame);
        }
        let mut chord_frame = [0.001_f32; NUM_CQT_BINS];
        chord_frame[20] = 0.25;
        chord_frame[44] = 0.16;
        for _ in 0..8 {
            let _ = gate.process_frame(-22.0, &chord_frame);
        }
        let res_contam = gate.finish_calibration();
        assert!(res_contam.contamination_detected);
        assert!(
            res_contam.adapted_open_db <= -39.0,
            "Contaminated calibration must use lower quartile instead of locking out quiet strums: got {}",
            res_contam.adapted_open_db
        );
    }

    #[test]
    fn live_pre_agc_lifts_quiet_lpf_guitar_while_freezing_on_noise_floor() {
        let sr = TARGET_SAMPLE_RATE;
        let mut agc = LivePreAgc::new(LiveAgcConfig {
            enabled: true,
            target_rms_db: -20.0,
            max_boost_db: 22.0,
            min_gain_db: -6.0,
            manual_boost_db: 0.0,
            noise_floor_db: -52.0,
        });

        // 1. Ambient room noise at -50 dBFS (< freeze_thr = -46 dBFS) must NOT be boosted
        let mut rng = 42_u32;
        let mut ambient: Vec<f32> = (0..(sr as usize)).map(|_| lcg_next(&mut rng)).collect();
        scale_to_dbfs(&mut ambient, -50.0);
        let (amb_out, amb_gain_db) = agc.process_cqt_branch(&ambient);
        let amb_out_rms = compute_rms_db(&amb_out);
        assert!(
            amb_gain_db.abs() < 0.2 && (amb_out_rms - (-50.0)).abs() < 0.5,
            "Noise-floor freeze failed: gain={amb_gain_db:.2} dB, out_rms={amb_out_rms:.2} dBFS"
        );

        // 2. Quiet -38 dBFS nylon/warm guitar with 3.5 kHz 1-pole LPF (weak 4th harmonic)
        let mut nylon = synth_karplus_chord(sr, &[41, 48, 53, 57, 60, 65], 1.6, 2026);
        let mut lp_state = 0.0_f32;
        let alpha_lpf = 0.42_f32; // ~3.2 kHz roll-off at 22.05 kHz
        for s in &mut nylon {
            lp_state += alpha_lpf * (*s - lp_state);
            *s = lp_state;
        }
        scale_to_dbfs(&mut nylon, -38.0);

        let (boosted, mean_gain_db) = agc.process_cqt_branch(&nylon);
        let steady_rms = compute_rms_db(&boosted[sr as usize / 4..]);
        assert!(
            mean_gain_db > 12.0 && steady_rms > -24.0 && steady_rms < -17.0,
            "Pre-AGC should lift -38 dBFS guitar near -20 dBFS, got gain={mean_gain_db:.2} dB, rms={steady_rms:.2}"
        );

        // Verify branch-isolated gate passes the quiet -38 dBFS LPF guitar while blocking -50 dBFS noise
        let mut cqt = CqtEngine::new(CqtConfig {
            window: CausalWindow::hybrid_asym_vqt_default(),
            hop_size: HOP_SIZE,
        })
        .unwrap();
        let mut gate = LiveNoiseGate::new(NoiseGateConfig::default());
        let amb_frames = cqt.compute_batch_log1p(&amb_out);
        for fr in &amb_frames {
            let dec = gate.process_frame_with_agc(-50.0, fr, amb_gain_db);
            assert!(!dec.gate_open, "Ambient noise must stay closed");
        }
        cqt.reset();
        let gtr_frames = cqt.compute_batch_log1p(&boosted);
        let open_cnt = gtr_frames
            .iter()
            .filter(|fr| {
                gate.process_frame_with_agc(-38.0, fr, mean_gain_db)
                    .gate_open
            })
            .count();
        assert!(
            open_cnt as f32 / gtr_frames.len() as f32 >= 0.90,
            "Quiet -38 dBFS 4kHz-LPF guitar must stay >=90% open, got {}/{}",
            open_cnt,
            gtr_frames.len()
        );
    }

    #[test]
    fn side_channel_guards_distinguish_maj7_overtone_octave_slash_and_monophonic_solo() {
        // 1. Open C triad where Major-3rd (E3 = bin 28) has 3rd harmonic at B4 (bin 66), NO B2/B3 string:
        //    AND G3 (bin 34) is above C3 (bin 20) -> must flag maj7 overtone & reject C/G!
        let mut c_open_lin = [0.001_f32; NUM_CQT_BINS];
        c_open_lin[20] = 1.6; // C3
        c_open_lin[28] = 1.1; // E3 (maj3)
        c_open_lin[34] = 1.0; // G3 (above C3!)
        c_open_lin[44] = 1.2; // C4
        c_open_lin[66] = 0.7; // 3 * E3 = B4 (+19 st above E3)
        let mut c_open_log = [0.0_f32; NUM_CQT_BINS];
        for (i, &m) in c_open_lin.iter().enumerate() {
            c_open_log[i] = m.ln_1p();
        }
        let sc_c = evaluate_live_side_channel(&c_open_log, true, 0);
        assert_ne!(
            sc_c.maj7_overtone_mask & (1_u16 << 0),
            0,
            "Open C with B4 solely at 3*E3 must trigger maj7 overtone guard"
        );
        assert_eq!(
            sc_c.slash_bass_allowed_by_root[0] & (1_u16 << 7),
            0,
            "Open C with C3 < G3 must reject false C/G slash bass"
        );

        // 2. Intentional Cmaj7 (pluck B3 = bin 42): must NOT trigger false maj7 overtone mask
        let mut cmaj7_lin = c_open_lin;
        cmaj7_lin[42] = 0.9; // B3 real plucked 7th string below B4
        let mut cmaj7_log = [0.0_f32; NUM_CQT_BINS];
        for (i, &m) in cmaj7_lin.iter().enumerate() {
            cmaj7_log[i] = m.ln_1p();
        }
        let sc_cmaj7 = evaluate_live_side_channel(&cmaj7_log, true, 0);
        assert_eq!(
            sc_cmaj7.maj7_overtone_mask & (1_u16 << 0),
            0,
            "Real Cmaj7 with B3 fundamental must not be flagged as pure overtone"
        );

        // 3. Intentional D/F# (F#2 = bin 8 < D3 = bin 24): MUST allow F# slash on D!
        let mut dfsharp_lin = [0.001_f32; NUM_CQT_BINS];
        dfsharp_lin[8] = 1.4; // F#2 bass
        dfsharp_lin[24] = 1.2; // D3 root
        dfsharp_lin[38] = 1.0; // A3
        dfsharp_lin[48] = 1.1; // D4
        let mut dfsharp_log = [0.0_f32; NUM_CQT_BINS];
        for (i, &m) in dfsharp_lin.iter().enumerate() {
            dfsharp_log[i] = m.ln_1p();
        }
        let sc_df = evaluate_live_side_channel(&dfsharp_log, true, 0);
        assert_ne!(
            sc_df.slash_bass_allowed_by_root[2] & (1_u16 << 6),
            0,
            "D/F# with F#2 (bin 8) < D3 (bin 24) MUST be permitted by Octave-Order guard"
        );

        // 4. Polyphony index N_eff: single note + streak > 6 sets solo_likely; E5 power chord does NOT
        let mut mono_log = [0.001_f32; NUM_CQT_BINS];
        mono_log[28] = 1.5_f32.ln_1p(); // single E3
        mono_log[52] = 0.7_f32.ln_1p(); // E4
        let mut streak = 0_u32;
        let mut solo_flag = false;
        for hop in 0..8 {
            let sc_m = evaluate_live_side_channel(&mono_log, true, streak);
            streak = sc_m.solo_streak;
            solo_flag = sc_m.solo_likely;
            if hop < 6 {
                assert!(!solo_flag, "Must wait > 6 hops before flagging solo_likely");
            }
        }
        assert!(
            solo_flag,
            "Sustained single-note melody > 6 hops must set solo_likely"
        );

        let mut e5_log = [0.001_f32; NUM_CQT_BINS];
        e5_log[4] = 1.4_f32.ln_1p(); // E2
        e5_log[18] = 1.3_f32.ln_1p(); // B2
        e5_log[28] = 1.1_f32.ln_1p(); // E3
        let sc_e5 = evaluate_live_side_channel(&e5_log, true, 0);
        assert!(
            sc_e5.n_eff >= 1.85,
            "E5 power chord must have N_eff >= 1.85, got {}",
            sc_e5.n_eff
        );

        // Leaky hysteresis: from solo_streak=12, 1 polyphonic transition hop stays solo_likely (8 > 6),
        // and 2 consecutive polyphonic hops clear solo_likely (4 <= 6).
        let sc_trans1 = evaluate_live_side_channel(&e5_log, true, 12);
        assert_eq!(sc_trans1.solo_streak, 8);
        assert!(sc_trans1.solo_likely);
        let sc_trans2 = evaluate_live_side_channel(&e5_log, true, sc_trans1.solo_streak);
        assert_eq!(sc_trans2.solo_streak, 4);
        assert!(!sc_trans2.solo_likely);

        // 5. Realistic Karplus-Strong single acoustic guitar string (A3 = MIDI 57) vs E5 power chord
        let mut engine = CqtEngine::new(CqtConfig {
            window: CausalWindow::hybrid_asym_vqt_default(),
            hop_size: HOP_SIZE,
        })
        .unwrap();
        let mut single_sig = synth_karplus_chord(TARGET_SAMPLE_RATE, &[57], 0.85, 777);
        scale_to_dbfs(&mut single_sig, -19.0);
        let single_frames = engine.compute_batch_linear(&single_sig);
        let mut ks_streak = 0_u32;
        let mut ks_solo = false;
        let mut ks_neffs = Vec::new();
        for fr in single_frames.iter().skip(4) {
            let mut log_fr = [0.0_f32; NUM_CQT_BINS];
            for (i, &m) in fr.iter().enumerate() {
                log_fr[i] = m.ln_1p();
            }
            let sc = evaluate_live_side_channel(&log_fr, true, ks_streak);
            ks_streak = sc.solo_streak;
            ks_solo = ks_solo || sc.solo_likely;
            ks_neffs.push(sc.n_eff);
        }
        assert!(
            ks_solo,
            "Karplus-Strong single A3 string must trigger solo_likely > 6 hops (n_effs={:?})",
            ks_neffs
        );

        let mut e5_sig = synth_karplus_chord(TARGET_SAMPLE_RATE, &[40, 47, 52, 59, 64], 0.65, 888);
        scale_to_dbfs(&mut e5_sig, -19.0);
        let e5_frames = engine.compute_batch_linear(&e5_sig);
        let mut e5_streak = 0_u32;
        let mut e5_solo = false;
        for fr in e5_frames.iter().skip(4) {
            let mut log_fr = [0.0_f32; NUM_CQT_BINS];
            for (i, &m) in fr.iter().enumerate() {
                log_fr[i] = m.ln_1p();
            }
            let sc = evaluate_live_side_channel(&log_fr, true, e5_streak);
            e5_streak = sc.solo_streak;
            e5_solo = e5_solo || sc.solo_likely;
        }
        assert!(
            !e5_solo,
            "Karplus-Strong E5 power chord must NOT trigger solo_likely"
        );
    }

    fn flat_ambient_cqt(level_lin: f32) -> [f32; NUM_CQT_BINS] {
        [level_lin.ln_1p(); NUM_CQT_BINS]
    }

    fn harmonic_chord_cqt(peak_lin: f32) -> [f32; NUM_CQT_BINS] {
        let mut fr = [0.0002_f32.ln_1p(); NUM_CQT_BINS];
        // Strong C major fundamentals + harmonics (`C3=20, E3=28, G3=34` + `2f0, 3f0, 4f0`)
        for &b in &[20_usize, 28, 34] {
            for (h_idx, &off) in LOG_HPS_OFFSETS.iter().enumerate() {
                let idx = b + off;
                if idx < NUM_CQT_BINS {
                    let amp = peak_lin / (1.0 + 0.35 * h_idx as f32);
                    fr[idx] = amp.ln_1p();
                }
            }
        }
        fr
    }

    #[test]
    fn auto_cal_default_off_and_immediate_strum_does_not_poison_floor() {
        let mut gate = LiveNoiseGate::new(NoiseGateConfig::from_preset(NoiseGatePreset::Normal));
        assert_eq!(gate.auto_cal_phase(), AutoCalPhase::Off);
        gate.set_auto_calibrate(true);
        assert_eq!(gate.auto_cal_phase(), AutoCalPhase::StartupLock);

        let strum = harmonic_chord_cqt(0.08);
        // Hop 0..24: user immediately strums loudly (-18 dBFS) with 0 ms silence
        for _ in 0..24 {
            let dec = gate.process_frame(-18.0, &strum);
            assert!(
                dec.gate_open,
                "Hop-0 strum must open immediately on safe Normal priors"
            );
            assert_eq!(dec.auto_cal_phase, AutoCalPhase::StartupLock);
        }
        // Floor must remain untouched at Normal prior (-54 dB), never poisoned to -18 dB
        assert!((gate.noise_floor_db - (-54.0)).abs() < 1e-3);

        // First real silence gap (-56 dBFS broadband) triggers opportunistic lock after cooldown
        let quiet_amb = flat_ambient_cqt(0.0004);
        let mut locked = false;
        for _ in 0..35 {
            let dec = gate.process_frame(-56.0, &quiet_amb);
            if dec.auto_cal_phase == AutoCalPhase::Tracking {
                locked = true;
            }
        }
        assert!(
            locked,
            "Auto-cal must lock opportunistically on first clean silence gap"
        );
        assert!(
            gate.config().open_db <= -45.0 && gate.config().open_db >= -48.0,
            "Quiet -56 dBFS room should adapt open_db to ~-46 dBFS, got {}",
            gate.config().open_db
        );
    }

    #[test]
    fn auto_cal_synthetic_ultra_quiet_clamps_at_minus_48db_blocking_minus_50db_burst() {
        let mut gate = LiveNoiseGate::new(NoiseGateConfig::from_preset(NoiseGatePreset::Normal));
        gate.set_auto_calibrate(true);
        let synth_sil = flat_ambient_cqt(0.00005);
        for _ in 0..35 {
            let dec = gate.process_frame(-68.0, &synth_sil);
            assert!(!dec.gate_open);
        }
        assert_eq!(gate.auto_cal_phase(), AutoCalPhase::Tracking);
        assert!(
            (gate.config().open_db - (-48.0)).abs() < 1e-3,
            "Synthetic -68 dBFS silence must clamp open_db at -48.0 dBFS, got {}",
            gate.config().open_db
        );
        assert!(gate.config().min_harmonicity >= 1.05);

        // Scenario 14 Part A5 -50 dBFS non-guitar burst must stay strictly closed (-2 dB below open_db)
        let burst = flat_ambient_cqt(0.002);
        let dec_burst = gate.process_frame(-50.0, &burst);
        assert!(
            !dec_burst.gate_open,
            "-50 dBFS burst must stay blocked below -48 dBFS clamp"
        );
    }

    #[test]
    fn auto_cal_loud_ac_startup_and_mid_session_jump_converge_safely_ignoring_transients() {
        let mut gate = LiveNoiseGate::new(NoiseGateConfig::from_preset(NoiseGatePreset::Normal));
        gate.set_auto_calibrate(true);
        let quiet_amb = flat_ambient_cqt(0.0005);
        for _ in 0..30 {
            gate.process_frame(-55.0, &quiet_amb);
        }
        assert_eq!(gate.auto_cal_phase(), AutoCalPhase::Tracking);
        let baseline_open = gate.config().open_db;
        assert!(baseline_open <= -44.5);

        // Brief speech / knock transients (< 0.75 s or > -32 dBFS) must NOT pull floor up
        let loud_transient = flat_ambient_cqt(0.015);
        for _ in 0..10 {
            gate.process_frame(-28.0, &loud_transient);
        }
        assert!(
            (gate.config().open_db - baseline_open).abs() < 0.25,
            "Loud transient above -32 dBFS must not drag open_db upward"
        );

        // Steady broadband AC fan turns on at -38 dBFS (still non-harmonic -> !is_open)
        let ac_hum = flat_ambient_cqt(0.004);
        for _ in 0..180 {
            let dec = gate.process_frame(-38.0, &ac_hum);
            assert!(
                !dec.gate_open,
                "Broadband flat AC hum must stay closed by harmonic gate"
            );
        }
        assert!(
            gate.config().open_db >= -35.5 && gate.config().open_db <= -34.0,
            "Steady -38 dBFS AC must converge toward -34 dBFS ceiling, got {}",
            gate.config().open_db
        );
    }

    #[test]
    fn auto_cal_os_apo_digital_zero_rejection_and_ceiling_cap() {
        let mut gate = LiveNoiseGate::new(NoiseGateConfig::from_preset(NoiseGatePreset::Normal));
        gate.set_auto_calibrate(true);
        let zero_cqt = [0.0_f32; NUM_CQT_BINS];
        // Digital zero (-120 dBFS / -96 dBFS) from OS APO must be rejected by > -88 dBFS guard
        for _ in 0..30 {
            gate.process_frame(-120.0, &zero_cqt);
        }
        assert_eq!(gate.auto_cal_phase(), AutoCalPhase::StartupLock);
        assert!((gate.noise_floor_db - (-54.0)).abs() < 1e-3);

        // Lock onto -38 dBFS room, then apply OS APO ceiling (-44 dBFS)
        let ac_hum = flat_ambient_cqt(0.004);
        for _ in 0..30 {
            gate.process_frame(-38.0, &ac_hum);
        }
        assert_eq!(gate.auto_cal_phase(), AutoCalPhase::Tracking);
        assert!((gate.config().open_db - (-34.0)).abs() < 1e-3);
        gate.set_auto_open_ceiling_db(-44.0);
        assert!(
            (gate.config().open_db - (-44.0)).abs() < 1e-3,
            "OS APO ceiling must cap auto open_db at -44.0 dBFS"
        );
    }

    #[test]
    fn manual_override_precedence_set_switches_and_agc_controls_preserve_learned_floor() {
        let mut gate = LiveNoiseGate::new(NoiseGateConfig::from_preset(NoiseGatePreset::Normal));
        gate.set_auto_calibrate(true);
        let room = flat_ambient_cqt(0.0005);
        for _ in 0..30 {
            gate.process_frame(-56.0, &room);
        }
        let learned_open = gate.config().open_db;
        // Switching harmonic gate via set_switches must NOT clobber learned open_db
        gate.set_switches(true, false);
        assert!((gate.config().open_db - learned_open).abs() < 1e-4);
        gate.set_switches(true, true);

        // Explicit manual override takes 100% precedence
        gate.apply_manual_override(-38.0, 1.25, 0.58);
        assert!(gate.is_manual_override());
        assert_eq!(gate.auto_cal_phase(), AutoCalPhase::ManualOverride);
        for _ in 0..30 {
            let dec = gate.process_frame(-62.0, &room);
            assert!((dec.open_db - (-38.0)).abs() < 1e-4);
            assert!(dec.manual_override);
        }
        // Returning to auto clears override and re-arms StartupLock
        gate.clear_manual_override();
        assert!(!gate.is_manual_override());
        assert_eq!(gate.auto_cal_phase(), AutoCalPhase::StartupLock);

        // StreamProcessor::set_live_agc_controls preserves learned noise_floor_db verbatim
        let mut proc = StreamProcessor::new(StreamConfig::default()).unwrap();
        proc.set_live_agc_noise_floor(-41.5);
        proc.set_live_agc_controls(true, -20.0, 22.0, 3.0);
        assert!((proc.live_agc_config().noise_floor_db - (-41.5)).abs() < 1e-4);
        assert!(proc.live_agc_config().enabled);
        assert!((proc.live_agc_config().manual_boost_db - 3.0).abs() < 1e-4);
    }
}
