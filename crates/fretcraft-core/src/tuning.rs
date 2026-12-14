//! Polyphonic guitar tuning tracker and Lanczos-3 sub-bin spectral compensator.
//!
//! Specification locked by FretCraft v1.2:
//! - Estimates continuous tuning deviation in `[-50, +50]` cents via weighted circular
//!   statistics on parabolic peaks of `log1p` CQT below `1.2 kHz` (bins `0..=96`).
//! - Confidence-gated EMA (`T_half = 2.0 s`, `|z| > 0.55`, low spectral flux gate).
//! - Applies 6-tap **Lanczos-3 Windowed-Sinc** sub-bin shift directly on **linear CQT
//!   magnitudes** *before* `log1p`, with non-negative clamping (`>= 0.0`).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::cqt::{linear_to_log1p, CqtEngine};
use crate::{HOP_SIZE, NUM_CQT_BINS, TARGET_SAMPLE_RATE};

/// Upper frequency cutoff for tuning estimation (Hz).
pub const DEFAULT_TUNING_MAX_FREQ_HZ: f64 = 1200.0;
/// EMA half-life in seconds (`T_half = 2.0 s`).
pub const DEFAULT_EMA_HALF_LIFE_SEC: f64 = 2.0;
/// Circular resultant confidence gate (`|z| > 0.55`).
pub const DEFAULT_CONFIDENCE_THRESHOLD: f64 = 0.55;
/// Maximum normalized positive spectral flux permitted for tuning EMA updates.
pub const DEFAULT_FLUX_THRESHOLD: f64 = 0.25;
/// Cents per CQT bin at 24 bins per octave (`100 / 2 = 50`).
pub const CENTS_PER_BIN: f64 = 50.0;

/// Configuration parameters for [`TuningTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TuningConfig {
    /// Upper frequency bound for peak picking (Hz, default `1200.0`).
    pub max_freq_hz: f64,
    /// EMA half-life in seconds (default `2.0`).
    pub ema_half_life_sec: f64,
    /// Minimum circular resultant magnitude `|z|` required to update estimate (default `0.55`).
    pub confidence_threshold: f64,
    /// Maximum normalized positive spectral flux allowed to update EMA (default `0.25`).
    pub flux_threshold: f64,
    /// Frame hop duration in seconds (default `1024 / 22050`).
    pub hop_duration_sec: f64,
}

impl Default for TuningConfig {
    fn default() -> Self {
        Self {
            max_freq_hz: DEFAULT_TUNING_MAX_FREQ_HZ,
            ema_half_life_sec: DEFAULT_EMA_HALF_LIFE_SEC,
            confidence_threshold: DEFAULT_CONFIDENCE_THRESHOLD,
            flux_threshold: DEFAULT_FLUX_THRESHOLD,
            hop_duration_sec: HOP_SIZE as f64 / f64::from(TARGET_SAMPLE_RATE),
        }
    }
}

/// Output of [`TuningTracker::update`] for a single frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TuningEstimate {
    /// Committed tuning deviation in cents, wrapped to `[-50.0, +50.0]`.
    pub cents: f32,
    /// Current bias-corrected EMA circular resultant magnitude `|z|` in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Normalized positive spectral flux in the tuning band `< 1.2 kHz`.
    pub spectral_flux: f32,
    /// `true` if this frame passed both the flux gate and `|z| > 0.55` gate to update `cents`.
    pub updated: bool,
}

/// Stateful polyphonic tuning tracker using circular statistics and confidence-gated EMA.
#[derive(Debug, Clone)]
pub struct TuningTracker {
    config: TuningConfig,
    max_bin: usize,
    ema_alpha: f64,
    prev_log_cqt: Option<[f32; NUM_CQT_BINS]>,
    z_re: f64,
    z_im: f64,
    ema_weight: f64,
    estimated_cents: f64,
    confidence: f64,
    closed_gate_hops: usize,
}

impl Default for TuningTracker {
    fn default() -> Self {
        Self::new(TuningConfig::default())
    }
}

impl TuningTracker {
    /// Creates a new [`TuningTracker`] with the given configuration.
    #[must_use]
    pub fn new(config: TuningConfig) -> Self {
        let mut max_bin = 0_usize;
        for b in 0..NUM_CQT_BINS {
            if CqtEngine::bin_frequency_hz(b) < config.max_freq_hz {
                max_bin = b;
            } else {
                break;
            }
        }
        let max_bin = max_bin.clamp(2, NUM_CQT_BINS - 2);
        let ema_alpha = if config.ema_half_life_sec > 0.0 {
            1.0 - 2.0_f64.powf(-config.hop_duration_sec / config.ema_half_life_sec)
        } else {
            1.0
        };
        Self {
            config,
            max_bin,
            ema_alpha,
            prev_log_cqt: None,
            z_re: 0.0,
            z_im: 0.0,
            ema_weight: 0.0,
            estimated_cents: 0.0,
            confidence: 0.0,
            closed_gate_hops: 0,
        }
    }

    /// Returns the tracker's configuration.
    #[must_use]
    pub const fn config(&self) -> TuningConfig {
        self.config
    }

    /// Highest CQT bin index included in the `< 1.2 kHz` tuning band.
    #[must_use]
    pub const fn max_bin(&self) -> usize {
        self.max_bin
    }

    /// Current committed tuning estimate in cents (`[-50.0, +50.0]`).
    #[must_use]
    pub fn current_cents(&self) -> f32 {
        self.estimated_cents as f32
    }

    /// Current circular resultant confidence `|z|` in `[0.0, 1.0]`.
    #[must_use]
    pub fn current_confidence(&self) -> f32 {
        self.confidence as f32
    }

    /// Resets EMA accumulators, previous frame memory, and committed tuning estimate.
    pub fn reset(&mut self) {
        self.prev_log_cqt = None;
        self.z_re = 0.0;
        self.z_im = 0.0;
        self.ema_weight = 0.0;
        self.estimated_cents = 0.0;
        self.confidence = 0.0;
        self.closed_gate_hops = 0;
    }

    /// Updates tuning estimation from one linear CQT magnitude frame (`144` bins).
    pub fn update(&mut self, linear_cqt: &[f32; NUM_CQT_BINS]) -> TuningEstimate {
        let log_cqt = linear_to_log1p(*linear_cqt);

        // Compute normalized half-wave rectified spectral flux below max_freq_hz (< 1.2 kHz).
        let energy_sum: f64 = log_cqt[..=self.max_bin].iter().map(|&v| f64::from(v)).sum();
        let flux = match &self.prev_log_cqt {
            Some(prev) => {
                let pos_diff: f64 = log_cqt[..=self.max_bin]
                    .iter()
                    .zip(prev[..=self.max_bin].iter())
                    .map(|(&cur, &p)| f64::from((cur - p).max(0.0)))
                    .sum();
                if energy_sum > 1e-6 {
                    pos_diff / energy_sum
                } else {
                    1.0
                }
            }
            None => 1.0,
        };
        self.prev_log_cqt = Some(log_cqt);

        // Detect parabolic peaks in log-CQT (< 1.2 kHz).
        let max_y = log_cqt[..=self.max_bin]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        if max_y < 1e-3 || flux > self.config.flux_threshold {
            return TuningEstimate {
                cents: self.estimated_cents as f32,
                confidence: self.confidence as f32,
                spectral_flux: flux as f32,
                updated: false,
            };
        }

        let peak_floor = 0.15 * max_y;
        let mut sum_re = 0.0_f64;
        let mut sum_im = 0.0_f64;
        let mut sum_w = 0.0_f64;

        for k in 1..self.max_bin {
            let y_prev = f64::from(log_cqt[k - 1]);
            let y_curr = f64::from(log_cqt[k]);
            let y_next = f64::from(log_cqt[k + 1]);
            if y_curr > y_prev && y_curr >= y_next && y_curr >= f64::from(peak_floor) {
                // Exact parabolic peak interpolation on natural log-magnitude `ln(|X|)`
                // (eliminates the small-amplitude `log1p` curvature bias around ±25..±40 cents).
                let l_prev = f64::from(linear_cqt[k - 1]).max(1e-12).ln();
                let l_curr = f64::from(linear_cqt[k]).max(1e-12).ln();
                let l_next = f64::from(linear_cqt[k + 1]).max(1e-12).ln();
                let denom = l_prev - 2.0 * l_curr + l_next;
                let delta = if denom.abs() > 1e-12 {
                    (0.5 * (l_prev - l_next) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                // Continuous bin position modulo 2 bins (= 1 semitone = 100 cents).
                // Standard 12-TET semitones lie on even bins (0, 2, 4, ...), so r in [0, 2) maps
                // linearly to circular angle theta = pi * r in [0, 2*pi).
                let p = k as f64 + delta;
                let r = p.rem_euclid(2.0);
                let theta = PI * r;
                let w = y_curr * y_curr;
                sum_re += w * theta.cos();
                sum_im += w * theta.sin();
                sum_w += w;
            }
        }

        if sum_w <= 1e-12 {
            return TuningEstimate {
                cents: self.estimated_cents as f32,
                confidence: self.confidence as f32,
                spectral_flux: flux as f32,
                updated: false,
            };
        }

        let zf_re = sum_re / sum_w;
        let zf_im = sum_im / sum_w;

        // Bias-corrected EMA with exact half-life T_half = 2.0 s.
        let one_minus = 1.0 - self.ema_alpha;
        self.z_re = one_minus * self.z_re + self.ema_alpha * zf_re;
        self.z_im = one_minus * self.z_im + self.ema_alpha * zf_im;
        self.ema_weight = one_minus * self.ema_weight + self.ema_alpha;

        let zh_re = self.z_re / self.ema_weight;
        let zh_im = self.z_im / self.ema_weight;
        let conf = zh_re.hypot(zh_im);
        self.confidence = conf;

        let updated = if conf > self.config.confidence_threshold {
            let angle = zh_im.atan2(zh_re); // [-pi, pi]
            self.estimated_cents = angle * (CENTS_PER_BIN / PI);
            true
        } else {
            false
        };

        TuningEstimate {
            cents: self.estimated_cents as f32,
            confidence: conf as f32,
            spectral_flux: flux as f32,
            updated,
        }
    }

    /// Updates tuning estimation and returns `(tuned_log1p_cqt, TuningEstimate)`.
    ///
    /// Sub-bin compensation via 6-tap Lanczos-3 is applied directly on the **linear** CQT
    /// magnitudes (with non-negative clamping) *before* applying `log1p`.
    pub fn process_frame(
        &mut self,
        linear_cqt: &[f32; NUM_CQT_BINS],
    ) -> ([f32; NUM_CQT_BINS], TuningEstimate) {
        let est = self.update(linear_cqt);
        let comp_linear = compensate_linear_lanczos3(linear_cqt, est.cents);
        (linear_to_log1p(comp_linear), est)
    }

    /// Live-Mic gate-aware tuning update (`RFC-0009`) operating strictly on `1.0x` pre-AGC linear
    /// CQT magnitudes. Leaves [`Self::update`] untouched for 100% Golden Vector bit parity.
    ///
    /// - When `gate_open == true`, resets silence counter and updates normally.
    /// - When `gate_open == false`, freezes circular phase accumulators so noise/hum never corrupts
    ///   estimated cents, and decays smoothly toward `0.0` cents after `4.5–6.0 s` continuous silence.
    pub fn update_live(
        &mut self,
        linear_cqt_1x: &[f32; NUM_CQT_BINS],
        gate_open: bool,
    ) -> TuningEstimate {
        if gate_open {
            self.closed_gate_hops = 0;
            return self.update(linear_cqt_1x);
        }

        self.closed_gate_hops = self.closed_gate_hops.saturating_add(1);
        // Freeze phase accumulators during short rests; decay toward 0.0¢ after ~4.5 s silence.
        if self.closed_gate_hops >= 96 {
            self.estimated_cents *= 0.85;
            if self.estimated_cents.abs() < 0.15 {
                self.estimated_cents = 0.0;
            }
            self.z_re *= 0.85;
            self.z_im *= 0.85;
            self.ema_weight *= 0.85;
            self.confidence *= 0.85;
            if self.confidence < 0.02 {
                self.confidence = 0.0;
                self.z_re = 0.0;
                self.z_im = 0.0;
                self.ema_weight = 0.0;
            }
        }

        TuningEstimate {
            cents: self.estimated_cents as f32,
            confidence: self.confidence as f32,
            spectral_flux: 0.0,
            updated: false,
        }
    }

    /// Live-Mic tuning + optional Lanczos-3 compensation returning **linear** magnitudes (`1.0x`),
    /// allowing callers to isolate Pre-AGC scaling exclusively to the neural-network branch.
    pub fn process_frame_live_linear(
        &mut self,
        linear_cqt_1x: &[f32; NUM_CQT_BINS],
        compensate: bool,
        gate_open: bool,
    ) -> ([f32; NUM_CQT_BINS], TuningEstimate) {
        let est = self.update_live(linear_cqt_1x, gate_open);
        let out_lin = if compensate {
            compensate_linear_lanczos3(linear_cqt_1x, est.cents)
        } else {
            *linear_cqt_1x
        };
        (out_lin, est)
    }
}

/// Evaluates the Lanczos-3 windowed-sinc kernel `L_3(d)` (support `|d| < 3.0`).
#[inline]
#[must_use]
pub fn lanczos3_kernel(d: f64) -> f64 {
    let ad = d.abs();
    if ad < 1e-12 {
        1.0
    } else if ad >= 3.0 {
        0.0
    } else {
        let pi_d = PI * d;
        let pi_d_3 = pi_d / 3.0;
        (pi_d.sin() / pi_d) * (pi_d_3.sin() / pi_d_3)
    }
}

/// Shifts linear CQT magnitudes by `-tuning_cents` using 6-tap Lanczos-3 windowed-sinc
/// interpolation with non-negative clamping (`>= 0.0`).
///
/// Positive `tuning_cents` indicates sharp input (`f_actual > f_nominal`), so canonical bin `k`
/// samples the raw linear spectrum at `x = k + tuning_cents / 50.0`.
#[must_use]
pub fn compensate_linear_lanczos3(
    linear_cqt: &[f32; NUM_CQT_BINS],
    tuning_cents: f32,
) -> [f32; NUM_CQT_BINS] {
    let delta_bins = f64::from(tuning_cents) / CENTS_PER_BIN;
    if delta_bins.abs() < 1e-9 {
        return *linear_cqt;
    }

    let mut out = [0.0_f32; NUM_CQT_BINS];
    for (k, slot) in out.iter_mut().enumerate() {
        let x = k as f64 + delta_bins;
        let base = x.floor() as isize;
        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;
        // 6-tap window: base - 2 ..= base + 3
        for tap in -2_isize..=3_isize {
            let j = base + tap;
            let w = lanczos3_kernel(x - j as f64);
            w_sum += w;
            if j >= 0 && (j as usize) < NUM_CQT_BINS {
                acc += w * f64::from(linear_cqt[j as usize]);
            }
        }
        let val = if w_sum.abs() > 1e-12 {
            acc / w_sum
        } else {
            acc
        };
        // Non-negative clamp prevents negative Lanczos sidelobe ringing before log1p.
        *slot = val.max(0.0) as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cqt::{CausalWindow, CqtConfig, CqtEngine};

    /// Synthesizes a polyphonic A-major guitar chord (`A2, E3, A3, C#4, E4`) with rich harmonics
    /// shifted by `detune_cents`.
    fn synth_detuned_chord(detune_cents: f64, duration_sec: f64) -> Vec<f32> {
        let midi_notes = [45.0_f64, 52.0, 57.0, 61.0, 64.0]; // A2, E3, A3, C#4, E4
        let n = (duration_sec * f64::from(TARGET_SAMPLE_RATE)) as usize;
        let factor = 2.0_f64.powf(detune_cents / 1200.0);
        let mut out = vec![0.0_f32; n];
        for (i, slot) in out.iter_mut().enumerate() {
            let t = i as f64 / f64::from(TARGET_SAMPLE_RATE);
            let mut sum = 0.0_f64;
            for &midi in &midi_notes {
                let f0 = 440.0 * 2.0_f64.powf((midi - 69.0) / 12.0) * factor;
                // Fundamental + 2nd & 3rd harmonics
                sum += 1.0 * (2.0 * PI * f0 * t).sin()
                    + 0.45 * (2.0 * PI * 2.0 * f0 * t).sin()
                    + 0.20 * (2.0 * PI * 3.0 * f0 * t).sin();
            }
            *slot = (sum / (midi_notes.len() as f64 * 1.65)) as f32;
        }
        out
    }

    #[test]
    fn tuning_estimation_accuracy_and_lanczos3_l2_reduction() {
        let mut engine = CqtEngine::new(CqtConfig {
            window: CausalWindow::asym_dual_hann_default(),
            hop_size: HOP_SIZE,
        })
        .expect("cqt engine");

        // Reference in-tune chord spectrum (steady state)
        let ref_audio = synth_detuned_chord(0.0, 2.5);
        let ref_frames = engine.compute_batch_linear(&ref_audio);
        let ref_spec = linear_to_log1p(*ref_frames.last().expect("ref frame"));

        // Mandatory test cases: -25 cent, +37 cent, and Eb Standard -100 cent wrap-around (-> 0 cent)
        let cases = [
            ("detuned -25c", -25.0_f64, -25.0_f64, true),
            ("detuned +37c", 37.0_f64, 37.0_f64, true),
            ("Eb Standard -100c wrap-around", -100.0_f64, 0.0_f64, false),
        ];

        for (label, detune_cents, expected_est_cents, check_l2_improvement) in cases {
            let sig = synth_detuned_chord(detune_cents, 2.5);
            let linear_frames = engine.compute_batch_linear(&sig);
            let mut tracker = TuningTracker::default();
            let mut last_est = None;
            let mut last_comp_log = [0.0_f32; NUM_CQT_BINS];
            for frame in &linear_frames {
                let (comp_log, est) = tracker.process_frame(frame);
                last_comp_log = comp_log;
                last_est = Some(est);
            }
            let est = last_est.expect("estimate");
            let err_cents = (f64::from(est.cents) - expected_est_cents).abs();
            assert!(
                err_cents < 2.0,
                "{label}: expected {expected_est_cents:.2}c, got {:.2}c (err={err_cents:.2}c, conf={:.3})",
                est.cents,
                est.confidence
            );
            assert!(
                est.confidence > 0.55,
                "{label}: expected |z| > 0.55, got {:.3}",
                est.confidence
            );

            if check_l2_improvement {
                let raw_log = linear_to_log1p(*linear_frames.last().expect("raw frame"));
                let l2_raw: f32 = raw_log
                    .iter()
                    .zip(ref_spec.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f32>()
                    .sqrt();
                let l2_comp: f32 = last_comp_log
                    .iter()
                    .zip(ref_spec.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f32>()
                    .sqrt();
                assert!(
                    l2_comp < 0.5 * l2_raw,
                    "{label}: Lanczos-3 did not significantly cut L2 error (raw={l2_raw:.4}, comp={l2_comp:.4})"
                );
                // Ensure non-negative clamping holds strictly
                assert!(last_comp_log.iter().all(|&v| v >= 0.0 && v.is_finite()));
            }
        }
    }

    #[test]
    fn lanczos3_identity_at_zero_cents_and_non_negative_clamp() {
        let mut mag = [0.0_f32; NUM_CQT_BINS];
        mag[40] = 10.0;
        let same = compensate_linear_lanczos3(&mag, 0.0);
        assert_eq!(same, mag);

        // Sharp impulse at bin 40 shifted by +25 cents would produce negative sidelobes without clamp
        let shifted = compensate_linear_lanczos3(&mag, 25.0);
        assert!(shifted.iter().all(|&v| v >= 0.0 && v.is_finite()));
    }

    #[test]
    fn live_tuning_freezes_on_closed_gate_and_decays_after_silence() {
        let mut engine = CqtEngine::new(CqtConfig {
            window: CausalWindow::hybrid_asym_vqt_default(),
            hop_size: HOP_SIZE,
        })
        .unwrap();
        let sig_flat = synth_detuned_chord(-25.0, 4.0);
        let frames = engine.compute_batch_linear(&sig_flat);

        let mut tracker = TuningTracker::default();
        for fr in &frames {
            let _ = tracker.update_live(fr, true);
        }
        let est_before_silence = tracker.current_cents();
        assert!(
            (est_before_silence - (-25.0)).abs() < 3.0,
            "Expected ~-25c before silence, got {est_before_silence:.2}c"
        );

        // Short pause (~1.0 s = 22 hops) with closed gate + random noise spectrum: MUST freeze!
        let noise_frame = [0.05_f32; NUM_CQT_BINS];
        for _ in 0..22 {
            let est = tracker.update_live(&noise_frame, false);
            assert!(
                (est.cents - est_before_silence).abs() < 1e-4,
                "Tuning must freeze during short closed-gate gaps"
            );
        }

        // Extended closed-gate silence (~6.0 s total = +110 more hops): MUST decay smoothly toward 0.0c
        let mut final_cents = tracker.current_cents();
        for _ in 0..110 {
            final_cents = tracker.update_live(&noise_frame, false).cents;
        }
        assert!(
            final_cents.abs() < 0.25,
            "Expected tuning decay to ~0.0c after 4.5-6.0s silence, got {final_cents:.3}c"
        );
    }
}
