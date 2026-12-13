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

/// Computes Log-HPS harmonicity (`Δ = {0, 24, 38, 48}`) and Spectral Flatness directly on a
/// `144`-bin `raw_log_cqt` (`ln(1 + |X|)`) frame with zero extra FFT.
#[must_use]
pub fn compute_log_hps_and_flatness(raw_log_cqt: &[f32; NUM_CQT_BINS]) -> HarmonicityMetrics {
    let mut lin = [0.0_f64; NUM_CQT_BINS];
    let mut peak_lin = 0.0_f64;

    for (k, &v) in raw_log_cqt.iter().enumerate() {
        let m = if v > 0.0 && v.is_finite() {
            f64::from(v).exp_m1().max(0.0)
        } else {
            0.0
        };
        lin[k] = m;
        if k < ACTIVE_BAND_END_BIN && m > peak_lin {
            peak_lin = m;
        }
    }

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
        let octave_guard = if u2 < 0.20 { upper_avg3 * 1.35 } else { (upper_avg3 * 1.55).max(upper_best2 * 1.28) };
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
    /// Estimated room noise floor in dBFS (updated by 2s calibration).
    pub noise_floor_db: f32,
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
        let max_g = (self.config.max_boost_db + self.config.manual_boost_db.max(0.0)).clamp(0.0, 30.0);

        let mut offset = 0;
        while offset < unboosted_22k.len() {
            let end = (offset + Self::SUBBLOCK_LEN).min(unboosted_22k.len());
            let blk = &unboosted_22k[offset..end];
            let dt = blk.len() as f64 / sr;

            let mut sum_sq = 0.0_f64;
            for &s in blk {
                let v = f64::from(s);
                sum_sq += v * v;
            }
            let blk_sq = sum_sq / blk.len() as f64;

            if !self.env_initialized {
                self.env_sq = blk_sq;
                self.env_initialized = true;
            } else {
                // Unbiased 40 ms RMS power integration avoids broadband pink-noise crest upward bias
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
                // Noise-floor freeze: relax back to 0 dB during silence / ambient room noise!
                0.0
            };

            // Prevent sustain-tail pumping inside the 32-frame Conformer window:
            // - Fast wake-up from silence (`40 ms`) so the first quiet chord registers immediately,
            // - Fast downward ducking on louder attacks (`20 ms`),
            // - Slow upward gain riding (`650 ms`) during active chord decay tails so natural string
            //   decay dynamics and chord-change contrast are preserved!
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

/// Stateful Adaptive RMS + Log-HPS Harmonicity Gate with Hysteresis, Hangover & 2s Calibration.
#[derive(Debug, Clone)]
pub struct LiveNoiseGate {
    config: NoiseGateConfig,
    is_open: bool,
    hangover_remaining: usize,
    noise_floor_db: f32,
    calibrating: bool,
    cal_rms_samples: Vec<f32>,
    cal_harm_samples: Vec<f32>,
}

impl LiveNoiseGate {
    /// Constructs a new [`LiveNoiseGate`] with the given configuration.
    #[must_use]
    pub fn new(config: NoiseGateConfig) -> Self {
        Self {
            noise_floor_db: (config.open_db - 10.0).max(-90.0),
            config,
            is_open: false,
            hangover_remaining: 0,
            calibrating: false,
            cal_rms_samples: Vec::new(),
            cal_harm_samples: Vec::new(),
        }
    }

    /// Returns the active [`NoiseGateConfig`].
    #[must_use]
    pub const fn config(&self) -> NoiseGateConfig {
        self.config
    }

    /// Updates the gate configuration without losing the learned room noise floor.
    pub fn set_config(&mut self, config: NoiseGateConfig) {
        self.config = config;
        if !self.config.enabled {
            self.is_open = true;
        }
    }

    /// Resets dynamic gate state (hysteresis, hangover, calibration buffer).
    pub fn reset(&mut self) {
        self.is_open = false;
        self.hangover_remaining = 0;
        self.calibrating = false;
        self.cal_rms_samples.clear();
        self.cal_harm_samples.clear();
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
        self.config.open_db = adapted_open_db;
        self.config.min_harmonicity = adapted_min_harmonicity;
        self.is_open = false;
        self.hangover_remaining = 0;

        RoomCalibrationResult {
            noise_floor_db,
            ambient_harmonicity_p90: ambient_harm_ref,
            adapted_open_db,
            adapted_min_harmonicity,
            frames_measured: n,
            contamination_detected,
        }
    }

    /// Evaluates one CQT frame + unboosted post-HPF RMS level through the adaptive gate state machine.
    pub fn process_frame(
        &mut self,
        rms_db: f32,
        raw_log_cqt: &[f32; NUM_CQT_BINS],
    ) -> NoiseGateDecision {
        self.process_frame_with_agc(rms_db, raw_log_cqt, 0.0)
    }

    /// Branch-isolated evaluation (`RFC-0008` Guardrail #1): uses unboosted `raw_rms_db` and unscales
    /// `cqt_peak_linear` by `agc_gain_db` so Pre-AGC can never pump ambient noise to open the gate.
    pub fn process_frame_with_agc(
        &mut self,
        raw_rms_db: f32,
        raw_log_cqt: &[f32; NUM_CQT_BINS],
        agc_gain_db: f32,
    ) -> NoiseGateDecision {
        let hm = compute_log_hps_and_flatness(raw_log_cqt);
        let agc_lin = 10.0_f32.powf(agc_gain_db.max(0.0) / 20.0);
        let unboosted_peak_lin = hm.cqt_peak_linear / agc_lin.max(1.0);

        if self.calibrating {
            self.cal_rms_samples.push(raw_rms_db);
            self.cal_harm_samples.push(hm.harmonicity_score);
        }

        if !self.config.enabled {
            self.is_open = true;
            return NoiseGateDecision {
                gate_open: true,
                rms_db: raw_rms_db,
                harmonicity_score: hm.harmonicity_score,
                spectral_flatness: hm.spectral_flatness,
                open_db: self.config.open_db,
                noise_floor_db: self.noise_floor_db,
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
            unboosted_peak_lin >= MIN_INBAND_CQT_PEAK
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

        NoiseGateDecision {
            gate_open: self.is_open,
            rms_db: raw_rms_db,
            harmonicity_score: hm.harmonicity_score,
            spectral_flatness: hm.spectral_flatness,
            open_db: self.config.open_db,
            noise_floor_db: self.noise_floor_db,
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
        let mut ambient: Vec<f32> = (0..(sr as usize))
            .map(|_| lcg_next(&mut rng))
            .collect();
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
            .filter(|fr| gate.process_frame_with_agc(-38.0, fr, mean_gain_db).gate_open)
            .count();
        assert!(
            open_cnt as f32 / gtr_frames.len() as f32 >= 0.90,
            "Quiet -38 dBFS 4kHz-LPF guitar must stay >=90% open, got {}/{}",
            open_cnt,
            gtr_frames.len()
        );
    }
}
