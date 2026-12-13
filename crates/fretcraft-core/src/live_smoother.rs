//! Live Mic Smooth Chord Tracking Stack (`RFC-0007`).
//!
//! Eliminates stray chords and rapid UI flickering during staggered strums, finger lifts, and
//! close chord confusions (`C <-> Am7`, `G <-> Em7`) exclusively in Live Mic probability/state
//! space without altering ONNX weights, `shared/LOCKS.json`, Golden Vectors, or offline P1/P2/P3.
//!
//! Four coordinated layers:
//! 1. Harmonicity & RMS-Weighted Probability Buffer (EMA) with boundary-coupled adaptive forgetting
//! 2. Boundary-coupled sticky `stay_bias` parameter fed into [`LiveDecoder::step_live_gated`]
//! 3. Strum-Attack Transient Hold driven by active-band VQT positive spectral flux & RMS jump
//! 4. Display Hysteresis (`switch_margin`) & `K`-frame confirmation state machine

use serde::{Deserialize, Serialize};

use crate::viterbi::{
    ChordLabel, FrameEmission, LiveDecoder, LiveFrameDecision, LiveGatingOptions,
};
use crate::{NO_CHORD_STATE, NUM_CHORD_STATES, NUM_QUALITIES, NUM_ROOTS};

const ACTIVE_BAND_BINS: usize = 108;

/// Stability profiles selectable in the Live Mic UI (`RFC-0007`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiveStabilityPreset {
    Responsive,
    Balanced,
    UltraStable,
}

impl LiveStabilityPreset {
    /// Parses preset identifiers case-insensitively (`"responsive"`, `"balanced"`, `"ultra_stable"`).
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "responsive" | "responsif" => Self::Responsive,
            "ultra_stable" | "ultra" | "super_stabil" => Self::UltraStable,
            _ => Self::Balanced,
        }
    }

    /// Canonical lowercase identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Responsive => "responsive",
            Self::Balanced => "balanced",
            Self::UltraStable => "ultra_stable",
        }
    }
}

/// Configuration parameters for [`LiveChordSmoother`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LiveSmootherConfig {
    /// Minimum EMA update weight on weak/unharmonic frames.
    pub ema_alpha_min: f32,
    /// Maximum EMA update weight on crisp, harmonic sustain frames.
    pub ema_alpha_max: f32,
    /// Boundary probability above which EMA adaptive forgetting lifts alpha.
    pub boundary_reset_threshold: f32,
    /// Sticky self-transition bonus in nats forwarded to `LiveDecoder::step_live_gated`.
    pub stay_bias: f64,
    /// Boundary probability knee above which `stay_bias` relaxes cleanly.
    pub boundary_release_threshold: f32,
    /// Number of hops (`~46.44 ms` each) to hold display changes during a strum attack onset.
    pub transient_hold_hops: usize,
    /// Positive RMS jump threshold (dB in 1 hop) to detect a strum attack onset.
    pub strum_rms_jump_db: f32,
    /// Normalized positive VQT spectral flux threshold to detect a strum attack onset.
    pub strum_flux_threshold: f32,
    /// Minimum cooldown hops between consecutive transient hold triggers.
    pub strum_cooldown_hops: usize,
    /// Consecutive frames required to confirm switching active chord `A -> B`.
    pub confirm_k: usize,
    /// Minimum smoothed posterior probability required to confirm a chord switch.
    pub min_confirm_conf: f32,
    /// Hysteresis probability margin `p(B) - p(A)` required to replace chord `A != N`.
    pub switch_margin: f32,
    /// Master enable switch (`false` = passthrough baseline for A/B benchmarking).
    pub enabled: bool,
}

impl Default for LiveSmootherConfig {
    fn default() -> Self {
        Self::from_preset(LiveStabilityPreset::Balanced)
    }
}

impl LiveSmootherConfig {
    /// Returns the calibrated preset parameters for `Responsive`, `Balanced`, or `UltraStable`.
    #[must_use]
    pub const fn from_preset(preset: LiveStabilityPreset) -> Self {
        match preset {
            LiveStabilityPreset::Responsive => Self {
                ema_alpha_min: 0.45,
                ema_alpha_max: 0.85,
                boundary_reset_threshold: 0.35,
                stay_bias: 0.40,
                boundary_release_threshold: 0.28,
                transient_hold_hops: 0,
                strum_rms_jump_db: 5.0,
                strum_flux_threshold: 0.95,
                strum_cooldown_hops: 3,
                confirm_k: 1,
                min_confirm_conf: 0.30,
                switch_margin: 0.05,
                enabled: true,
            },
            LiveStabilityPreset::Balanced => Self {
                ema_alpha_min: 0.28,
                ema_alpha_max: 0.72,
                boundary_reset_threshold: 0.40,
                stay_bias: 0.85,
                boundary_release_threshold: 0.35,
                transient_hold_hops: 1,
                strum_rms_jump_db: 4.5,
                strum_flux_threshold: 0.80,
                strum_cooldown_hops: 3,
                confirm_k: 2,
                min_confirm_conf: 0.36,
                switch_margin: 0.09,
                enabled: true,
            },
            LiveStabilityPreset::UltraStable => Self {
                ema_alpha_min: 0.18,
                ema_alpha_max: 0.52,
                boundary_reset_threshold: 0.50,
                stay_bias: 1.65,
                boundary_release_threshold: 0.45,
                transient_hold_hops: 2,
                strum_rms_jump_db: 4.0,
                strum_flux_threshold: 0.70,
                strum_cooldown_hops: 3,
                confirm_k: 4,
                min_confirm_conf: 0.44,
                switch_margin: 0.15,
                enabled: true,
            },
        }
    }
}

/// Output from [`LiveChordSmoother::pre_decode`] consumed by [`LiveDecoder::step_live_gated`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreDecodeOutput {
    /// Temporally smoothed 133-state log-probabilities (or raw passthrough when disabled).
    pub smoothed_chord_log_probs: Vec<f32>,
    /// True during a strum-attack hold window (`Lapis 3`).
    pub transient_hold_active: bool,
    /// Effective boundary-coupled stay bonus forwarded to `LiveDecoder::step_live_gated`.
    pub stay_bias: f64,
    /// Boundary release threshold forwarded to `LiveDecoder::step_live_gated`.
    pub boundary_release_threshold: f32,
    /// Normalized positive spectral flux computed on active CQT bins `0..108`.
    pub spectral_flux: f32,
    /// Effective EMA adaptation coefficient `alpha_t` used on this frame.
    pub ema_alpha: f32,
}

/// Stabilized display chord produced by [`LiveChordSmoother::post_decode`] (`Lapis 4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostDecodeDecision {
    /// Final stabilized chord state index (`0..133`).
    pub state: usize,
    /// Conditioned bass class (`0..11` or `None`).
    pub bass: Option<u8>,
    /// Human-readable chord symbol (`C`, `Am7`, `N`, ...).
    pub symbol: String,
    /// Frame index associated with this decision.
    pub frame_index: usize,
    /// Current consecutive confirmation count toward an incoming candidate switch.
    pub confirm_streak: usize,
    /// Probability margin `p(candidate) - p(displayed)` from the EMA buffer.
    pub smoothed_margin: f32,
    /// Whether transient strum hold blocked/delayed switching on this hop.
    pub transient_hold_active: bool,
    /// Cumulative number of candidate flickers/blips suppressed by Lapis 3 & Lapis 4.
    pub suppressed_flicker_count: usize,
    /// Cumulative number of short-lived (`<= 5` hops) non-`N` chord exits emitted to UI.
    pub spurious_flip_count: usize,
}

/// Stateful 4-layer Live Mic chord stabilization engine (`RFC-0007`).
#[derive(Debug, Clone)]
pub struct LiveChordSmoother {
    config: LiveSmootherConfig,
    ema_probs: [f64; NUM_CHORD_STATES],
    ema_initialized: bool,
    prev_lin_cqt: [f32; ACTIVE_BAND_BINS],
    has_prev_cqt: bool,
    prev_rms_db: f32,
    transient_hold_remaining: usize,
    strum_cooldown_remaining: usize,
    displayed_state: usize,
    displayed_bass: Option<u8>,
    candidate_state: Option<usize>,
    candidate_root: Option<u8>,
    confirm_streak: usize,
    candidate_bass: Option<u8>,
    bass_confirm_streak: usize,
    suppressed_flicker_count: usize,
    current_display_run_len: usize,
    spurious_flip_count: usize,
}

impl Default for LiveChordSmoother {
    fn default() -> Self {
        Self::new(LiveSmootherConfig::default())
    }
}

impl LiveChordSmoother {
    /// Creates a new [`LiveChordSmoother`] with the provided [`LiveSmootherConfig`].
    #[must_use]
    pub fn new(config: LiveSmootherConfig) -> Self {
        let mut ema_probs = [1.0 / NUM_CHORD_STATES as f64; NUM_CHORD_STATES];
        ema_probs[NO_CHORD_STATE] = 0.5;
        let other = 0.5 / (NUM_CHORD_STATES - 1) as f64;
        for slot in &mut ema_probs[..NO_CHORD_STATE] {
            *slot = other;
        }
        Self {
            config,
            ema_probs,
            ema_initialized: false,
            prev_lin_cqt: [0.0; ACTIVE_BAND_BINS],
            has_prev_cqt: false,
            prev_rms_db: -120.0,
            transient_hold_remaining: 0,
            strum_cooldown_remaining: 0,
            displayed_state: NO_CHORD_STATE,
            displayed_bass: None,
            candidate_state: None,
            candidate_root: None,
            confirm_streak: 0,
            candidate_bass: None,
            bass_confirm_streak: 0,
            suppressed_flicker_count: 0,
            current_display_run_len: 0,
            spurious_flip_count: 0,
        }
    }

    /// Returns the active [`LiveSmootherConfig`].
    #[must_use]
    pub const fn config(&self) -> LiveSmootherConfig {
        self.config
    }

    /// Updates smoother parameters smoothly without wiping active chord state.
    pub fn set_config(&mut self, config: LiveSmootherConfig) {
        self.config = config;
        if !config.enabled {
            self.transient_hold_remaining = 0;
            self.strum_cooldown_remaining = 0;
            self.candidate_state = None;
            self.candidate_root = None;
            self.confirm_streak = 0;
        }
    }

    /// Resets all EMA, onset detection, hysteresis, and telemetry counters.
    pub fn reset(&mut self) {
        let cfg = self.config;
        *self = Self::new(cfg);
    }

    /// Keeps spectral-flux, RMS envelope, and transient cooldown state continuous when an
    /// intermediate hop skips ONNX inference during Mobile 4x backlog coalescing (`RFC-0008` Guardrail #2).
    pub fn observe_skipped_frame(&mut self, raw_log_cqt: &[f32], rms_db: f32, gate_open: bool) {
        let n_cqt = raw_log_cqt.len().min(ACTIVE_BAND_BINS);
        let mut cur_lin = [0.0_f32; ACTIVE_BAND_BINS];
        for (k, &v) in raw_log_cqt.iter().take(n_cqt).enumerate() {
            cur_lin[k] = v.max(0.0).exp_m1();
        }
        self.prev_lin_cqt = cur_lin;
        self.prev_rms_db = rms_db;
        self.has_prev_cqt = true;
        if self.strum_cooldown_remaining > 0 {
            self.strum_cooldown_remaining -= 1;
        }
        if !gate_open {
            self.transient_hold_remaining = 0;
        } else if self.transient_hold_remaining > 0 {
            self.transient_hold_remaining -= 1;
        }
    }

    /// Executes Lapis 1 (Weighted Probability EMA) & Lapis 3 (Strum-Attack Transient Hold).
    #[allow(clippy::too_many_arguments)]
    pub fn pre_decode(
        &mut self,
        raw_chord_log_probs: &[f32],
        boundary_prob: f32,
        raw_log_cqt: &[f32],
        rms_db: f32,
        harmonicity_score: f32,
        spectral_flatness: f32,
        gate_open: bool,
        open_db: f32,
    ) -> PreDecodeOutput {
        debug_assert!(raw_chord_log_probs.len() == NUM_CHORD_STATES);

        // Compute normalized raw probability simplex over 133 chord states.
        let mut p_raw = [0.0_f64; NUM_CHORD_STATES];
        let mut max_lp = f64::NEG_INFINITY;
        for &lp in raw_chord_log_probs.iter().take(NUM_CHORD_STATES) {
            max_lp = max_lp.max(f64::from(lp));
        }
        let mut sum_p = 0.0_f64;
        for (i, &lp) in raw_chord_log_probs
            .iter()
            .take(NUM_CHORD_STATES)
            .enumerate()
        {
            let p = (f64::from(lp) - max_lp).exp();
            p_raw[i] = p;
            sum_p += p;
        }
        let inv_sum = 1.0 / sum_p.max(1e-12);
        for p in &mut p_raw {
            *p *= inv_sum;
        }

        // Lapis 3: Active-band positive spectral flux + RMS jump detection.
        let n_cqt = raw_log_cqt.len().min(ACTIVE_BAND_BINS);
        let mut cur_lin = [0.0_f32; ACTIVE_BAND_BINS];
        for (k, &v) in raw_log_cqt.iter().take(n_cqt).enumerate() {
            cur_lin[k] = v.max(0.0).exp_m1();
        }
        let spectral_flux = if self.has_prev_cqt && n_cqt > 0 {
            let mut pos_diff = 0.0_f32;
            let mut prev_energy = 0.0_f32;
            for (&cur_v, &prev_v) in cur_lin.iter().zip(self.prev_lin_cqt.iter()).take(n_cqt) {
                let d = cur_v - prev_v;
                if d > 0.0 {
                    pos_diff += d;
                }
                prev_energy += prev_v;
            }
            pos_diff / (prev_energy + 0.05)
        } else {
            0.0
        };
        let delta_rms = if self.has_prev_cqt {
            rms_db - self.prev_rms_db
        } else {
            0.0
        };
        self.prev_lin_cqt = cur_lin;
        self.prev_rms_db = rms_db;
        self.has_prev_cqt = true;

        if self.strum_cooldown_remaining > 0 {
            self.strum_cooldown_remaining -= 1;
        }

        let transient_hold_active = if !self.config.enabled || !gate_open {
            self.transient_hold_remaining = 0;
            false
        } else {
            if self.config.transient_hold_hops > 0
                && self.strum_cooldown_remaining == 0
                && (delta_rms >= self.config.strum_rms_jump_db
                    || spectral_flux >= self.config.strum_flux_threshold)
            {
                self.transient_hold_remaining = self.config.transient_hold_hops;
                self.strum_cooldown_remaining = self.config.strum_cooldown_hops.max(1);
            }
            if self.transient_hold_remaining > 0 {
                self.transient_hold_remaining -= 1;
                true
            } else {
                false
            }
        };

        if !self.config.enabled {
            self.ema_probs = p_raw;
            self.ema_initialized = true;
            return PreDecodeOutput {
                smoothed_chord_log_probs: raw_chord_log_probs[..NUM_CHORD_STATES].to_vec(),
                transient_hold_active: false,
                stay_bias: 0.0,
                boundary_release_threshold: self.config.boundary_release_threshold,
                spectral_flux,
                ema_alpha: 1.0,
            };
        }

        // Lapis 1: Harmonicity & RMS-weighted adaptive EMA with boundary forgetting.
        let alpha_t = if !self.ema_initialized {
            self.ema_initialized = true;
            self.ema_probs = p_raw;
            1.0
        } else {
            let h_norm = f64::from(((harmonicity_score - 0.8) / 1.6).clamp(0.0, 1.0));
            let rms_norm = f64::from(((rms_db - (open_db - 4.0)) / 18.0).clamp(0.0, 1.0));
            let sfm_penalty = 1.0 - f64::from(((spectral_flatness - 0.45) / 0.40).clamp(0.0, 1.0));
            let q_t = (0.50 * h_norm + 0.30 * rms_norm + 0.20 * sfm_penalty).clamp(0.0, 1.0);

            let a_min = f64::from(self.config.ema_alpha_min.clamp(0.05, 0.99));
            let a_max = f64::from(self.config.ema_alpha_max.clamp(a_min as f32, 0.99));
            let mut alpha = a_min + (a_max - a_min) * q_t;

            if !gate_open {
                alpha = 0.85;
            } else if transient_hold_active {
                alpha = (alpha * 0.35).max(0.08);
            } else {
                let bnd = f64::from(boundary_prob.clamp(0.0, 1.0));
                let bnd_thr = f64::from(self.config.boundary_reset_threshold.clamp(0.10, 0.95));
                if bnd >= bnd_thr {
                    let forget = ((bnd - bnd_thr) / (1.0 - bnd_thr)).clamp(0.0, 1.0);
                    alpha += (0.90 - alpha) * forget * 0.75;
                }
            }

            let one_minus = 1.0 - alpha;
            let mut norm = 0.0_f64;
            for (slot, &p_r) in self.ema_probs.iter_mut().zip(p_raw.iter()) {
                let updated = one_minus * *slot + alpha * p_r;
                *slot = updated;
                norm += updated;
            }
            let inv_norm = 1.0 / norm.max(1e-12);
            for slot in &mut self.ema_probs {
                *slot *= inv_norm;
            }
            alpha as f32
        };

        let smoothed_chord_log_probs: Vec<f32> = self
            .ema_probs
            .iter()
            .map(|&p| p.max(1e-12).ln() as f32)
            .collect();

        // `RFC-0008`: Relax sticky `stay_bias` proportionally when the active EMA Root family
        // diverges clearly from the currently displayed Root (helps soft strums at 90–130 BPM
        // where `boundary_prob` only fires mildly).
        let mut effective_stay_bias = self.config.stay_bias;
        if self.displayed_state < NO_CHORD_STATE && gate_open && !transient_hold_active {
            let disp_r = self.displayed_state / NUM_QUALITIES;
            let (root_mass, _) = self.compute_root_family_masses();
            let disp_mass = root_mass[disp_r];
            let best_other_mass = root_mass
                .iter()
                .enumerate()
                .filter(|&(r, _)| r != disp_r)
                .map(|(_, &m)| m)
                .fold(0.0_f64, f64::max);
            if best_other_mass > disp_mass + 0.18 {
                effective_stay_bias *= 0.45;
            }
        }

        PreDecodeOutput {
            smoothed_chord_log_probs,
            transient_hold_active,
            stay_bias: effective_stay_bias,
            boundary_release_threshold: self.config.boundary_release_threshold,
            spectral_flux,
            ema_alpha: alpha_t,
        }
    }

    #[inline]
    fn compute_root_family_masses(&self) -> ([f64; NUM_ROOTS], [usize; NUM_ROOTS]) {
        let mut root_mass = [0.0_f64; NUM_ROOTS];
        let mut best_state_per_root = [0_usize; NUM_ROOTS];
        for r in 0..NUM_ROOTS {
            let base = r * NUM_QUALITIES;
            let mut sum_m = 0.0_f64;
            let mut best_q_s = base;
            let mut best_q_p = -1.0_f64;
            for q in 0..NUM_QUALITIES {
                let s = base + q;
                let p = self.ema_probs[s];
                sum_m += p;
                if p > best_q_p {
                    best_q_p = p;
                    best_q_s = s;
                }
            }
            root_mass[r] = sum_m;
            best_state_per_root[r] = best_q_s;
        }
        (root_mass, best_state_per_root)
    }

    fn commit_display_switch(&mut self, next_state: usize, next_bass: Option<u8>, is_same_root_refinement: bool) {
        if !is_same_root_refinement
            && self.displayed_state != NO_CHORD_STATE
            && next_state != self.displayed_state
            && next_state != NO_CHORD_STATE
            && self.current_display_run_len <= 5
        {
            self.spurious_flip_count += 1;
        }
        self.displayed_state = next_state;
        self.displayed_bass = if next_state == NO_CHORD_STATE {
            None
        } else {
            next_bass
        };
        if !is_same_root_refinement {
            self.current_display_run_len = 1;
        } else {
            self.current_display_run_len += 1;
        }
        self.candidate_state = None;
        self.candidate_root = None;
        self.confirm_streak = 0;
        self.candidate_bass = None;
        self.bass_confirm_streak = 0;
    }

    /// Executes Lapis 4 (`RFC-0007` + `RFC-0008`): Hierarchical Root-Family Mass Hysteresis & `K`-frame confirmation.
    pub fn post_decode(
        &mut self,
        raw_state: usize,
        raw_bass: Option<u8>,
        frame_index: usize,
        gate_open: bool,
        transient_hold_active: bool,
    ) -> PostDecodeDecision {
        let mut clamped_raw = if raw_state < NUM_CHORD_STATES {
            raw_state
        } else {
            NO_CHORD_STATE
        };

        let (root_mass, best_state_per_root) = self.compute_root_family_masses();
        let min_conf_thr = self.config.min_confirm_conf.clamp(0.0, 0.95);
        let switch_margin_thr = self.config.switch_margin.clamp(0.0, 0.95);

        // `RFC-0008` Root-Family Rescue: If individual quality splitting caused flat 133-state Viterbi
        // to pick undivided `N` while `gate_open == true` and a single Root family holds majority mass
        // above `min_confirm_conf` and comfortably above `P(N)`, rescue the winning Root's best quality!
        if self.config.enabled && gate_open && !transient_hold_active && clamped_raw == NO_CHORD_STATE {
            let mut best_r = 0_usize;
            let mut best_m = 0.0_f64;
            for (r, &m) in root_mass.iter().enumerate() {
                if m > best_m {
                    best_m = m;
                    best_r = r;
                }
            }
            let p_n = self.ema_probs[NO_CHORD_STATE];
            if (best_m as f32) >= min_conf_thr && best_m > p_n + 0.06 {
                clamped_raw = best_state_per_root[best_r];
            }
        }

        let cand_prob = if clamped_raw < NO_CHORD_STATE {
            root_mass[clamped_raw / NUM_QUALITIES] as f32
        } else {
            self.ema_probs[NO_CHORD_STATE] as f32
        };
        let disp_prob = if self.displayed_state < NO_CHORD_STATE {
            root_mass[self.displayed_state / NUM_QUALITIES] as f32
        } else {
            self.ema_probs[NO_CHORD_STATE] as f32
        };
        let margin = cand_prob - disp_prob;

        if !self.config.enabled {
            if clamped_raw != self.displayed_state {
                self.commit_display_switch(clamped_raw, raw_bass, false);
            } else {
                self.current_display_run_len += 1;
                if clamped_raw != NO_CHORD_STATE {
                    self.displayed_bass = raw_bass;
                }
            }
            let sym = ChordLabel::from_state(self.displayed_state, self.displayed_bass).to_symbol();
            return PostDecodeDecision {
                state: self.displayed_state,
                bass: self.displayed_bass,
                symbol: sym,
                frame_index,
                confirm_streak: 0,
                smoothed_margin: margin,
                transient_hold_active: false,
                suppressed_flicker_count: self.suppressed_flicker_count,
                spurious_flip_count: self.spurious_flip_count,
            };
        }

        // 1. Fast release to `N` whenever upstream anti-noise gate is closed and decoder wants `N`.
        if !gate_open && clamped_raw == NO_CHORD_STATE {
            if self.displayed_state != NO_CHORD_STATE {
                self.commit_display_switch(NO_CHORD_STATE, None, false);
            } else {
                self.current_display_run_len += 1;
                self.candidate_state = None;
                self.candidate_root = None;
                self.confirm_streak = 0;
            }
        } else if transient_hold_active && gate_open {
            // 2. Strum-attack transient hold: shield active label while 6 strings sweep in.
            self.current_display_run_len += 1;
            if clamped_raw != self.displayed_state {
                self.suppressed_flicker_count += 1;
            }
            self.candidate_state = None;
            self.candidate_root = None;
            self.confirm_streak = 0;
        } else if clamped_raw == self.displayed_state {
            // 3. Same active chord confirmed — debounce bass-head changes with `confirm_k` frames
            // to prevent momentary `C/G` / `G/A` slash flickers during transitions.
            self.current_display_run_len += 1;
            if clamped_raw != NO_CHORD_STATE {
                if raw_bass == self.displayed_bass {
                    self.candidate_bass = None;
                    self.bass_confirm_streak = 0;
                } else {
                    if self.candidate_bass == raw_bass {
                        self.bass_confirm_streak += 1;
                    } else {
                        self.candidate_bass = raw_bass;
                        self.bass_confirm_streak = 1;
                    }
                    let req_bass_k = self.config.confirm_k.max(2);
                    if self.bass_confirm_streak >= req_bass_k {
                        self.displayed_bass = raw_bass;
                        self.candidate_bass = None;
                        self.bass_confirm_streak = 0;
                    }
                }
            }
            self.candidate_state = None;
            self.candidate_root = None;
            self.confirm_streak = 0;
        } else if clamped_raw < NO_CHORD_STATE
            && self.displayed_state < NO_CHORD_STATE
            && (clamped_raw / NUM_QUALITIES) == (self.displayed_state / NUM_QUALITIES)
        {
            // 3b. Same Root, different quality (`F5 -> F` attack refinement or `C -> Cmaj7` extension):
            // Debounce quality smoothly without flickering or penalizing same-root refinement.
            self.current_display_run_len += 1;
            let disp_q = self.displayed_state % NUM_QUALITIES;
            let cand_q = clamped_raw % NUM_QUALITIES;
            let p_state_cand = self.ema_probs[clamped_raw] as f32;
            let p_state_disp = self.ema_probs[self.displayed_state] as f32;
            let state_margin = p_state_cand - p_state_disp;
            let is_attack_triad_upgrade = disp_q >= 8 && cand_q <= 4;
            let req_q_margin = if is_attack_triad_upgrade {
                0.02
            } else {
                switch_margin_thr.max(0.10)
            };
            let req_q_k = if is_attack_triad_upgrade {
                self.config.confirm_k.max(2)
            } else {
                self.config.confirm_k.max(2) + 1
            };

            if state_margin >= req_q_margin {
                if self.candidate_state == Some(clamped_raw) {
                    self.confirm_streak += 1;
                } else {
                    self.candidate_state = Some(clamped_raw);
                    self.candidate_root = Some((clamped_raw / NUM_QUALITIES) as u8);
                    self.confirm_streak = 1;
                }
                if self.confirm_streak >= req_q_k {
                    self.commit_display_switch(clamped_raw, raw_bass, true);
                } else {
                    self.suppressed_flicker_count += 1;
                }
            } else {
                self.candidate_state = None;
                self.candidate_root = None;
                self.confirm_streak = 0;
                self.suppressed_flicker_count += 1;
            }
        } else {
            // 4. Candidate Root switch (`N -> Root B`, `Root A -> Root B`, or `Root A -> N`):
            // Evaluate confidence & margin on Root-family mass and track streak by Root (`candidate_root`)
            // so `F5 -> F` across consecutive attack hops confirms `F` without streak reset!
            self.current_display_run_len += 1;
            let req_k = if clamped_raw == NO_CHORD_STATE {
                self.config.confirm_k.max(2)
            } else if self.displayed_state == NO_CHORD_STATE {
                self.config.confirm_k.clamp(1, 2)
            } else {
                self.config.confirm_k.max(1)
            };

            let conf_ok = cand_prob >= min_conf_thr;
            let margin_ok = clamped_raw == NO_CHORD_STATE
                || self.displayed_state == NO_CHORD_STATE
                || margin >= switch_margin_thr;

            if conf_ok && margin_ok {
                if clamped_raw == NO_CHORD_STATE {
                    if self.candidate_state == Some(NO_CHORD_STATE) {
                        self.confirm_streak += 1;
                    } else {
                        self.candidate_state = Some(NO_CHORD_STATE);
                        self.candidate_root = None;
                        self.confirm_streak = 1;
                    }
                    if self.confirm_streak >= req_k {
                        self.commit_display_switch(NO_CHORD_STATE, None, false);
                    } else {
                        self.suppressed_flicker_count += 1;
                    }
                } else {
                    let cand_r = (clamped_raw / NUM_QUALITIES) as u8;
                    if self.candidate_root == Some(cand_r) {
                        self.confirm_streak += 1;
                    } else {
                        self.candidate_root = Some(cand_r);
                        self.confirm_streak = 1;
                    }
                    self.candidate_state = Some(clamped_raw);
                    if self.confirm_streak >= req_k {
                        // Commit the highest-mass quality inside the confirmed Root family
                        let best_in_root = best_state_per_root[usize::from(cand_r)];
                        let target_s = if self.ema_probs[best_in_root] >= self.ema_probs[clamped_raw]
                        {
                            best_in_root
                        } else {
                            clamped_raw
                        };
                        let resolved_bass = raw_bass.or(Some(cand_r));
                        let clean_bass = if resolved_bass == Some(cand_r) {
                            None
                        } else {
                            raw_bass
                        };
                        self.commit_display_switch(target_s, clean_bass, false);
                    } else {
                        self.suppressed_flicker_count += 1;
                    }
                }
            } else {
                self.candidate_state = None;
                self.candidate_root = None;
                self.confirm_streak = 0;
                self.suppressed_flicker_count += 1;
            }
        }

        let sym = ChordLabel::from_state(self.displayed_state, self.displayed_bass).to_symbol();
        PostDecodeDecision {
            state: self.displayed_state,
            bass: self.displayed_bass,
            symbol: sym,
            frame_index,
            confirm_streak: self.confirm_streak,
            smoothed_margin: margin,
            transient_hold_active,
            suppressed_flicker_count: self.suppressed_flicker_count,
            spurious_flip_count: self.spurious_flip_count,
        }
    }

    /// Convenience helper combining [`Self::pre_decode`], [`LiveDecoder::step_live_gated`], and
    /// [`Self::post_decode`] for Rust callers & integration tests.
    #[allow(clippy::too_many_arguments)]
    pub fn step_tracked(
        &mut self,
        decoder: &mut LiveDecoder,
        raw_emission: &FrameEmission,
        raw_log_cqt: &[f32],
        rms_db: f32,
        harmonicity_score: f32,
        spectral_flatness: f32,
        gate_open: bool,
        open_db: f32,
        min_chord_confidence: f32,
    ) -> (LiveFrameDecision, PostDecodeDecision) {
        let pre = self.pre_decode(
            &raw_emission.chord_log_probs,
            raw_emission.boundary_prob,
            raw_log_cqt,
            rms_db,
            harmonicity_score,
            spectral_flatness,
            gate_open,
            open_db,
        );
        let mut smooth_arr = [0.0_f32; NUM_CHORD_STATES];
        smooth_arr.copy_from_slice(&pre.smoothed_chord_log_probs[..NUM_CHORD_STATES]);

        let dec = decoder.step_live_gated(
            &FrameEmission {
                chord_log_probs: smooth_arr,
                bass_log_probs: raw_emission.bass_log_probs,
                boundary_prob: raw_emission.boundary_prob,
            },
            &LiveGatingOptions {
                gate_open,
                min_chord_confidence,
                live_no_chord_entry_prob: 0.06,
                live_no_chord_stay_prob: 0.94,
                closed_gate_n_boost: 6.0,
                stay_bias: pre.stay_bias,
                boundary_release_threshold: pre.boundary_release_threshold,
            },
        );

        let (raw_s, raw_b, raw_idx) = match dec.committed {
            Some(c) => (c.chord.state, c.chord.bass, c.frame_index),
            None => (dec.tentative.state, dec.tentative.bass, dec.frame_index),
        };
        let post = self.post_decode(raw_s, raw_b, raw_idx, gate_open, pre.transient_hold_active);
        (dec, post)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::viterbi::{encode_chord_state, ChordQuality, LiveDecoderConfig};
    use crate::{NUM_BASS_CLASSES, NUM_CQT_BINS};

    fn make_prob_emission(
        probs: &[(usize, f32)],
        root_bass: usize,
        boundary: f32,
    ) -> FrameEmission {
        let mut raw_p = [1e-4_f32; NUM_CHORD_STATES];
        for &(s, p) in probs {
            raw_p[s] = p;
        }
        let sum: f32 = raw_p.iter().sum();
        let mut chord_log_probs = [0.0_f32; NUM_CHORD_STATES];
        for (i, &p) in raw_p.iter().enumerate() {
            chord_log_probs[i] = (p / sum).max(1e-7).ln();
        }
        let mut bass_log_probs = [-5.0_f32; NUM_BASS_CLASSES];
        bass_log_probs[root_bass.min(12)] = -0.05;
        FrameEmission {
            chord_log_probs,
            bass_log_probs,
            boundary_prob: boundary,
        }
    }

    #[test]
    fn smoother_blocks_staggered_strum_partial_chord_and_finger_lift_ghost_flicker() {
        let c_maj = encode_chord_state(0, ChordQuality::Maj);
        let g_maj = encode_chord_state(7, ChordQuality::Maj);
        let e_min = encode_chord_state(4, ChordQuality::Min);
        let ghost_fsharp_dim = encode_chord_state(6, ChordQuality::Dim);

        let cqt_quiet = [0.02_f32; NUM_CQT_BINS];
        let mut cqt_strum = [0.05_f32; NUM_CQT_BINS];
        cqt_strum[12] = 2.6;
        cqt_strum[36] = 2.1;

        for preset in [
            LiveStabilityPreset::Balanced,
            LiveStabilityPreset::UltraStable,
        ] {
            let mut dec = LiveDecoder::new(LiveDecoderConfig {
                lag: 1,
                ..Default::default()
            })
            .unwrap();
            let mut smoother = LiveChordSmoother::new(LiveSmootherConfig::from_preset(preset));
            let mut symbols = Vec::new();

            // Silence warmup (3 frames)
            for _ in 0..3 {
                let em = make_prob_emission(&[(NO_CHORD_STATE, 0.92)], 12, 0.02);
                let (_, post) = smoother.step_tracked(
                    &mut dec, &em, &cqt_quiet, -58.0, 0.4, 0.75, false, -44.0, 0.42,
                );
                symbols.push(post.symbol);
            }

            // (a) 35 ms staggered strum: frame 0 triggers RMS jump + partial Em emission while 6 strings sweep in
            let em_strum0 = make_prob_emission(&[(e_min, 0.65), (c_maj, 0.25)], 4, 0.72);
            let (_, post0) = smoother.step_tracked(
                &mut dec, &em_strum0, &cqt_strum, -20.0, 2.1, 0.35, true, -44.0, 0.42,
            );
            symbols.push(post0.symbol);

            let em_strum1 = make_prob_emission(&[(e_min, 0.56), (c_maj, 0.36)], 4, 0.20);
            let (_, post1) = smoother.step_tracked(
                &mut dec, &em_strum1, &cqt_strum, -19.5, 2.3, 0.32, true, -44.0, 0.42,
            );
            symbols.push(post1.symbol);

            // Sustained C:maj body (8 frames)
            for _ in 0..8 {
                let em_c = make_prob_emission(&[(c_maj, 0.88), (e_min, 0.05)], 0, 0.05);
                let (_, post) = smoother.step_tracked(
                    &mut dec, &em_c, &cqt_strum, -20.0, 2.6, 0.28, true, -44.0, 0.42,
                );
                symbols.push(post.symbol);
            }

            // (b) 1-frame finger-lift ghost chord F#dim between C -> G
            let em_ghost = make_prob_emission(&[(ghost_fsharp_dim, 0.72), (c_maj, 0.14)], 6, 0.32);
            let (_, post_g) = smoother.step_tracked(
                &mut dec, &em_ghost, &cqt_strum, -28.0, 1.4, 0.44, true, -44.0, 0.42,
            );
            symbols.push(post_g.symbol);

            // Intentional G:maj chord transition (10 frames)
            for t in 0..10 {
                let em_g =
                    make_prob_emission(&[(g_maj, 0.90)], 7, if t == 0 { 0.85 } else { 0.06 });
                let (_, post) = smoother.step_tracked(
                    &mut dec, &em_g, &cqt_strum, -19.0, 2.7, 0.26, true, -44.0, 0.42,
                );
                symbols.push(post.symbol);
            }

            assert!(
                !symbols.contains(&"Em".to_string()),
                "{preset:?} must block partial-strum stray Em chord, got {symbols:?}"
            );
            assert!(
                !symbols.contains(&"F#dim".to_string()),
                "{preset:?} must block finger-lift ghost F#dim chord, got {symbols:?}"
            );
            assert!(symbols.contains(&"C".to_string()));
            assert_eq!(symbols.last().map(String::as_str), Some("G"));
        }
    }

    #[test]
    fn smoother_blocks_52_48_cousin_chord_oscillation_and_follows_clean_cgamf() {
        let c_maj = encode_chord_state(0, ChordQuality::Maj);
        let a_min7 = encode_chord_state(9, ChordQuality::Min7);
        let g_maj = encode_chord_state(7, ChordQuality::Maj);
        let a_min = encode_chord_state(9, ChordQuality::Min);
        let f_maj = encode_chord_state(5, ChordQuality::Maj);

        let cqt_steady = [0.4_f32; NUM_CQT_BINS];

        // (c) 52% / 48% cousin oscillation between C and Am7 must stay on C without flickering
        let mut dec = LiveDecoder::new(LiveDecoderConfig {
            lag: 2,
            ..Default::default()
        })
        .unwrap();
        let mut smoother = LiveChordSmoother::new(LiveSmootherConfig::from_preset(
            LiveStabilityPreset::Balanced,
        ));
        for _ in 0..6 {
            let em = make_prob_emission(&[(c_maj, 0.86)], 0, 0.05);
            let _ = smoother.step_tracked(
                &mut dec,
                &em,
                &cqt_steady,
                -20.0,
                2.4,
                0.28,
                true,
                -44.0,
                0.42,
            );
        }
        let mut osc_symbols = Vec::new();
        for t in 0..10 {
            let em = if t % 2 == 0 {
                make_prob_emission(&[(a_min7, 0.52), (c_maj, 0.45)], 0, 0.08)
            } else {
                make_prob_emission(&[(c_maj, 0.52), (a_min7, 0.45)], 0, 0.08)
            };
            let (_, post) = smoother.step_tracked(
                &mut dec,
                &em,
                &cqt_steady,
                -21.0,
                2.2,
                0.30,
                true,
                -44.0,
                0.42,
            );
            osc_symbols.push(post.symbol);
        }
        assert!(
            osc_symbols.iter().all(|s| s == "C"),
            "Balanced profile must block 52/48 C <-> Am7 oscillation, got {osc_symbols:?}"
        );

        // (d) Clean progression C -> G -> Am -> F then drop to N when gate closes
        dec.reset();
        smoother.reset();
        let seq = [
            (c_maj, 0, "C"),
            (g_maj, 7, "G"),
            (a_min, 9, "Am"),
            (f_maj, 5, "F"),
        ];
        let mut timeline = Vec::new();
        for &(st, bass, _) in &seq {
            for t in 0..8 {
                let em = make_prob_emission(&[(st, 0.90)], bass, if t == 0 { 0.88 } else { 0.04 });
                let (_, post) = smoother.step_tracked(
                    &mut dec,
                    &em,
                    &cqt_steady,
                    -19.0,
                    2.6,
                    0.26,
                    true,
                    -44.0,
                    0.42,
                );
                timeline.push(post.symbol);
            }
        }
        for (_, _, name) in &seq {
            assert!(
                timeline.contains(&(*name).to_string()),
                "Missing chord {name} in {timeline:?}"
            );
        }

        // Fast drop to N when gate closes
        let mut dropped = false;
        for _ in 0..4 {
            let em = make_prob_emission(&[(NO_CHORD_STATE, 0.85)], 12, 0.1);
            let (_, post) = smoother.step_tracked(
                &mut dec,
                &em,
                &cqt_steady,
                -60.0,
                0.3,
                0.80,
                false,
                -44.0,
                0.42,
            );
            if post.symbol == "N" {
                dropped = true;
            }
        }
        assert!(dropped, "Must drop quickly back to N when gate closes");
    }

    #[test]
    fn root_family_mass_rescues_quality_split_chords_and_confirms_f5_to_f_attack() {
        let c_maj = encode_chord_state(0, ChordQuality::Maj);
        let c_5 = encode_chord_state(0, ChordQuality::Power5);
        let c_maj7 = encode_chord_state(0, ChordQuality::Maj7);
        let c_sus2 = encode_chord_state(0, ChordQuality::Sus2);
        let f_5 = encode_chord_state(5, ChordQuality::Power5);
        let f_maj = encode_chord_state(5, ChordQuality::Maj);

        let cqt_steady = [0.35_f32; NUM_CQT_BINS];
        let mut dec = LiveDecoder::new(LiveDecoderConfig {
            lag: 1,
            ..Default::default()
        })
        .unwrap();
        let mut smoother = LiveChordSmoother::new(LiveSmootherConfig::from_preset(
            LiveStabilityPreset::Balanced,
        ));

        // 1. Quality-split C chord: single states (0.24, 0.15, 0.12, 0.07) are ALL below 0.36
        // AND below undivided N = 0.34, yet total Root C mass = 0.58 -> must rescue & confirm "C"!
        let mut split_symbols = Vec::new();
        for _ in 0..6 {
            let em = make_prob_emission(
                &[
                    (c_maj, 0.24),
                    (c_5, 0.15),
                    (c_maj7, 0.12),
                    (c_sus2, 0.07),
                    (NO_CHORD_STATE, 0.34),
                ],
                0,
                0.08,
            );
            let (live_dec, post) = smoother.step_tracked(
                &mut dec,
                &em,
                &cqt_steady,
                -24.0,
                1.8,
                0.34,
                true,
                -44.0,
                0.42,
            );
            assert_eq!(
                live_dec.tentative.to_symbol(),
                "C",
                "Tentative must use Root-family mass instead of clamping split chord to N"
            );
            split_symbols.push(post.symbol);
        }
        assert!(
            split_symbols.contains(&"C".to_string()),
            "Root-family mass must confirm quality-split C chord instead of locking in N: got {split_symbols:?}"
        );

        // 2. Barre F attack where frame 0 emits F5 and frames 1..3 settle into F:maj:
        // candidate_root streak must confirm F smoothly with 0 spurious flips!
        let em_f5 = make_prob_emission(&[(f_5, 0.62), (f_maj, 0.25)], 5, 0.80);
        let (_, p1) = smoother.step_tracked(
            &mut dec,
            &em_f5,
            &cqt_steady,
            -22.0,
            2.1,
            0.30,
            true,
            -44.0,
            0.42,
        );
        let mut f_syms = vec![p1.symbol];
        for _ in 0..4 {
            let em_fmaj = make_prob_emission(&[(f_maj, 0.74), (f_5, 0.16)], 5, 0.06);
            let (_, p_next) = smoother.step_tracked(
                &mut dec,
                &em_fmaj,
                &cqt_steady,
                -22.0,
                2.2,
                0.29,
                true,
                -44.0,
                0.42,
            );
            f_syms.push(p_next.symbol);
        }
        assert_eq!(f_syms.last().map(String::as_str), Some("F"));
    }
}
