//! Deterministic streaming frontend processor (`push(&[f32]) -> Vec<Frame>`).
//!
//! Chains [`AudioResampler`] (`rubato` `SincFixedIn`, `sinc_len = 64`), [`CqtEngine`]
//! (persistent HIIR order-7 filter states, decimation `phase_mod2` + delay lines, Synced
//! Ring-Buffer), and [`TuningTracker`] (Lanczos-3 linear-magnitude compensation before `log1p`).
//! Guarantees batch-identical parity (`max_abs_diff < 1e-4`, bit-exact in practice) across
//! arbitrary chunk sizes including `1..4096` and small blocks `58..61` samples.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::cqt::{linear_to_log1p, CqtConfig, CqtEngine};
use crate::noise_gate::{compute_rms_db, BiquadHpf60, LiveAgcConfig, LivePreAgc};
use crate::resample::AudioResampler;
use crate::tuning::{TuningConfig, TuningTracker};
use crate::{FretCraftError, NUM_CQT_BINS, TARGET_SAMPLE_RATE};

/// Configuration for [`StreamProcessor`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StreamConfig {
    /// Input audio sample rate in Hz (`22_050`, `44_100`, or `48_000`).
    pub input_sample_rate: u32,
    /// CQT frontend configuration (causal window variant & hop size).
    pub cqt: CqtConfig,
    /// Polyphonic tuning tracker configuration.
    pub tuning: TuningConfig,
    /// Whether to apply Lanczos-3 tuning compensation when producing `tuned_log_cqt`.
    pub enable_tuning_compensation: bool,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            input_sample_rate: TARGET_SAMPLE_RATE,
            cqt: CqtConfig::default(),
            tuning: TuningConfig::default(),
            enable_tuning_compensation: true,
        }
    }
}

/// Single emitted frontend feature frame at hop rate (`hop / 22_050` s).
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// Zero-based sequential frame index.
    pub frame_index: usize,
    /// Frame end timestamp in seconds at `22_050 Hz`.
    pub timestamp_sec: f64,
    /// Raw `log1p` CQT magnitudes without tuning shift or fold normalization.
    pub raw_log_cqt: [f32; NUM_CQT_BINS],
    /// Raw `log1p` CQT magnitudes after Lanczos-3 linear-magnitude tuning compensation.
    pub tuned_log_cqt: [f32; NUM_CQT_BINS],
    /// Committed tuning deviation in cents (`[-50, +50]`).
    pub tuning_cents: f32,
    /// Tuning tracker circular resultant confidence `|z|` in `[0, 1]`.
    pub tuning_confidence: f32,
    /// Unboosted post-HPF frame RMS level in dBFS (`[-120, 0]`) for Live Mic noise gating.
    pub rms_db: f32,
    /// Causal Pre-AGC gain in dB applied to the CQT branch (`0.0` on offline/Golden Vector paths).
    pub agc_gain_db: f32,
}

/// Persistent streaming DSP processor delivering exact parity with batch processing.
pub struct StreamProcessor {
    config: StreamConfig,
    resampler: AudioResampler,
    cqt: CqtEngine,
    tuning: TuningTracker,
    hpf_60hz: BiquadHpf60,
    live_hpf_enabled: bool,
    live_agc: LivePreAgc,
    live_stream_mode: bool,
    live_gate_open_hint: bool,
    rms_ring: Vec<f32>,
    pending_hop_rms: VecDeque<f32>,
    pending_hop_agc: VecDeque<f32>,
    next_frame_index: usize,
}

impl StreamProcessor {
    /// Constructs a new [`StreamProcessor`] after validating sample rate and CQT invariants.
    pub fn new(config: StreamConfig) -> Result<Self, FretCraftError> {
        let resampler = AudioResampler::new(config.input_sample_rate)?;
        let cqt = CqtEngine::new(config.cqt)?;
        let mut tuning_cfg = config.tuning;
        tuning_cfg.hop_duration_sec = config.cqt.hop_size as f64 / f64::from(TARGET_SAMPLE_RATE);
        let tuning = TuningTracker::new(tuning_cfg);
        Ok(Self {
            config,
            resampler,
            cqt,
            tuning,
            hpf_60hz: BiquadHpf60::new_default_60hz(),
            live_hpf_enabled: false,
            live_agc: LivePreAgc::default(),
            live_stream_mode: false,
            live_gate_open_hint: true,
            rms_ring: Vec::with_capacity(config.cqt.hop_size * 2),
            pending_hop_rms: VecDeque::with_capacity(16),
            pending_hop_agc: VecDeque::with_capacity(16),
            next_frame_index: 0,
        })
    }

    /// Enables or disables the optional 60 Hz 2nd-order Butterworth HPF (`RFC-0006`).
    ///
    /// Keep `false` (default) for Golden Vectors and offline P1/P2/P3 evaluation to preserve 100%
    /// bit-exact parity; enable (`true`) on Live Mic microphone streams.
    pub fn set_live_hpf(&mut self, enabled: bool) {
        if self.live_hpf_enabled != enabled {
            self.live_hpf_enabled = enabled;
            self.hpf_60hz.reset();
        }
    }

    /// Returns whether the 60 Hz Live Mic HPF is currently enabled.
    #[must_use]
    pub const fn live_hpf_enabled(&self) -> bool {
        self.live_hpf_enabled
    }

    /// Configures the branch-isolated Live Mic Causal Soft Input Pre-AGC (`RFC-0008`).
    ///
    /// Keep disabled (`default`) on offline/Golden Vector paths for 100% bit-exact parity.
    pub fn set_live_agc(&mut self, config: LiveAgcConfig) {
        let was_active = self.live_agc.is_active();
        self.live_agc.set_config(config);
        if !was_active && self.live_agc.is_active() {
            self.live_agc.reset();
        }
    }

    /// Updates the room noise floor (`dBFS`) used by [`LivePreAgc`]'s noise-floor freeze detector.
    pub fn set_live_agc_noise_floor(&mut self, noise_floor_db: f32) {
        self.live_agc.set_noise_floor_db(noise_floor_db);
    }

    /// Updates [`LivePreAgc`] control knobs while preserving its learned `noise_floor_db` verbatim
    /// (`S8` cross-layer state-clobber isolation).
    pub fn set_live_agc_controls(
        &mut self,
        enabled: bool,
        target_rms_db: f32,
        max_boost_db: f32,
        manual_boost_db: f32,
    ) {
        let mut cfg = self.live_agc.config();
        cfg.enabled = enabled;
        cfg.target_rms_db = target_rms_db;
        cfg.max_boost_db = max_boost_db;
        cfg.manual_boost_db = manual_boost_db;
        self.set_live_agc(cfg);
    }

    /// Returns the active [`LiveAgcConfig`].
    #[must_use]
    pub const fn live_agc_config(&self) -> LiveAgcConfig {
        self.live_agc.config()
    }

    /// Enables or disables Live-Mic gate-aware tuning tracking & post-CQT `1.0x` isolation (`RFC-0009`).
    ///
    /// Keep `false` (default) on Golden Vectors & File Studio to preserve 100% bit-exact parity.
    pub fn set_live_stream_mode(&mut self, enabled: bool) {
        self.live_stream_mode = enabled;
        if !enabled {
            self.live_gate_open_hint = true;
        }
    }

    /// Updates the upstream noise-gate state hint used by [`TuningTracker::update_live`] when
    /// `live_stream_mode` is enabled.
    pub fn set_live_gate_open_hint(&mut self, gate_open: bool) {
        self.live_gate_open_hint = gate_open;
    }

    /// Returns the active [`StreamConfig`].
    #[must_use]
    pub const fn config(&self) -> StreamConfig {
        self.config
    }

    /// Resets resampler, CQT decimators/ring-buffers, tuning tracker, HPF, Pre-AGC, and frame counter.
    pub fn reset(&mut self) {
        self.resampler.reset();
        self.cqt.reset();
        self.tuning.reset();
        self.hpf_60hz.reset();
        self.live_agc.reset();
        self.live_gate_open_hint = true;
        self.rms_ring.clear();
        self.pending_hop_rms.clear();
        self.pending_hop_agc.clear();
        self.next_frame_index = 0;
    }

    /// Pushes an arbitrary chunk of mono audio samples (`1..4096` or any length) and returns all
    /// newly completed [`Frame`]s.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<Frame>, FretCraftError> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        let mono_22k = self.resampler.push(samples)?;
        Ok(self.ingest_22k(&mono_22k))
    }

    /// Flushes any trailing buffered resampler input at end-of-stream and emits remaining frames.
    pub fn flush(&mut self) -> Result<Vec<Frame>, FretCraftError> {
        let tail_22k = self.resampler.flush()?;
        if tail_22k.is_empty() {
            return Ok(Vec::new());
        }
        Ok(self.ingest_22k(&tail_22k))
    }

    /// Processes a full audio buffer in batch mode (guaranteed identical to chunked `push` + `flush`).
    pub fn process_batch(
        config: StreamConfig,
        samples: &[f32],
    ) -> Result<Vec<Frame>, FretCraftError> {
        let mut proc = Self::new(config)?;
        let mut frames = proc.push(samples)?;
        frames.extend(proc.flush()?);
        Ok(frames)
    }

    fn ingest_22k(&mut self, mono_22k: &[f32]) -> Vec<Frame> {
        let filtered_buf;
        let active_pcm: &[f32] = if self.live_hpf_enabled {
            filtered_buf = self.hpf_60hz.process_slice(mono_22k);
            &filtered_buf
        } else {
            mono_22k
        };

        self.rms_ring.extend_from_slice(active_pcm);
        let hop = self.config.cqt.hop_size.max(1);
        let agc_active = self.live_agc.is_active();
        while self.rms_ring.len() >= hop {
            let hop_slice = &self.rms_ring[..hop];
            self.pending_hop_rms.push_back(compute_rms_db(hop_slice));
            let g_hop = if agc_active {
                let gains = self.live_agc.track_hop_gains_db(hop_slice, hop);
                gains
                    .first()
                    .copied()
                    .unwrap_or(self.live_agc.current_gain_db())
            } else {
                0.0
            };
            self.pending_hop_agc.push_back(g_hop);
            self.rms_ring.drain(..hop);
        }

        // Guardrail (`RFC-0008` + `RFC-0009`): Run CqtEngine strictly on UNBOOSTED `1.0x` `active_pcm`
        // so `raw_log_cqt` and `TuningTracker` always operate on true `1.0x` physical acoustics, and
        // apply Pre-AGC gain post-CQT exclusively to `tuned_log_cqt` entering the neural network.
        let linear_frames = self.cqt.push_linear_frames(active_pcm);
        let hop_sec = self.config.cqt.hop_size as f64 / f64::from(TARGET_SAMPLE_RATE);
        let mut out = Vec::with_capacity(linear_frames.len());
        let use_live_tuning = self.live_stream_mode || self.live_hpf_enabled || agc_active;

        for linear in linear_frames {
            let raw_log_cqt = linear_to_log1p(linear);
            let rms_db = self
                .pending_hop_rms
                .pop_front()
                .unwrap_or_else(|| compute_rms_db(active_pcm));
            let pop_agc_db = self.pending_hop_agc.pop_front().unwrap_or(0.0);
            let applied_agc_db = if agc_active { pop_agc_db } else { 0.0 };

            let (tuned_log_cqt, est) = if use_live_tuning {
                let (mut comp_lin, est) = self.tuning.process_frame_live_linear(
                    &linear,
                    self.cfg_enable_tuning(),
                    self.live_gate_open_hint,
                );
                if agc_active && applied_agc_db.abs() > 1e-4 {
                    let agc_lin = 10.0_f32.powf(applied_agc_db / 20.0);
                    for v in &mut comp_lin {
                        let scaled = *v * agc_lin;
                        *v = if scaled <= 16.0 {
                            scaled
                        } else {
                            16.0 + 4.0 * ((scaled - 16.0) / 4.0).tanh()
                        };
                    }
                }
                (linear_to_log1p(comp_lin), est)
            } else if self.config.enable_tuning_compensation {
                self.tuning.process_frame(&linear)
            } else {
                let est = self.tuning.update(&linear);
                (raw_log_cqt, est)
            };

            let frame_index = self.next_frame_index;
            self.next_frame_index += 1;
            out.push(Frame {
                frame_index,
                timestamp_sec: (frame_index + 1) as f64 * hop_sec,
                raw_log_cqt,
                tuned_log_cqt,
                tuning_cents: est.cents,
                tuning_confidence: est.confidence,
                rms_db,
                agc_gain_db: applied_agc_db,
            });
        }
        out
    }

    #[inline]
    const fn cfg_enable_tuning(&self) -> bool {
        self.config.enable_tuning_compensation
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::cqt::CausalWindow;
    use crate::HOP_SIZE;

    fn make_complex_guitar_signal(sr: u32, duration_sec: f64) -> Vec<f32> {
        let n = (duration_sec * f64::from(sr)) as usize;
        let freqs = [82.41, 110.0, 146.83, 196.0, 246.94, 329.63, 440.0, 880.0];
        (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(sr);
                let env = (1.0 - (-t * 8.0).exp()) * (-0.3 * t).exp();
                let mut acc = 0.0_f64;
                for (idx, &f) in freqs.iter().enumerate() {
                    acc += (2.0 * PI * f * t + idx as f64 * 0.37).sin() / (idx as f64 + 1.0);
                }
                (0.4 * env * acc) as f32
            })
            .collect()
    }

    #[test]
    fn streaming_random_and_small_chunks_58_to_61_match_batch() {
        let configs = [
            (22_050_u32, CausalWindow::sym_hann()),
            (22_050_u32, CausalWindow::asym_dual_hann_default()),
            (44_100_u32, CausalWindow::causal_gammatone_default()),
            (48_000_u32, CausalWindow::hybrid_asym_vqt_default()),
        ];

        for (sr, win) in configs {
            let sig = make_complex_guitar_signal(sr, 2.0);
            let cfg = StreamConfig {
                input_sample_rate: sr,
                cqt: CqtConfig {
                    window: win,
                    hop_size: HOP_SIZE,
                },
                tuning: TuningConfig::default(),
                enable_tuning_compensation: true,
            };

            let batch = StreamProcessor::process_batch(cfg, &sig).expect("batch");
            assert!(batch.len() >= 30, "expected >= 30 frames for 2s audio");

            // Test 1: strictly small chunks 58, 59, 60, 61 samples (decimation phase stress test)
            let mut small_stream = StreamProcessor::new(cfg).expect("small stream");
            let mut small_frames = Vec::new();
            let small_sizes = [58_usize, 59, 60, 61];
            let mut pos = 0;
            let mut idx = 0;
            while pos < sig.len() {
                let len = small_sizes[idx % small_sizes.len()].min(sig.len() - pos);
                small_frames.extend(small_stream.push(&sig[pos..pos + len]).expect("push"));
                pos += len;
                idx += 1;
            }
            small_frames.extend(small_stream.flush().expect("flush"));

            assert_eq!(batch.len(), small_frames.len());
            let mut max_abs_diff_small = 0.0_f32;
            for (b, s) in batch.iter().zip(small_frames.iter()) {
                assert_eq!(b.frame_index, s.frame_index);
                for k in 0..NUM_CQT_BINS {
                    max_abs_diff_small = max_abs_diff_small
                        .max((b.raw_log_cqt[k] - s.raw_log_cqt[k]).abs())
                        .max((b.tuned_log_cqt[k] - s.tuned_log_cqt[k]).abs());
                }
            }
            assert!(
                max_abs_diff_small < 1e-4,
                "sr={sr} win={win:?} small 58-61 chunks diff={max_abs_diff_small}"
            );

            // Test 2: deterministic pseudo-random chunks spanning 1..4096 samples
            let mut rand_stream = StreamProcessor::new(cfg).expect("rand stream");
            let mut rand_frames = Vec::new();
            let mut state: u64 = 0x5EED_CAFE_1234_5678 ^ u64::from(sr);
            pos = 0;
            while pos < sig.len() {
                // LCG pseudo-random chunk length in [1, 4096], mixing tiny & large chunks
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let chunk_len = if (state & 3) == 0 {
                    1 + ((state >> 32) as usize % 64)
                } else {
                    1 + ((state >> 32) as usize % 4096)
                };
                let len = chunk_len.min(sig.len() - pos);
                rand_frames.extend(rand_stream.push(&sig[pos..pos + len]).expect("push"));
                pos += len;
            }
            rand_frames.extend(rand_stream.flush().expect("flush"));

            assert_eq!(batch.len(), rand_frames.len());
            let mut max_abs_diff_rand = 0.0_f32;
            for (b, r) in batch.iter().zip(rand_frames.iter()) {
                assert_eq!(b.frame_index, r.frame_index);
                for k in 0..NUM_CQT_BINS {
                    max_abs_diff_rand = max_abs_diff_rand
                        .max((b.raw_log_cqt[k] - r.raw_log_cqt[k]).abs())
                        .max((b.tuned_log_cqt[k] - r.tuned_log_cqt[k]).abs());
                }
            }
            assert!(
                max_abs_diff_rand < 1e-4,
                "sr={sr} win={win:?} random 1..4096 chunks diff={max_abs_diff_rand}"
            );
        }
    }

    #[test]
    fn live_pre_agc_isolates_raw_log_cqt_1x_while_boosting_tuned_nn_branch() {
        let sr = 48_000_u32;
        let mut sig = make_complex_guitar_signal(sr, 1.5);
        for s in &mut sig {
            *s *= 0.05; // quiet signal (-38 dBFS range)
        }
        let cfg = StreamConfig {
            input_sample_rate: sr,
            cqt: CqtConfig {
                window: CausalWindow::hybrid_asym_vqt_default(),
                hop_size: HOP_SIZE,
            },
            tuning: TuningConfig::default(),
            enable_tuning_compensation: true,
        };

        let mut proc_off = StreamProcessor::new(cfg).unwrap();
        proc_off.set_live_hpf(true);
        proc_off.set_live_stream_mode(true);

        let mut proc_agc = StreamProcessor::new(cfg).unwrap();
        proc_agc.set_live_hpf(true);
        proc_agc.set_live_stream_mode(true);
        proc_agc.set_live_agc(LiveAgcConfig {
            enabled: true,
            target_rms_db: -20.0,
            max_boost_db: 22.0,
            min_gain_db: -6.0,
            manual_boost_db: 0.0,
            noise_floor_db: -58.0,
        });

        let mut f_off = Vec::new();
        let mut f_agc = Vec::new();
        for chunk in sig.chunks(512) {
            f_off.extend(proc_off.push(chunk).unwrap());
            f_agc.extend(proc_agc.push(chunk).unwrap());
        }
        assert_eq!(f_off.len(), f_agc.len());
        let last_off = f_off.last().unwrap();
        let last_agc = f_agc.last().unwrap();

        let mut raw_diff = 0.0_f32;
        for k in 0..NUM_CQT_BINS {
            raw_diff = raw_diff.max((last_off.raw_log_cqt[k] - last_agc.raw_log_cqt[k]).abs());
        }
        assert!(
            raw_diff < 1e-6,
            "raw_log_cqt must stay strictly 1.0x Pre-AGC-isolated, got max diff {raw_diff}"
        );
        assert!(last_agc.agc_gain_db > 10.0);
        let peak_off = last_off
            .tuned_log_cqt
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        let peak_agc = last_agc
            .tuned_log_cqt
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        assert!(
            peak_agc > peak_off * 2.5,
            "NN tuned_log_cqt branch must still receive Pre-AGC boost ({peak_off:.4} -> {peak_agc:.4})"
        );
    }
}
