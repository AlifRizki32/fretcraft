//! 6-Octave Constant-Q / Hybrid Asym-VQT Frontend (`D2`–`C#8`, 144 bins, 24 bpo).
//!
//! Architecture locked by FretCraft v1.2:
//! - Sample rate: `22_050 Hz` mono, default `hop = 1024` (~46.44 ms).
//! - 6 octaves via `6x FFT 512` (`rustfft`) + **Polyphase Half-Band IIR (HIIR) order-7**
//!   (`>= 80 dB` stopband attenuation, 2-path allpass/elliptic).
//! - **Synced Ring-Buffer** across all 6 octaves so every octave's kernel peak aligns to the
//!   exact same native Oct-0 timestamp.
//! - 4 causal window ablation variants:
//!   1. [`CausalWindow::SymHann`] (baseline v1.1)
//!   2. [`CausalWindow::AsymDualHann`] (`rho = 0.20`)
//!   3. [`CausalWindow::CausalGammatone`] (`m = 4, p = 0.20`)
//!   4. [`CausalWindow::HybridAsymVqt`] (`gamma = 2.0 Hz, rho = 0.25`) — strictly rejects
//!      `gamma >= 3.0 Hz`.
//! - Outputs raw `log1p` features (fold normalization is applied externally).

use std::f64::consts::PI;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::{
    FretCraftError, BINS_PER_OCTAVE, FFT_SIZE, F_MIN_D2_HZ, HOP_SIZE, MAX_ALLOWED_VQT_GAMMA_HZ,
    NUM_CQT_BINS, NUM_OCTAVES, TARGET_SAMPLE_RATE,
};

/// Exact 7th-order elliptic 2-path polyphase allpass half-band IIR coefficients (`rs = 82.0 dB`
/// stopband attenuation, passband edge `0.27834 * pi`, ripple `< 1e-6 dB`).
///
/// Transfer function: `H(z) = 0.5 * (A0(z^2) + z^-1 * A1(z^2))`, where each stage in `z^2` is
/// `(c + z^-2) / (1 + c * z^-2)`.
const HIIR7_A0: [f64; 2] = [0.076_000_376_633_918_93, 0.697_926_071_883_118_3];
const HIIR7_A1: [f64; 1] = [0.301_040_952_319_871_6];

/// Analytical DC group delay (in stage input samples) of one pair-buffered `HiirDecimator7`
/// stage: `1.0` (pair hold) + `2.0739` (allpass DC group delay).
const HIIR7_STAGE_DELAY_SAMPLES: f64 = 3.073_9;

/// Causal window ablation variants supported by `cqt.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CausalWindow {
    /// Symmetric Hann window (v1.1 baseline).
    SymHann,
    /// Asymmetric Dual-Hann window where `rho` is the right (causal-edge) fraction (default `0.20`).
    AsymDualHann {
        /// Fraction of window duration from peak to right causal edge, in `(0.0, 0.5]`.
        rho: f64,
    },
    /// Causal Gammatone envelope of order `m` peaking at age fraction `p` from causal edge
    /// (default `m = 4, p = 0.20`).
    CausalGammatone {
        /// Gammatone filter order (`>= 2`, default `4`).
        m: u32,
        /// Peak age fraction from causal edge, in `(0.0, 0.5]`.
        p: f64,
    },
    /// Hybrid Asymmetric Dual-Hann VQT with bandwidth offset `gamma_hz` (default `2.0 Hz`)
    /// and right fraction `rho` (default `0.25`). Strictly rejects `gamma_hz >= 3.0 Hz`.
    HybridAsymVqt {
        /// Variable-Q bandwidth offset in Hz. Must satisfy `0.0 <= gamma_hz < 3.0`.
        gamma_hz: f64,
        /// Fraction of window duration from peak to right causal edge, in `(0.0, 0.5]`.
        rho: f64,
    },
}

impl CausalWindow {
    /// Baseline v1.1 symmetric Hann window.
    #[must_use]
    pub const fn sym_hann() -> Self {
        Self::SymHann
    }

    /// Default v1.2 Asymmetric Dual-Hann (`rho = 0.20`).
    #[must_use]
    pub const fn asym_dual_hann_default() -> Self {
        Self::AsymDualHann { rho: 0.20 }
    }

    /// Default v1.2 Causal Gammatone (`m = 4, p = 0.20`).
    #[must_use]
    pub const fn causal_gammatone_default() -> Self {
        Self::CausalGammatone { m: 4, p: 0.20 }
    }

    /// Default v1.2 Hybrid Asym-VQT (`gamma = 2.0 Hz, rho = 0.25`).
    #[must_use]
    pub const fn hybrid_asym_vqt_default() -> Self {
        Self::HybridAsymVqt {
            gamma_hz: 2.0,
            rho: 0.25,
        }
    }

    /// Validates all window parameters, enforcing the hard ban on `gamma >= 3.0 Hz`.
    pub fn validate(self) -> Result<(), FretCraftError> {
        match self {
            Self::SymHann => Ok(()),
            Self::AsymDualHann { rho } => {
                if !rho.is_finite() || rho <= 0.0 || rho > 0.5 {
                    return Err(FretCraftError::InvalidWindowParameter(format!(
                        "AsymDualHann rho={rho} must lie in (0.0, 0.5]"
                    )));
                }
                Ok(())
            }
            Self::CausalGammatone { m, p } => {
                if m < 2 {
                    return Err(FretCraftError::InvalidWindowParameter(format!(
                        "CausalGammatone order m={m} must be >= 2"
                    )));
                }
                if !p.is_finite() || p <= 0.0 || p > 0.5 {
                    return Err(FretCraftError::InvalidWindowParameter(format!(
                        "CausalGammatone p={p} must lie in (0.0, 0.5]"
                    )));
                }
                Ok(())
            }
            Self::HybridAsymVqt { gamma_hz, rho } => {
                if !gamma_hz.is_finite() || gamma_hz < 0.0 || gamma_hz >= MAX_ALLOWED_VQT_GAMMA_HZ {
                    return Err(FretCraftError::InvalidVqtGamma(gamma_hz));
                }
                if !rho.is_finite() || rho <= 0.0 || rho > 0.5 {
                    return Err(FretCraftError::InvalidWindowParameter(format!(
                        "HybridAsymVqt rho={rho} must lie in (0.0, 0.5]"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Returns the VQT `gamma` offset in Hz (`0.0` for pure CQT variants).
    #[must_use]
    pub const fn gamma_hz(self) -> f64 {
        match self {
            Self::HybridAsymVqt { gamma_hz, .. } => gamma_hz,
            Self::SymHann | Self::AsymDualHann { .. } | Self::CausalGammatone { .. } => 0.0,
        }
    }
}

/// Configuration for [`CqtEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CqtConfig {
    /// Causal window variant for ablation / production.
    pub window: CausalWindow,
    /// Hop size in native `22_050 Hz` samples. Must be a positive multiple of `32` (`2^5`).
    pub hop_size: usize,
}

impl Default for CqtConfig {
    fn default() -> Self {
        Self {
            window: CausalWindow::asym_dual_hann_default(),
            hop_size: HOP_SIZE,
        }
    }
}

/// 7th-order 2-path polyphase allpass half-band IIR decimator (`>= 80 dB` stopband).
///
/// Maintains exact decimation phase continuity (`phase_mod2` + held sample) across arbitrary
/// streaming chunk boundaries.
#[derive(Debug, Clone)]
pub struct HiirDecimator7 {
    s0: [f64; 2],
    s1: [f64; 1],
    phase_mod2: u8,
    held_sample: f64,
}

impl Default for HiirDecimator7 {
    fn default() -> Self {
        Self::new()
    }
}

impl HiirDecimator7 {
    /// Creates a zero-initialized HIIR order-7 decimator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            s0: [0.0; 2],
            s1: [0.0; 1],
            phase_mod2: 0,
            held_sample: 0.0,
        }
    }

    /// Resets filter states and decimation phase.
    pub fn reset(&mut self) {
        self.s0 = [0.0; 2];
        self.s1 = [0.0; 1];
        self.phase_mod2 = 0;
        self.held_sample = 0.0;
    }

    /// Current decimation phase offset (`0` or `1`).
    #[must_use]
    pub const fn phase_mod2(&self) -> u8 {
        self.phase_mod2
    }

    /// Pushes one sample at the stage input rate. Emits one decimated sample on every second call.
    #[inline]
    pub fn push_sample(&mut self, x: f64) -> Option<f64> {
        if self.phase_mod2 == 0 {
            self.held_sample = x;
            self.phase_mod2 = 1;
            None
        } else {
            // Pair (held = x[2m], x = x[2m+1]):
            // Branch A0 processes newer sample x[2m+1]; Branch A1 processes z^-1 sample x[2m].
            let mut u0 = x;
            for (c, st) in HIIR7_A0.iter().zip(self.s0.iter_mut()) {
                let y = c * u0 + *st;
                *st = u0 - c * y;
                u0 = y;
            }
            let mut u1 = self.held_sample;
            for (c, st) in HIIR7_A1.iter().zip(self.s1.iter_mut()) {
                let y = c * u1 + *st;
                *st = u1 - c * y;
                u1 = y;
            }
            self.phase_mod2 = 0;
            Some(0.5 * (u0 + u1))
        }
    }

    /// Evaluates the exact analytical magnitude response in dB at normalized frequency
    /// `norm_freq_nyquist` in `[0.0, 1.0]` (where `1.0` is the input Nyquist frequency `fs/2`).
    #[must_use]
    pub fn frequency_response_db(norm_freq_nyquist: f64) -> f64 {
        let w = norm_freq_nyquist * PI;
        let z2 = Complex::new((-2.0 * w).cos(), (-2.0 * w).sin());
        let mut a0 = Complex::new(1.0, 0.0);
        for &c in &HIIR7_A0 {
            a0 *= (Complex::new(c, 0.0) + z2) / (Complex::new(1.0, 0.0) + z2 * c);
        }
        let mut a1 = Complex::new(1.0, 0.0);
        for &c in &HIIR7_A1 {
            a1 *= (Complex::new(c, 0.0) + z2) / (Complex::new(1.0, 0.0) + z2 * c);
        }
        let z1 = Complex::new((-w).cos(), (-w).sin());
        let h = (a0 + z1 * a1) * 0.5;
        20.0 * h.norm().max(1e-15).log10()
    }
}

/// Power-of-two ring buffer with configurable sync delay so all 6 octaves align temporally.
#[derive(Debug, Clone)]
struct SyncedRingBuffer {
    buf: Vec<f32>,
    mask: usize,
    write_pos: usize,
    sync_delay: usize,
}

impl SyncedRingBuffer {
    fn new(sync_delay: usize) -> Self {
        let min_cap = FFT_SIZE + sync_delay + 4;
        let cap = min_cap.next_power_of_two();
        Self {
            buf: vec![0.0_f32; cap],
            mask: cap - 1,
            write_pos: 0,
            sync_delay,
        }
    }

    #[inline]
    fn push(&mut self, sample: f32) {
        self.buf[self.write_pos] = sample;
        self.write_pos = (self.write_pos + 1) & self.mask;
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_pos = 0;
    }

    /// Reads the `FFT_SIZE` chronological samples ending `sync_delay` samples prior to the most
    /// recently pushed sample.
    fn read_fft_window(&self, dst: &mut [Complex<f32>; FFT_SIZE]) {
        // The most recently written sample sits at `(write_pos - 1) & mask`.
        // Ending `sync_delay` samples earlier means index `FFT_SIZE - 1` maps to
        // `write_pos - 1 - sync_delay`, so index `0` maps to `write_pos - sync_delay - FFT_SIZE`.
        let cap = self.buf.len();
        let start = (self.write_pos + cap - ((self.sync_delay + FFT_SIZE) & self.mask)) & self.mask;
        for (i, slot) in dst.iter_mut().enumerate() {
            let idx = (start + i) & self.mask;
            *slot = Complex::new(self.buf[idx], 0.0);
        }
    }
}

/// Precomputed conjugated FFT kernel bank for one octave (`24` bins × `512` complex bins).
struct OctaveKernelBank {
    /// Flat row-major `[BINS_PER_OCTAVE * FFT_SIZE]`: conjugated normalized FFT kernels.
    kernels_conj_fft: Vec<Complex<f32>>,
    /// Peak offset (in octave samples) from the causal right edge `FFT_SIZE - 1`.
    right_half_samples: usize,
}

/// Deterministic 6-octave CQT / Hybrid Asym-VQT engine (`D2–C#8`, 144 bins, 24 bpo).
pub struct CqtEngine {
    config: CqtConfig,
    fft: Arc<dyn Fft<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    fft_buf: [Complex<f32>; FFT_SIZE],
    decimators: [HiirDecimator7; NUM_OCTAVES - 1],
    rings: [SyncedRingBuffer; NUM_OCTAVES],
    kernel_banks: [OctaveKernelBank; NUM_OCTAVES],
    octave_sync_delays: [usize; NUM_OCTAVES],
    theoretical_group_delay: f64,
    hop_counter: usize,
    total_samples: u64,
}

impl CqtEngine {
    /// Builds a new [`CqtEngine`] and validates all v1.2 invariants (including `gamma < 3.0 Hz`).
    pub fn new(config: CqtConfig) -> Result<Self, FretCraftError> {
        config.window.validate()?;
        let min_stride = 1_usize << (NUM_OCTAVES - 1); // 32
        if config.hop_size == 0 || !config.hop_size.is_multiple_of(min_stride) {
            return Err(FretCraftError::InvalidArgument(format!(
                "hop_size={} must be a non-zero multiple of {} (2^5)",
                config.hop_size, min_stride
            )));
        }

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);
        let scratch_len = fft.get_inplace_scratch_len();
        let mut planner_f64 = FftPlanner::<f64>::new();
        let fft_f64 = planner_f64.plan_fft_forward(FFT_SIZE);

        let q = 1.0 / (2.0_f64.powf(1.0 / BINS_PER_OCTAVE as f64) - 1.0);
        let gamma_hz = config.window.gamma_hz();

        let mut kernel_banks_vec = Vec::with_capacity(NUM_OCTAVES);
        let mut raw_delays = [0.0_f64; NUM_OCTAVES];

        for (oct, raw_delay_slot) in raw_delays.iter_mut().enumerate() {
            let stride = 1_usize << oct;
            let fs_oct = f64::from(TARGET_SAMPLE_RATE) / stride as f64;
            let bin_offset = (NUM_OCTAVES - 1 - oct) * BINS_PER_OCTAVE;

            // Compute kernel lengths and right-half peak offsets for all 24 bins in this octave.
            let mut lengths = [0_usize; BINS_PER_OCTAVE];
            let mut right_halves = [0_usize; BINS_PER_OCTAVE];
            let mut max_right_half = 0_usize;
            for b in 0..BINS_PER_OCTAVE {
                let fk = Self::bin_frequency_hz(bin_offset + b);
                let bw = fk / q + gamma_hz;
                let nk = (fs_oct / bw).round().clamp(16.0, FFT_SIZE as f64) as usize;
                lengths[b] = nk;
                let rh = window_right_half(config.window, nk);
                right_halves[b] = rh;
                if rh > max_right_half {
                    max_right_half = rh;
                }
            }

            // Align ALL 24 bins in this octave so their window peaks land on the EXACT same index
            // `peak_idx_oct = FFT_SIZE - 1 - max_right_half` inside the 512-sample FFT buffer.
            let peak_idx_oct = FFT_SIZE - 1 - max_right_half;
            let mut kernels_conj_fft =
                vec![Complex::new(0.0_f32, 0.0_f32); BINS_PER_OCTAVE * FFT_SIZE];
            let mut buf64 = vec![Complex::new(0.0_f64, 0.0_f64); FFT_SIZE];

            for b in 0..BINS_PER_OCTAVE {
                let fk = Self::bin_frequency_hz(bin_offset + b);
                let nk = lengths[b];
                let rh = right_halves[b];
                let peak_local = (nk - 1) - rh;
                let start = peak_idx_oct.saturating_sub(peak_local);

                let win = build_window_weights(config.window, nk);
                let win_sum: f64 = win.iter().sum();
                // Factor 2.0 normalizes single-sided real sine amplitude A*cos(wt) -> magnitude A.
                let norm = 2.0 / win_sum.max(1e-12);

                buf64.fill(Complex::new(0.0, 0.0));
                for (i, &w_val) in win.iter().enumerate() {
                    let n = start + i;
                    if n < FFT_SIZE {
                        let rel = n as f64 - peak_idx_oct as f64;
                        let angle = 2.0 * PI * fk * rel / fs_oct;
                        let amp = w_val * norm;
                        buf64[n] = Complex::new(amp * angle.cos(), amp * angle.sin());
                    }
                }
                fft_f64.process(&mut buf64);

                // Parseval: sum_n x[n] * k*[n] = (1/N) * sum_m X[m] * K*[m]
                let inv_n = 1.0 / FFT_SIZE as f64;
                let row = &mut kernels_conj_fft[b * FFT_SIZE..(b + 1) * FFT_SIZE];
                for m in 0..FFT_SIZE {
                    let k_conj = buf64[m].conj() * inv_n;
                    row[m] = Complex::new(k_conj.re as f32, k_conj.im as f32);
                }
            }

            let iir_delay = HIIR7_STAGE_DELAY_SAMPLES * ((stride - 1) as f64);
            *raw_delay_slot = iir_delay + (max_right_half * stride) as f64;

            kernel_banks_vec.push(OctaveKernelBank {
                kernels_conj_fft,
                right_half_samples: max_right_half,
            });
        }

        let reference_delay = raw_delays.iter().copied().fold(0.0_f64, f64::max);

        let mut octave_sync_delays = [0_usize; NUM_OCTAVES];
        let mut rings_vec = Vec::with_capacity(NUM_OCTAVES);
        for oct in 0..NUM_OCTAVES {
            let stride = (1_usize << oct) as f64;
            let delay_oct = ((reference_delay - raw_delays[oct]) / stride)
                .round()
                .max(0.0) as usize;
            octave_sync_delays[oct] = delay_oct;
            rings_vec.push(SyncedRingBuffer::new(delay_oct));
        }

        let rings: [SyncedRingBuffer; NUM_OCTAVES] = rings_vec
            .try_into()
            .map_err(|_| FretCraftError::InvalidArgument("ring buffer count mismatch".into()))?;
        let kernel_banks: [OctaveKernelBank; NUM_OCTAVES] = kernel_banks_vec
            .try_into()
            .map_err(|_| FretCraftError::InvalidArgument("kernel bank count mismatch".into()))?;

        Ok(Self {
            config,
            fft,
            fft_scratch: vec![Complex::new(0.0_f32, 0.0_f32); scratch_len],
            fft_buf: [Complex::new(0.0_f32, 0.0_f32); FFT_SIZE],
            decimators: std::array::from_fn(|_| HiirDecimator7::new()),
            rings,
            kernel_banks,
            octave_sync_delays,
            theoretical_group_delay: reference_delay,
            hop_counter: 0,
            total_samples: 0,
        })
    }

    /// Returns the engine configuration.
    #[must_use]
    pub const fn config(&self) -> CqtConfig {
        self.config
    }

    /// Exact frequency of CQT bin `bin` (`0..144`, where bin `0` = `D2 ≈ 73.42 Hz`).
    #[must_use]
    pub fn bin_frequency_hz(bin: usize) -> f64 {
        F_MIN_D2_HZ * 2.0_f64.powf(bin as f64 / BINS_PER_OCTAVE as f64)
    }

    /// Theoretical aligned causal group delay across all 6 octaves, in native `22_050 Hz` samples.
    #[must_use]
    pub const fn theoretical_group_delay_samples(&self) -> f64 {
        self.theoretical_group_delay
    }

    /// Per-octave Synced Ring-Buffer delay (in each octave's decimated sample units).
    #[must_use]
    pub const fn octave_sync_delays(&self) -> [usize; NUM_OCTAVES] {
        self.octave_sync_delays
    }

    /// Per-octave kernel right-half distance from causal edge (in each octave's samples).
    #[must_use]
    pub fn octave_window_right_halves(&self) -> [usize; NUM_OCTAVES] {
        std::array::from_fn(|oct| self.kernel_banks[oct].right_half_samples)
    }

    /// Total native `22_050 Hz` samples ingested since creation or last [`Self::reset`].
    #[must_use]
    pub const fn total_samples(&self) -> u64 {
        self.total_samples
    }

    /// Resets all HIIR decimators, Synced Ring-Buffers, and hop counters.
    pub fn reset(&mut self) {
        for dec in &mut self.decimators {
            dec.reset();
        }
        for ring in &mut self.rings {
            ring.reset();
        }
        self.hop_counter = 0;
        self.total_samples = 0;
    }

    /// Pushes mono `22_050 Hz` samples and returns linear CQT magnitude frames emitted on each hop.
    pub fn push_linear_frames(&mut self, samples: &[f32]) -> Vec<[f32; NUM_CQT_BINS]> {
        let mut frames = Vec::with_capacity(samples.len() / self.config.hop_size + 1);
        for &s in samples {
            // Octave 0 ingests at native 22_050 Hz.
            self.rings[0].push(s);

            // Cascade through 5 HIIR order-7 half-band decimators into Octaves 1..5.
            let mut cur = f64::from(s);
            for oct in 0..(NUM_OCTAVES - 1) {
                if let Some(decimated) = self.decimators[oct].push_sample(cur) {
                    self.rings[oct + 1].push(decimated as f32);
                    cur = decimated;
                } else {
                    break;
                }
            }

            self.total_samples += 1;
            self.hop_counter += 1;
            if self.hop_counter == self.config.hop_size {
                self.hop_counter = 0;
                frames.push(self.compute_current_linear_frame());
            }
        }
        frames
    }

    /// Pushes mono `22_050 Hz` samples and returns raw `log1p` CQT frames (no fold normalization).
    pub fn push_log1p_frames(&mut self, samples: &[f32]) -> Vec<[f32; NUM_CQT_BINS]> {
        self.push_linear_frames(samples)
            .into_iter()
            .map(linear_to_log1p)
            .collect()
    }

    /// Resets state and computes linear CQT frames for a full batch buffer.
    pub fn compute_batch_linear(&mut self, samples: &[f32]) -> Vec<[f32; NUM_CQT_BINS]> {
        self.reset();
        self.push_linear_frames(samples)
    }

    /// Resets state and computes raw `log1p` CQT frames for a full batch buffer.
    pub fn compute_batch_log1p(&mut self, samples: &[f32]) -> Vec<[f32; NUM_CQT_BINS]> {
        self.reset();
        self.push_log1p_frames(samples)
    }

    fn compute_current_linear_frame(&mut self) -> [f32; NUM_CQT_BINS] {
        let mut mags = [0.0_f32; NUM_CQT_BINS];

        for oct in 0..NUM_OCTAVES {
            self.rings[oct].read_fft_window(&mut self.fft_buf);
            self.fft
                .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

            let bin_offset = (NUM_OCTAVES - 1 - oct) * BINS_PER_OCTAVE;
            let kernels = &self.kernel_banks[oct].kernels_conj_fft;

            for b in 0..BINS_PER_OCTAVE {
                let row = &kernels[b * FFT_SIZE..(b + 1) * FFT_SIZE];
                let mut acc_re = 0.0_f32;
                let mut acc_im = 0.0_f32;
                for (&x, &k) in self.fft_buf.iter().zip(row.iter()) {
                    acc_re += x.re * k.re - x.im * k.im;
                    acc_im += x.re * k.im + x.im * k.re;
                }
                mags[bin_offset + b] = acc_re.hypot(acc_im);
            }
        }

        mags
    }
}

/// Applies raw `ln(1 + x)` compression to a linear CQT magnitude frame.
#[inline]
#[must_use]
pub fn linear_to_log1p(linear: [f32; NUM_CQT_BINS]) -> [f32; NUM_CQT_BINS] {
    let mut out = [0.0_f32; NUM_CQT_BINS];
    for i in 0..NUM_CQT_BINS {
        out[i] = linear[i].max(0.0).ln_1p();
    }
    out
}

/// Returns the distance (in samples) from the window's peak to the causal right edge `nk - 1`.
fn window_right_half(window: CausalWindow, nk: usize) -> usize {
    let span = (nk - 1) as f64;
    match window {
        CausalWindow::SymHann => ((nk - 1) / 2).max(1),
        CausalWindow::AsymDualHann { rho } | CausalWindow::HybridAsymVqt { rho, .. } => {
            (rho * span).round().clamp(2.0, span - 2.0) as usize
        }
        CausalWindow::CausalGammatone { p, .. } => {
            (p * span).round().clamp(2.0, span - 2.0) as usize
        }
    }
}

/// Generates non-negative causal window weights of length `nk`, where index `nk - 1` is the
/// causal (newest) edge and index `0` is the oldest sample.
fn build_window_weights(window: CausalWindow, nk: usize) -> Vec<f64> {
    let mut w = vec![0.0_f64; nk];
    let last = (nk - 1) as f64;
    match window {
        CausalWindow::SymHann => {
            for (n, slot) in w.iter_mut().enumerate() {
                *slot = 0.5 * (1.0 - (2.0 * PI * n as f64 / last).cos());
            }
        }
        CausalWindow::AsymDualHann { rho } | CausalWindow::HybridAsymVqt { rho, .. } => {
            let n_r = window_right_half(CausalWindow::AsymDualHann { rho }, nk);
            let n_l = (nk - 1) - n_r;
            for (n, slot) in w.iter_mut().enumerate() {
                if n <= n_l {
                    *slot = 0.5 * (1.0 - (PI * n as f64 / n_l as f64).cos());
                } else {
                    *slot = 0.5 * (1.0 + (PI * (n - n_l) as f64 / n_r as f64).cos());
                }
            }
        }
        CausalWindow::CausalGammatone { m, p } => {
            // u = age from causal right edge (u = 0 at newest sample nk - 1, u = nk - 1 at oldest).
            // g(u) = (u / u_peak)^(m - 1) * exp((m - 1) * (1 - u / u_peak)) peaks at u = u_peak.
            let u_peak = window_right_half(CausalWindow::CausalGammatone { m, p }, nk) as f64;
            let order = f64::from(m - 1);
            for (n, slot) in w.iter_mut().enumerate() {
                let u = last - n as f64;
                if u <= 0.0 {
                    *slot = 0.0;
                } else {
                    let ratio = u / u_peak;
                    *slot = ratio.powf(order) * (order * (1.0 - ratio)).exp();
                }
            }
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_vqt_gamma_ge_3_hz() {
        for &bad_gamma in &[3.0, 3.0001, 5.0, 20.0, -0.5, f64::NAN, f64::INFINITY] {
            let cfg = CqtConfig {
                window: CausalWindow::HybridAsymVqt {
                    gamma_hz: bad_gamma,
                    rho: 0.25,
                },
                hop_size: HOP_SIZE,
            };
            assert!(
                matches!(CqtEngine::new(cfg), Err(FretCraftError::InvalidVqtGamma(_))),
                "expected InvalidVqtGamma for gamma={bad_gamma}"
            );
        }
        // gamma = 2.0 Hz must succeed
        let ok_cfg = CqtConfig {
            window: CausalWindow::hybrid_asym_vqt_default(),
            hop_size: HOP_SIZE,
        };
        assert!(CqtEngine::new(ok_cfg).is_ok());
    }

    #[test]
    fn hiir7_meets_80db_stopband_and_flat_passband() {
        // Active CQT passband before decimation reaches up to ~0.207 * Nyquist
        for step in 0..=40 {
            let f = 0.25 * (step as f64 / 40.0);
            let db = HiirDecimator7::frequency_response_db(f);
            assert!(
                db.abs() < 1e-4,
                "HIIR7 passband ripple too high at f={f}: {db} dB"
            );
        }
        // Stopband >= 0.725 * Nyquist must be <= -80 dB
        for step in 0..=55 {
            let f = 0.725 + 0.275 * (step as f64 / 55.0);
            let db = HiirDecimator7::frequency_response_db(f);
            assert!(
                db <= -80.0,
                "HIIR7 stopband attenuation violated at f={f}: {db} dB"
            );
        }
    }

    #[test]
    fn pure_guitar_sines_peak_at_exact_cqt_bins_all_windows() {
        // Guitar notes: D2 (bin 0), E2 (bin 4), A2 (bin 14), D3 (bin 24), E4 (bin 52), A4 (bin 62), D7 (bin 120)
        let test_notes: [(&str, usize, f64); 7] = [
            ("D2", 0, 73.416_191_979_351_88),
            ("E2", 4, 82.406_889_228_217_48),
            ("A2", 14, 110.0),
            ("D3", 24, 146.832_383_958_703_76),
            ("E4", 52, 329.627_556_912_869_9),
            ("A4", 62, 440.0),
            ("D7", 120, 2_349.318_143_339_26),
        ];

        let windows = [
            CausalWindow::sym_hann(),
            CausalWindow::asym_dual_hann_default(),
            CausalWindow::causal_gammatone_default(),
            CausalWindow::hybrid_asym_vqt_default(),
        ];

        let n_samples = 22_050; // 1.0 second
        for &win in &windows {
            let mut engine = CqtEngine::new(CqtConfig {
                window: win,
                hop_size: HOP_SIZE,
            })
            .expect("valid CQT config");

            for &(name, expected_bin, freq_hz) in &test_notes {
                let sig: Vec<f32> = (0..n_samples)
                    .map(|n| {
                        (2.0 * PI * freq_hz * n as f64 / f64::from(TARGET_SAMPLE_RATE)).sin() as f32
                    })
                    .collect();
                let frames = engine.compute_batch_log1p(&sig);
                // Inspect steady-state frame near end of 1s signal (past full group delay)
                let frame = frames.last().expect("at least one frame");
                let (peak_bin, &peak_val) = frame
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .expect("non-empty frame");
                assert_eq!(
                    peak_bin, expected_bin,
                    "window={win:?}, note={name} ({freq_hz:.2} Hz): expected bin {expected_bin}, got {peak_bin} (val={peak_val:.4})"
                );
                assert!(
                    peak_val > 0.5,
                    "window={win:?}, note={name}: expected strong log1p peak, got {peak_val}"
                );
            }
        }
    }

    #[test]
    fn impulse_response_group_delay_and_cross_octave_alignment() {
        let windows = [
            ("SymHann", CausalWindow::sym_hann()),
            ("AsymDualHann", CausalWindow::asym_dual_hann_default()),
            ("CausalGammatone", CausalWindow::causal_gammatone_default()),
            ("HybridAsymVqt", CausalWindow::hybrid_asym_vqt_default()),
        ];

        // Use fine hop=32 (~1.45 ms) to measure exact impulse arrival per octave
        let fine_hop = 32_usize;
        let n_imp = 8192_usize;
        let n_total = 22_050_usize;
        let mut impulse = vec![0.0_f32; n_total];
        impulse[n_imp] = 1.0;

        let mut measured_delays = Vec::new();
        for &(label, win) in &windows {
            let mut engine = CqtEngine::new(CqtConfig {
                window: win,
                hop_size: fine_hop,
            })
            .expect("fine hop engine");
            let theory = engine.theoretical_group_delay_samples();
            let frames = engine.compute_batch_linear(&impulse);

            // Check peak frame time for a representative bin in every octave (oct 0..5)
            let mut oct_peak_delays = [0.0_f64; NUM_OCTAVES];
            for (oct, delay_slot) in oct_peak_delays.iter_mut().enumerate() {
                let bin = (NUM_OCTAVES - 1 - oct) * BINS_PER_OCTAVE + 12; // middle bin of octave
                let (best_f, _) = frames
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1[bin].total_cmp(&b.1[bin]))
                    .expect("frames");
                let emit_sample = ((best_f + 1) * fine_hop) as f64;
                let measured_delay = emit_sample - n_imp as f64;
                *delay_slot = measured_delay;

                // Each octave must align with the theoretical group delay within <= 160 samples (~7.2 ms,
                // well within 1/6 of a 1024-sample hop!)
                let err = (measured_delay - theory).abs();
                assert!(
                    err <= 160.0,
                    "{label} oct={oct}: measured delay={measured_delay:.1} vs theory={theory:.1} (err={err:.1})"
                );
            }

            // Cross-octave spread must be small (< 200 native samples, < 0.2 hop)
            let min_d = oct_peak_delays
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let max_d = oct_peak_delays
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                max_d - min_d <= 200.0,
                "{label}: cross-octave misalignment too large: spread={:.1} samples ({oct_peak_delays:?})",
                max_d - min_d
            );
            measured_delays.push((label, theory));
        }

        // Verify theoretical latency ordering:
        // HybridAsymVqt (g=2Hz, rho=0.25) < AsymDualHann (rho=0.20) == CausalGammatone (p=0.20) < SymHann
        let d_sym = measured_delays[0].1;
        let d_dual = measured_delays[1].1;
        let d_gamma = measured_delays[2].1;
        let d_vqt = measured_delays[3].1;
        assert!(
            d_vqt < d_dual,
            "expected VQT delay {d_vqt} < DualHann {d_dual}"
        );
        assert!(
            (d_dual - d_gamma).abs() < 1.0,
            "expected DualHann ({d_dual}) == Gammatone ({d_gamma}) for rho=p=0.20"
        );
        assert!(
            d_dual < 0.5 * d_sym,
            "expected DualHann ({d_dual}) < 0.5 * SymHann ({d_sym})"
        );
    }
}
