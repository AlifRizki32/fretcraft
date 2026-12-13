//! Deterministic Sinc audio resampling built on `rubato::SincFixedIn` (`sinc_len = 64`).
//!
//! Supports `48_000 Hz -> 22_050 Hz`, `44_100 Hz -> 22_050 Hz`, and exact passthrough at
//! `22_050 Hz`. Maintains persistent filter and FIFO state so streaming with arbitrary chunk
//! boundaries (`1..4096` samples) matches batch processing bit-for-bit.

use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

use crate::{FretCraftError, TARGET_SAMPLE_RATE};

/// Fixed sinc kernel length locked by FretCraft v1.2 specification.
pub const SINC_LEN: usize = 64;
/// Default fixed input block size fed to `SincFixedIn`.
pub const DEFAULT_CHUNK_SIZE: usize = 512;
/// Minimum supported input audio sample rate in Hz (`RFC-0008`).
pub const MIN_INPUT_SAMPLE_RATE: u32 = 8_000;
/// Maximum supported input audio sample rate in Hz (`RFC-0008`).
pub const MAX_INPUT_SAMPLE_RATE: u32 = 192_000;
/// Sinc interpolation oversampling table factor.
const OVERSAMPLING_FACTOR: usize = 128;
/// Anti-aliasing low-pass cutoff relative to Nyquist.
const F_CUTOFF: f32 = 0.95;

/// Persistent mono resampler targeting [`TARGET_SAMPLE_RATE`] (`22_050 Hz`).
pub struct AudioResampler {
    input_sr: u32,
    chunk_size: usize,
    inner: Option<SincFixedIn<f32>>,
    pending: Vec<f32>,
    in_buf: Vec<Vec<f32>>,
    out_buf: Vec<Vec<f32>>,
}

impl AudioResampler {
    /// Creates a new resampler for any valid `input_sr` in `8_000..=192_000 Hz` (including
    /// `16_000`, `22_050`, `32_000`, `44_100`, `48_000`, `96_000 Hz`) using [`DEFAULT_CHUNK_SIZE`] (`512`).
    pub fn new(input_sr: u32) -> Result<Self, FretCraftError> {
        Self::with_chunk_size(input_sr, DEFAULT_CHUNK_SIZE)
    }

    /// Creates a new resampler with an explicit internal `SincFixedIn` chunk size.
    pub fn with_chunk_size(input_sr: u32, chunk_size: usize) -> Result<Self, FretCraftError> {
        if chunk_size == 0 {
            return Err(FretCraftError::InvalidArgument(
                "resampler chunk_size must be > 0".to_string(),
            ));
        }
        if !(MIN_INPUT_SAMPLE_RATE..=MAX_INPUT_SAMPLE_RATE).contains(&input_sr) {
            return Err(FretCraftError::UnsupportedSampleRate(input_sr));
        }
        if input_sr == TARGET_SAMPLE_RATE {
            Ok(Self {
                input_sr,
                chunk_size,
                inner: None,
                pending: Vec::new(),
                in_buf: Vec::new(),
                out_buf: Vec::new(),
            })
        } else {
            let inner = Self::build_sinc(input_sr, chunk_size)?;
            let out_buf = inner.output_buffer_allocate(true);
            let in_buf = vec![vec![0.0_f32; chunk_size]];
            Ok(Self {
                input_sr,
                chunk_size,
                inner: Some(inner),
                pending: Vec::with_capacity(chunk_size * 2),
                in_buf,
                out_buf,
            })
        }
    }

    fn build_sinc(input_sr: u32, chunk_size: usize) -> Result<SincFixedIn<f32>, FretCraftError> {
        let ratio = f64::from(TARGET_SAMPLE_RATE) / f64::from(input_sr);
        let params = SincInterpolationParameters {
            sinc_len: SINC_LEN,
            f_cutoff: F_CUTOFF,
            interpolation: SincInterpolationType::Cubic,
            oversampling_factor: OVERSAMPLING_FACTOR,
            window: WindowFunction::BlackmanHarris2,
        };
        SincFixedIn::<f32>::new(ratio, 1.0, params, chunk_size, 1)
            .map_err(|e| FretCraftError::Resampler(e.to_string()))
    }

    /// Input sample rate in Hz.
    #[must_use]
    pub fn input_sample_rate(&self) -> u32 {
        self.input_sr
    }

    /// Output sample rate in Hz (always `22_050`).
    #[must_use]
    pub fn output_sample_rate(&self) -> u32 {
        TARGET_SAMPLE_RATE
    }

    /// Internal `SincFixedIn` block size in input samples.
    #[must_use]
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Filter output delay reported by `rubato` (in output samples).
    #[must_use]
    pub fn output_delay(&self) -> usize {
        self.inner
            .as_ref()
            .map_or(0, rubato::Resampler::output_delay)
    }

    /// Pushes an arbitrary-length slice of mono input samples and returns all newly produced
    /// `22_050 Hz` output samples.
    pub fn push(&mut self, input: &[f32]) -> Result<Vec<f32>, FretCraftError> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        let Some(resampler) = self.inner.as_mut() else {
            return Ok(input.to_vec());
        };

        self.pending.extend_from_slice(input);
        let mut output = Vec::with_capacity(
            (self.pending.len() as f64 * f64::from(TARGET_SAMPLE_RATE) / f64::from(self.input_sr))
                as usize
                + 16,
        );

        let mut offset = 0;
        while self.pending.len() - offset >= self.chunk_size {
            self.in_buf[0].copy_from_slice(&self.pending[offset..offset + self.chunk_size]);
            let (_, out_len) = resampler
                .process_into_buffer(&self.in_buf, &mut self.out_buf, None)
                .map_err(|e| FretCraftError::Resampler(e.to_string()))?;
            output.extend_from_slice(&self.out_buf[0][..out_len]);
            offset += self.chunk_size;
        }
        if offset > 0 {
            self.pending.drain(0..offset);
        }

        Ok(output)
    }

    /// Flushes any remaining buffered input samples (< `chunk_size`) at end-of-stream.
    pub fn flush(&mut self) -> Result<Vec<f32>, FretCraftError> {
        let Some(resampler) = self.inner.as_mut() else {
            return Ok(Vec::new());
        };
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }
        let rem = std::mem::take(&mut self.pending);
        let expected_rem_out = (rem.len() as f64 * f64::from(TARGET_SAMPLE_RATE)
            / f64::from(self.input_sr))
        .round() as usize;
        let input_slices = [rem.as_slice()];
        let (_, out_len) = resampler
            .process_partial_into_buffer(Some(&input_slices), &mut self.out_buf, None)
            .map_err(|e| FretCraftError::Resampler(e.to_string()))?;
        let keep = expected_rem_out.min(out_len);
        Ok(self.out_buf[0][..keep].to_vec())
    }

    /// Resets internal filter delay lines and pending input FIFO cleanly.
    pub fn reset(&mut self) {
        self.pending.clear();
        if let Some(resampler) = self.inner.as_mut() {
            resampler.reset();
        }
    }
}

/// Convenience batch resampling helper (guaranteed identical to streaming `push` + `flush`).
pub fn resample_batch(input_sr: u32, input: &[f32]) -> Result<Vec<f32>, FretCraftError> {
    let mut resampler = AudioResampler::new(input_sr)?;
    let mut out = resampler.push(input)?;
    let tail = resampler.flush()?;
    out.extend_from_slice(&tail);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_out_of_range_sample_rates_and_accepts_arbitrary_browser_rates() {
        assert!(matches!(
            AudioResampler::new(0),
            Err(FretCraftError::UnsupportedSampleRate(0))
        ));
        assert!(matches!(
            AudioResampler::new(4_000),
            Err(FretCraftError::UnsupportedSampleRate(4_000))
        ));
        assert!(matches!(
            AudioResampler::new(384_000),
            Err(FretCraftError::UnsupportedSampleRate(384_000))
        ));
        for &sr in &[16_000_u32, 32_000, 44_100, 48_000, 96_000] {
            let sig: Vec<f32> = (0..sr as usize)
                .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32 / sr as f32)).sin())
                .collect();
            let out = resample_batch(sr, &sig).expect("arbitrary browser sample rate");
            let expected_len = (sr as f64 * f64::from(TARGET_SAMPLE_RATE) / f64::from(sr)) as usize;
            assert!(
                out.len().abs_diff(expected_len) <= 64,
                "sr={sr}: got len={} vs expected ~{}",
                out.len(),
                expected_len
            );
        }
    }

    #[test]
    fn passthrough_22050_is_exact() {
        let input: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.01).sin()).collect();
        let out = resample_batch(22_050, &input).expect("22050 passthrough");
        assert_eq!(input, out);
    }

    #[test]
    fn streaming_random_chunks_matches_batch_exact_48k_and_44k() {
        for &sr in &[48_000_u32, 44_100_u32] {
            let n = sr as usize; // 1 second
            let input: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                        + 0.3 * (2.0 * std::f32::consts::PI * 110.0 * t).sin()
                })
                .collect();

            let batch = resample_batch(sr, &input).expect("batch resample");

            // Deterministic pseudo-random chunks including 1, 58..61, and up to 4096
            let mut streamed = Vec::new();
            let mut r = AudioResampler::new(sr).expect("stream resampler");
            let pattern = [1_usize, 58, 59, 60, 61, 13, 333, 1024, 4096, 7, 199];
            let mut pos = 0;
            let mut pi = 0;
            while pos < input.len() {
                let len = pattern[pi % pattern.len()].min(input.len() - pos);
                streamed.extend(r.push(&input[pos..pos + len]).expect("push"));
                pos += len;
                pi += 1;
            }
            streamed.extend(r.flush().expect("flush"));

            assert_eq!(batch.len(), streamed.len());
            let max_diff = batch
                .iter()
                .zip(streamed.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "sr={sr}: expected bit-exact parity, got max_diff={max_diff}"
            );

            // Length should closely match expected resampled duration
            let expected_len = (n as f64 * f64::from(TARGET_SAMPLE_RATE) / f64::from(sr)) as usize;
            assert!(
                batch.len().abs_diff(expected_len) <= 32,
                "sr={sr}: unexpected length {} vs ~{}",
                batch.len(),
                expected_len
            );
        }
    }
}
