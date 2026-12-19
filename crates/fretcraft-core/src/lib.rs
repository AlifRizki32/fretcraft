//! `fretcraft-core` — Single deterministic Rust core for FretCraft v1.2.
//!
//! Contains pure-Rust implementations of:
//! - [`resample`]: Sinc resampling (`rubato::SincFixedIn`, `sinc_len = 64`)
//! - [`cqt`]: 6-octave D2–C#8 CQT (`6x FFT 512`, HIIR order-7 80 dB half-band decimator,
//!   Synced Ring-Buffer, 4 causal window variants, raw `log1p`)
//! - [`tuning`]: Polyphonic circular-statistics tuning tracker (`< 1.2 kHz`, EMA `T_half = 2.0 s`,
//!   `|z| > 0.55`, low spectral flux) + Lanczos-3 6-tap linear magnitude compensation
//! - [`stream`]: Streaming processor (`push(&[f32]) -> Vec<Frame>`) with batch-identical parity
//! - [`viterbi`]: 133-state factored chord vocabulary + conditioned Bass (13); Live forward +
//!   fixed-lag Viterbi & File Factored HSMM (`D_max = 64` + geometric tail `p_tail`)
//! - [`voicing`]: Multi-tuning algorithmic voicing generator, `chords-db` compatible EADGBE
//!   open anchors, 648 mm log-fret ergonomic cost, Sum/Minimax DP, Live Mic, & Smart Auto-Capo

pub mod cqt;
pub mod live_smoother;
pub mod noise_gate;
pub mod resample;
pub mod stream;
pub mod studio_decoder;
pub mod tuning;
pub mod two_stage;
pub mod viterbi;
pub mod voicing;

pub use studio_decoder::{decode_studio_song, StudioVocabMode};
pub use two_stage::{
    extract_cqt_chroma_12, TwoStageChordVerifier, TwoStageConfig, TwoStageDecision, TwoStageState,
};

use thiserror::Error;

/// Internal working sample rate for all DSP modules (Hz).
pub const TARGET_SAMPLE_RATE: u32 = 22_050;
/// Hop size at `TARGET_SAMPLE_RATE` (~46.44 ms).
pub const HOP_SIZE: usize = 1024;
/// Number of CQT octaves (`D2`..`C#8`).
pub const NUM_OCTAVES: usize = 6;
/// Bins per octave (quarter-tone resolution = 50 cents/bin).
pub const BINS_PER_OCTAVE: usize = 24;
/// Total number of CQT frequency bins (`6 * 24 = 144`).
pub const NUM_CQT_BINS: usize = NUM_OCTAVES * BINS_PER_OCTAVE;
/// Per-octave FFT size (`6x FFT 512`).
pub const FFT_SIZE: usize = 512;
/// Bin-0 frequency: MIDI 38 (`D2`, ~73.4162 Hz, `A4 = 440 Hz`).
pub const F_MIN_D2_HZ: f64 = 73.416_191_979_351_88;
/// Maximum allowed VQT `gamma` (exclusive): `gamma >= 3.0 Hz` is strictly forbidden.
pub const MAX_ALLOWED_VQT_GAMMA_HZ: f64 = 3.0;
/// Number of chromatic roots (`C`..`B`).
pub const NUM_ROOTS: usize = 12;
/// Number of chord qualities per root.
pub const NUM_QUALITIES: usize = 11;
/// Factored chord state space size (`12 * 11 + 1 = 133`).
pub const NUM_CHORD_STATES: usize = NUM_ROOTS * NUM_QUALITIES + 1;
/// Index of the `N` (No-Chord) state.
pub const NO_CHORD_STATE: usize = NUM_CHORD_STATES - 1;
/// Conditioned Bass class count (`12` pitch classes + `None`).
pub const NUM_BASS_CLASSES: usize = 13;
/// Guitar scale length in millimeters used for logarithmic fret distance computation.
pub const SCALE_LENGTH_MM: f32 = 648.0;

/// Unified error type for `fretcraft-core`.
#[derive(Debug, Error)]
pub enum FretCraftError {
    /// Input sample rate is outside the valid audio range (`8_000..=192_000 Hz`).
    #[error("unsupported input sample rate {0} Hz (supported range: 8000..=192000 Hz)")]
    UnsupportedSampleRate(u32),

    /// Resampler construction or processing error from `rubato`.
    #[error("resampler error: {0}")]
    Resampler(String),

    /// VQT `gamma` violates the hard v1.2 rule (`gamma < 3.0 Hz` and `>= 0.0`).
    #[error("invalid VQT gamma={0} Hz: must be finite, >= 0.0, and strictly < 3.0 Hz")]
    InvalidVqtGamma(f64),

    /// Invalid causal window parameter (`rho` or `p` or `m`).
    #[error("invalid window parameter: {0}")]
    InvalidWindowParameter(String),

    /// Invalid fixed-lag Viterbi `L_v` value.
    #[error("invalid Viterbi lag L_v={0}: allowed values are {{0, 1, 2, 4, 8}}")]
    InvalidViterbiLag(usize),

    /// Invalid HSMM configuration.
    #[error("invalid HSMM parameter: {0}")]
    InvalidHsmmConfig(String),

    /// Invalid state index or capo / tuning argument.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// JSON serialization/deserialization error (e.g. `chords-db` anchor schema).
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}
