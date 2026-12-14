//! Factored 133-state chord temporal decoder (`viterbi.rs`).
//!
//! Specification locked by FretCraft v1.2:
//! - State space: `133` factored states (`12 Root x 11 Quality + N`) + conditioned Bass (`13`
//!   classes: `12` pitch classes + `None`) decoded conditionally on the winning chord state.
//! - **Live mode** ([`LiveDecoder`]): forward filtering (tentative, low-latency + Top-2 hint)
//!   paired with fixed-lag Viterbi (`L_v ∈ {0, 1, 2, 4, 8}`, committed) and boundary-gated
//!   self-transition.
//! - **File mode** ([`FactoredHsmm`]): exact factored Hidden Semi-Markov Model in
//!   `O(T * (S^2 + S * D_max))` time with `D_max = 64` and exact geometric tail `p_tail` for
//!   durations `d > D_max`.

use serde::{Deserialize, Serialize};

use crate::{
    FretCraftError, NO_CHORD_STATE, NUM_BASS_CLASSES, NUM_CHORD_STATES, NUM_QUALITIES, NUM_ROOTS,
};

/// Canonical chromatic root names (`0..12`).
pub const ROOT_NAMES: [&str; NUM_ROOTS] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// Canonical 11 guitar chord qualities per root (`12 * 11 + N = 133` states, aligned with
/// `shared/chord_vocab.json` per RFC-0002).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ChordQuality {
    Maj = 0,
    Min = 1,
    Dom7 = 2,
    Maj7 = 3,
    Min7 = 4,
    Hdim7 = 5,
    Dim = 6,
    Aug = 7,
    Sus2 = 8,
    Sus4 = 9,
    Power5 = 10,
}

impl ChordQuality {
    /// All 11 chord qualities in canonical index order.
    pub const ALL: [Self; NUM_QUALITIES] = [
        Self::Maj,
        Self::Min,
        Self::Dom7,
        Self::Maj7,
        Self::Min7,
        Self::Hdim7,
        Self::Dim,
        Self::Aug,
        Self::Sus2,
        Self::Sus4,
        Self::Power5,
    ];

    /// Converts an index `0..11` to [`ChordQuality`].
    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Maj),
            1 => Some(Self::Min),
            2 => Some(Self::Dom7),
            3 => Some(Self::Maj7),
            4 => Some(Self::Min7),
            5 => Some(Self::Hdim7),
            6 => Some(Self::Dim),
            7 => Some(Self::Aug),
            8 => Some(Self::Sus2),
            9 => Some(Self::Sus4),
            10 => Some(Self::Power5),
            _ => None,
        }
    }

    /// Semitone intervals above root defining this chord quality.
    #[must_use]
    pub const fn intervals(self) -> &'static [u8] {
        match self {
            Self::Maj => &[0, 4, 7],
            Self::Min => &[0, 3, 7],
            Self::Dom7 => &[0, 4, 7, 10],
            Self::Maj7 => &[0, 4, 7, 11],
            Self::Min7 => &[0, 3, 7, 10],
            Self::Hdim7 => &[0, 3, 6, 10],
            Self::Dim => &[0, 3, 6],
            Self::Aug => &[0, 4, 8],
            Self::Sus2 => &[0, 2, 7],
            Self::Sus4 => &[0, 5, 7],
            Self::Power5 => &[0, 7],
        }
    }

    /// Required intervals (omitting optional 5th on non-altered 4-note voicings).
    #[must_use]
    pub const fn required_intervals(self) -> &'static [u8] {
        match self {
            Self::Maj => &[0, 4],
            Self::Min => &[0, 3],
            Self::Dom7 => &[0, 4, 10],
            Self::Maj7 => &[0, 4, 11],
            Self::Min7 => &[0, 3, 10],
            Self::Hdim7 => &[0, 3, 6, 10],
            Self::Dim => &[0, 3, 6],
            Self::Aug => &[0, 4, 8],
            Self::Sus2 => &[0, 2, 7],
            Self::Sus4 => &[0, 5, 7],
            Self::Power5 => &[0, 7],
        }
    }

    /// Compact human-readable quality suffix (`""`, `"m"`, `"7"`, `"m7b5"`, ...).
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Maj => "",
            Self::Min => "m",
            Self::Dom7 => "7",
            Self::Maj7 => "maj7",
            Self::Min7 => "m7",
            Self::Hdim7 => "m7b5",
            Self::Dim => "dim",
            Self::Aug => "aug",
            Self::Sus2 => "sus2",
            Self::Sus4 => "sus4",
            Self::Power5 => "5",
        }
    }

    /// Canonical Harte quality string matching `shared/chord_vocab.json`.
    #[must_use]
    pub const fn harte_quality(self) -> &'static str {
        match self {
            Self::Maj => "maj",
            Self::Min => "min",
            Self::Dom7 => "7",
            Self::Maj7 => "maj7",
            Self::Min7 => "min7",
            Self::Hdim7 => "hdim7",
            Self::Dim => "dim",
            Self::Aug => "aug",
            Self::Sus2 => "sus2",
            Self::Sus4 => "sus4",
            Self::Power5 => "5",
        }
    }
}

/// Encodes `(root, quality)` into a factored chord state index `0..132`.
#[must_use]
pub const fn encode_chord_state(root: u8, quality: ChordQuality) -> usize {
    (root as usize % NUM_ROOTS) * NUM_QUALITIES + (quality as usize)
}

/// Decodes a factored state index `0..133` into `Option<(root, quality)>` (`None` for `N`).
#[must_use]
pub const fn decode_chord_state(state: usize) -> Option<(u8, ChordQuality)> {
    if state >= NO_CHORD_STATE {
        return None;
    }
    let root = (state / NUM_QUALITIES) as u8;
    match ChordQuality::from_index(state % NUM_QUALITIES) {
        Some(q) => Some((root, q)),
        None => None,
    }
}

/// Decoded chord label combining a 133-state symbol with optional slash bass pitch class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChordLabel {
    /// State index in `0..133` (`132` = `N`).
    pub state: usize,
    /// Root pitch class (`0..12`, `C..B`), or `None` for `N`.
    pub root: Option<u8>,
    /// Quality, or `None` for `N`.
    pub quality: Option<ChordQuality>,
    /// Conditioned bass pitch class (`0..12`), or `None` for `N`.
    pub bass: Option<u8>,
}

impl ChordLabel {
    /// Builds a [`ChordLabel`] from a state index and optional bass pitch class.
    #[must_use]
    pub fn from_state(state: usize, bass: Option<u8>) -> Self {
        match decode_chord_state(state) {
            Some((root, quality)) => Self {
                state,
                root: Some(root),
                quality: Some(quality),
                bass: bass.map(|b| b % NUM_ROOTS as u8),
            },
            None => Self {
                state: NO_CHORD_STATE,
                root: None,
                quality: None,
                bass: None,
            },
        }
    }

    /// Formats as standard chord symbol (e.g. `"C"`, `"F#m"`, `"D/F#"`, `"N"`).
    #[must_use]
    pub fn to_symbol(self) -> String {
        let (Some(root), Some(quality)) = (self.root, self.quality) else {
            return "N".to_string();
        };
        let base = format!("{}{}", ROOT_NAMES[root as usize], quality.suffix());
        match self.bass {
            Some(b) if b != root => format!("{base}/{}", ROOT_NAMES[b as usize]),
            _ => base,
        }
    }
}

/// Vocabulary complexity modes for Live Mic chord decoding (`RFC-0009`).
///
/// Offline `File Studio` ([`FactoredHsmm`]) and `shared/chord_vocab.json` remain untouched (`133` states).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LiveVocabMode {
    /// `37`-state vocabulary: `Maj`, `Min`, `5` (Power Chord), `N` (slash bass disabled).
    Simple,
    /// `73`-state default vocabulary: `maj, min, 7, maj7, min7, 5`, `N` + octave-order verified slash.
    #[default]
    Standard,
    /// Full `133`-state vocabulary (`sus2, sus4, dim, aug, hdim7`) with calibrated Occam complexity penalty + verified slash.
    Pro,
}

impl LiveVocabMode {
    /// Parses vocabulary mode identifiers case-insensitively (`"simple"`, `"standard"`, `"pro"`).
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "simple" | "sederhana" | "37" => Self::Simple,
            "pro" | "full" | "133" => Self::Pro,
            _ => Self::Standard,
        }
    }

    /// Canonical lowercase identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Standard => "standard",
            Self::Pro => "pro",
        }
    }
}

/// Live-Mic conditioned Bass decoding (`RFC-0009`): enforces `Simple` no-slash, stricter
/// chord-tone/non-chord priors, and the `1.0x` Octave-Order low-CQT fundamental mask (`bins 0..66`).
#[must_use]
pub fn decode_conditioned_bass_live(
    state: usize,
    bass_log_probs: &[f32; NUM_BASS_CLASSES],
    vocab_mode: LiveVocabMode,
    slash_bass_allowed_by_root: &[u16; NUM_ROOTS],
) -> Option<u8> {
    let (root, quality) = decode_chord_state(state)?;
    if vocab_mode == LiveVocabMode::Simple {
        return Some(root);
    }
    let intervals = quality.intervals();
    let allowed_mask = slash_bass_allowed_by_root[usize::from(root)];
    let (chord_tone_prior, non_chord_prior) = match vocab_mode {
        LiveVocabMode::Simple => (-100.0_f64, -100.0_f64),
        LiveVocabMode::Standard => (-0.22_f64, -2.60_f64),
        LiveVocabMode::Pro => (-0.20_f64, -2.20_f64),
    };

    let mut best_class = root as usize;
    let mut best_score = f64::NEG_INFINITY;

    for (cls, &lp) in bass_log_probs.iter().enumerate() {
        let prior = if cls == NUM_ROOTS {
            -0.30_f64
        } else {
            let bass_pc = cls as u8;
            let rel = (bass_pc + NUM_ROOTS as u8 - root) % NUM_ROOTS as u8;
            if rel == 0 {
                0.0_f64
            } else if (allowed_mask & (1_u16 << bass_pc)) == 0 {
                // Rejected by 1.0x Octave-Order fundamental guard (bass peak not below Root)
                continue;
            } else if intervals.contains(&rel) {
                chord_tone_prior
            } else {
                non_chord_prior
            }
        };
        let score = f64::from(lp) + prior;
        if score > best_score {
            best_score = score;
            best_class = cls;
        }
    }

    if best_class == NUM_ROOTS {
        Some(root)
    } else {
        Some(best_class as u8)
    }
}

/// Decodes the 13-class Bass head conditionally on the winning 133-state chord.
///
/// Class `0..12` correspond to pitch classes `C..B`, and class `12` represents `None/No-Bass`.
/// When `state == NO_CHORD_STATE`, always returns `None`. Otherwise applies a structured harmonic
/// prior (root > chord-tone inversion > non-chord slash bass) so clean slash chords are preserved
/// without noisy off-key bass flips.
#[must_use]
pub fn decode_conditioned_bass(
    state: usize,
    bass_log_probs: &[f32; NUM_BASS_CLASSES],
) -> Option<u8> {
    let (root, quality) = decode_chord_state(state)?;
    let intervals = quality.intervals();

    let mut best_class = root as usize;
    let mut best_score = f64::NEG_INFINITY;

    for (cls, &lp) in bass_log_probs.iter().enumerate() {
        let prior = if cls == NUM_ROOTS {
            // Class 12 ("no explicit slash bass") defaults gently toward root.
            -0.30_f64
        } else {
            let rel = (cls as u8 + NUM_ROOTS as u8 - root) % NUM_ROOTS as u8;
            if rel == 0 {
                0.0_f64
            } else if intervals.contains(&rel) {
                -0.60_f64
            } else {
                -2.20_f64
            }
        };
        let score = f64::from(lp) + prior;
        if score > best_score {
            best_score = score;
            best_class = cls;
        }
    }

    if best_class == NUM_ROOTS {
        Some(root)
    } else {
        Some(best_class as u8)
    }
}

/// Per-frame neural network emissions consumed by [`LiveDecoder`] and [`FactoredHsmm`].
#[derive(Debug, Clone)]
pub struct FrameEmission {
    /// Log-probabilities (or calibrated logits) over the 133 chord states.
    pub chord_log_probs: [f32; NUM_CHORD_STATES],
    /// Log-probabilities over the 13 bass classes (`0..12` + `None`).
    pub bass_log_probs: [f32; NUM_BASS_CLASSES],
    /// Chord-change boundary probability `b_t ∈ [0.0, 1.0]`.
    pub boundary_prob: f32,
}

/// Configuration for [`LiveDecoder`] (forward filtering + fixed-lag Viterbi).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LiveDecoderConfig {
    /// Fixed Viterbi lookahead lag `L_v` in frames. Allowed values: `{0, 1, 2, 4, 8}`.
    pub lag: usize,
    /// Minimum self-transition probability when `boundary_prob == 1.0` (default `0.20`).
    pub self_transition_min: f64,
    /// Maximum self-transition probability when `boundary_prob == 0.0` (default `0.97`).
    pub self_transition_max: f64,
}

impl Default for LiveDecoderConfig {
    fn default() -> Self {
        Self {
            lag: 2,
            self_transition_min: 0.20,
            self_transition_max: 0.97,
        }
    }
}

/// Single committed chord frame produced by fixed-lag Viterbi.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommittedFrame {
    /// Zero-based index of the committed frame (`<= current_frame - lag`).
    pub frame_index: usize,
    /// Committed chord + conditioned bass label.
    pub chord: ChordLabel,
}

/// Output emitted for each live audio frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LiveFrameDecision {
    /// Current live frame index.
    pub frame_index: usize,
    /// Low-latency tentative chord from forward filtering.
    pub tentative: ChordLabel,
    /// Forward-filtered posterior probability of `tentative`.
    pub tentative_confidence: f32,
    /// Second-best candidate chord and its posterior probability (Top-2 UI hint).
    pub top2_hint: (ChordLabel, f32),
    /// Newly committed frame (`frame_index - lag`) once lookahead buffer fills.
    pub committed: Option<CommittedFrame>,
}

/// Allowed fixed-lag Viterbi `L_v` values locked by FretCraft v1.2.
pub const ALLOWED_VITERBI_LAGS: [usize; 5] = [0, 1, 2, 4, 8];

/// Live-mode `N`-prior balancing, soft emission clamping (`RFC-0006`), and
/// boundary-coupled sticky self-transition stabilization (`RFC-0007`).
///
/// Compensates for GuitarSet having `0.0 s` of No-Chord (`N`) frames and suppresses
/// stray ghost-chord flips while leaving offline P1/P2/P3 evaluation untouched.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LiveGatingOptions {
    /// Whether the upstream adaptive RMS + Log-HPS gate is open for this frame.
    pub gate_open: bool,
    /// Minimum forward posterior confidence required for a non-`N` tentative/committed chord.
    pub min_chord_confidence: f32,
    /// Healthy live transition floor from any active chord into `N` (default `0.06`).
    pub live_no_chord_entry_prob: f64,
    /// Live self-transition probability for remaining in `N` (default `0.94`).
    pub live_no_chord_stay_prob: f64,
    /// Soft emission clamping boost (in nats) applied to state `N` when `gate_open == false`.
    pub closed_gate_n_boost: f32,
    /// Boundary-coupled sticky self-transition bonus in nats (`RFC-0007`, default `0.0`).
    pub stay_bias: f64,
    /// Boundary probability knee above which `stay_bias` releases rapidly (`RFC-0007`, default `0.38`).
    pub boundary_release_threshold: f32,
    /// Hierarchical Live Mic chord vocabulary granularity (`Simple` / `Standard` / `Pro`, `RFC-0009`).
    pub vocab_mode: LiveVocabMode,
    /// Bitmask (`1 << root`) of roots whose `+11` st energy stems from Major-3rd 3rd-harmonic overtone (`RFC-0009`).
    pub maj7_overtone_mask: u16,
    /// Per-root bitmask (`1 << bass_pc`) of Octave-Order verified bass pitch classes (`RFC-0009`).
    pub slash_bass_allowed_by_root: [u16; NUM_ROOTS],
}

impl Default for LiveGatingOptions {
    fn default() -> Self {
        Self {
            gate_open: true,
            min_chord_confidence: 0.36,
            live_no_chord_entry_prob: 0.06,
            live_no_chord_stay_prob: 0.94,
            closed_gate_n_boost: 6.0,
            stay_bias: 0.0,
            boundary_release_threshold: 0.38,
            vocab_mode: LiveVocabMode::Standard,
            maj7_overtone_mask: 0,
            slash_bass_allowed_by_root: [0x0FFF; NUM_ROOTS],
        }
    }
}

/// Real-time dual-path chord decoder: forward filtering (tentative) + fixed-lag Viterbi
/// (committed) with boundary-gated self-transition.
#[derive(Debug, Clone)]
pub struct LiveDecoder {
    config: LiveDecoderConfig,
    /// Normalized log forward beliefs `alpha_t(s)` (`sum exp(alpha) == 1`).
    alpha: [f64; NUM_CHORD_STATES],
    /// Viterbi path scores `v_t(s)` (shifted by max each step to avoid overflow).
    viterbi: [f64; NUM_CHORD_STATES],
    /// Backpointer history for fixed-lag traceback (stores `lag + 1` frames).
    backpointers: Vec<[u16; NUM_CHORD_STATES]>,
    /// Bass log-prob ring matching pending uncommitted frames.
    pending_bass: Vec<[f32; NUM_BASS_CLASSES]>,
    /// Per-root Octave-Order slash allowance masks aligned with pending frames.
    pending_slash_masks: Vec<[u16; NUM_ROOTS]>,
    /// Short causal EMA (`alpha = 0.45`) over live `bass_log_probs` (`RFC-0009`).
    live_bass_ema: [f32; NUM_BASS_CLASSES],
    live_bass_ema_init: bool,
    /// Pending frame indices awaiting commit.
    pending_indices: Vec<usize>,
    /// Number of ingested frames so far.
    frame_count: usize,
}

impl LiveDecoder {
    /// Creates a new [`LiveDecoder`], validating `L_v ∈ {0, 1, 2, 4, 8}`.
    pub fn new(config: LiveDecoderConfig) -> Result<Self, FretCraftError> {
        if !ALLOWED_VITERBI_LAGS.contains(&config.lag) {
            return Err(FretCraftError::InvalidViterbiLag(config.lag));
        }
        if !(0.0..1.0).contains(&config.self_transition_min)
            || !(0.0..1.0).contains(&config.self_transition_max)
            || config.self_transition_min > config.self_transition_max
        {
            return Err(FretCraftError::InvalidArgument(
                "self_transition_min/max must satisfy 0 < min <= max < 1".to_string(),
            ));
        }
        let uniform = -(NUM_CHORD_STATES as f64).ln();
        Ok(Self {
            config,
            alpha: [uniform; NUM_CHORD_STATES],
            viterbi: [uniform; NUM_CHORD_STATES],
            backpointers: Vec::with_capacity(config.lag + 2),
            pending_bass: Vec::with_capacity(config.lag + 2),
            pending_slash_masks: Vec::with_capacity(config.lag + 2),
            live_bass_ema: [0.0; NUM_BASS_CLASSES],
            live_bass_ema_init: false,
            pending_indices: Vec::with_capacity(config.lag + 2),
            frame_count: 0,
        })
    }

    /// Returns the decoder configuration.
    #[must_use]
    pub const fn config(&self) -> LiveDecoderConfig {
        self.config
    }

    /// Resets forward beliefs, Viterbi scores, and lookahead buffers.
    pub fn reset(&mut self) {
        let uniform = -(NUM_CHORD_STATES as f64).ln();
        self.alpha = [uniform; NUM_CHORD_STATES];
        self.viterbi = [uniform; NUM_CHORD_STATES];
        self.backpointers.clear();
        self.pending_bass.clear();
        self.pending_slash_masks.clear();
        self.live_bass_ema = [0.0; NUM_BASS_CLASSES];
        self.live_bass_ema_init = false;
        self.pending_indices.clear();
        self.frame_count = 0;
    }

    /// Ingests one frame emission and produces tentative forward-filtered output plus an optional
    /// committed fixed-lag Viterbi frame.
    pub fn step(&mut self, emission: &FrameEmission) -> LiveFrameDecision {
        let frame_idx = self.frame_count;
        let b = f64::from(emission.boundary_prob.clamp(0.0, 1.0));
        let p_self = self.config.self_transition_min
            + (self.config.self_transition_max - self.config.self_transition_min) * (1.0 - b);
        let log_self = p_self.ln();
        let log_switch = ((1.0 - p_self) / (NUM_CHORD_STATES - 1) as f64).ln();

        let mut next_alpha = [0.0_f64; NUM_CHORD_STATES];
        let mut next_vit = [0.0_f64; NUM_CHORD_STATES];
        let mut bp = [0_u16; NUM_CHORD_STATES];

        if frame_idx == 0 {
            let log_prior = -(NUM_CHORD_STATES as f64).ln();
            for s in 0..NUM_CHORD_STATES {
                let e = f64::from(emission.chord_log_probs[s]);
                next_alpha[s] = log_prior + e;
                next_vit[s] = log_prior + e;
                bp[s] = s as u16;
            }
        } else {
            // O(S) exact log-sum-exp and max-over-other optimization for boundary-gated transitions:
            // For forward: sum_{s' != s} exp(alpha[s']) = sum_all - exp(alpha[s]).
            let max_a = self.alpha.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum_exp_a: f64 = self.alpha.iter().map(|&a| (a - max_a).exp()).sum();

            // For Viterbi: track top-1 and top-2 previous states so max_{s' != s} is exact in O(1)!
            let (mut best1_s, mut best1_v) = (0_usize, f64::NEG_INFINITY);
            let (mut best2_s, mut best2_v) = (1_usize, f64::NEG_INFINITY);
            for (s, &v) in self.viterbi.iter().enumerate() {
                if v > best1_v {
                    best2_s = best1_s;
                    best2_v = best1_v;
                    best1_s = s;
                    best1_v = v;
                } else if v > best2_v {
                    best2_s = s;
                    best2_v = v;
                }
            }

            for s in 0..NUM_CHORD_STATES {
                let e = f64::from(emission.chord_log_probs[s]);

                // Forward update: log(p_self * exp(a[s]) + p_switch * sum_{s' != s} exp(a[s']))
                let exp_self = (self.alpha[s] - max_a).exp();
                let exp_other = (sum_exp_a - exp_self).max(0.0);
                let lse_self = max_a + (self.alpha[s] - max_a) + log_self;
                let lse_other = if exp_other > 0.0 {
                    max_a + exp_other.ln() + log_switch
                } else {
                    f64::NEG_INFINITY
                };
                next_alpha[s] = e + log_add_exp(lse_self, lse_other);

                // Viterbi update: max(v[s] + log_self, max_{s' != s} v[s'] + log_switch)
                let stay_score = self.viterbi[s] + log_self;
                let (other_s, other_v) = if s == best1_s {
                    (best2_s, best2_v)
                } else {
                    (best1_s, best1_v)
                };
                let switch_score = other_v + log_switch;
                if stay_score >= switch_score {
                    next_vit[s] = e + stay_score;
                    bp[s] = s as u16;
                } else {
                    next_vit[s] = e + switch_score;
                    bp[s] = other_s as u16;
                }
            }
        }

        // Normalize forward log-beliefs so exp(alpha) sums to 1.0, and shift Viterbi for stability.
        let lse_alpha = log_sum_exp(&next_alpha);
        for a in &mut next_alpha {
            *a -= lse_alpha;
        }
        let max_v = next_vit.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for v in &mut next_vit {
            *v -= max_v;
        }

        self.alpha = next_alpha;
        self.viterbi = next_vit;
        self.frame_count += 1;

        // Top-1 and Top-2 tentative candidates from forward filtering.
        let (mut top1_s, mut top1_a) = (0_usize, f64::NEG_INFINITY);
        let (mut top2_s, mut top2_a) = (1_usize, f64::NEG_INFINITY);
        for (s, &a) in self.alpha.iter().enumerate() {
            if a > top1_a {
                top2_s = top1_s;
                top2_a = top1_a;
                top1_s = s;
                top1_a = a;
            } else if a > top2_a {
                top2_s = s;
                top2_a = a;
            }
        }
        let tent_bass = decode_conditioned_bass(top1_s, &emission.bass_log_probs);
        let top2_bass = decode_conditioned_bass(top2_s, &emission.bass_log_probs);
        let tentative = ChordLabel::from_state(top1_s, tent_bass);
        let top2_hint = (
            ChordLabel::from_state(top2_s, top2_bass),
            top2_a.exp() as f32,
        );

        // Push lookahead history and commit frame `frame_idx - lag` once `len > lag`.
        self.backpointers.push(bp);
        self.pending_bass.push(emission.bass_log_probs);
        self.pending_slash_masks.push([0x0FFF; NUM_ROOTS]);
        self.pending_indices.push(frame_idx);

        let committed = if self.pending_indices.len() > self.config.lag {
            let mut cur_s = argmax_f64(&self.viterbi);
            // Walk backward `lag` transitions from newest frame to the oldest pending frame.
            for step_back in 0..self.config.lag {
                let bp_idx = self.backpointers.len() - 1 - step_back;
                cur_s = usize::from(self.backpointers[bp_idx][cur_s]);
            }
            let commit_idx = self.pending_indices.remove(0);
            let commit_bass_lp = self.pending_bass.remove(0);
            let _ = self.pending_slash_masks.remove(0);
            self.backpointers.remove(0);
            let commit_bass = decode_conditioned_bass(cur_s, &commit_bass_lp);
            Some(CommittedFrame {
                frame_index: commit_idx,
                chord: ChordLabel::from_state(cur_s, commit_bass),
            })
        } else {
            None
        };

        LiveFrameDecision {
            frame_index: frame_idx,
            tentative,
            tentative_confidence: top1_a.exp() as f32,
            top2_hint,
            committed,
        }
    }

    /// Live-Mic hierarchical gated decoding step (`RFC-0006` + `RFC-0007` + `RFC-0009`):
    /// - Performs pre-Viterbi Root-Family pooling & calibrated Occam complexity penalty according to
    ///   `opts.vocab_mode` (`Simple` 37 / `Standard` 73 / `Pro` 133) + overtone-aware `maj7` check,
    /// - Smooths `bass_log_probs` (`alpha = 0.45`) and enforces Octave-Order low-CQT slash guards,
    /// - Leaves [`LiveDecoder::step`] and [`FactoredHsmm`] bit-for-bit untouched.
    pub fn step_live_gated(
        &mut self,
        emission: &FrameEmission,
        opts: &LiveGatingOptions,
    ) -> LiveFrameDecision {
        // 0. Causal short EMA (`alpha = 0.45`) on live bass emissions (`RFC-0009`).
        let smoothed_bass_lp = if !self.live_bass_ema_init {
            self.live_bass_ema = emission.bass_log_probs;
            self.live_bass_ema_init = true;
            self.live_bass_ema
        } else {
            for (slot, &cur) in self
                .live_bass_ema
                .iter_mut()
                .zip(emission.bass_log_probs.iter())
            {
                *slot = 0.55 * *slot + 0.45 * cur;
            }
            self.live_bass_ema
        };

        // 1. Hierarchical family marginalization + Occam penalty (gate open) or soft N-clamping (gate closed).
        let mut clamped_lp = emission.chord_log_probs;
        let min_conf = opts.min_chord_confidence.clamp(0.0, 0.95);
        let mut strongest_root_mass = 0.0_f64;
        let mut root_masses = [0.0_f64; NUM_ROOTS];
        let mut p_n_raw = 0.0_f64;

        let eff_boundary = if opts.gate_open {
            let max_in = emission
                .chord_log_probs
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut probs = [0.0_f64; NUM_CHORD_STATES];
            let mut sum_p = 0.0_f64;
            for (s, &lp) in emission.chord_log_probs.iter().enumerate() {
                let p = (f64::from(lp - max_in)).exp();
                probs[s] = p;
                sum_p += p;
            }
            let inv_sum = 1.0 / sum_p.max(1e-12);
            for p in &mut probs {
                *p *= inv_sum;
            }
            p_n_raw = probs[NO_CHORD_STATE];

            let mut hier_lin = [1e-13_f64; NUM_CHORD_STATES];
            for (r, root_mass_slot) in root_masses.iter_mut().enumerate().take(NUM_ROOTS) {
                let base = r * NUM_QUALITIES;
                let mut p_root = 0.0_f64;
                for q in 0..NUM_QUALITIES {
                    p_root += probs[base + q];
                }
                *root_mass_slot = p_root;
                if p_root > strongest_root_mass {
                    strongest_root_mass = p_root;
                }

                let p_maj = probs[base];
                let p_min = probs[base + 1];
                let p_7 = probs[base + 2];
                let p_maj7 = probs[base + 3];
                let p_min7 = probs[base + 4];
                let p_hdim7 = probs[base + 5];
                let p_dim = probs[base + 6];
                let p_aug = probs[base + 7];
                let p_sus2 = probs[base + 8];
                let p_sus4 = probs[base + 9];
                let p_5 = probs[base + 10];
                let maj7_overtone = (opts.maj7_overtone_mask & (1_u16 << r)) != 0;

                let mut w = [0.0_f64; NUM_QUALITIES];
                match opts.vocab_mode {
                    LiveVocabMode::Simple => {
                        w[0] = p_maj + p_7 + p_maj7 + p_aug + p_sus2 + p_sus4;
                        w[1] = p_min + p_min7 + p_hdim7 + p_dim;
                        w[10] = p_5;
                    }
                    LiveVocabMode::Standard => {
                        w[0] = p_maj + p_aug + 0.35 * (p_sus2 + p_sus4);
                        w[1] = p_min + p_hdim7 + p_dim;
                        w[2] = p_7 * (-0.42_f64).exp();
                        let m7_pen: f64 = if maj7_overtone { 0.42 + 0.65 } else { 0.42 };
                        w[3] = p_maj7 * (-m7_pen).exp();
                        w[4] = p_min7 * (-0.42_f64).exp();
                        w[10] = p_5;
                    }
                    LiveVocabMode::Pro => {
                        w[0] = p_maj;
                        w[1] = p_min;
                        w[2] = p_7 * (-0.25_f64).exp();
                        let m7_pen: f64 = if maj7_overtone { 0.25 + 0.55 } else { 0.25 };
                        w[3] = p_maj7 * (-m7_pen).exp();
                        w[4] = p_min7 * (-0.25_f64).exp();
                        let ext_pen = (-1.05_f64).exp();
                        w[5] = p_hdim7 * ext_pen;
                        w[6] = p_dim * ext_pen;
                        w[7] = p_aug * ext_pen;
                        w[8] = p_sus2 * ext_pen;
                        w[9] = p_sus4 * ext_pen;
                        w[10] = p_5;
                    }
                }

                let w_sum: f64 = w.iter().sum();
                let w_max = w.iter().copied().fold(0.0_f64, f64::max);
                if w_max > 1e-12 && w_sum > 1e-12 {
                    let peak_scale = p_root * (w_max / w_sum).powf(0.20);
                    let confidence_attenuation = if p_root < f64::from(min_conf) {
                        (p_root / f64::from(min_conf).max(1e-3)).clamp(0.15, 1.0)
                    } else {
                        1.0
                    };
                    for q in 0..NUM_QUALITIES {
                        if w[q] > 0.0 {
                            hier_lin[base + q] =
                                (peak_scale * confidence_attenuation * (w[q] / w_max)).max(1e-13);
                        }
                    }
                }
            }
            let open_gate_n_floor = min_conf * 0.55;
            let sub_conf_boost = if (strongest_root_mass as f32) < open_gate_n_floor {
                p_n_raw.max(0.65)
            } else {
                p_n_raw
            };
            hier_lin[NO_CHORD_STATE] = sub_conf_boost.max(1e-12);

            let mut tmp64 = [0.0_f64; NUM_CHORD_STATES];
            for (s, &lv) in hier_lin.iter().enumerate() {
                tmp64[s] = lv.max(1e-13).ln();
            }
            let lse = log_sum_exp(&tmp64);
            for (s, lp) in clamped_lp.iter_mut().enumerate() {
                *lp = (tmp64[s] - lse) as f32;
            }
            emission.boundary_prob.clamp(0.0, 1.0)
        } else {
            let boost = opts.closed_gate_n_boost.clamp(1.0, 14.0);
            for (s, lp) in clamped_lp.iter_mut().enumerate() {
                if s == NO_CHORD_STATE {
                    *lp = 0.0;
                } else {
                    *lp = (*lp - boost).min(-boost);
                }
            }
            let mut tmp64 = [0.0_f64; NUM_CHORD_STATES];
            for (i, &v) in clamped_lp.iter().enumerate() {
                tmp64[i] = f64::from(v);
            }
            let lse = log_sum_exp(&tmp64);
            for (i, lp) in clamped_lp.iter_mut().enumerate() {
                *lp = (tmp64[i] - lse) as f32;
            }
            // Lift boundary gate so Viterbi drops promptly from stale chord -> N.
            emission.boundary_prob.clamp(0.0, 1.0).max(0.85)
        };

        // 2. Apply healthy live N-state transition balance in forward + Viterbi recurrences (`RFC-0009`:
        // no forced `.min(0.38)` override; release N stickiness proportionally only when an active
        // harmonic chord above `min_chord_confidence` opens the gate).
        let frame_idx = self.frame_count;
        let b = f64::from(eff_boundary);
        let p_self = self.config.self_transition_min
            + (self.config.self_transition_max - self.config.self_transition_min) * (1.0 - b);
        let p_n_entry = opts.live_no_chord_entry_prob.clamp(0.005, 0.45);
        let base_n_stay = opts.live_no_chord_stay_prob.clamp(0.10, 0.98);
        let chord_ready = opts.gate_open
            && (strongest_root_mass as f32) >= min_conf
            && strongest_root_mass > p_n_raw;
        let p_n_stay = if chord_ready {
            (base_n_stay * (1.0 - 0.50 * b)).clamp(0.25, 0.98)
        } else {
            base_n_stay
        };

        let p_chord_self = (p_self * (1.0 - p_n_entry)).clamp(0.05, 0.98);
        let p_chord_switch_alpha = ((1.0 - p_chord_self - p_n_entry) / 11.0).max(1e-7);
        let p_n_exit = if chord_ready {
            ((1.0 - p_n_stay).max(p_n_entry) / 1.5).clamp(1e-5, 0.75)
        } else {
            ((1.0 - p_n_stay) / (NUM_CHORD_STATES - 1) as f64).max(1e-7)
        };

        let log_chord_self = p_chord_self.ln();
        let log_chord_switch_alpha = p_chord_switch_alpha.ln();
        let log_to_n = p_n_entry.ln();
        let log_n_stay = p_n_stay.ln();
        let log_from_n = p_n_exit.ln();

        // Lapis 2 (`RFC-0007`): boundary-coupled sticky bonus (strong when boundary is low,
        // proportionally relaxed as `boundary_prob` climbs past `boundary_release_threshold`).
        let effective_stay_bonus = if opts.gate_open && opts.stay_bias > 0.0 {
            let thr = f64::from(opts.boundary_release_threshold.clamp(0.05, 0.90));
            let stickiness = if b < thr {
                1.0 - 0.35 * (b / thr)
            } else {
                0.65 * (1.0 - ((b - thr) / (1.0 - thr)).clamp(0.0, 1.0))
            };
            opts.stay_bias.clamp(0.0, 6.0) * stickiness
        } else {
            0.0
        };

        let mut next_alpha = [0.0_f64; NUM_CHORD_STATES];
        let mut next_vit = [0.0_f64; NUM_CHORD_STATES];
        let mut bp = [0_u16; NUM_CHORD_STATES];

        if frame_idx == 0 {
            let log_prior = -(NUM_CHORD_STATES as f64).ln();
            for s in 0..NUM_CHORD_STATES {
                let e = f64::from(clamped_lp[s]);
                next_alpha[s] = log_prior + e;
                next_vit[s] = log_prior + e;
                bp[s] = s as u16;
            }
        } else {
            let max_a = self.alpha.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum_exp_chords = 0.0_f64;
            for &a in &self.alpha[..NO_CHORD_STATE] {
                sum_exp_chords += (a - max_a).exp();
            }
            let alpha_n = self.alpha[NO_CHORD_STATE];

            let (mut best1_s, mut best1_v) = (0_usize, f64::NEG_INFINITY);
            let (mut best2_s, mut best2_v) = (1_usize, f64::NEG_INFINITY);
            for (s, &v) in self.viterbi[..NO_CHORD_STATE].iter().enumerate() {
                if v > best1_v {
                    best2_s = best1_s;
                    best2_v = best1_v;
                    best1_s = s;
                    best1_v = v;
                } else if v > best2_v {
                    best2_s = s;
                    best2_v = v;
                }
            }
            let vit_n = self.viterbi[NO_CHORD_STATE];

            let prev_best_root_mass = if best1_s < NO_CHORD_STATE {
                root_masses[best1_s / NUM_QUALITIES]
            } else {
                p_n_raw
            };
            let decisive_root_change =
                opts.gate_open && strongest_root_mass > prev_best_root_mass + 0.35;
            let switch_div = if decisive_root_change {
                2.0
            } else if b > 0.25 {
                131.0 - 120.0 * ((b - 0.25) / 0.40).clamp(0.0, 1.0)
            } else {
                (NUM_CHORD_STATES - 2) as f64
            };
            let log_chord_switch_vit_eff = ((1.0 - p_chord_self - p_n_entry) / switch_div)
                .max(1e-7)
                .ln();

            for s in 0..NO_CHORD_STATE {
                let e = f64::from(clamped_lp[s]);
                let exp_self = (self.alpha[s] - max_a).exp();
                let exp_other_chords = (sum_exp_chords - exp_self).max(0.0);

                let a_stay = self.alpha[s] + log_chord_self;
                let a_other = if exp_other_chords > 0.0 {
                    max_a + exp_other_chords.ln() + log_chord_switch_alpha
                } else {
                    f64::NEG_INFINITY
                };
                let a_from_n = alpha_n + log_from_n;
                next_alpha[s] = e + log_add_exp(log_add_exp(a_stay, a_other), a_from_n);

                let v_stay = self.viterbi[s] + log_chord_self + effective_stay_bonus;
                let (other_s, other_v) = if s == best1_s {
                    (best2_s, best2_v)
                } else {
                    (best1_s, best1_v)
                };
                let v_other = other_v + log_chord_switch_vit_eff;
                let v_from_n = vit_n + log_from_n;

                let (mut win_v, mut win_p) = (v_stay, s);
                if v_other > win_v {
                    win_v = v_other;
                    win_p = other_s;
                }
                if v_from_n > win_v {
                    win_v = v_from_n;
                    win_p = NO_CHORD_STATE;
                }
                if (s % NUM_QUALITIES) <= 1 {
                    let q = s % NUM_QUALITIES;
                    let r_base = (s / NUM_QUALITIES) * NUM_QUALITIES;
                    let sibling_core = r_base + (1 - q);
                    let v_core_flip = self.viterbi[sibling_core] + log_chord_self - 1.35;
                    if v_core_flip > win_v {
                        win_v = v_core_flip;
                        win_p = sibling_core;
                    }
                    let log_triad_complete = log_chord_self - 1.15;
                    for &inc_q in &[8_usize, 9, 10] {
                        let inc_s = r_base + inc_q;
                        let v_upgrade = self.viterbi[inc_s] + log_triad_complete;
                        if v_upgrade > win_v {
                            win_v = v_upgrade;
                            win_p = inc_s;
                        }
                    }
                }
                next_vit[s] = e + win_v;
                bp[s] = win_p as u16;
            }

            let e_n = f64::from(clamped_lp[NO_CHORD_STATE]);
            let a_n_stay = alpha_n + log_n_stay;
            let a_n_from_chords = if sum_exp_chords > 0.0 {
                max_a + sum_exp_chords.ln() + log_to_n
            } else {
                f64::NEG_INFINITY
            };
            next_alpha[NO_CHORD_STATE] = e_n + log_add_exp(a_n_stay, a_n_from_chords);

            let v_n_stay = vit_n + log_n_stay;
            let v_n_from_chord = best1_v + log_to_n;
            if v_n_stay >= v_n_from_chord {
                next_vit[NO_CHORD_STATE] = e_n + v_n_stay;
                bp[NO_CHORD_STATE] = NO_CHORD_STATE as u16;
            } else {
                next_vit[NO_CHORD_STATE] = e_n + v_n_from_chord;
                bp[NO_CHORD_STATE] = best1_s as u16;
            }
        }

        let lse_alpha = log_sum_exp(&next_alpha);
        for a in &mut next_alpha {
            *a -= lse_alpha;
        }
        let max_v = next_vit.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for v in &mut next_vit {
            *v -= max_v;
        }

        self.alpha = next_alpha;
        self.viterbi = next_vit;
        self.frame_count += 1;

        let (mut raw_top1_s, mut raw_top1_a) = (0_usize, f64::NEG_INFINITY);
        let (mut top2_s, mut top2_a) = (1_usize, f64::NEG_INFINITY);
        for (s, &a) in self.alpha.iter().enumerate() {
            if a > raw_top1_a {
                top2_s = raw_top1_s;
                top2_a = raw_top1_a;
                raw_top1_s = s;
                raw_top1_a = a;
            } else if a > top2_a {
                top2_s = s;
                top2_a = a;
            }
        }

        // `RFC-0008`: Evaluate chord selection & confidence over Root-family posterior mass
        // `P_root(r) = sum_{q=0..10} P(r, q)`. When quality splitting fragments a chord across
        // cousins (`C:maj 0.24 + C:5 0.15 + C:maj7 0.12 < P(N) = 0.34`), flat argmax picks `N`
        // even though `P_root(C) = 0.58 > P(N)`! Select the winning Root's best quality whenever
        // `opts.gate_open` and `max_r P_root(r) > P(N)`.
        let p_n = self.alpha[NO_CHORD_STATE].exp();
        let mut best_root = 0_usize;
        let mut best_root_mass = 0.0_f64;
        let mut best_state_in_best_root = 0_usize;
        for r in 0..NUM_ROOTS {
            let base = r * NUM_QUALITIES;
            let mut fam_sum = 0.0_f64;
            let mut q_best_s = base;
            let mut q_best_a = f64::NEG_INFINITY;
            for q in 0..NUM_QUALITIES {
                let s = base + q;
                let a = self.alpha[s];
                fam_sum += a.exp();
                if a > q_best_a {
                    q_best_a = a;
                    q_best_s = s;
                }
            }
            if fam_sum > best_root_mass {
                best_root_mass = fam_sum;
                best_root = r;
                best_state_in_best_root = q_best_s;
            }
        }
        let _ = best_root;

        let (top1_s, top1_root_family_prob) = if opts.gate_open && best_root_mass > p_n {
            (
                best_state_in_best_root,
                best_root_mass.clamp(0.0, 1.0) as f32,
            )
        } else if raw_top1_s < NO_CHORD_STATE {
            let r = raw_top1_s / NUM_QUALITIES;
            let base = r * NUM_QUALITIES;
            let fam_sum: f64 = self.alpha[base..base + NUM_QUALITIES]
                .iter()
                .map(|&a| a.exp())
                .sum();
            (raw_top1_s, fam_sum.clamp(0.0, 1.0) as f32)
        } else {
            (NO_CHORD_STATE, p_n.clamp(0.0, 1.0) as f32)
        };

        let min_conf = opts.min_chord_confidence.clamp(0.0, 0.95);
        let gated_tent_s =
            if top1_s != NO_CHORD_STATE && (!opts.gate_open || top1_root_family_prob < min_conf) {
                NO_CHORD_STATE
            } else {
                top1_s
            };
        let tent_conf = if gated_tent_s == NO_CHORD_STATE && top1_s != NO_CHORD_STATE {
            p_n.clamp(0.0, 1.0) as f32
        } else {
            top1_root_family_prob
        };

        let tent_bass = decode_conditioned_bass_live(
            gated_tent_s,
            &smoothed_bass_lp,
            opts.vocab_mode,
            &opts.slash_bass_allowed_by_root,
        );
        let top2_bass = decode_conditioned_bass_live(
            top2_s,
            &smoothed_bass_lp,
            opts.vocab_mode,
            &opts.slash_bass_allowed_by_root,
        );
        let tentative = ChordLabel::from_state(gated_tent_s, tent_bass);
        let top2_hint = (
            ChordLabel::from_state(top2_s, top2_bass),
            top2_a.exp() as f32,
        );

        self.backpointers.push(bp);
        self.pending_bass.push(smoothed_bass_lp);
        self.pending_slash_masks
            .push(opts.slash_bass_allowed_by_root);
        self.pending_indices.push(frame_idx);

        let committed = if self.pending_indices.len() > self.config.lag {
            let mut cur_s = argmax_f64(&self.viterbi);
            for step_back in 0..self.config.lag {
                let bp_idx = self.backpointers.len() - 1 - step_back;
                cur_s = usize::from(self.backpointers[bp_idx][cur_s]);
            }
            let commit_idx = self.pending_indices.remove(0);
            let commit_bass_lp = self.pending_bass.remove(0);
            let commit_slash_mask = self.pending_slash_masks.remove(0);
            self.backpointers.remove(0);

            // If gate is closed and latest Viterbi already prefers N, suppress stale chord hold
            let final_commit_s = if !opts.gate_open && argmax_f64(&self.viterbi) == NO_CHORD_STATE {
                NO_CHORD_STATE
            } else {
                cur_s
            };
            let commit_bass = decode_conditioned_bass_live(
                final_commit_s,
                &commit_bass_lp,
                opts.vocab_mode,
                &commit_slash_mask,
            );
            Some(CommittedFrame {
                frame_index: commit_idx,
                chord: ChordLabel::from_state(final_commit_s, commit_bass),
            })
        } else {
            None
        };

        LiveFrameDecision {
            frame_index: frame_idx,
            tentative,
            tentative_confidence: tent_conf,
            top2_hint,
            committed,
        }
    }

    /// Flushes all remaining buffered frames (`<= lag`) at end-of-stream using exact traceback.
    pub fn flush(&mut self) -> Vec<CommittedFrame> {
        let rem = self.pending_indices.len();
        if rem == 0 {
            return Vec::new();
        }
        let mut states = vec![0_usize; rem];
        let mut cur_s = argmax_f64(&self.viterbi);
        states[rem - 1] = cur_s;
        for i in (1..rem).rev() {
            cur_s = usize::from(self.backpointers[i][cur_s]);
            states[i - 1] = cur_s;
        }
        let mut out = Vec::with_capacity(rem);
        for (i, &state) in states.iter().enumerate() {
            let bass = decode_conditioned_bass(state, &self.pending_bass[i]);
            out.push(CommittedFrame {
                frame_index: self.pending_indices[i],
                chord: ChordLabel::from_state(state, bass),
            });
        }
        self.backpointers.clear();
        self.pending_bass.clear();
        self.pending_slash_masks.clear();
        self.pending_indices.clear();
        out
    }
}

/// Decoded chord segment produced by [`FactoredHsmm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChordSegment {
    /// Winning state index (`0..S`).
    pub state: usize,
    /// First frame index of this segment (inclusive).
    pub start_frame: usize,
    /// Segment duration in frames (`>= 1`, unbounded via geometric tail `p_tail`).
    pub duration: usize,
    /// Conditioned bass pitch class (for 133-state chord decoding).
    pub bass: Option<u8>,
}

/// Full decoding output from [`FactoredHsmm`].
#[derive(Debug, Clone, PartialEq)]
pub struct HsmmDecodeResult {
    /// Exact log-posterior path score.
    pub total_score: f64,
    /// Frame-aligned state sequence of length `T`.
    pub frame_states: Vec<usize>,
    /// Run-length chord segments covering `0..T`.
    pub segments: Vec<ChordSegment>,
}

/// Exact Factored Hidden Semi-Markov Model (`O(T * (S^2 + S * D_max))`) with explicit duration
/// table up to `D_max` (`64` default) and exact geometric tail `p_tail` for durations `d > D_max`.
#[derive(Debug, Clone)]
pub struct FactoredHsmm {
    num_states: usize,
    d_max: usize,
    p_tail: f64,
    log_p_tail: f64,
    /// Initial state log-probabilities `[S]`.
    log_init: Vec<f64>,
    /// Semi-Markov inter-segment transition log-probabilities `[S * S]` (`-inf` on diagonal).
    log_trans: Vec<f64>,
    /// Explicit duration log-probabilities `[S * d_max]` for `d = 1..=d_max`.
    /// For `d > d_max`, exact log-probability is `log_dur[s, d_max - 1] + (d - d_max) * ln(p_tail)`.
    log_dur: Vec<f64>,
}

impl FactoredHsmm {
    /// Default explicit maximum duration (`D_max = 64` frames ≈ 2.97 s at 22.05 kHz / hop 1024).
    pub const DEFAULT_D_MAX: usize = 64;
    /// Default geometric tail decay factor (`p_tail = 0.92`) for sustained chords > 64 frames.
    pub const DEFAULT_P_TAIL: f64 = 0.92;

    /// Constructs a custom [`FactoredHsmm`] with validated parameters and dimensions.
    pub fn new(
        num_states: usize,
        d_max: usize,
        p_tail: f64,
        log_init: Vec<f64>,
        mut log_trans: Vec<f64>,
        log_dur: Vec<f64>,
    ) -> Result<Self, FretCraftError> {
        if num_states < 2 {
            return Err(FretCraftError::InvalidHsmmConfig(
                "num_states must be >= 2".to_string(),
            ));
        }
        if d_max == 0 {
            return Err(FretCraftError::InvalidHsmmConfig(
                "d_max must be >= 1".to_string(),
            ));
        }
        if !p_tail.is_finite() || p_tail <= 0.0 || p_tail >= 1.0 {
            return Err(FretCraftError::InvalidHsmmConfig(format!(
                "p_tail={p_tail} must lie in (0, 1)"
            )));
        }
        if log_init.len() != num_states {
            return Err(FretCraftError::InvalidHsmmConfig(
                "log_init length mismatch".to_string(),
            ));
        }
        if log_trans.len() != num_states * num_states {
            return Err(FretCraftError::InvalidHsmmConfig(
                "log_trans length mismatch".to_string(),
            ));
        }
        if log_dur.len() != num_states * d_max {
            return Err(FretCraftError::InvalidHsmmConfig(
                "log_dur length mismatch".to_string(),
            ));
        }
        // Semi-Markov invariant: adjacent segments must have distinct states.
        for s in 0..num_states {
            log_trans[s * num_states + s] = f64::NEG_INFINITY;
        }
        Ok(Self {
            num_states,
            d_max,
            p_tail,
            log_p_tail: p_tail.ln(),
            log_init,
            log_trans,
            log_dur,
        })
    }

    /// Builds the default 133-state guitar HSMM (`D_max = 64`, `p_tail = 0.92`) with normalized
    /// log-normal-like chord duration prior and exact geometric tail normalization.
    #[must_use]
    pub fn default_guitar() -> Self {
        let s_cnt = NUM_CHORD_STATES;
        let d_max = Self::DEFAULT_D_MAX;
        let p_tail = Self::DEFAULT_P_TAIL;

        let log_init = vec![-(s_cnt as f64).ln(); s_cnt];
        let mut log_trans = vec![-((s_cnt - 1) as f64).ln(); s_cnt * s_cnt];
        for s in 0..s_cnt {
            log_trans[s * s_cnt + s] = f64::NEG_INFINITY;
        }

        // Smooth unimodal duration prior peaking around ~16 frames (~0.75 s) for guitar chords,
        // normalized across all d >= 1 including the infinite geometric tail d > d_max.
        let mut raw_d = vec![0.0_f64; d_max];
        for (idx, slot) in raw_d.iter_mut().enumerate() {
            let d = (idx + 1) as f64;
            let z = (d.ln() - 16.0_f64.ln()) / 0.85;
            *slot = (-0.5 * z * z).exp();
        }
        // Total probability mass = sum_{d=1}^{d_max-1} raw_d[d-1] + raw_d[d_max-1] / (1 - p_tail)
        let prefix_mass: f64 = raw_d[..d_max - 1].iter().sum();
        let total_mass = prefix_mass + raw_d[d_max - 1] / (1.0 - p_tail);
        let log_d_single: Vec<f64> = raw_d.iter().map(|&v| (v / total_mass).ln()).collect();

        let mut log_dur = Vec::with_capacity(s_cnt * d_max);
        for _ in 0..s_cnt {
            log_dur.extend_from_slice(&log_d_single);
        }

        Self {
            num_states: s_cnt,
            d_max,
            p_tail,
            log_p_tail: p_tail.ln(),
            log_init,
            log_trans,
            log_dur,
        }
    }

    /// Number of states `S`.
    #[must_use]
    pub const fn num_states(&self) -> usize {
        self.num_states
    }

    /// Explicit duration cap `D_max`.
    #[must_use]
    pub const fn d_max(&self) -> usize {
        self.d_max
    }

    /// Geometric tail decay factor `p_tail`.
    #[must_use]
    pub const fn p_tail(&self) -> f64 {
        self.p_tail
    }

    /// Exact duration log-probability `log P_D(s, d)` for any `d >= 1`, including `d > D_max`.
    #[must_use]
    pub fn duration_log_prob(&self, state: usize, duration: usize) -> f64 {
        if duration == 0 {
            return f64::NEG_INFINITY;
        }
        if duration <= self.d_max {
            self.log_dur[state * self.d_max + (duration - 1)]
        } else {
            self.log_dur[state * self.d_max + (self.d_max - 1)]
                + (duration - self.d_max) as f64 * self.log_p_tail
        }
    }

    /// Decodes a sequence of emission log-probability slices (`T` frames, each of length `S`)
    /// using the exact factored `O(T * (S^2 + S * D_max))` algorithm.
    pub fn decode_raw(
        &self,
        emissions: &[&[f32]],
        bass_emissions: Option<&[[f32; NUM_BASS_CLASSES]]>,
    ) -> Result<HsmmDecodeResult, FretCraftError> {
        let t_len = emissions.len();
        if t_len == 0 {
            return Ok(HsmmDecodeResult {
                total_score: 0.0,
                frame_states: Vec::new(),
                segments: Vec::new(),
            });
        }
        let s_cnt = self.num_states;
        for (t, row) in emissions.iter().enumerate() {
            if row.len() != s_cnt {
                return Err(FretCraftError::InvalidArgument(format!(
                    "emission row {t} has length {}, expected {s_cnt}",
                    row.len()
                )));
            }
        }
        if let Some(bass) = bass_emissions {
            if bass.len() != t_len {
                return Err(FretCraftError::InvalidArgument(format!(
                    "bass_emissions length {} != emissions length {t_len}",
                    bass.len()
                )));
            }
        }

        // Prefix emission sums: prefix[(t + 1) * S + s] = sum_{u=0..=t} emissions[u][s].
        let mut prefix = vec![0.0_f64; (t_len + 1) * s_cnt];
        for (t, em_row) in emissions.iter().enumerate() {
            let prev_row = t * s_cnt;
            let cur_row = (t + 1) * s_cnt;
            for s in 0..s_cnt {
                prefix[cur_row + s] = prefix[prev_row + s] + f64::from(em_row[s]);
            }
        }

        // entry[t * S + s]: best score entering a new segment in state s at frame t.
        let mut entry = vec![f64::NEG_INFINITY; t_len * s_cnt];
        let mut entry_prev = vec![0_usize; t_len * s_cnt];
        // exit[t * S + s]: best score ending a segment in state s at frame t.
        let mut exit = vec![f64::NEG_INFINITY; t_len * s_cnt];
        let mut best_dur = vec![0_usize; t_len * s_cnt];

        // Rolling tail arrays for durations d >= D_max (exact geometric tail recurrence).
        let mut prev_tail = vec![f64::NEG_INFINITY; s_cnt];
        let mut prev_tail_len = vec![0_usize; s_cnt];
        let mut cur_tail = vec![f64::NEG_INFINITY; s_cnt];
        let mut cur_tail_len = vec![0_usize; s_cnt];

        let d_max = self.d_max;

        for t in 0..t_len {
            // 1. Entry step: O(S^2)
            if t == 0 {
                entry[..s_cnt].copy_from_slice(&self.log_init);
            } else {
                let prev_exit = &exit[(t - 1) * s_cnt..t * s_cnt];
                for s in 0..s_cnt {
                    let mut best_sc = f64::NEG_INFINITY;
                    let mut best_p = 0_usize;
                    for (p, &prev_val) in prev_exit.iter().enumerate() {
                        if p == s {
                            continue;
                        }
                        let sc = prev_val + self.log_trans[p * s_cnt + s];
                        if sc > best_sc {
                            best_sc = sc;
                            best_p = p;
                        }
                    }
                    entry[t * s_cnt + s] = best_sc;
                    entry_prev[t * s_cnt + s] = best_p;
                }
            }

            // 2. Geometric tail step (d >= D_max): O(S)
            cur_tail.fill(f64::NEG_INFINITY);
            cur_tail_len.fill(0);
            if t + 1 >= d_max {
                let start_dmax = t + 1 - d_max;
                for s in 0..s_cnt {
                    let em_sum = prefix[(t + 1) * s_cnt + s] - prefix[start_dmax * s_cnt + s];
                    let cand_at_dmax = entry[start_dmax * s_cnt + s]
                        + self.log_dur[s * d_max + (d_max - 1)]
                        + em_sum;

                    let cand_extend = if t >= d_max && prev_tail_len[s] >= d_max {
                        prev_tail[s] + self.log_p_tail + f64::from(emissions[t][s])
                    } else {
                        f64::NEG_INFINITY
                    };

                    if cand_at_dmax >= cand_extend {
                        cur_tail[s] = cand_at_dmax;
                        cur_tail_len[s] = d_max;
                    } else {
                        cur_tail[s] = cand_extend;
                        cur_tail_len[s] = prev_tail_len[s] + 1;
                    }
                }
            }

            // 3. Exit step: explicit durations d in 1..min(t+1, d_max-1) plus tail d >= d_max: O(S * D_max)
            let max_explicit = (t + 1).min(d_max.saturating_sub(1));
            for s in 0..s_cnt {
                let mut best_sc = f64::NEG_INFINITY;
                let mut best_d = 1_usize;

                let dur_row = &self.log_dur[s * d_max..(s + 1) * d_max];
                let p_end = prefix[(t + 1) * s_cnt + s];
                for d in 1..=max_explicit {
                    let start = t + 1 - d;
                    let em_sum = p_end - prefix[start * s_cnt + s];
                    let sc = entry[start * s_cnt + s] + dur_row[d - 1] + em_sum;
                    if sc > best_sc {
                        best_sc = sc;
                        best_d = d;
                    }
                }

                if t + 1 >= d_max && cur_tail[s] > best_sc {
                    best_sc = cur_tail[s];
                    best_d = cur_tail_len[s];
                }

                exit[t * s_cnt + s] = best_sc;
                best_dur[t * s_cnt + s] = best_d;
            }

            std::mem::swap(&mut prev_tail, &mut cur_tail);
            std::mem::swap(&mut prev_tail_len, &mut cur_tail_len);
        }

        // Backtrack optimal segmentation from frame T - 1.
        let last_row = &exit[(t_len - 1) * s_cnt..t_len * s_cnt];
        let mut cur_s = argmax_f64(last_row);
        let total_score = last_row[cur_s];

        let mut segments = Vec::new();
        let mut cur_end = t_len; // exclusive end index
        while cur_end > 0 {
            let t_idx = cur_end - 1;
            let d = best_dur[t_idx * s_cnt + cur_s];
            let start = cur_end - d;

            let seg_bass = if let Some(bass_rows) = bass_emissions {
                if s_cnt == NUM_CHORD_STATES {
                    let mut avg = [0.0_f32; NUM_BASS_CLASSES];
                    for row in &bass_rows[start..cur_end] {
                        for (a, &v) in avg.iter_mut().zip(row.iter()) {
                            *a += v;
                        }
                    }
                    let inv_d = 1.0 / d as f32;
                    for a in &mut avg {
                        *a *= inv_d;
                    }
                    decode_conditioned_bass(cur_s, &avg)
                } else {
                    None
                }
            } else {
                None
            };

            segments.push(ChordSegment {
                state: cur_s,
                start_frame: start,
                duration: d,
                bass: seg_bass,
            });
            if start > 0 {
                cur_s = entry_prev[start * s_cnt + cur_s];
            }
            cur_end = start;
        }
        segments.reverse();

        let mut frame_states = vec![0_usize; t_len];
        for seg in &segments {
            for slot in &mut frame_states[seg.start_frame..seg.start_frame + seg.duration] {
                *slot = seg.state;
            }
        }

        Ok(HsmmDecodeResult {
            total_score,
            frame_states,
            segments,
        })
    }

    /// Convenience wrapper decoding a slice of 133-state [`FrameEmission`]s with conditioned Bass.
    pub fn decode_emissions(
        &self,
        emissions: &[FrameEmission],
    ) -> Result<HsmmDecodeResult, FretCraftError> {
        let chord_slices: Vec<&[f32]> = emissions
            .iter()
            .map(|e| e.chord_log_probs.as_slice())
            .collect();
        let bass_rows: Vec<[f32; NUM_BASS_CLASSES]> =
            emissions.iter().map(|e| e.bass_log_probs).collect();
        self.decode_raw(&chord_slices, Some(&bass_rows))
    }
}

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

#[inline]
fn log_sum_exp(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if m == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = xs.iter().map(|&x| (x - m).exp()).sum();
    m + sum.ln()
}

#[inline]
fn argmax_f64(xs: &[f64]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force reference HSMM enumerating EVERY valid semi-Markov segmentation over `[0, T)`
    /// (including durations `d > d_max` scored with the exact geometric tail `p_tail`).
    fn brute_force_hsmm(hsmm: &FactoredHsmm, emissions: &[&[f32]]) -> (f64, Vec<usize>) {
        let t_len = emissions.len();
        let s_cnt = hsmm.num_states();

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            hsmm: &FactoredHsmm,
            emissions: &[&[f32]],
            pos: usize,
            prev_state: Option<usize>,
            acc_score: f64,
            path: &mut Vec<usize>,
            best_score: &mut f64,
            best_path: &mut Vec<usize>,
        ) {
            let t_len = emissions.len();
            if pos == t_len {
                if acc_score > *best_score {
                    *best_score = acc_score;
                    *best_path = path.clone();
                }
                return;
            }
            for s in 0..hsmm.num_states() {
                if prev_state == Some(s) {
                    continue;
                }
                let trans_score = match prev_state {
                    None => hsmm.log_init[s],
                    Some(p) => hsmm.log_trans[p * hsmm.num_states() + s],
                };
                let mut em_sum = 0.0_f64;
                for d in 1..=(t_len - pos) {
                    em_sum += f64::from(emissions[pos + d - 1][s]);
                    let dur_sc = hsmm.duration_log_prob(s, d);
                    let seg_sc = acc_score + trans_score + dur_sc + em_sum;
                    let old_len = path.len();
                    path.resize(old_len + d, s);
                    dfs(
                        hsmm,
                        emissions,
                        pos + d,
                        Some(s),
                        seg_sc,
                        path,
                        best_score,
                        best_path,
                    );
                    path.truncate(old_len);
                }
            }
        }

        let mut best_score = f64::NEG_INFINITY;
        let mut best_path = vec![0; t_len];
        let mut cur_path = Vec::with_capacity(t_len);
        dfs(
            hsmm,
            emissions,
            0,
            None,
            0.0,
            &mut cur_path,
            &mut best_score,
            &mut best_path,
        );
        let _ = s_cnt;
        (best_score, best_path)
    }

    #[test]
    fn hsmm_exact_match_vs_brute_force_including_geometric_tail_beyond_dmax() {
        // S = 3, D_max = 3, T = 9 -> segments of length 4..9 strictly exercise geometric tail!
        let s_cnt = 3_usize;
        let d_max = 3_usize;
        let p_tail = 0.85_f64;

        let log_init = vec![-0.5, -1.2, -1.9];
        let log_trans = vec![
            f64::NEG_INFINITY,
            -0.4,
            -1.1,
            -0.9,
            f64::NEG_INFINITY,
            -0.5,
            -0.6,
            -0.8,
            f64::NEG_INFINITY,
        ];
        // Arbitrary distinct per-state explicit duration tables
        let log_dur = vec![
            -2.1, -1.2, -1.5, // state 0
            -1.6, -1.4, -1.8, // state 1
            -1.9, -1.1, -1.3, // state 2
        ];
        let hsmm = FactoredHsmm::new(s_cnt, d_max, p_tail, log_init, log_trans, log_dur)
            .expect("valid small HSMM");

        // Test case 1: forces a long segment of length 6 (> D_max = 3) followed by length 3
        let em_data_1: Vec<[f32; 3]> = vec![
            [-0.1, -2.5, -3.0],
            [-0.2, -2.0, -2.8],
            [-0.1, -2.2, -2.9],
            [-0.3, -1.9, -2.7],
            [-0.2, -2.1, -2.6],
            [-0.1, -2.4, -2.8],
            [-2.8, -0.2, -2.3],
            [-2.5, -0.1, -2.4],
            [-2.6, -0.2, -2.2],
        ];
        // Test case 2: mixed pseudo-random log emissions across 8 frames
        let em_data_2: Vec<[f32; 3]> = vec![
            [-0.7, -1.1, -0.9],
            [-1.3, -0.4, -1.5],
            [-1.1, -0.5, -1.2],
            [-1.4, -0.6, -1.0],
            [-1.5, -0.4, -1.3],
            [-1.2, -0.5, -1.4],
            [-0.3, -1.7, -1.1],
            [-0.4, -1.6, -1.2],
        ];

        for (case_idx, data) in [&em_data_1, &em_data_2].iter().enumerate() {
            let slices: Vec<&[f32]> = data.iter().map(|r| r.as_slice()).collect();
            let dp = hsmm.decode_raw(&slices, None).expect("dp decode");
            let (bf_score, bf_path) = brute_force_hsmm(&hsmm, &slices);

            assert_eq!(
                dp.frame_states, bf_path,
                "case {case_idx}: DP path != brute-force path"
            );
            assert!(
                (dp.total_score - bf_score).abs() < 1e-10,
                "case {case_idx}: DP score {} != brute-force score {}",
                dp.total_score,
                bf_score
            );
            // Verify case 0 actually exercised geometric tail duration > d_max
            if case_idx == 0 {
                assert!(
                    dp.segments.iter().any(|seg| seg.duration > d_max),
                    "expected a segment with duration > D_max={d_max}, got {:?}",
                    dp.segments
                );
            }
        }
    }

    #[test]
    fn default_133_state_hsmm_handles_sustained_chord_beyond_dmax_64() {
        let hsmm = FactoredHsmm::default_guitar();
        let c_maj = encode_chord_state(0, ChordQuality::Maj);
        let g_maj = encode_chord_state(7, ChordQuality::Maj);

        // 90 frames of C major (> D_max = 64) followed by 30 frames of G major
        let mut emissions = Vec::with_capacity(120);
        for t in 0..120 {
            let mut chord_lp = [-8.0_f32; NUM_CHORD_STATES];
            let target = if t < 90 { c_maj } else { g_maj };
            chord_lp[target] = -0.05;
            let mut bass_lp = [-5.0_f32; NUM_BASS_CLASSES];
            // Put E (4) as slash bass on C major -> C/E, and G (7) on G major
            bass_lp[if t < 90 { 4 } else { 7 }] = -0.05;
            emissions.push(FrameEmission {
                chord_log_probs: chord_lp,
                bass_log_probs: bass_lp,
                boundary_prob: if t == 90 { 0.95 } else { 0.02 },
            });
        }

        let res = hsmm.decode_emissions(&emissions).expect("133-state decode");
        assert_eq!(res.segments.len(), 2);
        assert_eq!(res.segments[0].state, c_maj);
        assert_eq!(res.segments[0].duration, 90);
        assert_eq!(res.segments[0].bass, Some(4)); // C/E
        assert_eq!(res.segments[1].state, g_maj);
        assert_eq!(res.segments[1].duration, 30);
        assert_eq!(res.segments[1].bass, Some(7)); // G
    }

    #[test]
    fn live_fixed_lag_viterbi_and_forward_filtering_suppress_artificial_transient() {
        // Reject invalid lag values
        assert!(matches!(
            LiveDecoder::new(LiveDecoderConfig {
                lag: 3,
                ..Default::default()
            }),
            Err(FretCraftError::InvalidViterbiLag(3))
        ));

        let c_maj = encode_chord_state(0, ChordQuality::Maj);
        let a_min = encode_chord_state(9, ChordQuality::Min);
        let glitch = encode_chord_state(6, ChordQuality::Dim); // F#dim 1-frame transient

        let mut dec = LiveDecoder::new(LiveDecoderConfig {
            lag: 4,
            ..Default::default()
        })
        .expect("valid lag 4");

        // 10 frames C maj with a 1-frame glitch at t=5 (low boundary prob), then 10 frames Am (high boundary at t=10)
        let mut committed = Vec::new();
        let mut tentative_at_10 = None;
        for t in 0..20 {
            let mut chord_lp = [-9.0_f32; NUM_CHORD_STATES];
            let (active, b_prob) = if t == 5 {
                // Single-frame moderate transient glitch with low boundary probability
                chord_lp[c_maj] = -2.2;
                (glitch, 0.05_f32)
            } else if t < 10 {
                (c_maj, 0.02_f32)
            } else if t == 10 {
                (a_min, 0.95_f32)
            } else {
                (a_min, 0.02_f32)
            };
            chord_lp[active] = -0.1;

            let mut bass_lp = [-5.0_f32; NUM_BASS_CLASSES];
            bass_lp[if t < 10 { 0 } else { 9 }] = -0.05;

            let out = dec.step(&FrameEmission {
                chord_log_probs: chord_lp,
                bass_log_probs: bass_lp,
                boundary_prob: b_prob,
            });
            if t == 10 {
                tentative_at_10 = Some(out.tentative.state);
            }
            if let Some(c) = out.committed {
                committed.push(c);
            }
        }
        committed.extend(dec.flush());
        assert_eq!(committed.len(), 20);

        // Forward filtering responds immediately at boundary-gated chord change t=10
        assert_eq!(tentative_at_10, Some(a_min));

        // Fixed-lag Viterbi must completely suppress the 1-frame transient glitch at t=5
        for c in &committed[0..10] {
            assert_eq!(
                c.chord.state, c_maj,
                "frame {} should remain C maj, got {:?}",
                c.frame_index, c.chord
            );
        }
        for c in &committed[10..20] {
            assert_eq!(
                c.chord.state, a_min,
                "frame {} should be Am, got {:?}",
                c.frame_index, c.chord
            );
        }
    }

    #[test]
    fn live_decoder_step_live_gated_drops_to_n_on_closed_gate_and_preserves_chords() {
        let g_maj = encode_chord_state(7, ChordQuality::Maj);
        let hallucinated_c = encode_chord_state(0, ChordQuality::Maj);
        let mut dec = LiveDecoder::new(LiveDecoderConfig {
            lag: 2,
            ..Default::default()
        })
        .unwrap();

        let mut bass_g = [-5.0_f32; NUM_BASS_CLASSES];
        bass_g[7] = -0.05;

        // 6 frames of genuine G:maj with gate_open=true -> must detect & commit G:maj
        for _ in 0..6 {
            let mut lp = [-8.0_f32; NUM_CHORD_STATES];
            lp[g_maj] = -0.05;
            let res = dec.step_live_gated(
                &FrameEmission {
                    chord_log_probs: lp,
                    bass_log_probs: bass_g,
                    boundary_prob: 0.1,
                },
                &LiveGatingOptions {
                    gate_open: true,
                    ..Default::default()
                },
            );
            assert_eq!(res.tentative.state, g_maj);
        }

        // Next 6 frames: room noise where raw neural net weakly hallucinates C:maj, gate_open=false
        let mut dropped_frame = None;
        for t in 0..6 {
            let mut lp = [-6.0_f32; NUM_CHORD_STATES];
            lp[hallucinated_c] = -0.25;
            lp[NO_CHORD_STATE] = -3.2;
            let res = dec.step_live_gated(
                &FrameEmission {
                    chord_log_probs: lp,
                    bass_log_probs: [-2.5_f32; NUM_BASS_CLASSES],
                    boundary_prob: 0.15,
                },
                &LiveGatingOptions {
                    gate_open: false,
                    ..Default::default()
                },
            );
            assert_eq!(res.tentative.state, NO_CHORD_STATE);
            if let Some(c) = res.committed {
                if c.chord.state == NO_CHORD_STATE && dropped_frame.is_none() {
                    dropped_frame = Some(t);
                }
            }
        }
        assert!(
            dropped_frame.is_some() && dropped_frame.unwrap() <= 2,
            "LiveDecoder::step_live_gated must drop to N within <=2 frames on closed gate, got {dropped_frame:?}"
        );
    }

    #[test]
    fn live_decoder_boundary_coupled_stay_bias_blocks_ghost_harmonic_and_releases_on_boundary() {
        let c_maj = encode_chord_state(0, ChordQuality::Maj);
        let a_min7 = encode_chord_state(9, ChordQuality::Min7);
        let g_maj = encode_chord_state(7, ChordQuality::Maj);

        let mut bass_c = [-5.0_f32; NUM_BASS_CLASSES];
        bass_c[0] = -0.05;
        let mut bass_g = [-5.0_f32; NUM_BASS_CLASSES];
        bass_g[7] = -0.05;

        let run_seq = |stay_bias: f64| -> (usize, usize) {
            let mut dec = LiveDecoder::new(LiveDecoderConfig {
                lag: 1,
                ..Default::default()
            })
            .unwrap();
            let opts = LiveGatingOptions {
                gate_open: true,
                stay_bias,
                boundary_release_threshold: 0.38,
                ..Default::default()
            };
            let mut committed = Vec::new();

            // 5 frames strong C:maj -> establish active state
            for _ in 0..5 {
                let mut lp = [-7.0_f32; NUM_CHORD_STATES];
                lp[c_maj] = -0.05;
                let out = dec.step_live_gated(
                    &FrameEmission {
                        chord_log_probs: lp,
                        bass_log_probs: bass_c,
                        boundary_prob: 0.05,
                    },
                    &opts,
                );
                if let Some(c) = out.committed {
                    committed.push(c.chord.state);
                }
            }

            // 2 frames moderate cousin ghost chord Am7 while boundary stays low (0.05)
            for _ in 0..2 {
                let mut lp = [-6.5_f32; NUM_CHORD_STATES];
                lp[a_min7] = -0.30;
                lp[c_maj] = -1.70;
                let out = dec.step_live_gated(
                    &FrameEmission {
                        chord_log_probs: lp,
                        bass_log_probs: bass_c,
                        boundary_prob: 0.05,
                    },
                    &opts,
                );
                if let Some(c) = out.committed {
                    committed.push(c.chord.state);
                }
            }

            // Back to 2 frames C:maj
            for _ in 0..2 {
                let mut lp = [-7.0_f32; NUM_CHORD_STATES];
                lp[c_maj] = -0.05;
                let out = dec.step_live_gated(
                    &FrameEmission {
                        chord_log_probs: lp,
                        bass_log_probs: bass_c,
                        boundary_prob: 0.05,
                    },
                    &opts,
                );
                if let Some(c) = out.committed {
                    committed.push(c.chord.state);
                }
            }

            // Intentional transition to G:maj with high boundary_prob = 0.85
            for t in 0..4 {
                let mut lp = [-8.0_f32; NUM_CHORD_STATES];
                lp[g_maj] = -0.04;
                let out = dec.step_live_gated(
                    &FrameEmission {
                        chord_log_probs: lp,
                        bass_log_probs: bass_g,
                        boundary_prob: if t == 0 { 0.85 } else { 0.12 },
                    },
                    &opts,
                );
                if let Some(c) = out.committed {
                    committed.push(c.chord.state);
                }
            }
            for c in dec.flush() {
                committed.push(c.chord.state);
            }
            let ghost_hits = committed.iter().filter(|&&s| s == a_min7).count();
            let final_g = *committed.last().unwrap_or(&NO_CHORD_STATE);
            (ghost_hits, final_g)
        };

        let (ghost_sticky, final_sticky) = run_seq(3.5);
        assert_eq!(
            ghost_sticky, 0,
            "Boundary-coupled stay_bias must suppress brief Am7 ghost harmonics while boundary is low"
        );
        assert_eq!(
            final_sticky, g_maj,
            "Boundary-coupled stay_bias must still allow intentional chord change to G:maj at high boundary_prob"
        );
    }

    #[test]
    fn hierarchical_modes_and_octave_order_bass_preserve_real_extensions_and_slash() {
        let g_7 = encode_chord_state(7, ChordQuality::Dom7);
        let c_maj = encode_chord_state(0, ChordQuality::Maj);
        let c_maj7 = encode_chord_state(0, ChordQuality::Maj7);
        let d_maj = encode_chord_state(2, ChordQuality::Maj);
        let d_sus4 = encode_chord_state(2, ChordQuality::Sus4);
        let e_5 = encode_chord_state(4, ChordQuality::Power5);

        let make_lp = |pairs: &[(usize, f32)]| -> [f32; NUM_CHORD_STATES] {
            let mut p = [1e-4_f32; NUM_CHORD_STATES];
            for &(s, v) in pairs {
                p[s] = v;
            }
            let sum: f32 = p.iter().sum();
            let mut lp = [0.0_f32; NUM_CHORD_STATES];
            for i in 0..NUM_CHORD_STATES {
                lp[i] = (p[i] / sum).max(1e-7).ln();
            }
            lp
        };

        // (a) Standard mode preserves strong G7 & E5
        let mut dec_std = LiveDecoder::new(LiveDecoderConfig {
            lag: 1,
            ..Default::default()
        })
        .unwrap();
        let mut bass_g = [-5.0_f32; NUM_BASS_CLASSES];
        bass_g[7] = -0.05;
        let opts_std = LiveGatingOptions {
            gate_open: true,
            vocab_mode: LiveVocabMode::Standard,
            ..Default::default()
        };
        let mut last_g7 = None;
        for _ in 0..4 {
            last_g7 = dec_std
                .step_live_gated(
                    &FrameEmission {
                        chord_log_probs: make_lp(&[
                            (g_7, 0.78),
                            (encode_chord_state(7, ChordQuality::Maj), 0.14),
                        ]),
                        bass_log_probs: bass_g,
                        boundary_prob: 0.2,
                    },
                    &opts_std,
                )
                .committed;
        }
        assert_eq!(last_g7.unwrap().chord.to_symbol(), "G7");

        // (b) Simple mode preserves Power-5 (E5) and marginalizes G7 -> G without slash
        let mut dec_simple = LiveDecoder::new(LiveDecoderConfig {
            lag: 1,
            ..Default::default()
        })
        .unwrap();
        let opts_simple = LiveGatingOptions {
            gate_open: true,
            vocab_mode: LiveVocabMode::Simple,
            ..Default::default()
        };
        let mut bass_e = [-5.0_f32; NUM_BASS_CLASSES];
        bass_e[4] = -0.05;
        let mut last_e5 = None;
        for _ in 0..4 {
            last_e5 = dec_simple
                .step_live_gated(
                    &FrameEmission {
                        chord_log_probs: make_lp(&[(e_5, 0.80)]),
                        bass_log_probs: bass_e,
                        boundary_prob: 0.2,
                    },
                    &opts_simple,
                )
                .committed;
        }
        assert_eq!(last_e5.unwrap().chord.to_symbol(), "E5");

        // (c) Standard mode with overtone-aware maj7 mask blocks phantom Cmaj7 while keeping real C
        let mut dec_ot = LiveDecoder::new(LiveDecoderConfig {
            lag: 1,
            ..Default::default()
        })
        .unwrap();
        let mut bass_c = [-5.0_f32; NUM_BASS_CLASSES];
        bass_c[0] = -0.05;
        let opts_ot = LiveGatingOptions {
            gate_open: true,
            vocab_mode: LiveVocabMode::Standard,
            maj7_overtone_mask: 1_u16 << 0,
            ..Default::default()
        };
        let mut last_ot = None;
        for _ in 0..4 {
            last_ot = dec_ot
                .step_live_gated(
                    &FrameEmission {
                        chord_log_probs: make_lp(&[(c_maj7, 0.45), (c_maj, 0.35)]),
                        bass_log_probs: bass_c,
                        boundary_prob: 0.1,
                    },
                    &opts_ot,
                )
                .committed;
        }
        assert_eq!(last_ot.unwrap().chord.to_symbol(), "C");

        // (d) Intentional D/F# preserved when F# allowed under Root D, rejected if masked
        let mut bass_df = [-5.0_f32; NUM_BASS_CLASSES];
        bass_df[6] = -0.02; // F#
        let mut mask_allow_df = [0_u16; NUM_ROOTS];
        mask_allow_df[2] = (1_u16 << 2) | (1_u16 << 6);
        assert_eq!(
            decode_conditioned_bass_live(d_maj, &bass_df, LiveVocabMode::Standard, &mask_allow_df),
            Some(6)
        );
        let mut mask_reject_df = [0_u16; NUM_ROOTS];
        mask_reject_df[2] = 1_u16 << 2;
        assert_eq!(
            decode_conditioned_bass_live(d_maj, &bass_df, LiveVocabMode::Standard, &mask_reject_df),
            Some(2)
        );

        // (e) Pro mode allows Dsus4 when dominant beyond Occam kappa=1.05 nats
        let mut dec_pro = LiveDecoder::new(LiveDecoderConfig {
            lag: 1,
            ..Default::default()
        })
        .unwrap();
        let mut bass_d = [-5.0_f32; NUM_BASS_CLASSES];
        bass_d[2] = -0.05;
        let opts_pro = LiveGatingOptions {
            gate_open: true,
            vocab_mode: LiveVocabMode::Pro,
            ..Default::default()
        };
        let mut last_pro = None;
        for _ in 0..4 {
            last_pro = dec_pro
                .step_live_gated(
                    &FrameEmission {
                        chord_log_probs: make_lp(&[(d_sus4, 0.85), (d_maj, 0.08)]),
                        bass_log_probs: bass_d,
                        boundary_prob: 0.1,
                    },
                    &opts_pro,
                )
                .committed;
        }
        assert_eq!(last_pro.unwrap().chord.to_symbol(), "Dsus4");
    }
}
