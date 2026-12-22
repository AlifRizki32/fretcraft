//! WebAssembly (`wasm-bindgen`) bindings for `fretcraft-core`.

use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use fretcraft_core::cqt::{CausalWindow, CqtConfig, CqtEngine as CoreCqtEngine};
use fretcraft_core::live_smoother::{
    LiveChordSmoother as CoreLiveChordSmoother, LiveSmootherConfig, LiveStabilityPreset,
};
use fretcraft_core::noise_gate::{
    compute_whitened_cqt_1x, evaluate_live_side_channel as core_eval_side_channel,
    verify_octave_order_slash_bass, LiveAgcConfig, LiveNoiseGate as CoreLiveNoiseGate,
    NoiseGateConfig, NoiseGatePreset,
};
use fretcraft_core::resample::{
    resample_batch as core_resample_batch, AudioResampler as CoreResampler,
};
use fretcraft_core::stream::{Frame, StreamConfig, StreamProcessor as CoreStreamProcessor};
use fretcraft_core::studio_decoder::{
    decode_studio_song as core_decode_studio_song, StudioVocabMode,
};
use fretcraft_core::tuning::TuningConfig;
use fretcraft_core::two_stage::{TwoStageChordVerifier as CoreTwoStageVerifier, TwoStageConfig};
use fretcraft_core::viterbi::{
    ChordLabel, ChordSegment, FactoredHsmm as CoreFactoredHsmm, FrameEmission,
    LiveDecoder as CoreLiveDecoder, LiveDecoderConfig, LiveFrameDecision, LiveGatingOptions,
    LiveVocabMode,
};
use fretcraft_core::voicing::{
    BarreType, ChordsDbAnchorSet, LiveVoicingTracker as CoreLiveVoicingTracker,
    OptimizationProfile, Tuning, Voicing, VoicingEngine as CoreVoicingEngine,
};
use fretcraft_core::{FretCraftError, NUM_BASS_CLASSES, NUM_CHORD_STATES, NUM_CQT_BINS, NUM_ROOTS};

fn to_js_err(err: FretCraftError) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn parse_window(
    window: &str,
    rho: Option<f64>,
    m: Option<u32>,
    p: Option<f64>,
    gamma_hz: Option<f64>,
) -> Result<CausalWindow, JsValue> {
    let w = match window.trim().to_ascii_lowercase().as_str() {
        "sym_hann" | "symhann" => CausalWindow::SymHann,
        "asym_dual_hann" | "asymdualhann" => CausalWindow::AsymDualHann {
            rho: rho.unwrap_or(0.20),
        },
        "causal_gammatone" | "causalgammatone" => CausalWindow::CausalGammatone {
            m: m.unwrap_or(4),
            p: p.unwrap_or(0.20),
        },
        "hybrid_asym_vqt" | "hybridasymvqt" => CausalWindow::HybridAsymVqt {
            gamma_hz: gamma_hz.unwrap_or(2.0),
            rho: rho.unwrap_or(0.25),
        },
        other => {
            return Err(JsValue::from_str(&format!(
                "unknown causal window '{other}'"
            )));
        }
    };
    w.validate().map_err(to_js_err)?;
    Ok(w)
}

fn parse_tuning(tuning: &str) -> Result<Tuning, JsValue> {
    match tuning.trim().to_ascii_lowercase().as_str() {
        "eadgbe" | "standard" => Ok(Tuning::Eadgbe),
        "drop_d" | "drop-d" | "dropd" => Ok(Tuning::DropD),
        "eb_standard" | "eb-standard" | "eb" | "ebstandard" => Ok(Tuning::EbStandard),
        "dadgad" => Ok(Tuning::Dadgad),
        "open_g" | "open-g" | "openg" => Ok(Tuning::OpenG),
        other => Err(JsValue::from_str(&format!("unknown tuning '{other}'"))),
    }
}

fn parse_profile(profile: &str) -> Result<OptimizationProfile, JsValue> {
    match profile.trim().to_ascii_lowercase().as_str() {
        "beginner" | "pemula" => Ok(OptimizationProfile::Beginner),
        "intermediate_advanced" | "intermediate" | "advanced" | "mahir" | "menengah" => {
            Ok(OptimizationProfile::IntermediateAdvanced)
        }
        other => Err(JsValue::from_str(&format!("unknown profile '{other}'"))),
    }
}

#[derive(Serialize)]
struct JsFrame {
    frame_index: usize,
    timestamp_sec: f64,
    raw_log_cqt: Vec<f32>,
    tuned_log_cqt: Vec<f32>,
    tuning_cents: f32,
    tuning_confidence: f32,
    rms_db: f32,
    agc_gain_db: f32,
}

impl From<Frame> for JsFrame {
    fn from(f: Frame) -> Self {
        Self {
            frame_index: f.frame_index,
            timestamp_sec: f.timestamp_sec,
            raw_log_cqt: f.raw_log_cqt.to_vec(),
            tuned_log_cqt: f.tuned_log_cqt.to_vec(),
            tuning_cents: f.tuning_cents,
            tuning_confidence: f.tuning_confidence,
            rms_db: f.rms_db,
            agc_gain_db: f.agc_gain_db,
        }
    }
}

#[derive(Serialize)]
struct JsCommitted {
    frame_index: usize,
    state: usize,
    bass: Option<u8>,
    symbol: String,
}

#[derive(Serialize)]
struct JsLiveDecision {
    frame_index: usize,
    tentative_state: usize,
    tentative_bass: Option<u8>,
    tentative_symbol: String,
    tentative_confidence: f32,
    top2_state: usize,
    top2_bass: Option<u8>,
    top2_symbol: String,
    top2_confidence: f32,
    committed: Option<JsCommitted>,
}

impl From<LiveFrameDecision> for JsLiveDecision {
    fn from(out: LiveFrameDecision) -> Self {
        Self {
            frame_index: out.frame_index,
            tentative_state: out.tentative.state,
            tentative_bass: out.tentative.bass,
            tentative_symbol: out.tentative.to_symbol(),
            tentative_confidence: out.tentative_confidence,
            top2_state: out.top2_hint.0.state,
            top2_bass: out.top2_hint.0.bass,
            top2_symbol: out.top2_hint.0.to_symbol(),
            top2_confidence: out.top2_hint.1,
            committed: out.committed.map(|c| JsCommitted {
                frame_index: c.frame_index,
                state: c.chord.state,
                bass: c.chord.bass,
                symbol: c.chord.to_symbol(),
            }),
        }
    }
}

#[derive(Serialize)]
struct JsHsmmResult {
    total_score: f64,
    frame_states: Vec<usize>,
    segments: Vec<ChordSegment>,
}

#[derive(Serialize)]
struct JsVoicing {
    state: usize,
    tuning: String,
    capo: u8,
    frets: [i8; 6],
    fingers: [u8; 6],
    barre: String,
    is_open_anchor: bool,
    span_mm: f32,
    cost_total: f32,
}

impl From<&Voicing> for JsVoicing {
    fn from(v: &Voicing) -> Self {
        let tuning = match v.tuning {
            Tuning::Eadgbe => "eadgbe",
            Tuning::DropD => "drop_d",
            Tuning::EbStandard => "eb_standard",
            Tuning::Dadgad => "dadgad",
            Tuning::OpenG => "open_g",
        };
        let barre = match v.barre {
            BarreType::None => "none",
            BarreType::Partial => "partial",
            BarreType::Full => "full",
        };
        let frets = std::array::from_fn(|i| v.frets[i].map_or(-1_i8, |f| f as i8));
        Self {
            state: v.state,
            tuning: tuning.to_string(),
            capo: v.capo,
            frets,
            fingers: v.fingers,
            barre: barre.to_string(),
            is_open_anchor: v.is_open_anchor,
            span_mm: v.span_mm,
            cost_total: v.cost.total,
        }
    }
}

#[derive(Deserialize)]
struct JsChordInput {
    state: usize,
    bass: Option<u8>,
}

#[derive(Serialize)]
struct JsProgressionResult {
    total_cost: f32,
    voicings: Vec<JsVoicing>,
}

#[derive(Serialize)]
struct JsAutoCapoResult {
    best_capo: u8,
    best_objective: f32,
    capo_objectives: Vec<(u8, f32)>,
    best_voicings: Vec<JsVoicing>,
}

/// Batch sinc resampling (`rubato::SincFixedIn`, `sinc_len = 64`) targeting `22_050 Hz`.
#[wasm_bindgen]
pub fn resample_batch(input_sr: u32, samples: &[f32]) -> Result<Vec<f32>, JsValue> {
    core_resample_batch(input_sr, samples).map_err(to_js_err)
}

/// Persistent streaming resampler (`22_050`, `44_100`, or `48_000` Hz -> `22_050 Hz`).
#[wasm_bindgen]
pub struct WasmAudioResampler {
    inner: CoreResampler,
}

#[wasm_bindgen]
impl WasmAudioResampler {
    #[wasm_bindgen(constructor)]
    pub fn new(input_sr: u32, chunk_size: Option<usize>) -> Result<Self, JsValue> {
        let inner = CoreResampler::with_chunk_size(input_sr, chunk_size.unwrap_or(512))
            .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>, JsValue> {
        self.inner.push(samples).map_err(to_js_err)
    }

    pub fn flush(&mut self) -> Result<Vec<f32>, JsValue> {
        self.inner.flush().map_err(to_js_err)
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn output_delay(&self) -> usize {
        self.inner.output_delay()
    }
}

/// 6-Octave `D2–C#8` CQT / Hybrid Asym-VQT batch engine (`log1p` raw features).
#[wasm_bindgen]
pub struct WasmCqtEngine {
    inner: CoreCqtEngine,
}

#[wasm_bindgen]
impl WasmCqtEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window: &str,
        rho: Option<f64>,
        m: Option<u32>,
        p: Option<f64>,
        gamma_hz: Option<f64>,
        hop_size: Option<usize>,
    ) -> Result<Self, JsValue> {
        let win = parse_window(window, rho, m, p, gamma_hz)?;
        let inner = CoreCqtEngine::new(CqtConfig {
            window: win,
            hop_size: hop_size.unwrap_or(fretcraft_core::HOP_SIZE),
        })
        .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    pub fn compute_batch_log1p(&mut self, samples: &[f32]) -> Vec<f32> {
        let frames = self.inner.compute_batch_log1p(samples);
        let mut flat = Vec::with_capacity(frames.len() * NUM_CQT_BINS);
        for f in frames {
            flat.extend_from_slice(&f);
        }
        flat
    }

    pub fn compute_batch_linear(&mut self, samples: &[f32]) -> Vec<f32> {
        let frames = self.inner.compute_batch_linear(samples);
        let mut flat = Vec::with_capacity(frames.len() * NUM_CQT_BINS);
        for f in frames {
            flat.extend_from_slice(&f);
        }
        flat
    }

    pub fn theoretical_group_delay_samples(&self) -> f64 {
        self.inner.theoretical_group_delay_samples()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Streaming DSP + Tuning + Lanczos-3 frontend processor.
#[wasm_bindgen]
pub struct WasmStreamProcessor {
    inner: CoreStreamProcessor,
}

#[wasm_bindgen]
impl WasmStreamProcessor {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input_sample_rate: u32,
        window: &str,
        rho: Option<f64>,
        m: Option<u32>,
        p: Option<f64>,
        gamma_hz: Option<f64>,
        hop_size: Option<usize>,
        enable_tuning_compensation: Option<bool>,
        live_hpf_enabled: Option<bool>,
    ) -> Result<Self, JsValue> {
        let win = parse_window(window, rho, m, p, gamma_hz)?;
        let cfg = StreamConfig {
            input_sample_rate,
            cqt: CqtConfig {
                window: win,
                hop_size: hop_size.unwrap_or(fretcraft_core::HOP_SIZE),
            },
            tuning: TuningConfig::default(),
            enable_tuning_compensation: enable_tuning_compensation.unwrap_or(true),
        };
        let mut inner = CoreStreamProcessor::new(cfg).map_err(to_js_err)?;
        if live_hpf_enabled.unwrap_or(false) {
            inner.set_live_hpf(true);
        }
        Ok(Self { inner })
    }

    pub fn set_live_hpf(&mut self, enabled: bool) {
        self.inner.set_live_hpf(enabled);
    }

    pub fn set_live_agc(
        &mut self,
        enabled: bool,
        target_rms_db: f32,
        max_boost_db: f32,
        manual_boost_db: f32,
        noise_floor_db: f32,
    ) {
        self.inner.set_live_agc(LiveAgcConfig {
            enabled,
            target_rms_db,
            max_boost_db,
            min_gain_db: -6.0,
            manual_boost_db,
            noise_floor_db,
        });
    }

    pub fn set_live_agc_noise_floor(&mut self, noise_floor_db: f32) {
        self.inner.set_live_agc_noise_floor(noise_floor_db);
    }

    pub fn set_live_agc_controls(
        &mut self,
        enabled: bool,
        target_rms_db: f32,
        max_boost_db: f32,
        manual_boost_db: f32,
    ) {
        self.inner
            .set_live_agc_controls(enabled, target_rms_db, max_boost_db, manual_boost_db);
    }

    pub fn set_live_stream_mode(&mut self, enabled: bool) {
        self.inner.set_live_stream_mode(enabled);
    }

    pub fn set_live_gate_open_hint(&mut self, gate_open: bool) {
        self.inner.set_live_gate_open_hint(gate_open);
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<JsValue, JsValue> {
        let frames: Vec<JsFrame> = self
            .inner
            .push(samples)
            .map_err(to_js_err)?
            .into_iter()
            .map(JsFrame::from)
            .collect();
        serde_wasm_bindgen::to_value(&frames).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn flush(&mut self) -> Result<JsValue, JsValue> {
        let frames: Vec<JsFrame> = self
            .inner
            .flush()
            .map_err(to_js_err)?
            .into_iter()
            .map(JsFrame::from)
            .collect();
        serde_wasm_bindgen::to_value(&frames).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Real-time dual-path chord decoder: forward filtering + fixed-lag Viterbi.
#[wasm_bindgen]
pub struct WasmLiveDecoder {
    inner: CoreLiveDecoder,
}

#[wasm_bindgen]
impl WasmLiveDecoder {
    #[wasm_bindgen(constructor)]
    pub fn new(
        lag: Option<usize>,
        self_transition_min: Option<f64>,
        self_transition_max: Option<f64>,
    ) -> Result<Self, JsValue> {
        let inner = CoreLiveDecoder::new(LiveDecoderConfig {
            lag: lag.unwrap_or(2),
            self_transition_min: self_transition_min.unwrap_or(0.20),
            self_transition_max: self_transition_max.unwrap_or(0.97),
        })
        .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    pub fn step(
        &mut self,
        chord_log_probs: &[f32],
        bass_log_probs: &[f32],
        boundary_prob: f32,
    ) -> Result<JsValue, JsValue> {
        let c_arr: [f32; NUM_CHORD_STATES] = chord_log_probs
            .try_into()
            .map_err(|_| JsValue::from_str("chord_log_probs length mismatch"))?;
        let b_arr: [f32; NUM_BASS_CLASSES] = bass_log_probs
            .try_into()
            .map_err(|_| JsValue::from_str("bass_log_probs length mismatch"))?;
        let out = JsLiveDecision::from(self.inner.step(&FrameEmission {
            chord_log_probs: c_arr,
            bass_log_probs: b_arr,
            boundary_prob,
        }));
        serde_wasm_bindgen::to_value(&out).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_live_gated(
        &mut self,
        chord_log_probs: &[f32],
        bass_log_probs: &[f32],
        boundary_prob: f32,
        gate_open: bool,
        min_chord_confidence: Option<f32>,
        live_no_chord_entry_prob: Option<f64>,
        live_no_chord_stay_prob: Option<f64>,
        stay_bias: Option<f64>,
        boundary_release_threshold: Option<f32>,
        vocab_mode: Option<String>,
        maj7_overtone_mask: Option<u16>,
        slash_bass_allowed_by_root: Option<Vec<u16>>,
    ) -> Result<JsValue, JsValue> {
        let c_arr: [f32; NUM_CHORD_STATES] = chord_log_probs
            .try_into()
            .map_err(|_| JsValue::from_str("chord_log_probs length mismatch"))?;
        let b_arr: [f32; NUM_BASS_CLASSES] = bass_log_probs
            .try_into()
            .map_err(|_| JsValue::from_str("bass_log_probs length mismatch"))?;
        let def = LiveGatingOptions::default();
        let mut slash_arr = def.slash_bass_allowed_by_root;
        if let Some(masks) = slash_bass_allowed_by_root {
            if masks.len() == NUM_ROOTS {
                slash_arr.copy_from_slice(&masks);
            }
        }
        let parsed_vocab = vocab_mode
            .as_deref()
            .map(LiveVocabMode::from_name)
            .unwrap_or(def.vocab_mode);
        let opts = LiveGatingOptions {
            gate_open,
            min_chord_confidence: min_chord_confidence.unwrap_or(def.min_chord_confidence),
            live_no_chord_entry_prob: live_no_chord_entry_prob
                .unwrap_or(def.live_no_chord_entry_prob),
            live_no_chord_stay_prob: live_no_chord_stay_prob.unwrap_or(def.live_no_chord_stay_prob),
            closed_gate_n_boost: def.closed_gate_n_boost,
            stay_bias: stay_bias.unwrap_or(def.stay_bias),
            boundary_release_threshold: boundary_release_threshold
                .unwrap_or(def.boundary_release_threshold),
            vocab_mode: parsed_vocab,
            maj7_overtone_mask: maj7_overtone_mask.unwrap_or(0),
            slash_bass_allowed_by_root: slash_arr,
        };
        let out = JsLiveDecision::from(self.inner.step_live_gated(
            &FrameEmission {
                chord_log_probs: c_arr,
                bass_log_probs: b_arr,
                boundary_prob,
            },
            &opts,
        ));
        serde_wasm_bindgen::to_value(&out).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn flush(&mut self) -> Result<JsValue, JsValue> {
        let committed: Vec<JsCommitted> = self
            .inner
            .flush()
            .into_iter()
            .map(|c| JsCommitted {
                frame_index: c.frame_index,
                state: c.chord.state,
                bass: c.chord.bass,
                symbol: c.chord.to_symbol(),
            })
            .collect();
        serde_wasm_bindgen::to_value(&committed).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Offline Factored HSMM (`D_max = 64` + geometric tail `p_tail`).
#[wasm_bindgen]
pub struct WasmFactoredHsmm {
    inner: CoreFactoredHsmm,
}

#[wasm_bindgen]
impl WasmFactoredHsmm {
    pub fn default_guitar() -> Self {
        Self {
            inner: CoreFactoredHsmm::default_guitar(),
        }
    }

    pub fn custom(
        num_states: usize,
        d_max: usize,
        p_tail: f64,
        log_init: &[f64],
        log_trans: &[f64],
        log_dur: &[f64],
    ) -> Result<Self, JsValue> {
        let inner = CoreFactoredHsmm::new(
            num_states,
            d_max,
            p_tail,
            log_init.to_vec(),
            log_trans.to_vec(),
            log_dur.to_vec(),
        )
        .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    pub fn decode(
        &self,
        chord_lp_flat: &[f32],
        num_frames: usize,
        bass_lp_flat: Option<Vec<f32>>,
    ) -> Result<JsValue, JsValue> {
        let s_cnt = self.inner.num_states();
        if chord_lp_flat.len() != num_frames * s_cnt {
            return Err(JsValue::from_str("chord_lp_flat length mismatch"));
        }
        let slices: Vec<&[f32]> = (0..num_frames)
            .map(|t| &chord_lp_flat[t * s_cnt..(t + 1) * s_cnt])
            .collect();
        let bass_rows: Option<Vec<[f32; NUM_BASS_CLASSES]>> = match bass_lp_flat {
            Some(bf) => {
                if bf.len() != num_frames * NUM_BASS_CLASSES {
                    return Err(JsValue::from_str("bass_lp_flat length mismatch"));
                }
                let mut rows = Vec::with_capacity(num_frames);
                for t in 0..num_frames {
                    let row: [f32; NUM_BASS_CLASSES] = bf
                        [t * NUM_BASS_CLASSES..(t + 1) * NUM_BASS_CLASSES]
                        .try_into()
                        .map_err(|_| JsValue::from_str("bass row error"))?;
                    rows.push(row);
                }
                Some(rows)
            }
            None => None,
        };
        let res = self
            .inner
            .decode_raw(&slices, bass_rows.as_deref())
            .map_err(to_js_err)?;
        let out = JsHsmmResult {
            total_score: res.total_score,
            frame_states: res.frame_states,
            segments: res.segments,
        };
        serde_wasm_bindgen::to_value(&out).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

/// Multi-tuning algorithmic voicing & Smart Auto-Capo solver.
#[wasm_bindgen]
pub struct WasmVoicingSolver {
    inner: CoreVoicingEngine,
}

#[wasm_bindgen]
impl WasmVoicingSolver {
    #[wasm_bindgen(constructor)]
    pub fn new(chords_db_json: Option<String>) -> Result<Self, JsValue> {
        let anchors = match chords_db_json {
            Some(j) => ChordsDbAnchorSet::from_json_str(&j).map_err(to_js_err)?,
            None => ChordsDbAnchorSet::default(),
        };
        Ok(Self {
            inner: CoreVoicingEngine::new(anchors),
        })
    }

    pub fn new_musical(chords_db_json: Option<String>) -> Result<Self, JsValue> {
        let anchors = match chords_db_json {
            Some(j) => Some(ChordsDbAnchorSet::from_json_str(&j).map_err(to_js_err)?),
            None => None,
        };
        Ok(Self {
            inner: CoreVoicingEngine::new_musical(anchors),
        })
    }

    pub fn generate_candidates(
        &self,
        state: usize,
        bass: Option<u8>,
        tuning: &str,
        capo: u8,
        profile: &str,
    ) -> Result<JsValue, JsValue> {
        let t = parse_tuning(tuning)?;
        let p = parse_profile(profile)?;
        let cands = self
            .inner
            .generate_candidates(ChordLabel::from_state(state, bass), t, capo, p)
            .map_err(to_js_err)?;
        let out: Vec<JsVoicing> = cands.iter().map(JsVoicing::from).collect();
        serde_wasm_bindgen::to_value(&out).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn optimize_progression(
        &self,
        chords_js: JsValue,
        tuning: &str,
        capo: u8,
        profile: &str,
    ) -> Result<JsValue, JsValue> {
        let t = parse_tuning(tuning)?;
        let p = parse_profile(profile)?;
        let inputs: Vec<JsChordInput> = serde_wasm_bindgen::from_value(chords_js)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let labels: Vec<ChordLabel> = inputs
            .into_iter()
            .map(|c| ChordLabel::from_state(c.state, c.bass))
            .collect();
        let (total_cost, voicings) = self
            .inner
            .optimize_progression(&labels, t, capo, p)
            .map_err(to_js_err)?;
        let out = JsProgressionResult {
            total_cost,
            voicings: voicings.iter().map(JsVoicing::from).collect(),
        };
        serde_wasm_bindgen::to_value(&out).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn optimize_auto_capo(
        &self,
        chords_js: JsValue,
        tuning: &str,
        profile: &str,
    ) -> Result<JsValue, JsValue> {
        let t = parse_tuning(tuning)?;
        let p = parse_profile(profile)?;
        let inputs: Vec<JsChordInput> = serde_wasm_bindgen::from_value(chords_js)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let labels: Vec<ChordLabel> = inputs
            .into_iter()
            .map(|c| ChordLabel::from_state(c.state, c.bass))
            .collect();
        let res = self
            .inner
            .optimize_auto_capo(&labels, t, p)
            .map_err(to_js_err)?;
        let out = JsAutoCapoResult {
            best_capo: res.best_capo,
            best_objective: res.best_objective,
            capo_objectives: res.capo_objectives.to_vec(),
            best_voicings: res.best_voicings.iter().map(JsVoicing::from).collect(),
        };
        serde_wasm_bindgen::to_value(&out).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

/// Causal online voicing selector for Live Mic mode.
#[wasm_bindgen]
pub struct WasmLiveVoicingTracker {
    inner: CoreLiveVoicingTracker,
}

#[wasm_bindgen]
impl WasmLiveVoicingTracker {
    #[wasm_bindgen(constructor)]
    pub fn new(
        tuning: &str,
        capo: u8,
        profile: &str,
        chords_db_json: Option<String>,
    ) -> Result<Self, JsValue> {
        let t = parse_tuning(tuning)?;
        let p = parse_profile(profile)?;
        let anchors = match chords_db_json {
            Some(j) => ChordsDbAnchorSet::from_json_str(&j).map_err(to_js_err)?,
            None => ChordsDbAnchorSet::default(),
        };
        let inner = CoreLiveVoicingTracker::new(CoreVoicingEngine::new(anchors), t, capo, p)
            .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    pub fn new_musical(
        tuning: &str,
        capo: u8,
        profile: &str,
        chords_db_json: Option<String>,
    ) -> Result<Self, JsValue> {
        let t = parse_tuning(tuning)?;
        let p = parse_profile(profile)?;
        let anchors = match chords_db_json {
            Some(j) => Some(ChordsDbAnchorSet::from_json_str(&j).map_err(to_js_err)?),
            None => None,
        };
        let inner =
            CoreLiveVoicingTracker::new(CoreVoicingEngine::new_musical(anchors), t, capo, p)
                .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    pub fn step(&mut self, state: usize, bass: Option<u8>) -> Result<JsValue, JsValue> {
        let v = self
            .inner
            .step(ChordLabel::from_state(state, bass))
            .map_err(to_js_err)?;
        let out = JsVoicing::from(&v);
        serde_wasm_bindgen::to_value(&out).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

fn parse_noise_preset(preset: &str) -> Result<NoiseGatePreset, JsValue> {
    match preset.trim().to_ascii_lowercase().as_str() {
        "quiet" | "studio" | "tenang" => Ok(NoiseGatePreset::Quiet),
        "normal" | "default" => Ok(NoiseGatePreset::Normal),
        "noisy" | "bising" => Ok(NoiseGatePreset::Noisy),
        other => Err(JsValue::from_str(&format!(
            "unknown noise gate preset '{other}'"
        ))),
    }
}

/// Live Mic Adaptive RMS + Log-HPS Harmonicity Gate (`RFC-0006`).
#[wasm_bindgen]
pub struct WasmLiveNoiseGate {
    inner: CoreLiveNoiseGate,
}

#[wasm_bindgen]
impl WasmLiveNoiseGate {
    #[wasm_bindgen(constructor)]
    pub fn new(
        preset: Option<String>,
        open_db: Option<f32>,
        min_harmonicity: Option<f32>,
        harmonic_gate_enabled: Option<bool>,
        enabled: Option<bool>,
    ) -> Result<Self, JsValue> {
        let p = match preset {
            Some(ref s) => parse_noise_preset(s)?,
            None => NoiseGatePreset::Normal,
        };
        let mut cfg = NoiseGateConfig::from_preset(p);
        if let Some(db) = open_db {
            cfg.open_db = db;
        }
        if let Some(mh) = min_harmonicity {
            cfg.min_harmonicity = mh;
        }
        if let Some(hg) = harmonic_gate_enabled {
            cfg.harmonic_gate_enabled = hg;
        }
        if let Some(en) = enabled {
            cfg.enabled = en;
        }
        Ok(Self {
            inner: CoreLiveNoiseGate::new(cfg),
        })
    }

    pub fn update_config(
        &mut self,
        open_db: f32,
        min_harmonicity: f32,
        max_spectral_flatness: f32,
        harmonic_gate_enabled: bool,
        enabled: bool,
    ) {
        let mut cfg = self.inner.config();
        cfg.open_db = open_db;
        cfg.min_harmonicity = min_harmonicity;
        cfg.max_spectral_flatness = max_spectral_flatness;
        cfg.harmonic_gate_enabled = harmonic_gate_enabled;
        cfg.enabled = enabled;
        self.inner.set_config(cfg);
    }

    pub fn set_auto_calibrate(&mut self, enabled: bool) {
        self.inner.set_auto_calibrate(enabled);
    }

    pub fn set_switches(&mut self, enabled: bool, harmonic_gate_enabled: bool) {
        self.inner.set_switches(enabled, harmonic_gate_enabled);
    }

    pub fn apply_manual_override(
        &mut self,
        open_db: f32,
        min_harmonicity: f32,
        max_spectral_flatness: f32,
    ) {
        self.inner
            .apply_manual_override(open_db, min_harmonicity, max_spectral_flatness);
    }

    pub fn clear_manual_override(&mut self) {
        self.inner.clear_manual_override();
    }

    pub fn set_auto_open_ceiling_db(&mut self, ceiling_db: f32) {
        self.inner.set_auto_open_ceiling_db(ceiling_db);
    }

    pub fn process_frame(&mut self, rms_db: f32, raw_log_cqt: &[f32]) -> Result<JsValue, JsValue> {
        let arr: [f32; NUM_CQT_BINS] = raw_log_cqt
            .try_into()
            .map_err(|_| JsValue::from_str("raw_log_cqt length mismatch (expected 144)"))?;
        let dec = self.inner.process_frame(rms_db, &arr);
        serde_wasm_bindgen::to_value(&dec).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn process_frame_with_agc(
        &mut self,
        raw_rms_db: f32,
        raw_log_cqt: &[f32],
        agc_gain_db: f32,
    ) -> Result<JsValue, JsValue> {
        let arr: [f32; NUM_CQT_BINS] = raw_log_cqt
            .try_into()
            .map_err(|_| JsValue::from_str("raw_log_cqt length mismatch (expected 144)"))?;
        let dec = self
            .inner
            .process_frame_with_agc(raw_rms_db, &arr, agc_gain_db);
        serde_wasm_bindgen::to_value(&dec).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn begin_calibration(&mut self) {
        self.inner.begin_calibration();
    }

    pub fn finish_calibration(&mut self) -> Result<JsValue, JsValue> {
        let res = self.inner.finish_calibration();
        serde_wasm_bindgen::to_value(&res).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Live Mic 4-Layer Smooth Chord Tracking Engine (`RFC-0007`).
#[wasm_bindgen]
pub struct WasmLiveSmoother {
    inner: CoreLiveChordSmoother,
}

#[wasm_bindgen]
impl WasmLiveSmoother {
    #[wasm_bindgen(constructor)]
    pub fn new(preset: Option<String>, enabled: Option<bool>) -> Self {
        let p = preset
            .as_deref()
            .map(LiveStabilityPreset::from_name)
            .unwrap_or(LiveStabilityPreset::Balanced);
        let mut cfg = LiveSmootherConfig::from_preset(p);
        if let Some(en) = enabled {
            cfg.enabled = en;
        }
        Self {
            inner: CoreLiveChordSmoother::new(cfg),
        }
    }

    pub fn set_preset(&mut self, preset: &str, enabled: bool) {
        let p = LiveStabilityPreset::from_name(preset);
        let mut cfg = LiveSmootherConfig::from_preset(p);
        cfg.enabled = enabled;
        self.inner.set_config(cfg);
    }

    pub fn set_min_confidence(&mut self, min_conf: f32) {
        self.inner.set_min_confidence(min_conf);
    }

    pub fn set_vocab_mode(&mut self, vocab_mode: &str) {
        self.inner
            .set_vocab_mode(LiveVocabMode::from_name(vocab_mode));
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn observe_skipped_frame(&mut self, raw_log_cqt: &[f32], rms_db: f32, gate_open: bool) {
        self.inner
            .observe_skipped_frame(raw_log_cqt, rms_db, gate_open);
    }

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
    ) -> Result<JsValue, JsValue> {
        if raw_chord_log_probs.len() != NUM_CHORD_STATES {
            return Err(JsValue::from_str(
                "raw_chord_log_probs length mismatch (expected 133)",
            ));
        }
        if raw_log_cqt.len() != NUM_CQT_BINS {
            return Err(JsValue::from_str(
                "raw_log_cqt length mismatch (expected 144)",
            ));
        }
        let out = self.inner.pre_decode(
            raw_chord_log_probs,
            boundary_prob,
            raw_log_cqt,
            rms_db,
            harmonicity_score,
            spectral_flatness,
            gate_open,
            open_db,
        );
        serde_wasm_bindgen::to_value(&out).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn post_decode(
        &mut self,
        raw_state: usize,
        raw_bass: Option<u8>,
        frame_index: usize,
        gate_open: bool,
        transient_hold_active: bool,
    ) -> Result<JsValue, JsValue> {
        let dec = self.inner.post_decode(
            raw_state,
            raw_bass,
            frame_index,
            gate_open,
            transient_hold_active,
        );
        serde_wasm_bindgen::to_value(&dec).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

/// Returns canonical Live Mic stability preset parameters directly from Rust (`RFC-0009`).
#[wasm_bindgen]
pub fn get_live_stability_presets() -> Result<JsValue, JsValue> {
    let specs = LiveStabilityPreset::all_specs();
    serde_wasm_bindgen::to_value(&specs).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Evaluates the `< 0.05 ms` causal Live Mic acoustic side-channel (`RFC-0009`) on `1.0x` pre-AGC CQT.
#[wasm_bindgen]
pub fn evaluate_live_side_channel(
    raw_log_cqt_1x: &[f32],
    gate_open: bool,
    prev_solo_streak: u32,
) -> Result<JsValue, JsValue> {
    let arr: [f32; NUM_CQT_BINS] = raw_log_cqt_1x
        .try_into()
        .map_err(|_| JsValue::from_str("raw_log_cqt_1x length mismatch (expected 144)"))?;
    let out = core_eval_side_channel(&arr, gate_open, prev_solo_streak);
    serde_wasm_bindgen::to_value(&out).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Offline File Studio Song Decoder (`Stage 06O`, 0-GPU) combining boundary-coupled
/// margin-adaptive HSMM + segment-interior tail-free cardinality-neutral acoustic rescore +
/// `P1.4a` Power5 protection + verified bass-root coherence. Returns the exact same JSON shape as
/// `WasmFactoredHsmm::decode` (`{ total_score, frame_states, segments }`).
#[wasm_bindgen]
pub fn decode_studio_song_wasm(
    raw_log_probs_flat: &[f32],
    bass_log_probs_flat: &[f32],
    boundary_probs: &[f32],
    raw_log_cqt_flat: &[f32],
    hop_sec: f32,
    vocab_mode: Option<String>,
) -> Result<JsValue, JsValue> {
    let mode = vocab_mode
        .as_deref()
        .map(StudioVocabMode::from_name)
        .unwrap_or(StudioVocabMode::Pro);
    let res = core_decode_studio_song(
        raw_log_probs_flat,
        bass_log_probs_flat,
        boundary_probs,
        raw_log_cqt_flat,
        hop_sec,
        mode,
    )
    .map_err(to_js_err)?;
    let out = JsHsmmResult {
        total_score: res.total_score,
        frame_states: res.frame_states,
        segments: res.segments,
    };
    serde_wasm_bindgen::to_value(&out).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Octave-Order low-CQT fundamental guard (`bins 0..66`, `D2..G#4`) exported for File Studio
/// slash-bass post-filtering without touching `FactoredHsmm` (`Stage 06N`).
#[wasm_bindgen]
pub fn is_slash_bass_octave_verified_wasm(
    raw_log_cqt_1x: &[f32],
    root_pc: u8,
    bass_pc: u8,
) -> bool {
    let Ok(arr): Result<[f32; NUM_CQT_BINS], _> = raw_log_cqt_1x.try_into() else {
        return false;
    };
    let whitened = compute_whitened_cqt_1x(&arr);
    verify_octave_order_slash_bass(&whitened, root_pc, bass_pc)
}

/// Two-Stage "Verify-Before-Display" Beginner Precision Verifier (`RFC-0010`).
#[wasm_bindgen]
pub struct WasmTwoStageVerifier {
    inner: CoreTwoStageVerifier,
}

#[wasm_bindgen]
impl WasmTwoStageVerifier {
    #[wasm_bindgen(constructor)]
    pub fn new(vocab_mode: Option<String>, slash_enabled: Option<bool>) -> Self {
        let vm = vocab_mode
            .as_deref()
            .map(LiveVocabMode::from_name)
            .unwrap_or(LiveVocabMode::Simple);
        let cfg = TwoStageConfig {
            vocab_mode: vm,
            slash_enabled: slash_enabled.unwrap_or(false),
            ..TwoStageConfig::default()
        };
        Self {
            inner: CoreTwoStageVerifier::new(cfg),
        }
    }

    pub fn set_vocab_mode(&mut self, vocab_mode: &str) {
        self.inner
            .set_vocab_mode(LiveVocabMode::from_name(vocab_mode));
    }

    pub fn set_slash_enabled(&mut self, slash_enabled: bool) {
        self.inner.set_slash_enabled(slash_enabled);
    }

    pub fn set_fusion_params(&mut self, alpha: f32, eps: f32, temperature: f32) {
        self.inner.set_fusion_params(alpha, eps, temperature);
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn reset_latch(&mut self) {
        self.inner.reset_latch();
    }

    pub fn observe_skipped_hop(
        &mut self,
        gate_open: bool,
        rms_db: f32,
    ) -> Result<JsValue, JsValue> {
        let dec = self.inner.observe_skipped_hop(gate_open, rms_db);
        serde_wasm_bindgen::to_value(&dec).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        probs133: &[f32],
        bass_probs: &[f32],
        raw_log_cqt_1x: &[f32],
        gate_open: bool,
        rms_db: f32,
        harmonicity: f32,
        positive_flux: f32,
    ) -> Result<JsValue, JsValue> {
        self.step_with_boundary(
            probs133,
            bass_probs,
            raw_log_cqt_1x,
            gate_open,
            rms_db,
            harmonicity,
            positive_flux,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_with_boundary(
        &mut self,
        probs133: &[f32],
        bass_probs: &[f32],
        raw_log_cqt_1x: &[f32],
        gate_open: bool,
        rms_db: f32,
        harmonicity: f32,
        positive_flux: f32,
        boundary_prob: f32,
    ) -> Result<JsValue, JsValue> {
        let p_arr: [f32; NUM_CHORD_STATES] = probs133
            .try_into()
            .map_err(|_| JsValue::from_str("probs133 length mismatch (expected 133)"))?;
        let b_arr: [f32; NUM_BASS_CLASSES] = bass_probs
            .try_into()
            .map_err(|_| JsValue::from_str("bass_probs length mismatch (expected 13)"))?;
        let cqt_arr: [f32; NUM_CQT_BINS] = raw_log_cqt_1x
            .try_into()
            .map_err(|_| JsValue::from_str("raw_log_cqt_1x length mismatch (expected 144)"))?;
        let dec = self.inner.step_with_boundary(
            &p_arr,
            &b_arr,
            &cqt_arr,
            gate_open,
            rms_db,
            harmonicity,
            positive_flux,
            boundary_prob,
        );
        serde_wasm_bindgen::to_value(&dec).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}
