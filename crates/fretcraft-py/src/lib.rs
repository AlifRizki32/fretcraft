//! PyO3 Python / NumPy bindings for `fretcraft-core`.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use fretcraft_core::cqt::{CausalWindow, CqtConfig, CqtEngine as CoreCqtEngine};
use fretcraft_core::resample::{
    resample_batch as core_resample_batch, AudioResampler as CoreResampler,
};
use fretcraft_core::stream::{Frame, StreamConfig, StreamProcessor as CoreStreamProcessor};
use fretcraft_core::tuning::TuningConfig;
use fretcraft_core::viterbi::{
    decode_chord_state as core_decode_chord_state, encode_chord_state as core_encode_chord_state,
    ChordLabel, ChordQuality, FactoredHsmm as CoreFactoredHsmm, FrameEmission,
    LiveDecoder as CoreLiveDecoder, LiveDecoderConfig, LiveFrameDecision,
};
use fretcraft_core::voicing::{
    BarreType, ChordsDbAnchorSet, LiveVoicingTracker as CoreLiveVoicingTracker,
    OptimizationProfile, Tuning, Voicing, VoicingEngine as CoreVoicingEngine,
};
use fretcraft_core::{
    FretCraftError, HOP_SIZE, NO_CHORD_STATE, NUM_BASS_CLASSES, NUM_CHORD_STATES, NUM_CQT_BINS,
    TARGET_SAMPLE_RATE,
};

fn to_py_err(err: FretCraftError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn parse_window(
    window: &str,
    rho: Option<f64>,
    m: Option<u32>,
    p: Option<f64>,
    gamma_hz: Option<f64>,
) -> PyResult<CausalWindow> {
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
            return Err(PyValueError::new_err(format!(
                "unknown causal window '{other}' (expected sym_hann, asym_dual_hann, causal_gammatone, hybrid_asym_vqt)"
            )));
        }
    };
    w.validate().map_err(to_py_err)?;
    Ok(w)
}

fn parse_tuning(tuning: &str) -> PyResult<Tuning> {
    match tuning.trim().to_ascii_lowercase().as_str() {
        "eadgbe" | "standard" => Ok(Tuning::Eadgbe),
        "drop_d" | "drop-d" | "dropd" => Ok(Tuning::DropD),
        "eb_standard" | "eb-standard" | "eb" | "ebstandard" => Ok(Tuning::EbStandard),
        "dadgad" => Ok(Tuning::Dadgad),
        "open_g" | "open-g" | "openg" => Ok(Tuning::OpenG),
        other => Err(PyValueError::new_err(format!(
            "unknown tuning '{other}' (expected eadgbe, drop_d, eb_standard, dadgad, open_g)"
        ))),
    }
}

fn parse_profile(profile: &str) -> PyResult<OptimizationProfile> {
    match profile.trim().to_ascii_lowercase().as_str() {
        "beginner" | "pemula" => Ok(OptimizationProfile::Beginner),
        "intermediate_advanced" | "intermediate" | "advanced" | "mahir" | "menengah" => {
            Ok(OptimizationProfile::IntermediateAdvanced)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown optimization profile '{other}' (expected beginner or intermediate_advanced)"
        ))),
    }
}

fn barre_str(b: BarreType) -> &'static str {
    match b {
        BarreType::None => "none",
        BarreType::Partial => "partial",
        BarreType::Full => "full",
    }
}

fn tuning_str(t: Tuning) -> &'static str {
    match t {
        Tuning::Eadgbe => "eadgbe",
        Tuning::DropD => "drop_d",
        Tuning::EbStandard => "eb_standard",
        Tuning::Dadgad => "dadgad",
        Tuning::OpenG => "open_g",
    }
}

fn frames_2d<'py>(
    py: Python<'py>,
    frames: Vec<[f32; NUM_CQT_BINS]>,
) -> PyResult<Py<PyArray2<f32>>> {
    let t_len = frames.len();
    let mut flat = Vec::with_capacity(t_len * NUM_CQT_BINS);
    for row in frames {
        flat.extend_from_slice(&row);
    }
    let arr1 = PyArray1::from_vec(py, flat);
    let arr2 = arr1
        .reshape((t_len, NUM_CQT_BINS))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr2.unbind())
}

fn frame_to_py_dict(py: Python<'_>, f: Frame) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("frame_index", f.frame_index)?;
    d.set_item("timestamp_sec", f.timestamp_sec)?;
    d.set_item(
        "raw_log_cqt",
        PyArray1::from_slice(py, &f.raw_log_cqt).unbind(),
    )?;
    d.set_item(
        "tuned_log_cqt",
        PyArray1::from_slice(py, &f.tuned_log_cqt).unbind(),
    )?;
    d.set_item("tuning_cents", f.tuning_cents)?;
    d.set_item("tuning_confidence", f.tuning_confidence)?;
    Ok(d.unbind())
}

fn voicing_to_py_dict(py: Python<'_>, v: &Voicing) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("state", v.state)?;
    d.set_item("tuning", tuning_str(v.tuning))?;
    d.set_item("capo", v.capo)?;
    let frets: Vec<i8> = v
        .frets
        .iter()
        .map(|f| f.map_or(-1_i8, |fv| fv as i8))
        .collect();
    d.set_item("frets", frets)?;
    let fingers: Vec<usize> = v.fingers.iter().map(|&f| usize::from(f)).collect();
    d.set_item("fingers", fingers)?;
    d.set_item("barre", barre_str(v.barre))?;
    d.set_item("is_open_anchor", v.is_open_anchor)?;
    d.set_item("span_mm", v.span_mm)?;
    d.set_item("cost_total", v.cost.total)?;
    let breakdown = PyDict::new(py);
    breakdown.set_item("stretch_mm_cost", v.cost.stretch_mm_cost)?;
    breakdown.set_item("barre_cost", v.cost.barre_cost)?;
    breakdown.set_item("finger_weakness_cost", v.cost.finger_weakness_cost)?;
    breakdown.set_item("rhc_cost", v.cost.rhc_cost)?;
    breakdown.set_item("register_and_bass_cost", v.cost.register_and_bass_cost)?;
    breakdown.set_item("total", v.cost.total)?;
    d.set_item("cost_breakdown", breakdown)?;
    Ok(d.unbind())
}

fn live_decision_to_py_dict(py: Python<'_>, out: LiveFrameDecision) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("frame_index", out.frame_index)?;
    d.set_item("tentative_state", out.tentative.state)?;
    d.set_item("tentative_bass", out.tentative.bass)?;
    d.set_item("tentative_symbol", out.tentative.to_symbol())?;
    d.set_item("tentative_confidence", out.tentative_confidence)?;
    d.set_item("top2_state", out.top2_hint.0.state)?;
    d.set_item("top2_bass", out.top2_hint.0.bass)?;
    d.set_item("top2_symbol", out.top2_hint.0.to_symbol())?;
    d.set_item("top2_confidence", out.top2_hint.1)?;
    if let Some(c) = out.committed {
        let cd = PyDict::new(py);
        cd.set_item("frame_index", c.frame_index)?;
        cd.set_item("state", c.chord.state)?;
        cd.set_item("bass", c.chord.bass)?;
        cd.set_item("symbol", c.chord.to_symbol())?;
        d.set_item("committed", cd)?;
    } else {
        d.set_item("committed", py.None())?;
    }
    Ok(d.unbind())
}

/// Encodes `(root, quality_idx)` into a factored state index `0..132`.
#[pyfunction]
fn encode_chord_state(root: u8, quality_idx: usize) -> PyResult<usize> {
    let q = ChordQuality::from_index(quality_idx)
        .ok_or_else(|| PyValueError::new_err(format!("invalid quality_idx={quality_idx}")))?;
    Ok(core_encode_chord_state(root, q))
}

/// Decodes a factored chord state index `0..133` into `(root, quality_idx)` or `None` for `N`.
#[pyfunction]
fn decode_chord_state(state: usize) -> Option<(u8, usize)> {
    core_decode_chord_state(state).map(|(r, q)| (r, q as usize))
}

/// Formats `(state, bass)` into a standard chord symbol (e.g. `"C"`, `"F#m"`, `"D/F#"`, `"N"`).
#[pyfunction]
#[pyo3(signature = (state, bass=None))]
fn chord_symbol(state: usize, bass: Option<u8>) -> String {
    ChordLabel::from_state(state, bass).to_symbol()
}

/// Batch sinc resampling (`rubato::SincFixedIn`, `sinc_len = 64`) targeting `22_050 Hz`.
#[pyfunction]
fn resample_batch<'py>(
    py: Python<'py>,
    input_sr: u32,
    samples: PyReadonlyArray1<'py, f32>,
) -> PyResult<Py<PyArray1<f32>>> {
    let slice = samples.as_slice()?;
    let out = core_resample_batch(input_sr, slice).map_err(to_py_err)?;
    Ok(out.into_pyarray(py).unbind())
}

/// Persistent streaming resampler (`22_050`, `44_100`, or `48_000` Hz -> `22_050 Hz`).
#[pyclass(name = "AudioResampler", unsendable)]
struct PyAudioResampler {
    inner: CoreResampler,
}

#[pymethods]
impl PyAudioResampler {
    #[new]
    #[pyo3(signature = (input_sr, chunk_size=512))]
    fn new(input_sr: u32, chunk_size: usize) -> PyResult<Self> {
        let inner = CoreResampler::with_chunk_size(input_sr, chunk_size).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn push<'py>(
        &mut self,
        py: Python<'py>,
        samples: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Py<PyArray1<f32>>> {
        let slice = samples.as_slice()?;
        let out = self.inner.push(slice).map_err(to_py_err)?;
        Ok(out.into_pyarray(py).unbind())
    }

    fn flush<'py>(&mut self, py: Python<'py>) -> PyResult<Py<PyArray1<f32>>> {
        let out = self.inner.flush().map_err(to_py_err)?;
        Ok(out.into_pyarray(py).unbind())
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn output_delay(&self) -> usize {
        self.inner.output_delay()
    }
}

/// 6-Octave `D2–C#8` CQT / Hybrid Asym-VQT batch engine (`log1p` raw features).
#[pyclass(name = "CqtEngine")]
struct PyCqtEngine {
    inner: CoreCqtEngine,
}

#[pymethods]
impl PyCqtEngine {
    #[new]
    #[pyo3(signature = (window="asym_dual_hann", rho=None, m=None, p=None, gamma_hz=None, hop_size=1024))]
    fn new(
        window: &str,
        rho: Option<f64>,
        m: Option<u32>,
        p: Option<f64>,
        gamma_hz: Option<f64>,
        hop_size: usize,
    ) -> PyResult<Self> {
        let win = parse_window(window, rho, m, p, gamma_hz)?;
        let inner = CoreCqtEngine::new(CqtConfig {
            window: win,
            hop_size,
        })
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn compute_batch_log1p<'py>(
        &mut self,
        py: Python<'py>,
        samples: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Py<PyArray2<f32>>> {
        let slice = samples.as_slice()?;
        let frames = self.inner.compute_batch_log1p(slice);
        frames_2d(py, frames)
    }

    fn compute_batch_linear<'py>(
        &mut self,
        py: Python<'py>,
        samples: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Py<PyArray2<f32>>> {
        let slice = samples.as_slice()?;
        let frames = self.inner.compute_batch_linear(slice);
        frames_2d(py, frames)
    }

    fn theoretical_group_delay_samples(&self) -> f64 {
        self.inner.theoretical_group_delay_samples()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Streaming DSP + Tuning + Lanczos-3 frontend processor.
#[pyclass(name = "StreamProcessor", unsendable)]
struct PyStreamProcessor {
    inner: CoreStreamProcessor,
}

#[pymethods]
impl PyStreamProcessor {
    #[new]
    #[pyo3(signature = (
        input_sample_rate=22050,
        window="asym_dual_hann",
        rho=None,
        m=None,
        p=None,
        gamma_hz=None,
        hop_size=1024,
        enable_tuning_compensation=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        input_sample_rate: u32,
        window: &str,
        rho: Option<f64>,
        m: Option<u32>,
        p: Option<f64>,
        gamma_hz: Option<f64>,
        hop_size: usize,
        enable_tuning_compensation: bool,
    ) -> PyResult<Self> {
        let win = parse_window(window, rho, m, p, gamma_hz)?;
        let cfg = StreamConfig {
            input_sample_rate,
            cqt: CqtConfig {
                window: win,
                hop_size,
            },
            tuning: TuningConfig::default(),
            enable_tuning_compensation,
        };
        let inner = CoreStreamProcessor::new(cfg).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn push<'py>(
        &mut self,
        py: Python<'py>,
        samples: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Py<PyList>> {
        let slice = samples.as_slice()?;
        let frames = self.inner.push(slice).map_err(to_py_err)?;
        let list = PyList::empty(py);
        for f in frames {
            list.append(frame_to_py_dict(py, f)?)?;
        }
        Ok(list.unbind())
    }

    fn flush<'py>(&mut self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let frames = self.inner.flush().map_err(to_py_err)?;
        let list = PyList::empty(py);
        for f in frames {
            list.append(frame_to_py_dict(py, f)?)?;
        }
        Ok(list.unbind())
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Resets and processes a full audio buffer, returning stacked `(T, 144)` NumPy arrays.
    fn process_batch_arrays<'py>(
        &mut self,
        py: Python<'py>,
        samples: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Py<PyDict>> {
        self.inner.reset();
        let slice = samples.as_slice()?;
        let mut frames = self.inner.push(slice).map_err(to_py_err)?;
        frames.extend(self.inner.flush().map_err(to_py_err)?);
        let t_len = frames.len();
        let mut raw_flat = Vec::with_capacity(t_len * NUM_CQT_BINS);
        let mut tuned_flat = Vec::with_capacity(t_len * NUM_CQT_BINS);
        let mut cents = Vec::with_capacity(t_len);
        let mut confs = Vec::with_capacity(t_len);
        for f in frames {
            raw_flat.extend_from_slice(&f.raw_log_cqt);
            tuned_flat.extend_from_slice(&f.tuned_log_cqt);
            cents.push(f.tuning_cents);
            confs.push(f.tuning_confidence);
        }
        let d = PyDict::new(py);
        let raw2 = PyArray1::from_vec(py, raw_flat)
            .reshape((t_len, NUM_CQT_BINS))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let tuned2 = PyArray1::from_vec(py, tuned_flat)
            .reshape((t_len, NUM_CQT_BINS))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        d.set_item("raw_log_cqt", raw2.unbind())?;
        d.set_item("tuned_log_cqt", tuned2.unbind())?;
        d.set_item("tuning_cents", cents.into_pyarray(py).unbind())?;
        d.set_item("tuning_confidence", confs.into_pyarray(py).unbind())?;
        Ok(d.unbind())
    }
}

/// Real-time dual-path chord decoder: forward filtering (tentative) + fixed-lag Viterbi.
#[pyclass(name = "LiveDecoder")]
struct PyLiveDecoder {
    inner: CoreLiveDecoder,
}

#[pymethods]
impl PyLiveDecoder {
    #[new]
    #[pyo3(signature = (lag=4, self_transition_min=0.20, self_transition_max=0.97))]
    fn new(lag: usize, self_transition_min: f64, self_transition_max: f64) -> PyResult<Self> {
        let inner = CoreLiveDecoder::new(LiveDecoderConfig {
            lag,
            self_transition_min,
            self_transition_max,
        })
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        chord_log_probs: PyReadonlyArray1<'py, f32>,
        bass_log_probs: PyReadonlyArray1<'py, f32>,
        boundary_prob: f32,
    ) -> PyResult<Py<PyDict>> {
        let c_slice = chord_log_probs.as_slice()?;
        let b_slice = bass_log_probs.as_slice()?;
        let c_arr: [f32; NUM_CHORD_STATES] = c_slice.try_into().map_err(|_| {
            PyValueError::new_err(format!(
                "chord_log_probs must have length {NUM_CHORD_STATES}"
            ))
        })?;
        let b_arr: [f32; NUM_BASS_CLASSES] = b_slice.try_into().map_err(|_| {
            PyValueError::new_err(format!(
                "bass_log_probs must have length {NUM_BASS_CLASSES}"
            ))
        })?;
        let out = self.inner.step(&FrameEmission {
            chord_log_probs: c_arr,
            bass_log_probs: b_arr,
            boundary_prob,
        });
        live_decision_to_py_dict(py, out)
    }

    fn flush<'py>(&mut self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let list = PyList::empty(py);
        for c in self.inner.flush() {
            let cd = PyDict::new(py);
            cd.set_item("frame_index", c.frame_index)?;
            cd.set_item("state", c.chord.state)?;
            cd.set_item("bass", c.chord.bass)?;
            cd.set_item("symbol", c.chord.to_symbol())?;
            list.append(cd)?;
        }
        Ok(list.unbind())
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Offline Factored HSMM (`D_max = 64` + geometric tail `p_tail`).
#[pyclass(name = "FactoredHsmm")]
struct PyFactoredHsmm {
    inner: CoreFactoredHsmm,
}

#[pymethods]
impl PyFactoredHsmm {
    #[staticmethod]
    fn default_guitar() -> Self {
        Self {
            inner: CoreFactoredHsmm::default_guitar(),
        }
    }

    #[staticmethod]
    fn custom(
        num_states: usize,
        d_max: usize,
        p_tail: f64,
        log_init: Vec<f64>,
        log_trans: Vec<f64>,
        log_dur: Vec<f64>,
    ) -> PyResult<Self> {
        let inner = CoreFactoredHsmm::new(num_states, d_max, p_tail, log_init, log_trans, log_dur)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (chord_log_probs, bass_log_probs=None))]
    fn decode<'py>(
        &self,
        py: Python<'py>,
        chord_log_probs: PyReadonlyArray2<'py, f32>,
        bass_log_probs: Option<PyReadonlyArray2<'py, f32>>,
    ) -> PyResult<Py<PyDict>> {
        let shape = chord_log_probs.shape();
        let (t_len, s_cnt) = (shape[0], shape[1]);
        let flat = chord_log_probs.as_slice()?;
        let slices: Vec<&[f32]> = (0..t_len)
            .map(|t| &flat[t * s_cnt..(t + 1) * s_cnt])
            .collect();

        let bass_rows: Option<Vec<[f32; NUM_BASS_CLASSES]>> = match bass_log_probs {
            Some(b_arr) => {
                let bshape = b_arr.shape();
                if bshape[0] != t_len || bshape[1] != NUM_BASS_CLASSES {
                    return Err(PyValueError::new_err(format!(
                        "bass_log_probs shape {:?} != ({t_len}, {NUM_BASS_CLASSES})",
                        bshape
                    )));
                }
                let bflat = b_arr.as_slice()?;
                let mut rows = Vec::with_capacity(t_len);
                for t in 0..t_len {
                    let row: [f32; NUM_BASS_CLASSES] = bflat
                        [t * NUM_BASS_CLASSES..(t + 1) * NUM_BASS_CLASSES]
                        .try_into()
                        .map_err(|_| PyValueError::new_err("bass row slice error"))?;
                    rows.push(row);
                }
                Some(rows)
            }
            None => None,
        };

        let res = self
            .inner
            .decode_raw(&slices, bass_rows.as_deref())
            .map_err(to_py_err)?;

        let out = PyDict::new(py);
        out.set_item("total_score", res.total_score)?;
        out.set_item("frame_states", res.frame_states)?;
        let seg_list = PyList::empty(py);
        for seg in res.segments {
            let sd = PyDict::new(py);
            sd.set_item("state", seg.state)?;
            sd.set_item("start_frame", seg.start_frame)?;
            sd.set_item("duration", seg.duration)?;
            sd.set_item("bass", seg.bass)?;
            seg_list.append(sd)?;
        }
        out.set_item("segments", seg_list)?;
        Ok(out.unbind())
    }
}

/// Multi-tuning algorithmic voicing & Smart Auto-Capo solver.
#[pyclass(name = "VoicingSolver")]
struct PyVoicingSolver {
    inner: CoreVoicingEngine,
}

#[pymethods]
impl PyVoicingSolver {
    #[new]
    #[pyo3(signature = (chords_db_json=None))]
    fn new(chords_db_json: Option<&str>) -> PyResult<Self> {
        let anchors = match chords_db_json {
            Some(j) => ChordsDbAnchorSet::from_json_str(j).map_err(to_py_err)?,
            None => ChordsDbAnchorSet::default(),
        };
        Ok(Self {
            inner: CoreVoicingEngine::new(anchors),
        })
    }

    #[pyo3(signature = (state, bass=None, tuning="eadgbe", capo=0, profile="beginner"))]
    fn generate_candidates<'py>(
        &self,
        py: Python<'py>,
        state: usize,
        bass: Option<u8>,
        tuning: &str,
        capo: u8,
        profile: &str,
    ) -> PyResult<Py<PyList>> {
        let t = parse_tuning(tuning)?;
        let p = parse_profile(profile)?;
        let cands = self
            .inner
            .generate_candidates(ChordLabel::from_state(state, bass), t, capo, p)
            .map_err(to_py_err)?;
        let list = PyList::empty(py);
        for v in &cands {
            list.append(voicing_to_py_dict(py, v)?)?;
        }
        Ok(list.unbind())
    }

    #[pyo3(signature = (chords, tuning="eadgbe", capo=0, profile="beginner"))]
    fn optimize_progression<'py>(
        &self,
        py: Python<'py>,
        chords: Vec<(usize, Option<u8>)>,
        tuning: &str,
        capo: u8,
        profile: &str,
    ) -> PyResult<Py<PyDict>> {
        let t = parse_tuning(tuning)?;
        let p = parse_profile(profile)?;
        let labels: Vec<ChordLabel> = chords
            .into_iter()
            .map(|(s, b)| ChordLabel::from_state(s, b))
            .collect();
        let (cost, voicings) = self
            .inner
            .optimize_progression(&labels, t, capo, p)
            .map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("total_cost", cost)?;
        let list = PyList::empty(py);
        for v in &voicings {
            list.append(voicing_to_py_dict(py, v)?)?;
        }
        d.set_item("voicings", list)?;
        Ok(d.unbind())
    }

    #[pyo3(signature = (chords, tuning="eadgbe", profile="beginner"))]
    fn optimize_auto_capo<'py>(
        &self,
        py: Python<'py>,
        chords: Vec<(usize, Option<u8>)>,
        tuning: &str,
        profile: &str,
    ) -> PyResult<Py<PyDict>> {
        let t = parse_tuning(tuning)?;
        let p = parse_profile(profile)?;
        let labels: Vec<ChordLabel> = chords
            .into_iter()
            .map(|(s, b)| ChordLabel::from_state(s, b))
            .collect();
        let res = self
            .inner
            .optimize_auto_capo(&labels, t, p)
            .map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("best_capo", res.best_capo)?;
        d.set_item("best_objective", res.best_objective)?;
        d.set_item("capo_objectives", res.capo_objectives.to_vec())?;
        let list = PyList::empty(py);
        for v in &res.best_voicings {
            list.append(voicing_to_py_dict(py, v)?)?;
        }
        d.set_item("best_voicings", list)?;
        Ok(d.unbind())
    }
}

/// Causal online voicing selector for Live Mic mode.
#[pyclass(name = "LiveVoicingTracker")]
struct PyLiveVoicingTracker {
    inner: CoreLiveVoicingTracker,
}

#[pymethods]
impl PyLiveVoicingTracker {
    #[new]
    #[pyo3(signature = (tuning="eadgbe", capo=0, profile="beginner", chords_db_json=None))]
    fn new(tuning: &str, capo: u8, profile: &str, chords_db_json: Option<&str>) -> PyResult<Self> {
        let t = parse_tuning(tuning)?;
        let p = parse_profile(profile)?;
        let anchors = match chords_db_json {
            Some(j) => ChordsDbAnchorSet::from_json_str(j).map_err(to_py_err)?,
            None => ChordsDbAnchorSet::default(),
        };
        let inner = CoreLiveVoicingTracker::new(CoreVoicingEngine::new(anchors), t, capo, p)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (state, bass=None))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        state: usize,
        bass: Option<u8>,
    ) -> PyResult<Py<PyDict>> {
        let v = self
            .inner
            .step(ChordLabel::from_state(state, bass))
            .map_err(to_py_err)?;
        voicing_to_py_dict(py, &v)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pymodule(name = "fretcraft_core")]
fn fretcraft_core_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("TARGET_SAMPLE_RATE", TARGET_SAMPLE_RATE)?;
    m.add("HOP_SIZE", HOP_SIZE)?;
    m.add("NUM_CQT_BINS", NUM_CQT_BINS)?;
    m.add("NUM_CHORD_STATES", NUM_CHORD_STATES)?;
    m.add("NO_CHORD_STATE", NO_CHORD_STATE)?;
    m.add("NUM_BASS_CLASSES", NUM_BASS_CLASSES)?;
    m.add_function(wrap_pyfunction!(encode_chord_state, m)?)?;
    m.add_function(wrap_pyfunction!(decode_chord_state, m)?)?;
    m.add_function(wrap_pyfunction!(chord_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(resample_batch, m)?)?;
    m.add_class::<PyAudioResampler>()?;
    m.add_class::<PyCqtEngine>()?;
    m.add_class::<PyStreamProcessor>()?;
    m.add_class::<PyLiveDecoder>()?;
    m.add_class::<PyFactoredHsmm>()?;
    m.add_class::<PyVoicingSolver>()?;
    m.add_class::<PyLiveVoicingTracker>()?;
    Ok(())
}
