//! Rust native Golden Vectors v2 parity verification (`300` vectors).

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use fretcraft_core::cqt::{CausalWindow, CqtConfig};
use fretcraft_core::resample::resample_batch;
use fretcraft_core::stream::{StreamConfig, StreamProcessor};
use fretcraft_core::tuning::TuningConfig;
use fretcraft_core::viterbi::{
    ChordLabel, FactoredHsmm, FrameEmission, LiveDecoder, LiveDecoderConfig,
};
use fretcraft_core::voicing::{
    BarreType, LiveVoicingTracker, OptimizationProfile, Tuning, Voicing, VoicingEngine,
};
use fretcraft_core::{HOP_SIZE, NUM_BASS_CLASSES, NUM_CQT_BINS};

fn synth_guitar_signal(
    sr: u32,
    num_samples: usize,
    midi_notes: &[f64],
    detune_cents: f64,
    inharmonicity_b: f64,
    noise_amp: f64,
    seed: u32,
) -> Vec<f32> {
    let mut state = seed;
    let factor = 2.0_f64.powf(detune_cents / 1200.0);
    let mut out = vec![0.0_f32; num_samples];
    let n_notes = midi_notes.len().max(1) as f64;
    for (i, slot) in out.iter_mut().enumerate() {
        let t = i as f64 / f64::from(sr);
        let env = (1.0 - (-t * 12.0).exp()) * (-0.35 * t).exp();
        let mut acc = 0.0_f64;
        for (ni, &midi) in midi_notes.iter().enumerate() {
            let f0 = 440.0 * 2.0_f64.powf((midi - 69.0) / 12.0) * factor;
            for h in 1..=4 {
                let hf = f64::from(h);
                let fh = hf * f0 * (1.0 + inharmonicity_b * hf * hf).sqrt();
                if fh < 0.45 * f64::from(sr) {
                    let phase = 0.23 * ni as f64 + 0.11 * hf;
                    acc += (2.0 * PI * fh * t + phase).sin() / hf;
                }
            }
        }
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = f64::from(state >> 8) / 16_777_216.0;
        let noise = (2.0 * u - 1.0) * noise_amp;
        *slot = ((env * acc) / (n_notes * 2.083) + noise) as f32;
    }
    out
}

fn parse_window(name: &str) -> CausalWindow {
    match name {
        "sym_hann" => CausalWindow::sym_hann(),
        "asym_dual_hann" => CausalWindow::asym_dual_hann_default(),
        "causal_gammatone" => CausalWindow::causal_gammatone_default(),
        "hybrid_asym_vqt" => CausalWindow::hybrid_asym_vqt_default(),
        other => panic!("unknown window {other}"),
    }
}

fn parse_tuning(name: &str) -> Tuning {
    match name {
        "eadgbe" => Tuning::Eadgbe,
        "drop_d" => Tuning::DropD,
        "eb_standard" => Tuning::EbStandard,
        "dadgad" => Tuning::Dadgad,
        "open_g" => Tuning::OpenG,
        other => panic!("unknown tuning {other}"),
    }
}

fn parse_profile(name: &str) -> OptimizationProfile {
    match name {
        "beginner" => OptimizationProfile::Beginner,
        "intermediate_advanced" => OptimizationProfile::IntermediateAdvanced,
        other => panic!("unknown profile {other}"),
    }
}

fn gv_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("shared/golden_vectors")
}

#[derive(Deserialize)]
struct BatchVector {
    id: usize,
    window: String,
    input_sr: u32,
    num_samples: usize,
    midi_notes: Vec<f64>,
    detune_cents: f64,
    inharmonicity_b: f64,
    noise_amp: f64,
    seed: u32,
    enable_tuning: bool,
    num_frames: usize,
    tuning_cents: f32,
    last_raw_log_cqt: Vec<f32>,
    last_tuned_log_cqt: Vec<f32>,
}

#[derive(Deserialize)]
struct StreamVector {
    id: usize,
    window: String,
    input_sr: u32,
    num_samples: usize,
    midi_notes: Vec<f64>,
    detune_cents: f64,
    inharmonicity_b: f64,
    noise_amp: f64,
    seed: u32,
    chunks: Vec<usize>,
    num_frames: usize,
    tuning_cents: f32,
    last_raw_log_cqt: Vec<f32>,
    last_tuned_log_cqt: Vec<f32>,
}

#[derive(Deserialize)]
struct ResampleVector {
    id: usize,
    input_sr: u32,
    num_samples: usize,
    midi_notes: Vec<f64>,
    detune_cents: f64,
    inharmonicity_b: f64,
    noise_amp: f64,
    seed: u32,
    expected_len: usize,
    probe_indices: Vec<usize>,
    expected_probe_values: Vec<f32>,
}

#[derive(Deserialize)]
struct LiveDecoderCase {
    id: usize,
    lag: usize,
    chord_lps: Vec<Vec<f32>>,
    bass_lps: Vec<Vec<f32>>,
    boundary_probs: Vec<f32>,
    tentative_states: Vec<usize>,
    committed_states: Vec<usize>,
    committed_basses: Vec<Option<u8>>,
}

#[derive(Deserialize)]
struct HsmmSegmentOut {
    state: usize,
    start_frame: usize,
    duration: usize,
    bass: Option<u8>,
}

#[derive(Deserialize)]
struct HsmmCase {
    id: usize,
    chord_lps: Vec<Vec<f32>>,
    bass_lps: Vec<Vec<f32>>,
    frame_states: Vec<usize>,
    segments: Vec<HsmmSegmentOut>,
}

#[derive(Deserialize)]
struct VoicingSnap {
    frets: [i8; 6],
    fingers: [u8; 6],
    barre: String,
}

#[derive(Deserialize)]
struct VoicingAutoCapoCase {
    id: usize,
    tuning: String,
    profile: String,
    chords: Vec<(usize, Option<u8>)>,
    best_capo: u8,
    best_voicings: Vec<VoicingSnap>,
    live_voicings_capo0: Vec<VoicingSnap>,
}

#[derive(Deserialize)]
struct DecoderSuite {
    live_cases: Vec<LiveDecoderCase>,
    hsmm_cases: Vec<HsmmCase>,
    voicing_cases: Vec<VoicingAutoCapoCase>,
}

fn snap_eq(v: &Voicing, s: &VoicingSnap) -> bool {
    let barre = match v.barre {
        BarreType::None => "none",
        BarreType::Partial => "partial",
        BarreType::Full => "full",
    };
    let frets: [i8; 6] = std::array::from_fn(|i| v.frets[i].map_or(-1, |f| f as i8));
    frets == s.frets && v.fingers == s.fingers && barre == s.barre
}

#[test]
fn verify_300_golden_vectors_native() {
    let dir = gv_dir();

    // 1. 200 Batch Vectors
    let batch: Vec<BatchVector> =
        serde_json::from_str(&fs::read_to_string(dir.join("gv_batch.json")).unwrap()).unwrap();
    assert_eq!(batch.len(), 200);
    let mut batch_max_diff = 0.0_f32;
    for v in &batch {
        let sig = synth_guitar_signal(
            v.input_sr,
            v.num_samples,
            &v.midi_notes,
            v.detune_cents,
            v.inharmonicity_b,
            v.noise_amp,
            v.seed,
        );
        let cfg = StreamConfig {
            input_sample_rate: v.input_sr,
            cqt: CqtConfig {
                window: parse_window(&v.window),
                hop_size: HOP_SIZE,
            },
            tuning: TuningConfig::default(),
            enable_tuning_compensation: v.enable_tuning,
        };
        let frames = StreamProcessor::process_batch(cfg, &sig).unwrap();
        assert_eq!(frames.len(), v.num_frames, "batch id={}", v.id);
        let last = frames.last().unwrap();
        batch_max_diff = batch_max_diff.max((last.tuning_cents - v.tuning_cents).abs());
        for k in 0..NUM_CQT_BINS {
            batch_max_diff = batch_max_diff
                .max((last.raw_log_cqt[k] - v.last_raw_log_cqt[k]).abs())
                .max((last.tuned_log_cqt[k] - v.last_tuned_log_cqt[k]).abs());
        }
    }
    assert!(
        batch_max_diff < 1e-4,
        "native batch max_abs_diff={batch_max_diff}"
    );

    // 2. 50 Stream Vectors
    let stream: Vec<StreamVector> =
        serde_json::from_str(&fs::read_to_string(dir.join("gv_stream.json")).unwrap()).unwrap();
    assert_eq!(stream.len(), 50);
    let mut stream_max_diff = 0.0_f32;
    for v in &stream {
        let sig = synth_guitar_signal(
            v.input_sr,
            v.num_samples,
            &v.midi_notes,
            v.detune_cents,
            v.inharmonicity_b,
            v.noise_amp,
            v.seed,
        );
        let cfg = StreamConfig {
            input_sample_rate: v.input_sr,
            cqt: CqtConfig {
                window: parse_window(&v.window),
                hop_size: HOP_SIZE,
            },
            tuning: TuningConfig::default(),
            enable_tuning_compensation: true,
        };
        let mut proc = StreamProcessor::new(cfg).unwrap();
        let mut frames = Vec::new();
        let mut pos = 0;
        for &c in &v.chunks {
            frames.extend(proc.push(&sig[pos..pos + c]).unwrap());
            pos += c;
        }
        frames.extend(proc.flush().unwrap());
        assert_eq!(frames.len(), v.num_frames, "stream id={}", v.id);
        let last = frames.last().unwrap();
        stream_max_diff = stream_max_diff.max((last.tuning_cents - v.tuning_cents).abs());
        for k in 0..NUM_CQT_BINS {
            stream_max_diff = stream_max_diff
                .max((last.raw_log_cqt[k] - v.last_raw_log_cqt[k]).abs())
                .max((last.tuned_log_cqt[k] - v.last_tuned_log_cqt[k]).abs());
        }
    }
    assert!(
        stream_max_diff < 1e-4,
        "native stream max_abs_diff={stream_max_diff}"
    );

    // 3. 20 Resample Vectors
    let resample: Vec<ResampleVector> =
        serde_json::from_str(&fs::read_to_string(dir.join("gv_resample.json")).unwrap()).unwrap();
    assert_eq!(resample.len(), 20);
    let mut res_max_diff = 0.0_f32;
    for v in &resample {
        let sig = synth_guitar_signal(
            v.input_sr,
            v.num_samples,
            &v.midi_notes,
            v.detune_cents,
            v.inharmonicity_b,
            v.noise_amp,
            v.seed,
        );
        let out = resample_batch(v.input_sr, &sig).unwrap();
        assert_eq!(out.len(), v.expected_len, "resample id={}", v.id);
        for (&idx, &exp) in v.probe_indices.iter().zip(v.expected_probe_values.iter()) {
            res_max_diff = res_max_diff.max((out[idx] - exp).abs());
        }
    }
    assert!(
        res_max_diff < 1e-4,
        "native resample max_abs_diff={res_max_diff}"
    );

    // 4. 30 Decoder Vectors
    let dec_suite: DecoderSuite =
        serde_json::from_str(&fs::read_to_string(dir.join("gv_decoder.json")).unwrap()).unwrap();
    assert_eq!(
        dec_suite.live_cases.len() + dec_suite.hsmm_cases.len() + dec_suite.voicing_cases.len(),
        30
    );

    for lc in &dec_suite.live_cases {
        let mut dec = LiveDecoder::new(LiveDecoderConfig {
            lag: lc.lag,
            ..Default::default()
        })
        .unwrap();
        let mut tent = Vec::new();
        let mut comm_s = Vec::new();
        let mut comm_b = Vec::new();
        for t in 0..lc.chord_lps.len() {
            let r = dec.step(&FrameEmission {
                chord_log_probs: lc.chord_lps[t].as_slice().try_into().unwrap(),
                bass_log_probs: lc.bass_lps[t].as_slice().try_into().unwrap(),
                boundary_prob: lc.boundary_probs[t],
            });
            tent.push(r.tentative.state);
            if let Some(c) = r.committed {
                comm_s.push(c.chord.state);
                comm_b.push(c.chord.bass);
            }
        }
        for c in dec.flush() {
            comm_s.push(c.chord.state);
            comm_b.push(c.chord.bass);
        }
        assert_eq!(tent, lc.tentative_states, "live id={}", lc.id);
        assert_eq!(comm_s, lc.committed_states, "live id={}", lc.id);
        assert_eq!(comm_b, lc.committed_basses, "live id={}", lc.id);
    }

    let hsmm = FactoredHsmm::default_guitar();
    for hc in &dec_suite.hsmm_cases {
        let slices: Vec<&[f32]> = hc.chord_lps.iter().map(|r| r.as_slice()).collect();
        let bass: Vec<[f32; NUM_BASS_CLASSES]> = hc
            .bass_lps
            .iter()
            .map(|r| r.as_slice().try_into().unwrap())
            .collect();
        let res = hsmm.decode_raw(&slices, Some(&bass)).unwrap();
        assert_eq!(res.frame_states, hc.frame_states, "hsmm id={}", hc.id);
        assert_eq!(res.segments.len(), hc.segments.len(), "hsmm id={}", hc.id);
        for (a, b) in res.segments.iter().zip(hc.segments.iter()) {
            assert_eq!(a.state, b.state);
            assert_eq!(a.start_frame, b.start_frame);
            assert_eq!(a.duration, b.duration);
            assert_eq!(a.bass, b.bass);
        }
    }

    let v_eng = VoicingEngine::default();
    for vc in &dec_suite.voicing_cases {
        let tuning = parse_tuning(&vc.tuning);
        let profile = parse_profile(&vc.profile);
        let labels: Vec<ChordLabel> = vc
            .chords
            .iter()
            .map(|&(s, b)| ChordLabel::from_state(s, b))
            .collect();
        let auto_res = v_eng.optimize_auto_capo(&labels, tuning, profile).unwrap();
        assert_eq!(auto_res.best_capo, vc.best_capo, "voicing id={}", vc.id);
        for (got, exp) in auto_res.best_voicings.iter().zip(vc.best_voicings.iter()) {
            assert!(snap_eq(got, exp), "voicing auto id={}", vc.id);
        }
        let mut tracker = LiveVoicingTracker::new(v_eng.clone(), tuning, 0, profile).unwrap();
        for (lbl, exp) in labels.iter().zip(vc.live_voicings_capo0.iter()) {
            let got = tracker.step(*lbl).unwrap();
            assert!(snap_eq(&got, exp), "voicing live id={}", vc.id);
        }
    }

    println!(
        "NATIVE_PARITY_OK batch_max_diff={batch_max_diff:.3e} stream_max_diff={stream_max_diff:.3e} resample_max_diff={res_max_diff:.3e} decoder_exact=30/30"
    );
}
