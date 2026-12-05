//! Deterministic generator for the 300 Golden Vectors v2 (`shared/golden_vectors/*.json`).
//!
//! Produces compact JSON reference vectors (no raw WAV binaries) covering:
//! - `gv_batch.json`: 200 CQT batch + tuning vectors across all 4 causal windows
//! - `gv_stream.json`: 50 streaming `push()` vectors with random chunks `1..4096` & `58..61`
//! - `gv_resample.json`: 20 resampling vectors (`44100->22050`, `48000->22050`, batch & stream)
//! - `gv_decoder.json`: 30 decoder vectors (10 `LiveDecoder`, 10 `FactoredHsmm` w/ `d > 64`,
//!   10 `VoicingSolver` + `Smart Auto-Capo` across 5 tunings & both profiles)

use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;

use serde::Serialize;

use fretcraft_core::cqt::{CausalWindow, CqtConfig};
use fretcraft_core::resample::resample_batch;
use fretcraft_core::stream::{StreamConfig, StreamProcessor};
use fretcraft_core::tuning::TuningConfig;
use fretcraft_core::viterbi::{
    encode_chord_state, ChordLabel, ChordQuality, FactoredHsmm, FrameEmission, LiveDecoder,
    LiveDecoderConfig,
};
use fretcraft_core::voicing::{
    BarreType, LiveVoicingTracker, OptimizationProfile, Tuning, Voicing, VoicingEngine,
};
use fretcraft_core::{HOP_SIZE, NUM_BASS_CLASSES, NUM_CHORD_STATES};

/// Exact cross-language procedural guitar synth (shared identically with Python & Node.js runners).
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

fn round6(x: f32) -> f32 {
    (f64::from(x) * 1_000_000.0).round() as f32 / 1_000_000.0
}

fn round6_slice(xs: &[f32]) -> Vec<f32> {
    xs.iter().map(|&x| round6(x)).collect()
}

fn window_spec(idx: usize) -> (&'static str, CausalWindow) {
    match idx % 4 {
        0 => ("sym_hann", CausalWindow::sym_hann()),
        1 => ("asym_dual_hann", CausalWindow::asym_dual_hann_default()),
        2 => ("causal_gammatone", CausalWindow::causal_gammatone_default()),
        _ => ("hybrid_asym_vqt", CausalWindow::hybrid_asym_vqt_default()),
    }
}

fn chord_bank(idx: usize) -> Vec<f64> {
    let presets: &[&[f64]] = &[
        &[40.0, 47.0, 52.0, 56.0, 59.0, 64.0], // E major
        &[45.0, 52.0, 57.0, 61.0, 64.0],       // A major
        &[38.0, 45.0, 50.0, 54.0, 57.0, 62.0], // D major (Drop-D low D2)
        &[43.0, 47.0, 50.0, 55.0, 59.0, 67.0], // G major
        &[48.0, 52.0, 55.0, 60.0, 64.0],       // C major
        &[45.0, 52.0, 57.0, 60.0, 64.0],       // A minor
        &[42.0, 49.0, 54.0, 57.0, 61.0, 66.0], // F#m
        &[47.0, 54.0, 59.0, 62.0, 66.0],       // Bm
        &[40.0, 47.0, 52.0, 55.0, 59.0, 64.0], // Em
        &[41.0, 48.0, 53.0, 57.0, 60.0, 65.0], // F major
    ];
    presets[idx % presets.len()].to_vec()
}

#[derive(Serialize)]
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
    tuning_confidence: f32,
    last_raw_log_cqt: Vec<f32>,
    last_tuned_log_cqt: Vec<f32>,
}

#[derive(Serialize)]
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

#[derive(Serialize)]
struct ResampleVector {
    id: usize,
    input_sr: u32,
    num_samples: usize,
    midi_notes: Vec<f64>,
    detune_cents: f64,
    inharmonicity_b: f64,
    noise_amp: f64,
    seed: u32,
    chunks: Vec<usize>,
    expected_len: usize,
    probe_indices: Vec<usize>,
    expected_probe_values: Vec<f32>,
}

#[derive(Serialize)]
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

#[derive(Serialize)]
struct HsmmSegmentOut {
    state: usize,
    start_frame: usize,
    duration: usize,
    bass: Option<u8>,
}

#[derive(Serialize)]
struct HsmmCase {
    id: usize,
    chord_lps: Vec<Vec<f32>>,
    bass_lps: Vec<Vec<f32>>,
    total_score: f64,
    frame_states: Vec<usize>,
    segments: Vec<HsmmSegmentOut>,
}

#[derive(Serialize)]
struct VoicingSnap {
    frets: [i8; 6],
    fingers: [u8; 6],
    barre: &'static str,
    cost_total: f32,
}

impl From<&Voicing> for VoicingSnap {
    fn from(v: &Voicing) -> Self {
        let barre = match v.barre {
            BarreType::None => "none",
            BarreType::Partial => "partial",
            BarreType::Full => "full",
        };
        Self {
            frets: std::array::from_fn(|i| v.frets[i].map_or(-1, |f| f as i8)),
            fingers: v.fingers,
            barre,
            cost_total: round6(v.cost.total),
        }
    }
}

#[derive(Serialize)]
struct VoicingAutoCapoCase {
    id: usize,
    tuning: &'static str,
    profile: &'static str,
    chords: Vec<(usize, Option<u8>)>,
    best_capo: u8,
    best_objective: f32,
    best_voicings: Vec<VoicingSnap>,
    live_voicings_capo0: Vec<VoicingSnap>,
}

#[derive(Serialize)]
struct DecoderSuite {
    live_cases: Vec<LiveDecoderCase>,
    hsmm_cases: Vec<HsmmCase>,
    voicing_cases: Vec<VoicingAutoCapoCase>,
}

fn build_chunks(num_samples: usize, mut seed: u32, force_small_58_61: bool) -> Vec<usize> {
    let mut chunks = Vec::new();
    let mut rem = num_samples;
    let small = [58_usize, 59, 60, 61];
    let mut idx = 0_usize;
    while rem > 0 {
        let len = if force_small_58_61 && (idx % 3 != 2) {
            small[idx % small.len()]
        } else {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if (seed & 3) == 0 {
                58 + ((seed >> 16) as usize % 4)
            } else {
                1 + ((seed >> 16) as usize % 4096)
            }
        };
        let take = len.min(rem);
        chunks.push(take);
        rem -= take;
        idx += 1;
    }
    chunks
}

fn main() {
    let out_dir = Path::new("shared/golden_vectors");
    fs::create_dir_all(out_dir).expect("create shared/golden_vectors");

    // 1. 200 Batch Vectors (50 per causal window)
    let mut batch_vecs = Vec::with_capacity(200);
    for id in 0..200_usize {
        let (win_name, win) = window_spec(id);
        let sr = 22_050_u32;
        let num_samples = 44_100_usize; // 2.0s so EMA tuning stabilizes nicely
        let midi_notes = chord_bank(id);
        let detune_options = [-42.0, -25.0, -11.5, 0.0, 14.0, 29.0, 37.0, -100.0];
        let detune_cents = detune_options[id % detune_options.len()];
        let inharmonicity_b = 0.0001 * (id % 5) as f64;
        let noise_amp = 0.002 * ((id % 4) as f64);
        let seed = 0x1000_0000_u32.wrapping_add((id as u32).wrapping_mul(7919));
        let enable_tuning = id % 5 != 0;

        let sig = synth_guitar_signal(
            sr,
            num_samples,
            &midi_notes,
            detune_cents,
            inharmonicity_b,
            noise_amp,
            seed,
        );
        let cfg = StreamConfig {
            input_sample_rate: sr,
            cqt: CqtConfig {
                window: win,
                hop_size: HOP_SIZE,
            },
            tuning: TuningConfig::default(),
            enable_tuning_compensation: enable_tuning,
        };
        let frames = StreamProcessor::process_batch(cfg, &sig).expect("batch");
        let last = frames.last().expect("frames");
        batch_vecs.push(BatchVector {
            id,
            window: win_name.to_string(),
            input_sr: sr,
            num_samples,
            midi_notes,
            detune_cents,
            inharmonicity_b,
            noise_amp,
            seed,
            enable_tuning,
            num_frames: frames.len(),
            tuning_cents: round6(last.tuning_cents),
            tuning_confidence: round6(last.tuning_confidence),
            last_raw_log_cqt: round6_slice(&last.raw_log_cqt),
            last_tuned_log_cqt: round6_slice(&last.tuned_log_cqt),
        });
    }
    let f_batch = BufWriter::new(File::create(out_dir.join("gv_batch.json")).unwrap());
    serde_json::to_writer(f_batch, &batch_vecs).unwrap();

    // 2. 50 Stream Vectors (random chunks 1..4096 + mandatory 58..61 blocks)
    let mut stream_vecs = Vec::with_capacity(50);
    for id in 0..50_usize {
        let (win_name, win) = window_spec(id);
        let srs = [22_050_u32, 44_100, 48_000];
        let sr = srs[id % srs.len()];
        let num_samples = (sr as usize) * 3 / 2; // 1.5s
        let midi_notes = chord_bank(id + 3);
        let detune_cents = -30.0 + 7.5 * (id % 9) as f64;
        let inharmonicity_b = 0.00015 * (id % 4) as f64;
        let noise_amp = 0.0015 * (id % 3) as f64;
        let seed = 0x2000_0000_u32.wrapping_add((id as u32).wrapping_mul(104729));
        let chunks = build_chunks(num_samples, seed ^ 0xA5A5_5A5A, id % 2 == 0);

        let sig = synth_guitar_signal(
            sr,
            num_samples,
            &midi_notes,
            detune_cents,
            inharmonicity_b,
            noise_amp,
            seed,
        );
        let cfg = StreamConfig {
            input_sample_rate: sr,
            cqt: CqtConfig {
                window: win,
                hop_size: HOP_SIZE,
            },
            tuning: TuningConfig::default(),
            enable_tuning_compensation: true,
        };
        let mut proc = StreamProcessor::new(cfg).expect("stream");
        let mut frames = Vec::new();
        let mut pos = 0;
        for &c in &chunks {
            frames.extend(proc.push(&sig[pos..pos + c]).expect("push"));
            pos += c;
        }
        frames.extend(proc.flush().expect("flush"));
        let last = frames.last().expect("stream frames");

        stream_vecs.push(StreamVector {
            id,
            window: win_name.to_string(),
            input_sr: sr,
            num_samples,
            midi_notes,
            detune_cents,
            inharmonicity_b,
            noise_amp,
            seed,
            chunks,
            num_frames: frames.len(),
            tuning_cents: round6(last.tuning_cents),
            last_raw_log_cqt: round6_slice(&last.raw_log_cqt),
            last_tuned_log_cqt: round6_slice(&last.tuned_log_cqt),
        });
    }
    let f_stream = BufWriter::new(File::create(out_dir.join("gv_stream.json")).unwrap());
    serde_json::to_writer(f_stream, &stream_vecs).unwrap();

    // 3. 20 Resample Vectors (10 x 44100->22050, 10 x 48000->22050)
    let mut resample_vecs = Vec::with_capacity(20);
    for id in 0..20_usize {
        let sr = if id < 10 { 44_100_u32 } else { 48_000_u32 };
        let num_samples = (sr as usize) + (id * 317) % 1000;
        let midi_notes = chord_bank(id);
        let seed = 0x3000_0000_u32.wrapping_add((id as u32).wrapping_mul(31337));
        let chunks = build_chunks(num_samples, seed ^ 0x55AA_AA55, true);
        let sig = synth_guitar_signal(sr, num_samples, &midi_notes, 0.0, 0.0002, 0.001, seed);
        let out = resample_batch(sr, &sig).expect("resample");

        let stride = (out.len() / 128).max(1);
        let probe_indices: Vec<usize> = (0..out.len()).step_by(stride).take(128).collect();
        let expected_probe_values: Vec<f32> =
            probe_indices.iter().map(|&i| round6(out[i])).collect();

        resample_vecs.push(ResampleVector {
            id,
            input_sr: sr,
            num_samples,
            midi_notes,
            detune_cents: 0.0,
            inharmonicity_b: 0.0002,
            noise_amp: 0.001,
            seed,
            chunks,
            expected_len: out.len(),
            probe_indices,
            expected_probe_values,
        });
    }
    let f_res = BufWriter::new(File::create(out_dir.join("gv_resample.json")).unwrap());
    serde_json::to_writer(f_res, &resample_vecs).unwrap();

    // 4. 30 Decoder Vectors (10 LiveDecoder + 10 FactoredHsmm + 10 Voicing/Auto-Capo)
    let mut live_cases = Vec::with_capacity(10);
    let lags = [0_usize, 1, 2, 4, 8];
    for id in 0..10_usize {
        let lag = lags[id % lags.len()];
        let t_len = 24_usize;
        let mut chord_lps = Vec::with_capacity(t_len);
        let mut bass_lps = Vec::with_capacity(t_len);
        let mut boundary_probs = Vec::with_capacity(t_len);

        let s_a = encode_chord_state(((id * 5) % 12) as u8, ChordQuality::Maj);
        let s_b = encode_chord_state(((id * 7 + 9) % 12) as u8, ChordQuality::Min);
        let s_glitch = encode_chord_state(((id * 3 + 2) % 12) as u8, ChordQuality::Dim);

        for t in 0..t_len {
            let mut clp = vec![-8.5_f32; NUM_CHORD_STATES];
            let mut blp = vec![-4.5_f32; NUM_BASS_CLASSES];
            let (target, bprob, bass_cls) = if t == 5 + (id % 3) {
                clp[s_a] = -1.9;
                (s_glitch, 0.04_f32, ((id * 5) % 12))
            } else if t < 12 {
                (s_a, 0.03_f32, ((id * 5) % 12))
            } else {
                // slash bass inversion on second chord for odd ids
                let bc = if id % 2 == 1 {
                    (id * 7 + 9 + 3) % 12
                } else {
                    (id * 7 + 9) % 12
                };
                (s_b, if t == 12 { 0.94_f32 } else { 0.03_f32 }, bc)
            };
            clp[target] = -0.08;
            blp[bass_cls] = -0.05;
            chord_lps.push(clp);
            bass_lps.push(blp);
            boundary_probs.push(bprob);
        }

        let mut dec = LiveDecoder::new(LiveDecoderConfig {
            lag,
            ..Default::default()
        })
        .unwrap();
        let mut tentative_states = Vec::with_capacity(t_len);
        let mut committed_states = Vec::with_capacity(t_len);
        let mut committed_basses = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let res = dec.step(&FrameEmission {
                chord_log_probs: chord_lps[t].as_slice().try_into().unwrap(),
                bass_log_probs: bass_lps[t].as_slice().try_into().unwrap(),
                boundary_prob: boundary_probs[t],
            });
            tentative_states.push(res.tentative.state);
            if let Some(c) = res.committed {
                committed_states.push(c.chord.state);
                committed_basses.push(c.chord.bass);
            }
        }
        for c in dec.flush() {
            committed_states.push(c.chord.state);
            committed_basses.push(c.chord.bass);
        }

        live_cases.push(LiveDecoderCase {
            id,
            lag,
            chord_lps,
            bass_lps,
            boundary_probs,
            tentative_states,
            committed_states,
            committed_basses,
        });
    }

    let hsmm = FactoredHsmm::default_guitar();
    let mut hsmm_cases = Vec::with_capacity(10);
    for id in 0..10_usize {
        // Long sustained segments up to 78..95 frames (> D_max = 64) to exercise geometric tail
        let seg1_len = 72 + (id * 3);
        let seg2_len = 25 + id;
        let t_len = seg1_len + seg2_len;
        let s1 = encode_chord_state(((id * 2) % 12) as u8, ChordQuality::Maj);
        let s2 = encode_chord_state(((id * 2 + 7) % 12) as u8, ChordQuality::Dom7);
        let b1 = (id * 2 + 4) % 12; // Major 3rd slash bass
        let b2 = (id * 2 + 7) % 12;

        let mut chord_lps = Vec::with_capacity(t_len);
        let mut bass_lps = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let mut clp = vec![-8.0_f32; NUM_CHORD_STATES];
            let mut blp = vec![-5.0_f32; NUM_BASS_CLASSES];
            if t < seg1_len {
                clp[s1] = -0.05;
                blp[b1] = -0.05;
            } else {
                clp[s2] = -0.05;
                blp[b2] = -0.05;
            }
            chord_lps.push(clp);
            bass_lps.push(blp);
        }
        let slices: Vec<&[f32]> = chord_lps.iter().map(|r| r.as_slice()).collect();
        let bass_arrs: Vec<[f32; NUM_BASS_CLASSES]> = bass_lps
            .iter()
            .map(|r| r.as_slice().try_into().unwrap())
            .collect();
        let res = hsmm.decode_raw(&slices, Some(&bass_arrs)).unwrap();

        hsmm_cases.push(HsmmCase {
            id,
            chord_lps,
            bass_lps,
            total_score: res.total_score,
            frame_states: res.frame_states,
            segments: res
                .segments
                .into_iter()
                .map(|seg| HsmmSegmentOut {
                    state: seg.state,
                    start_frame: seg.start_frame,
                    duration: seg.duration,
                    bass: seg.bass,
                })
                .collect(),
        });
    }

    let voicing_engine = VoicingEngine::default();
    let mut voicing_cases = Vec::with_capacity(10);
    let tunings_names = [
        (Tuning::Eadgbe, "eadgbe"),
        (Tuning::DropD, "drop_d"),
        (Tuning::EbStandard, "eb_standard"),
        (Tuning::Dadgad, "dadgad"),
        (Tuning::OpenG, "open_g"),
    ];
    let progressions: &[&[(u8, ChordQuality, Option<u8>)]] = &[
        &[
            (6, ChordQuality::Min, None),
            (2, ChordQuality::Maj, None),
            (9, ChordQuality::Maj, None),
            (4, ChordQuality::Maj, None),
            (11, ChordQuality::Min, None),
            (1, ChordQuality::Min, None),
        ], // F#m-D-A-E-Bm-C#m (Capo 2 canonical!)
        &[
            (0, ChordQuality::Maj, None),
            (7, ChordQuality::Maj, Some(11)),
            (9, ChordQuality::Min, None),
            (5, ChordQuality::Maj7, None),
        ], // C-G/B-Am-Fmaj7
        &[
            (2, ChordQuality::Power5, None),
            (10, ChordQuality::Maj, None),
            (0, ChordQuality::Sus2, None),
            (7, ChordQuality::Min7, None),
        ],
        &[
            (4, ChordQuality::Min, None),
            (11, ChordQuality::Hdim7, None),
            (7, ChordQuality::Maj, None),
            (2, ChordQuality::Sus4, None),
        ],
        &[
            (9, ChordQuality::Min, None),
            (5, ChordQuality::Maj, None),
            (0, ChordQuality::Maj, Some(4)),
            (7, ChordQuality::Dom7, None),
        ],
    ];

    for id in 0..10_usize {
        let (tuning, tuning_name) = tunings_names[id % tunings_names.len()];
        let (profile, profile_name) = if id % 2 == 0 {
            (OptimizationProfile::Beginner, "beginner")
        } else {
            (
                OptimizationProfile::IntermediateAdvanced,
                "intermediate_advanced",
            )
        };
        let prog_spec = progressions[id % progressions.len()];
        let chords: Vec<(usize, Option<u8>)> = prog_spec
            .iter()
            .map(|&(r, q, b)| (encode_chord_state(r, q), b))
            .collect();
        let labels: Vec<ChordLabel> = chords
            .iter()
            .map(|&(s, b)| ChordLabel::from_state(s, b))
            .collect();

        let auto_res = voicing_engine
            .optimize_auto_capo(&labels, tuning, profile)
            .unwrap();
        let mut live_tracker =
            LiveVoicingTracker::new(voicing_engine.clone(), tuning, 0, profile).unwrap();
        let live_voicings_capo0: Vec<VoicingSnap> = labels
            .iter()
            .map(|&lbl| VoicingSnap::from(&live_tracker.step(lbl).unwrap()))
            .collect();

        voicing_cases.push(VoicingAutoCapoCase {
            id,
            tuning: tuning_name,
            profile: profile_name,
            chords,
            best_capo: auto_res.best_capo,
            best_objective: round6(auto_res.best_objective),
            best_voicings: auto_res
                .best_voicings
                .iter()
                .map(VoicingSnap::from)
                .collect(),
            live_voicings_capo0,
        });
    }

    let suite = DecoderSuite {
        live_cases,
        hsmm_cases,
        voicing_cases,
    };
    let f_dec = BufWriter::new(File::create(out_dir.join("gv_decoder.json")).unwrap());
    serde_json::to_writer(f_dec, &suite).unwrap();

    println!(
        "Generated 300 Golden Vectors v2: batch={}, stream={}, resample={}, decoder={}",
        batch_vecs.len(),
        stream_vecs.len(),
        resample_vecs.len(),
        suite.live_cases.len() + suite.hsmm_cases.len() + suite.voicing_cases.len()
    );
}
