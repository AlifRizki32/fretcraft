"""Regression and contract checks for Stage 06F Live Mic Recall & Gain-Invariance Overhaul (RFC-0008)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_NODE_JS = ROOT / "crates" / "fretcraft-wasm" / "pkg-node" / "fretcraft_wasm.js"
EVAL_JSON = ROOT / "docs" / "paper" / "06_web_benchmark" / "phase06f_live_recall_eval.json"
RFC_0008 = ROOT / "docs" / "decisions" / "RFC-0008-live-mic-gain-invariance-and-root-family-tracking.md"


def test_node_wasm_arbitrary_sr_branch_isolated_pre_agc_and_root_family_rescue() -> None:
    assert PKG_NODE_JS.exists(), "pkg-node must be built before running Stage 06F WASM test"

    script = f"""
import {{ createRequire }} from 'node:module';
const require = createRequire(import.meta.url);
const wasm = require({json.dumps(str(PKG_NODE_JS))});

function scaleDbfs(buf, targetDbfs) {{
  let sumSq = 0;
  for (let i = 0; i < buf.length; i++) sumSq += buf[i] * buf[i];
  const rms = Math.sqrt(sumSq / buf.length);
  const gain = Math.pow(10, targetDbfs / 20) / Math.max(rms, 1e-12);
  for (let i = 0; i < buf.length; i++) buf[i] *= gain;
}}

// 1. Arbitrary AudioContext sample rates (16 kHz, 32 kHz, 96 kHz) must stream cleanly
const srResults = {{}};
for (const sr of [16000, 32000, 96000]) {{
  const sig = new Float32Array(sr);
  for (let i = 0; i < sr; i++) {{
    sig[i] = 0.25 * Math.sin((2 * Math.PI * 220 * i) / sr);
  }}
  const p = new wasm.WasmStreamProcessor(sr, 'hybrid_asym_vqt', 0.25, null, null, 2.0, 1024, true, true);
  const frs = p.push(sig);
  srResults[sr] = frs.length;
  p.free();
}}

// 2. Guardrail #1: Branch isolation of Pre-AGC vs raw_rms_db + Noise-Floor Freeze
const sr = 48000;
const nSamp = sr * 2;
const ambient = new Float32Array(nSamp);
let seed = 12345;
for (let i = 0; i < nSamp; i++) {{
  seed = (seed * 1664525 + 1013904223) >>> 0;
  ambient[i] = ((seed >>> 8) / 16777216) * 2 - 1;
}}
scaleDbfs(ambient, -51.0);

const quietChord = new Float32Array(nSamp);
const midiNotes = [41, 48, 53, 57, 60, 65]; // F barre
for (let i = 0; i < nSamp; i++) {{
  const t = i / sr;
  let acc = 0;
  for (const m of midiNotes) {{
    const f0 = 440 * Math.pow(2, (m - 69) / 12);
    acc += 0.65 * Math.sin(2 * Math.PI * f0 * t) + 0.35 * Math.sin(4 * Math.PI * f0 * t);
  }}
  quietChord[i] = acc;
}}
scaleDbfs(quietChord, -38.0);

const procOff = new wasm.WasmStreamProcessor(sr, 'hybrid_asym_vqt', 0.25, null, null, 2.0, 1024, true, true);
const procAgc = new wasm.WasmStreamProcessor(sr, 'hybrid_asym_vqt', 0.25, null, null, 2.0, 1024, true, true);
procAgc.set_live_agc(true, -20.0, 22.0, 0.0, -53.0);
const gate = new wasm.WasmLiveNoiseGate('normal', -44.0, 1.08, true, true);

// Ambient noise (-51 dBFS) must freeze Pre-AGC (~0 dB) and keep gate 100% closed
procOff.push(ambient);
const ambFrames = procAgc.push(ambient);
let ambOpen = 0;
let maxAmbGain = 0;
for (const fr of ambFrames) {{
  if (Math.abs(fr.agc_gain_db) > maxAmbGain) maxAmbGain = Math.abs(fr.agc_gain_db);
  const dec = gate.process_frame_with_agc(fr.rms_db, fr.raw_log_cqt, fr.agc_gain_db);
  if (dec.gate_open) ambOpen += 1;
}}

// Quiet -38 dBFS guitar: raw_rms_db must stay unboosted (~-38 dBFS) while CQT energy increases!
const gOff = procOff.push(quietChord);
const gAgc = procAgc.push(quietChord);
const lastOff = gOff[gOff.length - 1];
const lastAgc = gAgc[gAgc.length - 1];
const cqtPeakOff = Math.max(...lastOff.tuned_log_cqt);
const cqtPeakAgc = Math.max(...lastAgc.tuned_log_cqt);

// 3. Guardrail #4: Room calibration -34 dBFS ceiling + contamination detection
gate.begin_calibration();
const dummyCqt = new Float32Array(144).fill(0.001);
for (let i = 0; i < 35; i++) gate.process_frame(-37.0, dummyCqt);
const calLoud = gate.finish_calibration();

gate.begin_calibration();
for (let i = 0; i < 30; i++) gate.process_frame(-50.0, dummyCqt);
for (let i = 0; i < 6; i++) gate.process_frame(-20.0, lastAgc.raw_log_cqt);
const calContam = gate.finish_calibration();

// 4. Root-Family Mass rescue on quality-split chord (C:maj 0.24 + C:5 0.15 + C:maj7 0.12 + C:sus2 0.07 vs N 0.34)
const smoother = new wasm.WasmLiveSmoother('balanced', true);
const decoder = new wasm.WasmLiveDecoder(1, 0.2, 0.92);
const p = new Float32Array(133).fill(1e-4);
p[0] = 0.24;   // C:maj
p[10] = 0.15;  // C:5
p[3] = 0.12;   // C:maj7
p[8] = 0.07;   // C:sus2
p[132] = 0.34; // N (larger than any single C state, smaller than Root C sum = 0.58!)
let sum = 0;
for (let i = 0; i < 133; i++) sum += p[i];
const lp = new Float32Array(133);
for (let i = 0; i < 133; i++) lp[i] = Math.log(p[i] / sum);
const bassLp = new Float32Array(13).fill(-5.0);
bassLp[0] = -0.05;

let finalSplitSym = 'N';
for (let t = 0; t < 6; t++) {{
  const pre = smoother.pre_decode(lp, 0.08, lastAgc.raw_log_cqt, -24.0, 1.8, 0.34, true, -44.0);
  const dec = decoder.step_live_gated(pre.smoothed_chord_log_probs, bassLp, 0.08, true, 0.36, 0.06, 0.94, pre.stay_bias, pre.boundary_release_threshold);
  const rawS = dec.committed ? dec.committed.state : dec.tentative_state;
  const rawB = dec.committed ? dec.committed.bass : dec.tentative_bass;
  const rawI = dec.committed ? dec.committed.frame_index : dec.frame_index;
  const post = smoother.post_decode(rawS, rawB, rawI, true, pre.transient_hold_active);
  finalSplitSym = post.symbol;
}}

console.log(JSON.stringify({{
  srResults,
  ambOpen,
  maxAmbGain,
  rmsDiff: Math.abs(lastAgc.rms_db - lastOff.rms_db),
  agcGainDb: lastAgc.agc_gain_db,
  cqtPeakRatio: cqtPeakAgc / Math.max(cqtPeakOff, 1e-6),
  calLoudOpenDb: calLoud.adapted_open_db,
  calContamDetected: calContam.contamination_detected,
  calContamOpenDb: calContam.adapted_open_db,
  finalSplitSym,
}}));
"""
    res = subprocess.run(
        ["node", "--input-type=module"],
        input=script,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out["srResults"]["16000"] >= 15
    assert out["srResults"]["32000"] >= 15
    assert out["srResults"]["96000"] >= 15
    assert out["ambOpen"] == 0
    assert out["maxAmbGain"] < 0.25
    assert out["rmsDiff"] < 0.05, "raw_rms_db must remain strictly unboosted by Pre-AGC"
    assert out["agcGainDb"] > 12.0
    assert out["cqtPeakRatio"] > 3.0
    assert abs(out["calLoudOpenDb"] - (-34.0)) < 1e-3
    assert out["calContamDetected"] is True
    assert out["calContamOpenDb"] <= -39.0
    assert out["finalSplitSym"] == "C"


def test_phase06f_live_recall_eval_and_rfc_0008_exist() -> None:
    assert RFC_0008.exists(), f"Missing RFC-0008 at {RFC_0008}"
    assert EVAL_JSON.exists(), f"Missing Stage 06F benchmark report at {EVAL_JSON}"

    report = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    assert report["rfc"] == "RFC-0008"
    before = report["before_unboosted_no_agc"]
    after = report["after_stage06f_full_stack"]
    diag = report["diagnostic_4way_replay"]

    assert after["missed_chord_count"] == 0
    assert after["event_chord_recall_pct"] == 100.0
    assert after["chord_recall_pct"] > before["chord_recall_pct"]
    assert after["soft_pluck_minus40dbfs_detected"] is True
    assert after["noise_fp_pct"] <= 2.0
    assert after["rtf"]["p50"] < 1.0
    for key in ("studio_hsmm", "live_raw_no_agc", "live_soft_agc_only", "live_full_06f"):
        assert key in diag
