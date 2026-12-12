"""Regression and contract checks for Stage 06C Live Mic Anti-Noise Stack (RFC-0006)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_NODE_JS = ROOT / "crates" / "fretcraft-wasm" / "pkg-node" / "fretcraft_wasm.js"
EVAL_JSON = ROOT / "docs" / "paper" / "06_web_benchmark" / "phase06c_noise_gate_eval.json"
RFC_0006 = ROOT / "docs" / "decisions" / "RFC-0006-live-mic-adaptive-rms-and-log-hps-harmonic-gate.md"


def test_phase06c_noise_gate_eval_report_and_rfc_exist_with_zero_fp() -> None:
    assert RFC_0006.exists(), f"Missing RFC-0006 at {RFC_0006}"
    assert EVAL_JSON.exists(), f"Missing benchmark report at {EVAL_JSON}"

    report = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    assert report["rfc"] == "RFC-0006"

    off = report["gate_off"]
    on = report["gate_on"]
    assert off["noise_fp_committed_pct"] > 0.0
    assert on["noise_fp_committed_pct"] == 0.0
    assert on["noise_fp_tentative_pct"] == 0.0
    assert on["noise_gate_open_pct"] == 0.0
    assert on["chord_gate_open_pct"] == 100.0
    assert on["dsp_ms"]["p50"] <= 2.0
    for chord in ("C", "G", "Am", "F"):
        assert chord in on["detected_chord_symbols"]


def test_node_wasm_live_noise_gate_hpf_and_decoder_n_gating() -> None:
    assert PKG_NODE_JS.exists(), "pkg-node must be built before running WASM anti-noise test"

    script = f"""
import {{ createRequire }} from 'node:module';
const require = createRequire(import.meta.url);
const wasm = require({json.dumps(str(PKG_NODE_JS))});

const sr = 22050;
const nSamples = sr * 2;

function scaleDbfs(buf, targetDbfs) {{
  let sumSq = 0;
  for (let i = 0; i < buf.length; i++) sumSq += buf[i] * buf[i];
  const rms = Math.sqrt(sumSq / buf.length);
  const gain = Math.pow(10, targetDbfs / 20) / Math.max(rms, 1e-12);
  for (let i = 0; i < buf.length; i++) buf[i] *= gain;
}}

// (a) 2s of 50 Hz mains hum at -35 dBFS
const hum = new Float32Array(nSamples);
for (let i = 0; i < nSamples; i++) {{
  hum[i] = Math.sin((2 * Math.PI * 50 * i) / sr);
}}
scaleDbfs(hum, -35);

// (b) 2s polyphonic C major chord (C3, E3, G3, C4, E4) with harmonics 1..4 at -20 dBFS
const chord = new Float32Array(nSamples);
const midiNotes = [48, 52, 55, 60, 64];
for (let i = 0; i < nSamples; i++) {{
  const t = i / sr;
  let acc = 0;
  for (const m of midiNotes) {{
    const f0 = 440 * Math.pow(2, (m - 69) / 12);
    for (let h = 1; h <= 4; h++) {{
      acc += Math.sin(2 * Math.PI * h * f0 * t) / h;
    }}
  }}
  chord[i] = acc;
}}
scaleDbfs(chord, -20);

const proc = new wasm.WasmStreamProcessor(
  22050,
  'hybrid_asym_vqt',
  0.25,
  null,
  null,
  2.0,
  1024,
  true,
  true
);
const gate = new wasm.WasmLiveNoiseGate('normal', null, null, true, true);

const humFrames = proc.push(hum);
let humOpen = 0;
for (const fr of humFrames) {{
  const dec = gate.process_frame(fr.rms_db, fr.raw_log_cqt);
  if (dec.gate_open) humOpen++;
}}

proc.reset();
gate.reset();
const chordFrames = proc.push(chord);
let chordOpen = 0;
for (const fr of chordFrames) {{
  const dec = gate.process_frame(fr.rms_db, fr.raw_log_cqt);
  if (dec.gate_open) chordOpen++;
}}

// (c) Verify WasmLiveDecoder::step_live_gated returns cleanly to N (132) when gate_open=false
const decoder = new wasm.WasmLiveDecoder(2, 0.7, 0.99);
const bassLogProbs = new Float32Array(13).fill(-6.0);
bassLogProbs[0] = -0.05;

// Emit state 0 (C:maj) while gate is open
const cChordLogProbs = new Float32Array(133).fill(-8.0);
cChordLogProbs[0] = -0.02;
let lastOpenStep = null;
for (let i = 0; i < 6; i++) {{
  lastOpenStep = decoder.step_live_gated(cChordLogProbs, bassLogProbs, 0.05, true, 0.42, 0.06, 0.94);
}}

// Now feed weak/ambiguous non-N chord emission with gate_open=false
const weakNoiseChordLogProbs = new Float32Array(133).fill(-6.5);
weakNoiseChordLogProbs[22] = -0.6;
weakNoiseChordLogProbs[132] = -1.2;
let lastGatedStep = null;
for (let i = 0; i < 8; i++) {{
  lastGatedStep = decoder.step_live_gated(weakNoiseChordLogProbs, bassLogProbs, 0.05, false, 0.42, 0.06, 0.94);
}}

console.log(JSON.stringify({{
  humCount: humFrames.length,
  humOpen,
  chordCount: chordFrames.length,
  chordOpen,
  openCommitted: lastOpenStep?.committed?.state ?? null,
  gatedTentative: lastGatedStep?.tentative_state ?? null,
  gatedCommitted: lastGatedStep?.committed?.state ?? null
}}));
"""
    res = subprocess.run(
        ["node", "--input-type=module"],
        input=script,
        capture_output=True,
        text=True,
        check=True,
    )
    stats = json.loads(res.stdout.strip().splitlines()[-1])
    assert stats["humCount"] >= 20
    assert stats["humOpen"] == 0
    assert stats["chordCount"] >= 20
    assert stats["chordOpen"] / stats["chordCount"] >= 0.90
    assert stats["openCommitted"] == 0
    assert stats["gatedTentative"] == 132
    assert stats["gatedCommitted"] == 132
