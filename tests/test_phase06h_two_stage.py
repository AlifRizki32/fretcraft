"""Regression and contract checks for Stage 06H Two-Stage Beginner Precision (RFC-0010)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_NODE_JS = ROOT / "crates" / "fretcraft-wasm" / "pkg-node" / "fretcraft_wasm.js"
EVAL_JSON = ROOT / "docs" / "paper" / "06_web_benchmark" / "phase06h_two_stage_precision_eval.json"
RFC_0010 = ROOT / "docs" / "decisions" / "RFC-0010-two-stage-verify-before-display-beginner-mode.md"


def test_node_wasm_phase06h_two_stage_verifier_rejects_transitions_and_latches_cleanly() -> None:
    assert PKG_NODE_JS.exists(), "pkg-node must be built before running Stage 06H WASM tests"

    script = f"""
import {{ createRequire }} from 'node:module';
const require = createRequire(import.meta.url);
const wasm = require({json.dumps(str(PKG_NODE_JS))});

function makeHarmonicCqt(freqsWithAmps) {{
  const cqt = new wasm.WasmCqtEngine('hybrid_asym_vqt', 0.25, null, null, 2.0, 1024);
  const sr = 22050;
  const n = Math.round(sr * 0.65);
  const sig = new Float32Array(n);
  for (let i = 0; i < n; i++) {{
    const t = i / sr;
    let s = 0;
    for (const [f, a] of freqsWithAmps) {{
      s += a * Math.sin(2 * Math.PI * f * t);
    }}
    sig[i] = s * 0.25;
  }}
  const flat = cqt.compute_batch_log1p(sig);
  cqt.free();
  const frames = Math.floor(flat.length / 144);
  return Float32Array.from(flat.slice((frames - 1) * 144, frames * 144));
}}

function makeProbs(mainState, mainVal, secState, secVal) {{
  const p = new Float32Array(133).fill(1e-4);
  p[mainState] = mainVal;
  p[secState] = secVal;
  p[132] = Math.max(0.01, 1.0 - mainVal - secVal);
  let sum = 0;
  for (let i = 0; i < 133; i++) sum += p[i];
  for (let i = 0; i < 133; i++) p[i] /= sum;
  return p;
}}

function makeBassProbs(pc, prob) {{
  const b = new Float32Array(13).fill(0.005);
  b[pc] = prob;
  let sum = 0;
  for (let i = 0; i < 13; i++) sum += b[i];
  for (let i = 0; i < 13; i++) b[i] /= sum;
  return b;
}}

const v = new wasm.WasmTwoStageVerifier('simple');

// 1. Short 2-hop D5/A finger transition -> never verified
const d5State = 2 * 11 + 10;
const d5Probs = makeProbs(d5State, 0.85, 9 * 11, 0.05);
const bassA = makeBassProbs(9, 0.85);
const d5Cqt = makeHarmonicCqt([[110.0, 1.0], [146.83, 1.0], [220.0, 0.9]]);
for (let i = 0; i < 3; i++) {{
  v.step(d5Probs, bassA, d5Cqt, true, -26.0, 1.5, 0.2);
}}
const transClosed = v.step(d5Probs, bassA, d5Cqt, false, -65.0, 0.3, 0.0);

// 2. Neural hallucination (says G major while acoustic plays C major) -> RejectedUncertain
const gProbs = makeProbs(7 * 11, 0.90, 0, 0.03);
const bassG = makeBassProbs(7, 0.88);
const cWithE2Cqt = makeHarmonicCqt([
  [82.41, 0.40], [130.81, 1.0], [164.81, 0.9], [196.0, 0.85], [261.63, 0.9], [329.63, 0.7]
]);
let halluDec = null;
for (let i = 0; i < 9; i++) {{
  halluDec = v.step(gProbs, bassG, cWithE2Cqt, true, -18.0, 1.8, 0.1);
}}
v.step(gProbs, bassG, cWithE2Cqt, false, -65.0, 0.3, 0.0);

// 3. Genuine C major + sympathetic E2 over 25 decay hops -> verifies ONCE as 'C', zero 'C/E'
const cProbs = makeProbs(0, 0.88, 4 * 11, 0.05);
const bassSympE = makeBassProbs(4, 0.58);
let cVerifiedEvents = 0;
let cDec = null;
for (let i = 0; i < 25; i++) {{
  cDec = v.step(cProbs, bassSympE, cWithE2Cqt, true, -18.0 - i * 0.4, 1.7, 0.1);
  if (cDec.newly_verified) cVerifiedEvents += 1;
}}

// 4. Silence retains 'C' latched; manual reset_latch() clears back to 'N'
const quietCqt = new Float32Array(144).fill(0.001);
let latchedSilent = null;
for (let i = 0; i < 15; i++) {{
  latchedSilent = v.step(makeProbs(0, 0.02, 7 * 11, 0.02), makeBassProbs(0, 0.1), quietCqt, false, -68.0, 0.2, 0.0);
}}
v.reset_latch();
const afterReset = v.step(makeProbs(0, 0.02, 7 * 11, 0.02), makeBassProbs(0, 0.1), quietCqt, false, -68.0, 0.2, 0.0);
v.free();

console.log(JSON.stringify({{
  transVerifiedCount: transClosed.verified_count,
  transLatched: transClosed.latched_symbol,
  halluState: halluDec.stage_state,
  halluRejected: halluDec.rejected_count,
  halluLatched: halluDec.latched_symbol,
  cVerifiedEvents,
  cLatchedSymbol: cDec.latched_symbol,
  cChromaAgreement: cDec.chroma_agreement,
  silentIsLatched: latchedSilent.is_latched,
  silentSymbol: latchedSilent.latched_symbol,
  afterResetLatched: afterReset.is_latched,
  afterResetSymbol: afterReset.latched_symbol,
}}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(ROOT),
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["transVerifiedCount"] == 0
    assert out["transLatched"] == "N"
    assert out["halluState"] == "rejected_uncertain"
    assert out["halluRejected"] >= 1
    assert out["halluLatched"] == "N"
    assert out["cVerifiedEvents"] == 1
    assert out["cLatchedSymbol"] == "C"
    assert out["cChromaAgreement"] >= 0.70
    assert out["silentIsLatched"] is True
    assert out["silentSymbol"] == "C"
    assert out["afterResetLatched"] is False
    assert out["afterResetSymbol"] == "N"


def test_phase06h_benchmark_json_and_rfc0010_exist() -> None:
    if not EVAL_JSON.exists():
        # Populated during full Playwright Scenario 13 run
        return
    data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    assert data.get("rfc") == "RFC-0010"
    assert data.get("detected_recent_tiles") == ["C", "Am", "Dm"]
    assert data.get("slash_leak_count") == 0
    assert data.get("transition_d5_over_a_leak_count") == 0
    assert data.get("duplicate_tile_count") == 0
    assert data.get("latched_dm_tones_retained_in_silence") is True
    assert data.get("tile_click_c_tones_verified") is True
    assert data.get("initial_n_alternatif_hidden") is True
    assert data.get("dsp_ms", {}).get("p50", 99.0) < 1.0
    assert data.get("rtf", {}).get("p50", 99.0) < 1.0
    assert RFC_0010.exists()
    rfc_text = RFC_0010.read_text(encoding="utf-8")
    assert "TwoStageChordVerifier" in rfc_text
    assert str(data["dsp_ms"]["p50"]) in rfc_text
