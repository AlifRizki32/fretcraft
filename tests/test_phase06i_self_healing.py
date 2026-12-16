"""Regression and contract checks for Stage 06I Two-Stage Self-Healing Mode (RFC-0011)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_NODE_JS = ROOT / "crates" / "fretcraft-wasm" / "pkg-node" / "fretcraft_wasm.js"
EVAL_JSON = ROOT / "docs" / "paper" / "06_web_benchmark" / "phase06i_two_stage_self_healing_eval.json"
RFC_0011 = ROOT / "docs" / "decisions" / "RFC-0011-two-stage-self-healing-anti-deadlock-and-detune-resilience.md"
APP_TSX = ROOT / "web" / "src" / "App.tsx"
LIVE_MIC_VIEW_TSX = ROOT / "web" / "src" / "components" / "LiveMicView.tsx"


def test_node_wasm_phase06i_self_healing_fast_strum_watchdog_and_corridor() -> None:
    assert PKG_NODE_JS.exists(), "pkg-node must be built before running Stage 06I WASM tests"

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

const cCqt = makeHarmonicCqt([
  [130.81, 1.0], [164.81, 0.95], [196.0, 0.90], [261.63, 0.90], [329.63, 0.85]
]);
const cProbs = makeProbs(0, 0.88, 7 * 11, 0.04);
const bassC = makeBassProbs(0, 0.90);

// 1. Fast 6-hop strum never stalls: <= 14 consecutive Analyzing hops and verifies within 20 hops
const vFast = new wasm.WasmTwoStageVerifier('simple');
let rms = -34.0;
let curAn = 0;
let maxAn = 0;
let verifiedBy20 = 0;
let fastLast = null;
for (let hop = 0; hop < 30; hop++) {{
  if (hop > 0) {{
    rms = (hop % 6 === 0) ? Math.min(-12.0, rms + 7.0) : rms - 0.6;
  }}
  fastLast = vFast.step(cProbs, bassC, cCqt, true, rms, 1.7, 0.25);
  if (fastLast.stage_state === 'analyzing') {{
    curAn += 1;
    maxAn = Math.max(maxAn, curAn);
  }} else {{
    curAn = 0;
  }}
  if (hop === 20) verifiedBy20 = fastLast.verified_count;
}}
vFast.free();

// 2. observe_skipped_hop enforces analyzing watchdog_count >= 1
const vSkip = new wasm.WasmTwoStageVerifier('simple');
for (let i = 0; i < 4; i++) {{
  vSkip.step(cProbs, bassC, cCqt, true, -18.0, 1.7, 0.1);
}}
let skipWatchdog = 0;
let skipMaxAn = 4;
let skipCurAn = 4;
for (let i = 0; i < 16; i++) {{
  const d = vSkip.observe_skipped_hop(true, -18.5);
  if (d.stage_state === 'analyzing') {{
    skipCurAn += 1;
    skipMaxAn = Math.max(skipMaxAn, skipCurAn);
  }} else {{
    skipCurAn = 0;
  }}
  skipWatchdog = Math.max(skipWatchdog, d.watchdog_count);
}}
vSkip.free();

// 3. Option A Dual-Evidence High-Agreement Corridor (0.65 <= p_r1 < 0.72) + negative margin rejection
const vCorrOk = new wasm.WasmTwoStageVerifier('simple');
const cCorrProbs = makeProbs(0, 0.68, 7 * 11, 0.10);
let corrOkDec = null;
for (let i = 0; i < 9; i++) {{
  corrOkDec = vCorrOk.step(cCorrProbs, bassC, cCqt, true, -20.0, 1.7, 0.1);
}}
vCorrOk.free();

const vCorrRej = new wasm.WasmTwoStageVerifier('simple');
const cLowMarginProbs = makeProbs(0, 0.68, 7 * 11, 0.25);
let corrRejDec = null;
for (let i = 0; i < 9; i++) {{
  corrRejDec = vCorrRej.step(cLowMarginProbs, bassC, cCqt, true, -20.0, 1.7, 0.1);
}}
vCorrRej.free();

console.log(JSON.stringify({{
  fastMaxAn: maxAn,
  fastVerifiedBy20: verifiedBy20,
  fastLatched: fastLast.latched_symbol,
  fastVerifyPath: fastLast.verify_path,
  fastKeys: Object.keys(fastLast),
  skipWatchdog,
  skipMaxAn,
  corrOkState: corrOkDec.stage_state,
  corrOkSymbol: corrOkDec.latched_symbol,
  corrOkPath: corrOkDec.verify_path,
  corrOkPRoot: corrOkDec.eval_p_root,
  corrRejState: corrRejDec.stage_state,
  corrRejSymbol: corrRejDec.latched_symbol,
  corrRejPath: corrRejDec.verify_path,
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

    assert out["fastMaxAn"] <= 14
    assert out["fastVerifiedBy20"] >= 1
    assert out["fastLatched"] == "C"
    assert out["fastVerifyPath"] == "main"

    required_keys = {
        "reject_code",
        "reject_seq",
        "cycle_hops",
        "cycle_restarts",
        "watchdog_count",
        "last_rearm",
        "verify_path",
        "eval_candidate",
        "eval_p_root",
        "eval_margin",
        "eval_consistency",
        "eval_chroma_sim",
        "eval_in_chord_energy",
        "eval_peak_rms_db",
    }
    assert required_keys.issubset(set(out["fastKeys"]))

    assert out["skipWatchdog"] >= 1
    assert out["skipMaxAn"] <= 14

    assert out["corrOkState"] == "verified"
    assert out["corrOkSymbol"] == "C"
    assert out["corrOkPath"] == "corridor"
    assert 0.65 <= out["corrOkPRoot"] < 0.72

    assert out["corrRejState"] == "rejected_uncertain"
    assert out["corrRejSymbol"] == "N"
    assert out["corrRejPath"] == "none"


def test_phase06i_eval_json_and_rfc0011_contract() -> None:
    assert EVAL_JSON.exists(), "phase06i_two_stage_self_healing_eval.json must exist"
    data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))

    assert data.get("rfc") == "RFC-0011"
    part_a = data["part_a"]
    glob = data["global"]
    part_b = data["part_b"]

    assert part_a["w1_legato_seq"] == ["C", "Am", "Dm", "G"]
    assert part_a["w2_detuned_quiet_seq"] == ["G", "C", "Am"]
    assert part_a["w3_choke_em_seq"] == ["Em"]
    assert part_a["w3_a_leak_count"] == 0
    assert part_a["w4_c_repeat_count"] >= 2
    assert part_a["w5_noise_false_verifications"] == 0
    assert part_a["w6_post_transition_seq"] == ["Dm"]
    assert part_a["recall"] >= 0.90

    assert glob["slash_leak_count"] == 0
    assert glob["d5_leak_count"] == 0
    assert glob["phantom_count"] == 0
    assert glob["max_consecutive_analyzing_hops"] <= 14

    assert part_b["reset_then_c_ok"] is True
    assert part_b["mode_switch_then_am_ok"] is True
    assert part_b["vocab_toggle_then_dm_ok"] is True
    assert part_b["mid_sustain_reset_then_g_ok"] is True
    assert part_b["max_gap_after_reset_ms"] <= 300.0
    assert part_b["diag_trace_events"] > 0

    assert data["dsp_ms"]["p50"] < 1.0
    assert data["rtf"]["p50"] < 1.0
    assert data["console_errors"] == 0
    assert data["page_errors"] == 0

    assert RFC_0011.exists()
    rfc_text = RFC_0011.read_text(encoding="utf-8")
    assert data["generated_at"] in rfc_text
    assert str(part_a["recall"]) in rfc_text
    assert "0.65" in rfc_text
    assert "TwoStageChordVerifier" in rfc_text
    assert "Known pre-existing E2E variance (Scenario 6)" in rfc_text


def test_phase06i_source_clock_desync_guards() -> None:
    app_src = APP_TSX.read_text(encoding="utf-8")
    live_src = LIVE_MIC_VIEW_TSX.read_text(encoding="utf-8")

    assert "resetGen" in app_src
    assert "emittedAtPerfMs <" not in app_src
    assert "verifySeq" in live_src
    assert "emittedAtPerfMs <" not in live_src
