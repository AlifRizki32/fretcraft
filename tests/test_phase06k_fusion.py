"""Regression and contract checks for Stage 06K-1 Probabilistic Fusion Decoder (RFC-0013 Pillar 1)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_NODE_JS = ROOT / "crates" / "fretcraft-wasm" / "pkg-node" / "fretcraft_wasm.js"
CAL_JSON = ROOT / "docs" / "paper" / "06_web_benchmark" / "phase06k_fusion_calibration.json"
EVAL_JSON = ROOT / "docs" / "paper" / "06_web_benchmark" / "phase06k_pillar1_eval.json"
RFC_0013 = ROOT / "docs" / "decisions" / "RFC-0013-probabilistic-fusion-and-acousticpro-roadmap.md"


def test_node_wasm_phase06k_fusion_api_caug_and_n_guard() -> None:
    assert PKG_NODE_JS.exists(), "pkg-node must be built before running Stage 06K-1 WASM tests"

    script = f"""
import {{ createRequire }} from 'node:module';
const require = createRequire(import.meta.url);
const wasm = require({json.dumps(str(PKG_NODE_JS))});

function midiToHz(m) {{
  return 440.0 * Math.pow(2.0, (m - 69.0) / 12.0);
}}

function makeVoicingCqt(midiWithAmps) {{
  const cqt = new wasm.WasmCqtEngine('hybrid_asym_vqt', 0.25, null, null, 2.0, 1024);
  const sr = 22050;
  const n = Math.round(sr * 0.65);
  const sig = new Float32Array(n);
  for (let i = 0; i < n; i++) {{
    const t = i / sr;
    let s = 0;
    for (const [m, a] of midiWithAmps) {{
      const f = midiToHz(m);
      s += a * (0.65 * Math.sin(2 * Math.PI * f * t) + 0.25 * Math.sin(4 * Math.PI * f * t));
    }}
    sig[i] = s * 0.22;
  }}
  const flat = cqt.compute_batch_log1p(sig);
  cqt.free();
  const frames = Math.floor(flat.length / 144);
  return Float32Array.from(flat.slice((frames - 1) * 144, frames * 144));
}}

function makeProbsMix(entries, pN = null) {{
  const p = new Float32Array(133).fill(1e-4);
  let assigned = 0;
  for (const [idx, val] of entries) {{
    p[idx] = val;
    assigned += val;
  }}
  p[132] = pN !== null ? pN : Math.max(0.005, 1.0 - assigned);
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

// 1. Caug (x3211x -> C3=48, E3=52, G#3=56, C4=60) with symmetric triple split in Pro
const caugCqt = makeVoicingCqt([[48, 1.0], [52, 0.95], [56, 0.95], [60, 0.90]]);
const caugProbs = makeProbsMix([[0 * 11 + 7, 0.34], [4 * 11 + 7, 0.32], [8 * 11 + 7, 0.31]]);
const bassC = makeBassProbs(0, 0.85);

const vAug = new wasm.WasmTwoStageVerifier('pro', false);
const hasSetFusionParams = typeof vAug.set_fusion_params === 'function';
vAug.set_fusion_params(4.0, 0.05, 1.0);
let decAug = null;
for (let i = 0; i < 9; i++) {{
  decAug = vAug.step(caugProbs, bassC, caugCqt, true, -20.0, 1.7, 0.12);
}}
vAug.free();

// 2. High-N neural guard (P_theta(N) ~= 0.60) must never verify a chord even with clean C chroma
const cCqt = makeVoicingCqt([[48, 1.0], [52, 0.95], [55, 0.90], [60, 0.90]]);
const highNProbs = makeProbsMix([[0 * 11 + 0, 0.30]], 0.60);

const vGuardPro = new wasm.WasmTwoStageVerifier('pro', false);
let guardProVerified = false;
let lastGuardPro = null;
for (let i = 0; i < 12; i++) {{
  lastGuardPro = vGuardPro.step(highNProbs, bassC, cCqt, true, -24.0, 1.6, 0.10);
  if (lastGuardPro.newly_verified || lastGuardPro.stage_state === 'verified') {{
    guardProVerified = true;
  }}
}}
vGuardPro.free();

const vGuardStd = new wasm.WasmTwoStageVerifier('standard', false);
let guardStdVerified = false;
let lastGuardStd = null;
for (let i = 0; i < 12; i++) {{
  lastGuardStd = vGuardStd.step(highNProbs, bassC, cCqt, true, -24.0, 1.6, 0.10);
  if (lastGuardStd.newly_verified || lastGuardStd.stage_state === 'verified') {{
    guardStdVerified = true;
  }}
}}
vGuardStd.free();

console.log(JSON.stringify({{
  hasSetFusionParams,
  hasEvalFusedPost: Object.prototype.hasOwnProperty.call(decAug, 'eval_fused_post'),
  augSymbol: decAug.latched_symbol,
  augState: decAug.stage_state,
  augFusedPost: decAug.eval_fused_post,
  guardProVerified,
  guardProSymbol: lastGuardPro.latched_symbol,
  guardStdVerified,
  guardStdSymbol: lastGuardStd.latched_symbol,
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

    assert out["hasSetFusionParams"] is True
    assert out["hasEvalFusedPost"] is True
    assert out["augState"] == "verified"
    assert out["augSymbol"] == "Caug"
    assert out["augFusedPost"] >= 0.72
    assert out["guardProVerified"] is False
    assert out["guardProSymbol"] == "N"
    assert out["guardStdVerified"] is False
    assert out["guardStdSymbol"] == "N"


def test_phase06k_calibration_eval_json_and_rfc0013_contract() -> None:
    assert CAL_JSON.exists(), "phase06k_fusion_calibration.json must exist"
    cal = json.loads(CAL_JSON.read_text(encoding="utf-8"))

    assert cal.get("rfc") == "RFC-0013"
    assert cal["fusion_params_selected"] == {"alpha": 4, "eps": 0.05, "temperature": 1}
    assert cal["dev_after"]["all_evaluated"]["ece"] <= 0.05
    assert cal["test_after"]["all_evaluated"]["ece"] <= 0.05
    assert cal["noise_only_guard"]["total_trials"] == 12
    assert cal["noise_only_guard"]["verified_events"] == 0
    assert cal["noise_only_guard"]["passed"] is True
    assert cal["model_pin"]["commit_sha"] == "a8a69a343e156ddd2557442330c398e3bf5876c1"

    assert EVAL_JSON.exists(), "phase06k_pillar1_eval.json must exist"
    ev = json.loads(EVAL_JSON.read_text(encoding="utf-8"))

    assert ev.get("rfc") == "RFC-0013"
    held = ev["heldout_summary"]
    bleed = ev["bleed_purity_summary"]

    assert held["exact_first_strum_pct"] >= 95.0
    assert held["wrong_pct"] <= 2.0
    assert held["slash_leak_count"] == 0

    assert bleed["le_m9_recall_pct"] == 100.0
    assert bleed["le_m9_hijack_count"] <= 1
    assert bleed["m6_hijack_count"] == 0
    assert bleed["slash_leak_count"] == 0

    for win in ev["bleed_windows"]:
        if (win.get("bleed_db") or 0) <= -9 and win.get("any_hijack"):
            assert win["target"] == "D"
            assert win["bleed_db"] == -9
            assert win["first_latched"] == "D"

    assert ev["dsp_ms"]["p50"] < 1.0
    assert ev["rtf"]["p50"] < 1.0
    assert ev["console_errors"] == 0
    assert ev["page_errors"] == 0

    assert RFC_0013.exists(), "RFC-0013 markdown document must exist"
    rfc_text = RFC_0013.read_text(encoding="utf-8")
    assert cal["generated_at"] in rfc_text
    assert ev["generated_at"] in rfc_text
    assert "le_m9_hijack_count <= 1" in rfc_text
    assert "tail_rebounded" in rfc_text
    assert "NOT EXECUTED" in rfc_text
