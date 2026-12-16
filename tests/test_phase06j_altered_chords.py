"""Regression and contract checks for Stage 06J Altered/7th Chords ACTR & Gap Audit (RFC-0012)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_NODE_JS = ROOT / "crates" / "fretcraft-wasm" / "pkg-node" / "fretcraft_wasm.js"
EVAL_JSON = ROOT / "docs" / "paper" / "06_web_benchmark" / "phase06j_altered_chords_and_audit_eval.json"
RFC_0012 = ROOT / "docs" / "decisions" / "RFC-0012-altered-chords-acoustic-rescue-and-project-gap-audit.md"
LIVE_MIC_VIEW_TSX = ROOT / "web" / "src" / "components" / "LiveMicView.tsx"


def test_node_wasm_phase06j_actr_caug_pure_c_and_slash_toggle() -> None:
    assert PKG_NODE_JS.exists(), "pkg-node must be built before running Stage 06J WASM tests"

    script = f"""
import {{ createRequire }} from 'node:module';
const require = createRequire(import.meta.url);
const wasm = require({json.dumps(str(PKG_NODE_JS))});

function midiToHz(m) {{
  return 440.0 * Math.pow(2.0, (m - 69.0) / 12.0);
}}

function makeVoicingCqt(midiWithAmps, extraHarm3 = false) {{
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
      if (extraHarm3) {{
        s += a * 0.30 * Math.sin(6 * Math.PI * f * t);
      }}
    }}
    sig[i] = s * 0.22;
  }}
  const flat = cqt.compute_batch_log1p(sig);
  cqt.free();
  const frames = Math.floor(flat.length / 144);
  return Float32Array.from(flat.slice((frames - 1) * 144, frames * 144));
}}

function makeProbsMix(entries) {{
  const p = new Float32Array(133).fill(1e-4);
  let assigned = 0;
  for (const [idx, val] of entries) {{
    p[idx] = val;
    assigned += val;
  }}
  p[132] = Math.max(0.005, 1.0 - assigned);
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

// 1. Caug (x3211x -> C3=48, E3=52, G#3=56, C4=60) with symmetric neural Aug split in Pro (slash_enabled=false)
const caugCqt = makeVoicingCqt([[48, 1.0], [52, 0.95], [56, 0.95], [60, 0.90]], false);
// Aug quality index = 7 -> root * 11 + 7: C=7, E=51, G#=95
const caugProbs = makeProbsMix([[0 * 11 + 7, 0.455], [8 * 11 + 7, 0.302], [4 * 11 + 7, 0.220]]);
const bassC = makeBassProbs(0, 0.90);

const vAug = new wasm.WasmTwoStageVerifier('pro', false);
const hasSetSlash = typeof vAug.set_slash_enabled === 'function';
let decAug = null;
for (let i = 0; i < 9; i++) {{
  decAug = vAug.step(caugProbs, bassC, caugCqt, true, -20.0, 1.7, 0.12);
}}
vAug.free();

// 2. Pure C triad (x32010 + extraHarm3 + sympathetic open E2=40) in Pro (slash_enabled=false)
const cPureCqt = makeVoicingCqt([[40, 0.22], [48, 1.0], [52, 0.95], [55, 0.90], [60, 0.90], [64, 0.85]], true);
// Neural mistakenly leans Cmaj7 (idx 3) with E bass; ACTR triad_fallback + slash_enabled=false must output pure "C"
const cMaj7FalseProbs = makeProbsMix([[0 * 11 + 3, 0.65], [0 * 11 + 0, 0.25]]);
const bassE = makeBassProbs(4, 0.85);

const vPure = new wasm.WasmTwoStageVerifier('pro', false);
let decPure = null;
for (let i = 0; i < 9; i++) {{
  decPure = vPure.step(cMaj7FalseProbs, bassE, cPureCqt, true, -20.0, 1.7, 0.12);
}}
// Verify runtime set_slash_enabled toggle accepts true/false cleanly without throwing
vPure.set_slash_enabled(true);
vPure.set_slash_enabled(false);
vPure.free();

console.log(JSON.stringify({{
  hasSetSlash,
  augSymbol: decAug.latched_symbol,
  augState: decAug.stage_state,
  augQualityPath: decAug.quality_path,
  augVerifyPath: decAug.verify_path,
  pureSymbol: decPure.latched_symbol,
  pureState: decPure.stage_state,
  pureQualityPath: decPure.quality_path,
  pureVerifyPath: decPure.verify_path,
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

    assert out["hasSetSlash"] is True
    assert out["augState"] == "verified"
    assert out["augSymbol"] == "Caug"
    assert out["augQualityPath"] == "acoustic_rescue"
    assert out["augVerifyPath"] == "main"

    assert out["pureState"] == "verified"
    assert out["pureSymbol"] == "C"
    assert out["pureQualityPath"] == "triad_fallback"
    assert out["pureVerifyPath"] == "main"


def test_phase06j_eval_json_and_rfc0012_contract() -> None:
    assert EVAL_JSON.exists(), "phase06j_altered_chords_and_audit_eval.json must exist"
    data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))

    assert data.get("rfc") == "RFC-0012"
    part_a = data["part_a_altered_pro"]
    part_b_pro = data["part_b_triad_purity_pro"]
    part_b_std = data["part_b_triad_purity_standard"]

    assert part_a["vocab_mode"] == "pro"
    assert part_a["slash_toggle_checked"] is False
    assert part_a["altered_matched_count"] >= 6
    assert part_a["altered_total_count"] == 7
    assert part_a["altered_exact_recall"] >= round(6 / 7, 4)
    assert part_a["phantom_count"] == 0
    assert part_a["slash_leak_count"] == 0
    assert part_a["dsp_ms"]["p50"] < 1.0
    assert part_a["rtf"]["p50"] < 1.0

    for label, part_b in (("pro", part_b_pro), ("standard", part_b_std)):
        assert part_b["vocab_mode"] == label
        assert part_b["slash_toggle_checked"] is False
        assert part_b["recalled_count"] == 4
        assert part_b["triad_purity_pct"] >= 90.0
        assert part_b["extension_leak_count"] == 0
        assert part_b["slash_leak_count"] == 0
        assert part_b["dsp_ms"]["p50"] < 1.0
        assert part_b["rtf"]["p50"] < 1.0

    assert data["console_errors"] == 0
    assert data["page_errors"] == 0

    assert RFC_0012.exists(), "RFC-0012 markdown document must exist"
    rfc_text = RFC_0012.read_text(encoding="utf-8")
    assert data["generated_at"] in rfc_text
    assert "Acoustic Characteristic-Tone Rescue" in rfc_text
    assert "Scenario 6" in rfc_text
    assert "viterbi.rs" in rfc_text


def test_phase06j_live_mic_ui_has_decoupled_slash_toggle_and_vocab_hint() -> None:
    live_src = LIVE_MIC_VIEW_TSX.read_text(encoding="utf-8")
    assert 'data-testid="slash-toggle"' in live_src
    assert 'data-testid="vocab-mode-hint"' in live_src
    assert "resolveSlashEnabled" in live_src
