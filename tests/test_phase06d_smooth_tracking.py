"""Regression and contract checks for Stage 06D Smooth Live Tracking Stack (RFC-0007)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_NODE_JS = ROOT / "crates" / "fretcraft-wasm" / "pkg-node" / "fretcraft_wasm.js"
EVAL_JSON = ROOT / "docs" / "paper" / "06_web_benchmark" / "phase06d_smooth_tracking_eval.json"
RFC_0007 = ROOT / "docs" / "decisions" / "RFC-0007-live-mic-smooth-tracking-and-hysteresis-stack.md"


def test_phase06d_smooth_tracking_eval_and_rfc_exist() -> None:
    assert RFC_0007.exists(), f"Missing RFC-0007 at {RFC_0007}"
    assert EVAL_JSON.exists(), f"Missing Stage 06D eval report at {EVAL_JSON}"

    report = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    assert report["rfc"] == "RFC-0007"
    modes = report["modes"]
    for key in ("baseline_off", "responsive", "balanced", "ultra_stable"):
        assert key in modes
        assert modes[key]["all_target_chords_detected"] is True
        assert modes[key]["target_sequence_ordered"] is True
        assert modes[key]["rtf"]["p50"] < 1.0

    bal = modes["balanced"]
    assert bal["target_chords_detected"] == ["C", "G", "Am", "F"]
    assert bal["spurious_flip_count"] == 0
    assert bal["suppressed_flicker_count"] >= 10
    assert bal["spurious_changes_per_min"] < modes["baseline_off"]["spurious_changes_per_min"]
    assert modes["ultra_stable"]["spurious_flip_count"] == 0
    assert modes["ultra_stable"]["suppressed_flicker_count"] >= 10
    assert modes["responsive"]["stray_chord_segments"] == 0


def test_node_wasm_live_smoother_and_boundary_coupled_sticky_decoder() -> None:
    assert PKG_NODE_JS.exists(), "pkg-node must be built before running Stage 06D WASM test"

    script = f"""
import {{ createRequire }} from 'node:module';
const require = createRequire(import.meta.url);
const wasm = require({json.dumps(str(PKG_NODE_JS))});

function makeChordLp(targetIdx, targetProb, secondaryIdx = -1, secondaryProb = 0) {{
  const p = new Float32Array(133).fill(1e-4);
  p[targetIdx] = targetProb;
  if (secondaryIdx >= 0) p[secondaryIdx] = secondaryProb;
  let sum = 0;
  for (let i = 0; i < 133; i++) sum += p[i];
  const lp = new Float32Array(133);
  for (let i = 0; i < 133; i++) lp[i] = Math.log(Math.max(p[i] / sum, 1e-7));
  return lp;
}}

const cqtSilence = new Float32Array(144).fill(0.02);
const cqtStrum = new Float32Array(144).fill(0.05);
cqtStrum[12] = 2.6;
cqtStrum[36] = 2.1;

const bassC = new Float32Array(13).fill(-5.0);
bassC[0] = -0.05;
const bassG = new Float32Array(13).fill(-5.0);
bassG[7] = -0.05;

// C:maj = 0, Em = 45 (root 4*11 + qual 1), F#dim = 72 (root 6*11 + qual 6), G:maj = 77 (root 7*11 + qual 0)
const C_MAJ = 0;
const E_MIN = 4 * 11 + 1;
const GSHARP_NO = 6 * 11 + 6;
const G_MAJ = 7 * 11 + 0;

const smoother = new wasm.WasmLiveSmoother('balanced', true);
const decoder = new wasm.WasmLiveDecoder(1, 0.2, 0.92);

const timeline = [];
let idx = 0;

function step(lp, bassLp, bnd, cqt, rmsDb, harm, sfm, gateOpen) {{
  const pre = smoother.pre_decode(lp, bnd, cqt, rmsDb, harm, sfm, gateOpen, -44.0);
  const dec = decoder.step_live_gated(
    pre.smoothed_chord_log_probs,
    bassLp,
    bnd,
    gateOpen,
    0.42,
    0.06,
    0.94,
    pre.stay_bias,
    pre.boundary_release_threshold
  );
  const rawState = dec.committed ? dec.committed.state : dec.tentative_state;
  const rawBass = dec.committed ? dec.committed.bass : dec.tentative_bass;
  const rawIdx = dec.committed ? dec.committed.frame_index : dec.frame_index;
  const post = smoother.post_decode(rawState, rawBass, rawIdx, gateOpen, pre.transient_hold_active);
  timeline.push(post.symbol);
  idx += 1;
  return post;
}}

// 3 silence frames -> N
for (let i = 0; i < 3; i++) {{
  step(makeChordLp(132, 0.92), new Float32Array(13).fill(-2.5), 0.02, cqtSilence, -58.0, 0.4, 0.75, false);
}}
// Staggered strum frame emitting partial Em -> must be blocked
step(makeChordLp(E_MIN, 0.65, C_MAJ, 0.25), bassC, 0.72, cqtStrum, -20.0, 2.1, 0.35, true);
// Sustained C:maj -> must commit C
for (let i = 0; i < 8; i++) {{
  step(makeChordLp(C_MAJ, 0.88), bassC, 0.05, cqtStrum, -20.0, 2.6, 0.28, true);
}}
// Single-frame finger-lift ghost F#dim -> must be blocked
step(makeChordLp(GSHARP_NO, 0.72, C_MAJ, 0.14), bassC, 0.30, cqtStrum, -28.0, 1.4, 0.44, true);
// Intentional switch to G:maj -> must commit G cleanly
let lastPost = null;
for (let i = 0; i < 10; i++) {{
  lastPost = step(makeChordLp(G_MAJ, 0.90), bassG, i === 0 ? 0.86 : 0.05, cqtStrum, -19.0, 2.7, 0.26, true);
}}

console.log(JSON.stringify({{
  hasEm: timeline.includes('Em'),
  hasGhost: timeline.includes('F#dim'),
  hasC: timeline.includes('C'),
  finalSym: lastPost?.symbol ?? null,
  spuriousFlipCount: lastPost?.spurious_flip_count ?? null,
  suppressedFlickerCount: lastPost?.suppressed_flicker_count ?? null,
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
    assert out["hasEm"] is False
    assert out["hasGhost"] is False
    assert out["hasC"] is True
    assert out["finalSym"] == "G"
    assert out["spuriousFlipCount"] == 0
    assert out["suppressedFlickerCount"] >= 1
