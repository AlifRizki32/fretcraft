"""Regression and contract checks for Stage 06G Live Mic Acoustic Precision (RFC-0009)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_NODE_JS = ROOT / "crates" / "fretcraft-wasm" / "pkg-node" / "fretcraft_wasm.js"
EVAL_JSON = ROOT / "docs" / "paper" / "06_web_benchmark" / "phase06g_live_precision_eval.json"
RFC_0009 = ROOT / "docs" / "decisions" / "RFC-0009-live-mic-hierarchical-precision-and-consolidation.md"


def test_node_wasm_phase06g_presets_1x_isolation_side_channel_and_hierarchical_vocab() -> None:
    assert PKG_NODE_JS.exists(), "pkg-node must be built before running Stage 06G WASM tests"

    script = f"""
import {{ createRequire }} from 'node:module';
const require = createRequire(import.meta.url);
const wasm = require({json.dumps(str(PKG_NODE_JS))});

function makeHarmonicSignal(freqsWithAmps, sr = 22050, durSec = 0.65) {{
  const n = Math.round(sr * durSec);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {{
    const t = i / sr;
    let s = 0;
    for (const [f, a] of freqsWithAmps) {{
      s += a * Math.sin(2 * Math.PI * f * t);
    }}
    out[i] = s;
  }}
  return out;
}}

function scaleDbfs(buf, targetDbfs) {{
  let sumSq = 0;
  for (let i = 0; i < buf.length; i++) sumSq += buf[i] * buf[i];
  const rms = Math.sqrt(sumSq / Math.max(1, buf.length));
  const gain = Math.pow(10, targetDbfs / 20) / Math.max(rms, 1e-12);
  for (let i = 0; i < buf.length; i++) buf[i] *= gain;
}}

function lastCqtFrame22k(freqsWithAmps) {{
  const cqt = new wasm.WasmCqtEngine('hybrid_asym_vqt', 0.25, null, null, 2.0, 1024);
  const sig = makeHarmonicSignal(freqsWithAmps, 22050, 0.70);
  scaleDbfs(sig, -18.0);
  const flat = cqt.compute_batch_log1p(sig);
  cqt.free();
  const nFrames = Math.floor(flat.length / 144);
  return Float32Array.from(flat.slice((nFrames - 1) * 144, nFrames * 144));
}}

function makeLogProbs(probsObj) {{
  const p = new Float32Array(133).fill(1e-5);
  for (const [idxStr, val] of Object.entries(probsObj)) {{
    p[Number(idxStr)] = val;
  }}
  let sum = 0;
  for (let i = 0; i < 133; i++) sum += p[i];
  const lp = new Float32Array(133);
  for (let i = 0; i < 133; i++) lp[i] = Math.log(Math.max(p[i] / sum, 1e-7));
  return lp;
}}

// 1. Canonical single-source preset truth from Rust
const presets = wasm.get_live_stability_presets();
const presetIds = presets.map((p) => p.id);
const presetConfirmK = presets.map((p) => p.confirmK);
const presetMinConfs = presets.map((p) => p.minChordConfidence);

// 2. 1.0x Pre-AGC CQT isolation check
const sr48 = 48000;
const quietGuitar = makeHarmonicSignal([
  [87.31, 0.5], [130.81, 0.45], [174.61, 0.55], [220.0, 0.5], [261.63, 0.45], [349.23, 0.4]
], sr48, 1.5);
scaleDbfs(quietGuitar, -38.0);
const procOff = new wasm.WasmStreamProcessor(sr48, 'hybrid_asym_vqt', 0.25, null, null, 2.0, 1024, true, true);
const procAgc = new wasm.WasmStreamProcessor(sr48, 'hybrid_asym_vqt', 0.25, null, null, 2.0, 1024, true, true);
procOff.set_live_stream_mode(true);
procAgc.set_live_stream_mode(true);
procAgc.set_live_agc(true, -20.0, 22.0, 0.0, -53.0);
const frOff = procOff.push(quietGuitar);
const frAgc = procAgc.push(quietGuitar);
procOff.free();
procAgc.free();
const lastOff = frOff[frOff.length - 1];
const lastAgc = frAgc[frAgc.length - 1];
let maxRawDiff = 0;
for (let b = 0; b < 144; b++) {{
  const d = Math.abs(lastAgc.raw_log_cqt[b] - lastOff.raw_log_cqt[b]);
  if (d > maxRawDiff) maxRawDiff = d;
}}
const tunedPeakOff = Math.max(...lastOff.tuned_log_cqt);
const tunedPeakAgc = Math.max(...lastAgc.tuned_log_cqt);

// 3a. Side-channel N_eff solo detection (monophonic A3 + harmonics vs E5 power chord)
const soloCqt = lastCqtFrame22k([
  [220.0, 1.0], [440.0, 0.65], [660.0, 0.48], [880.0, 0.30], [1100.0, 0.20]
]);
let soloStreak = 0;
let soloAfter8 = false;
let soloNeff = 99;
for (let t = 0; t < 8; t++) {{
  const sc = wasm.evaluate_live_side_channel(soloCqt, true, soloStreak);
  soloStreak = sc.solo_streak;
  soloAfter8 = sc.solo_likely;
  soloNeff = sc.n_eff;
}}
const e5Cqt = lastCqtFrame22k([
  [82.41, 1.0], [123.47, 0.95], [164.81, 0.70], [246.94, 0.45], [329.63, 0.25]
]);
let e5Streak = 0;
let e5SoloLikely = false;
let e5Neff = 0;
for (let t = 0; t < 8; t++) {{
  const sc = wasm.evaluate_live_side_channel(e5Cqt, true, e5Streak);
  e5Streak = sc.solo_streak;
  e5SoloLikely = sc.solo_likely;
  e5Neff = sc.n_eff;
}}
const decayAfterPoly = wasm.evaluate_live_side_channel(e5Cqt, true, soloStreak).solo_streak;

// 3b. Overtone-aware maj7 mask (pure C triad with E3 3rd harmonic B4 vs intentional Cmaj7)
function makeSpecLog(binsMap) {{
  const arr = new Float32Array(144).fill(Math.log1p(0.001));
  for (const [b, mag] of Object.entries(binsMap)) {{
    arr[Number(b)] = Math.log1p(mag);
  }}
  return arr;
}}
const cPureCqt = makeSpecLog({{ 20: 1.6, 28: 1.1, 34: 1.0, 44: 1.2, 66: 0.7 }});
const cPureMask = wasm.evaluate_live_side_channel(cPureCqt, true, 0).maj7_overtone_mask;
const cmaj7RealCqt = makeSpecLog({{ 20: 1.6, 28: 1.1, 34: 1.0, 42: 0.9, 44: 1.2, 66: 0.7 }});
const cmaj7RealMask = wasm.evaluate_live_side_channel(cmaj7RealCqt, true, 0).maj7_overtone_mask;

// 3c. Octave-order slash bass verification (D/F# vs root-position C triad)
const dfSlashCqt = lastCqtFrame22k([
  [92.50, 1.0], [146.83, 0.85], [220.00, 0.80], [369.99, 0.65]
]);
const dfSlashMasks = wasm.evaluate_live_side_channel(dfSlashCqt, true, 0).slash_bass_allowed_by_root;
const cRootCqt = lastCqtFrame22k([
  [130.81, 1.0], [164.81, 0.85], [196.00, 0.80], [261.63, 0.65]
]);
const cRootMasks = wasm.evaluate_live_side_channel(cRootCqt, true, 0).slash_bass_allowed_by_root;

// 4a. Hierarchical Simple mode (37-state): marginalizes Cmaj7 -> C, preserves E5, disables slash
const decSimple = new wasm.WasmLiveDecoder(1, 0.20, 0.97);
const smoothSimple = new wasm.WasmLiveSmoother('balanced', true);
smoothSimple.set_vocab_mode('simple');
const dummyCqt = new Float32Array(144).fill(0.05);
const bassG = new Float32Array(13).fill(-6.0);
bassG[7] = -0.05; // G slash bias (must be ignored in Simple)
const allAllowed = new Uint16Array(12).fill(0x0FFF);

const lpCmaj7 = makeLogProbs({{ 3: 0.72, 0: 0.14 }}); // Root 0 (C), qual 3 (maj7)
const simpleCmaj7Syms = [];
for (let t = 0; t < 5; t++) {{
  const pre = smoothSimple.pre_decode(lpCmaj7, t === 0 ? 0.85 : 0.05, dummyCqt, -20.0, 2.5, 0.2, true, -44.0);
  const d = decSimple.step_live_gated(pre.smoothed_chord_log_probs, bassG, t === 0 ? 0.85 : 0.05, true, 0.36, 0.06, 0.80, pre.stay_bias, pre.boundary_release_threshold, 'simple', 0, allAllowed);
  if (d.committed) {{
    const post = smoothSimple.post_decode(d.committed.state, d.committed.bass, d.committed.frame_index, true, false);
    simpleCmaj7Syms.push(post.symbol);
  }}
}}
const lpE5 = makeLogProbs({{ [4 * 11 + 10]: 0.78 }}); // Root 4 (E), qual 10 (5)
const simpleE5Syms = [];
for (let t = 0; t < 5; t++) {{
  const pre = smoothSimple.pre_decode(lpE5, t === 0 ? 0.90 : 0.05, dummyCqt, -20.0, 2.5, 0.2, true, -44.0);
  const d = decSimple.step_live_gated(pre.smoothed_chord_log_probs, bassG, t === 0 ? 0.90 : 0.05, true, 0.36, 0.06, 0.80, pre.stay_bias, pre.boundary_release_threshold, 'simple', 0, allAllowed);
  if (d.committed) {{
    const post = smoothSimple.post_decode(d.committed.state, d.committed.bass, d.committed.frame_index, true, false);
    simpleE5Syms.push(post.symbol);
  }}
}}
decSimple.free();
smoothSimple.free();

// 4b. Standard mode universal slash debounce across Root switch C -> D (`confirm_k >= 2` required for D/F#)
const decStd = new wasm.WasmLiveDecoder(1, 0.20, 0.97);
const smoothStd = new wasm.WasmLiveSmoother('balanced', true);
smoothStd.set_vocab_mode('standard');
const lpC = makeLogProbs({{ 0: 0.90 }});
const bassC = new Float32Array(13).fill(-6.0); bassC[0] = -0.05;
for (let t = 0; t < 5; t++) {{
  const pre = smoothStd.pre_decode(lpC, t === 0 ? 0.85 : 0.04, dummyCqt, -20.0, 2.5, 0.2, true, -44.0);
  const d = decStd.step_live_gated(pre.smoothed_chord_log_probs, bassC, t === 0 ? 0.85 : 0.04, true, 0.36, 0.06, 0.80, pre.stay_bias, pre.boundary_release_threshold, 'standard', 0, allAllowed);
  if (d.committed) smoothStd.post_decode(d.committed.state, d.committed.bass, d.committed.frame_index, true, false);
}}
const lpD = makeLogProbs({{ [2 * 11]: 0.92 }}); // D:maj
const bassFsharp = new Float32Array(13).fill(-6.0); bassFsharp[6] = -0.05;
const bassD = new Float32Array(13).fill(-6.0); bassD[2] = -0.05;
const switch1HopSlashSyms = [];
for (let t = 0; t < 4; t++) {{
  const bArr = t === 0 ? bassFsharp : bassD;
  const pre = smoothStd.pre_decode(lpD, t === 0 ? 0.90 : 0.04, dummyCqt, -20.0, 2.5, 0.2, true, -44.0);
  const d = decStd.step_live_gated(pre.smoothed_chord_log_probs, bArr, t === 0 ? 0.90 : 0.04, true, 0.36, 0.06, 0.80, pre.stay_bias, pre.boundary_release_threshold, 'standard', 0, allAllowed);
  if (d.committed) {{
    const post = smoothStd.post_decode(d.committed.state, d.committed.bass, d.committed.frame_index, true, false);
    switch1HopSlashSyms.push(post.symbol);
  }}
}}
const sustainedSlashSyms = [];
for (let t = 0; t < 4; t++) {{
  const pre = smoothStd.pre_decode(lpD, 0.04, dummyCqt, -20.0, 2.5, 0.2, true, -44.0);
  const d = decStd.step_live_gated(pre.smoothed_chord_log_probs, bassFsharp, 0.04, true, 0.36, 0.06, 0.80, pre.stay_bias, pre.boundary_release_threshold, 'standard', 0, allAllowed);
  if (d.committed) {{
    const post = smoothStd.post_decode(d.committed.state, d.committed.bass, d.committed.frame_index, true, false);
    sustainedSlashSyms.push(post.symbol);
  }}
}}
decStd.free();
smoothStd.free();

console.log(JSON.stringify({{
  presetIds,
  presetConfirmK,
  presetMinConfs,
  rmsDiff: Math.abs(lastAgc.rms_db - lastOff.rms_db),
  maxRawDiff,
  agcGainDb: lastAgc.agc_gain_db,
  tunedPeakRatio: tunedPeakAgc / Math.max(tunedPeakOff, 1e-6),
  soloAfter8,
  soloStreak,
  soloNeff,
  e5SoloLikely,
  e5Neff,
  decayAfterPoly,
  cPureBit0: (cPureMask & 1) !== 0,
  cmaj7RealBit0: (cmaj7RealMask & 1) !== 0,
  dfSlashAllowed: (dfSlashMasks[2] & (1 << 6)) !== 0,
  cRootGSlashBlocked: (cRootMasks[0] & (1 << 7)) === 0,
  simpleCmaj7Last: simpleCmaj7Syms[simpleCmaj7Syms.length - 1],
  simpleE5Last: simpleE5Syms[simpleE5Syms.length - 1],
  simpleHasSlash: [...simpleCmaj7Syms, ...simpleE5Syms].some((s) => s.includes('/')),
  switch1HopLast: switch1HopSlashSyms[switch1HopSlashSyms.length - 1],
  switch1HopAnySlash: switch1HopSlashSyms.some((s) => s.includes('/')),
  sustainedSlashLast: sustainedSlashSyms[sustainedSlashSyms.length - 1],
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

    assert out["presetIds"] == ["responsive", "balanced", "ultra_stable"]
    assert out["presetConfirmK"] == [1, 2, 4]
    c0, c1, c2 = out["presetMinConfs"]
    assert c0 < c1 < c2

    assert out["rmsDiff"] < 1e-4
    assert out["maxRawDiff"] < 1e-5, "raw_log_cqt must stay strictly 1.0x unboosted"
    assert out["agcGainDb"] > 10.0
    assert out["tunedPeakRatio"] > 3.0

    assert out["soloAfter8"] is True and out["soloStreak"] == 8 and out["soloNeff"] < 1.85
    assert out["e5SoloLikely"] is False and out["e5Neff"] >= 1.85
    assert out["decayAfterPoly"] == 4, "leaky solo hysteresis should decay by 4 on a polyphonic frame"

    assert out["cPureBit0"] is True, "3rd-harmonic overtone on pure C triad must set maj7_overtone_mask bit 0"
    assert out["cmaj7RealBit0"] is False, "genuine Cmaj7 with B3 fundamental must clear maj7_overtone_mask bit 0"

    assert out["dfSlashAllowed"] is True, "D/F# with F#2 < D3 must pass octave-order slash check"
    assert out["cRootGSlashBlocked"] is True, "root-position C3 < G3 must reject C/G slash"

    assert out["simpleCmaj7Last"] == "C"
    assert out["simpleE5Last"] == "E5"
    assert out["simpleHasSlash"] is False

    assert out["switch1HopLast"] == "D"
    assert out["switch1HopAnySlash"] is False, "1-hop slash flash across C->D transition must be debounced"
    assert out["sustainedSlashLast"] == "D/F#"


def test_phase06g_eval_artifact_and_rfc0009_gates() -> None:
    assert RFC_0009.exists(), f"Missing RFC-0009 at {RFC_0009}"
    assert len(RFC_0009.read_text(encoding="utf-8").strip()) > 500
    assert EVAL_JSON.exists(), f"Missing Stage 06G benchmark report at {EVAL_JSON}"

    report = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    assert report["rfc"] == "RFC-0009"
    suites = report["suites"]

    a1 = suites["suite_a1_pure_triads"]
    assert a1["missed_chord_count"] == 0
    assert a1["exact_triad_recall_pct"] >= 80.0
    assert a1["extension_leak_rate_pct"] <= 10.0
    assert a1["slash_false_positive_rate_pct"] <= 5.0
    assert a1["dsp_ms"]["p50"] < 1.0
    assert a1["rtf"]["p50"] < 1.0
    assert a1["latency_e2e_tentative_ms"]["p50"] <= 230.0
    assert (
        a1["latency_e2e_lv2_ms"]["p50"] <= 320.0
        or a1["latency_e2e_lv1_ms"]["p50"] <= 280.0
    )

    a2 = suites["suite_a2_intentional_extensions"]
    assert a2["intentional_7th_recall_pct"] >= 70.0
    assert a2["power5_standard_recall_pct"] >= a2["power5_raw_onnx_recall_pct"] - 5.0
    assert a2["slash_df_standard_recall_pct"] >= a2["slash_df_raw_onnx_recall_pct"] - 5.0
    assert a2["simple_mode_slash_count"] == 0

    a3 = suites["suite_a3_artifacts_and_solo"]
    assert a3["noise_and_artifact_fp_pct"] <= 2.0
    assert a3["solo_flag_rate_pct"] >= 70.0
    assert a3["arpeggio_lock_ms"] <= 650.0

    a4 = suites["suite_a4_tunings_capo_detune"]
    assert a4["event_recall_pct"] == 100.0
    assert a4["root_recall_pct"] >= 80.0
    assert abs(a4["mean_silence_reset_cents"]) <= 1.0
    assert a4["silence_noise_fp_pct"] <= 2.0
    assert a4["tuning_est_err_cents"] <= 5.0
    assert a4["spurious_changes_per_min"] <= 8.0
    assert a4["mobile_390x844_overflow_px"] <= 1
