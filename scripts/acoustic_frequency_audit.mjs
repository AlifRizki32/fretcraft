/**
 * FretCraft Studio — Reusable Engineered Acoustic & Microphone Frequency Audit.
 *
 * Self-contained pure-ESM physical-modeling guitar + microphone/room benchmark that injects
 * deterministic acoustic signals directly into the exact production Live Mic pipeline:
 *   WasmStreamProcessor(48000, 'hybrid_asym_vqt', rho=0.25, gamma=2.0, hop=1024, tuning=true, hpf=true)
 *   + Pre-AGC + WasmLiveNoiseGate + Track B INT8 ONNX (SHA-256 verified in os.tmpdir())
 *   + Causal L_a=2 delay line + WasmTwoStageVerifier('pro', false).
 *
 * Guardrails:
 * - Zero-Local-Weights / Zero-Local-Dataset: ONNX assets are downloaded to `os.tmpdir()`
 *   and ALWAYS deleted in `finally`.
 * - Does not write into the Git workspace unless `--out <path>` is explicitly passed.
 *
 * Usage:
 *   node scripts/acoustic_frequency_audit.mjs            # Fast regression suite (~35s)
 *   node scripts/acoustic_frequency_audit.mjs --full     # Full 4-guitar x 3-mic x 12-quality audit
 *   node scripts/acoustic_frequency_audit.mjs --out /tmp/audit.json
 */

import { createRequire } from 'node:module';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(__dirname, '..');
const require = createRequire(path.join(REPO, 'web', 'package.json'));
const wasm = require(path.join(REPO, 'crates', 'fretcraft-wasm', 'pkg-node', 'fretcraft_wasm.js'));
const ort = require('onnxruntime-web');
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

const SR = 48_000;
const CHUNK = 512;
const W = 32;
const LA = 2;
const NB = 144;
const NQ = 11;
const NS = 133;
const OPEN_MIDI = [40, 45, 50, 55, 59, 64]; // E2 A2 D3 G3 B3 E4

// ============================================================================
// Deterministic Physical-Modeling Guitar + Microphone / Room Synthesizer
// ============================================================================

function mulberry32(seed) {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const midiToHz = (midi, cents = 0) => 440 * Math.pow(2, (midi - 69 + cents / 100) / 12);

function shapeToStrings(shape) {
  const out = [];
  for (let s = 0; s < 6; s++) {
    const c = shape[s];
    if (!c || c === 'x' || c === 'X') continue;
    const fret = parseInt(c, 36);
    out.push({ stringIdx: s, fret, openMidi: OPEN_MIDI[s], midi: OPEN_MIDI[s] + fret });
  }
  return out;
}

const GUITAR_PROFILES = {
  steel_acoustic: {
    name: 'steel_acoustic',
    woundMaxString: 3,
    bWound: 1.6e-4,
    bPlain: 4.5e-5,
    betaPick: 0.17,
    pickWidth: 0.018,
    pickupCombBeta: 0,
    tauScale: 2.0,
    tauExp: 0.35,
    harmRollExp: 1.05,
    harmDamp: 0.16,
    pluckCents: 6.5,
    attackSec: 0.0022,
    clickGain: 0.07,
    strumSpreadSec: 0.028,
    globalDetuneCents: 0,
    perStringDriftCents: 3.0,
    velocityJitterDb: 1.5,
    trebleAttenDb: 0,
    buzzAmount: 0,
    bodyPeaks: [
      { fc: 102, q: 3.4, gDb: 3.0 },
      { fc: 208, q: 4.0, gDb: 2.4 },
      { fc: 415, q: 3.0, gDb: 1.4 },
      { fc: 2650, q: 1.6, gDb: 1.5 },
    ],
    guitarHpf: 0,
    guitarLpf: 0,
  },
  nylon_classical: {
    name: 'nylon_classical',
    woundMaxString: 2,
    bWound: 7.0e-5,
    bPlain: 3.0e-5,
    betaPick: 0.24,
    pickWidth: 0.055,
    pickupCombBeta: 0,
    tauScale: 1.55,
    tauExp: 0.42,
    harmRollExp: 1.38,
    harmDamp: 0.30,
    pluckCents: 2.5,
    attackSec: 0.0055,
    clickGain: 0.015,
    strumSpreadSec: 0.036,
    globalDetuneCents: 0,
    perStringDriftCents: 3.5,
    velocityJitterDb: 1.8,
    trebleAttenDb: -1.0,
    buzzAmount: 0,
    bodyPeaks: [
      { fc: 94, q: 3.8, gDb: 3.6 },
      { fc: 195, q: 4.0, gDb: 2.8 },
      { fc: 380, q: 2.8, gDb: 1.2 },
    ],
    guitarHpf: 0,
    guitarLpf: 3200,
  },
  electric_clean: {
    name: 'electric_clean',
    woundMaxString: 2,
    bWound: 1.2e-4,
    bPlain: 3.5e-5,
    betaPick: 0.16,
    pickWidth: 0.015,
    pickupCombBeta: 0.19,
    tauScale: 3.3,
    tauExp: 0.30,
    harmRollExp: 0.98,
    harmDamp: 0.11,
    pluckCents: 7.5,
    attackSec: 0.0018,
    clickGain: 0.05,
    strumSpreadSec: 0.024,
    globalDetuneCents: 0,
    perStringDriftCents: 2.0,
    velocityJitterDb: 1.2,
    trebleAttenDb: 0,
    buzzAmount: 0,
    bodyPeaks: [
      { fc: 500, q: 1.1, gDb: -2.2 },
      { fc: 2800, q: 2.2, gDb: 4.0 },
    ],
    guitarHpf: 82,
    guitarLpf: 4600,
  },
  beginner_imperfect: {
    name: 'beginner_imperfect',
    woundMaxString: 3,
    bWound: 1.7e-4,
    bPlain: 5.0e-5,
    betaPick: 0.18,
    pickWidth: 0.022,
    pickupCombBeta: 0,
    tauScale: 1.65,
    tauExp: 0.38,
    harmRollExp: 1.08,
    harmDamp: 0.19,
    pluckCents: 9.0,
    attackSec: 0.0028,
    clickGain: 0.09,
    strumSpreadSec: 0.046,
    globalDetuneCents: -18.0,
    perStringDriftCents: 7.5,
    velocityJitterDb: 4.0,
    trebleAttenDb: -3.5,
    buzzAmount: 0.16,
    bodyPeaks: [
      { fc: 105, q: 3.2, gDb: 2.6 },
      { fc: 215, q: 3.8, gDb: 2.0 },
      { fc: 430, q: 2.8, gDb: 1.3 },
    ],
    guitarHpf: 0,
    guitarLpf: 0,
  },
};

const MIC_PROFILES = {
  close_condenser: {
    name: 'close_condenser',
    rmsDb: -20,
    rt60: 0.20,
    wet: 0.14,
    hpfHz: 45,
    lpfHz: 0,
    boxinessHz: 0,
    boxinessQ: 1.5,
    boxinessDb: 0,
    noiseDb: -62,
    humDb: -92,
  },
  laptop_mic_distant: {
    name: 'laptop_mic_distant',
    rmsDb: -36,
    rt60: 0.35,
    wet: 0.36,
    hpfHz: 150,
    lpfHz: 3800,
    boxinessHz: 450,
    boxinessQ: 1.8,
    boxinessDb: 4.0,
    noiseDb: -52,
    humDb: -58,
  },
  reverberant_room: {
    name: 'reverberant_room',
    rmsDb: -32,
    rt60: 0.65,
    wet: 0.50,
    hpfHz: 100,
    lpfHz: 5500,
    boxinessHz: 350,
    boxinessQ: 1.5,
    boxinessDb: 2.0,
    noiseDb: -50,
    humDb: -58,
  },
};

function biquadPeak(x, fc, q, gDb) {
  if (!fc || Math.abs(gDb) < 1e-3) return;
  const A = Math.pow(10, gDb / 40);
  const w = (2 * Math.PI * fc) / SR;
  const al = Math.sin(w) / (2 * q);
  const c = Math.cos(w);
  const a0 = 1 + al / A;
  const b0 = (1 + al * A) / a0;
  const b1 = (-2 * c) / a0;
  const b2 = (1 - al * A) / a0;
  const a1 = (-2 * c) / a0;
  const a2 = (1 - al / A) / a0;
  let z1 = 0;
  let z2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    const y = b0 * v + z1;
    z1 = b1 * v - a1 * y + z2;
    z2 = b2 * v - a2 * y;
    x[i] = y;
  }
}

function biquadFilter(x, fc, isHighpass) {
  if (!fc || fc <= 0 || fc >= 0.45 * SR) return;
  const w = (2 * Math.PI * fc) / SR;
  const c = Math.cos(w);
  const al = Math.sin(w) / Math.SQRT2;
  const a0 = 1 + al;
  const b0 = (isHighpass ? 1 + c : 1 - c) / 2 / a0;
  const b1 = (isHighpass ? -(1 + c) : 1 - c) / a0;
  const b2 = b0;
  const a1 = (-2 * c) / a0;
  const a2 = (1 - al) / a0;
  let z1 = 0;
  let z2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    const y = b0 * v + z1;
    z1 = b1 * v - a1 * y + z2;
    z2 = b2 * v - a2 * y;
    x[i] = y;
  }
}

function schroederDamped(x, rt60, wet) {
  if (!rt60 || rt60 <= 0.02 || !wet || wet <= 0) return;
  const delaysMs = [29.7, 37.1, 41.1, 43.7];
  const damp = 0.25;
  const y = new Float32Array(x.length);
  for (const dMs of delaysMs) {
    const D = Math.round((dMs / 1000) * SR);
    const g = Math.pow(10, (-3 * (dMs / 1000)) / rt60);
    const buf = new Float32Array(x.length);
    let lp = 0;
    for (let i = 0; i < x.length; i++) {
      const delayed = i >= D ? buf[i - D] : 0;
      lp = delayed * (1 - damp) + lp * damp;
      buf[i] = x[i] + g * lp;
      y[i] += buf[i] * 0.25;
    }
  }
  for (const [dMs, g] of [[5.0, 0.7], [1.7, 0.7]]) {
    const D = Math.round((dMs / 1000) * SR);
    const tmp = Float32Array.from(y);
    for (let i = 0; i < y.length; i++) {
      const xd = i >= D ? tmp[i - D] : 0;
      const yd = i >= D ? y[i - D] : 0;
      y[i] = -g * tmp[i] + xd + g * yd;
    }
  }
  for (let i = 0; i < x.length; i++) x[i] = (1 - wet) * x[i] + wet * y[i];
}

function renderStiffString(out, st, t0, t1, gain, rng, gprof, detuneCents, buzzAmt, dampFactor = 1.0) {
  const f0 = midiToHz(st.midi, detuneCents);
  const wound = st.stringIdx <= gprof.woundMaxString;
  const B = (wound ? gprof.bWound : gprof.bPlain) * Math.pow(2, Math.max(0, st.fret) / 6);
  const tau1 = gprof.tauScale * Math.pow(110 / f0, gprof.tauExp) * dampFactor;
  const s0 = Math.max(0, Math.round(t0 * SR));
  const s1 = Math.min(out.length, Math.round(t1 * SR));
  const fade = Math.round(0.05 * SR);
  const pluckDelta = Math.pow(2, gprof.pluckCents / 1200) - 1;
  const tauPluck = 0.032;

  if (gprof.clickGain > 0) {
    const clickLen = Math.min(s1 - s0, Math.round(0.008 * SR));
    let prev = 0;
    for (let j = 0; j < clickLen; j++) {
      const wv = rng() * 2 - 1;
      out[s0 + j] += gain * gprof.clickGain * Math.exp(-j / (0.0018 * SR)) * (wv - 0.82 * prev);
      prev = wv;
    }
  }

  const maxN = Math.min(36, Math.floor(9500 / f0));
  for (let n = 1; n <= maxN; n++) {
    const fn = n * f0 * Math.sqrt(1 + B * n * n);
    if (fn > 9500) break;
    const pickComb = Math.abs(Math.sin(n * Math.PI * gprof.betaPick));
    const pwArg = n * Math.PI * gprof.pickWidth;
    const pickSinc = pwArg > 1e-4 ? Math.abs(Math.sin(pwArg) / pwArg) : 1.0;
    const puComb =
      gprof.pickupCombBeta > 0 ? 0.25 + 0.75 * Math.abs(Math.sin(n * Math.PI * gprof.pickupCombBeta)) : 1.0;
    const woundBoost = wound && (n === 2 || n === 3) ? 1.15 : 1.0;
    const an = (pickComb * pickSinc * puComb * woundBoost) / Math.pow(n, gprof.harmRollExp);
    if (an < 1.5e-4) continue;

    const tau = tau1 / (1 + gprof.harmDamp * (n - 1));
    const ph = rng() * 2 * Math.PI;
    const w0 = (2 * Math.PI * fn) / SR;
    const attackSamp = Math.max(1, gprof.attackSec * SR);
    const isBuzz = buzzAmt > 0 && st.fret > 0 && n >= 4 && n <= 14;
    const buzzBoost = isBuzz ? 1 + buzzAmt * 1.8 : 1.0;

    for (let i = s0; i < s1; i++) {
      const k = i - s0;
      const t = k / SR;
      let env = Math.exp(-t / tau);
      if (k < attackSamp) env *= k / attackSamp;
      const rem = s1 - i;
      if (rem < fade) env *= rem / fade;
      const bendT = t < 0.16 ? pluckDelta * tauPluck * (1 - Math.exp(-t / tauPluck)) : pluckDelta * tauPluck;
      let val = Math.sin(w0 * (k + bendT * SR) + ph);
      if (isBuzz && t < 0.26) {
        val *= 1 + buzzAmt * 1.4 * Math.exp(-t / 0.085) * Math.max(0, Math.sin(2 * Math.PI * f0 * t));
      }
      out[i] += gain * an * buzzBoost * env * val;
    }
  }
}

export function synthGuitarChord(opts) {
  const gprof = {
    ...(GUITAR_PROFILES[opts.guitar ?? 'steel_acoustic'] ?? GUITAR_PROFILES.steel_acoustic),
    ...(opts.detuneCents !== undefined ? { globalDetuneCents: opts.detuneCents } : {}),
    ...(opts.buzzAmount !== undefined ? { buzzAmount: opts.buzzAmount } : {}),
  };
  const mprof = {
    ...(MIC_PROFILES[opts.mic ?? 'close_condenser'] ?? MIC_PROFILES.close_condenser),
    ...(opts.rmsDb !== undefined ? { rmsDb: opts.rmsDb } : {}),
    ...(opts.hpfHz !== undefined ? { hpfHz: opts.hpfHz } : {}),
    ...(opts.lpfHz !== undefined ? { lpfHz: opts.lpfHz } : {}),
    ...(opts.noiseDb !== undefined ? { noiseDb: opts.noiseDb } : {}),
  };

  const totalSec = opts.totalSec ?? 3.0;
  const onsets = opts.onsets ?? [0.75];
  const onsetGains = opts.onsetGains ?? onsets.map(() => 1.0);
  const rng = mulberry32(opts.seed ?? 42);
  const strings = shapeToStrings(opts.shape);
  const nSamp = Math.round(totalSec * SR);
  const dry = new Float32Array(nSamp);

  const detunes = strings.map(() => gprof.globalDetuneCents + (rng() * 2 - 1) * gprof.perStringDriftCents);
  const damps = strings.map((st) =>
    gprof.name === 'beginner_imperfect' && st.fret > 0 && rng() < 0.35 ? 0.55 + 0.25 * rng() : 1.0
  );
  const basePerStr = 0.72 / Math.sqrt(Math.max(1, strings.length));
  const sg = opts.stringGainsDb ?? {};

  for (let oIdx = 0; oIdx < onsets.length; oIdx++) {
    const onset = onsets[oIdx];
    const nextOnset = oIdx + 1 < onsets.length ? onsets[oIdx + 1] + 0.04 : totalSec - 0.05;
    const oMul = onsetGains[oIdx] ?? 1.0;
    strings.forEach((st, idx) => {
      const frac = strings.length > 1 ? idx / (strings.length - 1) : 0;
      const stag = Math.max(0, frac * gprof.strumSpreadSec + (rng() - 0.5) * 0.004);
      const velDb = (rng() * 2 - 1) * gprof.velocityJitterDb;
      const trebleDb = st.stringIdx >= 4 ? gprof.trebleAttenDb : 0;
      const g = basePerStr * oMul * Math.pow(10, (velDb + trebleDb + (sg[st.stringIdx] ?? 0)) / 20);
      renderStiffString(dry, st, onset + stag, nextOnset, g, rng, gprof, detunes[idx], gprof.buzzAmount, damps[idx]);
    });
  }

  for (const pk of gprof.bodyPeaks) biquadPeak(dry, pk.fc, pk.q, pk.gDb);
  if (gprof.guitarHpf > 0) biquadFilter(dry, gprof.guitarHpf, true);
  if (gprof.guitarLpf > 0) biquadFilter(dry, gprof.guitarLpf, false);

  if (mprof.rt60 > 0) schroederDamped(dry, mprof.rt60, mprof.wet);
  if (mprof.hpfHz > 0) biquadFilter(dry, mprof.hpfHz, true);
  if (mprof.boxinessHz > 0 && mprof.boxinessDb !== 0) {
    biquadPeak(dry, mprof.boxinessHz, mprof.boxinessQ, mprof.boxinessDb);
  }
  if (mprof.lpfHz > 0) biquadFilter(dry, mprof.lpfHz, false);

  const ref0 = Math.min(nSamp - 1, Math.round((onsets[0] + 0.08) * SR));
  const ref1 = Math.min(nSamp, Math.round((onsets[0] + 0.50) * SR));
  let sq = 0;
  for (let i = ref0; i < ref1; i++) sq += dry[i] * dry[i];
  const scale = Math.pow(10, mprof.rmsDb / 20) / Math.max(1e-9, Math.sqrt(sq / Math.max(1, ref1 - ref0)));

  const nr = mulberry32((opts.seed ?? 42) ^ 0x9e3779b9);
  const noiseBuf = new Float32Array(nSamp);
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  let nSq = 0;
  for (let i = 0; i < nSamp; i++) {
    const wv = nr() * 2 - 1;
    b0 = 0.99765 * b0 + wv * 0.099046;
    b1 = 0.963 * b1 + wv * 0.2965164;
    b2 = 0.57 * b2 + wv * 1.0526913;
    const p = b0 + b1 + b2 + wv * 0.1848;
    noiseBuf[i] = p;
    nSq += p * p;
  }
  const noiseScale =
    mprof.noiseDb > -110 ? Math.pow(10, mprof.noiseDb / 20) / Math.max(1e-9, Math.sqrt(nSq / nSamp)) : 0;
  const humAmp1 = mprof.humDb > -90 ? Math.pow(10, mprof.humDb / 20) * Math.SQRT2 : 0;
  const humAmp2 = mprof.humDb > -90 ? Math.pow(10, (mprof.humDb - 8) / 20) * Math.SQRT2 : 0;
  const humPh1 = nr() * 2 * Math.PI;
  const humPh2 = nr() * 2 * Math.PI;

  const out = new Float32Array(nSamp);
  for (let i = 0; i < nSamp; i++) {
    let v = dry[i] * scale + noiseBuf[i] * noiseScale;
    if (humAmp1 > 0) {
      const t = i / SR;
      v += humAmp1 * Math.sin(2 * Math.PI * 50 * t + humPh1) + humAmp2 * Math.sin(2 * Math.PI * 100 * t + humPh2);
    }
    out[i] = Math.max(-0.98, Math.min(0.98, v));
  }
  return out;
}

/** Synthesizes a continuous multi-chord progression with realistic physical ring-over tails (Stage 06N). */
export function synthContinuousProgression(chords, chordDurSec, opts = {}) {
  const gprof = GUITAR_PROFILES[opts.guitar ?? 'steel_acoustic'] ?? GUITAR_PROFILES.steel_acoustic;
  const preRoll = 0.70;
  const totalSec = preRoll + chords.length * chordDurSec + 0.65;
  const nSamp = Math.round(totalSec * SR);
  const dry = new Float32Array(nSamp);
  const rng = mulberry32(opts.seed ?? 77_010);
  const groundTruth = [];

  for (let cIdx = 0; cIdx < chords.length; cIdx++) {
    const ch = chords[cIdx];
    const t0 = preRoll + cIdx * chordDurSec;
    const tEnd = t0 + chordDurSec;
    groundTruth.push({ index: cIdx, target: ch.target, start: t0, end: tEnd });
    const strings = shapeToStrings(ch.shape);
    const per = 0.72 / Math.sqrt(Math.max(1, strings.length));
    const strums = chordDurSec >= 1.8 ? [[t0, 1.0], [t0 + chordDurSec * 0.5, 0.78]] : [[t0, 1.0]];
    for (let sIdx = 0; sIdx < strums.length; sIdx++) {
      const [onset, mul] = strums[sIdx];
      const isLast = sIdx === strums.length - 1;
      const nextT = isLast ? tEnd : strums[sIdx + 1][0];
      strings.forEach((st, idx) => {
        const frac = strings.length > 1 ? idx / (strings.length - 1) : 0;
        const stag = Math.max(0, frac * gprof.strumSpreadSec + (rng() - 0.5) * 0.003);
        const tailExtra = st.stringIdx <= 2 || st.fret === 0 ? 0.68 : 0.40;
        const noteEnd = isLast ? Math.min(totalSec - 0.05, tEnd + tailExtra) : nextT + 0.12;
        const vel = Math.pow(10, ((rng() * 2 - 1) * 1.4) / 20);
        renderStiffString(dry, st, onset + stag, noteEnd, per * mul * vel, rng, gprof, (rng() - 0.5) * 4, 0, st.stringIdx <= 1 ? 1.35 : 0.85);
      });
    }
  }

  for (const pk of gprof.bodyPeaks) biquadPeak(dry, pk.fc, pk.q, pk.gDb);
  schroederDamped(dry, opts.rt60 ?? 0.50, opts.wet ?? 0.38);

  const a0 = Math.round(preRoll * SR);
  const a1 = Math.round((preRoll + chords.length * chordDurSec) * SR);
  let sq = 0;
  for (let i = a0; i < a1; i++) sq += dry[i] * dry[i];
  const scale = Math.pow(10, (opts.rmsDb ?? -20) / 20) / Math.max(1e-9, Math.sqrt(sq / Math.max(1, a1 - a0)));

  const nr = mulberry32((opts.seed ?? 77_010) ^ 0x517cc1b7);
  const out = new Float32Array(nSamp);
  let b0 = 0, b1 = 0, b2 = 0;
  const nAmp = Math.pow(10, -62 / 20) * 0.18;
  for (let i = 0; i < nSamp; i++) {
    const wv = nr() * 2 - 1;
    b0 = 0.99765 * b0 + wv * 0.099046;
    b1 = 0.963 * b1 + wv * 0.2965164;
    b2 = 0.57 * b2 + wv * 1.0526913;
    out[i] = Math.max(-0.98, Math.min(0.98, dry[i] * scale + (b0 + b1 + b2 + wv * 0.1848) * nAmp));
  }
  return { pcm: out, groundTruth };
}

// ============================================================================
// Exact Production WASM + ONNX Track B INT8 Pipeline Runner
// ============================================================================

async function fetchPinned(url, sha, dst) {
  if (!fs.existsSync(dst)) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status} ${url}`);
    fs.writeFileSync(dst, Buffer.from(await r.arrayBuffer()));
  }
  const buf = fs.readFileSync(dst);
  const got = crypto.createHash('sha256').update(buf).digest('hex');
  if (got !== sha) throw new Error(`SHA-256 mismatch for ${dst}: got ${got}, expected ${sha}`);
  return buf;
}

function logSoftmax(src, off, len) {
  let mx = -Infinity;
  for (let i = 0; i < len; i++) mx = Math.max(mx, src[off + i]);
  let s = 0;
  for (let i = 0; i < len; i++) s += Math.exp(src[off + i] - mx);
  const ln = mx + Math.log(Math.max(s, 1e-30));
  const o = new Float64Array(len);
  for (let i = 0; i < len; i++) o[i] = src[off + i] - ln;
  return o;
}

function probs133(rl, ql) {
  const lr = logSoftmax(rl, 0, 13);
  const lq = logSoftmax(ql, 0, 12);
  const raw = new Float64Array(NS);
  for (let r = 0; r < 12; r++) for (let q = 0; q < NQ; q++) raw[r * NQ + q] = lr[r] + lq[q];
  raw[132] = 0.5 * (lr[12] + lq[11]);
  return Float32Array.from(logSoftmax(raw, 0, NS), Math.exp);
}

function parseReason(reason) {
  if (!reason || reason === 'none') return {};
  const out = {};
  for (const tok of reason.split(/\s+/)) {
    const eq = tok.indexOf('=');
    if (eq > 0) out[tok.slice(0, eq)] = tok.slice(eq + 1);
  }
  return out;
}

const GATE_PRESETS = {
  normal: { preset: 'normal', openDb: -44, minHarm: 1.08, maxFlat: 0.62 },
  quiet: { preset: 'quiet', openDb: -50, minHarm: 0.92, maxFlat: 0.68 },
};

async function runPipeline(pcm, ctx, pipeOpts = {}) {
  const gp = GATE_PRESETS[pipeOpts.gatePreset ?? 'normal'];
  const proc = new wasm.WasmStreamProcessor(SR, 'hybrid_asym_vqt', 0.25, null, null, 2.0, 1024, true, true);
  proc.set_live_stream_mode(true);
  proc.set_live_agc(pipeOpts.agcEnabled ?? true, -20, 22.0, pipeOpts.manualBoostDb ?? 0, gp.openDb - 10);
  const gate = new wasm.WasmLiveNoiseGate(gp.preset, gp.openDb, gp.minHarm, true, true);
  gate.update_config(gp.openDb, gp.minHarm, gp.maxFlat, true, true);
  const ver = new wasm.WasmTwoStageVerifier('pro', false);

  const ring = Array.from({ length: W }, () => new Float32Array(NB));
  const meta = [];
  let prevFlux = null;
  let prevRej = 0;
  const win = new Float32Array(W * NB);
  const events = [];
  const onsetRef = pipeOpts.onsetRef ?? 0.75;

  try {
    for (let off = 0; off < pcm.length; off += CHUNK) {
      for (const fr of proc.push(pcm.subarray(off, Math.min(pcm.length, off + CHUNK)))) {
        const g = gate.process_frame(fr.rms_db, fr.raw_log_cqt);
        proc.set_live_gate_open_hint(g.gate_open);
        proc.set_live_agc_noise_floor(g.noise_floor_db);
        meta.push({ fr, g });
        const al = meta.length > LA ? meta.shift() : { fr, g };
        ring.shift();
        ring.push(Float32Array.from(fr.tuned_log_cqt));
        for (let w = 0; w < W; w++) {
          const row = ring[w];
          const base = w * NB;
          for (let b = 0; b < NB; b++) win[base + b] = (row[b] - ctx.normMean[b]) / ctx.normStdSafe[b];
        }
        const tensor = new ort.Tensor('float32', win, [1, W, NB]);
        const o = await ctx.session.run({ [ctx.inputName]: tensor });
        const p = probs133(o.root_logits.data, o.quality_logits.data);
        const bp = Float32Array.from(logSoftmax(o.bass_logits.data, 0, 13), Math.exp);
        const bndProb = Math.min(1, Math.max(0, Number(o.boundary_prob.data[0] ?? 0)));
        tensor.dispose();
        o.root_logits.dispose();
        o.quality_logits.dispose();
        o.bass_logits.dispose();
        o.boundary_prob.dispose();

        const raw = Float32Array.from(al.fr.raw_log_cqt);
        let flux = 0;
        if (!prevFlux) {
          prevFlux = new Float32Array(108);
          for (let b = 0; b < 108; b++) prevFlux[b] = Math.expm1(Math.max(0, raw[b]));
        } else {
          let pd = 0;
          let pe = 0;
          for (let b = 0; b < 108; b++) {
            const c = Math.expm1(Math.max(0, raw[b]));
            if (c > prevFlux[b]) pd += c - prevFlux[b];
            pe += prevFlux[b];
            prevFlux[b] = c;
          }
          flux = pd / (pe + 0.05);
        }

        const d =
          typeof ver.step_with_boundary === 'function'
            ? ver.step_with_boundary(p, bp, raw, al.g.gate_open, al.g.rms_db, al.g.harmonicity_score, flux, bndProb)
            : ver.step(p, bp, raw, al.g.gate_open, al.g.rms_db, al.g.harmonicity_score, flux);
        if (d.newly_verified) {
          events.push({
            ts: Number(al.fr.timestamp_sec.toFixed(3)),
            kind: 'verified',
            sym: d.latched_symbol,
            cand: d.eval_candidate,
            p_r1: Number((d.eval_p_root ?? 0).toFixed(3)),
            fpost: Number((d.eval_fused_post ?? 0).toFixed(4)),
            ice: Number((d.eval_in_chord_energy ?? 0).toFixed(3)),
            llr: Number((d.eval_llr_margin ?? 0).toFixed(3)),
            qpath: d.quality_path,
            rearm: d.last_rearm ?? 'none',
            code: 'none',
            src: 'verified',
          });
        } else if (d.reject_seq > prevRej && d.reject_code !== 'too_short' && d.reject_code !== 'none') {
          const parsed = parseReason(d.last_reject_reason);
          events.push({
            ts: Number(al.fr.timestamp_sec.toFixed(3)),
            kind: 'reject',
            sym: d.latched_symbol,
            cand: d.eval_candidate,
            p_r1: Number((d.eval_p_root ?? 0).toFixed(3)),
            fpost: Number((d.eval_fused_post ?? 0).toFixed(4)),
            ice: Number((d.eval_in_chord_energy ?? 0).toFixed(3)),
            llr: Number((d.eval_llr_margin ?? 0).toFixed(3)),
            qpath: parsed.qpath ?? d.quality_path,
            code: d.reject_code,
            src: parsed.src ?? 'unknown',
          });
        }
        prevRej = d.reject_seq;
      }
    }
  } finally {
    proc.free();
    gate.free();
    ver.free();
  }

  const postEvents = events.filter((e) => e.ts >= onsetRef);
  return { firstEvent: postEvents[0] ?? null, events: postEvents };
}

// ============================================================================
// Suite Definitions & CLI Runner
// ============================================================================

async function main() {
  const args = process.argv.slice(2);
  const fullMode = args.includes('--full');
  const outIdx = args.indexOf('--out');
  const outPath = outIdx >= 0 && args[outIdx + 1] ? path.resolve(args[outIdx + 1]) : null;

  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fc_acoustic_audit_'));
  const tStart = Date.now();

  try {
    const pinsAll = JSON.parse(fs.readFileSync(path.join(REPO, 'shared', 'model_cdn_pins.json'), 'utf-8'));
    const trackB = pinsAll.tracks.B;
    const manBuf = await fetchPinned(
      trackB.files['model-manifest.json'].url,
      trackB.files['model-manifest.json'].sha256,
      path.join(workDir, 'model-manifest.json')
    );
    const man = JSON.parse(manBuf.toString('utf-8'));
    const onnxBuf = await fetchPinned(
      trackB.files['fretnet-int8.onnx'].url,
      trackB.files['fretnet-int8.onnx'].sha256,
      path.join(workDir, 'fretnet-int8.onnx')
    );

    const session = await ort.InferenceSession.create(new Uint8Array(onnxBuf), {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    const ctx = {
      session,
      inputName: session.inputNames[0],
      normMean: Float32Array.from(man.norm_stats.mean),
      normStdSafe: Float32Array.from(man.norm_stats.std, (v) => (v > 1e-8 ? v : 1.0)),
    };

    // 1. Core regression suite (P1.2 LLR veto, OOV dim7 guard, true dim/m7b5/aug, quiet gate cliff)
    const coreSpecs = [
      // OOV dim7 shapes (must reject cleanly, zero false dim-triad latches)
      { id: 'dim7_Ddim7_laptop', group: 'dim7_oov', target: 'Ddim7', oov: true, synth: { shape: 'xx0101', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6020 } },
      { id: 'dim7_Bdim7_laptop', group: 'dim7_oov', target: 'Bdim7', oov: true, synth: { shape: 'x2313x', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6021 } },
      { id: 'dim7_Fdim7_laptop', group: 'dim7_oov', target: 'Fdim7', oov: true, synth: { shape: 'xx3434', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6022 } },
      { id: 'dim7_Cdim7_laptop', group: 'dim7_oov', target: 'Cdim7', oov: true, synth: { shape: 'x3424x', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6023 } },
      { id: 'dim7_Edim7_laptop', group: 'dim7_oov', target: 'Edim7', oov: true, synth: { shape: 'xx2323', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6025 } },
      // True in-vocab dim / m7b5 / aug (must stay 100% exact)
      { id: 'dim_Ddim_laptop', group: 'altered_in_vocab', target: 'Ddim', synth: { shape: 'xx0131', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6029 } },
      { id: 'dim_Bdim_laptop', group: 'altered_in_vocab', target: 'Bdim', synth: { shape: 'x2343x', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6030 } },
      { id: 'm7b5_Bm7b5_laptop', group: 'altered_in_vocab', target: 'Bm7b5', synth: { shape: 'x2323x', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6032 } },
      { id: 'm7b5_Am7b5_laptop', group: 'altered_in_vocab', target: 'Am7b5', synth: { shape: 'x01013', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6033 } },
      { id: 'aug_Caug_laptop', group: 'altered_in_vocab', target: 'Caug', synth: { shape: 'x3211x', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6036 } },
      { id: 'aug_Faug_laptop', group: 'altered_in_vocab', target: 'Faug', synth: { shape: 'xx3221', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -35, seed: 6038 } },
      // Fix #1 P1.2 LLR regression (F7 weak barre must verify F7, not chroma_mismatch)
      { id: 'F7_131211_laptop', group: 'p12_f7', target: 'F7', synth: { shape: '131211', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -28, seed: 88000 } },
      { id: 'F7_131211_weakBarre_buzz', group: 'p12_f7', target: 'F7', synth: { shape: '131211', guitar: 'beginner_imperfect', mic: 'laptop_mic_distant', rmsDb: -28, stringGainsDb: { 0: -10, 2: -8, 5: -8 }, seed: 88012 } },
      // Quiet-mic gate cliff (-38 dBFS passes normal; -46 dBFS blocked on normal, rescued on quiet gate)
      { id: 'G7_laptop_m38_normal', group: 'quiet_cliff', target: 'G7', synth: { shape: '320001', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -38, seed: 6466 }, pipe: { gatePreset: 'normal' } },
      { id: 'G7_laptop_m46_normal', group: 'quiet_cliff', target: 'N_GATE_CLOSED', expectGateClosed: true, synth: { shape: '320001', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -46, seed: 6450 }, pipe: { gatePreset: 'normal' } },
      { id: 'G7_laptop_m46_quietGate', group: 'quiet_cliff', target: 'G7', synth: { shape: '320001', guitar: 'steel_acoustic', mic: 'laptop_mic_distant', rmsDb: -46, seed: 6450 }, pipe: { gatePreset: 'quiet' } },
    ];

    const coreResults = [];
    for (const sp of coreSpecs) {
      const pcm = synthGuitarChord(sp.synth);
      const res = await runPipeline(pcm, ctx, sp.pipe);
      const ev = res.firstEvent;
      let pass = false;
      if (sp.oov) pass = !ev || ev.kind === 'reject';
      else if (sp.expectGateClosed) pass = ev === null;
      else pass = ev?.kind === 'verified' && ev.sym === sp.target;
      coreResults.push({ id: sp.id, group: sp.group, target: sp.target, pass, event: ev });
    }

    // 1b. Stage 06N Continuous Ring-Over & Same-Root Legato Regression Checks
    const continuousSpecs = [
      {
        id: 'ring_over_CGAmF_110bpm',
        group: 'stage06n_continuous',
        chordDurSec: 2.18,
        chords: [
          { target: 'C', shape: 'x32010' },
          { target: 'G', shape: '320003' },
          { target: 'Am', shape: 'x02210' },
          { target: 'F', shape: '133211' },
        ],
        maxTransitionLagMs: 950,
      },
      {
        id: 'same_root_legato_C_Cmaj7_C7_C',
        group: 'stage06n_same_root_legato',
        chordDurSec: 2.0,
        chords: [
          { target: 'C', shape: 'x32010' },
          { target: 'Cmaj7', shape: 'x32000' },
          { target: 'C7', shape: 'x32310' },
          { target: 'C', shape: 'x32010' },
        ],
        maxTransitionLagMs: 650,
      },
      {
        id: 'same_root_legato_G_Gsus4_G7_G',
        group: 'stage06n_same_root_legato',
        chordDurSec: 2.0,
        chords: [
          { target: 'G', shape: '320003' },
          { target: 'Gsus4', shape: '355533' },
          { target: 'G7', shape: '320001' },
          { target: 'G', shape: '320003' },
        ],
        maxTransitionLagMs: 650,
      },
    ];
    for (const cs of continuousSpecs) {
      const { pcm, groundTruth } = synthContinuousProgression(cs.chords, cs.chordDurSec, { seed: 77_010 });
      const res = await runPipeline(pcm, ctx, { onsetRef: 0.70 });
      const vers = res.events.filter((e) => e.kind === 'verified');
      let hit = 0;
      const lags = [];
      for (const gt of groundTruth) {
        const match = vers.find((e) => e.ts >= gt.start && e.ts < gt.end && e.sym === gt.target);
        if (match) {
          hit += 1;
          if (gt.index > 0) lags.push(Math.round((match.ts - gt.start) * 1000));
        }
      }
      const meanLagMs = lags.length ? Math.round(lags.reduce((a, b) => a + b, 0) / lags.length) : null;
      const pass = hit === groundTruth.length && (meanLagMs === null || meanLagMs <= cs.maxTransitionLagMs);
      coreResults.push({
        id: cs.id,
        group: cs.group,
        target: cs.chords.map((c) => c.target).join('->'),
        pass,
        event: { hit, total: groundTruth.length, mean_lag_ms: meanLagMs, verified: vers.map((e) => `${e.sym}@${e.ts}(${e.rearm})`) },
      });
    }

    // 2. Multi-guitar x multi-mic chord matrix (compact in default mode, full 288-trial in --full)
    const guitars = ['steel_acoustic', 'nylon_classical', 'electric_clean', 'beginner_imperfect'];
    const mics = fullMode ? ['close_condenser', 'laptop_mic_distant', 'reverberant_room'] : ['close_condenser', 'laptop_mic_distant'];
    const chords = fullMode
      ? [
          { q: 'maj', target: 'C', shape: 'x32010' }, { q: 'maj', target: 'F', shape: '133211' },
          { q: 'min', target: 'Am', shape: 'x02210' }, { q: 'min', target: 'Em', shape: '022000' },
          { q: '7', target: 'G7', shape: '320001' }, { q: '7', target: 'D7', shape: 'xx0212' },
          { q: 'maj7', target: 'Cmaj7', shape: 'x32000' }, { q: 'maj7', target: 'Fmaj7', shape: 'xx3210' },
          { q: 'm7', target: 'Am7', shape: 'x02010' }, { q: 'm7', target: 'Dm7', shape: 'xx0211' },
          { q: 'm7b5', target: 'Bm7b5', shape: 'x2323x' }, { q: 'm7b5', target: 'Am7b5', shape: 'x01013' },
          { q: 'dim', target: 'Ddim', shape: 'xx0131' }, { q: 'dim', target: 'Bdim', shape: 'x2343x' },
          { q: 'aug', target: 'Caug', shape: 'x3211x' }, { q: 'aug', target: 'Faug', shape: 'xx3221' },
          { q: 'sus2', target: 'Dsus2', shape: 'xx0230' }, { q: 'sus2', target: 'Asus2', shape: 'x02200' },
          { q: 'sus4', target: 'Dsus4', shape: 'xx0233' }, { q: 'sus4', target: 'Asus4', shape: 'x02230' },
          { q: '5', target: 'E5', shape: '022xxx' }, { q: '5', target: 'A5', shape: 'x022xx' },
        ]
      : [
          { q: 'maj', target: 'C', shape: 'x32010' },
          { q: 'min', target: 'Am', shape: 'x02210' },
          { q: '7', target: 'D7', shape: 'xx0212' },
          { q: 'maj7', target: 'Cmaj7', shape: 'x32000' },
          { q: 'm7', target: 'Dm7', shape: 'xx0211' },
          { q: 'm7b5', target: 'Bm7b5', shape: 'x2323x' },
          { q: 'dim', target: 'Ddim', shape: 'xx0131' },
          { q: 'aug', target: 'Caug', shape: 'x3211x' },
          { q: 'sus2', target: 'Dsus2', shape: 'xx0230' },
          { q: 'sus4', target: 'Asus4', shape: 'x02230' },
        ];

    const matrix = [];
    let seed = 71_000;
    for (const guitar of guitars) {
      for (const mic of mics) {
        for (const ch of chords) {
          const pcm = synthGuitarChord({ shape: ch.shape, guitar, mic, seed: seed++ });
          const res = await runPipeline(pcm, ctx);
          const ev = res.firstEvent;
          const exact = ev?.kind === 'verified' && ev.sym === ch.target;
          const wrong = ev?.kind === 'verified' && ev.sym !== ch.target;
          matrix.push({ guitar, mic, quality: ch.q, target: ch.target, exact, wrong, event: ev });
        }
      }
    }

    const matN = matrix.length;
    const matExact = matrix.filter((r) => r.exact).length;
    const matWrong = matrix.filter((r) => r.wrong).length;
    const matRej = matN - matExact - matWrong;

    const corePass = coreResults.filter((r) => r.pass).length;
    const report = {
      schema_version: '1.0.0',
      mode: fullMode ? 'full' : 'quick',
      generated_at: new Date().toISOString(),
      elapsed_sec: Number(((Date.now() - tStart) / 1000).toFixed(1)),
      model_pin: {
        track: 'B',
        commit_sha: trackB.hf_commit_sha,
        onnx_sha256: trackB.files['fretnet-int8.onnx'].sha256,
      },
      core_regression: {
        passed: corePass,
        total: coreResults.length,
        all_passed: corePass === coreResults.length,
        cases: coreResults,
      },
      matrix_in_vocab: {
        n: matN,
        exact: matExact,
        wrong: matWrong,
        rejected: matRej,
        exact_pct: Number(((matExact / Math.max(1, matN)) * 100).toFixed(1)),
        wrong_pct: Number(((matWrong / Math.max(1, matN)) * 100).toFixed(1)),
        by_guitar: Object.fromEntries(
          guitars.map((g) => {
            const sub = matrix.filter((r) => r.guitar === g);
            const ex = sub.filter((r) => r.exact).length;
            return [g, { exact: ex, n: sub.length, exact_pct: Number(((ex / sub.length) * 100).toFixed(1)) }];
          })
        ),
        by_mic: Object.fromEntries(
          mics.map((m) => {
            const sub = matrix.filter((r) => r.mic === m);
            const ex = sub.filter((r) => r.exact).length;
            return [m, { exact: ex, n: sub.length, exact_pct: Number(((ex / sub.length) * 100).toFixed(1)) }];
          })
        ),
      },
    };

    if (outPath) {
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      fs.writeFileSync(outPath, `${JSON.stringify(report, null, 2)}\n`, 'utf-8');
    }

    console.log(
      JSON.stringify(
        {
          mode: report.mode,
          elapsed_sec: report.elapsed_sec,
          core_regression: `${corePass}/${coreResults.length} (${report.core_regression.all_passed ? 'PASS' : 'FAIL'})`,
          core_failures: coreResults.filter((r) => !r.pass),
          matrix_in_vocab: report.matrix_in_vocab,
        },
        null,
        2
      )
    );

    if (!report.core_regression.all_passed) {
      process.exitCode = 1;
    }
  } finally {
    fs.rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
