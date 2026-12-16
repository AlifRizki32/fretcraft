/**
 * Stage 06K-1 (`RFC-0013` Pillar 1) — Fusion Posterior ECE Calibration & Noise-Guard Audit.
 *
 * Replicates the exact Live Mic `two_stage` worker pipeline in Node using `pkg-node` WASM
 * + pinned Track B INT8 ONNX (`shared/model_cdn_pins.json`, SHA-256 verified) downloaded into
 * `os.tmpdir()` and ALWAYS deleted in `finally` (Zero-Local-Weights / Zero-Local-Dataset).
 *
 * Outputs: `docs/paper/06_web_benchmark/phase06k_fusion_calibration.json`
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
const OPEN = [40, 45, 50, 55, 59, 64];

const ALPHA = 4.0;
const EPS = 0.05;
const TEMP_GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0];

const COND = {
  clean: { inharm: false, rt60: 0, lpf: 0 },
  steel_dry: { inharm: true, rt60: 0, lpf: 0 },
  steel_room: { inharm: true, rt60: 0.55, lpf: 6500 },
};

const REGIME_A = [
  ['Caug', 'x3211x'], ['Daug', 'x5433x'], ['Faug', 'x8766x'],
  ['Bdim', 'x2343x'], ['Ddim', 'xx0131'], ['Edim', 'x7898x'],
  ['Bm7b5', 'x2323x'], ['Em7b5', 'x7878x'], ['F#m7b5', '2x221x'],
];
const REGIME_B = [
  ['C7', 'x32310'], ['C7', 'x35353'], ['E7', '020100'], ['A7', 'x02020'],
  ['D7', 'xx0212'], ['G7', '353433'], ['A#7', 'x13131'], ['C7', 'x3231x'],
  ['Am7', '575555'], ['Em7', '022030'], ['Dm7', 'xx0211'], ['Bm7', 'x20202'],
  ['Fmaj7', 'xx3210'], ['Amaj7', 'x02120'], ['Dmaj7', 'xx0222'], ['Cmaj7', 'x35453'],
  ['Gsus4', '355533'], ['Asus4', 'x02230'], ['Esus4', '022200'], ['Dsus2', 'xx0230'], ['Csus2', 'x30033'],
];
const BLEED_TRIADS = [
  ['C', 'x32010', [[59, 59], [50, 50], [40, 40]]],
  ['G', '320003', [[45, 45], [60, 59], [65, 64]]],
  ['Am', 'x02210', [[55, 55], [50, 50], [40, 40]]],
  ['Dm', 'xx0231', [[45, 45], [64, 64], [60, 59]]],
  ['Em', '022000', [[50, 50], [45, 45]]],
  ['E', '022100', [[50, 50], [45, 45]]],
  ['A', 'x02220', [[55, 55], [59, 59], [50, 50]]],
  ['D', 'xx0232', [[64, 64], [45, 45], [67, 64]]],
  ['F', '133211', [[64, 64], [55, 55]]],
];
const BLEED_DB = [-15, -12, -9, -6];

async function fetchPinned(url, sha, dst) {
  if (!fs.existsSync(dst)) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status} ${url}`);
    fs.writeFileSync(dst, Buffer.from(await r.arrayBuffer()));
  }
  const buf = fs.readFileSync(dst);
  const got = crypto.createHash('sha256').update(buf).digest('hex');
  if (got !== sha) throw new Error(`SHA mismatch ${dst}: got ${got}, expected ${sha}`);
  return buf;
}

function logSoftmax(src, off, len) {
  let mx = -Infinity;
  for (let i = 0; i < len; i++) mx = Math.max(mx, src[off + i]);
  let s = 0;
  for (let i = 0; i < len; i++) s += Math.exp(src[off + i] - mx);
  const ln = mx + Math.log(s);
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
  const l = logSoftmax(raw, 0, NS);
  return Float32Array.from(l, Math.exp);
}

function mulberry32(a) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const hz = (m) => 440 * Math.pow(2, (m - 69) / 12);
function inharmB(midi, openMidi) {
  const wound = openMidi <= 50;
  const b0 = wound ? 1.6e-4 : 4.0e-5;
  const fret = Math.max(0, midi - openMidi);
  return b0 * Math.pow(2, fret / 6);
}

function renderString(out, midi, openMidi, t0, t1, gain, rng, cond) {
  const f0 = hz(midi);
  const B = cond.inharm ? inharmB(midi, openMidi) : 0;
  const beta = 0.18;
  const tau1 = 1.8 * Math.pow(110 / f0, 0.35);
  const s0 = Math.round(t0 * SR);
  const s1 = Math.min(out.length, Math.round(t1 * SR));
  const fade = Math.round(0.06 * SR);
  for (let n = 1; n <= 40; n++) {
    const fn = n * f0 * Math.sqrt(1 + B * n * n);
    if (fn > 9000) break;
    const an = Math.abs(Math.sin(n * Math.PI * beta)) / n;
    if (an < 1e-4) continue;
    const tau = tau1 / (1 + 0.18 * (n - 1));
    const ph = rng() * 2 * Math.PI;
    const w = (2 * Math.PI * fn) / SR;
    for (let i = s0; i < s1; i++) {
      const t = (i - s0) / SR;
      let env = Math.exp(-t / tau) * Math.min(1, t / 0.002);
      const rem = s1 - i;
      if (rem < fade) env *= rem / fade;
      out[i] += gain * an * env * Math.sin(w * (i - s0) + ph);
    }
  }
}

function biquadPeak(x, fc, q, gDb) {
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

function lpf2(x, fc) {
  const w = (2 * Math.PI * fc) / SR;
  const c = Math.cos(w);
  const al = Math.sin(w) / Math.SQRT2;
  const a0 = 1 + al;
  const b0 = (1 - c) / 2 / a0;
  const b1 = (1 - c) / a0;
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

function schroeder(x, rt60, wet) {
  const dms = [29.7, 37.1, 41.1, 43.7];
  const y = new Float32Array(x.length);
  for (const d of dms) {
    const D = Math.round((d / 1000) * SR);
    const g = Math.pow(10, (-3 * (d / 1000)) / rt60);
    const buf = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) {
      buf[i] = x[i] + (i >= D ? g * buf[i - D] : 0);
      y[i] += buf[i] * 0.25;
    }
  }
  for (const [d, g] of [[5.0, 0.7], [1.7, 0.7]]) {
    const D = Math.round((d / 1000) * SR);
    const tmp = Float32Array.from(y);
    for (let i = 0; i < y.length; i++) {
      const xd = i >= D ? tmp[i - D] : 0;
      const yd = i >= D ? y[i - D] : 0;
      y[i] = -g * tmp[i] + xd + g * yd;
    }
  }
  for (let i = 0; i < x.length; i++) x[i] = (1 - wet) * x[i] + wet * y[i];
}

function shapeToMidis(shape) {
  const out = [];
  for (let s = 0; s < 6; s++) {
    const c = shape[s];
    if (c === 'x') continue;
    const f = parseInt(c, 36);
    out.push({ midi: OPEN[s] + f, open: OPEN[s] });
  }
  return out;
}

function synthTrial(shape, cond, bleed, seed) {
  const total = 4.0;
  const x = new Float32Array(Math.round(total * SR));
  const rng = mulberry32(seed);
  const strings = shapeToMidis(shape);
  const per = 0.72 / Math.sqrt(strings.length);
  for (const [onset, mul] of [[0.8, 1.0], [1.9, 0.75]]) {
    strings.forEach((st, idx) => {
      const stag = idx * (0.025 / Math.max(1, strings.length - 1));
      renderString(x, st.midi, st.open, onset + stag, 3.0, per * mul, rng, cond);
    });
    if (bleed) {
      renderString(x, bleed.midi, bleed.open, onset + 0.004, 3.0, per * mul * Math.pow(10, bleed.db / 20), rng, cond);
    }
  }
  biquadPeak(x, 102, 3.2, 2.4);
  biquadPeak(x, 208, 4.0, 1.9);
  if (cond.rt60 > 0) schroeder(x, cond.rt60, 0.35);
  if (cond.lpf) lpf2(x, cond.lpf);
  const a0 = Math.round(0.8 * SR);
  const a1 = Math.round(2.95 * SR);
  let sq = 0;
  for (let i = a0; i < a1; i++) sq += x[i] * x[i];
  const sc = Math.pow(10, -20 / 20) / Math.max(1e-9, Math.sqrt(sq / (a1 - a0)));
  const nr = mulberry32(seed ^ 0x9e3779b9);
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  for (let i = 0; i < x.length; i++) {
    const wv = nr() * 2 - 1;
    b0 = 0.99765 * b0 + wv * 0.099046;
    b1 = 0.963 * b1 + wv * 0.2965164;
    b2 = 0.57 * b2 + wv * 1.0526913;
    const pink = (b0 + b1 + b2 + wv * 0.1848) * 0.05;
    x[i] = Math.max(-0.98, Math.min(0.98, x[i] * sc + pink * Math.pow(10, -60 / 20) * 4));
  }
  return x;
}

function synthNoiseTrial(kind, rmsDb, seed) {
  const total = 4.0;
  const n = Math.round(total * SR);
  const x = new Float32Array(n);
  const rng = mulberry32(seed);
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const w = rng() * 2 - 1;
    b0 = 0.99765 * b0 + w * 0.099046;
    b1 = 0.963 * b1 + w * 0.2965164;
    b2 = 0.57 * b2 + w * 1.0526913;
    const p = b0 + b1 + b2 + w * 0.1848;
    x[i] = p;
    sq += p * p;
  }
  const pinkGain = Math.pow(10, rmsDb / 20) / Math.max(1e-9, Math.sqrt(sq / n));
  const humAmp = Math.pow(10, (rmsDb - 3) / 20) * Math.SQRT2;
  for (let i = 0; i < n; i++) {
    let v = x[i] * pinkGain;
    if (kind === 'pink_hum') {
      const t = i / SR;
      v += Math.sin(2 * Math.PI * 50 * t) * humAmp;
    }
    x[i] = v;
  }
  if (kind === 'pink_knocks') {
    for (const kt of [0.8, 1.9, 2.9]) {
      const k0 = Math.round(kt * SR);
      const kLen = Math.round(0.03 * SR);
      for (let j = 0; j < kLen && k0 + j < n; j++) {
        const env = Math.exp(-j / (0.004 * SR));
        x[k0 + j] += (rng() * 2 - 1) * env * 0.22;
      }
    }
  }
  for (let i = 0; i < n; i++) x[i] = Math.max(-0.98, Math.min(0.98, x[i]));
  return x;
}

async function captureHops(pcm, session, inputName, normMean, normStd) {
  const proc = new wasm.WasmStreamProcessor(SR, 'hybrid_asym_vqt', 0.25, null, null, 2.0, 1024, true, true);
  proc.set_live_stream_mode(true);
  proc.set_live_agc(true, -20, 22.0, 0, -54);
  const gate = new wasm.WasmLiveNoiseGate('normal', -44, 1.08, true, true);
  gate.update_config(-44, 1.08, 0.62, true, true);
  const ring = Array.from({ length: W }, () => new Float32Array(NB));
  const meta = [];
  let prevFlux = null;
  const win = new Float32Array(W * NB);
  const hops = [];
  for (let off = 0; off < pcm.length; off += CHUNK) {
    const frames = proc.push(pcm.subarray(off, Math.min(pcm.length, off + CHUNK)));
    for (const fr of frames) {
      const g = gate.process_frame(fr.rms_db, fr.raw_log_cqt);
      proc.set_live_gate_open_hint(g.gate_open);
      proc.set_live_agc_noise_floor(g.noise_floor_db);
      meta.push({ fr, g });
      const al = meta.length > LA ? meta.shift() : { fr, g };
      ring.shift();
      ring.push(Float32Array.from(fr.tuned_log_cqt));
      for (let w = 0; w < W; w++) {
        for (let b = 0; b < NB; b++) {
          win[w * NB + b] = (ring[w][b] - normMean[b]) / (normStd[b] > 1e-8 ? normStd[b] : 1);
        }
      }
      const o = await session.run({ [inputName]: new ort.Tensor('float32', win, [1, W, NB]) });
      const p = probs133(o.root_logits.data, o.quality_logits.data);
      const bp = Float32Array.from(logSoftmax(o.bass_logits.data, 0, 13), Math.exp);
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
      hops.push({
        ts: al.fr.timestamp_sec,
        gate: al.g.gate_open,
        rms: al.g.rms_db,
        harm: al.g.harmonicity_score,
        flux,
        p,
        bp,
        raw,
      });
    }
  }
  proc.free();
  gate.free();
  return hops;
}

function replayTrial(hops, alpha, eps, temp) {
  const ver = new wasm.WasmTwoStageVerifier('pro', false);
  ver.set_fusion_params(alpha, eps, temp);
  const events = [];
  let prevRej = 0;
  for (const h of hops) {
    const d = ver.step(h.p, h.bp, h.raw, h.gate, h.rms, h.harm, h.flux);
    if (d.newly_verified) {
      events.push({
        ts: h.ts,
        kind: 'verified',
        sym: d.latched_symbol,
        cand: d.eval_candidate,
        fused_post: d.eval_fused_post,
        verified_conf: d.verified_confidence,
        qpath: d.quality_path,
        llr: d.eval_llr_margin,
      });
    } else if (d.reject_seq > prevRej && d.reject_code !== 'too_short' && d.reject_code !== 'none') {
      events.push({
        ts: h.ts,
        kind: 'reject',
        code: d.reject_code,
        cand: d.eval_candidate,
        fused_post: d.eval_fused_post,
        reason: d.last_reject_reason,
      });
    }
    prevRej = d.reject_seq;
  }
  ver.free();
  return events;
}

function computeEce10(samples) {
  const bins = Array.from({ length: 10 }, (_, i) => ({
    bin: `[${(i * 0.1).toFixed(1)},${((i + 1) * 0.1).toFixed(1)}${i === 9 ? ']' : ')'}`,
    n: 0,
    confSum: 0,
    accSum: 0,
  }));
  for (const s of samples) {
    const p = Math.max(0, Math.min(1, s.conf));
    const idx = Math.min(9, Math.floor(p * 10));
    bins[idx].n += 1;
    bins[idx].confSum += p;
    bins[idx].accSum += s.correct ? 1 : 0;
  }
  const total = samples.length;
  let ece = 0;
  const formatted = bins.map((b) => {
    const avgConf = b.n > 0 ? b.confSum / b.n : 0;
    const avgAcc = b.n > 0 ? b.accSum / b.n : 0;
    if (total > 0 && b.n > 0) ece += (b.n / total) * Math.abs(avgAcc - avgConf);
    return {
      bin: b.bin,
      n: b.n,
      avg_conf: Number(avgConf.toFixed(4)),
      avg_acc: Number(avgAcc.toFixed(4)),
      gap: Number(Math.abs(avgAcc - avgConf).toFixed(4)),
    };
  });
  return {
    n: total,
    ece: Number(ece.toFixed(4)),
    accuracy: total > 0 ? Number((samples.filter((s) => s.correct).length / total).toFixed(4)) : 0,
    reliability_bins: formatted,
  };
}

function evaluateSplit(cachedTrials, alpha, eps, temp) {
  const allEval = [];
  const verifiedOnly = [];
  const firstStrum = { n: 0, correct: 0, reject: 0, wrong: 0 };
  const bySubset = {};

  for (const tr of cachedTrials) {
    const events = replayTrial(tr.hops, alpha, eps, temp);
    const subKey = tr.subset;
    if (!bySubset[subKey]) bySubset[subKey] = { n: 0, correct: 0, reject: 0, wrong: 0 };

    // First strum event in [0.8, 1.85)
    const firstEv = events.find((e) => e.ts >= 0.8 && e.ts < 1.85);
    firstStrum.n += 1;
    bySubset[subKey].n += 1;
    if (firstEv && firstEv.kind === 'verified') {
      if (firstEv.sym === tr.target) {
        firstStrum.correct += 1;
        bySubset[subKey].correct += 1;
      } else {
        firstStrum.wrong += 1;
        bySubset[subKey].wrong += 1;
      }
    } else {
      firstStrum.reject += 1;
      bySubset[subKey].reject += 1;
    }

    // All Stage-2 evaluated events in [0.8, 3.6) for calibration ECE
    for (const ev of events) {
      if (ev.ts < 0.8 || ev.ts > 3.6) continue;
      if (ev.kind === 'verified') {
        const correct = ev.sym === tr.target;
        const conf = Number.isFinite(ev.fused_post) ? ev.fused_post : ev.verified_conf;
        allEval.push({ conf, correct });
        verifiedOnly.push({ conf, correct });
      } else {
        const correct = ev.cand === tr.target;
        const conf = Number.isFinite(ev.fused_post) ? ev.fused_post : 0;
        allEval.push({ conf, correct });
      }
    }
  }

  for (const k of Object.keys(bySubset)) {
    const s = bySubset[k];
    s.exact_pct = Number(((s.correct / Math.max(1, s.n)) * 100).toFixed(2));
    s.wrong_pct = Number(((s.wrong / Math.max(1, s.n)) * 100).toFixed(2));
  }
  firstStrum.exact_pct = Number(((firstStrum.correct / Math.max(1, firstStrum.n)) * 100).toFixed(2));
  firstStrum.wrong_pct = Number(((firstStrum.wrong / Math.max(1, firstStrum.n)) * 100).toFixed(2));

  return {
    all_evaluated: computeEce10(allEval),
    verified_only: computeEce10(verifiedOnly),
    first_strum: firstStrum,
    by_subset: bySubset,
  };
}

async function main() {
  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fc06k_calib_'));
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

    const normMean = Float32Array.from(man.norm_stats.mean);
    const normStd = Float32Array.from(man.norm_stats.std);
    const session = await ort.InferenceSession.create(new Uint8Array(onnxBuf), {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    const inputName = session.inputNames[0];

    const items = [];
    let seed = 1000;
    for (const c of ['clean', 'steel_room']) {
      for (const [t, s] of REGIME_A) {
        items.push({ set: 'A', subset: `A_${c}`, cond: c, target: t, shape: s, bleed: null, seed: seed++ });
      }
    }
    for (const c of ['clean', 'steel_dry', 'steel_room']) {
      for (const [t, s] of REGIME_B) {
        items.push({ set: 'B', subset: `B_${c}`, cond: c, target: t, shape: s, bleed: null, seed: seed++ });
      }
    }
    for (const c of ['steel_dry', 'steel_room']) {
      for (const [t, s, bl] of BLEED_TRIADS) {
        items.push({ set: 'T', subset: 'T_bleed_none', cond: c, target: t, shape: s, bleed: null, seed: seed++ });
        for (const [bm, om] of bl) {
          for (const db of BLEED_DB) {
            const dbTag = `m${Math.abs(db)}`;
            items.push({
              set: 'T',
              subset: `T_bleed_${dbTag}`,
              cond: c,
              target: t,
              shape: s,
              bleed: { midi: bm, open: om, db },
              seed: seed++,
            });
          }
        }
      }
    }

    const t0 = Date.now();
    const cached = [];
    for (const it of items) {
      const pcm = synthTrial(it.shape, COND[it.cond], it.bleed, it.seed);
      const hops = await captureHops(pcm, session, inputName, normMean, normStd);
      cached.push({ ...it, hops });
    }

    // 12 Noise-only trials (4 pink, 4 pink+50Hz hum, 4 pink+knocks across -45..-30 dBFS)
    const noiseTrials = [];
    const noiseKinds = ['pink', 'pink_hum', 'pink_knocks'];
    const noiseLevels = [-45, -40, -35, -30];
    let nSeed = 90_000;
    for (const kind of noiseKinds) {
      for (const db of noiseLevels) {
        const pcm = synthNoiseTrial(kind, db, nSeed++);
        const hops = await captureHops(pcm, session, inputName, normMean, normStd);
        noiseTrials.push({ kind, rms_db: db, hops });
      }
    }
    console.error(
      `Captured ${cached.length} chord trials + ${noiseTrials.length} noise trials in ${((Date.now() - t0) / 1000).toFixed(1)}s`
    );

    const devTrials = cached.filter((t) => t.set !== 'T' && t.cond !== 'steel_room');
    const testTrials = cached.filter((t) => t.set === 'T' || t.cond === 'steel_room');

    const devBefore = evaluateSplit(devTrials, ALPHA, EPS, 1.0);
    const testBefore = evaluateSplit(testTrials, ALPHA, EPS, 1.0);

    const gridSummary = [];
    for (const T of TEMP_GRID) {
      const devR = evaluateSplit(devTrials, ALPHA, EPS, T);
      const testR = evaluateSplit(testTrials, ALPHA, EPS, T);
      gridSummary.push({
        temperature: T,
        dev_ece_all: devR.all_evaluated.ece,
        dev_ece_verified: devR.verified_only.ece,
        dev_first_strum_exact_pct: devR.first_strum.exact_pct,
        dev_first_strum_wrong: devR.first_strum.wrong,
        test_ece_all: testR.all_evaluated.ece,
        test_ece_verified: testR.verified_only.ece,
        test_first_strum_exact_pct: testR.first_strum.exact_pct,
        test_first_strum_wrong: testR.first_strum.wrong,
      });
    }

    let selectedT = 1.0;
    if (devBefore.all_evaluated.ece > 0.05) {
      const sorted = [...gridSummary].sort(
        (a, b) =>
          a.dev_ece_all - b.dev_ece_all ||
          b.dev_first_strum_exact_pct - a.dev_first_strum_exact_pct ||
          Math.abs(a.temperature - 1.0) - Math.abs(b.temperature - 1.0)
      );
      selectedT = sorted[0].temperature;
    }

    const devAfter = selectedT === 1.0 ? devBefore : evaluateSplit(devTrials, ALPHA, EPS, selectedT);
    const testAfter = selectedT === 1.0 ? testBefore : evaluateSplit(testTrials, ALPHA, EPS, selectedT);

    // Evaluate 12 noise-only trials at selectedT
    const noiseResults = noiseTrials.map((nt) => {
      const evs = replayTrial(nt.hops, ALPHA, EPS, selectedT);
      const verified = evs.filter((e) => e.kind === 'verified');
      const gateOpenFrames = nt.hops.filter((h) => h.gate).length;
      return {
        kind: nt.kind,
        rms_db: nt.rms_db,
        gate_open_frames: gateOpenFrames,
        total_frames: nt.hops.length,
        verified_count: verified.length,
        verified_symbols: verified.map((v) => v.sym),
        rejected_count: evs.filter((e) => e.kind === 'reject').length,
      };
    });
    const noiseVerifiedTotal = noiseResults.reduce((acc, r) => acc + r.verified_count, 0);

    const out = {
      schema_version: '1.2.0',
      rfc: 'RFC-0013',
      generated_at: new Date().toISOString(),
      model_pin: {
        track: 'B',
        commit_sha: trackB.hf_commit_sha,
        onnx_sha256: trackB.files['fretnet-int8.onnx'].sha256,
      },
      ece_target: 0.05,
      fusion_params_before: { alpha: ALPHA, eps: EPS, temperature: 1.0 },
      fusion_params_selected: { alpha: ALPHA, eps: EPS, temperature: selectedT },
      dev_trial_count: devTrials.length,
      test_trial_count: testTrials.length,
      dev_before: devBefore,
      dev_after: devAfter,
      test_before: testBefore,
      test_after: testAfter,
      temperature_grid: gridSummary,
      noise_only_guard: {
        total_trials: noiseResults.length,
        verified_trials: noiseResults.filter((r) => r.verified_count > 0).length,
        verified_events: noiseVerifiedTotal,
        passed: noiseVerifiedTotal === 0,
        trials: noiseResults,
      },
    };

    const dstPath = path.join(REPO, 'docs', 'paper', '06_web_benchmark', 'phase06k_fusion_calibration.json');
    fs.mkdirSync(path.dirname(dstPath), { recursive: true });
    fs.writeFileSync(dstPath, `${JSON.stringify(out, null, 2)}\n`, 'utf-8');

    console.log(
      JSON.stringify(
        {
          selected_temperature: selectedT,
          dev_ece_before: devBefore.all_evaluated.ece,
          dev_ece_after: devAfter.all_evaluated.ece,
          dev_ece_verified_after: devAfter.verified_only.ece,
          test_ece_before: testBefore.all_evaluated.ece,
          test_ece_after: testAfter.all_evaluated.ece,
          test_ece_verified_after: testAfter.verified_only.ece,
          dev_first_strum: devAfter.first_strum,
          test_first_strum: testAfter.first_strum,
          test_by_subset: testAfter.by_subset,
          noise_verified_events: noiseVerifiedTotal,
        },
        null,
        2
      )
    );

    if (devAfter.all_evaluated.ece > 0.05) {
      console.error(`ERROR: dev ECE ${devAfter.all_evaluated.ece} > 0.05`);
      process.exitCode = 1;
    }
    if (noiseVerifiedTotal > 0) {
      console.error(`ERROR: noise-only trials verified ${noiseVerifiedTotal} chords`);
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
