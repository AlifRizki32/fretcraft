import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const wasm = require(path.join(
  ROOT,
  "crates/fretcraft-wasm/pkg-node/fretcraft_wasm.js"
));

function synthGuitarSignal(
  sr,
  numSamples,
  midiNotes,
  detuneCents,
  inharmonicityB,
  noiseAmp,
  seed
) {
  let state = seed >>> 0;
  const factor = Math.pow(2.0, detuneCents / 1200.0);
  const out = new Float32Array(numSamples);
  const nNotes = Math.max(midiNotes.length, 1);
  for (let i = 0; i < numSamples; i++) {
    const t = i / sr;
    const env = (1.0 - Math.exp(-t * 12.0)) * Math.exp(-0.35 * t);
    let acc = 0.0;
    for (let ni = 0; ni < midiNotes.length; ni++) {
      const midi = midiNotes[ni];
      const f0 = 440.0 * Math.pow(2.0, (midi - 69.0) / 12.0) * factor;
      for (let h = 1; h <= 4; h++) {
        const fh = h * f0 * Math.sqrt(1.0 + inharmonicityB * h * h);
        if (fh < 0.45 * sr) {
          const phase = 0.23 * ni + 0.11 * h;
          acc += Math.sin(2.0 * Math.PI * fh * t + phase) / h;
        }
      }
    }
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const u = (state >>> 8) / 16777216.0;
    const noise = (2.0 * u - 1.0) * noiseAmp;
    out[i] = (env * acc) / (nNotes * 2.083) + noise;
  }
  return out;
}

function loadJson(relPath) {
  return JSON.parse(fs.readFileSync(path.join(ROOT, relPath), "utf8"));
}

function assert(cond, msg) {
  if (!cond) {
    throw new Error(msg);
  }
}

const batch = loadJson("shared/golden_vectors/gv_batch.json");
assert(batch.length === 200, `expected 200 batch, got ${batch.length}`);
let batchMaxDiff = 0.0;
for (const v of batch) {
  const sig = synthGuitarSignal(
    v.input_sr,
    v.num_samples,
    v.midi_notes,
    v.detune_cents,
    v.inharmonicity_b,
    v.noise_amp,
    v.seed
  );
  const proc = new wasm.WasmStreamProcessor(
    v.input_sr,
    v.window,
    undefined,
    undefined,
    undefined,
    undefined,
    1024,
    v.enable_tuning
  );
  const frames = proc.push(sig);
  const tail = proc.flush();
  const all = [...frames, ...tail];
  proc.free();
  assert(all.length === v.num_frames, `batch id=${v.id} frame count mismatch`);
  const last = all[all.length - 1];
  batchMaxDiff = Math.max(batchMaxDiff, Math.abs(last.tuning_cents - v.tuning_cents));
  for (let k = 0; k < 144; k++) {
    batchMaxDiff = Math.max(
      batchMaxDiff,
      Math.abs(last.raw_log_cqt[k] - v.last_raw_log_cqt[k]),
      Math.abs(last.tuned_log_cqt[k] - v.last_tuned_log_cqt[k])
    );
  }
}
assert(batchMaxDiff < 1e-4, `WASM batch max_abs_diff=${batchMaxDiff} >= 1e-4`);

const stream = loadJson("shared/golden_vectors/gv_stream.json");
assert(stream.length === 50, `expected 50 stream, got ${stream.length}`);
let streamMaxDiff = 0.0;
for (const v of stream) {
  const sig = synthGuitarSignal(
    v.input_sr,
    v.num_samples,
    v.midi_notes,
    v.detune_cents,
    v.inharmonicity_b,
    v.noise_amp,
    v.seed
  );
  const proc = new wasm.WasmStreamProcessor(
    v.input_sr,
    v.window,
    undefined,
    undefined,
    undefined,
    undefined,
    1024,
    true
  );
  const all = [];
  let pos = 0;
  for (const c of v.chunks) {
    all.push(...proc.push(sig.subarray(pos, pos + c)));
    pos += c;
  }
  all.push(...proc.flush());
  proc.free();
  assert(all.length === v.num_frames, `stream id=${v.id} frame count mismatch`);
  const last = all[all.length - 1];
  streamMaxDiff = Math.max(streamMaxDiff, Math.abs(last.tuning_cents - v.tuning_cents));
  for (let k = 0; k < 144; k++) {
    streamMaxDiff = Math.max(
      streamMaxDiff,
      Math.abs(last.raw_log_cqt[k] - v.last_raw_log_cqt[k]),
      Math.abs(last.tuned_log_cqt[k] - v.last_tuned_log_cqt[k])
    );
  }
}
assert(streamMaxDiff < 1e-4, `WASM stream max_abs_diff=${streamMaxDiff} >= 1e-4`);

const resample = loadJson("shared/golden_vectors/gv_resample.json");
assert(resample.length === 20, `expected 20 resample, got ${resample.length}`);
let resampleMaxDiff = 0.0;
for (const v of resample) {
  const sig = synthGuitarSignal(
    v.input_sr,
    v.num_samples,
    v.midi_notes,
    v.detune_cents,
    v.inharmonicity_b,
    v.noise_amp,
    v.seed
  );
  const batchOut = wasm.resample_batch(v.input_sr, sig);
  assert(batchOut.length === v.expected_len, `resample batch id=${v.id} len mismatch`);

  const r = new wasm.WasmAudioResampler(v.input_sr, undefined);
  const chunksOut = [];
  let pos = 0;
  for (const c of v.chunks) {
    const part = r.push(sig.subarray(pos, pos + c));
    for (let i = 0; i < part.length; i++) chunksOut.push(part[i]);
    pos += c;
  }
  const tail = r.flush();
  for (let i = 0; i < tail.length; i++) chunksOut.push(tail[i]);
  r.free();
  assert(chunksOut.length === v.expected_len, `resample stream id=${v.id} len mismatch`);

  for (let idx = 0; idx < v.probe_indices.length; idx++) {
    const pi = v.probe_indices[idx];
    const exp = v.expected_probe_values[idx];
    resampleMaxDiff = Math.max(
      resampleMaxDiff,
      Math.abs(batchOut[pi] - exp),
      Math.abs(chunksOut[pi] - exp)
    );
  }
}
assert(resampleMaxDiff < 1e-4, `WASM resample max_abs_diff=${resampleMaxDiff} >= 1e-4`);

const dec = loadJson("shared/golden_vectors/gv_decoder.json");
assert(
  dec.live_cases.length + dec.hsmm_cases.length + dec.voicing_cases.length === 30,
  "expected 30 decoder vectors"
);

for (const lc of dec.live_cases) {
  const d = new wasm.WasmLiveDecoder(lc.lag, undefined, undefined);
  const tent = [];
  const commS = [];
  const commB = [];
  for (let t = 0; t < lc.chord_lps.length; t++) {
    const res = d.step(
      new Float32Array(lc.chord_lps[t]),
      new Float32Array(lc.bass_lps[t]),
      lc.boundary_probs[t]
    );
    tent.push(res.tentative_state);
    if (res.committed) {
      commS.push(res.committed.state);
      commB.push(res.committed.bass ?? null);
    }
  }
  for (const c of d.flush()) {
    commS.push(c.state);
    commB.push(c.bass ?? null);
  }
  d.free();
  assert(
    JSON.stringify(tent) === JSON.stringify(lc.tentative_states),
    `WASM live tentative mismatch id=${lc.id}`
  );
  assert(
    JSON.stringify(commS) === JSON.stringify(lc.committed_states),
    `WASM live committed state mismatch id=${lc.id}`
  );
  assert(
    JSON.stringify(commB) === JSON.stringify(lc.committed_basses),
    `WASM live committed bass mismatch id=${lc.id}`
  );
}

const hsmm = wasm.WasmFactoredHsmm.default_guitar();
for (const hc of dec.hsmm_cases) {
  const tLen = hc.chord_lps.length;
  const chordFlat = new Float32Array(tLen * 133);
  const bassFlat = new Float32Array(tLen * 13);
  for (let t = 0; t < tLen; t++) {
    chordFlat.set(hc.chord_lps[t], t * 133);
    bassFlat.set(hc.bass_lps[t], t * 13);
  }
  const res = hsmm.decode(chordFlat, tLen, bassFlat);
  assert(
    JSON.stringify(res.frame_states) === JSON.stringify(hc.frame_states),
    `WASM hsmm frame_states mismatch id=${hc.id}`
  );
  assert(res.segments.length === hc.segments.length, `WASM hsmm segments len id=${hc.id}`);
  for (let i = 0; i < res.segments.length; i++) {
    const a = res.segments[i];
    const b = hc.segments[i];
    assert(
      a.state === b.state &&
        a.start_frame === b.start_frame &&
        a.duration === b.duration &&
        (a.bass ?? null) === (b.bass ?? null),
      `WASM hsmm seg mismatch id=${hc.id}`
    );
  }
}
hsmm.free();

const vSolver = new wasm.WasmVoicingSolver(undefined);
for (const vc of dec.voicing_cases) {
  const chordsJs = vc.chords.map(([state, bass]) => ({ state, bass }));
  const autoRes = vSolver.optimize_auto_capo(chordsJs, vc.tuning, vc.profile);
  assert(autoRes.best_capo === vc.best_capo, `WASM auto_capo mismatch id=${vc.id}`);
  for (let i = 0; i < vc.best_voicings.length; i++) {
    const g = autoRes.best_voicings[i];
    const e = vc.best_voicings[i];
    assert(
      JSON.stringify(Array.from(g.frets)) === JSON.stringify(e.frets) &&
        JSON.stringify(Array.from(g.fingers)) === JSON.stringify(e.fingers) &&
        g.barre === e.barre,
      `WASM voicing mismatch id=${vc.id}`
    );
  }
  const tracker = new wasm.WasmLiveVoicingTracker(vc.tuning, 0, vc.profile, undefined);
  for (let i = 0; i < chordsJs.length; i++) {
    const g = tracker.step(chordsJs[i].state, chordsJs[i].bass ?? undefined);
    const e = vc.live_voicings_capo0[i];
    assert(
      JSON.stringify(Array.from(g.frets)) === JSON.stringify(e.frets) &&
        JSON.stringify(Array.from(g.fingers)) === JSON.stringify(e.fingers) &&
        g.barre === e.barre,
      `WASM live voicing mismatch id=${vc.id}`
    );
  }
  tracker.free();
}
vSolver.free();

console.log(
  JSON.stringify({
    wasm_parity_ok: true,
    counts: { batch: 200, stream: 50, resample: 20, decoder: 30, total: 300 },
    batch_max_abs_diff: batchMaxDiff,
    stream_max_abs_diff: streamMaxDiff,
    resample_max_abs_diff: resampleMaxDiff,
    decoder_exact_match: "30/30",
  })
);
