/**
 * Deterministic Karplus-Strong 6-string polyphonic guitar chord progression WAV generator.
 *
 * Writes strictly to an OS temporary directory (`os.tmpdir()`) so ZERO `.wav` files ever enter
 * the FretCraft repository (Zero-Local-Dataset & Zero-Binary-Commit policy).
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export interface ChordSegmentSpec {
  name: string;
  midiNotes: number[];
  onsetSec: number;
  endSec: number;
}

export const SYNTH_PROGRESSION_SPECS: ChordSegmentSpec[] = [
  { name: 'C', midiNotes: [48, 52, 55, 60, 64], onsetSec: 0.35, endSec: 2.0 },
  { name: 'G', midiNotes: [43, 47, 50, 55, 59, 67], onsetSec: 2.35, endSec: 4.0 },
  { name: 'Am', midiNotes: [45, 52, 57, 60, 64], onsetSec: 4.35, endSec: 6.0 },
  { name: 'F', midiNotes: [41, 48, 53, 57, 60, 65], onsetSec: 6.35, endSec: 8.0 },
  { name: 'C', midiNotes: [48, 52, 55, 60, 64], onsetSec: 8.35, endSec: 9.7 },
];

export const SYNTH_WAV_SAMPLE_RATE = 48_000;
export const SYNTH_WAV_DURATION_SEC = 10.0;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function midiToHz(midi: number): number {
  return 440.0 * Math.pow(2, (midi - 69) / 12);
}

/** Synthesizes one realistic plucked guitar string via damped Karplus-Strong waveguide. */
function renderPluckedString(
  out: Float32Array,
  sampleRate: number,
  freqHz: number,
  startSample: number,
  durSamples: number,
  gain: number,
  rng: () => number
): void {
  const period = Math.max(8, Math.round(sampleRate / freqHz));
  const ring = new Float32Array(period);

  // Warm guitar pick excitation: band-shaped noise + subtle fundamental boost
  let lp = 0;
  for (let i = 0; i < period; i++) {
    const white = rng() * 2 - 1;
    lp = 0.65 * lp + 0.35 * white;
    const fund = 0.35 * Math.sin((2 * Math.PI * i) / period);
    ring[i] = (lp + fund) * gain;
  }

  const decay = 0.9978;
  const maxEnd = Math.min(out.length, startSample + durSamples);
  const fadeOutSamples = Math.min(Math.round(0.045 * sampleRate), durSamples);

  let idx = 0;
  for (let n = startSample; n < maxEnd; n++) {
    const cur = ring[idx];
    const next = ring[(idx + 1) % period];
    const filtered = decay * (0.5 * (cur + next));
    ring[idx] = filtered;
    idx = (idx + 1) % period;

    let env = 1.0;
    const rem = maxEnd - n;
    if (rem < fadeOutSamples) {
      env = rem / fadeOutSamples;
    }
    if (n >= 0) {
      out[n] += cur * env;
    }
  }
}

function encodePcm16MonoWav(samples: Float32Array, sampleRate: number): Buffer {
  const numSamples = samples.length;
  const dataBytes = numSamples * 2;
  const buf = Buffer.alloc(44 + dataBytes);

  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16); // PCM chunk size
  buf.writeUInt16LE(1, 20); // Linear PCM
  buf.writeUInt16LE(1, 22); // Mono
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28); // Byte rate
  buf.writeUInt16LE(2, 32); // Block align
  buf.writeUInt16LE(16, 34); // Bits per sample
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);

  let peak = 0;
  for (let i = 0; i < numSamples; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  const scale = peak > 1e-6 ? 0.85 / peak : 1.0;

  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i] * scale));
    buf.writeInt16LE(Math.round(clamped * 32767), 44 + i * 2);
  }
  return buf;
}

export interface TempSynthWavHandle {
  tempDir: string;
  wavPath: string;
  cleanup: () => void;
}

/** Creates a deterministic 10s 48 kHz mono guitar chord progression WAV in `os.tmpdir()`. */
export function createTempSynthGuitarWav(): TempSynthWavHandle {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fretcraft-e2e-wav-'));
  const wavPath = path.join(tempDir, 'synth_guitar_cgamf_48k.wav');

  const totalSamples = Math.round(SYNTH_WAV_DURATION_SEC * SYNTH_WAV_SAMPLE_RATE);
  const pcm = new Float32Array(totalSamples);
  const rng = mulberry32(42069);

  for (const seg of SYNTH_PROGRESSION_SPECS) {
    const onsetSamp = Math.round(seg.onsetSec * SYNTH_WAV_SAMPLE_RATE);
    const endSamp = Math.round(seg.endSec * SYNTH_WAV_SAMPLE_RATE);
    const segDur = Math.max(1024, endSamp - onsetSamp);
    const perStringGain = 0.7 / Math.sqrt(seg.midiNotes.length);

    // Primary crisp down-strum (3.5 ms spread per string)
    seg.midiNotes.forEach((midi, sIdx) => {
      const strumOffset = Math.round(sIdx * 0.0035 * SYNTH_WAV_SAMPLE_RATE);
      renderPluckedString(
        pcm,
        SYNTH_WAV_SAMPLE_RATE,
        midiToHz(midi),
        onsetSamp + strumOffset,
        Math.max(1024, segDur - strumOffset),
        perStringGain,
        rng
      );
    });

    // Gentle sustain re-strum midway so chord stays rich without dropping out
    const midSamp = onsetSamp + Math.round(0.85 * SYNTH_WAV_SAMPLE_RATE);
    if (midSamp < endSamp - Math.round(0.2 * SYNTH_WAV_SAMPLE_RATE)) {
      seg.midiNotes.forEach((midi, sIdx) => {
        const strumOffset = Math.round(sIdx * 0.003 * SYNTH_WAV_SAMPLE_RATE);
        renderPluckedString(
          pcm,
          SYNTH_WAV_SAMPLE_RATE,
          midiToHz(midi),
          midSamp + strumOffset,
          Math.max(1024, endSamp - (midSamp + strumOffset)),
          perStringGain * 0.65,
          rng
        );
      });
    }
  }

  const wavBuffer = encodePcm16MonoWav(pcm, SYNTH_WAV_SAMPLE_RATE);
  fs.writeFileSync(wavPath, wavBuffer);

  return {
    tempDir,
    wavPath,
    cleanup() {
      fs.rmSync(tempDir, { recursive: true, force: true });
    },
  };
}

/**
 * Generates a 14.0 s 48 kHz mono WAV containing:
 * - [0.00 s .. 3.20 s]: Noise Segment 1 — 50 Hz electrical mains hum (-35 dBFS) + Paul Kellet
 *   pink noise (-32 dBFS) + 2 non-harmonic percussive knocks (t=1.0 s, 2.2 s)
 * - [3.20 s .. 11.20 s]: Active Guitar Chords (C -> G -> Am -> F, -18 dBFS over light -46 dBFS floor)
 * - [11.20 s .. 14.00 s]: Noise Segment 2 — 50 Hz hum (-35 dBFS) + pink noise (-32 dBFS)
 *
 * Strictly written to `os.tmpdir()` and cleaned up after Playwright finishes.
 */
export function createTempNoisyRoomGuitarWav(): TempSynthWavHandle {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fretcraft-e2e-noisy-'));
  const wavPath = path.join(tempDir, 'noisy_room_hum_pink_cgamf_48k.wav');
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(14.0 * sr);
  const noisePcm = new Float32Array(totalSamples);
  const rng = mulberry32(99117);

  // Build continuous 50 Hz hum (-35 dBFS) + Paul Kellet pink noise (-32 dBFS)
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  const pinkRaw = new Float32Array(totalSamples);
  let pinkSq = 0;
  for (let i = 0; i < totalSamples; i++) {
    const w = rng() * 2 - 1;
    b0 = 0.99765 * b0 + w * 0.099046;
    b1 = 0.963 * b1 + w * 0.2965164;
    b2 = 0.57 * b2 + w * 1.0526913;
    const p = b0 + b1 + b2 + w * 0.1848;
    pinkRaw[i] = p;
    pinkSq += p * p;
  }
  const pinkRms = Math.sqrt(pinkSq / totalSamples);
  const pinkGainNoise = Math.pow(10, -32 / 20) / Math.max(pinkRms, 1e-6);
  const pinkGainQuiet = Math.pow(10, -46 / 20) / Math.max(pinkRms, 1e-6);
  const humAmpNoise = Math.pow(10, -35 / 20) * Math.SQRT2;
  const humAmpQuiet = Math.pow(10, -48 / 20) * Math.SQRT2;

  for (let i = 0; i < totalSamples; i++) {
    const t = i / sr;
    const inChordZone = t >= 3.2 && t < 11.2;
    const hum = Math.sin(2 * Math.PI * 50 * t) * (inChordZone ? humAmpQuiet : humAmpNoise);
    const pink = pinkRaw[i] * (inChordZone ? pinkGainQuiet : pinkGainNoise);
    noisePcm[i] = hum + pink;
  }

  // Inject 2 non-harmonic percussive knocks inside Noise Segment 1 (t=1.0s & t=2.2s)
  for (const knockSec of [1.0, 2.2]) {
    const kStart = Math.round(knockSec * sr);
    const kLen = Math.round(0.03 * sr);
    for (let j = 0; j < kLen && kStart + j < totalSamples; j++) {
      const env = Math.exp(-j / (0.004 * sr));
      noisePcm[kStart + j] += (rng() * 2 - 1) * env * 0.22;
    }
  }

  // Synthesize crisp polyphonic C -> G -> Am -> F chords inside [3.20 s .. 11.20 s]
  const chordPcm = new Float32Array(totalSamples);
  const chords: Array<{ midiNotes: number[]; startSec: number; endSec: number }> = [
    { midiNotes: [48, 52, 55, 60, 64], startSec: 3.2, endSec: 5.2 },
    { midiNotes: [43, 47, 50, 55, 59, 67], startSec: 5.2, endSec: 7.2 },
    { midiNotes: [45, 52, 57, 60, 64], startSec: 7.2, endSec: 9.2 },
    { midiNotes: [41, 48, 53, 57, 60, 65], startSec: 9.2, endSec: 11.2 },
  ];
  for (const c of chords) {
    const s0 = Math.round(c.startSec * sr);
    const s1 = Math.round(c.endSec * sr);
    const dur = s1 - s0;
    const perStrGain = 0.7 / Math.sqrt(c.midiNotes.length);
    c.midiNotes.forEach((midi, sIdx) => {
      const strumOff = Math.round(sIdx * 0.0035 * sr);
      renderPluckedString(
        chordPcm,
        sr,
        midiToHz(midi),
        s0 + strumOff,
        Math.max(1024, dur - strumOff),
        perStrGain,
        rng
      );
    });
    const reStrum = s0 + Math.round(0.95 * sr);
    c.midiNotes.forEach((midi, sIdx) => {
      const strumOff = Math.round(sIdx * 0.003 * sr);
      renderPluckedString(
        chordPcm,
        sr,
        midiToHz(midi),
        reStrum + strumOff,
        Math.max(1024, s1 - (reStrum + strumOff)),
        perStrGain * 0.65,
        rng
      );
    });
  }

  // Scale active chord region cleanly to -18 dBFS
  const cStartIdx = Math.round(3.2 * sr);
  const cEndIdx = Math.round(11.2 * sr);
  let chordSq = 0;
  for (let i = cStartIdx; i < cEndIdx; i++) {
    chordSq += chordPcm[i] * chordPcm[i];
  }
  const chordRms = Math.sqrt(chordSq / Math.max(1, cEndIdx - cStartIdx));
  const chordGain = Math.pow(10, -18 / 20) / Math.max(chordRms, 1e-6);

  const mixed = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    mixed[i] = Math.max(-0.98, Math.min(0.98, noisePcm[i] + chordPcm[i] * chordGain));
  }

  // Write un-normalized PCM16 WAV directly so target dBFS levels (-35 hum, -32 pink, -18 chord) are preserved!
  const dataBytes = totalSamples * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < totalSamples; i++) {
    buf.writeInt16LE(Math.round(mixed[i] * 32767), 44 + i * 2);
  }
  fs.writeFileSync(wavPath, buf);

  return {
    tempDir,
    wavPath,
    cleanup() {
      fs.rmSync(tempDir, { recursive: true, force: true });
    },
  };
}

/**
 * Generates a deterministic 13.0 s 48 kHz mono WAV simulating real guitar playing artifacts:
 * - Light ambient room floor (-48 dBFS pink noise + -45 dBFS 50 Hz hum)
 * - 35 ms arpeggiated down-strum sweep (7 ms per string) across C -> G -> Am -> F (-18 dBFS)
 * - 80 ms open-string finger-lift release brushes (-23 dBFS) between each chord change
 * - Clean silence tail [10.32s..13.00s] for verifying prompt return to `N`
 *
 * Strictly written to `os.tmpdir()` and cleaned up immediately after Playwright completes.
 */
export function createTempStrumFingerLiftWav(): TempSynthWavHandle {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fretcraft-e2e-strum-'));
  const wavPath = path.join(tempDir, 'strum_fingerlift_cgamf_48k.wav');
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(13.0 * sr);
  const ambientPcm = new Float32Array(totalSamples);
  const guitarPcm = new Float32Array(totalSamples);
  const rng = mulberry32(73109);

  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  const pinkRaw = new Float32Array(totalSamples);
  let pinkSq = 0;
  for (let i = 0; i < totalSamples; i++) {
    const w = rng() * 2 - 1;
    b0 = 0.99765 * b0 + w * 0.099046;
    b1 = 0.963 * b1 + w * 0.2965164;
    b2 = 0.57 * b2 + w * 1.0526913;
    const p = b0 + b1 + b2 + w * 0.1848;
    pinkRaw[i] = p;
    pinkSq += p * p;
  }
  const pinkGain = Math.pow(10, -48 / 20) / Math.max(Math.sqrt(pinkSq / totalSamples), 1e-6);
  const humAmp = Math.pow(10, -45 / 20) * Math.SQRT2;
  for (let i = 0; i < totalSamples; i++) {
    const t = i / sr;
    ambientPcm[i] = pinkRaw[i] * pinkGain + Math.sin(2 * Math.PI * 50 * t) * humAmp;
  }

  const chords: Array<{ midiNotes: number[]; startSec: number; endSec: number }> = [
    { midiNotes: [48, 52, 55, 60, 64], startSec: 0.8, endSec: 3.12 }, // C
    { midiNotes: [43, 47, 50, 55, 59, 67], startSec: 3.2, endSec: 5.52 }, // G
    { midiNotes: [45, 52, 57, 60, 64], startSec: 5.6, endSec: 7.92 }, // Am
    { midiNotes: [41, 48, 53, 57, 60, 65], startSec: 8.0, endSec: 10.32 }, // F
  ];

  for (const c of chords) {
    const s0 = Math.round(c.startSec * sr);
    const s1 = Math.round(c.endSec * sr);
    const dur = s1 - s0;
    const perStrGain = 0.7 / Math.sqrt(c.midiNotes.length);

    // 35 ms arpeggiated sweep across strings (~7 ms stagger per string)
    c.midiNotes.forEach((midi, sIdx) => {
      const strumOff = Math.round(sIdx * 0.007 * sr);
      renderPluckedString(
        guitarPcm,
        sr,
        midiToHz(midi),
        s0 + strumOff,
        Math.max(1024, dur - strumOff),
        perStrGain,
        rng
      );
    });

    // Mid-chord sustain re-strum
    const reStrum = s0 + Math.round(1.15 * sr);
    if (reStrum < s1 - Math.round(0.2 * sr)) {
      c.midiNotes.forEach((midi, sIdx) => {
        const strumOff = Math.round(sIdx * 0.006 * sr);
        renderPluckedString(
          guitarPcm,
          sr,
          midiToHz(midi),
          reStrum + strumOff,
          Math.max(1024, s1 - (reStrum + strumOff)),
          perStrGain * 0.7,
          rng
        );
      });
    }
  }

  // Inject 80 ms open-string finger-lift release brushes between chords
  const lifts: Array<{ midiNotes: number[]; startSec: number }> = [
    { midiNotes: [50, 55, 59, 64], startSec: 3.12 }, // open D-G-B-E release
    { midiNotes: [45, 55, 59, 64], startSec: 5.52 }, // open A-G-B-E release
    { midiNotes: [50, 57, 60, 64], startSec: 7.92 }, // finger-lift A-C-D-E brush
  ];
  for (const lift of lifts) {
    const l0 = Math.round(lift.startSec * sr);
    const lDur = Math.round(0.08 * sr);
    const perStrGain = 0.42 / Math.sqrt(lift.midiNotes.length);
    lift.midiNotes.forEach((midi, sIdx) => {
      const off = Math.round(sIdx * 0.005 * sr);
      renderPluckedString(
        guitarPcm,
        sr,
        midiToHz(midi),
        l0 + off,
        Math.max(512, lDur - off),
        perStrGain,
        rng
      );
    });
  }

  // Scale active chord region cleanly to -18 dBFS
  const cStart = Math.round(0.8 * sr);
  const cEnd = Math.round(10.32 * sr);
  let sumSq = 0;
  for (let i = cStart; i < cEnd; i++) {
    sumSq += guitarPcm[i] * guitarPcm[i];
  }
  const guitarGain =
    Math.pow(10, -18 / 20) / Math.max(Math.sqrt(sumSq / Math.max(1, cEnd - cStart)), 1e-6);

  const mixed = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    mixed[i] = Math.max(-0.98, Math.min(0.98, ambientPcm[i] + guitarPcm[i] * guitarGain));
  }

  const dataBytes = totalSamples * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < totalSamples; i++) {
    buf.writeInt16LE(Math.round(mixed[i] * 32767), 44 + i * 2);
  }
  fs.writeFileSync(wavPath, buf);

  return {
    tempDir,
    wavPath,
    cleanup() {
      fs.rmSync(tempDir, { recursive: true, force: true });
    },
  };
}

/**
 * Synthesizes a warm/nylon damped string (strong fundamental & octave, softer upper harmonics)
 * representing classical nylon or thumb-strummed acoustic guitar captured at distance.
 */
function renderWarmNylonString(
  out: Float32Array,
  sampleRate: number,
  freqHz: number,
  startSample: number,
  durSamples: number,
  gain: number,
  rng: () => number
): void {
  const period = Math.max(8, Math.round(sampleRate / freqHz));
  const ring = new Float32Array(period);

  let lp = 0;
  for (let i = 0; i < period; i++) {
    const white = rng() * 2 - 1;
    lp = 0.82 * lp + 0.18 * white;
    const phase = (2 * Math.PI * i) / period;
    const warmBody =
      0.52 * Math.sin(phase) + 0.24 * Math.sin(2 * phase) + 0.08 * Math.sin(3 * phase);
    ring[i] = (0.45 * lp + warmBody) * gain;
  }

  const decay = 0.9972;
  const maxEnd = Math.min(out.length, startSample + durSamples);
  const fadeOutSamples = Math.min(Math.round(0.05 * sampleRate), durSamples);

  let idx = 0;
  let postLp = 0;
  for (let n = startSample; n < maxEnd; n++) {
    const cur = ring[idx];
    const next = ring[(idx + 1) % period];
    ring[idx] = decay * (0.58 * cur + 0.42 * next);
    idx = (idx + 1) % period;

    postLp = 0.45 * postLp + 0.55 * cur;
    let env = 1.0;
    const rem = maxEnd - n;
    if (rem < fadeOutSamples) {
      env = rem / fadeOutSamples;
    }
    if (n >= 0) {
      out[n] += postLp * env;
    }
  }
}

/**
 * Applies a 2-pole Butterworth Low-Pass Filter (`fc = 4000 Hz` at `48 kHz`) in-place to simulate
 * consumer laptop electret microphone high-frequency roll-off.
 */
function applyButterworthLpf4kHz(samples: Float32Array, sampleRate: number): void {
  const fc = 4000.0;
  const omega = (2 * Math.PI * fc) / sampleRate;
  const cosW = Math.cos(omega);
  const sinW = Math.sin(omega);
  const alpha = sinW / Math.SQRT2;

  const a0 = 1 + alpha;
  const b0 = ((1 - cosW) * 0.5) / a0;
  const b1 = (1 - cosW) / a0;
  const b2 = ((1 - cosW) * 0.5) / a0;
  const a1 = (-2 * cosW) / a0;
  const a2 = (1 - alpha) / a0;

  let z1 = 0;
  let z2 = 0;
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i];
    const y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    samples[i] = y;
  }
}

/**
 * Builds an in-memory 14.5 s 48 kHz mono PCM buffer for the Stage 06F (`RFC-0008`) Hard Real-World
 * Distant Laptop-Mic Guitar Recall Benchmark:
 * - [0.00 s .. 2.00 s]: Room noise floor (-49 dBFS pink fan noise + -47 dBFS 50 Hz hum)
 * - [2.00 s .. 10.35 s]: C -> G -> Am -> F @ 115 BPM (2.087 s/bar), warm nylon strings, 4 kHz LPF,
 *   scaled to quiet `-38.0 dBFS` RMS (the exact regime that previously suffered missed chords!)
 * - [10.35 s .. 12.45 s]: Soft fingerpicking segment (`C` arpeggio/soft pluck) at `-40.0 dBFS` RMS
 * - [12.45 s .. 14.50 s]: Room noise tail (-49 dBFS pink + -47 dBFS 50 Hz hum)
 */
export function buildQuietLaptopMicGuitarPcm48k(): Float32Array {
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(14.5 * sr);
  const ambient = new Float32Array(totalSamples);
  const strumPcm = new Float32Array(totalSamples);
  const softPcm = new Float32Array(totalSamples);
  const rng = mulberry32(20260608);

  // 1. Ambient room noise (-49 dBFS pink + -47 dBFS 50 Hz hum)
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  const pinkRaw = new Float32Array(totalSamples);
  let pinkSq = 0;
  for (let i = 0; i < totalSamples; i++) {
    const w = rng() * 2 - 1;
    b0 = 0.99765 * b0 + w * 0.099046;
    b1 = 0.963 * b1 + w * 0.2965164;
    b2 = 0.57 * b2 + w * 1.0526913;
    const p = b0 + b1 + b2 + w * 0.1848;
    pinkRaw[i] = p;
    pinkSq += p * p;
  }
  const pinkGain = Math.pow(10, -49 / 20) / Math.max(Math.sqrt(pinkSq / totalSamples), 1e-6);
  const humAmp = Math.pow(10, -47 / 20) * Math.SQRT2;
  for (let i = 0; i < totalSamples; i++) {
    const t = i / sr;
    ambient[i] = pinkRaw[i] * pinkGain + Math.sin(2 * Math.PI * 50 * t) * humAmp;
  }

  // 2. 115 BPM (beat = 0.52174 s, bar = 2.08696 s) C -> G -> Am -> F warm nylon guitar
  const barSec = (60 / 115) * 4;
  const beatSec = 60 / 115;
  const bars: Array<{ name: string; midiNotes: number[] }> = [
    { name: 'C', midiNotes: [48, 52, 55, 60, 64] },
    { name: 'G', midiNotes: [43, 47, 50, 55, 59, 67] },
    { name: 'Am', midiNotes: [45, 52, 57, 60, 64] },
    { name: 'F', midiNotes: [41, 48, 53, 57, 60, 65] },
  ];

  bars.forEach((bar, bIdx) => {
    const barStartSec = 2.0 + bIdx * barSec;
    const barEndSec = barStartSec + barSec - 0.04;
    const perStrGain = 0.72 / Math.sqrt(bar.midiNotes.length);

    for (const beatOff of [0, 2 * beatSec]) {
      const onsetSamp = Math.round((barStartSec + beatOff) * sr);
      const endSamp = Math.round(barEndSec * sr);
      bar.midiNotes.forEach((midi, sIdx) => {
        const stag = Math.round(sIdx * 0.005 * sr);
        renderWarmNylonString(
          strumPcm,
          sr,
          midiToHz(midi),
          onsetSamp + stag,
          Math.max(1024, endSamp - (onsetSamp + stag)),
          perStrGain * (beatOff === 0 ? 1.0 : 0.82),
          rng
        );
      });
    }
  });

  // 3. Soft fingerstyle / gentle pluck segment [10.35 s .. 12.45 s] on C major
  const softNotes = [48, 52, 55, 60, 64];
  const softStart = Math.round(10.35 * sr);
  const softEnd = Math.round(12.45 * sr);
  const softMid = Math.round(11.35 * sr);
  for (const trigSamp of [softStart, softMid]) {
    softNotes.forEach((midi, sIdx) => {
      const stag = Math.round(sIdx * 0.012 * sr);
      renderWarmNylonString(
        softPcm,
        sr,
        midiToHz(midi),
        trigSamp + stag,
        Math.max(1024, softEnd - (trigSamp + stag)),
        0.65 / Math.sqrt(softNotes.length),
        rng
      );
    });
  }

  // Apply 4 kHz consumer laptop mic LPF to both guitar segments
  applyButterworthLpf4kHz(strumPcm, sr);
  applyButterworthLpf4kHz(softPcm, sr);

  // Scale 115 BPM strum region to -42.0 dBFS RMS and soft pluck region to -44.5 dBFS RMS
  // (distant 70–90 cm unboosted laptop mic regime where raw log1p(|CQT|) falls near norm_stats floor)
  const s0 = Math.round(2.0 * sr);
  const s1 = Math.round((2.0 + 4 * barSec) * sr);
  let strumSq = 0;
  for (let i = s0; i < s1; i++) strumSq += strumPcm[i] * strumPcm[i];
  const strumScale =
    Math.pow(10, -42.0 / 20) / Math.max(Math.sqrt(strumSq / Math.max(1, s1 - s0)), 1e-8);

  let softSq = 0;
  for (let i = softStart; i < softEnd; i++) softSq += softPcm[i] * softPcm[i];
  const softScale =
    Math.pow(10, -44.5 / 20) /
    Math.max(Math.sqrt(softSq / Math.max(1, softEnd - softStart)), 1e-8);

  const mixed = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    const v = ambient[i] + strumPcm[i] * strumScale + softPcm[i] * softScale;
    mixed[i] = Math.max(-0.98, Math.min(0.98, v));
  }
  return mixed;
}

/** Writes the Stage 06F quiet `-38/-40 dBFS` 4 kHz-LPF nylon laptop-mic WAV strictly to `os.tmpdir()`. */
export function createTempQuietLaptopMicGuitarWav(): TempSynthWavHandle {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fretcraft-e2e-quiet06f-'));
  const wavPath = path.join(tempDir, 'quiet_laptop_mic_nylon_4khz_cgamf_48k.wav');
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const mixed = buildQuietLaptopMicGuitarPcm48k();
  const totalSamples = mixed.length;

  const dataBytes = totalSamples * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < totalSamples; i++) {
    buf.writeInt16LE(Math.round(mixed[i] * 32767), 44 + i * 2);
  }
  fs.writeFileSync(wavPath, buf);

  return {
    tempDir,
    wavPath,
    cleanup() {
      fs.rmSync(tempDir, { recursive: true, force: true });
    },
  };
}


/**
 * Applies two parallel acoustic guitar wooden-body resonances (~102 Hz Helmholtz + ~208 Hz
 * top-plate) and short early room reflections (12 ms, 23 ms, 37 ms) in-place.
 */
function applyAcousticBodyAndRoom(samples: Float32Array, sr: number): void {
  const applyPeak = (fc: number, q: number, gainDb: number) => {
    const aAmp = Math.pow(10, gainDb / 40);
    const omega = (2 * Math.PI * fc) / sr;
    const alpha = Math.sin(omega) / (2 * q);
    const cosW = Math.cos(omega);
    const a0 = 1 + alpha / aAmp;
    const b0 = (1 + alpha * aAmp) / a0;
    const b1 = (-2 * cosW) / a0;
    const b2 = (1 - alpha * aAmp) / a0;
    const a1 = (-2 * cosW) / a0;
    const a2 = (1 - alpha / aAmp) / a0;
    let z1 = 0;
    let z2 = 0;
    for (let i = 0; i < samples.length; i++) {
      const x = samples[i];
      const y = b0 * x + z1;
      z1 = b1 * x - a1 * y + z2;
      z2 = b2 * x - a2 * y;
      samples[i] = y;
    }
  };
  applyPeak(102.0, 3.2, 2.4);
  applyPeak(208.0, 4.0, 1.9);

  // Early room reflections (12 ms, 23 ms, 37 ms)
  const d1 = Math.round(0.012 * sr);
  const d2 = Math.round(0.023 * sr);
  const d3 = Math.round(0.037 * sr);
  const copy = new Float32Array(samples);
  for (let i = d3; i < samples.length; i++) {
    samples[i] =
      copy[i] * 0.78 + copy[i - d1] * 0.16 + copy[i - d2] * 0.1 + copy[i - d3] * 0.06;
  }
}

/**
 * Renders one realistic steel-string acoustic guitar pluck with natural 2nd/3rd harmonics
 * (including Major-3rd 3rd-harmonic overtone!) and gentle string brilliance.
 */
function renderAcousticSteelString(
  out: Float32Array,
  sr: number,
  freqHz: number,
  startSample: number,
  durSamples: number,
  gain: number,
  rng: () => number,
  decay = 0.9979,
  extraHarm3 = 0.0
): void {
  const exactDelay = sr / freqHz + 0.5;
  let period = Math.max(8, Math.floor(exactDelay));
  let frac = exactDelay - period;
  if (frac < 0.2 && period > 8) {
    // Shift into [0.2, 1.2) stable allpass tuning range
    const adjPeriod = period - 1;
    const adjFrac = frac + 1.0;
    const apCoeff = (1 - adjFrac) / (1 + adjFrac);
    const ring = new Float32Array(adjPeriod);
    let lp = 0;
    for (let i = 0; i < adjPeriod; i++) {
      const w = rng() * 2 - 1;
      lp = 0.62 * lp + 0.38 * w;
      const ph = (2 * Math.PI * i) / adjPeriod;
      const tonal =
        0.38 * Math.sin(ph) +
        0.16 * Math.sin(2 * ph) +
        (0.11 + extraHarm3) * Math.sin(3 * ph);
      ring[i] = (0.72 * lp + tonal) * gain;
    }

    const maxEnd = Math.min(out.length, startSample + durSamples);
    const fadeOutSamples = Math.min(Math.round(0.055 * sr), durSamples);
    let idx = 0;
    let apPrevIn = 0;
    let apPrevOut = 0;
    for (let n = startSample; n < maxEnd; n++) {
      const cur = ring[idx];
      const next = ring[(idx + 1) % adjPeriod];
      const avg = decay * (0.5 * (cur + next));
      const apOut = apCoeff * avg + apPrevIn - apCoeff * apPrevOut;
      apPrevIn = avg;
      apPrevOut = apOut;
      ring[idx] = apOut;
      idx = (idx + 1) % adjPeriod;
      let env = 1.0;
      const rem = maxEnd - n;
      if (rem < fadeOutSamples) env = rem / fadeOutSamples;
      if (n >= 0) out[n] += cur * env;
    }
    return;
  }

  const apCoeff = (1 - frac) / (1 + frac);
  const ring = new Float32Array(period);
  let lp = 0;
  for (let i = 0; i < period; i++) {
    const w = rng() * 2 - 1;
    lp = 0.62 * lp + 0.38 * w;
    const ph = (2 * Math.PI * i) / period;
    const tonal =
      0.38 * Math.sin(ph) +
      0.16 * Math.sin(2 * ph) +
      (0.11 + extraHarm3) * Math.sin(3 * ph);
    ring[i] = (0.72 * lp + tonal) * gain;
  }

  const maxEnd = Math.min(out.length, startSample + durSamples);
  const fadeOutSamples = Math.min(Math.round(0.055 * sr), durSamples);
  let idx = 0;
  let apPrevIn = 0;
  let apPrevOut = 0;
  for (let n = startSample; n < maxEnd; n++) {
    const cur = ring[idx];
    const next = ring[(idx + 1) % period];
    const avg = decay * (0.5 * (cur + next));
    const apOut = apCoeff * avg + apPrevIn - apCoeff * apPrevOut;
    apPrevIn = avg;
    apPrevOut = apOut;
    ring[idx] = apOut;
    idx = (idx + 1) % period;
    let env = 1.0;
    const rem = maxEnd - n;
    if (rem < fadeOutSamples) env = rem / fadeOutSamples;
    if (n >= 0) out[n] += cur * env;
  }
}

function makeRoomNoise(
  totalSamples: number,
  sr: number,
  pinkDbfs: number,
  humDbfs: number,
  rng: () => number
): Float32Array {
  const out = new Float32Array(totalSamples);
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  const pinkRaw = new Float32Array(totalSamples);
  let sq = 0;
  for (let i = 0; i < totalSamples; i++) {
    const w = rng() * 2 - 1;
    b0 = 0.99765 * b0 + w * 0.099046;
    b1 = 0.963 * b1 + w * 0.2965164;
    b2 = 0.57 * b2 + w * 1.0526913;
    const p = b0 + b1 + b2 + w * 0.1848;
    pinkRaw[i] = p;
    sq += p * p;
  }
  const pinkGain =
    Math.pow(10, pinkDbfs / 20) / Math.max(Math.sqrt(sq / Math.max(1, totalSamples)), 1e-8);
  const humAmp = Math.pow(10, humDbfs / 20) * Math.SQRT2;
  for (let i = 0; i < totalSamples; i++) {
    out[i] = pinkRaw[i] * pinkGain + Math.sin((2 * Math.PI * 50 * i) / sr) * humAmp;
  }
  return out;
}

function writeUnnormalizedWav(
  prefix: string,
  fileName: string,
  pcm: Float32Array,
  sr: number
): TempSynthWavHandle {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  const wavPath = path.join(tempDir, fileName);
  const totalSamples = pcm.length;
  const dataBytes = totalSamples * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < totalSamples; i++) {
    const c = Math.max(-0.98, Math.min(0.98, pcm[i]));
    buf.writeInt16LE(Math.round(c * 32767), 44 + i * 2);
  }
  fs.writeFileSync(wavPath, buf);
  return {
    tempDir,
    wavPath,
    cleanup() {
      fs.rmSync(tempDir, { recursive: true, force: true });
    },
  };
}

function scaleActiveRegionToDbfs(
  pcm: Float32Array,
  startSec: number,
  endSec: number,
  sr: number,
  targetDbfs: number
): void {
  const s0 = Math.max(0, Math.round(startSec * sr));
  const s1 = Math.min(pcm.length, Math.round(endSec * sr));
  let sq = 0;
  for (let i = s0; i < s1; i++) sq += pcm[i] * pcm[i];
  const rms = Math.sqrt(sq / Math.max(1, s1 - s0));
  const gain = Math.pow(10, targetDbfs / 20) / Math.max(rms, 1e-8);
  for (let i = 0; i < pcm.length; i++) pcm[i] *= gain;
}

export const SUITE_A1_TRIAD_SPECS: ChordSegmentSpec[] = [
  { name: 'C', midiNotes: [48, 52, 55, 60, 64], onsetSec: 1.0, endSec: 3.2 },
  { name: 'G', midiNotes: [43, 47, 50, 55, 59, 67], onsetSec: 3.2, endSec: 5.4 },
  { name: 'Am', midiNotes: [45, 52, 57, 60, 64], onsetSec: 5.4, endSec: 7.6 },
  { name: 'F', midiNotes: [41, 48, 53, 57, 60, 65], onsetSec: 7.6, endSec: 9.8 },
  { name: 'D', midiNotes: [50, 57, 62, 66], onsetSec: 9.8, endSec: 12.0 },
];

/** Suite A1 (`RFC-0009`): Realistic acoustic triads (C->G->Am->F->D) with body resonance & 3rd-harmonic overtones. */
export function createTempSuiteA1PureTriadsWav(): TempSynthWavHandle {
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(13.0 * sr);
  const ambient = makeRoomNoise(totalSamples, sr, -52, -50, mulberry32(20260701));
  const guitar = new Float32Array(totalSamples);
  const rng = mulberry32(20260702);

  for (const seg of SUITE_A1_TRIAD_SPECS) {
    const s0 = Math.round(seg.onsetSec * sr);
    const s1 = Math.round(seg.endSec * sr);
    const dur = s1 - s0;
    const perStrGain = 0.72 / Math.sqrt(seg.midiNotes.length);
    const sweepStep = 0.028 / Math.max(1, seg.midiNotes.length - 1);

    seg.midiNotes.forEach((midi, sIdx) => {
      const stag = Math.round(sIdx * sweepStep * sr);
      const isThird = sIdx === 1 || (seg.name === 'D' && midi === 66);
      renderAcousticSteelString(
        guitar,
        sr,
        midiToHz(midi),
        s0 + stag,
        Math.max(1024, dur - stag),
        perStrGain,
        rng,
        0.9978,
        isThird ? 0.14 : 0.0
      );
    });
    const reStrum = s0 + Math.round(1.05 * sr);
    seg.midiNotes.forEach((midi, sIdx) => {
      const stag = Math.round(sIdx * sweepStep * sr);
      renderAcousticSteelString(
        guitar,
        sr,
        midiToHz(midi),
        reStrum + stag,
        Math.max(1024, s1 - (reStrum + stag)),
        perStrGain * 0.72,
        rng
      );
    });
    for (const openMidi of [43, 50, 55]) {
      renderAcousticSteelString(
        guitar,
        sr,
        midiToHz(openMidi),
        s1 - 1200,
        Math.round(0.4 * sr),
        0.035,
        rng,
        0.996
      );
    }
  }
  applyAcousticBodyAndRoom(guitar, sr);
  scaleActiveRegionToDbfs(guitar, 1.0, 12.0, sr, -20.0);
  const mixed = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) mixed[i] = ambient[i] + guitar[i];
  return writeUnnormalizedWav('fretcraft-e2e-a1-', 'suite_a1_pure_triads_48k.wav', mixed, sr);
}

export const SUITE_A2_EXTENSION_SPECS: ChordSegmentSpec[] = [
  { name: 'G7', midiNotes: [43, 47, 50, 55, 59, 65], onsetSec: 1.0, endSec: 3.4 },
  { name: 'Cmaj7', midiNotes: [48, 52, 55, 59, 64], onsetSec: 3.4, endSec: 5.8 },
  { name: 'Am7', midiNotes: [45, 52, 55, 60, 64], onsetSec: 5.8, endSec: 8.2 },
  { name: 'E5', midiNotes: [40, 47, 52, 59, 64], onsetSec: 8.2, endSec: 10.6 },
  { name: 'D/F#', midiNotes: [42, 50, 57, 62, 66], onsetSec: 10.6, endSec: 13.0 },
];

export function buildSuiteA2IntentionalExtensionsPcm48k(): Float32Array {
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(14.0 * sr);
  const ambient = makeRoomNoise(totalSamples, sr, -52, -50, mulberry32(20260711));
  const guitar = new Float32Array(totalSamples);
  const rng = mulberry32(20260712);

  for (const seg of SUITE_A2_EXTENSION_SPECS) {
    const s0 = Math.round(seg.onsetSec * sr);
    const s1 = Math.round(seg.endSec * sr);
    const perStrGain = 0.72 / Math.sqrt(seg.midiNotes.length);
    const sweepStep = 0.022 / Math.max(1, seg.midiNotes.length - 1);

    for (const beatOff of [0, 1.15]) {
      const trig = s0 + Math.round(beatOff * sr);
      const beatMul = beatOff === 0 ? 1.0 : 0.78;
      seg.midiNotes.forEach((midi, sIdx) => {
        const stag = Math.round(sIdx * sweepStep * sr);
        const voiceBoost =
          (seg.name === 'D/F#' && midi === 42) ||
          (seg.name === 'Cmaj7' && midi === 59) ||
          (seg.name === 'G7' && midi === 65) ||
          (seg.name === 'Am7' && midi === 55)
            ? 1.18
            : 1.0;
        renderAcousticSteelString(
          guitar,
          sr,
          midiToHz(midi),
          trig + stag,
          Math.max(1024, s1 - (trig + stag)),
          perStrGain * beatMul * voiceBoost,
          rng
        );
      });
    }
  }
  applyAcousticBodyAndRoom(guitar, sr);
  scaleActiveRegionToDbfs(guitar, 1.0, 13.0, sr, -19.0);
  const mixed = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) mixed[i] = ambient[i] + guitar[i];
  return mixed;
}

/** Suite A2 (`RFC-0009`): Intentional extensions & verified slash (G7 -> Cmaj7 -> Am7 -> E5 -> D/F#). */
export function createTempSuiteA2IntentionalExtensionsWav(): TempSynthWavHandle {
  return writeUnnormalizedWav(
    'fretcraft-e2e-a2-',
    'suite_a2_extensions_48k.wav',
    buildSuiteA2IntentionalExtensionsPcm48k(),
    SYNTH_WAV_SAMPLE_RATE
  );
}

/**
 * Suite A3 (`RFC-0009`):
 * - [0.00s..3.50s]: Noise + finger squeaks + fret buzz + broadband pick scrapes
 * - [3.50s..6.20s]: Monophonic single-note guitar melody (verifies N_eff `soloLikely` after > 6 hops)
 * - [6.20s..9.00s]: Arpeggio let-ring `Am` (A2 -> E3 -> A3 -> C4 -> E4 ringing out together)
 */
export function createTempSuiteA3ArtifactsAndSoloWav(): TempSynthWavHandle {
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(9.5 * sr);
  const mix = makeRoomNoise(totalSamples, sr, -46, -45, mulberry32(20260721));
  const guitar = new Float32Array(totalSamples);
  const rng = mulberry32(20260722);

  for (const sqSec of [0.6, 1.4]) {
    const start = Math.round(sqSec * sr);
    const len = Math.round(0.12 * sr);
    let phase = 0;
    for (let j = 0; j < len; j++) {
      const f = 1900 + (1000 * j) / len;
      phase += (2 * Math.PI * f) / sr;
      const win = Math.sin((Math.PI * j) / len);
      mix[start + j] += Math.sin(phase) * win * 0.045;
    }
  }
  for (const bzSec of [1.9, 2.5]) {
    const start = Math.round(bzSec * sr);
    const len = Math.round(0.08 * sr);
    for (let j = 0; j < len; j++) {
      const env = Math.exp(-j / (0.015 * sr));
      mix[start + j] += Math.tanh((rng() * 2 - 1) * 2.5) * env * 0.04;
    }
  }
  for (const scSec of [2.9, 3.2]) {
    const start = Math.round(scSec * sr);
    const len = Math.round(0.14 * sr);
    let hp = 0;
    let prev = 0;
    for (let j = 0; j < len; j++) {
      const w = rng() * 2 - 1;
      hp = 0.88 * (hp + w - prev);
      prev = w;
      const env = Math.sin((Math.PI * j) / len);
      mix[start + j] += hp * env * 0.06;
    }
  }

  const melodyMidis = [52, 55, 57, 59, 62, 64, 62, 59, 57];
  melodyMidis.forEach((m, idx) => {
    const s0 = Math.round((3.5 + idx * 0.3) * sr);
    renderAcousticSteelString(guitar, sr, midiToHz(m), s0, Math.round(0.28 * sr), 0.52, rng, 0.9965);
  });

  const arpMidis = [45, 52, 57, 60, 64];
  const arpEnd = Math.round(9.0 * sr);
  arpMidis.forEach((m, idx) => {
    const s0 = Math.round((6.2 + idx * 0.11) * sr);
    renderAcousticSteelString(guitar, sr, midiToHz(m), s0, arpEnd - s0, 0.36, rng, 0.9983);
  });

  applyAcousticBodyAndRoom(guitar, sr);
  scaleActiveRegionToDbfs(guitar, 3.5, 9.0, sr, -19.0);
  for (let i = 0; i < totalSamples; i++) mix[i] += guitar[i];
  return writeUnnormalizedWav('fretcraft-e2e-a3-', 'suite_a3_artifacts_solo_arp_48k.wav', mix, sr);
}

export const SUITE_A4_SPECS: ChordSegmentSpec[] = [
  { name: 'D5', midiNotes: [38, 45, 50, 57, 62], onsetSec: 0.8, endSec: 3.0 },
  { name: 'Dsus4', midiNotes: [38, 45, 50, 55, 57, 62], onsetSec: 3.0, endSec: 5.2 },
  { name: 'F', midiNotes: [41, 48, 53, 57, 60, 65], onsetSec: 5.2, endSec: 7.4 },
  // Realistic 6.8 s silent guitar swap [7.4 s .. 14.2 s] before picking up -25c detuned A guitar
  { name: 'A', midiNotes: [45, 52, 57, 61, 64], onsetSec: 14.2, endSec: 18.4 },
];

/** Suite A4 (`RFC-0009`): Drop-D, DADGAD, Capo 5 (sounding F), 6.8s swap silence, & -25¢ detuned A major. */
export function createTempSuiteA4TuningsCapoDetuneWav(): TempSynthWavHandle {
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(19.0 * sr);
  const ambient = makeRoomNoise(totalSamples, sr, -52, -50, mulberry32(20260731));
  const guitar = new Float32Array(totalSamples);
  const rng = mulberry32(20260732);

  SUITE_A4_SPECS.forEach((seg, segIdx) => {
    const detuneFactor = segIdx === 3 ? Math.pow(2, -25 / 1200) : 1.0;
    const s0 = Math.round(seg.onsetSec * sr);
    const s1 = Math.round(seg.endSec * sr);
    const perStrGain = 0.72 / Math.sqrt(seg.midiNotes.length);
    const trigStep = segIdx === 3 ? 1.2 : 1.05;
    for (let off = 0; seg.onsetSec + off < seg.endSec - 0.35; off += trigStep) {
      const trig = s0 + Math.round(off * sr);
      seg.midiNotes.forEach((midi, sIdx) => {
        const stag = Math.round(sIdx * 0.004 * sr);
        renderAcousticSteelString(
          guitar,
          sr,
          midiToHz(midi) * detuneFactor,
          trig + stag,
          Math.max(1024, s1 - (trig + stag)),
          perStrGain * (off === 0 ? 1.0 : 0.8),
          rng
        );
      });
    }
  });
  applyAcousticBodyAndRoom(guitar, sr);
  scaleActiveRegionToDbfs(guitar, 0.8, 7.4, sr, -19.0);
  const mixed = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) mixed[i] = ambient[i] + guitar[i];
  return writeUnnormalizedWav('fretcraft-e2e-a4-', 'suite_a4_tunings_capo_detune_48k.wav', mixed, sr);
}

/**
 * Stage 06H (`RFC-0010`): Realistic beginner acoustic steel-string reproduction of user's 3 real tests:
 * - `[0.00 s .. 1.10 s]`: Quiet room (`-68 dBFS`) to verify `N` hides `Alternatif:` & shows `0%`.
 * - `[1.10 s .. 3.00 s]`: Open `C` + sympathetic open 6th string `E2` (`MIDI 40`, amp 0.28) + `2.0 s` silence.
 * - `[5.00 s .. 5.14 s]`: 140 ms messy `D5/A` transition immediately before `Am`.
 * - `[5.14 s .. 7.00 s]`: Open `Am` + sympathetic open 6th string `E2` (`MIDI 40`, amp 0.28) + `2.0 s` silence.
 * - `[9.00 s .. 9.14 s]`: 140 ms messy `D5/A` transition immediately before `Dm`.
 * - `[9.14 s .. 11.00 s]`: Open `Dm` + sympathetic open 5th string `A2` (`MIDI 45`, amp 0.30) + `2.8 s` silence.
 */
export function createTempBeginnerAcousticCAmDmWav(): TempSynthWavHandle {
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(13.8 * sr);
  const ambient = makeRoomNoise(totalSamples, sr, -68, -72, mulberry32(20260801));
  const guitar = new Float32Array(totalSamples);
  const rng = mulberry32(20260802);

  const renderSingleStrumWithSympathetic = (
    midis: number[],
    sympMidi: number,
    sympAmp: number,
    startSec: number,
    endSec: number,
    targetDbfs: number,
    decay = 0.9985
  ) => {
    const segBuf = new Float32Array(totalSamples);
    const s0 = Math.round(startSec * sr);
    const s1 = Math.round(endSec * sr);
    const perStrGain = 0.72 / Math.sqrt(midis.length);
    midis.forEach((m, idx) => {
      const stag = Math.round(idx * 0.004 * sr);
      renderAcousticSteelString(
        segBuf,
        sr,
        midiToHz(m),
        s0 + stag,
        Math.max(1024, s1 - (s0 + stag)),
        perStrGain,
        rng,
        decay
      );
    });
    if (sympAmp > 0) {
      renderAcousticSteelString(
        segBuf,
        sr,
        midiToHz(sympMidi),
        s0,
        Math.max(1024, s1 - s0),
        sympAmp,
        rng,
        decay
      );
    }
    applyAcousticBodyAndRoom(segBuf, sr);
    scaleActiveRegionToDbfs(segBuf, startSec, Math.max(startSec + 0.1, endSec - 0.06), sr, targetDbfs);
    for (let i = s0; i < Math.min(totalSamples, s1 + Math.round(0.05 * sr)); i++) {
      guitar[i] += segBuf[i];
    }
  };

  // C major [1.10 .. 3.00] + open E2 sympathy -> 2.0 s silence [3.00 .. 5.00]
  renderSingleStrumWithSympathetic([48, 52, 55, 60, 64], 40, 0.28, 1.1, 3.0, -17.5);
  // Messy 140 ms D5/A finger transition [5.00 .. 5.14]
  renderSingleStrumWithSympathetic([45, 50, 57], 40, 0.0, 5.0, 5.14, -28.0, 0.996);
  // Am [5.14 .. 7.00] + open E2 sympathy -> 2.0 s silence [7.00 .. 9.00]
  renderSingleStrumWithSympathetic([45, 52, 57, 60, 64], 40, 0.28, 5.14, 7.0, -17.5);
  // Messy 140 ms D5/A finger transition [9.00 .. 9.14]
  renderSingleStrumWithSympathetic([45, 50, 57], 45, 0.0, 9.0, 9.14, -28.0, 0.996);
  // Dm [9.14 .. 11.00] + open A2 sympathy -> 2.8 s silence [11.00 .. 13.80]
  renderSingleStrumWithSympathetic([50, 57, 62, 65], 45, 0.30, 9.14, 11.0, -17.5);

  const mixed = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    mixed[i] = Math.max(-0.98, Math.min(0.98, ambient[i] + guitar[i]));
  }
  return writeUnnormalizedWav(
    'fretcraft-e2e-06h-',
    'beginner_c_am_dm_sympathetic_48k.wav',
    mixed,
    sr
  );
}

/**
 * 4-comb Schroeder/Moorer diffuse room reverb (`29.7 / 37.1 / 41.1 / 43.7 ms`) +
 * 2 series allpasses (`5.0 / 1.7 ms`, `g = 0.7`), mixed at `25%` wet (`RFC-0011`).
 */
function applyDiffuseRoomReverb(samples: Float32Array, sr: number, rt60Sec: number): void {
  const combDelaysMs = [29.7, 37.1, 41.1, 43.7];
  const combs = combDelaysMs.map((ms) => {
    const len = Math.max(16, Math.round((ms / 1000) * sr));
    const g = Math.pow(10, (-3 * (ms / 1000)) / Math.max(0.08, rt60Sec));
    return { buf: new Float32Array(len), idx: 0, g };
  });
  const apSpec = [
    { ms: 5.0, g: 0.7 },
    { ms: 1.7, g: 0.7 },
  ];
  const allpasses = apSpec.map(({ ms, g }) => ({
    buf: new Float32Array(Math.max(8, Math.round((ms / 1000) * sr))),
    idx: 0,
    g,
  }));

  const wet = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i];
    let combSum = 0;
    for (const c of combs) {
      const delayed = c.buf[c.idx];
      c.buf[c.idx] = x + c.g * delayed;
      c.idx = (c.idx + 1) % c.buf.length;
      combSum += delayed * 0.25;
    }
    let y = combSum;
    for (const ap of allpasses) {
      const z = ap.buf[ap.idx];
      const v = y + ap.g * z;
      ap.buf[ap.idx] = v;
      ap.idx = (ap.idx + 1) % ap.buf.length;
      y = -ap.g * v + z;
    }
    wet[i] = y;
  }

  for (let i = 0; i < samples.length; i++) {
    samples[i] = samples[i] * 0.75 + wet[i] * 0.25;
  }
}

/**
 * Stage 06I (`RFC-0011`) WAV A (`27.0 s`):
 * Hard self-healing acoustic stress test covering legato overlaps with diffuse reverb,
 * quiet `-33 dBFS` detuned `-22¢` strums + open `E2` sympathy, short gate choke + `Em`,
 * same-chord `C -> C` after silence followed by rapid legato `C -> Am -> Dm`, and
 * elevated `-50 dBFS` noise / squeaks / buzz / scrape / `D5/A` artifacts -> `Dm`.
 */
export function createTempSelfHealingStressWavA(): TempSynthWavHandle {
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(27.0 * sr);
  const ambient = makeRoomNoise(totalSamples, sr, -60, -66, mulberry32(20260901));
  const noiseBurst = makeRoomNoise(totalSamples, sr, -50, -66, mulberry32(20260902));
  const n50Start = Math.round(21.5 * sr);
  const n50End = Math.round(23.3 * sr);
  for (let i = n50Start; i < n50End; i++) {
    ambient[i] = noiseBurst[i];
  }

  const guitar = new Float32Array(totalSamples);
  const rng = mulberry32(20260903);

  const renderChordStrum = (
    buf: Float32Array,
    midis: number[],
    startSec: number,
    ringUntilSec: number,
    sweepSec: number,
    gainMul: number,
    reverseOrder: boolean,
    detuneFactor = 1.0,
    decay = 0.998
  ) => {
    const notes = reverseOrder ? [...midis].reverse() : midis;
    const perStr = (0.72 / Math.sqrt(Math.max(1, notes.length))) * gainMul;
    const stepSec = sweepSec / Math.max(1, notes.length - 1);
    const s0 = Math.round(startSec * sr);
    const sEnd = Math.round(ringUntilSec * sr);
    notes.forEach((m, idx) => {
      const stag = Math.round(idx * stepSec * sr);
      renderAcousticSteelString(
        buf,
        sr,
        midiToHz(m) * detuneFactor,
        s0 + stag,
        Math.max(512, sEnd - (s0 + stag)),
        perStr,
        rng,
        decay
      );
    });
  };

  // A1: Legato C -> Am -> Dm -> G at -20 dBFS, strums every 0.30s, RT60=0.30, +0.25s ring overlap
  {
    const seg = new Float32Array(totalSamples);
    const a1Specs = [
      { midis: [48, 52, 55, 60, 64], s: 1.0, e: 2.2 },
      { midis: [45, 52, 57, 60, 64], s: 2.2, e: 3.4 },
      { midis: [50, 57, 62, 65], s: 3.4, e: 4.6 },
      { midis: [43, 47, 50, 55, 59, 67], s: 4.6, e: 5.8 },
    ];
    for (const ch of a1Specs) {
      const ringUntil = ch.e + 0.25;
      for (let k = 0; k < 4; k++) {
        const onset = ch.s + k * 0.3;
        const isUp = k % 2 === 1;
        const activeNotes = isUp ? ch.midis.slice(-4) : ch.midis;
        renderChordStrum(seg, activeNotes, onset, ringUntil, 0.022, isUp ? 0.7 : 1.0, isUp);
      }
    }
    applyAcousticBodyAndRoom(seg, sr);
    applyDiffuseRoomReverb(seg, sr, 0.3);
    scaleActiveRegionToDbfs(seg, 1.0, 5.8, sr, -20.0);
    for (let i = 0; i < totalSamples; i++) guitar[i] += seg[i];
  }

  // A2: Quiet -33 dBFS, -22c detuned, soft 45 ms sweep, RT60=0.25, +0.15s ring.
  // Open 6th-string E2 sympathetic resonance applies only to chords where string 6 is unfretted (C=x32010, Am=x02210);
  // in open G (320003) the 6th string is fretted at G2 (MIDI 43), so open E2 cannot sympathetically ring.
  {
    const seg = new Float32Array(totalSamples);
    const detune = Math.pow(2, -22 / 1200);
    const a2Specs = [
      { midis: [43, 47, 50, 55, 59, 67], s: 7.4, e: 8.7, sympE2: false },
      { midis: [48, 52, 55, 60, 64], s: 8.7, e: 10.0, sympE2: true },
      { midis: [45, 52, 57, 60, 64], s: 10.0, e: 11.3, sympE2: true },
    ];
    for (const ch of a2Specs) {
      const ringUntil = ch.e + 0.15;
      for (const [off, mul] of [
        [0.0, 1.0],
        [0.65, 0.75],
      ] as const) {
        renderChordStrum(seg, ch.midis, ch.s + off, ringUntil, 0.045, mul, false, detune);
        if (ch.sympE2) {
          renderAcousticSteelString(
            seg,
            sr,
            midiToHz(40) * detune,
            Math.round((ch.s + off) * sr),
            Math.max(512, Math.round((ringUntil - (ch.s + off)) * sr)),
            0.22 * mul,
            rng,
            0.998
          );
        }
      }
    }
    applyAcousticBodyAndRoom(seg, sr);
    applyDiffuseRoomReverb(seg, sr, 0.25);
    scaleActiveRegionToDbfs(seg, 7.4, 11.3, sr, -33.0);
    for (let i = 0; i < totalSamples; i++) guitar[i] += seg[i];
  }

  // A3: Choked A major [12.80..12.93] (-22 dBFS) -> Em [13.30..14.60] (-20 dBFS, re-strum +0.6)
  {
    const chokeA = new Float32Array(totalSamples);
    renderChordStrum(chokeA, [45, 52, 57, 61, 64], 12.8, 12.93, 0.008, 1.0, false, 1.0, 0.995);
    applyAcousticBodyAndRoom(chokeA, sr);
    scaleActiveRegionToDbfs(chokeA, 12.8, 12.93, sr, -22.0);
    for (let i = Math.round(12.75 * sr); i < Math.round(13.0 * sr); i++) guitar[i] += chokeA[i];

    const segEm = new Float32Array(totalSamples);
    const em = [40, 47, 52, 55, 59, 64];
    renderChordStrum(segEm, em, 13.3, 14.6, 0.02, 1.0, false);
    renderChordStrum(segEm, em, 13.9, 14.6, 0.02, 0.78, false);
    applyAcousticBodyAndRoom(segEm, sr);
    applyDiffuseRoomReverb(segEm, sr, 0.25);
    scaleActiveRegionToDbfs(segEm, 13.3, 14.6, sr, -20.0);
    for (let i = 0; i < totalSamples; i++) guitar[i] += segEm[i];
  }

  // A4: Choked C [16.00..16.80] -> silence -> C [17.60..18.40] -> Am [18.40..19.20] -> Dm [19.20..20.20]
  {
    const cChoke = new Float32Array(totalSamples);
    const cMidis = [48, 52, 55, 60, 64];
    renderChordStrum(cChoke, cMidis, 16.0, 16.8, 0.016, 1.0, false);
    renderChordStrum(cChoke, cMidis, 16.4, 16.8, 0.016, 0.78, false);
    applyAcousticBodyAndRoom(cChoke, sr);
    scaleActiveRegionToDbfs(cChoke, 16.0, 16.8, sr, -20.0);
    for (let i = Math.round(15.95 * sr); i < Math.round(16.88 * sr); i++) guitar[i] += cChoke[i];

    const segLeg = new Float32Array(totalSamples);
    renderChordStrum(segLeg, cMidis, 17.6, 18.6, 0.018, 1.0, false);
    renderChordStrum(segLeg, cMidis, 18.0, 18.6, 0.018, 0.78, false);
    const amMidis = [45, 52, 57, 60, 64];
    renderChordStrum(segLeg, amMidis, 18.4, 19.4, 0.018, 1.0, false);
    renderChordStrum(segLeg, amMidis, 18.8, 19.4, 0.018, 0.78, false);
    const dmMidis = [50, 57, 62, 65];
    renderChordStrum(segLeg, dmMidis, 19.2, 20.2, 0.018, 1.0, false);
    renderChordStrum(segLeg, dmMidis, 19.6, 20.2, 0.018, 0.78, false);
    applyAcousticBodyAndRoom(segLeg, sr);
    scaleActiveRegionToDbfs(segLeg, 17.6, 20.2, sr, -20.0);
    for (let i = 0; i < totalSamples; i++) guitar[i] += segLeg[i];
  }

  // A5: Artifacts [21.5..23.3] + D5/A [23.40..23.54] + D5/A->Dm [24.20..25.60]
  for (const sqSec of [21.6, 22.3]) {
    const start = Math.round(sqSec * sr);
    const len = Math.round(0.12 * sr);
    let phase = 0;
    for (let j = 0; j < len; j++) {
      const f = 1900 + (1000 * j) / len;
      phase += (2 * Math.PI * f) / sr;
      ambient[start + j] += Math.sin(phase) * Math.sin((Math.PI * j) / len) * 0.045;
    }
  }
  {
    const start = Math.round(22.0 * sr);
    const len = Math.round(0.08 * sr);
    for (let j = 0; j < len; j++) {
      const env = Math.exp(-j / (0.015 * sr));
      ambient[start + j] += Math.tanh((rng() * 2 - 1) * 2.5) * env * 0.04;
    }
  }
  {
    const start = Math.round(22.7 * sr);
    const len = Math.round(0.14 * sr);
    let hp = 0;
    let prev = 0;
    for (let j = 0; j < len; j++) {
      const w = rng() * 2 - 1;
      hp = 0.88 * (hp + w - prev);
      prev = w;
      ambient[start + j] += hp * Math.sin((Math.PI * j) / len) * 0.06;
    }
  }

  for (const onset of [23.4, 24.2]) {
    const d5 = new Float32Array(totalSamples);
    renderChordStrum(d5, [45, 50, 57], onset, onset + 0.14, 0.004, 1.0, false, 1.0, 0.996);
    applyAcousticBodyAndRoom(d5, sr);
    scaleActiveRegionToDbfs(d5, onset, onset + 0.14, sr, -28.0);
    for (let i = Math.round(onset * sr); i < Math.round((onset + 0.18) * sr); i++) guitar[i] += d5[i];
  }
  {
    const dmSeg = new Float32Array(totalSamples);
    renderChordStrum(dmSeg, [50, 57, 62, 65], 24.34, 25.6, 0.014, 1.0, false, 1.0, 0.9985);
    applyAcousticBodyAndRoom(dmSeg, sr);
    scaleActiveRegionToDbfs(dmSeg, 24.34, 25.6, sr, -17.5);
    for (let i = 0; i < totalSamples; i++) guitar[i] += dmSeg[i];
  }

  const mixed = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    mixed[i] = Math.max(-0.98, Math.min(0.98, ambient[i] + guitar[i]));
  }
  return writeUnnormalizedWav(
    'fretcraft-e2e-06i-a-',
    'self_healing_stress_a_48k.wav',
    mixed,
    sr
  );
}

/**
 * Stage 06I (`RFC-0011`) WAV B (`18.0 s`):
 * Clean single strums (`-19 dBFS`) separated by silence for Reset / Mode-Switch / Vocab-Toggle UI testing:
 * C (1.0-2.4) -> C (4.0-5.4) -> Am (7.0-8.4) -> Dm (10.0-11.4) -> G (13.0-15.8, long sustain).
 */
export function createTempSelfHealingStressWavB(): TempSynthWavHandle {
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(18.0 * sr);
  const ambient = makeRoomNoise(totalSamples, sr, -64, -70, mulberry32(20260911));
  const guitar = new Float32Array(totalSamples);
  const rng = mulberry32(20260912);

  const specs: Array<{ midis: number[]; s: number; e: number; decay: number }> = [
    { midis: [48, 52, 55, 60, 64], s: 1.0, e: 2.4, decay: 0.9984 },
    { midis: [48, 52, 55, 60, 64], s: 4.0, e: 5.4, decay: 0.9984 },
    { midis: [45, 52, 57, 60, 64], s: 7.0, e: 8.4, decay: 0.9984 },
    { midis: [50, 57, 62, 65], s: 10.0, e: 11.4, decay: 0.9984 },
    { midis: [43, 47, 50, 55, 59, 67], s: 13.0, e: 15.8, decay: 0.9988 },
  ];

  for (const ch of specs) {
    const seg = new Float32Array(totalSamples);
    const s0 = Math.round(ch.s * sr);
    const s1 = Math.round(ch.e * sr);
    const perStr = 0.72 / Math.sqrt(ch.midis.length);
    ch.midis.forEach((m, idx) => {
      const stag = Math.round(idx * 0.005 * sr);
      renderAcousticSteelString(
        seg,
        sr,
        midiToHz(m),
        s0 + stag,
        Math.max(1024, s1 - (s0 + stag)),
        perStr,
        rng,
        ch.decay
      );
    });
    applyAcousticBodyAndRoom(seg, sr);
    scaleActiveRegionToDbfs(seg, ch.s, Math.max(ch.s + 0.1, ch.e - 0.05), sr, -19.0);
    for (let i = Math.max(0, s0 - 100); i < Math.min(totalSamples, s1 + Math.round(0.06 * sr)); i++) {
      guitar[i] += seg[i];
    }
  }

  const mixed = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    mixed[i] = Math.max(-0.98, Math.min(0.98, ambient[i] + guitar[i]));
  }
  return writeUnnormalizedWav(
    'fretcraft-e2e-06i-b-',
    'self_healing_stress_b_48k.wav',
    mixed,
    sr
  );
}

export interface Phase06jChordWindowSpec {
  target: string;
  targetRoot: string;
  voicingLabel: string;
  midis: number[];
  onsetSec: number;
  endSec: number;
  targetDbfs: number;
  expectedTones?: string[];
  extraHarm3?: number;
  sympMidi?: number;
  sympGain?: number;
  bleedMidi?: number;
  bleedDb?: number;
}

/**
 * Stage 06J (`RFC-0012`) Part A specs (`20.8 s`):
 * 0.8 s initial silence + 7 altered/7th acoustic guitar voicings (each 2.2 s ring + 0.6 s gap) + 1.0 s final tail.
 */
export const PHASE06J_ALTERED_SPECS: readonly Phase06jChordWindowSpec[] = [
  {
    target: 'G7',
    targetRoot: 'G',
    voicingLabel: '320001',
    midis: [43, 47, 50, 55, 59, 65],
    onsetSec: 0.8,
    endSec: 3.0,
    targetDbfs: -20.0,
    expectedTones: ['G', 'B', 'D', 'F'],
  },
  {
    target: 'Cmaj7',
    targetRoot: 'C',
    voicingLabel: 'x32000',
    midis: [48, 52, 55, 59, 64],
    onsetSec: 3.6,
    endSec: 5.8,
    targetDbfs: -20.5,
    expectedTones: ['C', 'E', 'G', 'B'],
  },
  {
    target: 'Am7',
    targetRoot: 'A',
    voicingLabel: 'x02010',
    midis: [45, 52, 55, 60, 64],
    onsetSec: 6.4,
    endSec: 8.6,
    targetDbfs: -21.0,
    expectedTones: ['A', 'C', 'E', 'G'],
  },
  {
    target: 'Caug',
    targetRoot: 'C',
    voicingLabel: 'x3211x',
    midis: [48, 52, 56, 60],
    onsetSec: 9.2,
    endSec: 11.4,
    targetDbfs: -21.0,
    expectedTones: ['C', 'E', 'G#'],
  },
  {
    target: 'Bdim',
    targetRoot: 'B',
    voicingLabel: 'x2343x',
    midis: [47, 53, 59, 62],
    onsetSec: 12.0,
    endSec: 14.2,
    targetDbfs: -21.5,
    expectedTones: ['B', 'D', 'F'],
  },
  {
    target: 'Bm7b5',
    targetRoot: 'B',
    voicingLabel: 'x2323x',
    midis: [47, 53, 57, 62],
    onsetSec: 14.8,
    endSec: 17.0,
    targetDbfs: -21.5,
    expectedTones: ['B', 'D', 'F', 'A'],
  },
  {
    target: 'Dsus4',
    targetRoot: 'D',
    voicingLabel: 'xx0233',
    midis: [50, 57, 62, 67],
    onsetSec: 17.6,
    endSec: 19.8,
    targetDbfs: -21.0,
    expectedTones: ['D', 'G', 'A'],
  },
];

/**
 * Stage 06J (`RFC-0012`) Part B specs (`12.4 s`):
 * Pure triad anti-false-extension & anti-slash purity control (`C`, `G`, `Am`, `Dm`) with
 * emphasized 3rd harmonics (`extraHarm3`) on `C`/`Am` and sympathetic open `E2`/`A2` on `C`/`Dm`.
 */
export const PHASE06J_TRIAD_PURITY_SPECS: readonly Phase06jChordWindowSpec[] = [
  {
    target: 'C',
    targetRoot: 'C',
    voicingLabel: 'x32010+h3+E2',
    midis: [48, 52, 55, 60, 64],
    onsetSec: 0.8,
    endSec: 3.0,
    targetDbfs: -20.0,
    extraHarm3: 0.22,
    sympMidi: 40,
    sympGain: 0.22,
  },
  {
    target: 'G',
    targetRoot: 'G',
    voicingLabel: '320003',
    midis: [43, 47, 50, 55, 59, 67],
    onsetSec: 3.6,
    endSec: 5.8,
    targetDbfs: -20.0,
  },
  {
    target: 'Am',
    targetRoot: 'A',
    voicingLabel: 'x02210+h3',
    midis: [45, 52, 57, 60, 64],
    onsetSec: 6.4,
    endSec: 8.6,
    targetDbfs: -20.0,
    extraHarm3: 0.22,
  },
  {
    target: 'Dm',
    targetRoot: 'D',
    voicingLabel: 'xx0231+A2',
    midis: [50, 57, 62, 65],
    onsetSec: 9.2,
    endSec: 11.4,
    targetDbfs: -20.0,
    sympMidi: 45,
    sympGain: 0.24,
  },
];

function renderPhase06jChordSpecsToTempWav(
  specs: readonly Phase06jChordWindowSpec[],
  totalSec: number,
  seedBase: number,
  prefix: string,
  fileName: string,
  rt60 = 0.22
): TempSynthWavHandle {
  const sr = SYNTH_WAV_SAMPLE_RATE;
  const totalSamples = Math.round(totalSec * sr);
  const ambient = makeRoomNoise(totalSamples, sr, -60, -66, mulberry32(seedBase));
  const guitar = new Float32Array(totalSamples);
  const rng = mulberry32(seedBase + 1);

  for (const spec of specs) {
    const seg = new Float32Array(totalSamples);
    const s0 = Math.round(spec.onsetSec * sr);
    const s1 = Math.round(spec.endSec * sr);
    const perStr = 0.72 / Math.sqrt(spec.midis.length);
    const stepSec = 0.018 / Math.max(1, spec.midis.length - 1);
    const extraH3 = spec.extraHarm3 ?? 0.0;

    spec.midis.forEach((m, idx) => {
      const stag = Math.round(idx * stepSec * sr);
      renderAcousticSteelString(
        seg,
        sr,
        midiToHz(m),
        s0 + stag,
        Math.max(1024, s1 - (s0 + stag)),
        perStr,
        rng,
        0.9985,
        extraH3
      );
    });

    if (spec.sympMidi !== undefined && spec.sympGain !== undefined) {
      renderAcousticSteelString(
        seg,
        sr,
        midiToHz(spec.sympMidi),
        s0,
        Math.max(1024, s1 - s0),
        spec.sympGain,
        rng,
        0.9982,
        0.0
      );
    }

    if (spec.bleedMidi !== undefined && spec.bleedDb !== undefined) {
      const bleedOff = Math.round(0.004 * sr);
      const bleedGain = perStr * Math.pow(10, spec.bleedDb / 20);
      renderAcousticSteelString(
        seg,
        sr,
        midiToHz(spec.bleedMidi),
        s0 + bleedOff,
        Math.max(1024, s1 - (s0 + bleedOff)),
        bleedGain,
        rng,
        0.9985,
        0.0
      );
    }

    applyAcousticBodyAndRoom(seg, sr);
    applyDiffuseRoomReverb(seg, sr, rt60);
    scaleActiveRegionToDbfs(seg, spec.onsetSec, spec.endSec - 0.05, sr, spec.targetDbfs);

    const copyStart = Math.max(0, s0 - Math.round(0.01 * sr));
    const tailSamp = Math.round(0.28 * sr);
    const fadeLen = Math.round(0.06 * sr);
    const copyEnd = Math.min(totalSamples, s1 + tailSamp);
    for (let i = copyStart; i < copyEnd; i++) {
      let env = 1.0;
      const rem = copyEnd - i;
      if (rem < fadeLen) {
        env = rem / fadeLen;
      }
      guitar[i] += seg[i] * env;
    }
  }

  const mixed = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    mixed[i] = Math.max(-0.98, Math.min(0.98, ambient[i] + guitar[i]));
  }
  return writeUnnormalizedWav(prefix, fileName, mixed, sr);
}

/** Writes Stage 06J Part A (7 altered/7th guitar chords) strictly to `os.tmpdir()`. */
export function createTempAlteredChordsWav(): TempSynthWavHandle {
  return renderPhase06jChordSpecsToTempWav(
    PHASE06J_ALTERED_SPECS,
    20.8,
    20261001,
    'fretcraft-e2e-06j-altered-',
    'altered_chords_7_aug_dim_sus_48k.wav'
  );
}

/** Writes Stage 06J Part B (4 pure triads purity control) strictly to `os.tmpdir()`. */
export function createTempTriadPurityWav(): TempSynthWavHandle {
  return renderPhase06jChordSpecsToTempWav(
    PHASE06J_TRIAD_PURITY_SPECS,
    12.4,
    20261011,
    'fretcraft-e2e-06j-purity-',
    'pure_triads_purity_control_48k.wav'
  );
}

/**
 * Stage 06K-1 (`RFC-0013` Pillar 1) Held-Out Altered/7th/Sus Voicings (`34.4 s`, 12 windows):
 * Completely disjoint from Stage 06J calibration shapes & `REGIME_A`/`REGIME_B`.
 */
export const PHASE06K_HELDOUT_SPECS: readonly Phase06jChordWindowSpec[] = [
  { target: 'D7', targetRoot: 'D', voicingLabel: 'x57575', midis: [50, 57, 60, 66, 69], onsetSec: 0.8, endSec: 3.0, targetDbfs: -20.0 },
  { target: 'E7', targetRoot: 'E', voicingLabel: 'x7979x', midis: [52, 59, 62, 68], onsetSec: 3.6, endSec: 5.8, targetDbfs: -20.0 },
  { target: 'Gmaj7', targetRoot: 'G', voicingLabel: '3x443x', midis: [43, 54, 59, 62], onsetSec: 6.4, endSec: 8.6, targetDbfs: -20.5 },
  { target: 'Dmaj7', targetRoot: 'D', voicingLabel: 'x5767x', midis: [50, 57, 61, 66], onsetSec: 9.2, endSec: 11.4, targetDbfs: -20.5 },
  { target: 'Fm7', targetRoot: 'F', voicingLabel: '131111', midis: [41, 48, 51, 56, 60, 65], onsetSec: 12.0, endSec: 14.2, targetDbfs: -20.0 },
  { target: 'Bm7', targetRoot: 'B', voicingLabel: 'x24232', midis: [47, 54, 57, 62, 66], onsetSec: 14.8, endSec: 17.0, targetDbfs: -20.5 },
  { target: 'Csus4', targetRoot: 'C', voicingLabel: 'x33011', midis: [48, 53, 55, 60, 65], onsetSec: 17.6, endSec: 19.8, targetDbfs: -20.0 },
  { target: 'Bsus4', targetRoot: 'B', voicingLabel: 'x24452', midis: [47, 54, 59, 64, 66], onsetSec: 20.4, endSec: 22.6, targetDbfs: -20.5 },
  { target: 'Gsus2', targetRoot: 'G', voicingLabel: '300033', midis: [43, 45, 50, 55, 62, 67], onsetSec: 23.2, endSec: 25.4, targetDbfs: -20.0 },
  { target: 'Eaug', targetRoot: 'E', voicingLabel: 'x7655x', midis: [52, 56, 60, 64], onsetSec: 26.0, endSec: 28.2, targetDbfs: -20.5 },
  { target: 'C#dim', targetRoot: 'C#', voicingLabel: 'x4565x', midis: [49, 55, 61, 64], onsetSec: 28.8, endSec: 31.0, targetDbfs: -21.0 },
  { target: 'Am7b5', targetRoot: 'A', voicingLabel: 'x01013', midis: [45, 51, 55, 60, 67], onsetSec: 31.6, endSec: 33.8, targetDbfs: -21.0 },
];

/**
 * Stage 06K-1 (`RFC-0013` Pillar 1) Triad + Open-String Bleed Purity Suite (`45.6 s`, 16 windows):
 * 4 held-out triads (`B`, `Gm`, `F`, `D`) × 4 adjacent open-string bleed levels (`-15, -12, -9, -6 dB`).
 */
export const PHASE06K_BLEED_SPECS: readonly Phase06jChordWindowSpec[] = (() => {
  const triads: Array<{ target: string; root: string; shape: string; midis: number[]; bleedMidi: number }> = [
    { target: 'B', root: 'B', shape: 'x24442', midis: [47, 54, 59, 63, 66], bleedMidi: 64 },
    { target: 'Gm', root: 'G', shape: '355333', midis: [43, 50, 55, 58, 62, 67], bleedMidi: 64 },
    { target: 'F', root: 'F', shape: 'xx3211', midis: [53, 57, 60, 65], bleedMidi: 55 },
    { target: 'D', root: 'D', shape: 'xx0232', midis: [50, 57, 62, 66], bleedMidi: 59 },
  ];
  const dbs = [-15, -12, -9, -6];
  const out: Phase06jChordWindowSpec[] = [];
  let idx = 0;
  for (const t of triads) {
    for (const db of dbs) {
      const onsetSec = Number((0.8 + idx * 2.8).toFixed(2));
      const endSec = Number((onsetSec + 2.2).toFixed(2));
      out.push({
        target: t.target,
        targetRoot: t.root,
        voicingLabel: `${t.shape}+m${t.bleedMidi}@${db}dB`,
        midis: t.midis,
        onsetSec,
        endSec,
        targetDbfs: -20.0,
        bleedMidi: t.bleedMidi,
        bleedDb: db,
      });
      idx += 1;
    }
  }
  return out;
})();

/** Re-times a slice of Stage 06K chord specs to start at `0.8 s` with `2.2 s` ring + `0.6 s` gap. */
export function retimePhase06kSlice(
  specs: readonly Phase06jChordWindowSpec[],
  startIdx: number,
  endIdx: number
): Phase06jChordWindowSpec[] {
  return specs.slice(startIdx, endIdx).map((spec, idx) => {
    const onsetSec = Number((0.8 + idx * 2.8).toFixed(2));
    const endSec = Number((onsetSec + 2.2).toFixed(2));
    return { ...spec, onsetSec, endSec };
  });
}

/** Writes a Stage 06K-1 held-out altered/7th/sus slice (`part A` = 0..6 or `part B` = 6..12, `17.8 s`) to `os.tmpdir()`. */
export function createTempHeldoutSliceWav(part: 'A' | 'B', rt60: number): TempSynthWavHandle {
  const tag = Math.round(rt60 * 100);
  const startIdx = part === 'A' ? 0 : 6;
  const endIdx = part === 'A' ? 6 : 12;
  const sliced = retimePhase06kSlice(PHASE06K_HELDOUT_SPECS, startIdx, endIdx);
  const partOffset = part === 'A' ? 10 : 20;
  return renderPhase06jChordSpecsToTempWav(
    sliced,
    17.8,
    20261101 + tag + partOffset,
    `fretcraft-e2e-06k-heldout-${part.toLowerCase()}-rt${tag}-`,
    `heldout_7_sus_aug_dim_${part.toLowerCase()}_rt${tag}_48k.wav`,
    rt60
  );
}

/** Writes a Stage 06K-1 triad+bleed purity slice (`part A` = 0..8 or `part B` = 8..16, `23.4 s`, `rt60 = 0.40`) to `os.tmpdir()`. */
export function createTempBleedPuritySliceWav(part: 'A' | 'B'): TempSynthWavHandle {
  const startIdx = part === 'A' ? 0 : 8;
  const endIdx = part === 'A' ? 8 : 16;
  const sliced = retimePhase06kSlice(PHASE06K_BLEED_SPECS, startIdx, endIdx);
  const partOffset = part === 'A' ? 0 : 30;
  return renderPhase06jChordSpecsToTempWav(
    sliced,
    23.4,
    20261151 + partOffset,
    `fretcraft-e2e-06k-bleed-${part.toLowerCase()}-`,
    `triad_bleed_purity_${part.toLowerCase()}_rt40_48k.wav`,
    0.40
  );
}

/** Writes Stage 06K-1 held-out altered/7th/sus suite strictly to `os.tmpdir()` at chosen `rt60`. */
export function createTempHeldoutWav(rt60: number): TempSynthWavHandle {
  const tag = Math.round(rt60 * 100);
  return renderPhase06jChordSpecsToTempWav(
    PHASE06K_HELDOUT_SPECS,
    34.4,
    20261101 + tag,
    `fretcraft-e2e-06k-heldout-rt${tag}-`,
    `heldout_7_sus_aug_dim_rt${tag}_48k.wav`,
    rt60
  );
}

/** Writes Stage 06K-1 triad+bleed purity suite (`rt60 = 0.40`) strictly to `os.tmpdir()`. */
export function createTempBleedPurityWav(): TempSynthWavHandle {
  return renderPhase06jChordSpecsToTempWav(
    PHASE06K_BLEED_SPECS,
    45.6,
    20261151,
    'fretcraft-e2e-06k-bleed-',
    'triad_bleed_purity_rt40_48k.wav',
    0.40
  );
}
