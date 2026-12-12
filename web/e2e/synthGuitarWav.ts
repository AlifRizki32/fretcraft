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
