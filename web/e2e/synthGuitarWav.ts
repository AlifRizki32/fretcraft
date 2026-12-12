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
