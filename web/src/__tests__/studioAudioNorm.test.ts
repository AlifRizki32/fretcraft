import { describe, expect, it } from 'vitest';
import { normalizeStudioAudioPcm } from '../lib/studioAudioNorm';

function makeSineAtRmsDb(rmsDb: number, durationSec: number, sampleRate = 22050, freqHz = 220): Float32Array {
  const n = Math.round(durationSec * sampleRate);
  const out = new Float32Array(n);
  const targetRms = Math.pow(10, rmsDb / 20);
  const amp = targetRms * Math.SQRT2;
  for (let i = 0; i < n; i++) {
    out[i] = amp * Math.sin((2 * Math.PI * freqHz * i) / sampleRate);
  }
  return out;
}

function measureRmsDb(pcm: Float32Array): number {
  let sumSq = 0;
  for (let i = 0; i < pcm.length; i++) {
    sumSq += pcm[i] * pcm[i];
  }
  const meanSq = sumSq / Math.max(1, pcm.length);
  return meanSq > 1e-12 ? 10 * Math.log10(meanSq) : -120;
}

function measurePeakAbs(pcm: Float32Array): number {
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  return peak;
}

describe('Stage 06N File Studio Clamped Active-Frame Loudness Normalization', () => {
  it('passes through -20 dBFS audio untouched (zero regression deadband)', () => {
    const sr = 22050;
    const pcm = makeSineAtRmsDb(-20, 1.5, sr);
    const res = normalizeStudioAudioPcm(pcm, sr);

    expect(res.appliedGainDb).toBe(0);
    expect(res.activeRmsDb).toBeCloseTo(-20, 1);
    expect(res.pcm).toBe(pcm);
  });

  it('ignores long silent tails around -20 dBFS guitar so solo recordings stay in deadband', () => {
    const sr = 22050;
    const active = makeSineAtRmsDb(-20, 1.0, sr);
    // 4 seconds silence + 1 second active + 4 seconds silence (whole-file RMS would be ~-29.5 dBFS)
    const padded = new Float32Array(sr * 9);
    padded.set(active, sr * 4);

    const res = normalizeStudioAudioPcm(padded, sr);
    expect(res.appliedGainDb).toBe(0);
    expect(res.activeRmsDb).toBeCloseTo(-20, 1);
    expect(res.pcm).toBe(padded);
  });

  it('attenuates brickwall-mastered -8 dBFS audio toward -18 dBFS without mutating input', () => {
    const sr = 22050;
    const pcm = makeSineAtRmsDb(-8, 1.5, sr);
    const snapshot0 = pcm[100];
    const res = normalizeStudioAudioPcm(pcm, sr);

    expect(res.activeRmsDb).toBeCloseTo(-8, 1);
    expect(res.appliedGainDb).toBeCloseTo(-10, 1);
    expect(res.pcm).not.toBe(pcm);
    expect(pcm[100]).toBe(snapshot0);
    expect(measureRmsDb(res.pcm)).toBeCloseTo(-18, 1);
    expect(measurePeakAbs(res.pcm)).toBeLessThanOrEqual(0.891);
  });

  it('bounds quiet -36 dBFS lift to <= +10 dB and enforces -1.0 dBFS (0.891) peak ceiling', () => {
    const sr = 22050;

    // 1. Clean quiet -36 dBFS track -> target -22 would need +14 dB, clamped strictly to +10 dB
    const quietClean = makeSineAtRmsDb(-36, 1.5, sr);
    const resClean = normalizeStudioAudioPcm(quietClean, sr);
    expect(resClean.activeRmsDb).toBeCloseTo(-36, 1);
    expect(resClean.appliedGainDb).toBeCloseTo(10, 5);
    expect(measureRmsDb(resClean.pcm)).toBeCloseTo(-26, 1);
    expect(measurePeakAbs(resClean.pcm)).toBeLessThanOrEqual(0.891);

    // 2. Quiet -36 dBFS track with a single high-crest transient peak at 0.5 -> clamped by 0.891 peak ceiling
    const quietSpiky = makeSineAtRmsDb(-36, 1.5, sr);
    quietSpiky[Math.floor(sr * 0.5)] = 0.5;
    const resSpiky = normalizeStudioAudioPcm(quietSpiky, sr);
    const expectedMaxDb = 20 * Math.log10(0.891 / 0.5);
    expect(resSpiky.appliedGainDb).toBeGreaterThan(0);
    expect(resSpiky.appliedGainDb).toBeCloseTo(expectedMaxDb, 2);
    expect(measurePeakAbs(resSpiky.pcm)).toBeCloseTo(0.891, 3);
    expect(measurePeakAbs(resSpiky.pcm)).toBeLessThanOrEqual(0.891 + 1e-6);

    // 3. Moderately quiet -30 dBFS track lifts cleanly to -22 dBFS (+8 dB)
    const quietMod = makeSineAtRmsDb(-30, 1.5, sr);
    const resMod = normalizeStudioAudioPcm(quietMod, sr);
    expect(resMod.appliedGainDb).toBeCloseTo(8, 1);
    expect(measureRmsDb(resMod.pcm)).toBeCloseTo(-22, 1);
  });

  it('passes through pure silence, empty buffers, and ultra-quiet (< -50 dBFS) noise untouched', () => {
    const sr = 22050;

    const empty = new Float32Array(0);
    const resEmpty = normalizeStudioAudioPcm(empty, sr);
    expect(resEmpty.appliedGainDb).toBe(0);
    expect(resEmpty.activeRmsDb).toBe(-96);
    expect(resEmpty.pcm).toBe(empty);

    const silence = new Float32Array(sr);
    const resSilence = normalizeStudioAudioPcm(silence, sr);
    expect(resSilence.appliedGainDb).toBe(0);
    expect(resSilence.activeRmsDb).toBe(-96);
    expect(resSilence.pcm).toBe(silence);

    const ultraQuiet = makeSineAtRmsDb(-56, 1.5, sr);
    const resUltra = normalizeStudioAudioPcm(ultraQuiet, sr);
    expect(resUltra.appliedGainDb).toBe(0);
    expect(resUltra.activeRmsDb).toBe(-96);
    expect(resUltra.pcm).toBe(ultraQuiet);
  });
});
