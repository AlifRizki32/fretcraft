import { describe, expect, it } from 'vitest';
import {
  applyNoiseGatePreset,
  DEFAULT_NOISE_GATE_SETTINGS,
  NOISE_GATE_PRESETS,
} from '../lib/noiseGatePresets';

describe('noiseGatePresets — Live Mic Anti-Noise Stack', () => {
  it('defines strictly monotonic thresholds across quiet, normal, and noisy presets', () => {
    const q = NOISE_GATE_PRESETS.quiet;
    const n = NOISE_GATE_PRESETS.normal;
    const ns = NOISE_GATE_PRESETS.noisy;

    expect(q.openDb).toBeLessThan(n.openDb);
    expect(n.openDb).toBeLessThan(ns.openDb);

    expect(q.minHarmonicity).toBeLessThan(n.minHarmonicity);
    expect(n.minHarmonicity).toBeLessThan(ns.minHarmonicity);

    expect(q.maxSpectralFlatness).toBeGreaterThan(n.maxSpectralFlatness);
    expect(n.maxSpectralFlatness).toBeGreaterThan(ns.maxSpectralFlatness);

    expect(q.minChordConfidence).toBeLessThan(n.minChordConfidence);
    expect(n.minChordConfidence).toBeLessThan(ns.minChordConfidence);
  });

  it('defaults to normal preset with 60Hz HPF, Log-HPS gate, and master gate active', () => {
    expect(DEFAULT_NOISE_GATE_SETTINGS.preset).toBe('normal');
    expect(DEFAULT_NOISE_GATE_SETTINGS.hpfEnabled).toBe(true);
    expect(DEFAULT_NOISE_GATE_SETTINGS.harmonicGateEnabled).toBe(true);
    expect(DEFAULT_NOISE_GATE_SETTINGS.gateEnabled).toBe(true);
    expect(DEFAULT_NOISE_GATE_SETTINGS.openDb).toBe(-44);
  });

  it('preserves user toggle flags when switching quick presets', () => {
    const next = applyNoiseGatePreset('noisy', { harmonicGateEnabled: false, gateEnabled: true });
    expect(next.preset).toBe('noisy');
    expect(next.openDb).toBe(-36);
    expect(next.harmonicGateEnabled).toBe(false);
    expect(next.gateEnabled).toBe(true);
  });
});
