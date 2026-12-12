import type { LiveNoiseGateSettings, NoiseGatePresetId } from '../types/fretcraft';

export const NOISE_GATE_PRESETS: Record<NoiseGatePresetId, LiveNoiseGateSettings> = {
  quiet: {
    preset: 'quiet',
    openDb: -50,
    minHarmonicity: 1.05,
    maxSpectralFlatness: 0.68,
    minChordConfidence: 0.30,
    hpfEnabled: true,
    harmonicGateEnabled: true,
    gateEnabled: true,
  },
  normal: {
    preset: 'normal',
    openDb: -44,
    minHarmonicity: 1.25,
    maxSpectralFlatness: 0.62,
    minChordConfidence: 0.42,
    hpfEnabled: true,
    harmonicGateEnabled: true,
    gateEnabled: true,
  },
  noisy: {
    preset: 'noisy',
    openDb: -36,
    minHarmonicity: 1.45,
    maxSpectralFlatness: 0.54,
    minChordConfidence: 0.55,
    hpfEnabled: true,
    harmonicGateEnabled: true,
    gateEnabled: true,
  },
};

export const DEFAULT_NOISE_GATE_SETTINGS: LiveNoiseGateSettings = {
  ...NOISE_GATE_PRESETS.normal,
};

export function applyNoiseGatePreset(
  preset: NoiseGatePresetId,
  prev?: Partial<LiveNoiseGateSettings>
): LiveNoiseGateSettings {
  return {
    ...NOISE_GATE_PRESETS[preset],
    hpfEnabled: prev?.hpfEnabled ?? true,
    harmonicGateEnabled: prev?.harmonicGateEnabled ?? true,
    gateEnabled: prev?.gateEnabled ?? true,
  };
}
