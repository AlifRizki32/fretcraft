import type {
  LiveInputAgcSettings,
  LiveNoiseGateSettings,
  NoiseGatePresetId,
} from '../types/fretcraft';

export const NOISE_GATE_PRESETS: Record<NoiseGatePresetId, LiveNoiseGateSettings> = {
  quiet: {
    preset: 'quiet',
    openDb: -50,
    minHarmonicity: 0.92,
    maxSpectralFlatness: 0.68,
    minChordConfidence: 0.26,
    hpfEnabled: true,
    harmonicGateEnabled: true,
    gateEnabled: true,
  },
  normal: {
    preset: 'normal',
    openDb: -44,
    minHarmonicity: 1.08,
    maxSpectralFlatness: 0.62,
    minChordConfidence: 0.36,
    hpfEnabled: true,
    harmonicGateEnabled: true,
    gateEnabled: true,
  },
  noisy: {
    preset: 'noisy',
    openDb: -36,
    minHarmonicity: 1.32,
    maxSpectralFlatness: 0.54,
    minChordConfidence: 0.48,
    hpfEnabled: true,
    harmonicGateEnabled: true,
    gateEnabled: true,
  },
};

export const DEFAULT_NOISE_GATE_SETTINGS: LiveNoiseGateSettings = {
  ...NOISE_GATE_PRESETS.normal,
};

export const DEFAULT_LIVE_INPUT_AGC_SETTINGS: LiveInputAgcSettings = {
  autoGainEnabled: true,
  manualBoostDb: 0,
  targetRmsDb: -20,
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
