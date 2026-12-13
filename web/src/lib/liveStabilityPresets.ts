import type { LiveStabilityPresetId, LiveStabilitySettings } from '../types/fretcraft';

export interface LiveStabilityPresetSpec {
  id: LiveStabilityPresetId;
  confirmK: number;
  transientHoldHops: number;
  switchMargin: number;
  stayBias: number;
}

export const LIVE_STABILITY_PRESETS: Record<LiveStabilityPresetId, LiveStabilityPresetSpec> = {
  responsive: {
    id: 'responsive',
    confirmK: 1,
    transientHoldHops: 0,
    switchMargin: 0.05,
    stayBias: 0.4,
  },
  balanced: {
    id: 'balanced',
    confirmK: 2,
    transientHoldHops: 1,
    switchMargin: 0.09,
    stayBias: 0.85,
  },
  ultra_stable: {
    id: 'ultra_stable',
    confirmK: 4,
    transientHoldHops: 2,
    switchMargin: 0.15,
    stayBias: 1.65,
  },
};

export const DEFAULT_LIVE_STABILITY_SETTINGS: LiveStabilitySettings = {
  preset: 'balanced',
  enabled: true,
};

export function applyLiveStabilityPreset(
  preset: LiveStabilityPresetId,
  prev?: Partial<LiveStabilitySettings>
): LiveStabilitySettings {
  return {
    preset,
    enabled: prev?.enabled ?? true,
  };
}
