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
    switchMargin: 0.06,
    stayBias: 0.55,
  },
  balanced: {
    id: 'balanced',
    confirmK: 2,
    transientHoldHops: 1,
    switchMargin: 0.12,
    stayBias: 1.35,
  },
  ultra_stable: {
    id: 'ultra_stable',
    confirmK: 4,
    transientHoldHops: 2,
    switchMargin: 0.18,
    stayBias: 2.3,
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
