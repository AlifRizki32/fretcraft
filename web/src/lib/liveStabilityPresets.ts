import type { LiveStabilityPresetId, LiveStabilitySettings } from '../types/fretcraft';

/**
 * Canonical stability preset metadata shape returned from Rust (`get_live_stability_presets`).
 * Numeric thresholds live strictly in Rust (`crates/fretcraft-core/src/live_smoother.rs`) to
 * prevent dual-table drift (`RFC-0009` Anti-Layer-Bloat consolidation).
 */
export interface LiveStabilityPresetSpec {
  id: LiveStabilityPresetId;
  confirmK: number;
  transientHoldHops: number;
  switchMargin: number;
  stayBias: number;
  minChordConfidence: number;
}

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
