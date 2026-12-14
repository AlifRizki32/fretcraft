import { createRequire } from 'node:module';
import { describe, expect, it } from 'vitest';
import {
  applyLiveStabilityPreset,
  DEFAULT_LIVE_STABILITY_SETTINGS,
  type LiveStabilityPresetSpec,
} from '../lib/liveStabilityPresets';

const require = createRequire(import.meta.url);

describe('liveStabilityPresets — Single Rust Source of Truth (RFC-0009)', () => {
  it('reads canonical presets from Rust WASM and verifies monotonic stability constraints', () => {
    const wasm = require('../../../crates/fretcraft-wasm/pkg-node/fretcraft_wasm.js') as {
      get_live_stability_presets: () => LiveStabilityPresetSpec[];
    };
    const specs = wasm.get_live_stability_presets();
    const byId = Object.fromEntries(specs.map((s) => [s.id, s]));

    const r = byId.responsive;
    const b = byId.balanced;
    const u = byId.ultra_stable;

    expect(r).toBeDefined();
    expect(b).toBeDefined();
    expect(u).toBeDefined();

    expect(r.confirmK).toBeLessThan(b.confirmK);
    expect(b.confirmK).toBeLessThan(u.confirmK);

    expect(r.transientHoldHops).toBeLessThan(b.transientHoldHops);
    expect(b.transientHoldHops).toBeLessThan(u.transientHoldHops);

    expect(r.switchMargin).toBeLessThan(b.switchMargin);
    expect(b.switchMargin).toBeLessThan(u.switchMargin);

    expect(r.stayBias).toBeLessThan(b.stayBias);
    expect(b.stayBias).toBeLessThan(u.stayBias);

    expect(r.minChordConfidence).toBeLessThan(b.minChordConfidence);
    expect(b.minChordConfidence).toBeLessThan(u.minChordConfidence);
  });

  it('defaults to balanced preset with smoothing stack active', () => {
    expect(DEFAULT_LIVE_STABILITY_SETTINGS.preset).toBe('balanced');
    expect(DEFAULT_LIVE_STABILITY_SETTINGS.enabled).toBe(true);
  });

  it('preserves enabled toggle state when changing stability presets', () => {
    expect(applyLiveStabilityPreset('ultra_stable', { enabled: false })).toEqual({
      preset: 'ultra_stable',
      enabled: false,
    });
    expect(applyLiveStabilityPreset('responsive', { enabled: true })).toEqual({
      preset: 'responsive',
      enabled: true,
    });
  });
});
