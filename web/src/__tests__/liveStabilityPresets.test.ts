import { describe, expect, it } from 'vitest';
import {
  applyLiveStabilityPreset,
  DEFAULT_LIVE_STABILITY_SETTINGS,
  LIVE_STABILITY_PRESETS,
} from '../lib/liveStabilityPresets';

describe('liveStabilityPresets — Live Mic Smooth Tracking Stack (RFC-0007)', () => {
  it('defines strictly monotonic stability constraints from responsive to ultra_stable', () => {
    const r = LIVE_STABILITY_PRESETS.responsive;
    const b = LIVE_STABILITY_PRESETS.balanced;
    const u = LIVE_STABILITY_PRESETS.ultra_stable;

    expect(r.confirmK).toBeLessThan(b.confirmK);
    expect(b.confirmK).toBeLessThan(u.confirmK);

    expect(r.transientHoldHops).toBeLessThan(b.transientHoldHops);
    expect(b.transientHoldHops).toBeLessThan(u.transientHoldHops);

    expect(r.switchMargin).toBeLessThan(b.switchMargin);
    expect(b.switchMargin).toBeLessThan(u.switchMargin);

    expect(r.stayBias).toBeLessThan(b.stayBias);
    expect(b.stayBias).toBeLessThan(u.stayBias);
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
