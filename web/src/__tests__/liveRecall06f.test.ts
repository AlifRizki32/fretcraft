import { describe, expect, it } from 'vitest';
import { translate } from '../i18n/translations';
import { DEFAULT_LIVE_INPUT_AGC_SETTINGS } from '../lib/noiseGatePresets';
import { initTelemetryHook, recordAudioChunkLevel } from '../lib/telemetry';

describe('Stage 06F (RFC-0008) — Live Mic Input Pre-AGC, Quiet Onset Telemetry & Bilingual UX', () => {
  it('enables branch-isolated guitar Auto-Gain targeting -20 dBFS by default with 0 dB manual boost', () => {
    expect(DEFAULT_LIVE_INPUT_AGC_SETTINGS.autoGainEnabled).toBe(true);
    expect(DEFAULT_LIVE_INPUT_AGC_SETTINGS.targetRmsDb).toBe(-20);
    expect(DEFAULT_LIVE_INPUT_AGC_SETTINGS.manualBoostDb).toBe(0);
  });

  it('captures acoustic onsets for quiet -36..-38 dBFS laptop-mic strums without triggering on steady noise', () => {
    const tel = initTelemetryHook();
    tel.reset();

    // Steady -50 dBFS ambient room noise chunks -> 0 onsets
    for (let i = 0; i < 12; i++) {
      recordAudioChunkLevel(-50.0 + (i % 2) * 0.4);
    }
    expect(tel.audioOnsets.length).toBe(0);

    // Quiet -36.5 dBFS guitar strum attack (+13.5 dB jump above ambient floor) -> 1 onset captured!
    recordAudioChunkLevel(-36.5);
    expect(tel.audioOnsets.length).toBe(1);
    expect(tel.audioOnsets[0].dbfs).toBeCloseTo(-36.5, 1);
  });

  it('provides non-empty bilingual ID/EN strings for Auto-Gain, calibration contamination, and OS APO warnings', () => {
    const keys = [
      'live.agcToggle',
      'live.inputBoost',
      'live.calContamWarn',
      'live.osApoWarn',
    ] as const;
    for (const k of keys) {
      expect(translate('id', k).length).toBeGreaterThan(4);
      expect(translate('en', k).length).toBeGreaterThan(4);
      expect(translate('id', k)).not.toEqual(translate('en', k));
    }
  });
});
