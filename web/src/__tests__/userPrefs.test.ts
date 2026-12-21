import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mixAudioBufferToMono } from '../lib/audioDecode';
import {
  DEFAULT_USER_PREFS,
  loadUserPrefs,
  sanitizeUserPrefs,
  saveUserPrefs,
  USER_PREFS_STORAGE_KEY,
} from '../lib/userPrefs';

describe('RFC-0015 (S4) — Guitarist User Preferences Persistence (fretcraft.prefs.v1)', () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it('partitions shared vs mode-scoped defaults cleanly', () => {
    const loaded = loadUserPrefs();
    expect(loaded).toEqual(DEFAULT_USER_PREFS);
    expect(loaded.liveCapo).toBe(0);
    expect(loaded.studioCapoChoice).toBe('auto');
    expect(loaded.liveVocabMode).toBe('simple');
    expect(loaded.studioVocabMode).toBe('pro');
  });

  it('persists and reloads valid shared and mode-scoped preferences across reloads', () => {
    saveUserPrefs({
      ...DEFAULT_USER_PREFS,
      tuning: 'drop_d',
      profile: 'intermediate_advanced',
      labelMode: 'fingers',
      liveCapo: 3,
      studioCapoChoice: 2,
      liveVocabMode: 'standard',
      studioVocabMode: 'simple',
      detectionMode: 'streaming',
      slashTwoStage: true,
      slashStreaming: false,
    });

    const reloaded = loadUserPrefs();
    expect(reloaded.tuning).toBe('drop_d');
    expect(reloaded.profile).toBe('intermediate_advanced');
    expect(reloaded.labelMode).toBe('fingers');
    expect(reloaded.liveCapo).toBe(3);
    expect(reloaded.studioCapoChoice).toBe(2);
    expect(reloaded.liveVocabMode).toBe('standard');
    expect(reloaded.studioVocabMode).toBe('simple');
    expect(reloaded.detectionMode).toBe('streaming');
    expect(reloaded.slashTwoStage).toBe(true);
    expect(reloaded.slashStreaming).toBe(false);
  });

  it('recovers safely from corrupt JSON, invalid enums, out-of-range capos, and blocked localStorage', () => {
    window.localStorage.setItem(USER_PREFS_STORAGE_KEY, '{bad json');
    expect(loadUserPrefs()).toEqual(DEFAULT_USER_PREFS);

    const sanitized = sanitizeUserPrefs({
      tuning: 'invalid_tuning',
      profile: 'expert',
      labelMode: 'tabs',
      liveCapo: 99,
      studioCapoChoice: -5,
      liveVocabMode: 'ultra',
      studioVocabMode: 123,
      detectionMode: 'hsmm',
      slashTwoStage: 'yes',
      slashStreaming: null,
    });
    expect(sanitized.tuning).toBe('eadgbe');
    expect(sanitized.profile).toBe('beginner');
    expect(sanitized.labelMode).toBe('notes');
    expect(sanitized.liveCapo).toBe(7);
    expect(sanitized.studioCapoChoice).toBe(0);
    expect(sanitized.liveVocabMode).toBe('simple');
    expect(sanitized.studioVocabMode).toBe('pro');
    expect(sanitized.detectionMode).toBe('two_stage');
    expect(sanitized.slashTwoStage).toBe(false);
    expect(sanitized.slashStreaming).toBe(true);

    const getSpy = vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('SecurityError');
    });
    const setSpy = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('QuotaExceededError');
    });
    try {
      expect(loadUserPrefs()).toEqual(DEFAULT_USER_PREFS);
      expect(() => saveUserPrefs(DEFAULT_USER_PREFS)).not.toThrow();
    } finally {
      getSpy.mockRestore();
      setSpy.mockRestore();
    }
  });
});

describe('RFC-0015 (S10) — Dominant-Channel Stereo-to-Mono Guard in audioDecode', () => {
  function makeMockStereoBuffer(left: Float32Array, right: Float32Array): AudioBuffer {
    return {
      numberOfChannels: 2,
      length: left.length,
      sampleRate: 48000,
      duration: left.length / 48000,
      getChannelData: (ch: number) => (ch === 0 ? left : right),
    } as unknown as AudioBuffer;
  }

  it('selects dominant channel verbatim without -6 dB loss when secondary channel is silent', () => {
    const ch0 = new Float32Array([0.5, -0.5, 0.25, -0.25]);
    const ch1 = new Float32Array([0.001, -0.001, 0.0, 0.0]);
    const mixed = mixAudioBufferToMono(makeMockStereoBuffer(ch0, ch1));
    expect(Array.from(mixed)).toEqual(Array.from(ch0));
  });

  it('averages both channels normally for genuine stereo recordings', () => {
    const ch0 = new Float32Array([0.4, -0.4, 0.2, -0.2]);
    const ch1 = new Float32Array([0.2, -0.2, 0.4, -0.4]);
    const mixed = mixAudioBufferToMono(makeMockStereoBuffer(ch0, ch1));
    expect(mixed[0]).toBeCloseTo(0.3, 5);
    expect(mixed[1]).toBeCloseTo(-0.3, 5);
    expect(mixed[2]).toBeCloseTo(0.3, 5);
    expect(mixed[3]).toBeCloseTo(-0.3, 5);
  });
});
