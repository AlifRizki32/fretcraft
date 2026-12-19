import { describe, expect, it, vi } from 'vitest';
import { translate } from '../i18n/translations';
import { buildJsonExport } from '../lib/exporters';
import {
  buildStudioAnalysisResult,
  DEFAULT_STUDIO_VOCAB_MODE,
  flattenRawLogCqtFrames,
  redecodeCachedStudioSong,
  STUDIO_VOCAB_MODES,
  type RawStudioDecodeResult,
  type StudioPass1Cache,
  type StudioVoicingSolveFn,
} from '../lib/studioDecodeState';
import type { AutoCapoSummary, StudioVocabModeId, VoicingData } from '../types/fretcraft';

function makeDummyVoicing(state: number, tuning = 'eadgbe', capo = 0): VoicingData {
  return {
    state,
    tuning,
    capo,
    frets: [-1, 3, 2, 0, 1, 0],
    fingers: [0, 3, 2, 0, 1, 0],
    barre: 'none',
    is_open_anchor: true,
    span_mm: 52.4,
    cost_total: 1.25,
  };
}

function makeDummySolveVoicings(): StudioVoicingSolveFn {
  return (segSpecs, tuning, _profile, capoChoice) => {
    const activeCapo = typeof capoChoice === 'number' ? capoChoice : 0;
    const autoCapo: AutoCapoSummary = {
      bestCapo: 0,
      bestObjective: 1.25,
      capoObjectives: Array.from({ length: 8 }, (_, capo) => ({
        capo,
        objective: 1.25 + capo * 0.5,
      })),
      bestVoicings: segSpecs
        .filter((s) => s.state < 132)
        .map((s) => makeDummyVoicing(s.state, tuning, 0)),
    };
    return {
      activeCapo,
      totalCost: segSpecs.filter((s) => s.state < 132).length * 1.25,
      voicings: segSpecs.map((s) =>
        s.state < 132 ? makeDummyVoicing(s.state, tuning, activeCapo) : null
      ),
      autoCapo,
    };
  };
}

function makeCache(numFrames = 80): StudioPass1Cache {
  const chordLpFlat = new Float32Array(numFrames * 133).fill(-4.8);
  const bassLpFlat = new Float32Array(numFrames * 13).fill(-2.5);
  const boundaryProbs = new Float32Array(numFrames).fill(0.05);
  boundaryProbs[40] = 0.92;
  const rawLogCqtFlat = new Float32Array(numFrames * 144).fill(0.25);

  return {
    fileName: 'progression_test.wav',
    durationSec: (numFrames * 1024) / 22050,
    sampleRateHz: 44100,
    numFrames,
    meanTuningCents: -1.4,
    hopSec: 1024 / 22050,
    chordLpFlat,
    bassLpFlat,
    boundaryProbs,
    rawLogCqtFlat,
    dspMs: 18.2,
    inferMs: 240.5,
    tuning: 'eadgbe',
    profile: 'beginner',
    capo: 'auto',
    vocabMode: DEFAULT_STUDIO_VOCAB_MODE,
  };
}

describe('Stage 06O File Studio Song Decoder Wiring & Fast Vocab-Tier Re-Decode', () => {
  it('defaults to Pro vocab tier and exposes complete bilingual ID/EN vocab strings', () => {
    expect(DEFAULT_STUDIO_VOCAB_MODE).toBe('pro');
    expect(STUDIO_VOCAB_MODES).toEqual(['simple', 'standard', 'pro']);

    const keys = [
      'studio.vocabLabel',
      'studio.vocabSimple',
      'studio.vocabStandard',
      'studio.vocabPro',
      'studio.vocabSimpleHint',
      'studio.vocabStandardHint',
      'studio.vocabProHint',
    ] as const;

    for (const key of keys) {
      expect(translate('id', key).trim().length).toBeGreaterThan(0);
      expect(translate('en', key).trim().length).toBeGreaterThan(0);
    }
    expect(translate('id', 'studio.vocabSimple')).toBe('Dasar');
    expect(translate('id', 'studio.vocabStandard')).toBe('Standar');
    expect(translate('id', 'studio.vocabPro')).toBe('Lengkap');
    expect(translate('en', 'studio.vocabSimple')).toBe('Simple');
    expect(translate('en', 'studio.vocabStandard')).toBe('Standard');
    expect(translate('en', 'studio.vocabPro')).toBe('Pro');
  });

  it('flattens per-frame 144-bin raw log1p CQT buffers into a contiguous T*144 Float32Array', () => {
    const f0 = new Float32Array(144).fill(0.1);
    const f1 = new Float32Array(144).fill(0.9);
    f0[12] = 1.25;
    f1[143] = 2.5;

    const flat = flattenRawLogCqtFrames([f0, f1]);
    expect(flat.length).toBe(288);
    expect(flat[0]).toBeCloseTo(0.1, 5);
    expect(flat[12]).toBeCloseTo(1.25, 5);
    expect(flat[144]).toBeCloseTo(0.9, 5);
    expect(flat[287]).toBeCloseTo(2.5, 5);
  });

  it('wires boundaryProbs + rawLogCqtFlat into decode_studio_song_wasm and preserves export v1.2 schema', () => {
    const cache = makeCache(80);
    const decodeSpy = vi.fn(
      (
        _lp: Float32Array,
        _bp: Float32Array,
        _bnd: Float32Array,
        _cqt: Float32Array,
        _hopSec: number,
        vocabMode: StudioVocabModeId
      ): RawStudioDecodeResult => ({
        total_score: -12.3,
        frame_states: new Array(80).fill(0),
        segments:
          vocabMode === 'simple'
            ? [
                { state: 7 * 11 + 0, start_frame: 0, duration: 40, bass: 7 }, // G
                { state: 0 * 11 + 0, start_frame: 40, duration: 40, bass: 0 }, // C
              ]
            : [
                { state: 7 * 11 + 0, start_frame: 0, duration: 40, bass: 11 }, // G/B
                { state: 0 * 11 + 3, start_frame: 40, duration: 40, bass: 0 }, // Cmaj7
              ],
      })
    );
    const stages: string[] = [];

    const result = buildStudioAnalysisResult({
      cache,
      vocabMode: 'pro',
      tuning: 'eadgbe',
      profile: 'beginner',
      capo: 'auto',
      decodeSong: decodeSpy,
      solveVoicings: makeDummySolveVoicings(),
      includePass1Timings: true,
      onStage: (s) => stages.push(s),
    });

    expect(stages).toEqual(['hsmm', 'voicing']);
    expect(decodeSpy).toHaveBeenCalledTimes(1);
    expect(decodeSpy).toHaveBeenCalledWith(
      cache.chordLpFlat,
      cache.bassLpFlat,
      cache.boundaryProbs,
      cache.rawLogCqtFlat,
      cache.hopSec,
      'pro'
    );
    expect(result.vocabMode).toBe('pro');
    expect(result.segments.map((s) => s.symbol)).toEqual(['G/B', 'Cmaj7']);
    expect(result.segments.map((s) => s.harte)).toEqual(['G:maj/3', 'C:maj7']);

    const exported = JSON.parse(
      buildJsonExport(result, {
        track: 'B',
        precision: 'int8',
        commitSha: 'a8a69a343e156ddd2557442330c398e3bf5876c1',
        license: 'MIT',
      })
    ) as { schema: string; segments: Array<{ symbol: string }> };
    expect(exported.schema).toBe('fretcraft.studio.export.v1.2');
    expect(exported.segments.map((s) => s.symbol)).toEqual(['G/B', 'Cmaj7']);
  });

  it('re-decodes cached pass-1 buffers across Simple/Standard/Pro without ONNX and throws when cache is empty', () => {
    const cache = makeCache(80);
    const decodeSpy = vi.fn(
      (
        _lp: Float32Array,
        _bp: Float32Array,
        _bnd: Float32Array,
        _cqt: Float32Array,
        _hopSec: number,
        vocabMode: StudioVocabModeId
      ): RawStudioDecodeResult => {
        if (vocabMode === 'simple') {
          return {
            total_score: -9.1,
            frame_states: new Array(80).fill(6 * 11 + 1),
            segments: [
              { state: 11 * 11 + 0, start_frame: 0, duration: 40, bass: 11 }, // B
              { state: 6 * 11 + 1, start_frame: 40, duration: 40, bass: 6 }, // F#m
            ],
          };
        }
        return {
          total_score: -10.4,
          frame_states: new Array(80).fill(6 * 11 + 4),
          segments: [
            { state: 11 * 11 + 0, start_frame: 0, duration: 40, bass: 11 }, // B
            { state: 6 * 11 + 4, start_frame: 40, duration: 40, bass: 6 }, // F#m7
          ],
        };
      }
    );
    const solveSpy = vi.fn(makeDummySolveVoicings());

    let clock = 100;
    const { result: simpleRes, nextCache } = redecodeCachedStudioSong({
      cache,
      vocabMode: 'simple',
      tuning: 'drop_d',
      profile: 'intermediate_advanced',
      capo: 2,
      decodeSong: decodeSpy,
      solveVoicings: solveSpy,
      nowMs: () => {
        clock += 4;
        return clock;
      },
    });

    expect(decodeSpy).toHaveBeenCalledTimes(1);
    expect(solveSpy).toHaveBeenCalledTimes(1);
    expect(simpleRes.vocabMode).toBe('simple');
    expect(simpleRes.tuning).toBe('drop_d');
    expect(simpleRes.profile).toBe('intermediate_advanced');
    expect(simpleRes.activeCapo).toBe(2);
    expect(simpleRes.segments.map((s) => s.symbol)).toEqual(['B', 'F#m']);
    // Zero DSP / ONNX inference work on cached re-decode
    expect(simpleRes.timings.dspMs).toBe(0);
    expect(simpleRes.timings.inferMs).toBe(0);
    expect(simpleRes.timings.totalMs).toBeLessThan(20);
    expect(nextCache.vocabMode).toBe('simple');
    expect(nextCache.tuning).toBe('drop_d');

    // Subsequent switch to Standard preserves updated tuning/profile/capo from nextCache
    const { result: stdRes } = redecodeCachedStudioSong({
      cache: nextCache,
      vocabMode: 'standard',
      decodeSong: decodeSpy,
      solveVoicings: solveSpy,
    });
    expect(stdRes.vocabMode).toBe('standard');
    expect(stdRes.tuning).toBe('drop_d');
    expect(stdRes.activeCapo).toBe(2);
    expect(stdRes.segments.map((s) => s.symbol)).toEqual(['B', 'F#m7']);

    // Cleared cache fails deterministically instead of silently returning stale data
    expect(() =>
      redecodeCachedStudioSong({
        cache: null,
        vocabMode: 'simple',
        decodeSong: decodeSpy,
        solveVoicings: solveSpy,
      })
    ).toThrow(/No cached File Studio analysis/i);
  });
});
