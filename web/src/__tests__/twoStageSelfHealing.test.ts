import { describe, expect, it } from 'vitest';
import {
  buildDiagTraceJson,
  DEFAULT_DIAG_MAX_EVENTS,
  pushDiagEvent,
  rejectHintKey,
  resolveSlashEnabled,
  shouldAcceptLiveUpdate,
  shouldPushVerifiedTile,
  type DiagnosticTraceEvent,
  type LiveDiagEvent,
} from '../lib/twoStageDiagnostics';
import type { LiveChordUpdate } from '../types/fretcraft';

function makeMockLiveUpdate(overrides: Partial<LiveChordUpdate> = {}): LiveChordUpdate {
  return {
    frameIndex: 10,
    timestampSec: 0.464,
    tentativeState: 0,
    tentativeBass: null,
    tentativeSymbol: 'C',
    tentativeHarte: 'C:maj',
    tentativeConfidence: 0.92,
    top2State: 1,
    top2Bass: null,
    top2Symbol: 'Am',
    top2Confidence: 0.04,
    committed: {
      frameIndex: 10,
      state: 0,
      bass: null,
      symbol: 'C',
      harte: 'C:maj',
    },
    voicing: null,
    tuningCents: 0,
    tuningConfidence: 0.9,
    tuningActive: true,
    soloLikely: false,
    gateOpen: true,
    rmsDb: -19,
    agcGainDb: 0,
    harmonicityScore: 1.7,
    spectralFlatness: 0.12,
    noiseFloorDb: -58,
    gateOpenDb: -44,
    stabilityPreset: 'balanced',
    stabilityEnabled: true,
    vocabMode: 'simple',
    detectionMode: 'two_stage',
    stageState: 'verified',
    newlyVerified: true,
    isLatched: true,
    verifiedConfidence: 0.91,
    chromaAgreement: 0.89,
    inChordEnergyRatio: 0.78,
    rejectedCount: 0,
    verifiedCount: 1,
    windowProgress: 1,
    lastRejectReason: 'none',
    resetGen: 1,
    verifySeq: 1,
    rejectCode: 'none',
    rejectSeq: 0,
    cycleHops: 9,
    cycleRestarts: 0,
    watchdogCount: 0,
    lastRearm: 'gate_open',
    evalCandidate: 'C',
    evalPRoot: 0.91,
    evalMargin: 0.82,
    evalConsistency: 1.0,
    evalChromaSim: 0.89,
    evalInChordEnergy: 0.78,
    evalPeakRmsDb: -19,
    polyphonyNeff: 3.1,
    transientHoldActive: false,
    confirmStreak: 0,
    smoothedMargin: 0,
    spuriousFlipCount: 0,
    suppressedFlickerCount: 0,
    dspMs: 0.4,
    inferMs: 11.2,
    rtf: 0.25,
    queueDepth: 0,
    emittedAtPerfMs: 100,
    ...overrides,
  };
}

describe('Stage 06I Self-Healing Worker/UI Sync & Diagnostics Helpers', () => {
  it('accepts worker updates under a 5000 ms cross-thread clock lag via resetGen (avoiding legacy perf skew bug)', () => {
    // Worker created 5000 ms after page -> worker performance.now() = 250 vs main performance.now() = 5250
    const mainResetPerfMs = 5250;
    const workerEmittedPerfMs = 250;
    const updateFromCurrentGen = makeMockLiveUpdate({
      resetGen: 2,
      emittedAtPerfMs: workerEmittedPerfMs,
    });
    const staleUpdateBeforeReset = makeMockLiveUpdate({
      resetGen: 1,
      emittedAtPerfMs: 99999,
    });

    // Legacy cross-thread perf predicate wrongly rejected valid post-reset updates under clock lag
    const legacyPerfAccepted = workerEmittedPerfMs >= mainResetPerfMs;
    expect(legacyPerfAccepted).toBe(false);

    // Deterministic monotonic resetGen predicate accepts current gen & rejects stale gen cleanly
    expect(shouldAcceptLiveUpdate(updateFromCurrentGen, 2)).toBe(true);
    expect(shouldAcceptLiveUpdate(staleUpdateBeforeReset, 2)).toBe(false);
  });

  it('tracks monotonic verifySeq even when TwoStageVerifier resets verifiedCount after mode switch', () => {
    // Prior session pushed up to verifySeq = 4
    const lastVerifySeq = 4;
    // User toggles two_stage -> streaming -> two_stage (verifiedCount resets to 1, but verifySeq = 5)
    const amAfterSwitch = makeMockLiveUpdate({
      verifiedCount: 1,
      verifySeq: 5,
      isLatched: true,
    });
    expect(shouldPushVerifiedTile(amAfterSwitch, lastVerifySeq)).toBe(true);
    expect(shouldPushVerifiedTile(amAfterSwitch, 5)).toBe(false);
    expect(shouldPushVerifiedTile(makeMockLiveUpdate({ verifySeq: 6, isLatched: false }), 5)).toBe(false);
  });

  it('maps reject codes to beginner hints and caps diagnostic ring to 20 formatted events', () => {
    expect(rejectHintKey('too_quiet')).toBe('live.ts.hintTooQuiet');
    expect(rejectHintKey('too_short')).toBe('live.ts.hintTooShort');
    expect(rejectHintKey('neural_uncertain')).toBe('live.ts.hintUnclear');
    expect(rejectHintKey('chroma_mismatch')).toBe('live.ts.hintUnclear');
    expect(rejectHintKey('polarity_conflict')).toBe('live.ts.hintUnclear');
    expect(rejectHintKey('none')).toBeNull();

    let ring: DiagnosticTraceEvent[] = [];
    for (let i = 0; i < 25; i++) {
      ring = pushDiagEvent(
        ring,
        makeMockLiveUpdate({
          timestampSec: i * 0.5,
          verifySeq: i + 1,
          lastRejectReason: 'x'.repeat(260),
        }),
        20
      );
    }
    expect(ring).toHaveLength(20);
    expect(ring[0].verifySeq).toBe(6);
    expect(ring[19].verifySeq).toBe(25);
    expect(ring[19].rejectDetail.length).toBeLessThanOrEqual(200);

    const serialized = buildDiagTraceJson({
      detectionMode: 'two_stage',
      vocabMode: 'simple',
      events: ring,
    });
    const parsed = JSON.parse(serialized) as { eventCount: number; events: DiagnosticTraceEvent[] };
    expect(parsed.eventCount).toBe(20);
    expect(parsed.events[0]).toHaveProperty('resetGen');
    expect(parsed.events[0]).toHaveProperty('chromaSim');
  });

  it('decouples slash toggle per detection mode and forces false in Simple vocab (RFC-0012)', () => {
    const defaults = { twoStage: false, streaming: true };
    // Simple always forces slash OFF regardless of detection mode or saved toggles
    expect(resolveSlashEnabled('two_stage', 'simple', { twoStage: true, streaming: true })).toBe(false);
    expect(resolveSlashEnabled('streaming', 'simple', { twoStage: true, streaming: true })).toBe(false);
    // Two-stage defaults to slash OFF in Standard and Pro
    expect(resolveSlashEnabled('two_stage', 'standard', defaults)).toBe(false);
    expect(resolveSlashEnabled('two_stage', 'pro', defaults)).toBe(false);
    // Streaming preserves slash ON in Standard and Pro by default
    expect(resolveSlashEnabled('streaming', 'standard', defaults)).toBe(true);
    expect(resolveSlashEnabled('streaming', 'pro', defaults)).toBe(true);
    // Independent per-mode overrides work cleanly
    expect(resolveSlashEnabled('two_stage', 'pro', { twoStage: true, streaming: false })).toBe(true);
    expect(resolveSlashEnabled('streaming', 'pro', { twoStage: true, streaming: false })).toBe(false);
  });

  it('retains latchedSymbol, evalCandidate, evalLlrMargin, evalPeakRmsDb, and agcGainDb on verified and rejected events', () => {
    let ring: LiveDiagEvent[] = [];

    // Verified event (e.g. triad_fallback where lastRejectReason is reset to 'none')
    ring = pushDiagEvent(
      ring,
      makeMockLiveUpdate({
        timestampSec: 355.219,
        stageState: 'verified',
        newlyVerified: true,
        isLatched: true,
        committed: {
          frameIndex: 42,
          state: 9 * 11 + 1,
          bass: null,
          symbol: 'Am',
          harte: 'A:min',
        },
        evalCandidate: 'Am',
        evalLlrMargin: 0.5312,
        evalPeakRmsDb: -24.6,
        evalFusedPost: 0.9971,
        agcGainDb: 6.25,
        rmsDb: -38.4,
        rejectCode: 'none',
        lastRejectReason: 'none',
        qualityPath: 'triad_fallback',
      })
    );

    // Rejected event (e.g. chroma_mismatch with negative LLR margin and active Pre-AGC boost)
    ring = pushDiagEvent(
      ring,
      makeMockLiveUpdate({
        timestampSec: 349.414,
        stageState: 'rejected_uncertain',
        newlyVerified: false,
        isLatched: false,
        committed: {
          frameIndex: 43,
          state: 132,
          bass: null,
          symbol: 'N',
          harte: 'N',
        },
        evalCandidate: 'F7',
        evalLlrMargin: -0.403,
        evalPeakRmsDb: -42.3,
        evalFusedPost: 0.874,
        agcGainDb: 14.5,
        rmsDb: -55.6,
        rejectCode: 'chroma_mismatch',
        lastRejectReason: 'cand=F7 llr=-0.403',
        qualityPath: 'acoustic_rescue',
      })
    );

    // Missing optional inputs default cleanly without throwing or producing NaN
    ring = pushDiagEvent(
      ring,
      makeMockLiveUpdate({
        committed: null,
        evalCandidate: undefined,
        evalLlrMargin: undefined,
        evalPeakRmsDb: undefined,
        agcGainDb: 0,
      })
    );

    expect(ring).toHaveLength(3);

    expect(ring[0]).toMatchObject({
      stageState: 'verified',
      latchedSymbol: 'Am',
      evalCandidate: 'Am',
      evalLlrMargin: 0.5312,
      evalPeakRmsDb: -24.6,
      agcGainDb: 6.25,
      fusedPost: 0.9971,
      qualityPath: 'triad_fallback',
    });

    expect(ring[1]).toMatchObject({
      stageState: 'rejected_uncertain',
      latchedSymbol: 'N',
      evalCandidate: 'F7',
      evalLlrMargin: -0.403,
      evalPeakRmsDb: -42.3,
      agcGainDb: 14.5,
      lastRejectReason: 'chroma_mismatch',
    });

    expect(ring[2]).toMatchObject({
      latchedSymbol: 'N',
      evalCandidate: 'N',
      evalLlrMargin: 0,
      evalPeakRmsDb: -96,
      agcGainDb: 0,
    });

    const parsed = JSON.parse(
      buildDiagTraceJson({
        detectionMode: 'two_stage',
        vocabMode: 'pro',
        events: ring,
      })
    ) as { schema: string; eventCount: number; events: LiveDiagEvent[] };
    expect(parsed.schema).toBe('fretcraft.live_diag.v1');
    expect(parsed.eventCount).toBe(3);
    expect(parsed.events[0].latchedSymbol).toBe('Am');
    expect(parsed.events[1].evalLlrMargin).toBe(-0.403);
  });

  it('retains up to 200 events by default and truncates oldest beyond 200', () => {
    expect(DEFAULT_DIAG_MAX_EVENTS).toBe(200);

    let ring: DiagnosticTraceEvent[] = [];
    for (let i = 0; i < 200; i++) {
      ring = pushDiagEvent(
        ring,
        makeMockLiveUpdate({
          timestampSec: i * 0.25,
          verifySeq: i + 1,
          evalLlrMargin: 0.25,
          evalPeakRmsDb: -20.5,
          agcGainDb: 3.5,
        })
      );
    }
    expect(ring).toHaveLength(200);
    expect(ring[0].verifySeq).toBe(1);
    expect(ring[199].verifySeq).toBe(200);

    for (let i = 200; i < 225; i++) {
      ring = pushDiagEvent(
        ring,
        makeMockLiveUpdate({
          timestampSec: i * 0.25,
          verifySeq: i + 1,
        })
      );
    }
    expect(ring).toHaveLength(200);
    expect(ring[0].verifySeq).toBe(26);
    expect(ring[199].verifySeq).toBe(225);

    const parsed = JSON.parse(
      buildDiagTraceJson({
        detectionMode: 'two_stage',
        vocabMode: 'pro',
        events: ring,
      })
    ) as { schema: string; eventCount: number; events: DiagnosticTraceEvent[] };
    expect(parsed.schema).toBe('fretcraft.live_diag.v1');
    expect(parsed.eventCount).toBe(200);
    expect(parsed.events[0].verifySeq).toBe(26);
    expect(parsed.events[199].verifySeq).toBe(225);
  });
});
