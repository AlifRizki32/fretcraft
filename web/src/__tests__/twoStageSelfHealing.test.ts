import { describe, expect, it } from 'vitest';
import {
  buildDiagTraceJson,
  pushDiagEvent,
  rejectHintKey,
  resolveSlashEnabled,
  shouldAcceptLiveUpdate,
  shouldPushVerifiedTile,
  type DiagnosticTraceEvent,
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
});
