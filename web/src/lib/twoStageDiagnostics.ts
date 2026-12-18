import type { TranslationKey } from '../i18n/translations';
import type {
  LiveChordUpdate,
  LiveDetectionModeId,
  LiveVocabModeId,
} from '../types/fretcraft';

export const DEFAULT_DIAG_MAX_EVENTS = 200;

export interface DiagnosticTraceEvent {
  t: number;
  stageState: string;
  latchedSymbol: string;
  evalCandidate: string;
  lastRejectReason: string;
  rejectDetail: string;
  pRoot: number;
  margin: number;
  chromaSim: number;
  inChordEnergy: number;
  evalLlrMargin: number;
  evalPeakRmsDb: number;
  agcGainDb: number;
  gateOpen: boolean;
  rmsDb: number;
  resetGen: number;
  verifySeq: number;
  cycleHops: number;
  verifyPath?: string;
  qualityPath?: string;
  fusedPost?: number;
}

export type LiveDiagEvent = DiagnosticTraceEvent;

export interface LiveDiagEventOverrides {
  latchedSymbol?: string;
  evalCandidate?: string;
  evalLlrMargin?: number;
  evalPeakRmsDb?: number;
  agcGainDb?: number;
}

export function resolveSlashEnabled(
  detectionMode: LiveDetectionModeId,
  vocabMode: LiveVocabModeId,
  perModeState: { twoStage: boolean; streaming: boolean }
): boolean {
  if (vocabMode === 'simple') {
    return false;
  }
  return detectionMode === 'two_stage' ? perModeState.twoStage : perModeState.streaming;
}

export function shouldAcceptLiveUpdate(
  update: Pick<LiveChordUpdate, 'resetGen'>,
  currentResetGen: number
): boolean {
  return (update.resetGen ?? 0) >= currentResetGen;
}

export function shouldPushVerifiedTile(
  update: Pick<LiveChordUpdate, 'verifySeq' | 'isLatched'> | null | undefined,
  lastVerifySeq: number
): boolean {
  return Boolean(update && update.isLatched && (update.verifySeq ?? 0) > lastVerifySeq);
}

export function rejectHintKey(code: string | undefined): TranslationKey | null {
  switch (code) {
    case 'too_quiet':
      return 'live.ts.hintTooQuiet';
    case 'too_short':
      return 'live.ts.hintTooShort';
    case 'neural_uncertain':
    case 'chroma_mismatch':
    case 'polarity_conflict':
      return 'live.ts.hintUnclear';
    default:
      return null;
  }
}

function roundFinite(value: number | undefined, fallback: number, digits: number): number {
  const num = typeof value === 'number' && Number.isFinite(value) ? value : fallback;
  const rounded = Number(num.toFixed(digits));
  return rounded === 0 ? 0 : rounded;
}

export function pushDiagEvent(
  ring: DiagnosticTraceEvent[],
  update: LiveChordUpdate,
  max = DEFAULT_DIAG_MAX_EVENTS,
  overrides?: LiveDiagEventOverrides
): DiagnosticTraceEvent[] {
  const detail = String(update.lastRejectReason ?? 'none').slice(0, 200);
  const ev: DiagnosticTraceEvent = {
    t: roundFinite(update.timestampSec, 0, 3),
    stageState: update.stageState ?? 'idle',
    latchedSymbol: overrides?.latchedSymbol ?? update.committed?.symbol ?? 'N',
    evalCandidate: overrides?.evalCandidate ?? update.evalCandidate ?? 'N',
    lastRejectReason: update.rejectCode ?? 'none',
    rejectDetail: detail,
    pRoot: roundFinite(update.evalPRoot ?? update.verifiedConfidence, 0, 3),
    margin: roundFinite(update.evalMargin, 0, 3),
    chromaSim: roundFinite(update.evalChromaSim ?? update.chromaAgreement, 0, 3),
    inChordEnergy: roundFinite(update.evalInChordEnergy ?? update.inChordEnergyRatio, 0, 3),
    evalLlrMargin: roundFinite(overrides?.evalLlrMargin ?? update.evalLlrMargin, 0, 4),
    evalPeakRmsDb: roundFinite(overrides?.evalPeakRmsDb ?? update.evalPeakRmsDb, -96, 1),
    agcGainDb: roundFinite(overrides?.agcGainDb ?? update.agcGainDb, 0, 2),
    gateOpen: Boolean(update.gateOpen),
    rmsDb: roundFinite(update.rmsDb, -120, 1),
    resetGen: update.resetGen ?? 0,
    verifySeq: update.verifySeq ?? 0,
    cycleHops: update.cycleHops ?? 0,
    verifyPath: update.verifyPath ?? 'none',
    qualityPath: update.qualityPath ?? 'none',
    ...(update.evalFusedPost !== undefined
      ? { fusedPost: roundFinite(update.evalFusedPost, 0, 4) }
      : {}),
  };
  const next = [...ring, ev];
  if (next.length > max) {
    return next.slice(next.length - max);
  }
  return next;
}

export function buildDiagTraceJson(args: {
  detectionMode: LiveDetectionModeId;
  vocabMode: LiveVocabModeId;
  events: DiagnosticTraceEvent[];
}): string {
  return JSON.stringify(
    {
      schema: 'fretcraft.live_diag.v1',
      detectionMode: args.detectionMode,
      vocabMode: args.vocabMode,
      eventCount: args.events.length,
      events: args.events,
    },
    null,
    2
  );
}
