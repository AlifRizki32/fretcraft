import type { TranslationKey } from '../i18n/translations';
import type {
  LiveChordUpdate,
  LiveDetectionModeId,
  LiveVocabModeId,
} from '../types/fretcraft';

export interface DiagnosticTraceEvent {
  t: number;
  stageState: string;
  lastRejectReason: string;
  rejectDetail: string;
  pRoot: number;
  margin: number;
  chromaSim: number;
  inChordEnergy: number;
  gateOpen: boolean;
  rmsDb: number;
  resetGen: number;
  verifySeq: number;
  cycleHops: number;
  verifyPath?: string;
  qualityPath?: string;
  fusedPost?: number;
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

export function pushDiagEvent(
  ring: DiagnosticTraceEvent[],
  update: LiveChordUpdate,
  max = 20
): DiagnosticTraceEvent[] {
  const detail = String(update.lastRejectReason ?? 'none').slice(0, 200);
  const ev: DiagnosticTraceEvent = {
    t: Number((update.timestampSec ?? 0).toFixed(3)),
    stageState: update.stageState ?? 'idle',
    lastRejectReason: update.rejectCode ?? 'none',
    rejectDetail: detail,
    pRoot: Number((update.evalPRoot ?? update.verifiedConfidence ?? 0).toFixed(3)),
    margin: Number((update.evalMargin ?? 0).toFixed(3)),
    chromaSim: Number((update.evalChromaSim ?? update.chromaAgreement ?? 0).toFixed(3)),
    inChordEnergy: Number((update.evalInChordEnergy ?? update.inChordEnergyRatio ?? 0).toFixed(3)),
    gateOpen: Boolean(update.gateOpen),
    rmsDb: Number((update.rmsDb ?? -120).toFixed(1)),
    resetGen: update.resetGen ?? 0,
    verifySeq: update.verifySeq ?? 0,
    cycleHops: update.cycleHops ?? 0,
    verifyPath: update.verifyPath ?? 'none',
    qualityPath: update.qualityPath ?? 'none',
    ...(update.evalFusedPost !== undefined
      ? { fusedPost: Number(update.evalFusedPost.toFixed(4)) }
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
