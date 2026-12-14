import type { LiveDetectionModeId, VoicingData } from '../types/fretcraft';

export interface RecentChordEntry {
  symbol: string;
  harte: string;
  state: number | null;
  bass: number | null;
  voicing: VoicingData | null;
  verifiedConfidence?: number;
  chromaAgreement?: number;
}

export interface DeduplicateHistoryResult {
  next: RecentChordEntry[];
  activeIndex: number;
  wasDuplicate: boolean;
}

/**
 * Inserts a verified/detected chord into the rolling 4-tile history strip while suppressing
 * consecutive duplicates (`C -> C` updates voicing/confidence in-place without pushing a second tile).
 */
export function pushDeduplicatedHistory(
  history: RecentChordEntry[],
  entry: RecentChordEntry,
  maxLen = 4
): DeduplicateHistoryResult {
  if (!entry.symbol || entry.symbol === 'N' || entry.symbol === '—') {
    return {
      next: history,
      activeIndex: history.length - 1,
      wasDuplicate: false,
    };
  }
  const last = history[history.length - 1];
  if (last && last.symbol === entry.symbol) {
    const next = [...history];
    next[next.length - 1] = {
      ...last,
      ...entry,
      voicing: entry.voicing ?? last.voicing,
    };
    return {
      next,
      activeIndex: next.length - 1,
      wasDuplicate: true,
    };
  }
  const next = [...history.slice(-(maxLen - 1)), entry];
  return {
    next,
    activeIndex: next.length - 1,
    wasDuplicate: false,
  };
}

export interface ConfidenceAltDisplay {
  showAlt: boolean;
  altSymbol: string;
  barPercent: number;
  isWaiting: boolean;
}

/**
 * Formats confidence bar & `Alternatif:` hint cleanly so `N / Hening` NEVER renders a
 * confusing `Alternatif: D#` with `100%` confidence (`P(N) == 1.0`).
 */
export function formatConfidenceAndAltDisplay(params: {
  micActive: boolean;
  detectionMode: LiveDetectionModeId;
  tentativeSymbol: string;
  tentativeConfidence: number;
  top2Symbol: string;
  gateOpen: boolean;
  isLatched?: boolean;
  verifiedConfidence?: number;
}): ConfidenceAltDisplay {
  const {
    micActive,
    detectionMode,
    tentativeSymbol,
    tentativeConfidence,
    top2Symbol,
    gateOpen,
    isLatched = false,
    verifiedConfidence = 0,
  } = params;

  if (!micActive) {
    return { showAlt: false, altSymbol: '', barPercent: 0, isWaiting: true };
  }

  const isSilentTentative = tentativeSymbol === 'N' || tentativeSymbol === '—' || !gateOpen;

  if (detectionMode === 'two_stage') {
    if (isSilentTentative) {
      return {
        showAlt: false,
        altSymbol: '',
        barPercent: isLatched ? Math.round(Math.max(0, Math.min(1, verifiedConfidence)) * 100) : 0,
        isWaiting: !isLatched,
      };
    }
    const showAlt =
      Boolean(top2Symbol) &&
      top2Symbol !== 'N' &&
      top2Symbol !== '—' &&
      top2Symbol !== tentativeSymbol;
    const rawConf = isLatched ? verifiedConfidence : tentativeConfidence;
    return {
      showAlt,
      altSymbol: showAlt ? top2Symbol : '',
      barPercent: Math.round(Math.max(0, Math.min(1, rawConf)) * 100),
      isWaiting: false,
    };
  }

  // Streaming mode: strictly mask `Alternatif` and clamp bar to 0% whenever active status is `N`
  if (isSilentTentative) {
    return { showAlt: false, altSymbol: '', barPercent: 0, isWaiting: true };
  }

  const showAlt =
    Boolean(top2Symbol) &&
    top2Symbol !== 'N' &&
    top2Symbol !== '—' &&
    top2Symbol !== tentativeSymbol;
  return {
    showAlt,
    altSymbol: showAlt ? top2Symbol : '',
    barPercent: Math.round(Math.max(0, Math.min(1, tentativeConfidence)) * 100),
    isWaiting: false,
  };
}
