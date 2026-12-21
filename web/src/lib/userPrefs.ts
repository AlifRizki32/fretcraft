import type {
  FretLabelMode,
  LiveDetectionModeId,
  LiveVocabModeId,
  OptimizationProfileId,
  StudioVocabModeId,
  TuningId,
} from '../types/fretcraft';

export const USER_PREFS_STORAGE_KEY = 'fretcraft.prefs.v1' as const;

export interface FretCraftUserPrefs {
  // Shared guitarist instrument preferences (synced across Live Mic & File Studio)
  tuning: TuningId;
  profile: OptimizationProfileId;
  labelMode: FretLabelMode;
  // Mode-scoped preferences (intentionally isolated between Live Mic & File Studio)
  liveCapo: number;
  studioCapoChoice: number | 'auto';
  liveVocabMode: LiveVocabModeId;
  studioVocabMode: StudioVocabModeId;
  detectionMode: LiveDetectionModeId;
  slashTwoStage: boolean;
  slashStreaming: boolean;
}

export const DEFAULT_USER_PREFS: Readonly<FretCraftUserPrefs> = {
  tuning: 'eadgbe',
  profile: 'beginner',
  labelMode: 'notes',
  liveCapo: 0,
  studioCapoChoice: 'auto',
  liveVocabMode: 'simple',
  studioVocabMode: 'pro',
  detectionMode: 'two_stage',
  slashTwoStage: false,
  slashStreaming: true,
};

const VALID_TUNINGS = new Set<TuningId>(['eadgbe', 'drop_d', 'eb_standard', 'dadgad', 'open_g']);
const VALID_PROFILES = new Set<OptimizationProfileId>(['beginner', 'intermediate_advanced']);
const VALID_LABEL_MODES = new Set<FretLabelMode>(['notes', 'fingers', 'intervals']);
const VALID_VOCABS = new Set<LiveVocabModeId>(['simple', 'standard', 'pro']);
const VALID_DETECTION_MODES = new Set<LiveDetectionModeId>(['two_stage', 'streaming']);

function clampCapo(value: unknown, fallback: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return fallback;
  const rounded = Math.round(value);
  return Math.max(0, Math.min(7, rounded));
}

function sanitizeStudioCapo(value: unknown, fallback: number | 'auto'): number | 'auto' {
  if (value === 'auto') return 'auto';
  if (typeof value === 'number' && Number.isFinite(value)) {
    return clampCapo(value, 0);
  }
  return fallback;
}

export function sanitizeUserPrefs(raw: unknown): FretCraftUserPrefs {
  if (!raw || typeof raw !== 'object') {
    return { ...DEFAULT_USER_PREFS };
  }
  const obj = raw as Record<string, unknown>;
  return {
    tuning: VALID_TUNINGS.has(obj.tuning as TuningId)
      ? (obj.tuning as TuningId)
      : DEFAULT_USER_PREFS.tuning,
    profile: VALID_PROFILES.has(obj.profile as OptimizationProfileId)
      ? (obj.profile as OptimizationProfileId)
      : DEFAULT_USER_PREFS.profile,
    labelMode: VALID_LABEL_MODES.has(obj.labelMode as FretLabelMode)
      ? (obj.labelMode as FretLabelMode)
      : DEFAULT_USER_PREFS.labelMode,
    liveCapo: clampCapo(obj.liveCapo, DEFAULT_USER_PREFS.liveCapo),
    studioCapoChoice: sanitizeStudioCapo(
      obj.studioCapoChoice,
      DEFAULT_USER_PREFS.studioCapoChoice
    ),
    liveVocabMode: VALID_VOCABS.has(obj.liveVocabMode as LiveVocabModeId)
      ? (obj.liveVocabMode as LiveVocabModeId)
      : DEFAULT_USER_PREFS.liveVocabMode,
    studioVocabMode: VALID_VOCABS.has(obj.studioVocabMode as StudioVocabModeId)
      ? (obj.studioVocabMode as StudioVocabModeId)
      : DEFAULT_USER_PREFS.studioVocabMode,
    detectionMode: VALID_DETECTION_MODES.has(obj.detectionMode as LiveDetectionModeId)
      ? (obj.detectionMode as LiveDetectionModeId)
      : DEFAULT_USER_PREFS.detectionMode,
    slashTwoStage:
      typeof obj.slashTwoStage === 'boolean'
        ? obj.slashTwoStage
        : DEFAULT_USER_PREFS.slashTwoStage,
    slashStreaming:
      typeof obj.slashStreaming === 'boolean'
        ? obj.slashStreaming
        : DEFAULT_USER_PREFS.slashStreaming,
  };
}

export function loadUserPrefs(): FretCraftUserPrefs {
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return { ...DEFAULT_USER_PREFS };
    }
    const raw = window.localStorage.getItem(USER_PREFS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_USER_PREFS };
    return sanitizeUserPrefs(JSON.parse(raw));
  } catch {
    return { ...DEFAULT_USER_PREFS };
  }
}

export function saveUserPrefs(next: FretCraftUserPrefs): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    window.localStorage.setItem(USER_PREFS_STORAGE_KEY, JSON.stringify(sanitizeUserPrefs(next)));
  } catch {
    // Ignore storage quota or private-browsing denial silently
  }
}
