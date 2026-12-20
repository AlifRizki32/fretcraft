/**
 * Client-side annotation & chord-chart exporters (`.lab`, `.json`, `.txt`).
 * Runs 100% locally in-browser via Blob URLs (zero server upload).
 */

import { TUNING_META } from './chordMath';
import { analyzeChordComposition } from './chordTheory';
import type {
  ModelPrecision,
  ModelVariantId,
  StudioAnalysisResult,
  TrackId,
  VoicingData,
} from '../types/fretcraft';

export interface ExportContextMeta {
  track: TrackId;
  precision: ModelPrecision;
  commitSha: string;
  license: string;
  variant?: ModelVariantId;
  lookahead?: number;
}

function formatTimeSec(sec: number): string {
  return Math.max(0, sec).toFixed(4);
}

function formatClock(sec: number): string {
  const clamped = Math.max(0, sec);
  const m = Math.floor(clamped / 60);
  const s = clamped - m * 60;
  return `${String(m).padStart(2, '0')}:${s.toFixed(2).padStart(5, '0')}`;
}

export function formatFretsCompact(voicing: VoicingData | null): string {
  if (!voicing) return 'x-x-x-x-x-x';
  return voicing.frets.map((f) => (f < 0 ? 'x' : String(f))).join('-');
}

/**
 * Exports standard MIREX / Harte `.lab` annotation:
 * `<start_sec>\t<end_sec>\t<harte_label>`
 */
export function buildLabExport(result: StudioAnalysisResult): string {
  if (result.segments.length === 0) {
    return `${formatTimeSec(0)}\t${formatTimeSec(result.durationSec)}\tN\n`;
  }
  const lines = result.segments.map(
    (seg) => `${formatTimeSec(seg.startSec)}\t${formatTimeSec(seg.endSec)}\t${seg.harte}`
  );
  return `${lines.join('\n')}\n`;
}

/**
 * Exports full structured `.json` studio analysis (segments, Harte labels, voicings, Auto-Capo).
 */
export function buildJsonExport(
  result: StudioAnalysisResult,
  meta: ExportContextMeta
): string {
  const payload = {
    schema: 'fretcraft.studio.export.v1.2',
    generated_at: new Date().toISOString(),
    model: {
      track: meta.track,
      precision: meta.precision,
      hf_commit_sha: meta.commitSha,
      license: meta.license,
      ...(meta.variant !== undefined ? { variant: meta.variant } : {}),
      ...(meta.lookahead !== undefined ? { lookahead: meta.lookahead } : {}),
    },
    audio: {
      file_name: result.fileName,
      duration_sec: Number(result.durationSec.toFixed(4)),
      sample_rate_hz: result.sampleRateHz,
      num_frames: result.numFrames,
      mean_tuning_cents: Number(result.meanTuningCents.toFixed(2)),
    },
    guitar: {
      tuning: result.tuning,
      tuning_label: TUNING_META[result.tuning].label,
      profile: result.profile,
      active_capo: result.activeCapo,
      recommended_auto_capo: result.autoCapo.bestCapo,
      total_voicing_cost: Number(result.totalVoicingCost.toFixed(4)),
      capo_objectives: result.autoCapo.capoObjectives.map((c) => ({
        capo: c.capo,
        objective: Number(c.objective.toFixed(4)),
      })),
    },
    segments: result.segments.map((seg) => {
      const comp = analyzeChordComposition(seg.harte, seg.state, seg.bass);
      return {
        index: seg.index,
        start_sec: Number(seg.startSec.toFixed(4)),
        end_sec: Number(seg.endSec.toFixed(4)),
        duration_frames: seg.durationFrames,
        state: seg.state,
        bass: seg.bass,
        symbol: seg.symbol,
        harte: seg.harte,
        formula: comp.formula,
        notes: comp.tones.map((t) => t.note),
        intervals: comp.tones.map((t) => t.interval),
        voicing: seg.voicing
          ? {
              frets: seg.voicing.frets,
              fingers: seg.voicing.fingers,
              capo: seg.voicing.capo,
              barre: seg.voicing.barre,
              is_open_anchor: seg.voicing.is_open_anchor,
              span_mm: Number(seg.voicing.span_mm.toFixed(2)),
              cost_total: Number(seg.voicing.cost_total.toFixed(4)),
            }
          : null,
      };
    }),
  };
  return `${JSON.stringify(payload, null, 2)}\n`;
}

/**
 * Exports human-readable guitar chord chart `.txt` with timestamps, chords, capo, and fret shapes.
 */
export function buildTxtChordChartExport(
  result: StudioAnalysisResult,
  meta: ExportContextMeta
): string {
  const tuningInfo = TUNING_META[result.tuning];
  const header = [
    '====================================================================',
    `FretCraft Studio v1.2 — Guitar Chord & Voicing Chart`,
    '====================================================================',
    `Track File   : ${result.fileName}`,
    `Duration     : ${formatClock(result.durationSec)} (${result.durationSec.toFixed(2)} s)`,
    `Tuning       : ${tuningInfo.label} [${tuningInfo.notes.join(' ')}]`,
    `Capo         : Fret ${result.activeCapo} (Auto-Capo Best: Fret ${result.autoCapo.bestCapo})`,
    `DP Profile   : ${result.profile === 'beginner' ? 'Beginner (Hybrid Sum+Minimax)' : 'Intermediate/Advanced (Sum-Cost)'}`,
    `Detune Est.  : ${result.meanTuningCents >= 0 ? '+' : ''}${result.meanTuningCents.toFixed(1)} cents`,
    `Model        : Track ${meta.track} (${meta.precision.toUpperCase()}, ${meta.license}) @ ${meta.commitSha.slice(0, 10)}${meta.variant ? ` · ${meta.variant}${meta.lookahead !== undefined ? ` (L_a=${meta.lookahead})` : ''}` : ''}`,
    '--------------------------------------------------------------------',
    '  TIME RANGE            CHORD       HARTE           TONES            FRETS (6->1)',
    '--------------------------------------------------------------------',
  ];

  const rows = result.segments.map((seg) => {
    const comp = analyzeChordComposition(seg.harte, seg.state, seg.bass);
    const timeCol = `${formatClock(seg.startSec)} - ${formatClock(seg.endSec)}`.padEnd(20, ' ');
    const symCol = seg.symbol.padEnd(11, ' ');
    const harteCol = seg.harte.padEnd(15, ' ');
    const tonesCol = (comp.isNoChord ? '—' : comp.tones.map((t) => t.note).join(' ')).padEnd(16, ' ');
    const fretsCol = seg.symbol === 'N' ? '—' : formatFretsCompact(seg.voicing);
    return `  ${timeCol}  ${symCol} ${harteCol} ${tonesCol} ${fretsCol}`;
  });

  return `${[...header, ...rows, '===================================================================='].join('\n')}\n`;
}

export function sanitizeBaseFilename(fileName: string): string {
  const stripped = fileName.replace(/\.[^.]+$/, '');
  const clean = stripped.replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/^_+|_+$/g, '');
  return clean || 'fretcraft_chords';
}

export function downloadTextBlob(content: string, filename: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
