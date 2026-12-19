/**
 * Clamped active-frame loudness normalization for offline File Studio analysis (Stage 06N).
 *
 * Avoids whole-file RMS boosting (which amplifies silence in quiet solo guitar recordings into
 * spurious chord/N flips) while gently attenuating brickwall-mastered tracks and conservatively
 * lifting very quiet recordings under a strict `-1.0 dBFS` peak ceiling.
 */

export interface StudioAudioNormResult {
  pcm: Float32Array;
  appliedGainDb: number;
  activeRmsDb: number;
}

const BLOCK_DURATION_SEC = 0.1; // 100 ms blocks
const ACTIVE_FLOOR_DB = -48.0;
const ACTIVE_BELOW_PEAK_DB = 24.0;
const DEADBAND_MIN_DB = -26.0;
const DEADBAND_MAX_DB = -14.0;
const HOT_TARGET_DB = -18.0;
const QUIET_TARGET_DB = -22.0;
const QUIET_MAX_BOOST_DB = 10.0;
const QUIET_NO_BOOST_FLOOR_DB = -50.0;
const PEAK_CEILING_LINEAR = 0.891; // -1.0 dBFS
const SILENCE_RMS_DB = -96.0;

export function normalizeStudioAudioPcm(
  pcm: Float32Array,
  sampleRate: number
): StudioAudioNormResult {
  if (pcm.length === 0) {
    return { pcm, appliedGainDb: 0, activeRmsDb: SILENCE_RMS_DB };
  }

  const sr = Number.isFinite(sampleRate) && sampleRate > 0 ? sampleRate : 22050;
  const blockSize = Math.max(1, Math.round(sr * BLOCK_DURATION_SEC));
  const minTrailingBlockLen = Math.max(1, Math.floor(blockSize * 0.25));

  const blockMeanSq: number[] = [];
  const blockDbList: number[] = [];
  let peakDb = -Infinity;
  let peakAbs = 0;

  for (let off = 0; off < pcm.length; off += blockSize) {
    const end = Math.min(pcm.length, off + blockSize);
    const len = end - off;
    let sumSq = 0;
    for (let i = off; i < end; i++) {
      const s = pcm[i];
      if (!Number.isFinite(s)) continue;
      const abs = Math.abs(s);
      if (abs > peakAbs) peakAbs = abs;
      sumSq += s * s;
    }

    // Track peakAbs across every sample, but skip tiny partial tail remnants (< 25 ms)
    // from block energy statistics unless it is the only block in the clip.
    if (off > 0 && len < minTrailingBlockLen) {
      continue;
    }

    const meanSq = sumSq / len;
    const db = meanSq > 1e-12 ? 10 * Math.log10(meanSq) : -120.0;
    blockMeanSq.push(meanSq);
    blockDbList.push(db);
    if (db > peakDb) {
      peakDb = db;
    }
  }

  if (blockMeanSq.length === 0 || !Number.isFinite(peakDb)) {
    return { pcm, appliedGainDb: 0, activeRmsDb: SILENCE_RMS_DB };
  }

  const activeThresholdDb = Math.max(ACTIVE_FLOOR_DB, peakDb - ACTIVE_BELOW_PEAK_DB);
  let activeEnergySum = 0;
  let activeCount = 0;
  for (let i = 0; i < blockMeanSq.length; i++) {
    if (blockDbList[i] >= activeThresholdDb) {
      activeEnergySum += blockMeanSq[i];
      activeCount += 1;
    }
  }

  if (activeCount === 0) {
    return { pcm, appliedGainDb: 0, activeRmsDb: SILENCE_RMS_DB };
  }

  const activeMeanSq = activeEnergySum / activeCount;
  const activeRmsDb = activeMeanSq > 1e-12 ? 10 * Math.log10(activeMeanSq) : SILENCE_RMS_DB;

  // Pass-through deadband (-26 <= activeRmsDb <= -14 dBFS): exact original PCM with 0 dB gain
  if (activeRmsDb >= DEADBAND_MIN_DB && activeRmsDb <= DEADBAND_MAX_DB) {
    return { pcm, appliedGainDb: 0, activeRmsDb };
  }

  let gainDb = 0;
  if (activeRmsDb > DEADBAND_MAX_DB) {
    // Brickwall / too hot: attenuate toward -18 dBFS
    gainDb = HOT_TARGET_DB - activeRmsDb;
  } else {
    // Very quiet: never boost noise floors below -50 dBFS
    if (activeRmsDb < QUIET_NO_BOOST_FLOOR_DB) {
      return { pcm, appliedGainDb: 0, activeRmsDb };
    }
    // Conservative boost toward -22 dBFS, clamped to <= +10 dB and peak <= -1.0 dBFS (0.891)
    gainDb = Math.min(QUIET_MAX_BOOST_DB, QUIET_TARGET_DB - activeRmsDb);
    if (peakAbs > 0) {
      const maxGainForPeakDb = 20 * Math.log10(PEAK_CEILING_LINEAR / peakAbs);
      gainDb = Math.min(gainDb, maxGainForPeakDb);
    }
    if (gainDb <= 1e-6) {
      return { pcm, appliedGainDb: 0, activeRmsDb };
    }
  }

  if (Math.abs(gainDb) <= 1e-6) {
    return { pcm, appliedGainDb: 0, activeRmsDb };
  }

  const gainLinear = Math.pow(10, gainDb / 20);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    out[i] = pcm[i] * gainLinear;
  }

  return {
    pcm: out,
    appliedGainDb: gainDb === 0 ? 0 : gainDb,
    activeRmsDb: activeRmsDb === 0 ? 0 : activeRmsDb,
  };
}
