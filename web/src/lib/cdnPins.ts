import rawPins from '@shared/model_cdn_pins.json';
import {
  OFFLINE_MODEL_FORBIDDEN_IN_LIVE,
  type DspContractSpec,
  type ModelGeneration,
  type ModelManifestJson,
  type ModelPrecision,
  type ModelSlotKind,
  type ModelVariantId,
  type PinnedFileSpec,
  type TrackId,
  type TrackPinSpec,
  type ViterbiLag,
} from '../types/fretcraft';

export type V13VariantId = 'v1.3-acousticpro' | 'v1.3-studiosym';

export interface V13PinnedFileEntry {
  url?: string | null;
  sha256: string | null;
  size_bytes: number | null;
  size_mb?: number | null;
}

export interface V13VariantPinEntry {
  label: string;
  hf_subfolder: string;
  hf_commit_sha: string | null;
  source_checkpoint?: string;
  calibrated_temperatures?: {
    root: number;
    quality: number;
    bass: number;
    boundary: number;
  };
  license: string;
  btc_free: boolean;
  allowed_modes: ModelSlotKind[];
  dsp_contract: {
    window_name: string;
    window_len: number;
    lookahead: number;
    target_frame_index: number;
    offline_symmetric: boolean;
  };
  files: {
    'model-manifest.json': V13PinnedFileEntry;
    'chord_vocab.json'?: V13PinnedFileEntry;
    'fretnet-int8.onnx': V13PinnedFileEntry;
    'fretnet-fp16.onnx': V13PinnedFileEntry;
    'fretnet-fp32.onnx': V13PinnedFileEntry;
  };
}

export interface V13DualModelsPinSection {
  schema_version: string;
  status: string;
  default_active: boolean;
  fallback_track: TrackId;
  hf_repo_id: string;
  v12_root_preserved: boolean;
  variants: Record<V13VariantId, V13VariantPinEntry>;
}

export interface ModelCdnPinsJson {
  schema_version: string;
  rfc: string;
  locked_stage2_unchanged: boolean;
  default_production_track: TrackId;
  winning_dsp_contract: {
    window_name: string;
    sample_rate_hz: number;
    hop_size_samples: number;
    hop_ms: number;
    num_cqt_bins: number;
    bins_per_octave: number;
    fmin_hz: number;
    vqt_gamma: number;
    asymmetry_rho: number;
    window_len: number;
    lookahead: number;
    live_viterbi_lag_default: number;
    group_delay_ms: number;
    algorithmic_latency_lv2_ms: number;
  };
  tracks: Record<
    TrackId,
    {
      role: string;
      license: string;
      btc_free: boolean;
      repo_id: string;
      hf_commit_sha: string;
      rir_disclosure?: string;
      calibrated_temperatures: {
        root: number;
        quality: number;
        bass: number;
        boundary: number;
      };
      files: {
        'model-manifest.json': PinnedFileSpec;
        'chord_vocab.json': PinnedFileSpec;
        'fretnet-int8.onnx': PinnedFileSpec;
        'fretnet-fp16.onnx': PinnedFileSpec;
        'fretnet-fp32.onnx': PinnedFileSpec;
      };
    }
  >;
  v13_dual_models?: V13DualModelsPinSection;
}

export const MODEL_CDN_PINS: ModelCdnPinsJson = rawPins as unknown as ModelCdnPinsJson;
const pins = MODEL_CDN_PINS;

export const PIN_SCHEMA_VERSION = pins.schema_version;
export const PIN_RFC = pins.rfc;
export const DEFAULT_PRODUCTION_TRACK: TrackId = pins.default_production_track;
export const DEFAULT_MODEL_PRECISION: ModelPrecision = 'int8';
export const DEFAULT_MODEL_GENERATION: ModelGeneration =
  pins.v13_dual_models?.default_active ? 'v1.3-dual' : 'v1.2';
export const V13_FALLBACK_REASON_PENDING = 'v1.3_pending_07c_export' as const;
export const V13_HF_REPO_ID = 'Jamaludinnnnm/fretcraft-onnx' as const;

const LOWER_SHA40_RE = /^[0-9a-f]{40}$/;
const HEX_SHA256_RE = /^[0-9a-f]{64}$/i;
const V13_EXPECTED_SUBFOLDER: Record<V13VariantId, string> = {
  'v1.3-acousticpro': 'v1.3/acousticpro',
  'v1.3-studiosym': 'v1.3/studiosym',
};
const V13_RESOLVE_URL_RE =
  /^https:\/\/huggingface\.co\/Jamaludinnnnm\/fretcraft-onnx\/resolve\/([0-9a-f]{40})\/(v1\.3\/(?:acousticpro|studiosym))\/([A-Za-z0-9_.-]+)$/;

export const DSP_CONTRACT: DspContractSpec = {
  windowName: pins.winning_dsp_contract.window_name,
  sampleRateHz: pins.winning_dsp_contract.sample_rate_hz,
  hopSizeSamples: pins.winning_dsp_contract.hop_size_samples,
  hopMs: pins.winning_dsp_contract.hop_ms,
  numCqtBins: pins.winning_dsp_contract.num_cqt_bins,
  binsPerOctave: pins.winning_dsp_contract.bins_per_octave,
  fminHz: pins.winning_dsp_contract.fmin_hz,
  vqtGamma: pins.winning_dsp_contract.vqt_gamma,
  asymmetryRho: pins.winning_dsp_contract.asymmetry_rho,
  windowLen: pins.winning_dsp_contract.window_len,
  lookahead: pins.winning_dsp_contract.lookahead,
  liveViterbiLagDefault: pins.winning_dsp_contract.live_viterbi_lag_default as ViterbiLag,
  groupDelayMs: pins.winning_dsp_contract.group_delay_ms,
  algorithmicLatencyLv2Ms: pins.winning_dsp_contract.algorithmic_latency_lv2_ms,
};

function mapTrack(id: TrackId): TrackPinSpec {
  const t = pins.tracks[id];
  return {
    id,
    role: t.role,
    license: t.license,
    btcFree: t.btc_free,
    repoId: t.repo_id,
    commitSha: t.hf_commit_sha,
    rirDisclosure: t.rir_disclosure,
    calibratedTemperatures: { ...t.calibrated_temperatures },
    files: {
      manifest: t.files['model-manifest.json'],
      vocab: t.files['chord_vocab.json'],
      int8: t.files['fretnet-int8.onnx'],
      fp16: t.files['fretnet-fp16.onnx'],
      fp32: t.files['fretnet-fp32.onnx'],
    },
  };
}

export const TRACK_PINS: Record<TrackId, TrackPinSpec> = {
  B: mapTrack('B'),
  A: mapTrack('A'),
};

export interface ResolvedModelPin {
  track: TrackPinSpec;
  precision: ModelPrecision;
  modelFile: PinnedFileSpec;
  manifestFile: PinnedFileSpec;
  cacheName: string;
}

export interface ResolvedModeModelPin {
  mode: ModelSlotKind;
  requestedGeneration: ModelGeneration;
  effectiveGeneration: ModelGeneration;
  variant: ModelVariantId;
  track: TrackId;
  precision: ModelPrecision;
  repoId: string;
  commitSha: string;
  license: string;
  btcFree: boolean;
  lookahead: number;
  targetFrameIndex: number;
  offlineSymmetric: boolean;
  allowedModes: readonly ModelSlotKind[];
  manifestFile: PinnedFileSpec;
  modelFile: PinnedFileSpec;
  cacheName: string;
  published: boolean;
  fallbackReason: string | null;
}

export interface ValidatedManifestDspContract {
  windowLen: number;
  lookahead: number;
  targetFrameIndex: number;
  offlineSymmetric: boolean;
}

export function getPinnedModelSpec(
  trackId: TrackId = DEFAULT_PRODUCTION_TRACK,
  precision: ModelPrecision = DEFAULT_MODEL_PRECISION
): ResolvedModelPin {
  const track = TRACK_PINS[trackId];
  if (!track) {
    throw new Error(`Unsupported FretCraft track: ${trackId}`);
  }
  const modelFile = precision === 'fp16' ? track.files.fp16 : track.files.int8;
  return {
    track,
    precision,
    modelFile,
    manifestFile: track.files.manifest,
    cacheName: `fretcraft-cdn-v1-${track.commitSha}`,
  };
}

export function isFullCommitSha(sha: string): boolean {
  return /^[0-9a-f]{40}$/i.test(sha);
}

/**
 * Returns true iff a v1.3 variant has a valid 40-char lowercase hex commit SHA and
 * valid 64-char hex SHA-256 digests on both `model-manifest.json` and the target precision `.onnx`.
 */
export function isV13VariantPublished(
  variant: V13VariantId,
  precision: ModelPrecision = DEFAULT_MODEL_PRECISION,
  pinsObj: typeof MODEL_CDN_PINS = MODEL_CDN_PINS
): boolean {
  const v13 = pinsObj?.v13_dual_models;
  if (!v13 || typeof v13.hf_repo_id !== 'string' || !v13.hf_repo_id.includes('/')) {
    return false;
  }
  const entry = v13.variants?.[variant];
  if (!entry) return false;
  if (typeof entry.hf_commit_sha !== 'string' || !LOWER_SHA40_RE.test(entry.hf_commit_sha)) {
    return false;
  }
  const manifestSha = entry.files?.['model-manifest.json']?.sha256;
  if (typeof manifestSha !== 'string' || !HEX_SHA256_RE.test(manifestSha)) {
    return false;
  }
  const onnxKey = precision === 'fp16' ? 'fretnet-fp16.onnx' : 'fretnet-int8.onnx';
  const modelSha = entry.files?.[onnxKey]?.sha256;
  if (typeof modelSha !== 'string' || !HEX_SHA256_RE.test(modelSha)) {
    return false;
  }
  return true;
}

/**
 * Strictly validates that a v1.3 HuggingFace CDN URL uses HTTPS, a 40-char lowercase hex commit SHA,
 * and the exact `/v1.3/acousticpro/` or `/v1.3/studiosym/` subfolder (never root `v1.2`).
 */
export function validateV13PinUrl(url: string, variant: V13VariantId): void {
  const expectedSubfolder = V13_EXPECTED_SUBFOLDER[variant];
  if (!expectedSubfolder) {
    throw new Error(`Unsupported v1.3 variant: ${String(variant)}`);
  }
  if (typeof url !== 'string' || url.includes('..') || url.includes('?') || url.includes('#')) {
    throw new Error(`Invalid v1.3 CDN URL for ${variant}: ${String(url)}`);
  }
  const match = V13_RESOLVE_URL_RE.exec(url);
  if (!match) {
    throw new Error(
      `v1.3 CDN URL must be an HTTPS HuggingFace 40-char SHA resolve URL for ${V13_HF_REPO_ID} under /${expectedSubfolder}/: ${url}`
    );
  }
  const [, , subfolder, fileName] = match;
  if (fileName === '.' || fileName === '..') {
    throw new Error(`Invalid path segment in v1.3 CDN URL: ${url}`);
  }
  if (subfolder !== expectedSubfolder) {
    throw new Error(
      `v1.3 CDN URL subfolder mismatch for ${variant}: expected /${expectedSubfolder}/, got /${subfolder}/`
    );
  }
}

/**
 * Hard safety guard: forbids offline-symmetric (`L_a > 3`, `offlineSymmetric`, or `v1.3-studiosym`)
 * models from loading or executing in Live Mic mode.
 */
export function assertVariantAllowedInMode(
  variant: ModelVariantId,
  lookahead: number,
  offlineSymmetric: boolean,
  mode: ModelSlotKind
): void {
  if (
    mode === 'live' &&
    (offlineSymmetric ||
      !Number.isFinite(lookahead) ||
      lookahead > 3 ||
      variant === 'v1.3-studiosym')
  ) {
    throw new Error(OFFLINE_MODEL_FORBIDDEN_IN_LIVE);
  }
}

function isSchemaVersionAtLeast13(schemaVersion: string | undefined): boolean {
  if (typeof schemaVersion !== 'string') return false;
  const match = /^(\d+)\.(\d+)/.exec(schemaVersion.trim());
  if (!match) return false;
  const major = Number(match[1]);
  const minor = Number(match[2]);
  return major > 1 || (major === 1 && minor >= 3);
}

/**
 * Validates `model-manifest.json`'s `dsp_contract` with full backward compatibility for legacy `v1.2`
 * manifests (where `target_frame_index` and `offline_symmetric` are omitted) while requiring explicit
 * fields on `v1.3-*` variants / `schema_version >= '1.3'`, and enforcing Live Mic mode safety.
 */
export function validateManifestDspContract(
  manifest: ModelManifestJson,
  variant: ModelVariantId,
  mode: ModelSlotKind
): ValidatedManifestDspContract {
  const dsp = manifest?.dsp_contract;
  if (!dsp || typeof dsp !== 'object') {
    throw new Error('Model manifest is missing dsp_contract');
  }
  if (dsp.window_len !== 32) {
    throw new Error(`Unsupported manifest window_len=${String(dsp.window_len)} (expected 32)`);
  }
  if (
    typeof dsp.lookahead !== 'number' ||
    !Number.isFinite(dsp.lookahead) ||
    !Number.isInteger(dsp.lookahead) ||
    dsp.lookahead < 0 ||
    dsp.lookahead >= dsp.window_len
  ) {
    throw new Error(`Invalid manifest lookahead=${String(dsp.lookahead)}`);
  }

  const isV13 =
    variant.startsWith('v1.3-') ||
    (typeof manifest.model_variant === 'string' && manifest.model_variant.startsWith('v1.3')) ||
    isSchemaVersionAtLeast13(manifest.schema_version);

  if (isV13) {
    if (typeof dsp.target_frame_index !== 'number' || !Number.isFinite(dsp.target_frame_index)) {
      throw new Error('v1.3 manifest dsp_contract requires explicit numeric target_frame_index');
    }
    if (typeof dsp.offline_symmetric !== 'boolean') {
      throw new Error('v1.3 manifest dsp_contract requires explicit boolean offline_symmetric');
    }
  }

  const expectedTargetFrame = 31 - dsp.lookahead;
  const expectedOfflineSym = dsp.lookahead >= 8;

  if (dsp.target_frame_index !== undefined && dsp.target_frame_index !== expectedTargetFrame) {
    throw new Error(
      `Manifest target_frame_index=${dsp.target_frame_index} does not match 31 - lookahead (${expectedTargetFrame})`
    );
  }
  if (dsp.offline_symmetric !== undefined && dsp.offline_symmetric !== expectedOfflineSym) {
    throw new Error(
      `Manifest offline_symmetric=${String(dsp.offline_symmetric)} does not match lookahead >= 8 (${String(expectedOfflineSym)})`
    );
  }

  const targetFrameIndex = dsp.target_frame_index ?? expectedTargetFrame;
  const offlineSymmetric = dsp.offline_symmetric ?? expectedOfflineSym;

  if (
    mode === 'live' &&
    typeof manifest.model_variant === 'string' &&
    manifest.model_variant.toLowerCase() === 'v1.3-studiosym'
  ) {
    throw new Error(OFFLINE_MODEL_FORBIDDEN_IN_LIVE);
  }

  assertVariantAllowedInMode(variant, dsp.lookahead, offlineSymmetric, mode);

  return {
    windowLen: dsp.window_len,
    lookahead: dsp.lookahead,
    targetFrameIndex,
    offlineSymmetric,
  };
}

function buildV12ResolvedModePin(
  mode: ModelSlotKind,
  requestedGeneration: ModelGeneration,
  trackId: TrackId,
  precision: ModelPrecision,
  pinsObj: typeof MODEL_CDN_PINS,
  published: boolean,
  fallbackReason: string | null
): ResolvedModeModelPin {
  const t = pinsObj.tracks[trackId];
  if (!t) {
    throw new Error(`Unsupported FretCraft track: ${trackId}`);
  }
  const lookahead = pinsObj.winning_dsp_contract.lookahead;
  const windowLen = pinsObj.winning_dsp_contract.window_len;
  const targetFrameIndex = windowLen - 1 - lookahead;
  const variant: ModelVariantId = trackId === 'A' ? 'v1.2-track-a' : 'v1.2-track-b';
  assertVariantAllowedInMode(variant, lookahead, false, mode);

  const modelFile =
    precision === 'fp16' ? t.files['fretnet-fp16.onnx'] : t.files['fretnet-int8.onnx'];

  return {
    mode,
    requestedGeneration,
    effectiveGeneration: 'v1.2',
    variant,
    track: trackId,
    precision,
    repoId: t.repo_id,
    commitSha: t.hf_commit_sha,
    license: t.license,
    btcFree: t.btc_free,
    lookahead,
    targetFrameIndex,
    offlineSymmetric: false,
    allowedModes: ['live', 'studio'],
    manifestFile: t.files['model-manifest.json'],
    modelFile,
    cacheName: `fretcraft-cdn-v1-${t.hf_commit_sha}`,
    published,
    fallbackReason,
  };
}

/**
 * Resolves the exact pinned CDN bundle for a given slot (`live` or `studio`) and model generation.
 *
 * - `v1.2`: resolves existing `tracks[track]` (`L_a=2`, `offlineSymmetric=false`).
 * - `v1.3-dual`: maps `'live' -> 'v1.3-acousticpro'` and `'studio' -> 'v1.3-studiosym'`.
 *   If unpublished (`hf_commit_sha` / `sha256` missing), cleanly falls back to `v1.2` Track `B`
 *   with `published: false` and `fallbackReason: 'v1.3_pending_07c_export'`.
 */
export function resolveModelPinForMode(
  mode: ModelSlotKind,
  generation: ModelGeneration,
  track: TrackId = DEFAULT_PRODUCTION_TRACK,
  precision: ModelPrecision = DEFAULT_MODEL_PRECISION,
  pinsObj: typeof MODEL_CDN_PINS = MODEL_CDN_PINS
): ResolvedModeModelPin {
  if (generation === 'v1.2') {
    return buildV12ResolvedModePin(mode, 'v1.2', track, precision, pinsObj, true, null);
  }

  const targetVariant: V13VariantId = mode === 'live' ? 'v1.3-acousticpro' : 'v1.3-studiosym';
  if (!isV13VariantPublished(targetVariant, precision, pinsObj)) {
    const fallbackTrack: TrackId =
      pinsObj.v13_dual_models?.fallback_track ?? pinsObj.default_production_track ?? 'B';
    return buildV12ResolvedModePin(
      mode,
      'v1.3-dual',
      fallbackTrack,
      precision,
      pinsObj,
      false,
      V13_FALLBACK_REASON_PENDING
    );
  }

  const v13 = pinsObj.v13_dual_models!;
  const entry = v13.variants[targetVariant];
  const commitSha = entry.hf_commit_sha!;
  const subfolder = entry.hf_subfolder;
  const repoId = v13.hf_repo_id;
  if (repoId !== V13_HF_REPO_ID) {
    throw new Error(
      `Invalid v1.3 hf_repo_id for ${targetVariant}: expected ${V13_HF_REPO_ID}, got ${String(repoId)}`
    );
  }
  const onnxKey = precision === 'fp16' ? 'fretnet-fp16.onnx' : 'fretnet-int8.onnx';

  const expectedSubfolder = V13_EXPECTED_SUBFOLDER[targetVariant];
  if (subfolder !== expectedSubfolder) {
    throw new Error(
      `Invalid hf_subfolder for ${targetVariant}: expected ${expectedSubfolder}, got ${subfolder}`
    );
  }

  const dsp = entry.dsp_contract;
  if (dsp.window_len !== 32) {
    throw new Error(`Invalid v1.3 pin window_len=${dsp.window_len} for ${targetVariant}`);
  }
  if (dsp.target_frame_index !== 31 - dsp.lookahead) {
    throw new Error(
      `Invalid v1.3 pin target_frame_index=${dsp.target_frame_index} for lookahead=${dsp.lookahead}`
    );
  }
  if (dsp.offline_symmetric !== (dsp.lookahead >= 8)) {
    throw new Error(
      `Invalid v1.3 pin offline_symmetric=${String(dsp.offline_symmetric)} for lookahead=${dsp.lookahead}`
    );
  }

  assertVariantAllowedInMode(targetVariant, dsp.lookahead, dsp.offline_symmetric, mode);

  const rawManifest = entry.files['model-manifest.json'];
  const rawModel = entry.files[onnxKey];
  const manifestUrl =
    rawManifest.url ??
    `https://huggingface.co/${repoId}/resolve/${commitSha}/${subfolder}/model-manifest.json`;
  const modelUrl =
    rawModel.url ??
    `https://huggingface.co/${repoId}/resolve/${commitSha}/${subfolder}/${onnxKey}`;

  validateV13PinUrl(manifestUrl, targetVariant);
  validateV13PinUrl(modelUrl, targetVariant);

  return {
    mode,
    requestedGeneration: 'v1.3-dual',
    effectiveGeneration: 'v1.3-dual',
    variant: targetVariant,
    track: 'B',
    precision,
    repoId,
    commitSha,
    license: entry.license,
    btcFree: entry.btc_free,
    lookahead: dsp.lookahead,
    targetFrameIndex: dsp.target_frame_index,
    offlineSymmetric: dsp.offline_symmetric,
    allowedModes: [...entry.allowed_modes],
    manifestFile: {
      url: manifestUrl,
      sha256: rawManifest.sha256!,
      size_bytes: rawManifest.size_bytes ?? 0,
    },
    modelFile: {
      url: modelUrl,
      sha256: rawModel.sha256!,
      size_bytes: rawModel.size_bytes ?? 0,
      ...(typeof rawModel.size_mb === 'number' ? { size_mb: rawModel.size_mb } : {}),
    },
    cacheName: `fretcraft-cdn-v13-${targetVariant}-${commitSha}`,
    published: true,
    fallbackReason: null,
  };
}
