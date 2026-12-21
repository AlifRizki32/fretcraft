import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  assertVariantAllowedInMode,
  DEFAULT_MODEL_GENERATION,
  isV13VariantPublished,
  MODEL_CDN_PINS,
  resolveModelPinForMode,
  V13_FALLBACK_REASON_PENDING,
  V13_HF_REPO_ID,
  validateManifestDspContract,
  validateV13PinUrl,
  type ModelCdnPinsJson,
} from '../lib/cdnPins';
import { initTelemetryHook, syncTelemetryModelStatus } from '../lib/telemetry';
import { buildNormalizedCausalWindow, NUM_CQT_BINS } from '../lib/chordMath';
import { buildJsonExport, buildTxtChordChartExport } from '../lib/exporters';
import { TRANSLATIONS } from '../i18n/translations';
import {
  OFFLINE_MODEL_FORBIDDEN_IN_LIVE,
  type ModelManifestJson,
  type StudioAnalysisResult,
} from '../types/fretcraft';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(__dirname, '..', '..');

const FAKE_SHA40_AP = '1111111111111111111111111111111111111111';
const FAKE_SHA40_SS = '2222222222222222222222222222222222222222';
const FAKE_SHA256_A = 'a'.repeat(64);
const FAKE_SHA256_B = 'b'.repeat(64);
const FAKE_SHA256_C = 'c'.repeat(64);
const FAKE_SHA256_D = 'd'.repeat(64);

function makeUnpublishedPinsFixture(): ModelCdnPinsJson {
  const cloned = structuredClone(MODEL_CDN_PINS);
  const v13 = cloned.v13_dual_models!;
  v13.status = 'pending_07c_export';
  for (const key of ['v1.3-acousticpro', 'v1.3-studiosym'] as const) {
    v13.variants[key].hf_commit_sha = null;
    for (const f of Object.values(v13.variants[key].files)) {
      if (f) {
        f.url = null;
        f.sha256 = null;
        f.size_bytes = null;
      }
    }
  }
  return cloned;
}

function makePublishedPinsFixture(): ModelCdnPinsJson {
  const cloned = structuredClone(MODEL_CDN_PINS);
  const v13 = cloned.v13_dual_models!;
  v13.status = 'published';
  v13.variants['v1.3-acousticpro'].hf_commit_sha = FAKE_SHA40_AP;
  v13.variants['v1.3-acousticpro'].files['model-manifest.json'] = {
    sha256: FAKE_SHA256_A,
    size_bytes: 512_000,
  };
  v13.variants['v1.3-acousticpro'].files['fretnet-int8.onnx'] = {
    sha256: FAKE_SHA256_B,
    size_bytes: 1_450_000,
    size_mb: 1.38,
  };
  v13.variants['v1.3-studiosym'].hf_commit_sha = FAKE_SHA40_SS;
  v13.variants['v1.3-studiosym'].files['model-manifest.json'] = {
    sha256: FAKE_SHA256_C,
    size_bytes: 512_000,
  };
  v13.variants['v1.3-studiosym'].files['fretnet-int8.onnx'] = {
    sha256: FAKE_SHA256_D,
    size_bytes: 1_450_000,
    size_mb: 1.38,
  };
  return cloned;
}

function makeBaseManifest(overrides: Partial<ModelManifestJson> = {}): ModelManifestJson {
  return {
    schema_version: '1.2.0',
    model_id: 'Jamaludinnnnm/fretcraft-onnx',
    track: 'B',
    license: 'MIT',
    btc_free: true,
    source_checkpoint: 'Jamaludinnnnm/fretcraft-checkpoints/test/best_ckpt.safetensors',
    dsp_contract: {
      window_name: 'hybrid_asym_vqt',
      sample_rate_hz: 22050,
      hop_size_samples: 1024,
      hop_ms: 46.4399,
      num_cqt_bins: 144,
      bins_per_octave: 24,
      fmin_hz: 32.70319566,
      vqt_gamma: 2.0,
      asymmetry_rho: 0.25,
      window_len: 32,
      lookahead: 2,
      live_viterbi_lag_default: 2,
      group_delay_ms: 63.823,
      algorithmic_latency_lv2_ms: 249.58,
      temperature_baked_in_onnx: true,
    },
    calibrated_temperatures: { root: 1, quality: 1, bass: 1, boundary: 1 },
    norm_stats: {
      protocol: 'P2_LPO',
      fold_id: 'fold_00',
      window_name: 'hybrid_asym_vqt',
      num_bins: 144,
      mean: Array(144).fill(0),
      std: Array(144).fill(1),
    },
    decoder_priors: {
      num_states: 133,
      d_max: 64,
      p_tail: 0.92,
      log_init: Array(133).fill(0),
      log_trans: Array(133 * 133).fill(0),
      log_dur: Array(133 * 64).fill(0),
    },
    chord_vocab_sha256: FAKE_SHA256_A,
    ...overrides,
  };
}

describe('v1.3 Dual-Model CDN Pins & Resolution', () => {
  it('keeps v1.2 tracks intact and publishes verified 07C v13_dual_models pins under v1.3/* subfolders', () => {
    expect(MODEL_CDN_PINS.tracks.B.hf_commit_sha).toBe('a8a69a343e156ddd2557442330c398e3bf5876c1');
    expect(MODEL_CDN_PINS.tracks.A.hf_commit_sha).toBe('bedfe78af0c5e07bc000164e74250a17b5a4e177');
    expect(MODEL_CDN_PINS.default_production_track).toBe('B');

    const v13 = MODEL_CDN_PINS.v13_dual_models!;
    expect(v13.status).toBe('published');
    expect(v13.schema_version).toBe('1.3.0');
    expect(v13.default_active).toBe(true);
    expect(DEFAULT_MODEL_GENERATION).toBe('v1.3-dual');
    expect(v13.fallback_track).toBe('B');
    expect(v13.hf_repo_id).toBe('Jamaludinnnnm/fretcraft-onnx');
    expect(v13.v12_root_preserved).toBe(true);

    const ap = v13.variants['v1.3-acousticpro'];
    expect(ap.hf_subfolder).toBe('v1.3/acousticpro');
    expect(ap.hf_commit_sha).toMatch(/^[0-9a-f]{40}$/);
    expect(ap.allowed_modes).toEqual(['live', 'studio']);
    expect(ap.dsp_contract.lookahead).toBe(2);
    expect(ap.dsp_contract.target_frame_index).toBe(29);
    expect(ap.dsp_contract.offline_symmetric).toBe(false);
    for (const f of Object.values(ap.files)) {
      expect(f?.sha256).toMatch(/^[0-9a-f]{64}$/);
      expect(f?.size_bytes).toBeGreaterThan(0);
      expect(f?.url).toBeTruthy();
      validateV13PinUrl(f!.url!, 'v1.3-acousticpro');
    }

    const ss = v13.variants['v1.3-studiosym'];
    expect(ss.hf_subfolder).toBe('v1.3/studiosym');
    expect(ss.hf_commit_sha).toMatch(/^[0-9a-f]{40}$/);
    expect(ss.allowed_modes).toEqual(['studio']);
    expect(ss.dsp_contract.lookahead).toBe(15);
    expect(ss.dsp_contract.target_frame_index).toBe(16);
    expect(ss.dsp_contract.offline_symmetric).toBe(true);
    for (const f of Object.values(ss.files)) {
      expect(f?.sha256).toMatch(/^[0-9a-f]{64}$/);
      expect(f?.size_bytes).toBeGreaterThan(0);
      expect(f?.url).toBeTruthy();
      validateV13PinUrl(f!.url!, 'v1.3-studiosym');
    }

    expect(isV13VariantPublished('v1.3-acousticpro', 'int8')).toBe(true);
    expect(isV13VariantPublished('v1.3-acousticpro', 'fp16')).toBe(true);
    expect(isV13VariantPublished('v1.3-studiosym', 'int8')).toBe(true);
    expect(isV13VariantPublished('v1.3-studiosym', 'fp16')).toBe(true);
  });

  it('resolves v1.2 directly, resolves live published v1.3-dual pins, and falls back unpublished fixtures cleanly', () => {
    const v12Live = resolveModelPinForMode('live', 'v1.2', 'B', 'int8');
    expect(v12Live.effectiveGeneration).toBe('v1.2');
    expect(v12Live.variant).toBe('v1.2-track-b');
    expect(v12Live.lookahead).toBe(2);
    expect(v12Live.targetFrameIndex).toBe(29);
    expect(v12Live.cacheName).toMatch(/^fretcraft-cdn-v1-/);
    expect(v12Live.fallbackReason).toBeNull();

    // Live published v1.3-dual pins route live -> v1.3-acousticpro (L_a=2) and studio -> v1.3-studiosym (L_a=15)
    const liveRealV13 = resolveModelPinForMode('live', 'v1.3-dual', 'B', 'int8');
    expect(liveRealV13.effectiveGeneration).toBe('v1.3-dual');
    expect(liveRealV13.variant).toBe('v1.3-acousticpro');
    expect(liveRealV13.lookahead).toBe(2);
    expect(liveRealV13.targetFrameIndex).toBe(29);
    expect(liveRealV13.offlineSymmetric).toBe(false);
    expect(liveRealV13.published).toBe(true);
    expect(liveRealV13.fallbackReason).toBeNull();
    expect(liveRealV13.commitSha).toBe('3e3dc502378728787a20836637940721eff11bb6');

    const studioRealV13 = resolveModelPinForMode('studio', 'v1.3-dual', 'B', 'int8');
    expect(studioRealV13.effectiveGeneration).toBe('v1.3-dual');
    expect(studioRealV13.variant).toBe('v1.3-studiosym');
    expect(studioRealV13.lookahead).toBe(15);
    expect(studioRealV13.targetFrameIndex).toBe(16);
    expect(studioRealV13.offlineSymmetric).toBe(true);
    expect(studioRealV13.published).toBe(true);
    expect(studioRealV13.fallbackReason).toBeNull();
    expect(studioRealV13.commitSha).toBe('535e5a8a0e26ec50fc7d63c6b37ef669d1c4a2ba');

    // Unpublished v1.3-dual fixture still cleanly falls back to Track B with explicit pending reason
    const unpubPins = makeUnpublishedPinsFixture();
    for (const slot of ['live', 'studio'] as const) {
      const fb = resolveModelPinForMode(slot, 'v1.3-dual', 'A', 'int8', unpubPins);
      expect(fb.requestedGeneration).toBe('v1.3-dual');
      expect(fb.effectiveGeneration).toBe('v1.2');
      expect(fb.variant).toBe('v1.2-track-b');
      expect(fb.track).toBe('B');
      expect(fb.published).toBe(false);
      expect(fb.fallbackReason).toBe(V13_FALLBACK_REASON_PENDING);
    }

    // Synthetic published fixture still resolves cleanly
    const pubPins = makePublishedPinsFixture();
    expect(isV13VariantPublished('v1.3-acousticpro', 'int8', pubPins)).toBe(true);
    expect(isV13VariantPublished('v1.3-studiosym', 'int8', pubPins)).toBe(true);

    const liveV13 = resolveModelPinForMode('live', 'v1.3-dual', 'B', 'int8', pubPins);
    expect(liveV13.effectiveGeneration).toBe('v1.3-dual');
    expect(liveV13.variant).toBe('v1.3-acousticpro');
    expect(liveV13.lookahead).toBe(2);
    expect(liveV13.targetFrameIndex).toBe(29);
    expect(liveV13.offlineSymmetric).toBe(false);
    expect(liveV13.published).toBe(true);
    expect(liveV13.fallbackReason).toBeNull();
    expect(liveV13.modelFile.url).toContain(`/resolve/${FAKE_SHA40_AP}/v1.3/acousticpro/fretnet-int8.onnx`);
    expect(liveV13.manifestFile.url).toContain(`/resolve/${FAKE_SHA40_AP}/v1.3/acousticpro/model-manifest.json`);
    expect(liveV13.cacheName).toBe(`fretcraft-cdn-v13-v1.3-acousticpro-${FAKE_SHA40_AP}`);

    const studioV13 = resolveModelPinForMode('studio', 'v1.3-dual', 'B', 'int8', pubPins);
    expect(studioV13.effectiveGeneration).toBe('v1.3-dual');
    expect(studioV13.variant).toBe('v1.3-studiosym');
    expect(studioV13.lookahead).toBe(15);
    expect(studioV13.targetFrameIndex).toBe(16);
    expect(studioV13.offlineSymmetric).toBe(true);
    expect(studioV13.published).toBe(true);
    expect(studioV13.fallbackReason).toBeNull();
    expect(studioV13.modelFile.url).toContain(`/resolve/${FAKE_SHA40_SS}/v1.3/studiosym/fretnet-int8.onnx`);
    expect(studioV13.manifestFile.url).toContain(`/resolve/${FAKE_SHA40_SS}/v1.3/studiosym/model-manifest.json`);
    expect(studioV13.cacheName).toBe(`fretcraft-cdn-v13-v1.3-studiosym-${FAKE_SHA40_SS}`);
  });

  it('validateV13PinUrl accepts exact v1.3 subfolder HTTPS URLs and rejects root v1.2 / malformed URLs', () => {
    expect(() =>
      validateV13PinUrl(
        `https://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/${FAKE_SHA40_AP}/v1.3/acousticpro/fretnet-int8.onnx`,
        'v1.3-acousticpro'
      )
    ).not.toThrow();
    expect(() =>
      validateV13PinUrl(
        `https://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/${FAKE_SHA40_SS}/v1.3/studiosym/model-manifest.json`,
        'v1.3-studiosym'
      )
    ).not.toThrow();

    const invalidCases: Array<[string, 'v1.3-acousticpro' | 'v1.3-studiosym']> = [
      // Root v1.2 URL (no v1.3 subfolder)
      [`https://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/${FAKE_SHA40_AP}/fretnet-int8.onnx`, 'v1.3-acousticpro'],
      // Non-HTTPS
      [`http://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/${FAKE_SHA40_AP}/v1.3/acousticpro/fretnet-int8.onnx`, 'v1.3-acousticpro'],
      // Short / invalid SHA
      ['https://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/main/v1.3/acousticpro/fretnet-int8.onnx', 'v1.3-acousticpro'],
      ['https://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/1234567890/v1.3/acousticpro/fretnet-int8.onnx', 'v1.3-acousticpro'],
      // Subfolder mismatch (acousticpro URL validated as studiosym and vice versa)
      [`https://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/${FAKE_SHA40_AP}/v1.3/acousticpro/fretnet-int8.onnx`, 'v1.3-studiosym'],
      [`https://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/${FAKE_SHA40_SS}/v1.3/studiosym/fretnet-int8.onnx`, 'v1.3-acousticpro'],
      // Path traversal / query string
      [`https://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/${FAKE_SHA40_AP}/v1.3/../fretnet-int8.onnx`, 'v1.3-acousticpro'],
      [`https://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/${FAKE_SHA40_AP}/v1.3/acousticpro/fretnet-int8.onnx?download=true`, 'v1.3-acousticpro'],
    ];

    for (const [url, variant] of invalidCases) {
      expect(() => validateV13PinUrl(url, variant)).toThrow();
    }
  });
});

describe('Live Mic Safety Guard, Manifest Validation & Symmetric Windowing', () => {
  it('assertVariantAllowedInMode blocks offline-symmetric / L_a > 3 / v1.3-studiosym in live mode only', () => {
    expect(() => assertVariantAllowedInMode('v1.3-studiosym', 15, true, 'live')).toThrow(
      OFFLINE_MODEL_FORBIDDEN_IN_LIVE
    );
    expect(() => assertVariantAllowedInMode('v1.3-studiosym', 2, false, 'live')).toThrow(
      OFFLINE_MODEL_FORBIDDEN_IN_LIVE
    );
    expect(() => assertVariantAllowedInMode('v1.3-acousticpro', 2, true, 'live')).toThrow(
      OFFLINE_MODEL_FORBIDDEN_IN_LIVE
    );
    expect(() => assertVariantAllowedInMode('v1.3-acousticpro', 4, false, 'live')).toThrow(
      OFFLINE_MODEL_FORBIDDEN_IN_LIVE
    );
    expect(() => assertVariantAllowedInMode('v1.2-track-b', Number.NaN, false, 'live')).toThrow(
      OFFLINE_MODEL_FORBIDDEN_IN_LIVE
    );

    // Allowed combinations
    expect(() => assertVariantAllowedInMode('v1.3-studiosym', 15, true, 'studio')).not.toThrow();
    expect(() => assertVariantAllowedInMode('v1.3-acousticpro', 2, false, 'live')).not.toThrow();
    expect(() => assertVariantAllowedInMode('v1.3-acousticpro', 2, false, 'studio')).not.toThrow();
    expect(() => assertVariantAllowedInMode('v1.2-track-b', 2, false, 'live')).not.toThrow();
  });

  it('validateManifestDspContract keeps legacy v1.2 backward compatibility and enforces v1.3 strictness', () => {
    // Legacy v1.2 manifest omits target_frame_index & offline_symmetric -> safely defaults
    const legacyV12 = makeBaseManifest();
    expect(legacyV12.dsp_contract.target_frame_index).toBeUndefined();
    expect(legacyV12.dsp_contract.offline_symmetric).toBeUndefined();
    const resV12 = validateManifestDspContract(legacyV12, 'v1.2-track-b', 'live');
    expect(resV12).toEqual({
      windowLen: 32,
      lookahead: 2,
      targetFrameIndex: 29,
      offlineSymmetric: false,
    });

    // Valid v1.3-studiosym manifest passes in studio mode and throws OFFLINE_MODEL_FORBIDDEN_IN_LIVE in live mode
    const validStudioV13 = makeBaseManifest({
      schema_version: '1.3.0',
      model_variant: 'v1.3-studiosym',
      dsp_contract: {
        ...makeBaseManifest().dsp_contract,
        lookahead: 15,
        target_frame_index: 16,
        offline_symmetric: true,
      },
    });
    expect(validateManifestDspContract(validStudioV13, 'v1.3-studiosym', 'studio')).toEqual({
      windowLen: 32,
      lookahead: 15,
      targetFrameIndex: 16,
      offlineSymmetric: true,
    });
    expect(() => validateManifestDspContract(validStudioV13, 'v1.3-studiosym', 'live')).toThrow(
      OFFLINE_MODEL_FORBIDDEN_IN_LIVE
    );

    // v1.3 manifest missing target_frame_index or offline_symmetric -> rejected
    const missingFieldsV13 = makeBaseManifest({
      schema_version: '1.3.0',
      model_variant: 'v1.3-acousticpro',
    });
    expect(() => validateManifestDspContract(missingFieldsV13, 'v1.3-acousticpro', 'live')).toThrow();

    // v1.3 manifest with mismatched target_frame_index -> rejected
    const badTargetV13 = makeBaseManifest({
      schema_version: '1.3.0',
      model_variant: 'v1.3-studiosym',
      dsp_contract: {
        ...makeBaseManifest().dsp_contract,
        lookahead: 15,
        target_frame_index: 29,
        offline_symmetric: true,
      },
    });
    expect(() => validateManifestDspContract(badTargetV13, 'v1.3-studiosym', 'studio')).toThrow();

    // v1.3 manifest with mismatched offline_symmetric -> rejected
    const badSymV13 = makeBaseManifest({
      schema_version: '1.3.0',
      model_variant: 'v1.3-studiosym',
      dsp_contract: {
        ...makeBaseManifest().dsp_contract,
        lookahead: 15,
        target_frame_index: 16,
        offline_symmetric: false,
      },
    });
    expect(() => validateManifestDspContract(badSymV13, 'v1.3-studiosym', 'studio')).toThrow();
  });

  it('buildNormalizedCausalWindow centers L_a=15 at targetPos=16 and L_a=2 at targetPos=29', () => {
    const frames = Array.from({ length: 40 }, (_, i) => new Float32Array(NUM_CQT_BINS).fill(i));
    const mean = new Float32Array(NUM_CQT_BINS).fill(0);
    const std = new Float32Array(NUM_CQT_BINS).fill(1);

    const winLa2 = buildNormalizedCausalWindow(frames, 20, mean, std, 32, 2);
    expect(winLa2[29 * NUM_CQT_BINS]).toBeCloseTo(20, 5);
    expect(winLa2[31 * NUM_CQT_BINS]).toBeCloseTo(22, 5);

    const winLa15 = buildNormalizedCausalWindow(frames, 20, mean, std, 32, 15);
    expect(winLa15[16 * NUM_CQT_BINS]).toBeCloseTo(20, 5);
    expect(winLa15[0]).toBeCloseTo(4, 5);
    expect(winLa15[31 * NUM_CQT_BINS]).toBeCloseTo(35, 5);
  });
});

describe('R3 AC #2 — Programmatic Web Edge Constraints & Bilingual i18n Parity', () => {
  it('enforces numThreads=1, proxy=false, OFFLINE_MODEL_FORBIDDEN_IN_LIVE in worker, COOP_COEP=OFF, and i18n parity', () => {
    const workerSrc = fs.readFileSync(
      path.join(WEB_ROOT, 'src', 'workers', 'fretcraft.worker.ts'),
      'utf8'
    );
    expect(workerSrc).toMatch(/ort\.env\.wasm\.numThreads\s*=\s*1/);
    expect(workerSrc).toMatch(/ort\.env\.wasm\.proxy\s*=\s*false/);

    // Verify Live Mic offline-model guard is wired in BOTH handleInitModel and handleLiveStart
    const initBlockMatch = workerSrc.match(/async function handleInitModel[\s\S]*?function safeFree/);
    expect(initBlockMatch).not.toBeNull();
    expect(initBlockMatch![0]).toContain('assertVariantAllowedInMode');

    const liveStartMatch = workerSrc.match(/function handleLiveStart[\s\S]*?function handleLiveConfig/);
    expect(liveStartMatch).not.toBeNull();
    expect(liveStartMatch![0]).toContain('assertVariantAllowedInMode');
    expect(liveStartMatch![0]).toContain('OFFLINE_MODEL_FORBIDDEN_IN_LIVE');

    // Verify COOP/COEP headers remain OFF in web/public/_headers (ignore comment lines)
    const headersLines = fs
      .readFileSync(path.join(WEB_ROOT, 'public', '_headers'), 'utf8')
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => line.length > 0 && !line.startsWith('#'));
    for (const line of headersLines) {
      expect(line.toLowerCase()).not.toContain('cross-origin-opener-policy');
      expect(line.toLowerCase()).not.toContain('cross-origin-embedder-policy');
    }

    // Verify exact key parity between TRANSLATIONS.id and TRANSLATIONS.en (including v1.3 dual-model keys)
    const idKeys = Object.keys(TRANSLATIONS.id).sort();
    const enKeys = Object.keys(TRANSLATIONS.en).sort();
    expect(idKeys).toEqual(enKeys);
    expect(idKeys).toContain('model.genV12');
    expect(idKeys).toContain('model.genV13Dual');
    expect(idKeys).toContain('model.pendingV13Fallback');
  });
});

describe('Gate-2 Regressions — Repo Pinning, Manifest Variant Guard, Studio Export & Worker Concurrency', () => {
  it('strictly pins V13_HF_REPO_ID and rejects arbitrary attacker HF repos in validateV13PinUrl & resolveModelPinForMode', () => {
    expect(V13_HF_REPO_ID).toBe('Jamaludinnnnm/fretcraft-onnx');
    expect(() =>
      validateV13PinUrl(
        `https://huggingface.co/attacker/evil-repo/resolve/${FAKE_SHA40_AP}/v1.3/acousticpro/fretnet-int8.onnx`,
        'v1.3-acousticpro'
      )
    ).toThrow();
    expect(() =>
      validateV13PinUrl(
        `https://huggingface.co/Jamaludinnnnm/fretcraft-onnx-track-a-research/resolve/${FAKE_SHA40_SS}/v1.3/studiosym/fretnet-int8.onnx`,
        'v1.3-studiosym'
      )
    ).toThrow();

    const evilPins = makePublishedPinsFixture();
    evilPins.v13_dual_models!.hf_repo_id = 'attacker/evil-repo';
    expect(() => resolveModelPinForMode('live', 'v1.3-dual', 'B', 'int8', evilPins)).toThrow();
    expect(() => resolveModelPinForMode('studio', 'v1.3-dual', 'B', 'int8', evilPins)).toThrow();
  });

  it('validateManifestDspContract rejects manifest.model_variant === v1.3-studiosym in live mode even when lookahead === 2', () => {
    const spoofedManifest = makeBaseManifest({
      schema_version: '1.3.0',
      model_variant: 'v1.3-studiosym',
      dsp_contract: {
        ...makeBaseManifest().dsp_contract,
        lookahead: 2,
        target_frame_index: 29,
        offline_symmetric: false,
      },
    });
    expect(() => validateManifestDspContract(spoofedManifest, 'v1.3-acousticpro', 'live')).toThrow(
      OFFLINE_MODEL_FORBIDDEN_IN_LIVE
    );
  });

  it('buildJsonExport & buildTxtChordChartExport preserve v1.2 schema/header while recording StudioSym variant, L_a=15, and studioCommitSha', () => {
    const sampleStudioResult: StudioAnalysisResult = {
      fileName: 'studio_song.wav',
      durationSec: 4.0,
      sampleRateHz: 22050,
      numFrames: 86,
      meanTuningCents: -1.5,
      tuning: 'eadgbe',
      profile: 'beginner',
      activeCapo: 0,
      totalVoicingCost: 1.25,
      segments: [
        {
          index: 0,
          startFrame: 0,
          durationFrames: 86,
          startSec: 0,
          endSec: 4.0,
          state: 0,
          bass: 0,
          symbol: 'C',
          harte: 'C:maj',
          voicing: {
            state: 0,
            tuning: 'eadgbe',
            capo: 0,
            frets: [-1, 3, 2, 0, 1, 0],
            fingers: [0, 3, 2, 0, 1, 0],
            barre: 'none',
            is_open_anchor: true,
            span_mm: 52.4,
            cost_total: 1.25,
          },
        },
      ],
      autoCapo: {
        bestCapo: 0,
        bestObjective: 1.25,
        capoObjectives: [{ capo: 0, objective: 1.25 }],
        bestVoicings: [],
      },
      timings: { dspMs: 10, inferMs: 25, hsmmMs: 4, voicingMs: 2, totalMs: 41, rtf: 0.01 },
    };

    const exportMeta = {
      track: 'B' as const,
      precision: 'int8' as const,
      commitSha: FAKE_SHA40_SS,
      license: 'MIT',
      variant: 'v1.3-studiosym' as const,
      lookahead: 15,
    };

    const parsedJson = JSON.parse(buildJsonExport(sampleStudioResult, exportMeta));
    expect(parsedJson.schema).toBe('fretcraft.studio.export.v1.2');
    expect(parsedJson.model.variant).toBe('v1.3-studiosym');
    expect(parsedJson.model.lookahead).toBe(15);
    expect(parsedJson.model.hf_commit_sha).toBe(FAKE_SHA40_SS);

    const txtChart = buildTxtChordChartExport(sampleStudioResult, exportMeta);
    expect(txtChart).toContain('FretCraft Studio v1.2 — Guitar Chord & Voicing Chart');
    expect(txtChart).toContain(FAKE_SHA40_SS.slice(0, 10));
    expect(txtChart).toContain('v1.3-studiosym');
    expect(txtChart).toContain('L_a=15');
  });

  it('verifies worker concurrency, diagnose live guard, SHA-256 pre-load order, and FileStudioView studioCommitSha wiring', () => {
    const workerSrc = fs.readFileSync(
      path.join(WEB_ROOT, 'src', 'workers', 'fretcraft.worker.ts'),
      'utf8'
    );

    // 1. handleLiveDiagnosePcm enforces OFFLINE_MODEL_FORBIDDEN_IN_LIVE guard
    const diagStart = workerSrc.indexOf('async function handleLiveDiagnosePcm');
    expect(diagStart).toBeGreaterThan(-1);
    const diagHead = workerSrc.slice(diagStart, diagStart + 1100);
    expect(diagHead).toContain('assertVariantAllowedInMode');
    expect(diagHead).toContain('OFFLINE_MODEL_FORBIDDEN_IN_LIVE');

    // 2. loadSlotFromPin calls fetchVerifiedPinnedAsset BEFORE ort.InferenceSession.create
    const loadSlotStart = workerSrc.indexOf('async function loadSlotFromPin');
    const loadSlotEnd = workerSrc.indexOf('async function handleInitModel', loadSlotStart);
    expect(loadSlotStart).toBeGreaterThan(-1);
    expect(loadSlotEnd).toBeGreaterThan(loadSlotStart);
    const loadSlotBody = workerSrc.slice(loadSlotStart, loadSlotEnd);
    const fetchIdx = loadSlotBody.indexOf('fetchVerifiedPinnedAsset');
    const createIdx = loadSlotBody.indexOf('ort.InferenceSession.create');
    expect(fetchIdx).toBeGreaterThan(-1);
    expect(createIdx).toBeGreaterThan(fetchIdx);

    // 3. stopLiveBeforeLiveSlotSwap awaits drainLivePromise BEFORE resetLiveObjects
    const stopStart = workerSrc.indexOf('async function stopLiveBeforeLiveSlotSwap');
    const stopEnd = workerSrc.indexOf('async function loadSlotFromPin', stopStart);
    expect(stopStart).toBeGreaterThan(-1);
    expect(stopEnd).toBeGreaterThan(stopStart);
    const stopBody = workerSrc.slice(stopStart, stopEnd);
    const awaitDrainIdx = stopBody.indexOf('await drainLivePromise');
    const resetIdx = stopBody.indexOf('resetLiveObjects()');
    expect(awaitDrainIdx).toBeGreaterThan(-1);
    expect(resetIdx).toBeGreaterThan(awaitDrainIdx);

    // 4. Borrow tracking & initModelQueue serialization exist
    expect(workerSrc).toContain('function borrowSession');
    expect(workerSrc).toContain('async function unborrowSession');
    expect(workerSrc).toContain('function borrowHsmm');
    expect(workerSrc).toContain('function unborrowHsmm');
    expect(workerSrc).toContain('initModelQueue');

    // 5. FileStudioView wires studioCommitSha fallback cleanly
    const studioViewSrc = fs.readFileSync(
      path.join(WEB_ROOT, 'src', 'components', 'FileStudioView.tsx'),
      'utf8'
    );
    expect(studioViewSrc).toContain('modelStatus.studioCommitSha ?? modelStatus.commitSha');

    // 6. RFC-0015 (S5 + S8 + S9): Per-slot lazy loading guard & decoupled live music/audio handlers
    expect(workerSrc).toContain('function handleLiveMusicConfig');
    expect(workerSrc).toContain('function handleLiveAudioConfig');
    expect(workerSrc).toContain('set_live_agc_controls');
    expect(workerSrc).toContain('set_auto_calibrate');
    expect(workerSrc).toContain("activeRequestedGeneration === 'v1.3-dual' ? slots.studio");
  });

  it('syncTelemetryModelStatus tracks active-route slot readiness without coercing unloaded v1.3 peer slot to v1.2', () => {
    const livePin = resolveModelPinForMode('live', 'v1.3-dual', 'B', 'int8');
    const studioPin = resolveModelPinForMode('studio', 'v1.3-dual', 'B', 'int8');
    const baseStatus = {
      ready: true,
      loading: false,
      liveReady: true,
      studioReady: false,
      liveLoading: false,
      studioLoading: false,
      track: 'B' as const,
      precision: 'int8' as const,
      generation: 'v1.3-dual' as const,
      commitSha: livePin.commitSha,
      studioCommitSha: studioPin.commitSha,
      repoId: livePin.repoId,
      license: 'MIT',
      btcFree: true,
      source: 'network' as const,
      sha256Verified: true,
      modelSha256: livePin.modelFile.sha256,
      modelSizeBytes: livePin.modelFile.size_bytes,
      progress: { stage: 'ready' as const, loadedBytes: 1, totalBytes: 1, percent: 100 },
      error: null,
      ortConfig: { numThreads: 1, proxy: false, crossOriginIsolated: false },
    };

    const tel = initTelemetryHook();
    syncTelemetryModelStatus(baseStatus, 2, 'live');
    expect(tel.modelReady).toBe(true);
    expect(tel.liveVariant).toBe('v1.3-acousticpro');
    expect(tel.studioVariant).toBe('v1.3-studiosym');
    expect(tel.studioLookahead).toBe(15);
    expect(tel.commitSha).toBe(livePin.commitSha);

    syncTelemetryModelStatus(baseStatus, 2, 'studio');
    expect(tel.modelReady).toBe(false);
    expect(tel.studioVariant).toBe('v1.3-studiosym');
    expect(tel.commitSha).toBe(studioPin.commitSha);
  });
});
