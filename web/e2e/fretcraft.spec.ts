import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, expect, test, type Page } from '@playwright/test';
import {
  buildQuietLaptopMicGuitarPcm48k,
  buildSuiteA2IntentionalExtensionsPcm48k,
  createTempBeginnerAcousticCAmDmWav,
  createTempNoisyRoomGuitarWav,
  createTempQuietLaptopMicGuitarWav,
  createTempStrumFingerLiftWav,
  createTempSuiteA1PureTriadsWav,
  createTempSuiteA2IntentionalExtensionsWav,
  createTempSuiteA3ArtifactsAndSoloWav,
  createTempSuiteA4TuningsCapoDetuneWav,
  createTempSynthGuitarWav,
  SUITE_A1_TRIAD_SPECS,
  SUITE_A2_EXTENSION_SPECS,
  SUITE_A4_SPECS,
  type TempSynthWavHandle,
} from './synthGuitarWav';
import type { LiveDiagnostic4WayReport } from '../src/types/fretcraft';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const BENCH_DIR = path.join(REPO_ROOT, 'docs', 'paper', '06_web_benchmark');
const HOP_MS = (1024 / 22050) * 1000; // 46.4399 ms

interface TelemetrySnapshot {
  version: string;
  modelReady: boolean;
  track: string;
  precision: string;
  commitSha: string;
  crossOriginIsolated: boolean;
  ortNumThreads: number;
  ortProxy: boolean;
  viterbiLag: number;
  latest: {
    rtf: number;
    infer_ms: number;
    dsp_ms: number;
    queue_depth: number;
    tuning_cents: number;
    tentative_symbol: string;
    committed_symbol: string;
    updated_at_perf_ms: number;
  };
  samples: Array<{
    perf_ms: number;
    frame_index: number;
    timestamp_sec: number;
    rtf: number;
    infer_ms: number;
    dsp_ms: number;
    queue_depth: number;
    gate_open: boolean;
    rms_db: number;
    agc_gain_db?: number;
    harmonicity_score: number;
    spectral_flatness: number;
    detection_mode?: string;
    stage_state?: string;
    verified_confidence?: number;
    chroma_agreement?: number;
    rejected_count?: number;
    last_reject_reason?: string;
    stability_preset?: string;
    stability_enabled?: boolean;
    vocab_mode?: string;
    polyphony_neff?: number;
    solo_likely?: boolean;
    transient_hold_active?: boolean;
    confirm_streak?: number;
    smoothed_margin?: number;
    spurious_flip_count?: number;
    suppressed_flicker_count?: number;
    tuning_cents?: number;
    tentative_symbol: string;
    committed_symbol: string;
  }>;
  audioOnsets: Array<{ perfMs: number; dbfs: number }>;
  chordChanges: Array<{
    perfMs: number;
    frameIndex: number;
    kind: 'tentative' | 'committed';
    symbol: string;
    harte: string;
    confidence: number;
    viterbiLag: number;
  }>;
  domUpdates: Array<{
    perfMs: number;
    kind: 'tentative' | 'committed';
    symbol: string;
    viterbiLag: number;
  }>;
}

interface LatencyStats {
  count: number;
  p50: number;
  p95: number;
  mean: number;
  min: number;
  max: number;
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function summarize(values: number[]): LatencyStats {
  if (values.length === 0) {
    return { count: 0, p50: 0, p95: 0, mean: 0, min: 0, max: 0 };
  }
  const sum = values.reduce((a, b) => a + b, 0);
  return {
    count: values.length,
    p50: Number(percentile(values, 50).toFixed(3)),
    p95: Number(percentile(values, 95).toFixed(3)),
    mean: Number((sum / values.length).toFixed(3)),
    min: Number(Math.min(...values).toFixed(3)),
    max: Number(Math.max(...values).toFixed(3)),
  };
}

/**
 * Computes empirical end-to-end latency (`latency_e2e_ms`) from AudioWorklet acoustic onset
 * arrival (`audioOnsets[i].perfMs`) to the matching React DOM chord paint (`domUpdates`) or
 * Worker telemetry transition (`chordChanges`).
 */
function computeEmpiricalE2eLatencies(
  snap: TelemetrySnapshot,
  kind: 'tentative' | 'committed',
  targetLag?: number
): number[] {
  const updates = snap.domUpdates.filter(
    (u) => u.kind === kind && (targetLag === undefined || u.viterbiLag === targetLag)
  );
  const latencies: number[] = [];

  for (const onset of snap.audioOnsets) {
    // Determine symbol displayed immediately prior to this acoustic onset
    let symBefore = 'N';
    for (const u of updates) {
      if (u.perfMs <= onset.perfMs) {
        symBefore = u.symbol;
      } else {
        break;
      }
    }

    // Match the first non-N DOM chord transition triggered by this onset within [40 ms .. 1400 ms]
    const match = updates.find(
      (u) =>
        u.perfMs > onset.perfMs + 40 &&
        u.perfMs <= onset.perfMs + 1400 &&
        u.symbol !== 'N' &&
        u.symbol !== '—' &&
        (symBefore === 'N' || symBefore === '—' || u.symbol !== symBefore)
    );
    if (match) {
      latencies.push(Number((match.perfMs - onset.perfMs).toFixed(2)));
    }
  }
  return latencies;
}

/**
 * Measures end-to-end onset latency strictly on real chord-transition onsets (`expectedOnsetSecs`),
 * ignoring mid-bar same-chord re-strums where `symBefore === expectedSym` (e.g., t=2.05s in Suite A1).
 */
function computeChordTransitionE2eLatencies(
  snap: TelemetrySnapshot,
  kind: 'tentative' | 'committed',
  expectedOnsetSecs: number[],
  targetLag?: number
): number[] {
  const updates = snap.domUpdates.filter(
    (u) => u.kind === kind && (targetLag === undefined || u.viterbiLag === targetLag)
  );
  if (snap.samples.length === 0) return [];

  const perfToStreamSec = (perfMs: number): number => {
    let best = snap.samples[0];
    let bestD = Math.abs(best.perf_ms - perfMs);
    for (const s of snap.samples) {
      const d = Math.abs(s.perf_ms - perfMs);
      if (d < bestD) {
        best = s;
        bestD = d;
      }
    }
    return best.timestamp_sec + (perfMs - best.perf_ms) / 1000;
  };

  const latencies: number[] = [];
  for (const targetSec of expectedOnsetSecs) {
    const candidates = snap.audioOnsets.filter((o) => {
      const t = perfToStreamSec(o.perfMs);
      return t >= targetSec - 0.25 && t <= targetSec + 0.35;
    });
    if (candidates.length === 0) continue;
    const onset = candidates[0];

    let symBefore = 'N';
    for (const u of updates) {
      if (u.perfMs <= onset.perfMs) {
        symBefore = u.symbol;
      } else {
        break;
      }
    }

    const match = updates.find(
      (u) =>
        u.perfMs > onset.perfMs + 40 &&
        u.perfMs <= onset.perfMs + 1400 &&
        u.symbol !== 'N' &&
        u.symbol !== '—' &&
        (symBefore === 'N' || symBefore === '—' || u.symbol !== symBefore)
    );
    if (match) {
      latencies.push(Number((match.perfMs - onset.perfMs).toFixed(2)));
    }
  }
  return latencies;
}

function attachErrorGuards(page: Page): { consoleErrors: string[]; pageErrors: string[] } {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      consoleErrors.push(msg.text());
    }
  });
  page.on('pageerror', (err) => {
    pageErrors.push(err.message || String(err));
  });
  return { consoleErrors, pageErrors };
}

async function waitForModelReady(page: Page): Promise<TelemetrySnapshot> {
  await expect(page.getByTestId('model-sha-badge')).toBeVisible({ timeout: 90_000 });
  const snap = await page.evaluate(() => window.__FRETCRAFT_TELEMETRY__ as TelemetrySnapshot);
  expect(snap.modelReady).toBe(true);
  return snap;
}

async function readTelemetry(page: Page): Promise<TelemetrySnapshot> {
  return page.evaluate(() => window.__FRETCRAFT_TELEMETRY__ as TelemetrySnapshot);
}

const benchmarkRecord: Record<string, unknown> = {
  schema_version: '1.2.0',
  generated_at: new Date().toISOString(),
  hop_ms: Number(HOP_MS.toFixed(4)),
  scenarios: {},
};

let wavHandle: TempSynthWavHandle;
let noisyWavHandle: TempSynthWavHandle;
let strumWavHandle: TempSynthWavHandle;
let quietLaptopWavHandle: TempSynthWavHandle;
let suiteA1WavHandle: TempSynthWavHandle;
let suiteA2WavHandle: TempSynthWavHandle;
let suiteA3WavHandle: TempSynthWavHandle;
let suiteA4WavHandle: TempSynthWavHandle;
let beginnerWavHandle: TempSynthWavHandle;
const phase06gResults: Record<string, unknown> = {};

test.describe.serial('FretCraft Studio v1.2 — Stage 06B/06C/06D/06F/06G/06H Playwright E2E & Benchmarks', () => {
  test.beforeAll(() => {
    wavHandle = createTempSynthGuitarWav();
    noisyWavHandle = createTempNoisyRoomGuitarWav();
    strumWavHandle = createTempStrumFingerLiftWav();
    quietLaptopWavHandle = createTempQuietLaptopMicGuitarWav();
    suiteA1WavHandle = createTempSuiteA1PureTriadsWav();
    suiteA2WavHandle = createTempSuiteA2IntentionalExtensionsWav();
    suiteA3WavHandle = createTempSuiteA3ArtifactsAndSoloWav();
    suiteA4WavHandle = createTempSuiteA4TuningsCapoDetuneWav();
    beginnerWavHandle = createTempBeginnerAcousticCAmDmWav();
  });

  test.afterAll(() => {
    for (const h of [
      wavHandle,
      noisyWavHandle,
      strumWavHandle,
      quietLaptopWavHandle,
      suiteA1WavHandle,
      suiteA2WavHandle,
      suiteA3WavHandle,
      suiteA4WavHandle,
      beginnerWavHandle,
    ]) {
      if (h) h.cleanup();
    }
    if (process.env.FRETCRAFT_WRITE_BENCH === '1') {
      fs.mkdirSync(BENCH_DIR, { recursive: true });
      const jsonPath = path.join(BENCH_DIR, 'phase06b_playwright_benchmark.json');
      fs.writeFileSync(jsonPath, `${JSON.stringify(benchmarkRecord, null, 2)}\n`, 'utf-8');

      // Also emit clean tabular CSV for paper tables & fig6
      const sc = benchmarkRecord.scenarios as Record<string, Record<string, unknown>>;
      const desktop = sc.scenario3_live_desktop as Record<string, unknown> | undefined;
      const mobile = sc.scenario4_mobile_cdp_4x as Record<string, unknown> | undefined;

      const rows: string[] = [
        'environment,cpu_throttle,metric_scope,dsp_p50_ms,dsp_p95_ms,infer_p50_ms,infer_p95_ms,total_hop_p50_ms,total_hop_p95_ms,rtf_p50,rtf_p95,queue_depth_p95,e2e_tentative_p50_ms,e2e_tentative_p95_ms,e2e_lv1_p50_ms,e2e_lv1_p95_ms,e2e_lv2_p50_ms,e2e_lv2_p95_ms',
      ];
      if (desktop) {
        const dDsp = desktop.dsp_ms as LatencyStats;
        const dInf = desktop.infer_ms as LatencyStats;
        const dTot = desktop.total_hop_ms as LatencyStats;
        const dRtf = desktop.rtf as LatencyStats;
        const dQ = desktop.queue_depth as LatencyStats;
        const dTent = desktop.latency_e2e_tentative_ms as LatencyStats;
        const dLv1 = desktop.latency_e2e_lv1_ms as LatencyStats;
        const dLv2 = desktop.latency_e2e_lv2_ms as LatencyStats;
        rows.push(
          [
            'desktop_chromium_wasm',
            '1x',
            'live_mic_int8',
            dDsp.p50,
            dDsp.p95,
            dInf.p50,
            dInf.p95,
            dTot.p50,
            dTot.p95,
            dRtf.p50,
            dRtf.p95,
            dQ.p95,
            dTent.p50,
            dTent.p95,
            dLv1.p50,
            dLv1.p95,
            dLv2.p50,
            dLv2.p95,
          ].join(',')
        );
      }
      if (mobile) {
        const mDsp = mobile.dsp_ms as LatencyStats;
        const mInf = mobile.infer_ms as LatencyStats;
        const mTot = mobile.total_hop_ms as LatencyStats;
        const mRtf = mobile.rtf as LatencyStats;
        const mQ = mobile.queue_depth as LatencyStats;
        const mTent = mobile.latency_e2e_tentative_ms as LatencyStats;
        const mLv1 = mobile.latency_e2e_lv1_ms as LatencyStats;
        const mLv2 = mobile.latency_e2e_lv2_ms as LatencyStats;
        rows.push(
          [
            'mobile_cdp_4x_wasm',
            '4x',
            'live_mic_int8',
            mDsp.p50,
            mDsp.p95,
            mInf.p50,
            mInf.p95,
            mTot.p50,
            mTot.p95,
            mRtf.p50,
            mRtf.p95,
            mQ.p95,
            mTent.p50,
            mTent.p95,
            mLv1.p50,
            mLv1.p95,
            mLv2.p50,
            mLv2.p95,
          ].join(',')
        );
      }
      fs.writeFileSync(
        path.join(BENCH_DIR, 'phase06b_browser_latency.csv'),
        `${rows.join('\n')}\n`,
        'utf-8'
      );
    }
  });

  test('Scenario 1: Model Load, WebCrypto SHA-256, COOP/COEP OFF, & Cache API Offline Reload', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = attachErrorGuards(page);

    const firstLoadOnnxRequests: string[] = [];
    const reloadOnnxRequests: string[] = [];
    let isReloadPhase = false;

    page.on('request', (req) => {
      if (req.url().endsWith('.onnx')) {
        if (isReloadPhase) reloadOnnxRequests.push(req.url());
        else firstLoadOnnxRequests.push(req.url());
      }
    });

    const t0 = Date.now();
    await page.goto('/');
    const snap1 = await waitForModelReady(page);
    const coldLoadMs = Date.now() - t0;

    // Hard verification: COOP/COEP OFF (`window.crossOriginIsolated === false`) & ORT numThreads=1
    const isolated = await page.evaluate(() => window.crossOriginIsolated);
    expect(isolated).toBe(false);
    expect(snap1.crossOriginIsolated).toBe(false);
    expect(snap1.ortNumThreads).toBe(1);
    expect(snap1.ortProxy).toBe(false);
    expect(snap1.track).toBe('B');
    expect(snap1.precision).toBe('int8');
    expect(snap1.commitSha).toBe('a8a69a343e156ddd2557442330c398e3bf5876c1');
    expect(firstLoadOnnxRequests.length).toBe(1);

    // Reload and verify 100% Browser Cache API hit with ZERO network `.onnx` fetch
    isReloadPhase = true;
    const tReload0 = Date.now();
    await page.reload();
    await waitForModelReady(page);
    const cacheReloadMs = Date.now() - tReload0;

    await expect(page.getByTestId('model-cache-badge')).toBeVisible();
    expect(reloadOnnxRequests.length).toBe(0);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    (benchmarkRecord.scenarios as Record<string, unknown>).scenario1_cache_and_coop = {
      passed: true,
      cross_origin_isolated: isolated,
      ort_num_threads: snap1.ortNumThreads,
      ort_proxy: snap1.ortProxy,
      track: snap1.track,
      precision: snap1.precision,
      commit_sha: snap1.commitSha,
      cold_load_ms: coldLoadMs,
      cache_reload_ms: cacheReloadMs,
      cold_onnx_network_requests: firstLoadOnnxRequests.length,
      reload_onnx_network_requests: reloadOnnxRequests.length,
      console_errors: consoleErrors.length,
      page_errors: pageErrors.length,
    };
  });

  test('Scenario 2: File Studio E2E (HSMM + 5 Tunings + DP + Auto-Capo + A-B Loop + Exports)', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = attachErrorGuards(page);

    await page.goto('/studio');
    await waitForModelReady(page);

    // Upload deterministic OS-temp polyphonic guitar WAV
    await page.getByTestId('studio-file-input').setInputFiles(wavHandle.wavPath);

    // Wait until Factored HSMM + Voicing finishes and export buttons appear
    await expect(page.getByTestId('studio-export-lab')).toBeVisible({ timeout: 90_000 });

    // Verify SVG fretboard rendered, chord segments detected, and Chord Tone Composition panel populated
    await expect(page.locator('svg[aria-label*="fretboard diagram"]')).toBeVisible();
    await expect(page.getByTestId('chord-composition-panel')).toBeVisible();
    await expect(page.getByTestId('composition-tones')).toContainText('C');
    await expect(page.getByTestId('composition-tones')).toContainText('E');
    await expect(page.getByTestId('composition-tones')).toContainText('G');
    const segCount = await page.locator('.segment-chip').count();
    expect(segCount).toBeGreaterThanOrEqual(3);

    // Capture high-DPI File Studio screenshot for fig7 when requested
    const fig7Dir = process.env.FRETCRAFT_CAPTURE_FIG7_DIR;
    if (fig7Dir) {
      const hiDpiCtx = await page.context().browser()!.newContext({
        viewport: { width: 1280, height: 980 },
        deviceScaleFactor: 2,
      });
      try {
        const hiPage = await hiDpiCtx.newPage();
        await hiPage.goto('http://127.0.0.1:4173/studio');
        await waitForModelReady(hiPage);
        await hiPage.getByTestId('studio-file-input').setInputFiles(wavHandle.wavPath);
        await expect(hiPage.getByTestId('studio-export-lab')).toBeVisible({ timeout: 90_000 });
        await hiPage.waitForTimeout(350);
        fs.mkdirSync(fig7Dir, { recursive: true });
        await hiPage.screenshot({
          path: path.join(fig7Dir, 'fig7_studio.png'),
          fullPage: true,
        });
      } finally {
        await hiDpiCtx.close();
      }
    }

    const mobileDir = process.env.FRETCRAFT_CAPTURE_MOBILE_DIR;
    if (mobileDir) {
      const mobCtx = await page.context().browser()!.newContext({
        viewport: { width: 390, height: 844 },
        deviceScaleFactor: 2,
        isMobile: true,
        hasTouch: true,
        permissions: ['microphone'],
      });
      try {
        const mobPage = await mobCtx.newPage();
        await mobPage.goto('http://127.0.0.1:4173/studio');
        await waitForModelReady(mobPage);
        await mobPage.getByTestId('studio-file-input').setInputFiles(wavHandle.wavPath);
        await expect(mobPage.getByTestId('studio-export-lab')).toBeVisible({ timeout: 90_000 });
        await mobPage.waitForTimeout(350);
        fs.mkdirSync(mobileDir, { recursive: true });
        await mobPage.screenshot({
          path: path.join(mobileDir, 'mobile_studio.png'),
          fullPage: true,
        });
      } finally {
        await mobCtx.close();
      }
    }

    // Switch tunings: EADGBE -> Drop-D -> DADGAD (verify fretboard & composition strings update)
    const tuningSelect = page.locator('#studio-tuning-select');
    await tuningSelect.selectOption('drop_d');
    await expect(page.locator('.fretboard-card')).toContainText('D-A-D-G-B-e');
    await expect(page.getByTestId('composition-strings')).toContainText('S6 (D)');
    await tuningSelect.selectOption('dadgad');
    await expect(page.locator('.fretboard-card')).toContainText('D-A-D-G-A-d');
    await expect(page.getByTestId('composition-strings')).toContainText('S2 (A)');
    await tuningSelect.selectOption('eadgbe');

    // Switch DP profile: Beginner -> Intermediate/Advanced
    const profileSelect = page.locator('#studio-profile-select');
    await profileSelect.selectOption('intermediate_advanced');
    await profileSelect.selectOption('beginner');

    // Activate Smart Auto-Capo
    await page.getByTestId('studio-autocapo-apply').click();
    await expect(page.locator('.capo-col')).toHaveCount(8);

    // Test Speed & A-B loop controls
    await page.getByTestId('studio-speed-0.75').click();
    await expect(page.getByTestId('studio-speed-0.75')).toHaveClass(/selected/);
    await page.getByTestId('studio-set-a').click();
    await expect(page.getByTestId('studio-set-a')).toHaveClass(/selected/);

    // Verify client-side Blob downloads: .lab, .json, .txt
    const [labDl] = await Promise.all([
      page.waitForEvent('download'),
      page.getByTestId('studio-export-lab').click(),
    ]);
    const labText = fs.readFileSync((await labDl.path())!, 'utf-8');
    expect(labDl.suggestedFilename()).toMatch(/\.lab$/);
    expect(labText.trim().split('\n').length).toBeGreaterThanOrEqual(3);
    expect(labText).toMatch(/\d+\.\d{4}\t\d+\.\d{4}\t/);

    const [jsonDl] = await Promise.all([
      page.waitForEvent('download'),
      page.getByTestId('studio-export-json').click(),
    ]);
    const jsonParsed = JSON.parse(fs.readFileSync((await jsonDl.path())!, 'utf-8'));
    expect(jsonDl.suggestedFilename()).toMatch(/\.json$/);
    expect(jsonParsed.schema).toBe('fretcraft.studio.export.v1.2');
    expect(jsonParsed.segments.length).toBe(segCount);
    const firstMusicSeg = jsonParsed.segments.find((s: { symbol: string }) => s.symbol === 'C');
    expect(firstMusicSeg?.notes).toEqual(['C', 'E', 'G']);

    const [txtDl] = await Promise.all([
      page.waitForEvent('download'),
      page.getByTestId('studio-export-txt').click(),
    ]);
    const txtContent = fs.readFileSync((await txtDl.path())!, 'utf-8');
    expect(txtDl.suggestedFilename()).toMatch(/\.txt$/);
    expect(txtContent).toContain('FretCraft Studio v1.2');

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    (benchmarkRecord.scenarios as Record<string, unknown>).scenario2_file_studio = {
      passed: true,
      detected_segments: segCount,
      exports_verified: {
        lab_bytes: Buffer.byteLength(labText, 'utf-8'),
        json_bytes: Buffer.byteLength(JSON.stringify(jsonParsed), 'utf-8'),
        txt_bytes: Buffer.byteLength(txtContent, 'utf-8'),
      },
      tunings_verified: ['eadgbe', 'drop_d', 'dadgad'],
      auto_capo_bars: 8,
      console_errors: consoleErrors.length,
      page_errors: pageErrors.length,
    };
  });

  test('Scenario 3: Desktop Live Mic E2E — RTF & Empirical latency_e2e_ms (Tentative, L_v=1, L_v=2)', async () => {
    const browser = await chromium.launch({
      headless: true,
      args: [
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        `--use-file-for-fake-audio-capture=${wavHandle.wavPath}`,
      ],
    });

    try {
      const context = await browser.newContext({
        viewport: { width: 1280, height: 860 },
        deviceScaleFactor: 1,
        permissions: ['microphone'],
      });
      const page = await context.newPage();
      const { consoleErrors, pageErrors } = attachErrorGuards(page);

      await page.goto('http://127.0.0.1:4173/');
      await waitForModelReady(page);

      const isolated = await page.evaluate(() => window.crossOriginIsolated);
      expect(isolated).toBe(false);

      // Phase A: Explicit Streaming + Standard vocab with L_v = 2 (measures Tentative + Committed L_v = 2 + steady-state RTF)
      await page.getByTestId('detection-mode-streaming').click();
      await page.getByTestId('vocab-mode-standard').click();
      await page.getByTestId('live-mic-toggle').click();
      await expect(page.getByTestId('committed-chord-symbol')).toHaveText(/^(C|G|Am|F)$/, {
        timeout: 15_000,
      });
      await expect(page.getByTestId('chord-composition-panel')).toBeVisible();
      await expect(page.getByTestId('composition-tones')).toContainText(/[A-G]/);
      await page.waitForTimeout(8_800);
      const snapLv2 = await readTelemetry(page);

      // Phase B: Switch to L_v = 1 and collect another full ~9.5s cycle
      await page.getByTestId('lag-btn-1').click();
      await page.evaluate(() => window.__FRETCRAFT_TELEMETRY__?.reset());
      await page.waitForTimeout(9_500);
      const snapLv1 = await readTelemetry(page);

      await page.getByTestId('live-mic-toggle').click();

      // Optional separate HiDPI (2x) Live Mic screenshot for fig7 so measurement stays unperturbed at 1x DPR
      const fig7Dir = process.env.FRETCRAFT_CAPTURE_FIG7_DIR;
      if (fig7Dir) {
        const hiCtx = await browser.newContext({
          viewport: { width: 1280, height: 1060 },
          deviceScaleFactor: 2,
          permissions: ['microphone'],
        });
        try {
          const hiPage = await hiCtx.newPage();
          await hiPage.goto('http://127.0.0.1:4173/');
          await waitForModelReady(hiPage);
          await hiPage.getByTestId('detection-mode-streaming').click();
          await hiPage.getByTestId('vocab-mode-standard').click();
          await hiPage.getByTestId('live-mic-toggle').click();
          await expect(hiPage.getByTestId('committed-chord-symbol')).toHaveText(/^(C|G|Am|F)$/, {
            timeout: 15_000,
          });
          // Wait briefly for chord stability, confirm still active chord (not rest gap), then capture immediately
          await hiPage.waitForTimeout(180);
          await expect(hiPage.getByTestId('committed-chord-symbol')).toHaveText(/^(C|G|Am|F)$/, {
            timeout: 10_000,
          });
          fs.mkdirSync(fig7Dir, { recursive: true });
          await hiPage.screenshot({
            path: path.join(fig7Dir, 'fig7_live_mic.png'),
            fullPage: true,
          });
          await expect(hiPage.getByTestId('composition-tones')).toContainText(/[A-G]/, {
            timeout: 5_000,
          });
          await hiPage.getByTestId('live-mic-toggle').click();
        } finally {
          await hiCtx.close();
        }
      }

      const mobileDir = process.env.FRETCRAFT_CAPTURE_MOBILE_DIR;
      if (mobileDir) {
        const mobCtx = await browser.newContext({
          viewport: { width: 390, height: 844 },
          deviceScaleFactor: 2,
          isMobile: true,
          hasTouch: true,
          permissions: ['microphone'],
        });
        try {
          const mobPage = await mobCtx.newPage();
          await mobPage.goto('http://127.0.0.1:4173/');
          await waitForModelReady(mobPage);
          await mobPage.getByTestId('detection-mode-streaming').click();
          await mobPage.getByTestId('vocab-mode-standard').click();
          await mobPage.getByTestId('live-mic-toggle').click();
          await expect(mobPage.getByTestId('committed-chord-symbol')).toHaveText(/^(C|G|Am|F)$/, {
            timeout: 15_000,
          });
          await expect(mobPage.getByTestId('composition-tones')).toContainText(/[A-G]/, {
            timeout: 5_000,
          });
          fs.mkdirSync(mobileDir, { recursive: true });
          await mobPage.screenshot({
            path: path.join(mobileDir, 'mobile_live.png'),
            fullPage: true,
          });
          await mobPage.getByTestId('live-mic-toggle').click();
        } finally {
          await mobCtx.close();
        }
      }

      const allSamples = [...snapLv2.samples, ...snapLv1.samples];
      // Discard first 5 warmup frames for steady-state per-hop metrics
      const steady = allSamples.slice(5);
      expect(steady.length).toBeGreaterThan(60);

      const dspStats = summarize(steady.map((s) => s.dsp_ms));
      const inferStats = summarize(steady.map((s) => s.infer_ms));
      const totalHopStats = summarize(steady.map((s) => s.dsp_ms + s.infer_ms));
      const rtfStats = summarize(steady.map((s) => s.rtf));
      const qStats = summarize(steady.map((s) => s.queue_depth));

      const e2eTent = summarize([
        ...computeEmpiricalE2eLatencies(snapLv2, 'tentative'),
        ...computeEmpiricalE2eLatencies(snapLv1, 'tentative'),
      ]);
      const e2eLv1 = summarize(computeEmpiricalE2eLatencies(snapLv1, 'committed', 1));
      const e2eLv2 = summarize(computeEmpiricalE2eLatencies(snapLv2, 'committed', 2));

      expect(snapLv2.chordChanges.length + snapLv1.chordChanges.length).toBeGreaterThan(0);
      // Verify real-time capability on single-threaded Desktop WASM; log exact <0.10x target honestly
      expect(rtfStats.p50).toBeLessThan(1.0);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);

      (benchmarkRecord.scenarios as Record<string, unknown>).scenario3_live_desktop = {
        passed: true,
        cross_origin_isolated: isolated,
        steady_frame_count: steady.length,
        audio_onsets_lv2: snapLv2.audioOnsets.length,
        audio_onsets_lv1: snapLv1.audioOnsets.length,
        dsp_ms: dspStats,
        infer_ms: inferStats,
        total_hop_ms: totalHopStats,
        rtf: rtfStats,
        queue_depth: qStats,
        latency_e2e_tentative_ms: e2eTent,
        latency_e2e_lv1_ms: e2eLv1,
        latency_e2e_lv2_ms: e2eLv2,
        target_rtf_lt_0_10_p50_passed: rtfStats.p50 < 0.1,
        target_e2e_lt_250ms_tentative_p50_passed: e2eTent.count > 0 && e2eTent.p50 < 250,
        target_e2e_lt_250ms_lv1_p50_passed: e2eLv1.count > 0 && e2eLv1.p50 < 250,
        target_e2e_lt_250ms_lv2_p50_passed: e2eLv2.count > 0 && e2eLv2.p50 < 250,
        detected_symbols_sample: [...new Set(snapLv2.chordChanges.map((c) => c.symbol))],
        console_errors: consoleErrors.length,
        page_errors: pageErrors.length,
      };
    } finally {
      await browser.close();
    }
  });

  test('Scenario 4: Mobile CDP 4x CPU Throttle (390x844) — Live Streaming Benchmark', async () => {
    const browser = await chromium.launch({
      headless: true,
      args: [
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        `--use-file-for-fake-audio-capture=${wavHandle.wavPath}`,
      ],
    });

    try {
      const context = await browser.newContext({
        viewport: { width: 390, height: 844 },
        isMobile: true,
        hasTouch: true,
        permissions: ['microphone'],
      });
      const page = await context.newPage();
      const { consoleErrors, pageErrors } = attachErrorGuards(page);

      await page.goto('http://127.0.0.1:4173/');
      await waitForModelReady(page);
      const ovInitial = await page.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth
      );
      expect(ovInitial).toBeLessThanOrEqual(1);

      // Engage Chrome DevTools Protocol 4x CPU throttling on BOTH page and Dedicated Module Worker
      const cdp = await context.newCDPSession(page);
      await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 });

      let workerTargetThrottled = false;
      try {
        const browserCdp = await browser.newBrowserCDPSession();
        const { targetInfos } = await browserCdp.send('Target.getTargets');
        for (const info of targetInfos) {
          if (info.type === 'worker' && info.url.includes('fretcraft.worker')) {
            const { sessionId } = await browserCdp.send('Target.attachToTarget', {
              targetId: info.targetId,
              flatten: false,
            });
            await browserCdp.send('Target.sendMessageToTarget', {
              sessionId,
              message: JSON.stringify({
                id: 1,
                method: 'Emulation.setCPUThrottlingRate',
                params: { rate: 4 },
              }),
            });
            workerTargetThrottled = true;
          }
        }
      } catch {
        // Fallback: page-level Emulation.setCPUThrottlingRate remains active
      }

      await page.getByTestId('detection-mode-streaming').click();
      await page.getByTestId('vocab-mode-standard').click();
      await page.getByTestId('live-mic-toggle').click();
      await page.waitForTimeout(9500);
      const snapLv2 = await readTelemetry(page);

      await page.getByTestId('lag-btn-1').click();
      await page.evaluate(() => window.__FRETCRAFT_TELEMETRY__?.reset());
      await page.waitForTimeout(7500);
      const snapLv1 = await readTelemetry(page);
      const ovRunning = await page.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth
      );
      expect(ovRunning).toBeLessThanOrEqual(1);

      await page.getByTestId('live-mic-toggle').click();
      await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 });

      const steady = [...snapLv2.samples, ...snapLv1.samples].slice(5);
      expect(steady.length).toBeGreaterThan(20);

      const dspStats = summarize(steady.map((s) => s.dsp_ms));
      const inferStats = summarize(steady.map((s) => s.infer_ms));
      const totalHopStats = summarize(steady.map((s) => s.dsp_ms + s.infer_ms));
      const rtfStats = summarize(steady.map((s) => s.rtf));
      const qStats = summarize(steady.map((s) => s.queue_depth));

      const e2eTent = summarize([
        ...computeEmpiricalE2eLatencies(snapLv2, 'tentative'),
        ...computeEmpiricalE2eLatencies(snapLv1, 'tentative'),
      ]);
      const e2eLv1 = summarize(computeEmpiricalE2eLatencies(snapLv1, 'committed', 1));
      const e2eLv2 = summarize(computeEmpiricalE2eLatencies(snapLv2, 'committed', 2));

      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);

      (benchmarkRecord.scenarios as Record<string, unknown>).scenario4_mobile_cdp_4x = {
        passed: true,
        viewport: '390x844',
        cpu_throttling_rate: 4,
        worker_target_throttled: workerTargetThrottled,
        steady_frame_count: steady.length,
        dsp_ms: dspStats,
        infer_ms: inferStats,
        total_hop_ms: totalHopStats,
        rtf: rtfStats,
        queue_depth: qStats,
        realtime_capable_rtf_lt_1_0_p50: rtfStats.p50 < 1.0,
        realtime_capable_rtf_lt_1_0_p95: rtfStats.p95 < 1.0,
        latency_e2e_tentative_ms: e2eTent,
        latency_e2e_lv1_ms: e2eLv1,
        latency_e2e_lv2_ms: e2eLv2,
        console_errors: consoleErrors.length,
        page_errors: pageErrors.length,
      };
    } finally {
      await browser.close();
    }
  });

  test('Scenario 5: /credits Route Legal Attributions & Bilingual ID/EN Switching', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = attachErrorGuards(page);

    await page.goto('/');
    await waitForModelReady(page);

    // Toggle ID -> EN -> ID
    await expect(page.locator('html')).toHaveAttribute('lang', 'id');
    await page.getByTestId('locale-toggle').click();
    await expect(page.locator('html')).toHaveAttribute('lang', 'en');
    await expect(page.getByTestId('nav-tab-credits')).toContainText('Licenses & Credits');

    // Navigate to /credits
    await page.getByTestId('nav-tab-credits').click();
    await expect(page).toHaveURL(/\/credits$/);

    const bodyText = await page.locator('main').innerText();
    const requiredAttributions = [
      'GuitarSet',
      'severyn-k/isolated-guitar-chords',
      'Guitar-TECHS',
      'LibriSpeech',
      'PaRIRset',
      'karoryfer.emilyguitar',
      'MuseScore_General.sf3',
      'AIR v1.4',
      'SLR28',
      'RWCP_*',
      'rubato',
      'rustfft',
      'onnxruntime-web',
      'CC-BY-NC-SA-4.0',
      'BTC-ISMIR19',
      'MIT',
    ];
    for (const token of requiredAttributions) {
      expect(bodyText).toContain(token);
    }

    // Switch back to ID on /credits and verify Indonesian heading
    await page.getByTestId('locale-toggle').click();
    await expect(page.locator('html')).toHaveAttribute('lang', 'id');
    await expect(page.locator('main')).toContainText('Kewajiban Lisensi');

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    (benchmarkRecord.scenarios as Record<string, unknown>).scenario5_credits_and_i18n = {
      passed: true,
      attributions_checked: requiredAttributions.length,
      locales_verified: ['id', 'en'],
      credits_route_verified: true,
      console_errors: consoleErrors.length,
      page_errors: pageErrors.length,
    };
  });

  test('Scenario 6: Anti-Noise Stack E2E (Gate OFF vs Gate ON on 50Hz Hum, Pink Noise, Knocks & Chords)', async () => {
    const runNoisyRoomPass = async (gateOn: boolean) => {
      const browser = await chromium.launch({
        headless: true,
        args: [
          '--use-fake-ui-for-media-stream',
          '--use-fake-device-for-media-stream',
          `--use-file-for-fake-audio-capture=${noisyWavHandle.wavPath}`,
        ],
      });
      try {
        const context = await browser.newContext({
          viewport: { width: 1280, height: 920 },
          permissions: ['microphone'],
        });
        const page = await context.newPage();
        const { consoleErrors, pageErrors } = attachErrorGuards(page);

        await page.goto('http://127.0.0.1:4173/');
        await waitForModelReady(page);
        await page.getByTestId('detection-mode-streaming').click();
        await page.getByTestId('vocab-mode-standard').click();

        const masterToggle = page.getByTestId('noise-gate-master-toggle');
        const isChecked = await masterToggle.isChecked();
        if (gateOn && !isChecked) await masterToggle.click();
        if (!gateOn && isChecked) await masterToggle.click();

        // Keep Scenario 6 focused on raw baseline (Gate OFF, Stability OFF, Auto-Gain OFF) vs full Gate ON
        const stabToggle = page.getByTestId('stability-master-toggle');
        if (!gateOn && (await stabToggle.isChecked())) {
          await stabToggle.click();
        }
        const agcToggle = page.getByTestId('live-agc-toggle');
        if (!gateOn && (await agcToggle.isChecked())) {
          await agcToggle.click();
        }

        // Ensure default Normal preset when Gate is ON
        if (gateOn) {
          await page.getByTestId('preset-normal').click();
        }

        await page.getByTestId('live-mic-toggle').click();
        // Verify Gate Status indicator updates live when mic runs
        await expect(page.getByTestId('gate-status-badge')).toBeVisible({ timeout: 15_000 });
        await page.waitForTimeout(14_200);
        const snap = await readTelemetry(page);
        await page.getByTestId('live-mic-toggle').click();

        expect(consoleErrors).toEqual([]);
        expect(pageErrors).toEqual([]);
        return snap;
      } finally {
        await browser.close();
      }
    };

    const analyzePass = (snap: TelemetrySnapshot) => {
      // Partition strictly by AudioContext stream timestamp inside the 14.0s noisy WAV:
      // Noise segments: [0.45s..2.95s] & [11.55s..13.70s]; Active chords: [3.65s..10.95s]
      const noiseSamples = snap.samples.filter(
        (s) =>
          (s.timestamp_sec >= 0.45 && s.timestamp_sec <= 2.95) ||
          (s.timestamp_sec >= 11.55 && s.timestamp_sec <= 13.70)
      );
      const chordSamples = snap.samples.filter(
        (s) => s.timestamp_sec >= 3.65 && s.timestamp_sec <= 10.95
      );
      const allSteady = snap.samples.slice(5);

      const nNoise = Math.max(noiseSamples.length, 1);
      const nChord = Math.max(chordSamples.length, 1);
      const noiseFpCommitted = noiseSamples.filter((s) => s.committed_symbol !== 'N' && s.committed_symbol !== '—').length;
      const noiseFpTentative = noiseSamples.filter((s) => s.tentative_symbol !== 'N' && s.tentative_symbol !== '—').length;
      const noiseGateOpen = noiseSamples.filter((s) => s.gate_open).length;

      const chordActiveCommitted = chordSamples.filter((s) => s.committed_symbol !== 'N' && s.committed_symbol !== '—').length;
      const chordGateOpen = chordSamples.filter((s) => s.gate_open).length;
      const detectedChords = [...new Set(chordSamples.map((s) => s.committed_symbol).filter((sym) => sym !== 'N' && sym !== '—'))];

      const e2eTent = summarize(computeEmpiricalE2eLatencies(snap, 'tentative'));
      const e2eLv2 = summarize(computeEmpiricalE2eLatencies(snap, 'committed', 2));

      return {
        total_frames: snap.samples.length,
        noise_frames: noiseSamples.length,
        chord_frames: chordSamples.length,
        noise_fp_committed_pct: Number(((noiseFpCommitted / nNoise) * 100).toFixed(2)),
        noise_fp_tentative_pct: Number(((noiseFpTentative / nNoise) * 100).toFixed(2)),
        noise_gate_open_pct: Number(((noiseGateOpen / nNoise) * 100).toFixed(2)),
        chord_active_committed_pct: Number(((chordActiveCommitted / nChord) * 100).toFixed(2)),
        chord_gate_open_pct: Number(((chordGateOpen / nChord) * 100).toFixed(2)),
        detected_chord_symbols: detectedChords,
        dsp_ms: summarize(allSteady.map((s) => s.dsp_ms)),
        infer_ms: summarize(allSteady.map((s) => s.infer_ms)),
        rtf: summarize(allSteady.map((s) => s.rtf)),
        latency_e2e_tentative_ms: e2eTent,
        latency_e2e_lv2_ms: e2eLv2,
      };
    };

    const snapOff = await runNoisyRoomPass(false);
    const snapOn = await runNoisyRoomPass(true);

    const resOff = analyzePass(snapOff);
    const resOn = analyzePass(snapOn);

    // Gate ON must crush noise false positives (Guardrail #3: <= 2.0%) and preserve C, G, Am, F chord detection
    expect(resOff.noise_frames).toBeGreaterThanOrEqual(40);
    expect(resOn.noise_frames).toBeGreaterThanOrEqual(40);
    expect(resOn.noise_fp_committed_pct).toBeLessThanOrEqual(2.0);
    expect(resOn.noise_fp_tentative_pct).toBeLessThan(10.0);
    expect(resOn.noise_fp_committed_pct).toBeLessThan(resOff.noise_fp_committed_pct);
    expect(resOn.chord_gate_open_pct).toBeGreaterThanOrEqual(75.0);
    const targetRootsFound = ['C', 'G', 'Am', 'F'].filter((sym) =>
      resOn.detected_chord_symbols.includes(sym)
    );
    expect(targetRootsFound.length).toBeGreaterThanOrEqual(3);

    if (process.env.FRETCRAFT_WRITE_06C_BENCH === '1') {
      fs.mkdirSync(BENCH_DIR, { recursive: true });
      const evalObj = {
        schema_version: '1.2.0',
        rfc: 'RFC-0006',
        generated_at: new Date().toISOString(),
        signal_spec: {
          sample_rate_hz: 48000,
          duration_sec: 14.0,
          noise_segments: '50 Hz hum (-35 dBFS) + Paul Kellet pink noise (-32 dBFS) + 2 percussive knocks',
          chord_progression: 'C -> G -> Am -> F (-18 dBFS over -46 dBFS ambient)',
        },
        gate_off: resOff,
        gate_on: resOn,
        comparison: {
          committed_fp_reduction_pp: Number(
            (resOff.noise_fp_committed_pct - resOn.noise_fp_committed_pct).toFixed(2)
          ),
          tentative_fp_reduction_pp: Number(
            (resOff.noise_fp_tentative_pct - resOn.noise_fp_tentative_pct).toFixed(2)
          ),
          dsp_p50_delta_ms: Number((resOn.dsp_ms.p50 - resOff.dsp_ms.p50).toFixed(3)),
          rtf_p50_delta: Number((resOn.rtf.p50 - resOff.rtf.p50).toFixed(4)),
          target_chords_detected_with_gate_on: targetRootsFound,
        },
      };
      fs.writeFileSync(
        path.join(BENCH_DIR, 'phase06c_noise_gate_eval.json'),
        `${JSON.stringify(evalObj, null, 2)}\n`,
        'utf-8'
      );
    }
  });

  test('Scenario 7: Smooth Live Tracking Stack E2E (Baseline OFF vs Responsive / Balanced / Ultra Stable)', async () => {
    type ModeSpec = {
      key: 'baseline_off' | 'responsive' | 'balanced' | 'ultra_stable';
      enabled: boolean;
      testId?: string;
    };

    const modes: ModeSpec[] = [
      { key: 'baseline_off', enabled: false },
      { key: 'responsive', enabled: true, testId: 'stability-responsive' },
      { key: 'balanced', enabled: true, testId: 'stability-balanced' },
      { key: 'ultra_stable', enabled: true, testId: 'stability-ultra' },
    ];

    const runStrumPass = async (mode: ModeSpec) => {
      const browser = await chromium.launch({
        headless: true,
        args: [
          '--use-fake-ui-for-media-stream',
          '--use-fake-device-for-media-stream',
          `--use-file-for-fake-audio-capture=${strumWavHandle.wavPath}`,
        ],
      });
      try {
        const context = await browser.newContext({
          viewport: { width: 1280, height: 960 },
          permissions: ['microphone'],
        });
        const page = await context.newPage();
        const { consoleErrors, pageErrors } = attachErrorGuards(page);

        await page.goto('http://127.0.0.1:4173/');
        await waitForModelReady(page);
        await page.getByTestId('detection-mode-streaming').click();
        await page.getByTestId('vocab-mode-standard').click();

        // Keep Stage 06C Normal Anti-Noise Gate active across all 4 passes for Stage 06D comparison
        await page.getByTestId('preset-normal').click();
        const stabToggle = page.getByTestId('stability-master-toggle');
        const isChecked = await stabToggle.isChecked();
        if (mode.enabled && !isChecked) await stabToggle.click();
        if (!mode.enabled && isChecked) await stabToggle.click();
        if (mode.enabled && mode.testId) {
          await page.getByTestId(mode.testId).click();
        }

        await page.getByTestId('live-mic-toggle').click();
        await page.waitForTimeout(13_200);
        const snap = await readTelemetry(page);
        await page.getByTestId('live-mic-toggle').click();

        expect(consoleErrors).toEqual([]);
        expect(pageErrors).toEqual([]);
        return snap;
      } finally {
        await browser.close();
      }
    };

    const gtTransitions = [0.8, 3.2, 5.6, 8.0, 10.32];
    const targetChords = ['C', 'G', 'Am', 'F'];
    const analyzeStrumPass = (snap: TelemetrySnapshot) => {
      const active = snap.samples.filter(
        (s) => s.timestamp_sec >= 0.45 && s.timestamp_sec <= 11.4
      );
      const steady = snap.samples.slice(5);

      const segments: Array<{ symbol: string; startSec: number; endSec: number; hops: number }> = [];
      for (const s of active) {
        const sym = s.committed_symbol;
        const last = segments[segments.length - 1];
        if (!last || last.symbol !== sym) {
          segments.push({ symbol: sym, startSec: s.timestamp_sec, endSec: s.timestamp_sec, hops: 1 });
        } else {
          last.endSec = s.timestamp_sec;
          last.hops += 1;
        }
      }

      const changeTimes = segments.slice(1).map((seg) => seg.startSec);
      const tolSec = 0.45;
      const matchedGt = new Set<number>();
      let spuriousChanges = 0;
      for (const t of changeTimes) {
        let bestIdx = -1;
        let bestDist = Infinity;
        for (let gIdx = 0; gIdx < gtTransitions.length; gIdx++) {
          if (matchedGt.has(gIdx)) continue;
          const d = Math.abs(t - gtTransitions[gIdx]);
          if (d <= tolSec && d < bestDist) {
            bestDist = d;
            bestIdx = gIdx;
          }
        }
        if (bestIdx >= 0) {
          matchedGt.add(bestIdx);
        } else {
          spuriousChanges += 1;
        }
      }
      const durMin = Math.max((11.4 - 0.45) / 60, 1e-6);
      const spurChgPerMin = Number((spuriousChanges / durMin).toFixed(2));
      const excessChgPerMin = Number(
        (Math.max(0, changeTimes.length - gtTransitions.length) / durMin).toFixed(2)
      );

      const nonNSymbols = segments.map((s) => s.symbol).filter((sym) => sym !== 'N' && sym !== '—');
      const strayChordCount = nonNSymbols.filter((sym) => !targetChords.includes(sym)).length;
      const orderedDetected = nonNSymbols.filter((sym) => targetChords.includes(sym));
      const allFourDetected = targetChords.every((sym) => nonNSymbols.includes(sym));

      let seqIdx = 0;
      for (const sym of orderedDetected) {
        if (sym === targetChords[seqIdx]) seqIdx += 1;
        if (seqIdx === targetChords.length) break;
      }
      const targetSeqOrdered = seqIdx === targetChords.length;

      const lastSample = snap.samples[snap.samples.length - 1];
      const e2eTent = summarize(computeEmpiricalE2eLatencies(snap, 'tentative'));
      const e2eLv2 = summarize(computeEmpiricalE2eLatencies(snap, 'committed', 2));

      return {
        total_committed_changes: changeTimes.length,
        spurious_changes_count: spuriousChanges,
        spurious_changes_per_min: spurChgPerMin,
        excess_changes_per_min: excessChgPerMin,
        stray_chord_segments: strayChordCount,
        non_n_segment_sequence: nonNSymbols,
        target_chords_detected: targetChords.filter((c) => nonNSymbols.includes(c)),
        all_target_chords_detected: allFourDetected,
        target_sequence_ordered: targetSeqOrdered,
        spurious_flip_count: lastSample?.spurious_flip_count ?? 0,
        suppressed_flicker_count: lastSample?.suppressed_flicker_count ?? 0,
        dsp_ms: summarize(steady.map((s) => s.dsp_ms)),
        infer_ms: summarize(steady.map((s) => s.infer_ms)),
        rtf: summarize(steady.map((s) => s.rtf)),
        latency_e2e_tentative_ms: e2eTent,
        latency_e2e_lv2_ms: e2eLv2,
      };
    };

    const results: Record<string, ReturnType<typeof analyzeStrumPass>> = {};
    for (const m of modes) {
      const snap = await runStrumPass(m);
      results[m.key] = analyzeStrumPass(snap);
    }

    expect(results.balanced.all_target_chords_detected).toBe(true);
    expect(results.balanced.target_sequence_ordered).toBe(true);
    expect(results.balanced.spurious_flip_count).toBe(0);
    expect(results.ultra_stable.all_target_chords_detected).toBe(true);
    expect(results.ultra_stable.target_sequence_ordered).toBe(true);
    expect(results.ultra_stable.spurious_flip_count).toBe(0);
    expect(results.balanced.spurious_changes_per_min).toBeLessThanOrEqual(
      results.baseline_off.spurious_changes_per_min
    );
    expect(results.ultra_stable.spurious_changes_per_min).toBeLessThanOrEqual(
      results.baseline_off.spurious_changes_per_min
    );
    expect(results.balanced.rtf.p50).toBeLessThan(1.0);

    if (process.env.FRETCRAFT_WRITE_06D_BENCH === '1') {
      fs.mkdirSync(BENCH_DIR, { recursive: true });
      const evalObj = {
        schema_version: '1.2.0',
        rfc: 'RFC-0007',
        generated_at: new Date().toISOString(),
        signal_spec: {
          sample_rate_hz: 48000,
          duration_sec: 13.0,
          strum_sweep_ms: 35,
          finger_lift_brush_ms: 80,
          chord_progression: 'C -> G -> Am -> F (-18 dBFS over -48 dBFS room floor)',
        },
        modes: results,
        comparison: {
          balanced_spur_chg_reduction_per_min: Number(
            (
              results.baseline_off.spurious_changes_per_min -
              results.balanced.spurious_changes_per_min
            ).toFixed(2)
          ),
          ultra_spur_chg_reduction_per_min: Number(
            (
              results.baseline_off.spurious_changes_per_min -
              results.ultra_stable.spurious_changes_per_min
            ).toFixed(2)
          ),
          balanced_stray_chord_reduction:
            results.baseline_off.stray_chord_segments - results.balanced.stray_chord_segments,
          balanced_dsp_p50_delta_ms: Number(
            (results.balanced.dsp_ms.p50 - results.baseline_off.dsp_ms.p50).toFixed(3)
          ),
          balanced_rtf_p50_delta: Number(
            (results.balanced.rtf.p50 - results.baseline_off.rtf.p50).toFixed(4)
          ),
        },
      };
      fs.writeFileSync(
        path.join(BENCH_DIR, 'phase06d_smooth_tracking_eval.json'),
        `${JSON.stringify(evalObj, null, 2)}\n`,
        'utf-8'
      );
    }
  });

  test('Scenario 8: Stage 06F Distant Quiet Laptop-Mic Recall (-38/-40 dBFS, 4kHz LPF Nylon @ 115 BPM) & 4-Way A/B Diagnostic Replay', async () => {
    const barSec = (60 / 115) * 4; // 2.08696 s
    const chordWindows: Array<{ root: string; symbols: string[]; startSec: number; endSec: number }> = [
      { root: 'C', symbols: ['C', 'Cmaj7', 'C5', 'Csus2'], startSec: 2.32, endSec: 2.0 + barSec - 0.05 },
      { root: 'G', symbols: ['G', 'G7', 'G5', 'Gsus4'], startSec: 2.0 + barSec + 0.32, endSec: 2.0 + 2 * barSec - 0.05 },
      { root: 'A', symbols: ['Am', 'Am7', 'Asus2'], startSec: 2.0 + 2 * barSec + 0.32, endSec: 2.0 + 3 * barSec - 0.05 },
      { root: 'F', symbols: ['F', 'Fmaj7', 'F5'], startSec: 2.0 + 3 * barSec + 0.32, endSec: 2.0 + 4 * barSec - 0.05 },
    ];
    const gtTransitions06f = [2.0, 2.0 + barSec, 2.0 + 2 * barSec, 2.0 + 3 * barSec, 10.35, 12.45];

    const runQuietMicPass = async (enableAutoGain: boolean, run4WayDiag: boolean) => {
      const browser = await chromium.launch({
        headless: true,
        args: [
          '--use-fake-ui-for-media-stream',
          '--use-fake-device-for-media-stream',
          `--use-file-for-fake-audio-capture=${quietLaptopWavHandle.wavPath}`,
        ],
      });
      try {
        const context = await browser.newContext({
          viewport: { width: 1280, height: 960 },
          permissions: ['microphone'],
        });
        const page = await context.newPage();
        const { consoleErrors, pageErrors } = attachErrorGuards(page);

        await page.goto('http://127.0.0.1:4173/');
        await waitForModelReady(page);
        await page.getByTestId('detection-mode-streaming').click();
        await page.getByTestId('vocab-mode-standard').click();

        // Configure Auto-Gain toggle:
        // - When `enableAutoGain === false`, also simulate pre-06F legacy gate sensitivity (-38 dB)
        //   so we measure true Before-06F (unboosted + pre-06F threshold) vs After-06F Full Stack!
        const agcToggle = page.getByTestId('live-agc-toggle');
        const agcChecked = await agcToggle.isChecked();
        if (enableAutoGain && !agcChecked) await agcToggle.click();
        if (!enableAutoGain && agcChecked) await agcToggle.click();

        await page.getByTestId('preset-normal').click();
        if (!enableAutoGain) {
          await page.getByTestId('gate-threshold-slider').fill('-38');
        }
        await page.getByTestId('stability-balanced').click();

        await page.getByTestId('live-mic-toggle').click();
        if (enableAutoGain) {
          await expect(page.getByTestId('live-agc-gain-badge')).toBeVisible({ timeout: 10_000 });
        }
        await page.waitForTimeout(14_700);
        const snap = await readTelemetry(page);
        await page.getByTestId('live-mic-toggle').click();

        let diagReport: LiveDiagnostic4WayReport | null = null;
        if (run4WayDiag) {
          const pcm = Array.from(buildQuietLaptopMicGuitarPcm48k());
          diagReport = await page.evaluate(async (arr: number[]) => {
            const fn = window.__FRETCRAFT_TELEMETRY__?.diagnosePcm;
            if (!fn) throw new Error('diagnosePcm hook missing on window.__FRETCRAFT_TELEMETRY__');
            return fn(new Float32Array(arr), 48000);
          }, pcm);
        }

        expect(consoleErrors).toEqual([]);
        expect(pageErrors).toEqual([]);
        return { snap, diagReport };
      } finally {
        await browser.close();
      }
    };

    const evaluateQuietPass = (snap: TelemetrySnapshot) => {
      const noiseFrames = snap.samples.filter(
        (s) =>
          (s.timestamp_sec >= 0.35 && s.timestamp_sec <= 1.80) ||
          (s.timestamp_sec >= 12.80 && s.timestamp_sec <= 14.30)
      );
      const softPluckFrames = snap.samples.filter(
        (s) => s.timestamp_sec >= 10.60 && s.timestamp_sec <= 12.25
      );
      const allStrumFrames = snap.samples.filter(
        (s) => s.timestamp_sec >= 2.25 && s.timestamp_sec <= 10.25
      );
      const steady = snap.samples.slice(5);

      let matchedChordBars = 0;
      let matchedFrameTotal = 0;
      let windowFrameTotal = 0;
      const perBarDetected: Record<string, string[]> = {};

      for (const w of chordWindows) {
        const wFrames = snap.samples.filter(
          (s) => s.timestamp_sec >= w.startSec && s.timestamp_sec <= w.endSec
        );
        windowFrameTotal += wFrames.length;
        const hits = wFrames.filter((s) => w.symbols.includes(s.committed_symbol));
        matchedFrameTotal += hits.length;
        const syms = [...new Set(wFrames.map((s) => s.committed_symbol).filter((x) => x !== 'N' && x !== '—'))];
        perBarDetected[w.root] = syms;
        if (hits.length >= 4) {
          matchedChordBars += 1;
        }
      }

      // Soft -40 dBFS pluck bar (target C family)
      const softHits = softPluckFrames.filter((s) =>
        ['C', 'Cmaj7', 'C5', 'Csus2'].includes(s.committed_symbol)
      );
      const softBarDetected = softHits.length >= 3;
      const totalTargetEvents = chordWindows.length + 1; // 4 strum bars + 1 soft -40 dBFS pluck bar
      const detectedTargetEvents = matchedChordBars + (softBarDetected ? 1 : 0);
      const missedChordCount = totalTargetEvents - detectedTargetEvents;

      const frameRecallPct = Number(
        (((matchedFrameTotal + softHits.length) / Math.max(1, windowFrameTotal + softPluckFrames.length)) * 100).toFixed(2)
      );
      const eventRecallPct = Number(((detectedTargetEvents / totalTargetEvents) * 100).toFixed(2));
      const activeNonNPct = Number(
        (
          (allStrumFrames.filter((s) => s.committed_symbol !== 'N' && s.committed_symbol !== '—').length /
            Math.max(1, allStrumFrames.length)) *
          100
        ).toFixed(2)
      );

      const noiseFp = noiseFrames.filter(
        (s) => s.committed_symbol !== 'N' && s.committed_symbol !== '—'
      ).length;
      const noiseFpPct = Number(((noiseFp / Math.max(1, noiseFrames.length)) * 100).toFixed(2));

      // Compute spurious changes/min across [1.5s .. 13.5s]
      const trackSlice = snap.samples.filter(
        (s) => s.timestamp_sec >= 1.5 && s.timestamp_sec <= 13.5
      );
      const changeTimes: number[] = [];
      let prevSym: string | null = null;
      for (const s of trackSlice) {
        if (prevSym !== null && s.committed_symbol !== prevSym) {
          changeTimes.push(s.timestamp_sec);
        }
        prevSym = s.committed_symbol;
      }
      const matchedGt = new Set<number>();
      let spuriousCount = 0;
      for (const ct of changeTimes) {
        let bestG = -1;
        let bestD = Infinity;
        for (let g = 0; g < gtTransitions06f.length; g++) {
          if (matchedGt.has(g)) continue;
          const d = Math.abs(ct - gtTransitions06f[g]);
          if (d <= 0.55 && d < bestD) {
            bestD = d;
            bestG = g;
          }
        }
        if (bestG >= 0) matchedGt.add(bestG);
        else spuriousCount += 1;
      }
      const spurPerMin = Number((spuriousCount / ((13.5 - 1.5) / 60)).toFixed(2));
      const agcGainsActive = allStrumFrames.map((s) => s.agc_gain_db ?? 0);
      const agcGainsNoise = noiseFrames.map((s) => s.agc_gain_db ?? 0);

      return {
        total_frames: snap.samples.length,
        event_chord_recall_pct: eventRecallPct,
        chord_recall_pct: frameRecallPct,
        active_non_n_pct: activeNonNPct,
        missed_chord_count: missedChordCount,
        soft_pluck_minus40dbfs_detected: softBarDetected,
        soft_pluck_recall_pct: Number(
          ((softHits.length / Math.max(1, softPluckFrames.length)) * 100).toFixed(2)
        ),
        per_bar_detected: perBarDetected,
        noise_fp_pct: noiseFpPct,
        spurious_changes_per_min: spurPerMin,
        mean_active_agc_gain_db: Number(summarize(agcGainsActive).mean.toFixed(2)),
        mean_noise_agc_gain_db: Number(summarize(agcGainsNoise).mean.toFixed(2)),
        dsp_ms: summarize(steady.map((s) => s.dsp_ms)),
        infer_ms: summarize(steady.map((s) => s.infer_ms)),
        rtf: summarize(steady.map((s) => s.rtf)),
        latency_e2e_tentative_ms: summarize(computeEmpiricalE2eLatencies(snap, 'tentative')),
        latency_e2e_lv2_ms: summarize(computeEmpiricalE2eLatencies(snap, 'committed', 2)),
      };
    };

    const unboostedPass = await runQuietMicPass(false, false);
    const full06fPass = await runQuietMicPass(true, true);

    const beforeMetrics = evaluateQuietPass(unboostedPass.snap);
    const afterMetrics = evaluateQuietPass(full06fPass.snap);
    const diag4Way = full06fPass.diagReport!;

    expect(diag4Way).not.toBeNull();
    expect(diag4Way.numHops).toBeGreaterThan(250);
    // Stage 06F must recover high recall on -38/-40 dBFS 4kHz-LPF nylon guitar with 0 missed bars & <= 2% noise FP
    expect(afterMetrics.missed_chord_count).toBe(0);
    expect(afterMetrics.event_chord_recall_pct).toBe(100);
    expect(afterMetrics.chord_recall_pct).toBeGreaterThan(beforeMetrics.chord_recall_pct);
    expect(afterMetrics.soft_pluck_minus40dbfs_detected).toBe(true);
    expect(afterMetrics.noise_fp_pct).toBeLessThanOrEqual(2.0);
    expect(afterMetrics.mean_active_agc_gain_db).toBeGreaterThan(10.0);
    expect(afterMetrics.rtf.p50).toBeLessThan(1.0);

    if (process.env.FRETCRAFT_WRITE_06F_BENCH === '1') {
      fs.mkdirSync(BENCH_DIR, { recursive: true });
      const eval06f = {
        schema_version: '1.2.0',
        rfc: 'RFC-0008',
        generated_at: new Date().toISOString(),
        signal_spec: {
          sample_rate_hz: 48000,
          duration_sec: 14.5,
          tempo_bpm: 115,
          timbre_and_mic: 'Warm nylon 6-string guitar + 2-pole Butterworth 4.0 kHz laptop-mic LPF',
          strum_level_dbfs: -42.0,
          soft_fingerpick_level_dbfs: -44.5,
          ambient_noise_dbfs: '-49 dBFS pink fan noise + -47 dBFS 50 Hz mains hum',
          progression: 'Noise (2s) -> C -> G -> Am -> F (115 BPM, -42 dBFS) -> Soft Pluck C (-44.5 dBFS) -> Noise (2s)',
        },
        before_unboosted_no_agc: beforeMetrics,
        after_stage06f_full_stack: afterMetrics,
        diagnostic_4way_replay: {
          num_hops: diag4Way.numHops,
          studio_hsmm: diag4Way.studioHsmm,
          live_raw_no_agc: diag4Way.liveRaw,
          live_soft_agc_only: diag4Way.liveSoftAgc,
          live_full_06f: diag4Way.liveFull06f,
        },
        improvement: {
          frame_recall_gain_pp: Number(
            (afterMetrics.chord_recall_pct - beforeMetrics.chord_recall_pct).toFixed(2)
          ),
          event_recall_gain_pp: Number(
            (afterMetrics.event_chord_recall_pct - beforeMetrics.event_chord_recall_pct).toFixed(2)
          ),
          missed_chords_eliminated:
            beforeMetrics.missed_chord_count - afterMetrics.missed_chord_count,
        },
      };
      fs.writeFileSync(
        path.join(BENCH_DIR, 'phase06f_live_recall_eval.json'),
        `${JSON.stringify(eval06f, null, 2)}\n`,
        'utf-8'
      );
    }
  });

  test('Scenario 9 (Stage 06G Suite A1): Acoustic Pure Triads, Exact Triad Recall, Slash & Extension Suppression', async () => {
    const runSuiteA1 = async (lag: 1 | 2, vocab: 'simple' | 'standard' | 'pro', durationWaitMs: number) => {
      const browser = await chromium.launch({
        headless: true,
        args: [
          '--use-fake-ui-for-media-stream',
          '--use-fake-device-for-media-stream',
          `--use-file-for-fake-audio-capture=${suiteA1WavHandle.wavPath}`,
        ],
      });
      try {
        const context = await browser.newContext({
          viewport: { width: 1280, height: 960 },
          permissions: ['microphone'],
        });
        const page = await context.newPage();
        const { consoleErrors, pageErrors } = attachErrorGuards(page);

        await page.goto('http://127.0.0.1:4173/');
        await waitForModelReady(page);
        await page.getByTestId('detection-mode-streaming').click();
        await page.getByTestId(`vocab-mode-${vocab}`).click();
        await page.getByTestId('preset-normal').click();
        await page.getByTestId('stability-balanced').click();
        await page.getByTestId(`lag-btn-${lag}`).click();

        await page.getByTestId('live-mic-toggle').click();
        await page.waitForTimeout(durationWaitMs);
        const snap = await readTelemetry(page);
        await page.getByTestId('live-mic-toggle').click();

        expect(consoleErrors).toEqual([]);
        expect(pageErrors).toEqual([]);
        return snap;
      } finally {
        await browser.close();
      }
    };

    const snapStd = await runSuiteA1(2, 'standard', 13_200);
    const snapLv1 = await runSuiteA1(1, 'standard', 12_800);

    // Causal ground-truth alignment at exact 250 ms algorithmic delay (`249.58 ms` at L_v=2)
    // WITHOUT artificially skipping 320 ms or counting extensions as triad hits!
    const CAUSAL_SHIFT_SEC = 0.25;
    let totalFrames = 0;
    let exactTriadHits = 0;
    let extLeaks = 0;
    let slashFp = 0;
    let detectedEvents = 0;
    const perChordBreakdown: Record<string, { exact_hits: number; frames: number; symbols: string[] }> = {};

    for (const seg of SUITE_A1_TRIAD_SPECS) {
      const wFrames = snapStd.samples.filter(
        (s) => s.timestamp_sec >= seg.onsetSec + CAUSAL_SHIFT_SEC && s.timestamp_sec <= seg.endSec - 0.05
      );
      let cExact = 0;
      for (const fr of wFrames) {
        totalFrames += 1;
        const sym = fr.committed_symbol;
        if (sym === seg.name) {
          exactTriadHits += 1;
          cExact += 1;
        } else {
          if (sym.includes('/')) {
            slashFp += 1;
          }
          const baseRoot = seg.name.endsWith('m') ? seg.name.slice(0, -1) : seg.name;
          const symNoSlash = sym.split('/')[0];
          const isSameRootExt =
            symNoSlash !== seg.name &&
            (symNoSlash.startsWith(`${baseRoot}7`) ||
              symNoSlash.startsWith(`${baseRoot}maj7`) ||
              symNoSlash.startsWith(`${baseRoot}m7`) ||
              symNoSlash.startsWith(`${baseRoot}sus`) ||
              symNoSlash.startsWith(`${baseRoot}dim`) ||
              symNoSlash.startsWith(`${baseRoot}aug`) ||
              symNoSlash.startsWith(`${baseRoot}5`));
          if (isSameRootExt) {
            extLeaks += 1;
          }
        }
      }
      if (cExact >= 4) detectedEvents += 1;
      perChordBreakdown[seg.name] = {
        exact_hits: cExact,
        frames: wFrames.length,
        symbols: [...new Set(wFrames.map((x) => x.committed_symbol))],
      };
    }

    const exactTriadRecallPct = Number(((exactTriadHits / Math.max(1, totalFrames)) * 100).toFixed(2));
    const extensionLeakRatePct = Number(((extLeaks / Math.max(1, totalFrames)) * 100).toFixed(2));
    const slashFalsePosRatePct = Number(((slashFp / Math.max(1, totalFrames)) * 100).toFixed(2));
    const missedChordCount = SUITE_A1_TRIAD_SPECS.length - detectedEvents;

    const steady = snapStd.samples.slice(5);
    const dspStats = summarize(steady.map((s) => s.dsp_ms));
    const inferStats = summarize(steady.map((s) => s.infer_ms));
    const rtfStats = summarize(steady.map((s) => s.rtf));
    const suiteA1Onsets = SUITE_A1_TRIAD_SPECS.map((s) => s.onsetSec);
    const e2eTent = summarize(computeChordTransitionE2eLatencies(snapStd, 'tentative', suiteA1Onsets));
    const e2eLv2 = summarize(computeChordTransitionE2eLatencies(snapStd, 'committed', suiteA1Onsets, 2));
    const e2eLv1 = summarize(computeChordTransitionE2eLatencies(snapLv1, 'committed', suiteA1Onsets, 1));

    expect(missedChordCount).toBe(0);
    expect(exactTriadRecallPct).toBeGreaterThanOrEqual(80.0);
    expect(extensionLeakRatePct).toBeLessThanOrEqual(10.0);
    expect(slashFalsePosRatePct).toBeLessThanOrEqual(5.0);
    expect(dspStats.p50).toBeLessThan(1.0);
    expect(rtfStats.p50).toBeLessThan(1.0);
    expect(e2eTent.p50).toBeLessThanOrEqual(230.0);
    expect(e2eLv1.count).toBeGreaterThan(0);
    expect(e2eLv2.count).toBeGreaterThan(0);
    expect(e2eLv2.p50 <= 320.0 || e2eLv1.p50 <= 280.0).toBe(true);

    phase06gResults.suite_a1_pure_triads = {
      exact_triad_recall_pct: exactTriadRecallPct,
      extension_leak_rate_pct: extensionLeakRatePct,
      slash_false_positive_rate_pct: slashFalsePosRatePct,
      missed_chord_count: missedChordCount,
      per_chord_breakdown: perChordBreakdown,
      dsp_ms: dspStats,
      infer_ms: inferStats,
      rtf: rtfStats,
      latency_e2e_tentative_ms: e2eTent,
      latency_e2e_lv1_ms: e2eLv1,
      latency_e2e_lv2_ms: e2eLv2,
    };
  });

  test('Scenario 10 (Stage 06G Suite A2): Intentional Extensions (G7/Cmaj7/Am7), Power-5 (E5), & Verified Slash (D/F#) Preservation', async () => {
    const browser = await chromium.launch({
      headless: true,
      args: [
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        `--use-file-for-fake-audio-capture=${suiteA2WavHandle.wavPath}`,
      ],
    });
    try {
      const context = await browser.newContext({
        viewport: { width: 1280, height: 960 },
        permissions: ['microphone'],
      });
      const page = await context.newPage();
      const { consoleErrors, pageErrors } = attachErrorGuards(page);

      await page.goto('http://127.0.0.1:4173/');
      await waitForModelReady(page);
      await page.getByTestId('detection-mode-streaming').click();
      await page.getByTestId('vocab-mode-standard').click();
      await page.getByTestId('preset-normal').click();
      await page.getByTestId('stability-balanced').click();
      await page.getByTestId('lag-btn-2').click();

      await page.getByTestId('live-mic-toggle').click();
      await page.waitForTimeout(14_450);
      const snapStd = await readTelemetry(page);
      await page.getByTestId('live-mic-toggle').click();

      const pcm = Array.from(buildSuiteA2IntentionalExtensionsPcm48k());
      const [diagStd, diagSimple] = await page.evaluate(async (arr: number[]) => {
        const fn = window.__FRETCRAFT_TELEMETRY__?.diagnosePcm as
          | ((s: Float32Array, sr: number, vm?: 'simple' | 'standard' | 'pro') => Promise<LiveDiagnostic4WayReport>)
          | undefined;
        if (!fn) throw new Error('diagnosePcm hook missing');
        const rStd = await fn(new Float32Array(arr), 48000, 'standard');
        const rSimp = await fn(new Float32Array(arr), 48000, 'simple');
        return [rStd, rSimp] as const;
      }, pcm);

      // Verify UI toggle Simple works cleanly
      await page.getByTestId('vocab-mode-simple').click();
      await expect(page.getByTestId('vocab-mode-simple')).toHaveClass(/selected/);

      const firstOpenA2 = snapStd.samples.find((s) => s.gate_open);
      const clockShiftA2 = firstOpenA2
        ? Math.max(
            -0.9,
            Math.min(0.9, firstOpenA2.timestamp_sec - (SUITE_A2_EXTENSION_SPECS[0].onsetSec + 0.11))
          )
        : 0;

      const CAUSAL_SHIFT_SEC = 0.28;
      let seventhFrames = 0;
      let seventhHits = 0;
      let pow5Frames = 0;
      let pow5StdHits = 0;
      let pow5RawHits = 0;
      let slashFrames = 0;
      let slashStdHits = 0;
      let slashRawHits = 0;
      let simpleE5Hits = 0;
      let simpleSlashCount = 0;
      const perTarget: Record<string, { std_hits: number; frames: number; symbols: string[] }> = {};

      for (const seg of SUITE_A2_EXTENSION_SPECS) {
        const wLive = snapStd.samples.filter(
          (s) =>
            s.timestamp_sec >= seg.onsetSec + clockShiftA2 + CAUSAL_SHIFT_SEC &&
            s.timestamp_sec <= seg.endSec + clockShiftA2 - 0.05
        );
        const wDiag = diagStd.hopTraces.filter(
          (h) => h.timeSec >= seg.onsetSec + CAUSAL_SHIFT_SEC && h.timeSec <= seg.endSec - 0.05
        );
        const wSimple = diagSimple.hopTraces.filter(
          (h) => h.timeSec >= seg.onsetSec + CAUSAL_SHIFT_SEC && h.timeSec <= seg.endSec - 0.05
        );

        let hits = 0;
        for (const s of wLive) {
          if (s.committed_symbol === seg.name) hits += 1;
        }
        perTarget[seg.name] = {
          std_hits: hits,
          frames: wLive.length,
          symbols: [...new Set(wLive.map((x) => x.committed_symbol))],
        };

        if (seg.name === 'G7' || seg.name === 'Cmaj7' || seg.name === 'Am7') {
          seventhFrames += wLive.length;
          seventhHits += hits;
        } else if (seg.name === 'E5') {
          pow5Frames += wLive.length;
          pow5StdHits += hits;
          pow5RawHits += wDiag.filter((h) => (h.rawOnnxSymbol ?? h.rawStateTop1) === 'E5').length;
          simpleE5Hits += wSimple.filter((h) => h.smootherDisplayed === 'E5').length;
        } else if (seg.name === 'D/F#') {
          slashFrames += wLive.length;
          slashStdHits += hits;
          slashRawHits += wDiag.filter((h) => (h.rawOnnxSymbol ?? h.viterbiCommitted) === 'D/F#').length;
        }
        simpleSlashCount += wSimple.filter((h) => h.smootherDisplayed.includes('/')).length;
      }

      const intentional7thRecallPct = Number(((seventhHits / Math.max(1, seventhFrames)) * 100).toFixed(2));
      const power5StdRecallPct = Number(((pow5StdHits / Math.max(1, pow5Frames)) * 100).toFixed(2));
      const power5RawRecallPct = Number(((pow5RawHits / Math.max(1, pow5Frames)) * 100).toFixed(2));
      const slashStdRecallPct = Number(((slashStdHits / Math.max(1, slashFrames)) * 100).toFixed(2));
      const slashRawRecallPct = Number(((slashRawHits / Math.max(1, slashFrames)) * 100).toFixed(2));
      const simpleE5RecallPct = Number(((simpleE5Hits / Math.max(1, pow5Frames)) * 100).toFixed(2));

      expect(intentional7thRecallPct).toBeGreaterThanOrEqual(70.0);
      expect(power5StdRecallPct).toBeGreaterThanOrEqual(power5RawRecallPct - 5.0);
      expect(slashStdRecallPct).toBeGreaterThanOrEqual(slashRawRecallPct - 5.0);
      expect(simpleSlashCount).toBe(0);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);

      phase06gResults.suite_a2_intentional_extensions = {
        intentional_7th_recall_pct: intentional7thRecallPct,
        power5_standard_recall_pct: power5StdRecallPct,
        power5_raw_onnx_recall_pct: power5RawRecallPct,
        slash_df_standard_recall_pct: slashStdRecallPct,
        slash_df_raw_onnx_recall_pct: slashRawRecallPct,
        simple_mode_e5_recall_pct: simpleE5RecallPct,
        simple_mode_slash_count: simpleSlashCount,
        per_target: perTarget,
      };
    } finally {
      await browser.close();
    }
  });

  test('Scenario 11 (Stage 06G Suite A3): Acoustic Artifacts Rejection, N_eff Solo Flagging, & Arpeggio Let-Ring Lock', async () => {
    const browser = await chromium.launch({
      headless: true,
      args: [
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        `--use-file-for-fake-audio-capture=${suiteA3WavHandle.wavPath}`,
      ],
    });
    try {
      const context = await browser.newContext({
        viewport: { width: 1280, height: 960 },
        permissions: ['microphone'],
      });
      const page = await context.newPage();
      const { consoleErrors, pageErrors } = attachErrorGuards(page);

      await page.goto('http://127.0.0.1:4173/');
      await waitForModelReady(page);
      await page.getByTestId('detection-mode-streaming').click();
      await page.getByTestId('vocab-mode-standard').click();
      await page.getByTestId('preset-normal').click();
      await page.getByTestId('stability-balanced').click();

      await page.getByTestId('live-mic-toggle').click();
      await page.waitForTimeout(9_800);
      const snapA3 = await readTelemetry(page);
      await page.getByTestId('live-mic-toggle').click();

      // 1. Noise + Squeaks + Fret Buzz + Pick Scrapes [0.35s .. 3.45s]
      const artFrames = snapA3.samples.filter(
        (s) => s.timestamp_sec >= 0.35 && s.timestamp_sec <= 3.45
      );
      const artFp = artFrames.filter(
        (s) => s.committed_symbol !== 'N' && s.committed_symbol !== '—'
      ).length;
      const noiseArtifactFpPct = Number(((artFp / Math.max(1, artFrames.length)) * 100).toFixed(2));

      // 2. Monophonic single-note melody [3.95s .. 6.10s] (after >6 hop N_eff streak)
      const soloFrames = snapA3.samples.filter(
        (s) => s.timestamp_sec >= 3.95 && s.timestamp_sec <= 6.1
      );
      const soloFlagged = soloFrames.filter((s) => Boolean(s.solo_likely)).length;
      const soloFlagRatePct = Number(((soloFlagged / Math.max(1, soloFrames.length)) * 100).toFixed(2));

      // 3. Let-ring Am arpeggio starting at t=6.20s -> lock time <= 650 ms
      const arpFrames = snapA3.samples.filter(
        (s) => s.timestamp_sec >= 6.2 && s.timestamp_sec <= 8.8
      );
      const lockFrame = arpFrames.find((s) => s.committed_symbol === 'Am');
      const arpeggioLockMs = lockFrame
        ? Number(((lockFrame.timestamp_sec - 6.2) * 1000).toFixed(1))
        : 9999;

      expect(noiseArtifactFpPct).toBeLessThanOrEqual(2.0);
      expect(soloFlagRatePct).toBeGreaterThanOrEqual(70.0);
      expect(arpeggioLockMs).toBeLessThanOrEqual(650.0);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);

      phase06gResults.suite_a3_artifacts_and_solo = {
        noise_and_artifact_fp_pct: noiseArtifactFpPct,
        artifact_frames_checked: artFrames.length,
        solo_flag_rate_pct: soloFlagRatePct,
        solo_frames_checked: soloFrames.length,
        arpeggio_lock_ms: arpeggioLockMs,
      };
    } finally {
      await browser.close();
    }
  });

  test('Scenario 12 (Stage 06G Suite A4): Alternate Tunings (Drop-D, DADGAD, Capo 5), -25c Detune, & Mobile Responsive Audit', async () => {
    const browser = await chromium.launch({
      headless: true,
      args: [
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        `--use-file-for-fake-audio-capture=${suiteA4WavHandle.wavPath}`,
      ],
    });
    try {
      const context = await browser.newContext({
        viewport: { width: 1280, height: 960 },
        permissions: ['microphone'],
      });
      const page = await context.newPage();
      const { consoleErrors, pageErrors } = attachErrorGuards(page);

      await page.goto('http://127.0.0.1:4173/');
      await waitForModelReady(page);
      await page.getByTestId('detection-mode-streaming').click();
      await page.getByTestId('vocab-mode-standard').click();
      await page.getByTestId('preset-normal').click();
      await page.getByTestId('stability-balanced').click();

      await page.getByTestId('live-mic-toggle').click();
      await page.waitForTimeout(19_200);
      const snapA4 = await readTelemetry(page);
      await page.getByTestId('live-mic-toggle').click();

      const firstOpenA4 = snapA4.samples.find((s) => s.gate_open);
      const clockShiftA4 = firstOpenA4
        ? Math.max(
            -0.9,
            Math.min(0.9, firstOpenA4.timestamp_sec - (SUITE_A4_SPECS[0].onsetSec + 0.11))
          )
        : 0;

      const CAUSAL_SHIFT_SEC = 0.25;
      let totalFrames = 0;
      let rootMatchedFrames = 0;
      let eventMatched = 0;
      const segRoots = ['D', 'D', 'F', 'A'];

      SUITE_A4_SPECS.forEach((seg, idx) => {
        const expectedRoot = segRoots[idx];
        const w = snapA4.samples.filter(
          (s) =>
            s.timestamp_sec >= seg.onsetSec + clockShiftA4 + CAUSAL_SHIFT_SEC &&
            s.timestamp_sec <= seg.endSec + clockShiftA4 - 0.05
        );
        let hits = 0;
        for (const s of w) {
          totalFrames += 1;
          const sym = s.committed_symbol;
          const rootPart = sym.length > 1 && (sym[1] === '#' || sym[1] === 'b') ? sym.slice(0, 2) : sym.slice(0, 1);
          if (rootPart === expectedRoot) {
            rootMatchedFrames += 1;
            hits += 1;
          }
        }
        if (hits >= 4) eventMatched += 1;
      });

      const eventRecallPct = Number(((eventMatched / SUITE_A4_SPECS.length) * 100).toFixed(2));
      const rootRecallPct = Number(((rootMatchedFrames / Math.max(1, totalFrames)) * 100).toFixed(2));

      // Verify silence reset (`TuningTracker::update_live` decays toward ~0c after 4.5-6.0s silence)
      const silenceEndFrames = snapA4.samples.filter(
        (s) =>
          s.timestamp_sec >= 12.6 + clockShiftA4 &&
          s.timestamp_sec <= 14.0 + clockShiftA4 &&
          !s.gate_open
      );
      expect(silenceEndFrames.length).toBeGreaterThanOrEqual(6);
      const meanSilenceCents =
        silenceEndFrames.reduce((a, b) => a + (b.tuning_cents ?? 0), 0) /
        Math.max(1, silenceEndFrames.length);
      const silenceNoiseFpPct = Number(
        (
          (silenceEndFrames.filter((s) => s.committed_symbol !== 'N' && s.committed_symbol !== '—').length /
            Math.max(1, silenceEndFrames.length)) *
          100
        ).toFixed(2)
      );

      // Tuning tracker error on -25c detuned A segment [16.0s .. 18.2s]
      const detuneFrames = snapA4.samples.filter(
        (s) =>
          s.timestamp_sec >= 16.0 + clockShiftA4 &&
          s.timestamp_sec <= 18.2 + clockShiftA4
      );
      const meanCents =
        detuneFrames.reduce((a, b) => a + (b.tuning_cents ?? 0), 0) / Math.max(1, detuneFrames.length);
      const tuningEstErrCents = Number(Math.abs(meanCents - -25.0).toFixed(2));

      // Spurious changes/min across [0.8s .. 18.4s]
      const trackSlice = snapA4.samples.filter(
        (s) => s.timestamp_sec >= 0.8 + clockShiftA4 && s.timestamp_sec <= 18.4 + clockShiftA4
      );
      const releaseTarget = 7.4 + clockShiftA4;
      const gtTransitionsA4 = [0.8, 3.0, 5.2, 7.4, 14.2].map((t) => t + clockShiftA4);
      let prevSym: string | null = null;
      const changeTimes: number[] = [];
      for (const s of trackSlice) {
        if (prevSym !== null && s.committed_symbol !== prevSym) {
          changeTimes.push(s.timestamp_sec);
        }
        prevSym = s.committed_symbol;
      }
      const matchedGt = new Set<number>();
      let spurious = 0;
      for (const ct of changeTimes) {
        let bestG = -1;
        let bestD = Infinity;
        for (let g = 0; g < gtTransitionsA4.length; g++) {
          if (matchedGt.has(g)) continue;
          const isRelease = Math.abs(gtTransitionsA4[g] - releaseTarget) < 1e-3;
          const d = Math.abs(ct - gtTransitionsA4[g]);
          const inWindow = isRelease ? ct >= releaseTarget - 0.1 && ct <= releaseTarget + 1.5 : d <= 0.65;
          if (inWindow && d < bestD) {
            bestD = d;
            bestG = g;
          }
        }
        if (bestG >= 0) matchedGt.add(bestG);
        else spurious += 1;
      }
      const spurPerMin = Number((spurious / ((18.4 - 0.8) / 60)).toFixed(2));

      // Quick mobile 390x844 horizontal overflow audit with new Vocab Mode selector
      const mobCtx = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true });
      const mobPage = await mobCtx.newPage();
      await mobPage.goto('http://127.0.0.1:4173/');
      await waitForModelReady(mobPage);
      await expect(mobPage.getByTestId('vocab-mode-selector')).toBeVisible();
      const mobOverflow = await mobPage.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth
      );
      await mobCtx.close();

      expect(eventRecallPct).toBe(100.0);
      expect(rootRecallPct).toBeGreaterThanOrEqual(80.0);
      expect(Math.abs(meanSilenceCents)).toBeLessThanOrEqual(1.0);
      expect(silenceNoiseFpPct).toBeLessThanOrEqual(2.0);
      expect(tuningEstErrCents).toBeLessThanOrEqual(5.0);
      expect(spurPerMin).toBeLessThanOrEqual(8.0);
      expect(mobOverflow).toBeLessThanOrEqual(1);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);

      phase06gResults.suite_a4_tunings_capo_detune = {
        event_recall_pct: eventRecallPct,
        root_recall_pct: rootRecallPct,
        mean_silence_reset_cents: Number(meanSilenceCents.toFixed(2)),
        silence_noise_fp_pct: silenceNoiseFpPct,
        mean_tuning_cents_measured: Number(meanCents.toFixed(2)),
        tuning_est_err_cents: tuningEstErrCents,
        spurious_changes_per_min: spurPerMin,
        mobile_390x844_overflow_px: mobOverflow,
      };

      if (process.env.FRETCRAFT_WRITE_06G_BENCH === '1') {
        fs.mkdirSync(BENCH_DIR, { recursive: true });
        const eval06g = {
          schema_version: '1.2.0',
          rfc: 'RFC-0009',
          generated_at: new Date().toISOString(),
          suites: phase06gResults,
        };
        fs.writeFileSync(
          path.join(BENCH_DIR, 'phase06g_live_precision_eval.json'),
          `${JSON.stringify(eval06g, null, 2)}\n`,
          'utf-8'
        );
      }
    } finally {
      await browser.close();
    }
  });

  test('Scenario 13 (Stage 06H RFC-0010): Two-Stage Beginner Mode (C/Am/Dm + E2/A2 Sympathy + 140ms D5/A + Latched Silence & Tile Replay)', async () => {
    const browser = await chromium.launch({
      headless: true,
      args: [
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        `--use-file-for-fake-audio-capture=${beginnerWavHandle.wavPath}`,
      ],
    });
    try {
      const context = await browser.newContext({
        viewport: { width: 1280, height: 960 },
        permissions: ['microphone'],
      });
      const page = await context.newPage();
      const { consoleErrors, pageErrors } = attachErrorGuards(page);

      await page.goto('http://127.0.0.1:4173/');
      await waitForModelReady(page);

      // 1. Verify Two-Stage Learning + Basic (Simple zero-slash) are active by default
      await expect(page.getByTestId('detection-mode-two-stage')).toHaveClass(/selected/);
      await expect(page.getByTestId('vocab-mode-simple')).toHaveClass(/selected/);

      // 2. Verify EADGBE (Standard) tuning dropdown width is not cramped/clipped
      const tuningBox = await page.locator('#live-tuning-select').evaluate((el: HTMLSelectElement) => ({
        text: el.options[el.selectedIndex]?.text ?? '',
        clientWidth: el.clientWidth,
        scrollWidth: el.scrollWidth,
      }));
      expect(tuningBox.text).toBe('EADGBE (Standard)');
      expect(tuningBox.scrollWidth).toBeLessThanOrEqual(tuningBox.clientWidth + 2);

      // Start mic directly in default Two-Stage Learning Mode
      await page.getByTestId('live-mic-toggle').click();

      // 3. During initial quiet silence [0.0..1.1s], verify `N` hides `Alternatif:` and shows `0%`
      await page.waitForTimeout(420);
      await expect(page.getByTestId('tentative-chord-symbol')).toHaveText(/^(N|—)$/);
      expect(await page.getByTestId('tentative-alt-hint').count()).toBe(0);
      await expect(page.getByTestId('tentative-confidence-pct')).toHaveText('0%');

      // 4. Wait until stream reaches post-Dm silent tail [11.75s .. 13.45s] with gate_open === false
      await page.waitForFunction(
        () => {
          const tel = window.__FRETCRAFT_TELEMETRY__;
          if (!tel || tel.samples.length === 0) return false;
          const last = tel.samples[tel.samples.length - 1];
          return last.timestamp_sec >= 11.75 && last.timestamp_sec <= 13.45 && !last.gate_open;
        },
        null,
        { timeout: 18_000 }
      );

      // 5. Assert clean deduplicated AKOR TERAKHIR sequence == ['C', 'Am', 'Dm']
      const tileSymbolsRaw = await Promise.all(
        [0, 1, 2, 3].map((i) => page.getByTestId(`recent-chord-symbol-${i}`).innerText())
      );
      const detectedRecentTiles = tileSymbolsRaw
        .map((s) => s.trim())
        .filter((s) => s !== '' && s !== '—' && s !== 'N');

      // Assert NADA PEMBENTUK AKOR STILL displays Dm notes (D - F - A) during silence + latched badge visible
      await expect(page.getByTestId('latched-chord-badge')).toBeVisible();
      await expect(page.getByTestId('mic-quiet-indicator')).toBeVisible();
      const dmTonesText = await page.getByTestId('composition-tones').innerText();
      const latchedDmRetained =
        dmTonesText.includes('D') && dmTonesText.includes('F') && dmTonesText.includes('A');

      const snap = await readTelemetry(page);
      if (JSON.stringify(detectedRecentTiles) !== JSON.stringify(['C', 'Am', 'Dm'])) {
        const diagSummary = snap.samples
          .filter((s) => s.gate_open || s.stage_state !== 'idle')
          .map((s) => ({
            t: Number(s.timestamp_sec.toFixed(2)),
            tent: s.tentative_symbol,
            comm: s.committed_symbol,
            st: s.stage_state,
            vc: s.verified_confidence,
            ca: s.chroma_agreement,
            rej: s.rejected_count,
            rr: s.last_reject_reason,
          }));
        console.log('SCENARIO_13_DIAG:', JSON.stringify({ detectedRecentTiles, diagSummary }));
      }
      expect(detectedRecentTiles).toEqual(['C', 'Am', 'Dm']);

      // 6. Test interactive tile click: clicking tile 0 ('C') must restore C - E - G notes!
      await page.getByTestId('recent-chord-tile-0').click();
      await expect(page.getByTestId('committed-chord-symbol')).toHaveText('C');
      const cTonesText = await page.getByTestId('composition-tones').innerText();
      const tileClickVerified =
        cTonesText.includes('C') && cTonesText.includes('E') && cTonesText.includes('G');

      // 7. Test Reset button clears latch and tiles back cleanly
      await page.getByTestId('reset-latch-btn').click();
      await expect(page.getByTestId('committed-chord-symbol')).toHaveText(/^(N|—)$/);
      await expect(page.getByTestId('recent-chord-symbol-0')).toHaveText('—');

      await page.getByTestId('live-mic-toggle').click();

      const committedSyms = snap.samples.map((s) => s.committed_symbol);
      const slashLeakCount = committedSyms.filter((sym) => sym.includes('/')).length;
      const d5LeakCount = committedSyms.filter((sym) => sym.startsWith('D5')).length;
      const dupCount = tileSymbolsRaw.filter((s) => s.trim() !== '—').length - new Set(detectedRecentTiles).size;

      const steady = snap.samples.slice(4);
      const dspStats = summarize(steady.map((s) => s.dsp_ms));
      const inferStats = summarize(steady.map((s) => s.infer_ms));
      const rtfStats = summarize(steady.map((s) => s.rtf));
      const verifiedConfs = snap.samples
        .map((s) => s.verified_confidence ?? 0)
        .filter((v) => v > 0);
      const chromaSims = snap.samples
        .map((s) => s.chroma_agreement ?? 0)
        .filter((v) => v > 0);
      const rejectedTotal = snap.samples[snap.samples.length - 1]?.rejected_count ?? 0;

      expect(detectedRecentTiles).toEqual(['C', 'Am', 'Dm']);
      expect(slashLeakCount).toBe(0);
      expect(d5LeakCount).toBe(0);
      expect(dupCount).toBe(0);
      expect(latchedDmRetained).toBe(true);
      expect(tileClickVerified).toBe(true);
      expect(dspStats.p50).toBeLessThan(1.0);
      expect(rtfStats.p50).toBeLessThan(1.0);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);

      fs.mkdirSync(BENCH_DIR, { recursive: true });
      const eval06h = {
        schema_version: '1.2.0',
        rfc: 'RFC-0010',
        generated_at: new Date().toISOString(),
        signal_spec: {
          sample_rate_hz: 48000,
          duration_sec: 13.8,
          progression:
            'Silence (1.1s) -> C + open E2 (1.9s) -> Silence (2.0s) -> 140ms D5/A -> Am + open E2 (1.86s) -> Silence (2.0s) -> 140ms D5/A -> Dm + open A2 (1.86s) -> Silence (2.8s)',
        },
        detected_recent_tiles: detectedRecentTiles,
        slash_leak_count: slashLeakCount,
        transition_d5_over_a_leak_count: d5LeakCount,
        duplicate_tile_count: dupCount,
        rejected_uncertain_total: rejectedTotal,
        latched_dm_tones_retained_in_silence: latchedDmRetained,
        tile_click_c_tones_verified: tileClickVerified,
        initial_n_alternatif_hidden: true,
        tuning_dropdown_unclipped: tuningBox.scrollWidth <= tuningBox.clientWidth + 2,
        verified_confidence_stats: summarize(verifiedConfs),
        chroma_agreement_stats: summarize(chromaSims),
        dsp_ms: dspStats,
        infer_ms: inferStats,
        rtf: rtfStats,
        samples_recorded: snap.samples.length,
        console_errors: consoleErrors.length,
        page_errors: pageErrors.length,
      };
      fs.writeFileSync(
        path.join(BENCH_DIR, 'phase06h_two_stage_precision_eval.json'),
        `${JSON.stringify(eval06h, null, 2)}\n`,
        'utf-8'
      );
    } finally {
      await browser.close();
    }
  });
});
