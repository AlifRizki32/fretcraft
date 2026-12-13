import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, expect, test, type Page } from '@playwright/test';
import {
  buildQuietLaptopMicGuitarPcm48k,
  createTempNoisyRoomGuitarWav,
  createTempQuietLaptopMicGuitarWav,
  createTempStrumFingerLiftWav,
  createTempSynthGuitarWav,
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
    stability_preset?: string;
    stability_enabled?: boolean;
    transient_hold_active?: boolean;
    confirm_streak?: number;
    smoothed_margin?: number;
    spurious_flip_count?: number;
    suppressed_flicker_count?: number;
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

test.describe.serial('FretCraft Studio v1.2 — Stage 06B/06C/06D/06F Playwright E2E & Benchmarks', () => {
  test.beforeAll(() => {
    wavHandle = createTempSynthGuitarWav();
    noisyWavHandle = createTempNoisyRoomGuitarWav();
    strumWavHandle = createTempStrumFingerLiftWav();
    quietLaptopWavHandle = createTempQuietLaptopMicGuitarWav();
  });

  test.afterAll(() => {
    if (wavHandle) {
      wavHandle.cleanup();
    }
    if (noisyWavHandle) {
      noisyWavHandle.cleanup();
    }
    if (strumWavHandle) {
      strumWavHandle.cleanup();
    }
    if (quietLaptopWavHandle) {
      quietLaptopWavHandle.cleanup();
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

      // Phase A: Default L_v = 2 (measures Tentative + Committed L_v = 2 + steady-state RTF)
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
  });
});
