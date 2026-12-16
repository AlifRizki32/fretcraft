/**
 * Commit-pinned Browser Cache API + WebCrypto SHA-256 integrity verifier for FretCraft ONNX assets.
 *
 * Security & Bandwidth Contract:
 * - Every `.onnx` and `model-manifest.json` blob is verified via `crypto.subtle.digest('SHA-256', buf)`
 *   against the pinned digest in `shared/model_cdn_pins.json` BEFORE returning or caching.
 * - Mismatched digests throw `IntegrityError` and evict corrupted cache entries immediately.
 * - Validated blobs are persisted in Browser Cache API keyed by 40-char HF commit SHA so repeat
 *   loads are instant & offline at zero CDN bandwidth cost.
 */

import type { CacheSource } from '../types/fretcraft';

export class IntegrityError extends Error {
  public readonly expectedSha256: string;
  public readonly actualSha256: string;
  public readonly url: string;

  constructor(url: string, expectedSha256: string, actualSha256: string) {
    super(
      `SHA-256 integrity mismatch for ${url}: expected ${expectedSha256}, got ${actualSha256}`
    );
    this.name = 'IntegrityError';
    this.url = url;
    this.expectedSha256 = expectedSha256;
    this.actualSha256 = actualSha256;
  }
}

export interface CacheFetchDependencies {
  fetchFn?: typeof fetch;
  cacheStorage?: CacheStorage | null;
  subtle?: SubtleCrypto;
}

export interface FetchVerifiedOptions extends CacheFetchDependencies {
  cacheName: string;
  url: string;
  expectedSha256: string;
  expectedSizeBytes?: number;
  forceRefresh?: boolean;
  /** Backoff delays (ms) for bounded retries on transient network errors or HTTP 408/425/429/5xx. */
  retryDelaysMs?: number[];
  onProgress?: (loadedBytes: number, totalBytes: number, source: CacheSource) => void;
}

const DEFAULT_RETRY_DELAYS_MS: readonly number[] = [600, 1500, 3500];
const RETRYABLE_HTTP_STATUSES = new Set([408, 425, 429, 500, 502, 503, 504]);

export interface VerifiedAssetResult {
  buffer: ArrayBuffer;
  sha256: string;
  sizeBytes: number;
  source: CacheSource;
}

/** Computes lowercase hex SHA-256 using WebCrypto `crypto.subtle.digest`. */
export async function computeSha256Hex(
  data: ArrayBuffer | Uint8Array,
  subtle?: SubtleCrypto
): Promise<string> {
  const cryptoSubtle = subtle ?? globalThis.crypto?.subtle;
  if (!cryptoSubtle) {
    throw new Error('WebCrypto subtle.digest is unavailable in this environment');
  }
  const view = data instanceof Uint8Array ? data : new Uint8Array(data);
  const copy = new Uint8Array(view.byteLength);
  copy.set(view);
  const digest = await cryptoSubtle.digest('SHA-256', copy.buffer);
  const bytes = new Uint8Array(digest);
  let hex = '';
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, '0');
  }
  return hex;
}

function resolveCacheStorage(provided?: CacheStorage | null): CacheStorage | null {
  if (provided !== undefined) return provided;
  try {
    return typeof caches !== 'undefined' ? caches : null;
  } catch {
    return null;
  }
}

async function readStreamWithProgress(
  response: Response,
  fallbackTotalBytes: number,
  onProgress?: (loaded: number, total: number, source: CacheSource) => void
): Promise<ArrayBuffer> {
  const headerLen = Number(response.headers.get('content-length') || 0);
  const total = headerLen > 0 ? headerLen : fallbackTotalBytes;

  if (!response.body || typeof response.body.getReader !== 'function') {
    const buf = await response.arrayBuffer();
    onProgress?.(buf.byteLength, Math.max(total, buf.byteLength), 'network');
    return buf;
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.(loaded, Math.max(total, loaded), 'network');
    }
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged.buffer;
}

/**
 * Fetches a pinned binary/JSON asset via Browser Cache API with mandatory WebCrypto SHA-256 check.
 */
export async function fetchVerifiedPinnedAsset(
  options: FetchVerifiedOptions
): Promise<VerifiedAssetResult> {
  const {
    cacheName,
    url,
    expectedSha256,
    expectedSizeBytes = 0,
    forceRefresh = false,
    retryDelaysMs = DEFAULT_RETRY_DELAYS_MS,
    onProgress,
    fetchFn = globalThis.fetch.bind(globalThis),
    subtle,
  } = options;

  const expectedLower = expectedSha256.trim().toLowerCase();
  const storage = resolveCacheStorage(options.cacheStorage);
  let cache: Cache | null = null;

  if (storage) {
    try {
      cache = await storage.open(cacheName);
    } catch {
      cache = null;
    }
  }

  // 1. Check Browser Cache API first unless forceRefresh is set
  if (cache && !forceRefresh) {
    try {
      const cachedResp = await cache.match(url);
      if (cachedResp && cachedResp.ok) {
        const cachedBuf = await cachedResp.arrayBuffer();
        const actualSha = await computeSha256Hex(cachedBuf, subtle);
        if (actualSha === expectedLower) {
          onProgress?.(cachedBuf.byteLength, cachedBuf.byteLength, 'cache');
          return {
            buffer: cachedBuf,
            sha256: actualSha,
            sizeBytes: cachedBuf.byteLength,
            source: 'cache',
          };
        }
        // Evict corrupted cached blob and re-verify from network (or fail loudly on retry)
        await cache.delete(url);
      }
    } catch {
      // Fall through cleanly to network fetch
    }
  }

  // 2. Network fetch from immutable HF Public CDN commit-hash URL (anonymous, zero auth header).
  // Bounded exponential backoff retries transient CDN 5xx / 429 / network blips without retrying
  // permanent 4xx errors or SHA-256 IntegrityError failures.
  let response: Response | null = null;
  let lastNetworkErr: unknown = null;
  for (let attempt = 0; attempt <= retryDelaysMs.length; attempt++) {
    try {
      const resp = await fetchFn(url, {
        method: 'GET',
        mode: 'cors',
        credentials: 'omit',
        cache: 'default',
      });
      if (resp.ok) {
        response = resp;
        break;
      }
      if (!RETRYABLE_HTTP_STATUSES.has(resp.status) || attempt === retryDelaysMs.length) {
        throw new Error(`CDN fetch failed (${resp.status} ${resp.statusText}) for ${url}`);
      }
    } catch (err) {
      if (err instanceof IntegrityError || (err instanceof Error && err.message.startsWith('CDN fetch failed'))) {
        throw err;
      }
      lastNetworkErr = err;
      if (attempt === retryDelaysMs.length) {
        throw err;
      }
    }
    const delay = retryDelaysMs[attempt] ?? 0;
    await new Promise((r) => setTimeout(r, delay));
  }
  if (!response) {
    throw lastNetworkErr ?? new Error(`CDN fetch failed for ${url}`);
  }

  const buffer = await readStreamWithProgress(response, expectedSizeBytes, onProgress);
  const actualSha = await computeSha256Hex(buffer, subtle);
  if (actualSha !== expectedLower) {
    throw new IntegrityError(url, expectedLower, actualSha);
  }

  // 3. Persist verified immutable blob into Browser Cache API
  if (cache) {
    try {
      const contentType =
        response.headers.get('content-type') ||
        (url.endsWith('.json') ? 'application/json' : 'application/octet-stream');
      const cacheResponse = new Response(buffer.slice(0), {
        status: 200,
        headers: {
          'Content-Type': contentType,
          'X-FretCraft-SHA256': actualSha,
        },
      });
      await cache.put(url, cacheResponse);
    } catch {
      // Storage quota or private browsing mode — proceed cleanly in-memory
    }
  }

  return {
    buffer,
    sha256: actualSha,
    sizeBytes: buffer.byteLength,
    source: 'network',
  };
}

/** Checks whether a specific pinned URL is already present in the commit-keyed Cache API. */
export async function isPinnedAssetCached(
  cacheName: string,
  url: string,
  cacheStorage?: CacheStorage | null
): Promise<boolean> {
  const storage = resolveCacheStorage(cacheStorage);
  if (!storage) return false;
  try {
    const cache = await storage.open(cacheName);
    const match = await cache.match(url);
    return Boolean(match && match.ok);
  } catch {
    return false;
  }
}

/** Clears all FretCraft model caches (used if the user manually resets offline cache). */
export async function clearFretCraftCaches(cacheStorage?: CacheStorage | null): Promise<number> {
  const storage = resolveCacheStorage(cacheStorage);
  if (!storage) return 0;
  const keys = await storage.keys();
  let deleted = 0;
  for (const key of keys) {
    if (key.startsWith('fretcraft-cdn-')) {
      if (await storage.delete(key)) deleted++;
    }
  }
  return deleted;
}
