import { webcrypto } from 'node:crypto';
import { describe, expect, it, vi } from 'vitest';
import {
  clearFretCraftCaches,
  computeSha256Hex,
  fetchVerifiedPinnedAsset,
  IntegrityError,
  isPinnedAssetCached,
} from '../lib/modelCache';

class MockCache implements Cache {
  private store = new Map<string, Response>();

  async match(request: RequestInfo | URL): Promise<Response | undefined> {
    const key = typeof request === 'string' ? request : request instanceof URL ? request.href : request.url;
    const resp = this.store.get(key);
    return resp ? resp.clone() : undefined;
  }

  async put(request: RequestInfo | URL, response: Response): Promise<void> {
    const key = typeof request === 'string' ? request : request instanceof URL ? request.href : request.url;
    this.store.set(key, response.clone());
  }

  async delete(request: RequestInfo | URL): Promise<boolean> {
    const key = typeof request === 'string' ? request : request instanceof URL ? request.href : request.url;
    return this.store.delete(key);
  }

  async add(): Promise<void> {
    throw new Error('not implemented');
  }
  async addAll(): Promise<void> {
    throw new Error('not implemented');
  }
  async keys(): Promise<readonly Request[]> {
    return [];
  }
  async matchAll(): Promise<readonly Response[]> {
    return [];
  }
}

class MockCacheStorage implements CacheStorage {
  private buckets = new Map<string, MockCache>();

  async open(cacheName: string): Promise<Cache> {
    let c = this.buckets.get(cacheName);
    if (!c) {
      c = new MockCache();
      this.buckets.set(cacheName, c);
    }
    return c;
  }

  async has(cacheName: string): Promise<boolean> {
    return this.buckets.has(cacheName);
  }

  async delete(cacheName: string): Promise<boolean> {
    return this.buckets.delete(cacheName);
  }

  async keys(): Promise<string[]> {
    return [...this.buckets.keys()];
  }

  async match(): Promise<Response | undefined> {
    return undefined;
  }
}

const subtle = webcrypto.subtle as unknown as SubtleCrypto;

describe('modelCache — WebCrypto SHA-256 & Browser Cache API', () => {
  it('fetches from network, verifies SHA-256, stores in commit-keyed cache, and hits cache offline on repeat', async () => {
    const payload = new TextEncoder().encode('fretcraft-verified-onnx-bytes-v1.2');
    const expectedSha = await computeSha256Hex(payload, subtle);
    const cacheStorage = new MockCacheStorage();
    const url = 'https://huggingface.co/Jamaludinnnnm/fretcraft-onnx/resolve/a8a69a343e156ddd2557442330c398e3bf5876c1/fretnet-int8.onnx';
    const cacheName = 'fretcraft-cdn-v1-a8a69a343e156ddd2557442330c398e3bf5876c1';

    const fetchFn = vi.fn(async () => new Response(payload, { status: 200 }));
    const progressCalls: Array<[number, number, string]> = [];

    const first = await fetchVerifiedPinnedAsset({
      cacheName,
      url,
      expectedSha256: expectedSha,
      expectedSizeBytes: payload.byteLength,
      fetchFn: fetchFn as unknown as typeof fetch,
      cacheStorage,
      subtle,
      onProgress: (loaded, total, source) => progressCalls.push([loaded, total, source]),
    });

    expect(first.source).toBe('network');
    expect(first.sha256).toBe(expectedSha);
    expect(first.sizeBytes).toBe(payload.byteLength);
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(progressCalls.length).toBeGreaterThan(0);
    expect(await isPinnedAssetCached(cacheName, url, cacheStorage)).toBe(true);

    // Repeat call must serve strictly from Cache API with zero network fetch
    const second = await fetchVerifiedPinnedAsset({
      cacheName,
      url,
      expectedSha256: expectedSha,
      fetchFn: fetchFn as unknown as typeof fetch,
      cacheStorage,
      subtle,
    });

    expect(second.source).toBe('cache');
    expect(second.sha256).toBe(expectedSha);
    expect(fetchFn).toHaveBeenCalledTimes(1);

    const cleared = await clearFretCraftCaches(cacheStorage);
    expect(cleared).toBe(1);
    expect(await isPinnedAssetCached(cacheName, url, cacheStorage)).toBe(false);
  });

  it('hard-rejects tampered network blobs with IntegrityError and does not pollute Cache API', async () => {
    const genuine = new TextEncoder().encode('genuine-model');
    const tampered = new TextEncoder().encode('tampered-model');
    const expectedSha = await computeSha256Hex(genuine, subtle);
    const cacheStorage = new MockCacheStorage();
    const url = 'https://huggingface.co/example/fretnet-int8.onnx';
    const cacheName = 'fretcraft-cdn-v1-test';

    const fetchFn = vi.fn(async () => new Response(tampered, { status: 200 }));

    await expect(
      fetchVerifiedPinnedAsset({
        cacheName,
        url,
        expectedSha256: expectedSha,
        fetchFn: fetchFn as unknown as typeof fetch,
        cacheStorage,
        subtle,
      })
    ).rejects.toBeInstanceOf(IntegrityError);

    expect(await isPinnedAssetCached(cacheName, url, cacheStorage)).toBe(false);
  });

  it('evicts corrupted cached entries and recovers automatically from verified network response', async () => {
    const genuine = new TextEncoder().encode('clean-manifest-bytes');
    const corrupted = new TextEncoder().encode('corrupted-cache-bytes');
    const expectedSha = await computeSha256Hex(genuine, subtle);
    const cacheStorage = new MockCacheStorage();
    const url = 'https://huggingface.co/example/model-manifest.json';
    const cacheName = 'fretcraft-cdn-v1-recover';

    const cache = await cacheStorage.open(cacheName);
    await cache.put(url, new Response(corrupted, { status: 200 }));

    const fetchFn = vi.fn(async () => new Response(genuine, { status: 200 }));

    const res = await fetchVerifiedPinnedAsset({
      cacheName,
      url,
      expectedSha256: expectedSha,
      fetchFn: fetchFn as unknown as typeof fetch,
      cacheStorage,
      subtle,
    });

    expect(res.source).toBe('network');
    expect(res.sha256).toBe(expectedSha);
    expect(fetchFn).toHaveBeenCalledTimes(1);
  });

  it('retries transient HTTP 502 responses with backoff and succeeds once CDN returns 200', async () => {
    const payload = new TextEncoder().encode('retry-verified-onnx-bytes');
    const expectedSha = await computeSha256Hex(payload, subtle);
    const cacheStorage = new MockCacheStorage();
    const url = 'https://huggingface.co/example/transient-502.onnx';
    const cacheName = 'fretcraft-cdn-v1-retry';

    let call = 0;
    const fetchFn = vi.fn(async () => {
      call += 1;
      if (call <= 2) {
        return new Response(null, { status: 502, statusText: 'Bad Gateway' });
      }
      return new Response(payload, { status: 200 });
    });

    const res = await fetchVerifiedPinnedAsset({
      cacheName,
      url,
      expectedSha256: expectedSha,
      retryDelaysMs: [0, 0, 0],
      fetchFn: fetchFn as unknown as typeof fetch,
      cacheStorage,
      subtle,
    });

    expect(res.source).toBe('network');
    expect(res.sha256).toBe(expectedSha);
    expect(fetchFn).toHaveBeenCalledTimes(3);
  });

  it('never retries permanent HTTP 404 or SHA-256 IntegrityError failures', async () => {
    const genuine = new TextEncoder().encode('expected-bytes');
    const tampered = new TextEncoder().encode('corrupted-bytes');
    const expectedSha = await computeSha256Hex(genuine, subtle);
    const cacheStorage = new MockCacheStorage();
    const cacheName = 'fretcraft-cdn-v1-noretry';

    const fetch404 = vi.fn(async () => new Response(null, { status: 404, statusText: 'Not Found' }));
    await expect(
      fetchVerifiedPinnedAsset({
        cacheName,
        url: 'https://huggingface.co/example/missing.onnx',
        expectedSha256: expectedSha,
        retryDelaysMs: [0, 0, 0],
        fetchFn: fetch404 as unknown as typeof fetch,
        cacheStorage,
        subtle,
      })
    ).rejects.toThrow(/CDN fetch failed \(404/);
    expect(fetch404).toHaveBeenCalledTimes(1);

    const fetchBadSha = vi.fn(async () => new Response(tampered, { status: 200 }));
    await expect(
      fetchVerifiedPinnedAsset({
        cacheName,
        url: 'https://huggingface.co/example/tampered.onnx',
        expectedSha256: expectedSha,
        retryDelaysMs: [0, 0, 0],
        fetchFn: fetchBadSha as unknown as typeof fetch,
        cacheStorage,
        subtle,
      })
    ).rejects.toBeInstanceOf(IntegrityError);
    expect(fetchBadSha).toHaveBeenCalledTimes(1);
  });
});
