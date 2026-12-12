#!/usr/bin/env node
/**
 * Deterministically builds `crates/fretcraft-wasm` via `wasm-pack build --target web --release`
 * and mirrors the generated artifacts into gitignored `web/.wasm-pkg/` for Vite/TS imports.
 */
import { execSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, '..');
const repoRoot = path.resolve(webDir, '..');
const crateRel = 'crates/fretcraft-wasm';
const pkgSrc = path.join(repoRoot, 'crates', 'fretcraft-wasm', 'pkg-web');
const pkgDst = path.join(webDir, '.wasm-pkg');

console.log('[build:wasm] Running wasm-pack build crates/fretcraft-wasm --target web --release ...');
if (process.platform === 'win32') {
  execSync(`wasm-pack build ${crateRel} --target web --release --out-dir pkg-web`, {
    stdio: 'inherit',
    cwd: repoRoot,
  });
} else {
  const res = spawnSync(
    'wasm-pack',
    ['build', crateRel, '--target', 'web', '--release', '--out-dir', 'pkg-web'],
    { stdio: 'inherit', cwd: repoRoot }
  );
  if (res.error) throw res.error;
  if (res.status !== 0) process.exit(res.status ?? 1);
}

fs.rmSync(pkgDst, { recursive: true, force: true });
fs.mkdirSync(pkgDst, { recursive: true });

const requiredFiles = [
  'fretcraft_wasm.js',
  'fretcraft_wasm.d.ts',
  'fretcraft_wasm_bg.wasm',
  'fretcraft_wasm_bg.wasm.d.ts',
  'package.json',
];

for (const fname of requiredFiles) {
  const src = path.join(pkgSrc, fname);
  if (!fs.existsSync(src)) {
    throw new Error(`[build:wasm] Missing expected wasm-pack artifact: ${src}`);
  }
  fs.copyFileSync(src, path.join(pkgDst, fname));
}

const wasmSize = fs.statSync(path.join(pkgDst, 'fretcraft_wasm_bg.wasm')).size;
console.log(
  `[build:wasm] Mirrored ${requiredFiles.length} artifacts to web/.wasm-pkg (fretcraft_wasm_bg.wasm = ${(wasmSize / 1024).toFixed(1)} KiB)`
);
