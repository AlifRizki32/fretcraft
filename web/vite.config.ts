import path from 'node:path';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@shared': path.resolve(repoRoot, 'shared'),
      '@wasm': path.resolve(__dirname, '.wasm-pkg'),
    },
  },
  server: {
    port: 5173,
    strictPort: false,
    fs: {
      allow: [repoRoot],
    },
    // Explicitly NO Cross-Origin-Opener-Policy / Cross-Origin-Embedder-Policy headers
    headers: {},
  },
  preview: {
    port: 4173,
    headers: {},
  },
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web', '@wasm/fretcraft_wasm.js'],
  },
  build: {
    target: 'es2022',
    sourcemap: false,
    assetsInlineLimit: 4096,
    rollupOptions: {
      output: {
        manualChunks: {
          react: ['react', 'react-dom'],
        },
      },
    },
  },
});
