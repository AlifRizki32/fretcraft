# Panduan Deploy Cloudflare Pages (Rp 0) & Protokol Uji Perangkat Nyata (Tahap 06B)

> **Status Pengujian Perangkat Nyata**: `pending_manual_hardware_test` (0 data fiktif; diisi langsung setelah uji manual pada perangkat Android & iOS nyata di [`real_device_results_pending.json`](real_device_results_pending.json)).

---

## 1. Panduan Deploy Gratis Cloudflare Pages (Rp 0)

1. Buka **Cloudflare Dashboard → Workers & Pages → Create → Pages → Connect to Git** dan pilih repositori `AlifRizki32/fretcraft` (branch `main`).
2. Gunakan konfigurasi build berikut:
   - **Root directory**: `/` *(atau jalankan dari akar repo agar `crates/fretcraft-wasm` tersedia)*
   - **Build command**: `pnpm --dir web install --frozen-lockfile && pnpm --dir web run build`
   - **Build output directory**: `web/dist`
   - **Prasyarat CI**: Pastikan `rustup` (`wasm32-unknown-unknown`) dan `wasm-pack` tersedia di build image, atau deploy langsung dari lokal via Wrangler CLI (`npx wrangler pages deploy web/dist --project-name fretcraft`) setelah `pnpm --dir web run build`.
3. **Verifikasi Kontrak Deployment (`scripts/audit_web_dist.py`)**:
   - Seluruh berkas di `web/dist/` **wajib `< 25 MiB`** (saat ini puncak `14,16 MiB` untuk `ort-wasm-simd-threaded-*.wasm`; total `15,16 MiB`).
   - Header `Cross-Origin-Opener-Policy` & `Cross-Origin-Embedder-Policy` **MATI** (`web/public/_headers`), dan rute SPA `/credits` & `/studio` dilayani oleh `web/public/_redirects` (`/* /index.html 200`).
   - Bobot ONNX (`1,38 MB` INT8 / `2,36 MB` FP16) diunduh langsung dari Hugging Face Public CDN berkunci commit-hash 40 karakter (`shared/model_cdn_pins.json`) dan diverifikasi WebCrypto `SHA-256` sebelum disimpan di Browser Cache API.

---

## 2. Protokol Uji Perangkat Nyata (Android Low-End & iOS Safari >= 16.4)

Uji dilakukan pada URL produksi HTTPS Cloudflare Pages (HTTPS wajib untuk `getUserMedia`, `AudioWorklet`, `Cache API`, dan `crypto.subtle.digest`):

### A. Perangkat Target Wajib
1. **Android Low-End (Chrome terbaru)**: mis. Snapdragon 6xx / MediaTek Helio G-series, RAM 3–4 GB, Android 11+.
2. **iOS Safari >= 16.4**: iPhone / iPad dengan iOS/iPadOS 16.4+ (verifikasi dukungan `AudioWorklet` + WebAssembly SIMD + `preservesPitch` + `getUserMedia` raw audio).

### B. Checklist Langkah & Pencatatan ke `real_device_results_pending.json`
1. **Cold Load & Verifikasi SHA-256**:
   - Buka halaman utama di jendela bersih; catat `cold_load_ms` hingga badge **`SHA-256 Terverifikasi`** muncul.
   - Pastikan tidak ada error konsol, CSP, atau CORS; konfirmasi `COOP/COEP: OFF`.
2. **Offline Cache API Reload**:
   - Muat ulang halaman (atau aktifkan mode pesawat setelah muat awal) dan pastikan badge **`Cache API Luring (Rp 0)`** muncul tanpa unduhan `.onnx` ulang; catat `cache_reload_ms`.
3. **Uji Mode Live Mic (Gitar Akustik / Elektrik Nyata)**:
   - Klik **Mulai Mikrofon Live**, izinkan mikrofon, petik progresi `C -> G -> Am -> F` selama `>= 60 detik`.
   - Catat:
     * Apakah VU Meter responsif tanpa distorsi/mute (`vu_meter_ok`),
     * Apakah Live Tuner badge (`±50 cent`) stabil mengikuti gitar (`tuner_ok`),
     * Nilai **`RTF`** (`rtf_p50`), **`DSP ms`**, **`ONNX ms`**, dan **`Queue`** yang tampil pada strip telemetri bawah,
     * Persepsi kelancaran audio/UI pada `L_v = 1` vs `L_v = 2` serta stabilitas termal selama 3 menit penggunaan terus-menerus.
4. **Uji Mode File Studio**:
   - Unggah berkas audio `.mp3` / `.wav` berdurasi `~30–60 detik`.
   - Catat waktu total analisis (`studio_rtf`), cek klik-untuk-lompat pada Waveform, A-B Loop + Speed `0.75x`, pergantian 5 Tuning + Smart Auto-Capo, serta keberhasilan unduhan `.lab` / `.json` / `.txt`.
5. **Uji Rute `/credits` & Dwibahasa ID/EN**:
   - Pastikan halaman `/credits` terbuka lancar saat refresh langsung dan tombol `ID -> EN` mengganti seluruh teks tanpa teks terpotong pada layar mobile.

> Setelah uji manual selesai, salin nilai aktual ke `docs/paper/06_web_benchmark/real_device_results_pending.json` dan ubah status menjadi `"verified_real_hardware"` sebelum penyusunan tabel final Tahap 07.
