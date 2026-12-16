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

---

## 3. Tier B — Protokol Uji Akustik Gitar Nyata Pasca-Tahap 06G (`RFC-0009`)

> **Status Eksekusi Perangkat Nyata**: `pending_manual_hardware_test` (checklist verifikasi langsung pada gitar akustik steel/nilon & mikrofon nyata pasca-penyempurnaan *Hierarchical Precision* — `0` data hardware fiktif).

1. **Verifikasi 3 Mode Kosakata (`Cakupan Akor`: `Sederhana` / `Standar` / `Pro`)**:
   - Pastikan mode default aktif **`Standar`** (`73`-state + *verified slash*), lalu uji perpindahan cepat **`Sederhana`** (hanya `Maj / Min / 5 / N` tanpa *slash*) dan **`Pro`** (`133`-state penuh).
2. **Uji Triad Murni & Penekanan *"Anak Chord"* (`C -> G -> Am -> F -> D`)**:
   - Petik lambat hingga tempo sedang (`~80–110 BPM`) dengan membiarkan setiap akor berdengung `>= 2 detik`; catat apakah terjadi kebocoran ekstensi (`maj7`, `7`, `sus2`, `sus4`) atau *slash bass* palsu (`C/G`, `C/E`) serta kestabilan *sustain* hingga ekor nada.
3. **Uji Ekstensi Disengaja, *Power-5*, & *Verified Slash* (`G7 -> Cmaj7 -> Am7 -> E5 -> D/F#`)**:
   - Pastikan `G7`, `Cmaj7`, `Am7`, dan `E5` dikenali akurat di mode `Standar`; saat berpindah ke `D/F#` (ibu jari memetik `F#2` di senar 6 fret 2), verifikasi `D/F#` muncul stabil sedangkan pada mode `Sederhana` disederhanakan bersih menjadi `D` dan `E5` tetap dipertahankan.
4. **Uji Artefak Non-Akor, Deteksi Solo ($N_{\text{eff}}$), & *Arpeggio Let-Ring***:
   - Lakukan *finger squeak* pergeseran fret, ketukan bodi kayu gitar, dan *pick scrape* pelan saat tidak memetik akor -> verifikasi layar bertahan di `Hening` (`N`).
   - Petik melodi satu per satu (*single-note scale*) `>= 2 detik` -> verifikasi lencana **`Kemungkinan Melodi / Solo`** (`Single-Note Melody Likely`) muncul tanpa menutup gerbang secara keliru saat langsung masuk ke *arpeggio* `Am` yang dibiarkan bergema (*let-ring*).
5. **Uji Tuning Alternatif, `Capo 5`, & Reset Hening Tuner (`5 detik`)**:
   - Uji `Drop-D` (`D5/D`), `DADGAD`, serta `Capo Fret 5`, lalu hentikan permainan selama **`5 detik`** dalam kondisi hening -> verifikasi indikator **Tuner Gitar** kembali bersih ke `~0.0¢` dan tidak memicu akor hantu selama jeda hening.
6. **Diagnostik Mandiri Mode Belajar (`RFC-0011`, Tahap 06I)**:
   - Jika suatu genjrengan pada Mode **Belajar (Presisi 2-Tahap)** ditolak pada gitar nyata, periksa petunjuk singkat 2 detik di bawah dial (`Terlalu pelan` / `Petikan terlalu singkat` / `Kurang jelas`) lalu buka laci **Jejak Diagnostik** dan klik **`Salin Jejak Diagnostik JSON`** untuk mengekspor 20 event terakhir (`stageState`, `lastRejectReason`, `pRoot`, `margin`, `chromaSim`, `inChordEnergy`, `verifyPath`, `rmsDb`, `resetGen`, `verifySeq`) guna audit cepat tanpa merekam audio.
