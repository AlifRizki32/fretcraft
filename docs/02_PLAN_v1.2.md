# FretCraft v1.2 — Rencana Eksekusi Bertahap (Phase Plan)

> **Referensi Utama**: [`AGENT_RULES.md`](../AGENT_RULES.md) · [`docs/01_BLUEPRINT_v1.2.md`](01_BLUEPRINT_v1.2.md) · [`docs/licenses/AUDIT.md`](licenses/AUDIT.md)

Rencana ini memecah pengerjaan **FretCraft v1.2** menjadi 7 gerbang berurutan (Tahap 00 s.d. Tahap 06). Setiap tahap baru hanya boleh dimulai setelah seluruh kriteria *Exit Gate* tahap sebelumnya terverifikasi.

---

## Ringkasan Peta Tahapan

| Tahap | Fokus Utama | Artefak Kunci | Status Saat Ini |
|---|---|---|---|
| **Tahap 00** | Bootstrap toolchain, tata kelola v1.2, audit lisensi primer | `.gitignore`, `.venv/`, `AGENT_RULES.md`, `Blueprint`, `Plan`, `AUDIT.md` | **Sedang Diselesaikan (Sesi Ini)** |
| **Tahap 01A** | Implementasi Rust Core (`crates/fretcraft-core`) | DSP (`rubato`, IIR-7, Synced Ring-Buffer, 4 jendela CQT, `log1p`), `tuning.rs`, `viterbi.rs`, `voicing.rs` | Berikutnya |
| **Tahap 01B** | Binding PyO3 + WASM, uji paritas & `LOCKS.json` | Wheel `maturin`, paket `wasm-pack`, `shared/LOCKS.json` (SHA-256) | Terjadwal |
| **Tahap 02** | Kurasi korpus cleanroom, sintesis SFZ/SF3, deduplikasi & augmentasi | Pipeline RIR/Noise terfilter, `fpcalc` dedup, manifest Jalur A vs Jalur B | Terjadwal |
| **Tahap 03** | Pelatihan `FretCraftNet-Tiny`, ablasi jendela & Dual-Track A/B | Log/tabel/figur di `docs/paper/`, evaluasi `mir_eval` | Terjadwal |
| **Tahap 04** | Ekspor ONNX, kuantisasi `MatMul`-only INT8 (`< 8 MB`) + FP16 & pin HF CDN | Model terkalibrasi, commit-hash HF terpisah Jalur A vs Jalur B | Terjadwal |
| **Tahap 05** | Aplikasi Web Glass-Clay (`#F4F6FB`), Module Worker, ID/EN | Web app + Dedicated Worker (`numThreads=1`, `proxy=false`, COOP/COEP off) | Terjadwal |
| **Tahap 06** | Verifikasi E2E Playwright, audit Cloudflare Pages & finalisasi paper | Laporan E2E, cek `< 25 MiB`/berkas, naskah akhir v1.2 | Terjadwal |

---

## Rincian Tiap Tahap & Gerbang

### Tahap 00 — Bootstrap Lingkungan, Spesifikasi v1.2 & Audit Lisensi Primer *(Sesi Ini)*
- **Lingkup**:
  - Inisialisasi Git (`main` -> `https://github.com/AlifRizki32/fretcraft`) dengan `.gitignore` ketat.
  - Verifikasi toolchain lokal Windows (`rustc`, `cargo`, `wasm32-unknown-unknown`, `clippy`, `rustfmt`, `wasm-pack`, Python 3.11 + `.venv`, Node.js + `npm`/`pnpm`, `ffmpeg`, `fpcalc`).
  - Verifikasi autentikasi `HF_TOKEN` dan `KAGGLE_API_TOKEN` tanpa membocorkan nilai rahasia.
  - Penulisan `AGENT_RULES.md`, `docs/01_BLUEPRINT_v1.2.md`, `docs/02_PLAN_v1.2.md`, dan audit primer HTTP/API/ZIP `docs/licenses/AUDIT.md` tanpa sel `"tidak jelas"`.
- **Exit Gate**:
  - Seluruh pemeriksaan pre-commit bersih dari secret & biner besar; commit & push ke `origin/main` berhasil.
  - **Dilarang menulis kode Rust inti pada sesi ini.**

### Tahap 01A — Implementasi Rust Core (`crates/fretcraft-core`)
- **Lingkup**:
  - Setup workspace Cargo `crates/fretcraft-core` dengan `rubato` (`sinc_len = 64`).
  - Modul `dsp`: Polyphase Half-Band IIR orde-7 (`80 dB`), Synced Ring-Buffer 6 oktaf (`D2–C#8`, 144 bin, 24 bpo, `hop = 1024`), serta 4 varian jendela kausal (`Symmetric Hann`, `Asymmetric Dual-Hann`, `Causal Gammatone`, `Hybrid Asym-VQT gamma=2 Hz`) yang mengeluarkan `log1p` mentah.
  - Modul `tuning.rs`: statistik sirkular terbobot (`< 1,2 kHz`, EMA `T_half = 2,0 s`, `|z| > 0,55`) + pergeseran Lanczos-3 6-tap.
  - Modul `viterbi.rs`: 133 state (`12 Root × 11 Quality + N`) + Bass terkondisi; mode Live (*forward filtering* + *fixed-lag Viterbi*) & mode File (HSMM `D_max = 64` + ekor geometrik `p_tail`).
  - Modul `voicing.rs`: generator multi-tuning (`EADGBE`, `Drop-D`, `Eb`, `DADGAD`, `Open G`), loader anchor `chords-db`, biaya milimeter logaritmik (`648 mm`) + RHC + guard `open-string + fret > 4` di EADGBE, Sum-Cost DP & Hybrid Sum+Minimax DP, Smart Auto-Capo `0..7` (regularisasi `c > 5`).
- **Exit Gate**: `cargo test`, `cargo clippy -- -D warnings`, dan `cargo fmt --check` lulus 100%; uji unit setiap modul DSP, dekoder, dan voicing hijau.

### Tahap 01B — Binding PyO3 & WASM, Uji Paritas & Kunci `LOCKS.json`
- **Lingkup**:
  - Ekspos antarmuka PyO3 (kompilasi via `maturin` ke `.venv/`) dan `wasm-bindgen` (kompilasi via `wasm-pack` ke target web).
  - Uji paritas numerik otomatis pada berkas audio sintetis dan rekaman nyata: selisih fitur `log1p`, estimasi tuning, jalur Viterbi/HSMM, dan output voicing antara Rust native, Python PyO3, dan WASM (`node`/headless) berada dalam toleransi float32/float64.
  - Pembuatan dan penguncian `shared/LOCKS.json` beserta hash SHA-256 seluruh konstanta kontrak; buat `docs/decisions/RFC-0001-*.md` sebagai kontrak dasar.
- **Exit Gate**: Suite `pytest` paritas lulus 100%; `shared/LOCKS.json` terkunci.

### Tahap 02 — Pipeline Korpus Cleanroom, Sintesis SFZ/SF3 & Augmentasi
- **Prasyarat Alat**: Pasang `sfizz` (`sfizz_render`) dan `fluidsynth` untuk Windows (rilis resmi / MSYS2 / conda — dicatat belum tersedia di `winget` pada Tahap 00).
- **Lingkup**:
  - Unduh & verifikasi korpus HIJAU (`GuitarSet`, `Guitar-TECHS`, `EGSet12`, `EGFxSet`, `Slakh2100`, `SPDMX/PDMX`) serta sumber AMBER dengan filter kode wajib:
    - `severyn-k/isolated-guitar-chords`: **buang seluruh folder `Noise/`** (`rodriler` tidak digabung ganda).
    - `FSD50K`: filter metadata otomatis yang **hanya meloloskan klip `CC0-1.0`**.
    - `PaRIRset`: whitelist ketat **hanya `d1_*`, `d2_*`, `d3_*`, dan `test/*_test.wav`**; blokir keras `GP_ACE`, `GP_MIT`, `GP_SLR28`.
    - Noise & RIR pelengkap: `MUSAN` (`SLR17`), `AIR v1.4`, `OpenSLR SLR28` (dan `OpenAIR` hanya bila server pulih serta per-berkas lolos verifikasi CC BY/CC0).
  - Sintesis offline dari 4 SFZ CC0 (`emilyguitar`, `shinyguitar`, `black-and-green-guitars`, `freepats`) + `MuseScore_General.sf3`.
  - Augmentasi efek offline terisolasi memakai `spotify/pedalboard` (`GPL-3.0`) dalam skrip terpisah.
  - Deduplikasi sidik jari akustik lintas split menggunakan `fpcalc` (Chromaprint 1.6.2) untuk mencegah kebocoran lagu antar train/val/test.
  - Ekstraksi fitur `log1p` melalui binding PyO3 `fretcraft-core` dan pemisahan manifest **Jalur A** vs **Jalur B**.
- **Exit Gate**: 0 kontaminasi Daftar Hitam (`AUDIT.md`), 0 duplikasi `fpcalc` lintas split, statistik normalisasi dihitung hanya dari fold pelatihan.

### Tahap 03 — Pelatihan `FretCraftNet-Tiny`, Ablasi & Dual-Track A/B
- **Lingkup**:
  - Jalankan studi ablasi 4 jendela kausal (`Sym Hann`, `Asym Dual-Hann`, `Causal Gammatone`, `Hybrid Asym-VQT gamma=2 Hz`) pada arsitektur `FretCraftNet-Tiny` (~1,16M parameter, grid `W ∈ {32, 44}`, `L_a ∈ {1, 2, 3}`).
  - Latih model **Jalur B** (100% cleanroom HIJAU) dan model **Jalur A** (distilasi `BTC-ISMIR19`, terisolasi untuk riset/paper `CC BY-NC-SA 4.0`).
  - Evaluasi menggunakan `mir_eval` (Root, Maj/Min, Triads, Sevenths, Segmentation, Slash/Bass) serta ukur latensi stream.
  - Simpan log pelatihan, tabel metrik, dan grafik ke `docs/paper/{logs,tables,figs}/`.
- **Exit Gate**: Arsitektur dan jendela pemenang terkunci via RFC di `docs/decisions/` dan pembaruan `LOCKS.json`.

### Tahap 04 — Ekspor ONNX, Kuantisasi `MatMul`-only INT8 & Rilis Bobot
- **Lingkup**:
  - Ekspor model pemenang Jalur B (dan Jalur A terpisah) ke ONNX; jalankan kuantisasi **`MatMul`-only INT8** (verifikasi ukuran **`< 8 MB`**) dan **FP16**.
  - Uji degradasi akurasi INT8 vs FP16 di `onnxruntime` Python serta kalibrasi probabilitas untuk `viterbi.rs`.
  - Unggah bobot ke repositori Hugging Face masing-masing (repo publik MIT/Apache-2.0 untuk Jalur B; repo terpisah `CC BY-NC-SA 4.0` untuk Jalur A) dan pin **commit-hash** penuh ke `shared/LOCKS.json`.
- **Exit Gate**: Model INT8 `< 8 MB`, paritas keluaran ONNX terverifikasi, commit-hash HF terkunci.

### Tahap 05 — Aplikasi Web FretCraft
- **Lingkup**:
  - Bangun aplikasi web (`pnpm`) menggunakan paket WASM `fretcraft-core` dan `onnxruntime-web`.
  - Konfigurasi wajib: **Dedicated Module Worker** (`numThreads = 1`, `proxy = false`), **COOP/COEP mati default**, `getUserMedia` raw audio (`echoCancellation/noiseSuppression/autoGainControl = false`).
  - Antarmuka **Glass-Clay terang (`#F4F6FB`)**, dwibahasa **ID/EN**, mode Live (tentatif + committed) & mode File (HSMM), pilihan 5 tuning + profil DP Pemula/Menengah-Mahir + Smart Auto-Capo `0..7`.
- **Exit Gate**: Build produksi `web/dist/` bersih dan lolos uji fungsional lokal tanpa error konsol/CSP.

### Tahap 06 — Verifikasi E2E Playwright, Cloudflare Pages & Finalisasi Paper
- **Lingkup**:
  - Instalasi browser Playwright pada lingkungan uji.
  - Uji E2E otomatis lintas mode File dan simulasi Live Audio, validasi tidak ada ketergantungan `SharedArrayBuffer`/COOP/COEP, dan audit ukuran setiap berkas pada `web/dist/` (`< 25 MiB`/berkas untuk Cloudflare Pages).
  - Finalisasi tabel, grafik ablasi, dan laporan riset v1.2 di `docs/paper/`.
- **Exit Gate**: Seluruh uji Playwright hijau, batas Cloudflare Pages terpenuhi, rilis v1.2 siap dipublikasikan.
