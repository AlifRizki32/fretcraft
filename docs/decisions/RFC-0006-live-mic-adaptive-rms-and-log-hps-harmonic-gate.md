# RFC-0006: Live Mic Anti-Noise Stack (`60 Hz` HPF, Adaptive RMS + Log-HPS Harmonic Gate, & `LiveDecoder` `N`-Gating)

- **Status**: Disetujui & Terverifikasi (Tahap 06C — `2026-12-13`)
- **Terhubung ke**: `RFC-0001`, `RFC-0002`, `RFC-0003`, `RFC-0005`
- **Prinsip Penguncian**: *Zero-Retrain* (bobot ONNX pada `shared/model_cdn_pins.json` tidak diubah; seluruh `13/13` SHA-256 `shared/LOCKS.json` Stage-2 tetap utuh; jalur evaluasi *offline* P1/P2/P3 & `300/300` *Golden Vectors* tidak berubah).

---

## 1. Masalah Empiris di Lapangan (Pengujian Live Mic Lokal)
Saat pengujian langsung menggunakan mikrofon laptop pada kondisi ruangan nyata pasca-Tahap 06B, noise lingkungan memicu deteksi akor liar (*false positive*) ketika gitar diam atau di sela petikan karena tiga faktor berinteraksi:
1. Audio `getUserMedia` sengaja disetel mentah (`echoCancellation: false`, `noiseSuppression: false`, `autoGainControl: false`) demi menjaga keutuhan harmonik gitar, sehingga dengung listrik `50/60 Hz`, suara kipas, dan ketukan mekanis ikut masuk ke `StreamProcessor`.
2. Prior transisi `decoder_priors` hasil estimasi *strictly from GuitarSet real train* memiliki durasi kelas `N` mendekati `0,0` detik (`N` hampir tidak muncul di GuitarSet *comp*), sehingga `LiveDecoder::step` enggan berpindah kembali ke state `N` begitu sebuah akor sempat terpicu.
3. Belum ada penyaring harmonis berbasis CQT untuk membedakan bunyi gitar berharmonik dengan noise *broadband*/*percussive* berenergi sedang.

---

## 2. Keputusan Arsitektur (*Zero-Retrain*, Tanpa FFT Tambahan)

### 2.1 Pre-Filter Butterworth High-Pass Orde-2 `60 Hz` (Khusus Live Mic)
- Kelas [`BiquadHpf60`](../../crates/fretcraft-core/src/noise_gate.rs) pada `crates/fretcraft-core/src/stream.rs` disisipkan pada aliran `22.050 Hz` **hanya** bila `StreamProcessor::set_live_hpf(true)` diaktifkan oleh mode *Live Mic*.
- Nilai *default* `live_hpf_enabled` tetap **`false`** pada `StreamProcessor::new` maupun `File Studio` dan skrip evaluasi P1/P2/P3, menjaga paritas bit-eksak `300/300` *Golden Vectors* serta distribusi tensor masukan model ONNX saat transkripsi berkas audio.
- Terverifikasi unit test: meredam dengung `50 Hz` `> 4,2 dB` dan `20 Hz` `> 18 dB`, sambil mempertahankan nada rendah Drop-D `D2 (73,42 Hz)` (`> -1,8 dB`) dan pita gitar `220 Hz` (`> -0,1 dB`).

### 2.2 Adaptive RMS Gate + Parallel Log-HPS Harmonicity & Spectral Flatness Gate
- Modul [`crates/fretcraft-core/src/noise_gate.rs`](../../crates/fretcraft-core/src/noise_gate.rs) (`LiveNoiseGate` & [`WasmLiveNoiseGate`](../../crates/fretcraft-wasm/src/lib.rs)) memproses langsung `Frame.rms_db` dan `Frame.raw_log_cqt` (`144` bin, `24` bin/oktaf) yang **sudah dihitung** oleh `CqtEngine` (tanpa FFT tambahan):
  1. **Log-Harmonic Product Spectrum (Log-HPS)** pada *offset* harmonik konstan $\Delta = \{0, 24, 38, 48\}$ bin ($f_0, 2f_0, 3f_0, 4f_0$) sepanjang fundamental gitar `D2..E5`, dengan penjaga nada tunggal `upper_avg * 1.5` serta ambang minimum puncak pita aktif `MIN_INBAND_CQT_PEAK = 0.0012`.
  2. **Spectral Flatness** (rasio *geometric mean* terhadap *arithmetic mean* magnitudo linier pada pita aktif `0..108`) untuk mendeteksi spektrum datar noise kipas/desis/*knocks*, disetel agar tidak menutup pada serangan petikan (*strum burst*) akor 6-senar polifonik (`max_spectral_flatness = 0.62` pada preset `Normal`, plus batas adaptif `0.72` saat `harmonicity_score >= 1.45 * min_harmonicity`).
  3. **Histeresis RMS (`6,0 dB`) + Hangover (`~200 ms`)**: Menahan gerbang tetap terbuka selama ekor peluruhan (*decay*) akor gitar tanpa langsung menutup di sela petikan cepat, sekaligus mencegah buka-tutup bergetar (*chatter*).
  4. **Kalibrasi Noise Ruangan 2 Detik** (`begin_calibration` / `finish_calibration`): Mengukur persentil ke-75 `rms_db` (`noise_floor_db`) dan persentil ke-90 skor Log-HPS saat pengguna diam, lalu menyetel `open_db = clamp(noise_floor_db + 10 dB, -56, -24)` dan `min_harmonicity = clamp(ambient_harmonicity_p90 + 0.35, 1.05, 1.85)`.

### 2.3 Perbaikan `N`-Prior & *Soft Emission Clamping* pada `LiveDecoder::step_live_gated`
- Metode baru [`LiveDecoder::step_live_gated`](../../crates/fretcraft-core/src/viterbi.rs) (`LiveGatingOptions`) dipakai eksklusif oleh *Worker* mode *Live Mic* (`fretcraft.worker.ts`) tanpa menyentuh `LiveDecoder::step` maupun `FactoredHsmm`:
  - Menetapkan lantai probabilitas transisi sehat menuju dan bertahan di state `N (132)` (`min_stay_n_logp`, `min_chord_to_n_logp`, `min_n_to_chord_logp`) untuk mengompensasi nolnya durasi `N` pada prior GuitarSet.
  - Saat `gate_open == false`, menerapkan *soft emission clamping* (menaikkan log-probabilitas state `N` dan meredam emisi seluruh 132 kelas akor secara halus) serta memblokir akor dengan kepercayaan di bawah `min_chord_confidence`.

### 2.4 Tiga Preset UI & Kontrol Pengguna (`web/`)
- Preset cepat dwibahasa ID/EN pada [`web/src/lib/noiseGatePresets.ts`](../../web/src/lib/noiseGatePresets.ts) & [`LiveMicView.tsx`](../../web/src/components/LiveMicView.tsx):
  - **Studio / Tenang (`quiet`)**: `open_db = -50 dBFS`, `min_harmonicity = 1.05`, `max_spectral_flatness = 0.68`, `min_chord_confidence = 0.30`.
  - **Normal (`normal`, *default*)**: `open_db = -44 dBFS`, `min_harmonicity = 1.25`, `max_spectral_flatness = 0.62`, `min_chord_confidence = 0.42`.
  - **Ruangan Bising (`noisy`)**: `open_db = -36 dBFS`, `min_harmonicity = 1.45`, `max_spectral_flatness = 0.54`, `min_chord_confidence = 0.55`.
- Dilengkapi tombol **Kalibrasi Noise (2 dtk)**, *slider* ambang gate (`-64..-20 dBFS`), *toggle* Log-HPS, *toggle* A/B gate utama, serta *badge* status real-time di sebelah VU Meter (`Sinyal Gitar / Gate Open` vs `Noise Diblokir / Gated`).

---

## 3. Ringkasan Verifikasi Empiris (`docs/paper/06_web_benchmark/phase06c_noise_gate_eval.json`)
- **Unit Test Rust (`noise_gate.rs`)**: `21/21` lulus (`>= 95%` penolakan hum `50 Hz`, pink noise `-32 dBFS`, dan ketukan impulsif; `>= 90%` *chord progression* tetap terbuka + Log-HPS `>= 1,35` pada ekor `-42 dBFS`) + `300/300` *Golden Vectors* native tanpa regresi.
- **Playwright E2E Chromium (`web/dist/`, WAV 14s gabungan hum `-35 dBFS`, pink noise `-32 dBFS`, 2 ketukan, dan progresi `C -> G -> Am -> F` `-18 dBFS`)**:
  - **False-positive Noise**: turun dari **`16,83%` (Gate OFF)** menjadi **`0,00%` (Gate ON)** (`100%` frame noise terblokir, `100%` frame aktif akor terbuka, seluruh `C, G, Am, F` tetap terdeteksi tepat).
  - **Overhead DSP & Browser**: `dsp_ms p50 = 0,60 ms` (`Δ = +0,00 ms`), `RTF p50 = 0,344 -> 0,355` (`Δ = +0,011`).
