# RFC-0010: Two-Stage "Verify-Before-Display" Beginner Precision Engine, Acoustic CQT-Chroma Cross-Verifier, & Latched Learning UX

- **Status**: Disetujui & Terverifikasi (Tahap 06H — `2026-12-14`)
- **Terhubung ke**: `RFC-0001`, `RFC-0002`, `RFC-0005`, `RFC-0006`, `RFC-0007`, `RFC-0008`, `RFC-0009`
- **Prinsip Penguncian**: *Zero-Retrain* (`0` jam GPU dipakai; bobot ONNX pada [`shared/model_cdn_pins.json`](../../shared/model_cdn_pins.json) tidak diubah; seluruh `13/13` SHA-256 [`shared/LOCKS.json`](../../shared/LOCKS.json) Stage-2 utuh; `300/300` *Golden Vectors* native & Node-WASM identik `< 1e-4`; `LiveDecoder::step` serta `File Studio` `FactoredHsmm` dan skor offline P1/P2/P3 tidak berubah sama sekali).

---

## 1. Masalah Gitar Nyata Pemula & Sasaran Desain (`3` Tangkapan Layar `C`, `Am`, `Dm`)

Pengujian gitar akustik asli pasca-`RFC-0009` pada pemula yang ingin membaca akor dan nada pembentuknya dengan toleransi kesalahan sangat rendah mengungkap 4 kendala UX & stabilitas:

1. **Banjir Flip-Flop Slash pada `AKOR TERAKHIR`**: Satu genjrengan tunggal kerap mengisi ke-4 ubin dengan flip-flop inversi akibat resonansi senar terbuka E6/A5 (`C -> C/E -> C -> C/E`, `Am -> Am/E -> Am`, `Dm/A -> Dm -> Dm/A -> Dm`).
2. **Kebocoran Transisi Jari / Decay**: Pergerakan jari singkat sebelum/sesudah akor utama (seperti `D5/A` selama ~140–150 ms sebelum `Am`) masih sesekali lolos ke layar dan riwayat.
3. **Panel Nada Kosong Saat Hening (`N / Hening`)**: Begitu senar berhenti bergetar, `NADA PEMBENTUK AKOR` dan diagram fretboard langsung menghilang, sehingga pemula tidak sempat membaca posisi jari dan interval `R / 3 / 5` akor yang baru saja dimainkan.
4. **Anomali Tampilan `N` & Lebar Dropdown Tuning**: Ketika `Terbaca: N`, UI masih memunculkan `Alternatif: D#` beserta bilah keyakinan `100%` (berasal dari $P(N) = 1,00$), serta dropdown `EADGBE (Standard)` sedikit terpotong.

---

## 2. Arsitektur `TwoStageChordVerifier` ([`two_stage.rs`](../../crates/fretcraft-core/src/two_stage.rs))

Diisolasi khusus pada mode **`Belajar (Presisi 2-Tahap)`** (`detectionMode = 'two_stage'`, default baru Live Mic), sementara mode **`Live Cepat (Streaming)`** (`streaming`) mempertahankan jalur `RFC-0007` / `RFC-0009` tanpa perubahan:

1. **Stage 1 — Deteksi Strum & Akumulator Jendela *Sustain***:
   - Mendeteksi masuknya gerbang harmonik (`!gate_open -> gate_open`) atau lonjakan petikan baru (`onset_rms_jump_db = 5.5 dB` atau `onset_flux_threshold = 0.90` dengan `delta_rms >= 2.2 dB`).
   - Melewati transien awal **`skip_attack_hops = 2`** (`~92,88 ms`) agar bunyi pik dan gesekan awal tidak mencemari bukti akor, lalu mengumpulkan **`window_hops = 7`** (`~325 ms`, atau minimal `min_window_hops = 4` saat staccato cepat/penurunan `early_decay_drop_db = 9.5 dB`).
   - Selama Stage 1 berjalan, state machine mengeluarkan status **`Analyzing`** tanpa mengganti akor terkunci atau menulis ke riwayat (sehingga `D5/A` transisi `<= 150 ms` otomatis dibuang oleh reset `strum_jump` atau jendela pendek).
   - Tiap hop *sustain* dibobot oleh `harmonicity.clamp(0.20, 1.0) * rms_weight` untuk mengakumulasi posterior 133-state (`probs133`), posterior bass (`bass_probs`), `1.0x` `raw_log_cqt`, dan **12-bin Power CQT-Chroma** (`extract_cqt_chroma_12`, dihitung langsung dari [`compute_whitened_cqt_1x`](../../crates/fretcraft-core/src/noise_gate.rs) pada `D2..A#5` `44` semitone dengan atenuasi harmonik ke-3 `+19 st` dan ke-5 `+28 st`, ambang *sidelobe* `0.16 * max_semi`, dan energi `mag^2` ternormalisasi L1 — **0 FFT tambahan**).
2. **Stage 2 — Gerbang Verifikasi Ganda Ketat (*Neural + Akustik CQT-Chroma*)**:
   - **(a) Konsensus Posterior Neural (`vocab_mode`-sadar)**:
     * `Simple` (`37`-state: `Maj`, `Min`, `Power5`, `N`; seluruh *slash* dimatikan) ditetapkan sebagai default Mode Belajar; `Standard` (`73`-state) menerapkan prior *slash* jauh lebih ketat (`slash_chord_tone_prior = -1.25`, `slash_non_chord_prior = -3.20`, `min_slash_margin = 0.18` + `verify_octave_order_slash_bass`) serta penalti Occam & pengecekan *overtone* `maj7`; `Pro` mendukung penuh `133`-state.
     * Syarat wajib lulus: $\bar{P}_{\text{root}}(r^*) \ge 0.72$ (`min_root_prob = 0.72`), margin terhadap Root ke-2 $\ge 0.20$ (`min_root_margin = 0.20`), konsistensi menang per-frame dalam jendela $\ge 0.75$ (`min_frame_consistency = 0.75`), dan $P(N) < 0.35$.
   - **(b) Verifikasi Silang Akustik 12-Bin CQT-Chroma**:
     * Menghitung kesamaan kosinus `chroma_agreement` terhadap templat berbobot (`1.15 / 1.00 / 0.90 / 0.80`) seluruh kandidat valid, `in_chord_energy_ratio` pada interval kualitas pemenang, serta pengecekan polaritas nada ke-3 langsung (`e_maj3` vs `e_min3` untuk Mayor vs Minor; energi `{0, 7}` untuk `Power5`).
     * Kandidat diterima HANYA jika masuk **Top-2** kecocokan akustik (atau terpaut `<= 0.06` dari Top-1), `in_chord_energy_ratio >= 0.62`, dan uji polaritas nada ke-3 lulus; jika gagal, status = **`RejectedUncertain`** (`last_reject_reason` tercatat) tanpa menyentuh dial maupun ubin riwayat.
3. **Anti-Refire Peluruhan & *Result Latching***:
   - Setelah terverifikasi, masuk fase `Locked` (`cooldown_hops = 3`) agar peluruhan senar E6/A5 terbuka tidak memicu verifikasi ulang; siklus baru hanya terbuka oleh onset petikan segar atau peralihan Root konsisten selama `>= 6` hop berturut-turut (`rearm_stable_root_hops = 6`).
   - Selama hening (`gate_open = false`), akor terverifikasi terakhir tetap terkunci di dial (`Terkunci · Akor Terakhir` + indikator `Mic: Hening`), panel `NADA PEMBENTUK AKOR`, dan diagram fretboard `SVG` hingga akor terverifikasi baru masuk atau pengguna menekan **`Reset`** (`live_reset_latch` dilengkapi penjaga timestamp anti-*race* di worker & React).

---

## 3. Peningkatan UX Mode Belajar Pemula ([`LiveMicView.tsx`](../../web/src/components/LiveMicView.tsx), [`liveHistory.ts`](../../web/src/lib/liveHistory.ts))

- **Kontrol Utama Menonjol (`Belajar` vs `Live Cepat` & `Dasar / Standar / Pro`)**: Kedua pemilih tampil jelas pada kartu utama pengaturan gitar (`detection-mode-selector` default `two_stage`, `vocab-mode-selector` default `simple`) tanpa memindah atau merusak fungsi mode streaming.
- **Deduplikasi Cerdas & Ubin Riwayat Interaktif**: `pushDeduplicatedHistory` memblokir duplikasi beruntun dan menyinkronkan `{ symbol, harte, state, bass, voicing, verifiedConfidence, chromaAgreement }` pada ke-4 tombol ubin (`recent-chord-tile-0..3`) sehingga pemula dapat mengklik ulang akor mana pun untuk meninjau nada dan jari-nya.
- **Perbaikan Tampilan `N` & Dropdown `Tuning Gitar`**: [`formatConfidenceAndAltDisplay`](../../web/src/lib/liveHistory.ts) menyembunyikan `Alternatif:` dan meredupkan bilah ke `0%` (`Menunggu petikan...`) setiap kali status `N / Idle`, dan kolom pertama `.controls-grid-3` di [`analog-studio.css`](../../web/src/styles/analog-studio.css) diperlebar (`minmax(185px, 1.6fr)`) agar `EADGBE (Standard)` tampil utuh tanpa terpotong.

---

## 4. Verifikasi Empiris Penuh (`docs/paper/06_web_benchmark/phase06h_two_stage_precision_eval.json`)

Seluruh angka di bawah dikutip **100% verbatim** dari eksekusi final [`phase06h_two_stage_precision_eval.json`](../paper/06_web_benchmark/phase06h_two_stage_precision_eval.json) (`generated_at = 2026-12-14T15:59:14.204Z`, Playwright Chromium penuh **`13/13 PASS`** dalam `6.4m`, `0` error konsol/halaman):

- **Sinyal Uji Akustik Pemula (`13,8 dtk` @ `48 kHz`, Karplus-Strong Realistik)**:
  `Silence (1.1s) -> C + open E2 (1.9s) -> Silence (2.0s) -> 140ms D5/A -> Am + open E2 (1.86s) -> Silence (2.0s) -> 140ms D5/A -> Dm + open A2 (1.86s) -> Silence (2.8s)`.
- **Ketepatan Urutan & Penolakan Akor Palsu**:
  - **`detected_recent_tiles = ["C", "Am", "Dm"]`** (urutan 100% tepat bersih).
  - **`slash_leak_count = 0`** (`0` kemunculan `C/E`, `Am/E`, atau `Dm/A`).
  - **`transition_d5_over_a_leak_count = 0`** (`0` kebocoran transisi `D5/A`).
  - **`duplicate_tile_count = 0`**, **`rejected_uncertain_total = 1`**.
  - **`latched_dm_tones_retained_in_silence = true`** (nada `D – F – A` tetap tampil selama segmen hening pasca-`Dm`), **`tile_click_c_tones_verified = true`** (klik ubin `C` mengembalikan `C – E – G`), **`initial_n_alternatif_hidden = true`**, **`tuning_dropdown_unclipped = true`**.
- **Keyakinan Terverifikasi, Kesepakatan Akustik, & Performa Web Edge**:
  - **`verified_confidence_stats`** (`count = 213`): **`p50 = 0.947`**, `p95 = 0.949`, `mean = 0.88`, `min = 0.761`, `max = 0.949`.
  - **`chroma_agreement_stats`** (`count = 213`): **`p50 = 0.882`**, `p95 = 0.898`, `mean = 0.859`, `min = 0.802`, `max = 0.898`.
  - **`dsp_ms`** (`count = 252`): **`p50 = 0.5`** ms, `p95 = 1.2` ms, `mean = 0.596` ms, `min = 0.2` ms, `max = 3.3` ms (`< 1,0 ms`).
  - **`infer_ms`** (`count = 252`): **`p50 = 13.7`** ms, `p95 = 23.2` ms, `mean = 14.769` ms, `min = 9.3` ms, `max = 42.8` ms.
  - **`rtf`** (`count = 252`): **`p50 = 0.308`**×, `p95 = 0.519`×, `mean = 0.331`×, `min = 0.207`×, `max = 0.934`× (`< 1,0×`, real-time aman pada `ort.env.wasm.numThreads = 1`, `proxy = false`, `crossOriginIsolated = false`).
  - `samples_recorded = 256`, `console_errors = 0`, `page_errors = 0`.
