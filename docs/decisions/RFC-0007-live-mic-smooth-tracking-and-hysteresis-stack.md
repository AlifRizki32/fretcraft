# RFC-0007: Live Mic Smooth Chord Tracking Stack (Weighted EMA Buffer, Boundary-Coupled Sticky `LiveDecoder`, Strum-Attack Hold, & UI Hysteresis)

- **Status**: Disetujui & Terverifikasi (Tahap 06D — `2026-12-13`)
- **Terhubung ke**: `RFC-0001`, `RFC-0003`, `RFC-0005`, `RFC-0006`
- **Prinsip Penguncian**: *Zero-Retrain* (bobot ONNX pada [`shared/model_cdn_pins.json`](../../shared/model_cdn_pins.json) tidak diubah; seluruh `13/13` SHA-256 [`shared/LOCKS.json`](../../shared/LOCKS.json) Stage-2 utuh; `LiveDecoder::step`, `FactoredHsmm`, evaluasi *offline* P1/P2/P3, dan `300/300` *Golden Vectors* tidak disentuh).

---

## 1. Masalah Empiris Pasca-Tahap 06C
Meskipun *Anti-Noise Stack* (`RFC-0006`) menghilangkan *false positive* saat diam (`16,83% -> 0,00%`), pengujian langsung dengan gitar asli menunjukkan akor nyasar (*stray chords* / kedipan singkat) masih muncul saat bermain akibat:
1. Sapuan *strum* bertahap `20–40 ms` (senar bass berbunyi lebih awal daripada senar treble sehingga memicu akor parsial sementara);
2. Transien angkat jari (`50–80 ms` senar terbuka/redam) di sela perpindahan akor;
3. Fluktuasi probabilitas tipis di sekitar batas akor sepupu (`C <-> Am7`, `G <-> Em7`) serta perubahan kepala `Bass` yang mendahului `Root/Quality` (`C/G`, `G/A`, `Am/F`).

---

## 2. Arsitektur 4 Lapis Stabilisasi Live (Di Ruang Probabilitas & State, Tanpa Memperbesar Buffer PCM)

Diimplementasikan pada [`crates/fretcraft-core/src/live_smoother.rs`](../../crates/fretcraft-core/src/live_smoother.rs), [`viterbi.rs`](../../crates/fretcraft-core/src/viterbi.rs), dan [`WasmLiveSmoother`](../../crates/fretcraft-wasm/src/lib.rs):

### Lapis 1 — Harmonicity & RMS-Weighted Probability Buffer (EMA)
- Memfilter vektor probabilitas `133`-state terkalibrasi secara eksponensial dengan koefisien adaptif $\alpha_t \in [\alpha_{\min}, \alpha_{\max}]$ yang digerakkan kualitas frame $q_t = 0{,}50\,h_{\text{norm}} + 0{,}30\,\text{rms}_{\text{norm}} + 0{,}20\,(1 - \text{sfm}_{\text{norm}})$.
- Saat *gate* tertutup, $\alpha_t = 0{,}85$ agar ekor akor tidak menyeret silence; saat jendela *strum hold* aktif, $\alpha_t$ ditekan (`0.35x`); saat `boundary_prob` melewati `boundary_reset_threshold`, $\alpha_t$ dinaikkan (*adaptive forgetting*) supaya transisi akor baru tidak terlambat.

### Lapis 2 — Boundary-Coupled Sticky `LiveDecoder` (`viterbi.rs`)
- Memperluas [`LiveGatingOptions`](../../crates/fretcraft-core/src/viterbi.rs) pada `LiveDecoder::step_live_gated` dengan `stay_bias` dan `boundary_release_threshold`:
  - Ketika `boundary_prob` rendah (di tengah tahanan akor), bonus transisi-diri $\text{stay\_bias} \cdot \text{stickiness}(b)$ menjaga state Viterbi tetap stabil terhadap *ghost harmonics*.
  - Ketika `boundary_prob` melewati `boundary_release_threshold`, `stickiness(b)` meluruh cepat secara proporsional sehingga perpindahan akor nyata tetap responsif.

### Lapis 3 — Strum-Attack Transient Hold (Onset-Aware Masking)
- Mendeteksi *strum onset* langsung dari *normalized positive spectral flux* pada pita aktif CQT (`0..108`) dan/atau lonjakan RMS (`Δrms_db >= threshold` dalam 1 hop) tanpa FFT tambahan.
- Menahan pergantian label layar selama `transient_hold_hops` (`0–2` hop; *default* `1` hop `≈ 46,44 ms`) sementara senar lain menyusul masuk, dengan *cooldown* `3` hop agar pengulangan petikan tidak mengunci layar.

### Lapis 4 — Display Hysteresis (`switch_margin`) & `K`-Frame Confirmation State Machine
- Pergantian label *Committed* `A -> B` wajib lolos: (a) kandidat bertahan `K` hop berturut-turut, (b) `p(B) >= min_confirm_conf`, dan (c) margin histeresis `p(B) - p(A) >= switch_margin` (dikecualikan saat `A == N` agar masuk dari diam tetap cepat; perubahan `Bass` pada akor aktif juga di-*debounce* terhadap `confirm_k`).
- **Tiga Profil Stabilitas UI** (`web/src/lib/liveStabilityPresets.ts` & `LiveMicView.tsx`):
  1. **`Responsif` / `Responsive`**: `K=1`, `stay_bias=0,55`, `transient_hold=0` hop, `switch_margin=0,06`.
  2. **`Seimbang` / `Balanced` (Default)**: `K=2`, `stay_bias=1,35`, `transient_hold=1` hop, `switch_margin=0,12`.
  3. **`Super Stabil` / `Ultra Stable`**: `K=4`, `stay_bias=2,30`, `transient_hold=2` hop, `switch_margin=0,18`.

---

## 3. Verifikasi Empiris (`docs/paper/06_web_benchmark/phase06d_smooth_tracking_eval.json`)
Playwright Chromium E2E terhadap audio gitar sintetis `13s` (`35 ms` sapuan *strum* `C -> G -> Am -> F` + `80 ms` *finger-lift* senar terbuka + lantai ruang `-48 dBFS`, dengan *Anti-Noise Gate Normal* aktif pada keempat uji):
- **Baseline Live Polos (`Smooth Tracking OFF`)**: `total_committed_changes = 9`, **`spurious_changes_per_min = 27,40/min`**, `excess_changes_per_min = 21,92/min`, `spurious_flip_count = 3` (`["C", "G", "A/E", "G", "Am", "Am", "F"]`), `dsp_ms p50 = 0,60 ms`, `RTF p50 = 0,571×`, `latency_e2e_tentative = 248,0 ms`, `latency_e2e_lv2 = 300,6 ms`.
- **Profil `Responsif` (`Responsive`, `K=1`)**: `total_committed_changes = 5` (`excess_changes = 0,00/min`, urutan murni `["C", "G", "Am", "F"]`, `stray_chord_segments = 0`, `spurious_flip_count = 0`, `suppressed_flicker_count = 4`, `RTF p50 = 0,622×`, `latency_e2e_lv2 = 314,2 ms`).
- **Profil Default `Seimbang` (`Balanced`, `K=2`)**: **`spurious_changes_per_min = 5,48/min` (`-21,92/min` / `-80,0%` vs baseline)**, `excess_changes_per_min = 5,48/min`, **`spurious_flip_count = 0` (`3 -> 0`)**, **`suppressed_flicker_count = 13`**, `4/4` target `C -> G -> Am -> F` berurutan tepat, `dsp_ms p50 = 0,60 ms` (**`Δ = +0,00 ms`**), `RTF p50 = 0,431×`, `latency_e2e_lv2 = 348,6 ms` (`+48,0 ms`).
- **Profil `Super Stabil` (`Ultra Stable`, `K=4`)**: **`spurious_changes_per_min = 5,48/min` (`-21,92/min` vs baseline)**, `excess_changes_per_min = 5,48/min`, **`spurious_flip_count = 0`**, **`suppressed_flicker_count = 24`**, `4/4` target `C -> G -> Am -> F` berurutan tepat, `dsp_ms p50 = 0,60 ms`, `RTF p50 = 0,372×`, `latency_e2e_lv2 = 352,9 ms` (`+52,3 ms`).
