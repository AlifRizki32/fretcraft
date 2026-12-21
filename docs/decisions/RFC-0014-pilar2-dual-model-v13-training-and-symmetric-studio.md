# RFC-0014: Pilar 2 Dual-Model `v1.3` Cleanroom Training (`v1.3-AcousticPro` + Offline Symmetric `v1.3-StudioSym`) & Promotion Gates `G1–G7`

- **Status**: **Selesai, Terbit & Aktif Default Produksi (`v1.3-dual` via [`RFC-0015`](RFC-0015-ux-simplification-auto-calibration-and-v13-default.md); `07A v2` `5.65h` dengan waiver eksplisit pemilik proyek atas selisih tipis `G2`/`G4`, `07B v2` `6.06h` `5/5 G1–G5 ALL PASS`, `07C` CPU `0.0h GPU` `all_g6_gates_passed=true`, `10/10` berkas `v1.3/*` terverifikasi anonim di `Jamaludinnnnm/fretcraft-onnx`, `v1.2` root utuh, & `17/17` Playwright E2E lulus)** · **`G7` Perangkat Fisik berstatus jujur `pending_manual_hardware_test`**.
- **Terhubung ke**: [`RFC-0003`](RFC-0003-five-zone-kaggle-orchestration-and-corpus-audit.md), [`RFC-0005`](RFC-0005-winning-model-onnx-quantization-and-hf-cdn-pins.md), [`RFC-0013`](RFC-0013-probabilistic-fusion-and-acousticpro-roadmap.md)
- **Prinsip Penguncian & Kompatibilitas Mundur**:
  - **Jalur `v1.2` Beku Total**: Pin produksi `v1.2` pada [`shared/model_cdn_pins.json`](../../shared/model_cdn_pins.json) (`a8a69a343e156ddd2557442330c398e3bf5876c1`), seluruh `13/13` SHA-256 [`shared/LOCKS.json`](../../shared/LOCKS.json), `300/300` *Golden Vectors* Rust/WASM, dan seluruh tabel benchmark paper Tahap `02–06` tidak diubah.
  - **Isolasi Lisensi `MIT` 100% Cleanroom**: Nol distilasi `BTC-ISMIR19`, nol audio/IR pihak ketiga, nol `pedalboard` GPL, dan nol ketergantungan non-komersial.
  - **Publikasi Versi Terpisah**: Ekspor ONNX Tahap `07C` hanya mengunggah ke subdirektori berversi `v1.3/acousticpro/` dan `v1.3/studiosym/` pada `Jamaludinnnnm/fretcraft-onnx` — tidak pernah menimpa berkas akar `v1.2`.

---

## 1. Motivasi & Masalah Struktural yang Diselesaikan Pilar 2

Pasca-Tahap `06K–06O`, peningkatan dekoder *zero-retrain* (fusi PCS `verify_fused` untuk Live Mic dan `studio_decoder.rs` untuk File Studio) telah menutup sebagian besar kesalahan heuristik dekoder, namun dua batas fundamental bobot neural `v1.2` tetap tidak dapat diselesaikan tanpa pelatihan ulang GPU:

1. **Celah Kualitas Panjang & Domain Akustik Nyata (Live Mic — `v1.3-AcousticPro`)**:
   - Pada korpus Stage-2 `02B`, kualitas langka (`aug`, `dim`, `hdim7`, `sus2`, `sus4`, `5`) sangat tidak seimbang dan label `aug` GuitarSet 100% mengandung ekstensi `b7`/`13`, menyebabkan kesalahan sistematis (`aug -> 7` dan bias triad pada gitar akustik berbocoran senar simpatik).
   - Model `v1.2` belum pernah dilatih dengan kontrol triad+bocoran berlabel bersih (*clean base triad*), variasi 4 profil gitar × 5 tuning × 5 EQ mikrofon, maupun *auxiliary chroma head* penstabil representasi nada.
2. **Batas Kausalitas `L_a = 2` & Multi-Stem Lagu Penuh (File Studio — `v1.3-StudioSym`)**:
   - Arsitektur `FretCraftNetTiny` (`W = 32`, `L_a = 2`, `target_pos = 29`) hanya melihat `2` hop masa depan (`92.9 ms`) dan `29` hop masa lalu (`1.35 s`). Pada lagu penuh berkelanjutan dengan ekor akor bertumpuk, vokal bernyanyi, bass elektrik, drum, dan bar cepat `1.0 s`, konteks asimetris ini menyebabkan pencemaran ekor kausal (*causal smear*) pada paruh awal bar baru dan ambiguitas saat vokal menahan nada non-akor.

---

## 2. Otorisasi Resmi Ekstensi `L_a = 15` Khusus Offline File Studio

RFC ini secara eksplisit mengotorisasi perluasan domain *lookahead* pada [`train/data/shard_dataset.py`](../../train/data/shard_dataset.py) (`SUPPORTED_LOOKAHEADS = (1, 2, 3, 15, 16)`) menjadi arsitektur **Dual-Model `v1.3`** dengan pemisahan kontrak latensi yang tegas:

| Varian Model `v1.3` | Target Penggunaan | Jendela `[W, F]` | `lookahead` (`L_a`) | `target_pos` | Konteks Masa Lalu / Depan | Kontrak Latensi | Subfolder CDN HF (`Jamaludinnnnm/fretcraft-onnx`) |
|---|---|---:|---:|---:|---|---|---|
| **`v1.3-AcousticPro`** | **Live Mic** (real-time kausal) | `[32, 144]` | **`2`** *(tetap dalam `{1,2,3}`)* | `29` | `1.35 s` lalu / `92.9 ms` depan | Kausal ketat (`249.58 ms` pada `L_v=2`) | `v1.3/acousticpro/` |
| **`v1.3-StudioSym`** | **File Studio** (analisis lagu offline) | `[32, 144]` | **`15`** *(simetris offline)* | `16` | `743 ms` lalu / `697 ms` depan | Offline (`offline_symmetric: true`, tidak pernah dipakai di Live Mic) | `v1.3/studiosym/` |

- **Kontrak Graf ONNX Identik (`1,169,643` parameter terekspor)**: Kedua varian mempertahankan input `hybrid_asym_vqt` (`[B, 32, 144]`, `sr = 22,050 Hz`, `hop = 1024`, `gamma = 2.0`, `rho = 0.25`) dengan `norm_stats` Stage-2 dan 4 output terekspor identik (`root_logits[13]`, `quality_logits[12]`, `bass_logits[13]`, `boundary_prob[1]`).
- **Invarian Live Mic Terjaga**: Live Mic **hanya** menggunakan model kausal (`L_a ∈ {1, 2, 3}`), sehingga batas latensi real-time dan kontrak `RFC-0005` tetap 100% utuh.
- **Metadata Manifest Ekspor**: [`train/export/export_onnx.py`](../../train/export/export_onnx.py) menulis `target_frame_index`, `offline_symmetric`, `offline_lookahead_ms`, dan `model_variant` secara eksplisit di `model-manifest.json` untuk kedua varian.

---

## 3. Mesin Data Cleanroom `MIT` (`train/data/pilar2_cleanroom_engine.py`)

Seluruh data sintetis tambahan dihasilkan *on-the-fly* di `/tmp/pilar2_shards/` pada sesi Kaggle (tanpa menyimpan audio/biner di repositori Git) menggunakan ekstraktor Rust bit-identik `fretcraft_core.CqtEngine("hybrid_asym_vqt", rho=0.25, gamma_hz=2.0, hop_size=1024)` dan `fretcraft_core.VoicingSolver`, dengan format biner kanonis `[N, 144]` `<f2` (`features_fp16.bin`), `[N, 5]` `<i2` (`labels_i16.bin`: `[root, qual, bass, state_133, boundary]`), `[N, 12]` `<f2` (`aux_chroma_fp16.bin`), dan `manifest.json` atomik + idempoten:

1. **Part A — `build_pilar2_part_a_acousticpro` (`6.0` jam pada `scale=1.0`, `seed=20260701`)**:
   - Seimbang di seluruh 11 kualitas (`>= 0.45` jam/kualitas: `maj, min, 5, 7, maj7, min7, sus2, sus4, dim, hdim7, aug`), `0.60` jam kelas `N` (5 tipe: *room tone*, dengung 50/60 Hz, ketukan bodi, *muted strum*, ketukan perkusi), dan `0.45` jam kontrol triad + bocoran senar simpatik (`U(-18, -8) dB`, `p=0.35`, **diberi label ketat sebagai triad dasar bersih**).
   - 4 profil gitar (*steel*, *nylon* LPF `3.2 kHz`, *electric clean*, pemula dengan *fret buzz* `p=0.15`), 5 tuning (`eadgbe` + 4 tuning alternatif), Capo `0..7`, ~25% inversi nyata (`G/B, D/F#, C/E`), *micro-detune* `±35 cent`, 5 kurva EQ mikrofon + *high-shelf* `±4 dB`, dan 256 RIR FDN/Schroeder prosedural (`RT60 ~ U(0.2, 0.8) s`).
2. **Part B — `build_pilar2_part_b_studiosym` (`6.0` jam pada `scale=1.0`, `seed=20260702`)**:
   - Lagu 8–16 bar berkelanjutan pada 4 arketipe: balada `6/8` dengan *open drone*, pop/rock `4/4` (`105–135 BPM` termasuk bar cepat `1.0 s` dan *bass walk* `G -> G/B`), jazz-pop (`maj7/m7/7`, akor pinjaman `iv/bVII/v`, dominan sekunder), dan modulasi kunci tengah lagu (`±1..3` semitone).
   - 5 stem prosedural cleanroom: gitar + vokal bernyanyi *in-key* (glottal 7-harmonik + vibrato `5.3 Hz` + filter 3-forman dengan 45% suspensi non-akor pada `U(-6, +3) dB`) + bass elektrik + drum (`4/4` & `6/8`) + *reverb pad*, dengan target `aux_chroma12` murni kroma akor gitar (**0 kebocoran vokal/bocoran**).
3. **Held-Out Eval Terpisah — `build_pilar2_heldout_eval` (`~13` menit pada `scale=1.0`, `seed=20260799`)**:
   - Benih dan himpunan *voicing* sepenuhnya disjoin dari data latih, terbagi menjadi `g4_acousticpro` (11 kualitas + `N` + 4 kontrol triad-bocoran `-15/-12/-9/-6 dB`) dan `g4_multistem_songs` (4 lagu multi-stem uji).

---

## 4. Fungsi Loss Pilar 2 & Pelindung Stabilitas Pelatihan

Diimplementasikan di [`train/distill/pilar2_loss.py`](../../train/distill/pilar2_loss.py), [`train/models/fretcraft_net.py`](../../train/models/fretcraft_net.py), [`train/data/shard_dataset.py`](../../train/data/shard_dataset.py), dan [`train/trainer.py`](../../train/trainer.py):

1. **Auxiliary Chroma Head Khusus Pelatihan**: `FretCraftNetTiny(..., use_aux_chroma=True)` menambahkan `aux_chroma_head = nn.Linear(128, 12)`. Selama augmentasi pitch-shift GPU (`augment_and_normalize_batch_gpu`), `aux_chroma12` diputar siklis `+shifts mod 12` sinkron dengan `root` & `bass`. Saat ekspor ONNX (`load_checkpoint_for_export`), kunci `aux_chroma_head.*` dibuang bersih sebelum `load_state_dict(..., strict=True)`.
2. **`Pilar2AcousticProLoss` (FP32 Ketat di Luar Autocast FP16)**:
   - **PCS Equivalence CE**: `-logsumexp` atas rotasi setara `Aug` (`{r, r+4, r+8}`) dan `Sus2(r) <-> Sus4((r+7)%12)` pada `combine_factored_log_probs_133` dalam FP32.
   - **Menon Logit Adjustment (`logit_adjust_tau`)**: Sesi `07A` dijalankan dengan `tau = 1.0`, tetapi karena `Part A` (`6.0 h`) sudah menyeimbangkan 11 kualitas (`dim` `50×`, `aug` `13×`), menumpuk `tau = 1.0` menimbulkan *double-balancing* (`-1.11..-1.93 nat` pada `maj` di `07A`, dan `-1.75..-2.28 nat` di `07B`), memicu `val_loss` naik dini (`fold_01` berhenti di `best_ep=1`, `T_quality = 1.74–1.97`) dan `maj -> 5` naik `1.11% -> 4.63%`. Mulai `07B` (dan bila `07A` v2 dijalankan ulang), default diubah menjadi **`logit_adjust_tau = 0.0`** (posterior Bayes alami atas korpus yang sudah seimbang).
   - **Tie-Breaker Simetri `Sus2/Sus4` (`sus_strict_weight = 0.15`)**: Pada `07A`, PCS murni membuat `sus2` strict runtuh ke `0.0%` (semua lari ke `sus4`, F1 `sus4` GuitarSet `0.203 -> 0.080`). Mulai `07B`, `sus2`/`sus4` memakai campuran `0.85 * PCS + 0.15 * (CE_root + CE_qual)` agar simetri terpecahkan lewat isyarat bas/*voicing*, sedangkan `Aug` (`3`-lipat simetris) tetap `100%` PCS murni.
   - **Masking `aug` GuitarSet Hanya di RAM**: setelah memverifikasi `LOCKED_LABELS_PERFORMED_SHA256`, `mask_guitarset_aug_quality=True` mengatur `qual_t = -100` pada frame `aug` GuitarSet di memori tanpa menyentuh `labels_i16.bin` (supervisi `root`/`bass`/`boundary` tetap aktif).
   - **Pembobotan Multi-Korpus & NaN Guard**: bobot sampel `1.0` (GuitarSet nyata), `0.5` (sintetis `02B`), `0.65` (cleanroom Pilar 2), `0.7 CE_bass + 0.35 BCE_bnd + 0.25 BCE_chroma`, plus penjaga eksplisit `torch.isfinite(loss)` dengan pencatat `non_finite_steps`.

---

## 5. Rencana Eksekusi Cloud 3-Tahap (`train/kaggle/dispatch_pilar2.py`)

Seluruh tahap berjalan melalui [`train/kaggle/gpu_trainer/runner_entry.py`](../../train/kaggle/gpu_trainer/runner_entry.py) yang mewajibkan `HF_TOKEN` berizin `write` sebelum menyentuh GPU atau membangun shard, dengan auto-resume per-fold di HF Private (`Jamaludinnnnm/fretcraft-checkpoints`), *safe-stop* `675 menit`, `num_workers = 0` pada DataLoader, dan `keep_local_weights = False` (output `/kaggle/working/` strictly JSON/CSV `< 5 MB`):

| Tahap (`kaggle_stage_mode.txt`) | Akselerator Kaggle | Korpus Latih Tambahan | Prefix HF Private | Output Ringan `/kaggle/working/` |
|---|---|---|---|---|
| **`07A_PILAR2_ACOUSTICPRO_6FOLD`** | GPU `T4×2` | Part A (`6.0 h`) | `phase07_pilar2_v13/acousticpro/{run_id}/` | `phase07a_acousticpro_{summary,per_track_comp,g4_eval}.json` + `epoch_metrics.csv` |
| **`07B_PILAR2_STUDIOSYM_6FOLD`** | GPU `T4×2` | Part A (`6.0 h`) + Part B (`6.0 h`) | `phase07_pilar2_v13/studiosym/{run_id}/` | `phase07b_studiosym_{summary,per_track_comp,multistem_eval}.json` + `epoch_metrics.csv` |
| **`07C_EXPORT_PILAR2_ONNX_AND_GATES`** | **CPU (`0.0` jam GPU)** | — (hanya P2/P3 test parity) | Tarik `p2_lpo_fold_00` → Unggah `v1.3/{acousticpro,studiosym}` di `Jamaludinnnnm/fretcraft-onnx` | `phase07c_pilar2_onnx_parity_report.json` |

---

## 6. Gerbang Promosi Wajib `G1–G7` (Baseline Verbatim `04B-3` Track B `v1.2`)

Model `v1.3` **dilarang** menggantikan default CDN `v1.2` sebelum seluruh gerbang berikut lulus dengan bukti verbatim dari sesi Kaggle & perangkat nyata:

| Gerbang | Kriteria Wajib | Referensi Baseline `04B-3` (`v1.2`) | Sumber Verifikasi Otomatis |
|---|---|---|---|
| **`G1`** | P1 6-fold `comp` HSMM: `MajMin >= 78.98%` & `Sevenths >= 72.86%` | `MajMin = 79.98%`, `Sevenths = 73.86%` | `phase07{a,b}_*_summary.json` |
| **`G2`** | P2 `comp` HSMM: `MajMin >= 76.75%` | `MajMin = 77.75%` | `phase07{a,b}_*_summary.json` |
| **`G3`** | P3 Zero-Shot 6-fold mean HSMM: `MajMin >= 63.22%` | `MajMin = 61.60%` | `phase07{a,b}_*_summary.json` |
| **`G4`** | Held-out `g4_acousticpro`: `>= 90%` per keluarga kualitas (11 kualitas), salah `<= 2%`, kemurnian triad pada bocoran `<= -9 dB` `>= 98%` (dan evaluasi 4 lagu multi-stem untuk `07B`) | — (evaluasi baru Pilar 2) | `phase07a_acousticpro_g4_eval.json` / `phase07b_studiosym_multistem_eval.json` |
| **`G5`** | Uji Wilcoxon berpasangan + Holm-Bonferroni (`comp` per-trek) vs `04B-3` `v1.2`: **0 degradasi signifikan** (`delta < 0` & `p_holm < 0.05`) pada `root/majmin/mirex/triads/sevenths` | [`phase04b3_trackb_vqt_summary.json`](../paper/03_eval_reports/phase04b3_trackb_vqt_summary.json) | `wilcoxon_vs_04b3` + `*_per_track_comp.json` |
| **`G6`** | Ekspor ONNX (`07C`): MatMul-INT8 `< 2.0 MB`, `Top-1 >= 98.9%`, degradasi kuantisasi `max(0, PT - INT8) <= 0.10 pp` **dan** `|ΔMajMin| < 1.00 pp` (`RFC-0005`), `CPU RTF p50 < 1.0x`, WASM-compatible, `< 25 MiB`, `300/300` *Golden Vectors*, `13/13` `LOCKS.json` *(Addendum pasca-`07C` run-1 `8dd0ed5`: `v1.3-studiosym` lolos 6/6 dengan `max_deg=0.0504 pp`, sedangkan `v1.3-acousticpro` mencetak `0.0000 pp` degradasi — justru naik `+0.2427 pp` P2 HSMM / `+0.0575 pp` P2 Lv2 / `+0.1410 pp` P3 HSMM dengan `Top-1=99.16%`, `cosine=0.99990` — namun sempat diblokir cek unsigned `abs() <= 0.10 pp`)* | `v1.2` INT8 = `1.38 MB` | `phase07c_pilar2_onnx_parity_report.json` |
| **`G7`** | Protokol perangkat nyata pengguna (`>= 20` genjrengan/kelas + log JSON **Salin Log Diagnostik** asli & lagu File Studio nyata) | — (validasi lapangan pasca-`07C`) | [`phase07_g7_real_device_results.json`](../paper/06_web_benchmark/phase07_g7_real_device_results.json) (`status: "pending_manual_hardware_test"`, nol data rekaan) |

> **Addendum Tata Kelola (`2026-12-21` — Waiver Pemilik Proyek Jalur C Opsi 2, [`RFC-0015`](RFC-0015-ux-simplification-auto-calibration-and-v13-default.md)):**
> Pemilik proyek secara eksplisit menyetujui promosi default produksi `shared/model_cdn_pins.json` (`v13_dual_models.default_active = true`: **`v1.3-AcousticPro` `L_a=2`** untuk Live Mic + **`v1.3-StudioSym` `L_a=15`** untuk File Studio) dengan waiver transparan atas batas `07A v2` berikut:
> 1. `G2` P2 `comp` `MajMin = 76.11%` (selisih `-0.64 pp` terhadap ambang `76.75%`; `G1/G3/G5` LULUS, dan pada Skenario 6 `07A v2` mencetak `0.0%` false positive noise bahkan saat Noise Gate OFF).
> 2. `G4` & Skenario 16: `Dmaj7 (x5767x) @ rt60=0.22 -> D` (`23/24 = 95.83%` held-out exact, `rt60=0.55 = 12/12`) dan `D (xx0232) + B3 @ -12/-9/-6 dB` (`-12 dB -> N`, `-9/-6 dB -> Bm7`), sedangkan seluruh `12/12` kontrol `B`/`Gm`/`F` + `D@-15 dB` lulus `100%` dengan `0` slash leak.
> 3. Status pengujian perangkat fisik **`G7`** tetap dicatat jujur sebagai **`pending_manual_hardware_test`** pada [`phase07_g7_real_device_results.json`](../paper/06_web_benchmark/phase07_g7_real_device_results.json) sampai pengguna menguji langsung di gitar akustik & ponsel nyata. Akar `v1.2` (`a8a69a34...`) tetap dipertahankan 100% utuh di HF CDN.

---

## 7. Post-Run Forensic Diagnosis & v1.3 Retrain Addendum

Pasca-eksekusi Sesi 1 `07A v1` (commit `724fe3d`, `4.5571 jam` T4×2) dan Sesi 2 `07B v1` (commit `5253f3d`, `6.3959 jam` T4×2), audit forensik langsung atas laporan evaluasi ([`phase07a_acousticpro_summary.json`](../paper/03_eval_reports/phase07a_acousticpro_summary.json), [`phase07a_acousticpro_g4_eval.json`](../paper/03_eval_reports/phase07a_acousticpro_g4_eval.json), [`phase07b_studiosym_summary.json`](../paper/03_eval_reports/phase07b_studiosym_summary.json), [`phase07b_studiosym_multistem_eval.json`](../paper/03_eval_reports/phase07b_studiosym_multistem_eval.json), [`phase02a_corpus_audit.json`](../paper/logs/phase02a_corpus_audit.json)) serta kode latih/ekspor/web mengidentifikasi akar masalah konkret berikut beserta perbaikan lokal terverifikasi untuk siklus pelatihan ulang **`v2`**.

### 7.1 Ringkasan Akar Masalah Forensik (`07A v1` & `07B v1`)

1. **`07A v1` `G1`/`G3` FAIL & `maj -> 5` Bleed (`1.11% -> 4.63%`, residual `2.97%` di `07B v1`)**:
   - `07A v1` berjalan sebelum patch `logit_adjust_tau = 0.0` (`tau = 1.0` menumpuk *double-balancing* di atas `Part A` yang sudah seimbang -> P1 `MajMin = 77.58%`, `Sevenths = 72.02%`, P1→P3 `60.89%`, `fold_01` berhenti dengan `best_ep = 1`).
   - Residual `maj -> 5` (`2.97%` di `07B v1`) dipicu oleh rasio paparan `5:maj` pada `Part A` (`0.67` vs `0.24` di GuitarSet), batas bawah velocity `beginner_imperfect` (`U(0.38, 1.15)`), dan *voicing* triad 2 *pitch-class*.
2. **Kolaps F1 `sus4` (`0.203 -> 0.080` di `07A`, `0.203 -> 0.061` di `07B`) & `sus2` Strict `0.0%`**:
   - Pada `sus_strict_weight = 0.15`, suku `0.85 * PCS` masih `5.67×` lebih dominan (uji gradien empiris: `grad_r[F] = -0.0171` masih menguatkan prediksi salah `F:sus2` pada target `C:sus4`). Karena GuitarSet memiliki `45.0%` `sus2` murni (`239.90 s`) vs hanya `22.6%` `sus4` murni (`217.08 s`), `sus4 -> sus2` melonjak `5.1×` (`0.86% -> 4.37%`, `102 > 83 TP`), diperburuk oleh `25%` inversi slash `sus2`/`sus4` (`Csus2/G == Gsus4`) di `Part A`.
3. **Kegagalan `G4` `07A v1` (`7` `65.60%`, `wrong_rate = 6.27%`, `bleed = 92.45%`, `N = 83.16%`)**:
   - **Arpeggio onset causality**: `eval_g4_q_7` (`arpeggio`, `step = 0.326 s`) memetik 1 senar per langkah sehingga interval `{0, 4, 10}` baru lengkap di rata-rata `0.890 s` (`30.6%` *blind zone* -> plafon teoretis `~69.4%` untuk `L_a = 2`), sekaligus menimpa `hdim7` (`89.55%`) dan `maj7` (`90.57%`).
   - **Fisika bleed tak-terdamping**: `bleed_midi` ditambahkan pasca-loop strum tanpa redaman maupun kalibrasi RMS, sementara `beginner_imperfect` (`0.38..1.15`) menurunkan senar akor sehingga `-9 dB` nominal menjadi efektif `-0.6 dB` (menghasilkan hasil non-monotonik `-12 dB: 89.99%`, `-9 dB: 88.39%` vs `-6 dB: 98.98%`).
   - **`N` cleanroom FP `16.84%`**: `mains_hum` melalui HPF `300 Hz` mikrofon `phone` menyisakan puncak tonal `302.3 Hz`, `Part A` latih tidak memiliki klip `"mixed"` `N`, dan `priors_p2` GuitarSet memiliki `0.0 s` frame `N` (`log_init[132] ≈ -7.15`).
4. **GuitarSet `aug` `0.0%` (`n = 348`, `pred = 0`)**:
   - `phase02a_corpus_audit.json` membuktikan **100.0%** (`32.27 s`) `aug` GuitarSet adalah ekstensi `aug(b7)` (`71.6%`), `aug(b7,11)` (`16.9%`), dan `aug(13)` (`11.4%`) — **0.0%** triad `aug` murni. Dengan `mask_guitarset_aug_quality = True`, `07A v1` mencetak **`98.11%`** pada `eval_g4_q_aug` bersih. Keputusan: **pertahankan `mask_guitarset_aug_quality = True`** dan jangan pernah memodifikasi `train/eval/audit_gate.py` yang terkunci.
5. **Bug Gerbang `G3` & `G4: null` pada `07B` + Jebakan Auto-Resume HF `v1`**:
   - `dispatch_pilar2.py` lama membandingkan P1 mean -> P3 (`62.84%`) terhadap ambang P2 LPO `v1.2` (`63.22%`) bukan P1 mean `v1.2` (`61.60%`), padahal `07B v1` lulus keduanya (`P1: 62.84% >= 61.60%`, `P2: 65.01% >= 63.22%`). `evaluate_heldout_multistem_songs` juga belum mengeluarkan objek `gates` (`G4: null` meski macro HSMM `MajMin = 99.66%`, `Exact = 98.00%`, `Spurious = 1.22/min`).
   - Karena 7/7 fold `v1` sudah berstatus `run_completed == True` di `phase07_pilar2_v13/{acousticpro,studiosym}/`, retrain tanpa revisi prefix akan dilewati diam-diam oleh `train/trainer.py`.

### 7.2 Perbaikan Lokal Terimplementasi (`M1–M4`) & Isolasi Prefix `_v2`

- **M1 — Loss & Mesin Cleanroom** ([`train/distill/pilar2_loss.py`](../../train/distill/pilar2_loss.py), [`train/trainer.py`](../../train/trainer.py), [`train/data/pilar2_cleanroom_engine.py`](../../train/data/pilar2_cleanroom_engine.py)):
  - Mengubah default `sus_strict_weight = 1.0` (`logit_adjust_tau = 0.0`, `aug` tetap 100% PCS 3-lipat, diagnostik `loss_pcs` dipertahankan, sanitasi `quality_priors` NaN/nol). Uji gradien Challenger membuktikan `grad_r[C] = -0.9944, grad_r[F] = +0.8277` pada `C:sus4` dan invariansi `0.00` pada `aug`.
  - Menaikkan `ENGINE_REVISION = "1.3.1"` (invalidasi otomatis cache shard `v1`), menambah *fingerstyle chord pinch* pada beat `0` arpeggio (`0..20 ms`), menaikkan lantai velocity `beginner_imperfect` (`0.65..1.12`), mengalibrasi amplitudo bleed berbasis RMS pasca-redaman (teruji eksak `-9.00 dB` & `-6.00 dB`), mewajibkan 3-PC triad / interval 7th lengkap / *root* di bas pada `sus2`/`sus4` (teruji 6.720 *voicing probes* dengan `0` cacat), melarang slash acak pada `("5", "sus2", "sus4", "aug")`, memperluas bleed latih ke `U(-18, -6) dB`, menambahkan `TRAIN_N_TYPES = (*N_TYPES, "mixed")` (`108` klip `N`), menyeimbangkan `Part A` (`maj/min` `80+38`, `"5"` `48`), serta mengaktifkan `vary_bar_patterns` (`("strum", "ballad", "arpeggio")`) pada 16 klip `g4_acousticpro`. Ukuran berkas terjaga `43,134 B <= 49,152 B` (`48 KiB`).
- **M2 — Dispatcher, Gerbang `G1–G6`, Isolasi `_v2`, & Proteksi `07C`** ([`train/kaggle/dispatch_pilar2.py`](../../train/kaggle/dispatch_pilar2.py), [`train/export/export_onnx.py`](../../train/export/export_onnx.py)):
  - Mengaktifkan isolasi revisi `DEFAULT_PILAR2_RUN_REV = "v2"` (`phase07_pilar2_v13/{acousticpro,studiosym}_v2/{run_id}/`) dengan validasi slug ketat di `build_pilar2_configs`, `_resolve_p2_checkpoint_for_eval`, dan `07C` (menjaga seluruh 14 checkpoint `v1` di `Jamaludinnnnm/fretcraft-checkpoints` utuh sebagai *zero-risk fallback*, serta mendukung override `FRETCRAFT_07C_{ACOUSTICPRO,STUDIOSYM}_PREFIX`).
  - Memperbaiki `G3` *apples-to-apples* (`evaluate_g3_p3_zeroshot`: P1 mean `>= 0.6160` & P2 LPO `>= 0.6322`), menambahkan `gates` resmi pada `evaluate_heldout_multistem_songs` (`macro_majmin >= 0.90`, `macro_exact >= 0.85`, `min_song_majmin >= 0.85`, `spurious_per_min <= 10.0`), dan menambahkan diagnostik Mode A raw `N` pada `g4_acousticpro`.
  - Memperketat Stage `07C` dengan `validate_v13_hf_target` + `forbid_root_overwrite=True` (hanya mengizinkan `v1.3/acousticpro` dan `v1.3/studiosym` pada `Jamaludinnnnm/fretcraft-onnx`), batas `< 25 MiB` (`MAX_CLOUDFLARE_ARTIFACT_BYTES`), mode `dry_run`, serta gerbang unggah atomik `all_g6_gates_passed`.
- **M3–M4 — Web App Dual-Model `v1.3` & Uji Regresi** ([`shared/model_cdn_pins.json`](../../shared/model_cdn_pins.json), [`web/src/lib/cdnPins.ts`](../../web/src/lib/cdnPins.ts), [`web/src/workers/fretcraft.worker.ts`](../../web/src/workers/fretcraft.worker.ts)):
  - Menambahkan blok aditif `v13_dual_models` (`status: "pending_07c_export"`, tanpa SHA palsu; `v1.2` default tidak berubah), isolasi dual-slot worker (`slots.live` `L_a=2`, `slots.studio` `L_a=15`), pelindung keras `OFFLINE_MODEL_FORBIDDEN_IN_LIVE` (termasuk terhadap `manifest.model_variant === "v1.3-studiosym"`), pinning ketat `V13_HF_REPO_ID`, kompatibilitas manifest `v1.2`, pelacakan peminjaman *in-flight* `borrowSession`/`borrowHsmm` + *deferred disposal* + `initModelQueue` serial + `stopLiveBeforeLiveSlotSwap` (teruji esbuild harness dengan `0` UAF/double-free/leak), dan propagasi `studioCommitSha` pada ekspor File Studio.

### 7.3 Bukti Verifikasi Lokal (Gate 1 & Gate 2 — `HEAD = 5253f3d`)

- **Stage-2 Locks & Golden Vectors**: `scripts/verify_locks.py` **`13/13` SHA-256 `LOCKS_VERIFIED=True`**; Rust native `cargo test -p fretcraft-core` (`86+1` PASS) & Node-WASM `verify_wasm_parity.mjs` **`300/300` bit-exact** (`batch_max_abs_diff = 4.23e-6`, `decoder_exact_match = 30/30`).
- **Python & Pre-Cloud Gate**: `pytest` **`138/138` PASS**; `scripts/pre_cloud_finishing_gate.py` **`ALL_PASSED` (`6/6`)** termasuk E2E clean-`PYTHONPATH` `07A`, `07B`, dan CPU-only `07C`; `build_code_bundle.py --dry-run` **`1888.9 KB < 2048 KB`** (`SECURITY_CHECK=PASS`).
- **Web App & Cloudflare Edge**: `tsc --noEmit` **`0` galat**; `vitest run` **`15/15` file (`65/65` tes) PASS**; `vite build` + `scripts/audit_web_dist.py` **`PASS`** (`total = 15.47 MiB`, `max_file = 14.16 MiB < 25 MiB`, `COOP_COEP=OFF`, `numThreads=1`, `proxy=false`); `test_phase06a_web_dist.py` **`2/2` PASS**.
- **Gate 2 Review & Challenger**: Reviewer Shard 1 (`PASS`, `0` temuan), Reviewer Shard 2 (`PASS` pasca-hardening), Empirical Challenger (`PASS`, `0` kegagalan pada 4 *probe*).

### 7.4 Checklist Eksekusi Manual Retrain `v2`, Stage `07C`, & Rollout Web

1. **Git & Code Bundle**: Tinjau diff lokal -> commit & push ke `origin/main` -> jalankan `build_code_bundle.py --mode 07A_PILAR2_ACOUSTICPRO_6FOLD` ke dataset `johndoee32/fretcraft-code-bundle` (**DILARANG `kaggle kernels push`** pada `johndoee32/fretcraft-gpu-trainer`).
2. **Retrain `07A v2` (`~4.56 jam` T4×2, Kaggle Web UI)**: Verifikasi `HF_TOKEN` secret aktif, `Accelerator: GPU T4 x2`, `Internet: ON`, refresh dataset bundel, jalankan -> verifikasi `G1–G5 = ALL PASS` pada `phase07_pilar2_v13/acousticpro_v2/`.
3. **Retrain `07B v2` (`~6.40 jam` T4×2, kumulatif `10.96 jam <= 19.0 jam`, buffer `~8.04 jam`)**: Ganti `kaggle_stage_mode.txt` ke `07B_PILAR2_STUDIOSYM_6FOLD` -> push bundel -> jalankan di Kaggle Web UI -> verifikasi `G1–G5 = ALL PASS` & pemulihan F1 `sus4` pada `phase07_pilar2_v13/studiosym_v2/` (fallback `07B v1` tetap tersedia utuh).
4. **Stage `07C` CPU-Only (`0.0 jam` GPU, `Accelerator: None`)**: Ganti mode ke `07C_EXPORT_PILAR2_ONNX_AND_GATES` -> push bundel -> jalankan di Kaggle Web UI -> pastikan `all_g6_gates_passed == true`, `v12_root_preserved == true`, serta unggahan tepat di `Jamaludinnnnm/fretcraft-onnx/v1.3/{acousticpro,studiosym}/`.
5. **Web Rollout & `G7`**: Salin 40-char `hf_commit_sha` asli **per varian** dan SHA-256 dari laporan `07C` ke [`shared/model_cdn_pins.json`](../../shared/model_cdn_pins.json), ubah `status` -> `"published"`, jalankan `typecheck` + `test` + `build` + `audit_web_dist.py`, selesaikan uji lapangan `G7` (Live Mic `L_a=2` + File Studio `L_a=15`), lalu deploy ke Cloudflare Pages.
