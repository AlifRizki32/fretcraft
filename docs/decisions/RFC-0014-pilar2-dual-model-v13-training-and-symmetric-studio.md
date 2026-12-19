# RFC-0014: Pilar 2 Dual-Model `v1.3` Cleanroom Training (`v1.3-AcousticPro` + Offline Symmetric `v1.3-StudioSym`) & Promotion Gates `G1–G7`

- **Status**: **Sesi 1 `07A` Selesai (`4.5571 jam` dinding `T4x2`, 7/7 fold tersimpan di HF Private; `G2/G5 PASS`, `G1/G3/G4 FAIL`)** · **Patch Kalibrasi Loss Pra-`07B` (`logit_adjust_tau = 0.0`, `sus_strict_weight = 0.15`) Aktif** · **Sesi 2 `07B` & Sesi 3 `07C`: Siap Diluncurkan**.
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
| **`G6`** | Ekspor ONNX (`07C`): MatMul-INT8 `< 2.0 MB`, `Top-1 >= 98.9%`, `ΔMajMin <= 0.10 pp`, `CPU RTF p50 < 1.0x`, WASM-compatible, `300/300` *Golden Vectors*, `13/13` `LOCKS.json` | `v1.2` INT8 = `1.38 MB` | `phase07c_pilar2_onnx_parity_report.json` |
| **`G7`** | Protokol perangkat nyata pengguna (`>= 20` genjrengan/kelas + log JSON **Salin Log Diagnostik** asli & lagu File Studio nyata) | — (validasi lapangan pasca-`07C`) | Checklist manual pasca-`07C` |
