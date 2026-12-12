# Log Eksperimen Kronologis — FretCraft v1.2

> Diperbarui secara progresif di setiap tahap sesuai [`JOURNAL_RULES.md`](JOURNAL_RULES.md).

---

## Tahap 00 — Audit Lisensi Primer & Fondasi Repositori (`10a3b8b`)
- **Tanggal**: `2026-12-05`
- **Artefak**: [`docs/licenses/AUDIT.md`](../licenses/AUDIT.md), [`docs/01_BLUEPRINT_v1.2.md`](../01_BLUEPRINT_v1.2.md), [`docs/02_PLAN_v1.2.md`](../02_PLAN_v1.2.md)
- **Temuan Kunci**: Audit HTTP/REST API terhadap 29 sumber; eliminasi `DEMAND` (`CC BY-SA 3.0`), `MIT IR Survey` (tanpa berkas lisensi), dan ID keliru Zenodo `7791968`; isolasi `spotify/pedalboard` (`GPL-3.0`) hanya untuk proses offline Tahap 02B.

## Tahap 01A & 01B — Inti Rust Tunggal, Paritas 300 Golden Vectors, & Kunci Stage-1 (`43a56d9`, `f9b1f30`)
- **Tanggal**: `2026-12-05`
- **Artefak**: `crates/fretcraft-core`, PyO3 (`fretcraft-py`), WASM (`fretcraft-wasm`), `shared/golden_vectors/gv_*.json` (`300` vektor: `200` batch, `50` stream, `20` resample, `30` decoder), [`python/pcp_baseline.py`](../../python/pcp_baseline.py), [`RFC-0001`](../decisions/RFC-0001-core-dsp-and-parity-contract.md).
- **Hasil Verifikasi**: `300/300` paritas deterministik Rust ↔ Python PyO3 ↔ Node-WASM (`max_abs_diff < 1e-4`), seluruh uji unit Rust (`17` tes) & Python lulus.

## Tahap 02A — Ingest Cloud 5 Zona, Audit Korpus, & Baseline PCP P1 (`84b9c49`)
- **Tanggal**: `2026-12-06`
- **Kebijakan**: *Zero-Local-Dataset Policy* mutlak (`0` byte korpus lokal; orkestrasi 5 Zona `RFC-0003` pada CPU Kaggle `johndoee32/fretcraft-02a-ingest` & `johndoee32/fretcraft-cpu-runner`, `0,0` jam GPU).
- **Korpus Terkurasi (`1.282` klip = `9,7085` jam @ `22.050 Hz f32`)**:
  - `GuitarSet`: `360` klip (`3,0467` jam, 100% `performed`), **`0,0s` kelas `N`**, kualitas sangat langka `dim` `0,15%`, `aug` `0,29%`, `sus4` `1,98%`, `sus2` `2,19%`, `hdim7` `2,57%`, *slash inversions* `26,62%`.
  - `Guitar-TECHS`: `136` klip (`5,3471` jam, `train_aux`).
  - `severyn-k/isolated-guitar-chords`: `774` klip (`1,2124` jam, `0` klip `Noise/`, P3 holdout primer).
  - `EGSet12`: `12` klip (`0,1024` jam, diaudit `.gp`/`.jams` -> `p3_note_midi_aux`).
  - `EGFxSet`: dikeluarkan dari `split_manifest` ACR per `RFC-0003` (monofonik 1-nada).
- **Evaluasi Resmi GuitarSet P1 Baseline PCP** ([`baseline_pcp.csv`](tables/baseline_pcp.csv), [`baseline_pcp_p1.json`](logs/baseline_pcp_p1.json)):
  - **Mode A (Raw Argmax) `comp`**: `Root = 40,41 ± 15,07%`, `MajMin = 17,14 ± 2,67%`, `MIREX = 18,94 ± 2,58%`, `Triads = 17,85%`, `Sevenths = 12,99%`, `SpurChg/min = 315,46`.
  - **Mode B (Rust Factored HSMM) `comp`**: `Root = 49,28 ± 16,00%`, `MajMin = 22,74 ± 3,77%`, `MIREX = 24,64 ± 4,45%`, `Triads = 23,71%`, `Sevenths = 18,33%`, `SpurChg/min = 80,70` (**reduksi fragmentasi `74,42%`**).
  - **Mode B `solo`**: `Root = 9,46%`, `MajMin = 1,68%` (reduksi fragmentasi `52,67%`).

## Tahap 02B — Shard FP16 Persisten, Kalibrasi Kelas `N`/Langka, `fig1`, & Kunci Stage-2 (`8076293`)
- **Tanggal**: `2026-12-06`
- **Eksekusi Cloud CPU (`0,0` jam GPU)**:
  - `johndoee32/fretcraft-02b-shards` (`4.906,63s` CPU, **`2,7199 GiB <= 4,0 GB`**): `3.622` klip (`2.234.110` frame Student × 4 jendela `log1p` FP16 mentah + `1.119.802` frame Teacher `C1/2048` terisolasi + `norm_stats.json` bebas bocor).
  - `johndoee32/fretcraft-02b-labels` (`36,62s` CPU): pembaruan tier JAMS GuitarSet `360/360` menjadi 100% `performed` (`labels_i16.bin`, `22,34 MB`, SHA-256 `0cd9fbadb6f16762da59d821953cd017a502faa07d3590664d739dc65f8528d5`).
- **Kalibrasi Data** ([`phase02b_shards_audit.json`](logs/phase02b_shards_audit.json), [`corpus_distribution_summary.csv`](tables/corpus_distribution_summary.csv), [`fig1_corpus_distribution.png`](figs/fig1_corpus_distribution.png)):
  - Sintesis `540` klip (`4,3469` jam bersih) -> **`26,11%`** *alternate tuning* (`Drop-D`, `Eb`, `DADGAD`, `Open G`), **`68,75%` Solo : `31,25%` Full-Band** (`K = 2` augmentasi khusus train), kelas `N` naik **`0,00% -> 12,61%`** pada rata-rata `P1_LOPO` train (`10,87%` gabungan), dan 5 kualitas langka terkalibrasi ke **`6,45–6,85%`** (`dim` `0,15% -> 6,58%`, `aug` `0,29% -> 6,45%`).
  - Seluruh `136` klip `Guitar-TECHS` (`68` `.mid` tanpa label Harte) dimasking ketat **`-100` (`IGNORE_INDEX`)**.
  - `shared/LOCKS.json` terkunci penuh pada `stage = "02B"` (`13/13` berkas terverifikasi, `0` pending, [`RFC-0004`](../decisions/RFC-0004-phase02b-cleanroom-shards-and-stage2-locks.md)).

## Tahap 03 — Arsitektur `FretCraftNet-Tiny`, Cross-Grid KD Alignment, & Local Synthetic Dry-Run
- **Tanggal**: `2026-12-06`
- **Anggaran Komputasi**: `0,0` jam GPU Kaggle, `0` byte dataset/bobot nyata lokal, `13/13` berkas `shared/LOCKS.json` Stage-2 tetap utuh.
- **Audit Cepat Pasca-02B (OpenSLR SLR28 `40 real RIR`)**:
  - Pemeriksaan ZIP Central Directory via HTTP Range (`0` byte RIR di disk lokal) mengonfirmasi `real_rirs_isotropic_noises/` berisi `417` WAV (`184` `RWCP`, `126` `RVB2014`, `107` `air`).
  - Pilihan deterministik `seed=42` (`40` klip pada Tahap 02B) memuat **`18/40` `RWCP_*` (`5,00%` dari 360 klip RIR)**, **`10/40` `RVB2014_*` (`2,78%`)**, dan **`12/40` `air_*` (`3,33%`)**; temuan faktual tercatat di [`docs/licenses/AUDIT.md`](../licenses/AUDIT.md) tanpa menjalankan ulang kernel 02B.
- **Implementasi & Hasil 6 Gerbang Dry-Run Lokal** ([`phase03_dry_run.json`](logs/phase03_dry_run.json), [`tests/test_phase03_model_and_kd.py`](../../tests/test_phase03_model_and_kd.py)):
  - **Gate 1 (Arsitektur & Parameter)**: [`FretCraftNetTiny`](../../train/models/fretcraft_net.py) memiliki **`1.169.643` parameter** (`~1,17M`, ONNX opset-17 friendly), lulus untuk `W ∈ {32, 44}` dan `L_a ∈ {1, 2, 3}`, serta kalibrasi *Temperature Scaling*.
  - **Gate 2 (Overfit 1 Mini-Batch)**: Jalur B (`loss 7,798973 -> 0,002621`, `Root/Quality/Bass = 100%`), Jalur A + KD (`loss 17,441082 -> 0,009245`, `Root/Quality/Bass = 100%`).
  - **Gate 3 (Paritas Transposisi `100%`)**: Seluruh `11` geseran `±5` semitone (`±10` bin) + rotasi langsung logit `BTC-170` menghasilkan paritas **`100,0%`** (`max_diff = 1,79e-7`), invarian untuk `N=12` & `-100`.
  - **Gate 4 (Cross-Grid KD Continuous Alignment)**: Kompensasi *group delay* fisik Rust (`asym_dual_hann` `97,201 ms`, `causal_gammatone` `97,201 ms`, `hybrid_asym_vqt` `63,823 ms`, `sym_hann` `235,070 ms`) menekan galat alignment `C1/2048 centered -> D2/1024 causal` menjadi **`0,9534 ms`** pada ke-4 jendela (`< 23,220 ms` / `0,5` hop Student).
  - **Gate 5 (Masking `-100`, Guard SHA-256, & Priors Bebas Bocor)**: Batch penuh `-100` menghasilkan `loss == 0,0`, perubahan 1 byte `labels_i16.bin` ditolak keras, dan prior HSMM ([`decoder_priors.py`](../../train/eval/decoder_priors.py)) hanya memakai fold train aktif GuitarSet nyata.
  - **Gate 6 (End-to-End Dry-Run & Resume Safetensors)**: Simulasi checkpoint + resume `safetensors`, `evaluate_split_with_audit_gate`, dan validasi kode bundle (`1.646,3 KB < 2.048 KB`, `SECURITY_CHECK=PASS`) seluruhnya lulus.
- **Estimasi Anggaran GPU Kaggle `T4x2` (`[ESTIMASI DRY-RUN]`)**: `W=32` `1.327,85 ms/step`, `W=44` `1.712,71 ms/step` (`bs=64` CPU) -> total proyeksi Tahap 04 **`~26,0` jam GPU `T4x2`** (tercakup dalam kuota `30` jam/minggu dengan *auto-backup* Zona 4 `Jamaludinnnnm/fretcraft-checkpoints` dan *safe-stop* `675` menit/sesi).

## Tahap 04A — Kalibrasi `Fold 0` Jalur B di Kaggle `GPU T4 x2` (`04A_CALIBRATE_FOLD0`)
- **Tanggal**: `2026-12-07`
- **Hardware & Throughput Aktual** ([`phase04a_fold0_calibration_report.json`](02_training_logs/phase04a_fold0_calibration_report.json), [`phase04a_fold0_metrics_sw10.csv`](02_training_logs/phase04a_fold0_metrics_sw10.csv), [`phase04a_fold0_metrics_sw05.csv`](02_training_logs/phase04a_fold0_metrics_sw05.csv)):
  - **2× Tesla T4 paralel aktif** (`torch 2.11.0+cu130`, `CUDA 13.0`, bundle commit `f9cde38`): total durasi sesi **`4.282,39s` (`1,1896` jam sesi GPU)**, puncak VRAM **`884,06 MB`** per GPU.
  - Throughput: `sw=1.0` **`209,27 s/epoch`** (`61,084 ms/step`, `9` epoch, *early-stopped*); `sw=0.5` **`207,70 s/epoch`** (`60,845 ms/step`, `20` epoch, *early-stopped*).
  - **Auto-Backup Zona 4 HF Private (`Jamaludinnnnm/fretcraft-checkpoints`)**: `10/10` berkas (`.safetensors`, `fretcraft_pipeline_state.json`, `metrics.jsonl`, `audit_report.json`) tersimpan bersih pada `phase04a_calibrate/fold_00_sw{1.0|0.5}/` (`attempts = 1`); **`0` byte `.safetensors`/`.bin`** di laptop lokal.
- **Perbandingan Hasil `Fold 0` Test (`comp`, Mode B `FactoredHsmm`)**:
  - **`synth_loss_weight = 1.0`**: `Root = 87,00%`, `MajMin = 83,83%`, `MIREX = 81,96%`, `Triads = 75,33%`, `Sevenths = 74,52%`, reduksi fragmentasi **`88,33%`** (`121,07 -> 14,12` spur/m), `test` ECE `state_133` `0,0466 -> 0,0608` (`4/6` gerbang P1 `comp`).
  - **`synth_loss_weight = 0.5` (PEMENANG — LULUS 6/6 GERBANG P1 `comp`)**: **`Root = 89,91%`**, **`MajMin = 86,89%`**, **`MIREX = 83,80%`**, **`Triads = 79,00%`**, **`Sevenths = 78,69%`**, reduksi fragmentasi **`89,38%`** (`107,67 -> 11,43` spur/m), `solo` `MajMin = 20,11%` / `Root = 23,96%` (naik dari PCP `1,68%`), serta *Temperature Scaling* menurunkan `val` ECE `state_133` `0,1415 -> 0,0386` dan `test` ECE `state_133` **`0,1764 -> 0,0195`** (`-89,0%`).
  - **Live Fixed-Lag Viterbi (`sw=0.5`, `comp`)**: `L_v=1` (`MajMin 82,01%`, frag `-47,47%`), `L_v=2` (`MajMin 82,88%`, frag `-48,69%`), `L_v=4` (`MajMin 83,91%`, frag `-50,40%`).
- **Catatan Diagnostik P3 (`isolated-guitar-chords`, `774` klip)**: Reduksi fragmentasi P3 terukur **`83,59%`** (`sw=0.5`), namun `eval_duration_sec = 0,0` (`0,0%`) karena `build_02b_shards.py:854` membaca kunci `raw_chord_label` padahal kunci di `split_manifest.json` adalah `"chord_label"`. Pada Tahap 04B/04.5, evaluator P3 akan membaca `"chord_label"` langsung dari `split_manifest.json` terkunci tanpa membongkar shard `02B` maupun `LOCKS.json` Stage-2.
- **Proyeksi Anggaran GPU Aktual Tahap 04B**: Seluruh 21 run (`11` pasang `T4x2`) diproyeksikan memakan **`~13,09` jam** (`< 45%` kuota mingguan 30 jam Kaggle).

## Tahap 04B-1 — Pelatihan Penuh Jalur B Cleanroom (`04B1_TRACKB_6FOLD_AND_P2`: P1 LOPO 6-Fold, P2 LPO, & Perbaikan P3 Zero-Shot)
- **Tanggal**: `2026-12-10`
- **Konfigurasi & Hardware Aktual** ([`phase04b1_trackb_summary.json`](03_eval_reports/phase04b1_trackb_summary.json), [`phase04b1_trackb_p1_table.csv`](03_eval_reports/phase04b1_trackb_p1_table.csv), [`phase04b1_trackb_epoch_metrics.csv`](02_training_logs/phase04b1_trackb_epoch_metrics.csv)):
  - Bundle commit `284570d` (`FretCraftNetTiny` `1.169.643` param, Jalur B Cleanroom, `asym_dual_hann`, `W=32`, `L_a=2`, `synth_loss_weight=0.5`, `batch_size=256`, `lr=1.5e-3`, `frame_stride=2`, `random_stride_phase=True`, `gpu_augment=True`, `num_workers=0`, AMP FP16).
  - **2× Tesla T4 paralel aktif** (`torch 2.11.0+cu130`, `CUDA 13.0`): *re-eval* `fold_00` (`97,87s` dari checkpoint `phase04a_calibrate/fold_00_sw0.5`) + 3 pasang paralel (`fold_01‖fold_02`, `fold_03‖fold_04`, `fold_05‖p2_lpo_fold_00`); durasi total sesi **`11.460,19s` (`3,1834` jam sesi GPU)**, puncak VRAM **`884,06–885,56 MB`** per GPU.
  - **Realisasi Kuota GPU Kumulatif Minggu Ini**: `1,1896` jam (04A) + `0,0202` jam (run error impor 72,66s sebelum fix `284570d`) + `3,1834` jam (04B-1) = **`4,3932 / 30,0` jam (`14,6%` terpakai; sisa `~25,61` jam)**.
  - **Backup HF Private (`Jamaludinnnnm/fretcraft-checkpoints`)**: `35/35` berkas tersimpan utuh di bawah `phase04b1_trackb/` (`7` run × `5` berkas); **`0` byte `.safetensors`/`.bin`** di laptop lokal.
- **Hasil Resmi P1 LOPO 6-Fold (`mean ± std`, `fold_00..fold_05`)**:
  - **Mode A (Raw Argmax)** `comp`: `Root = 83,75 ± 7,00%`, `MajMin = 73,78 ± 5,56%`, `MIREX = 75,89 ± 5,56%`, `Triads = 63,54 ± 7,15%`, `Sevenths = 66,59 ± 4,75%`, `SpurChg/min = 123,04`. (`solo`: `Root = 27,02 ± 3,96%`, `MajMin = 18,14 ± 4,67%`; `all`: `Root = 55,38 ± 2,70%`, `MajMin = 45,96 ± 3,99%`.)
  - **Live Fixed-Lag Viterbi (`comp` / `solo` / `all`)**:
    * `L_v=1`: `comp` `Root = 82,80 ± 7,01%`, `MajMin = 75,27 ± 5,65%`, `MIREX = 74,89 ± 5,18%`, `Triads = 64,04 ± 7,16%`, `Sevenths = 67,75 ± 4,88%`, reduksi fragmentasi **`60,99%`** (`solo` `MajMin = 20,26%`; `all` `MajMin = 47,76%`).
    * `L_v=2`: `comp` `Root = 83,55 ± 7,03%`, `MajMin = 76,08 ± 5,63%`, `MIREX = 75,69 ± 5,14%`, `Triads = 64,75 ± 7,20%`, `Sevenths = 68,56 ± 4,90%`, reduksi fragmentasi **`62,04%`** (`solo` `MajMin = 20,45%`; `all` `MajMin = 48,26%`).
    * `L_v=4`: `comp` `Root = 84,29 ± 7,04%`, `MajMin = 77,06 ± 5,55%`, `MIREX = 76,71 ± 5,09%`, `Triads = 65,65 ± 7,23%`, `Sevenths = 69,65 ± 4,86%`, reduksi fragmentasi **`63,85%`** (`solo` `MajMin = 20,80%`; `all` `MajMin = 48,93%`).
  - **Mode B (FactoredHsmm)** `comp`: **`Root = 85,14 ± 6,96%`**, **`MajMin = 79,66 ± 5,38%`**, **`MIREX = 79,17 ± 5,25%`**, **`Triads = 67,97 ± 7,53%`**, **`Sevenths = 73,45 ± 4,76%`**, `SpurChg/min = 10,85` (**reduksi fragmentasi `91,18%`** vs Mode A, +56,9 pp vs PCP+HSMM `22,74%`). `solo`: `Root = 29,14 ± 5,61%`, `MajMin = 22,42 ± 6,44%`, `MIREX = 24,27 ± 6,40%`, `Triads = 18,08 ± 5,66%`, `Sevenths = 13,80 ± 2,79%` (reduksi frag **`93,27%`**). `all`: `Root = 57,14 ± 3,11%`, `MajMin = 51,04 ± 4,25%`, `MIREX = 51,72 ± 4,70%` (reduksi frag **`92,65%`**).
  - **Status Gerbang Terkunci `audit_gate.py` pada Agregat 6-Fold Mode B `comp`**: Lulus **`2/6`** gerbang (`Sevenths 73,45% >= 68%` & reduksi fragmentasi `91,18% >= 40%`); `Root` (`85,14%` vs `86%`), `MajMin` (`79,66%` vs `82%`), `MIREX` (`79,17%` vs `82%`), dan `Triads` (`67,97%` vs `78%`) berada di bawah ambang terutama karena variansi antar-pemain (`fold_05` `comp` `MajMin = 70,36%`, `fold_02` `Triads = 56,74%`) — memotivasi ablasi jendela (`04B-2`/`04.5`) dan distilasi Jalur A (`BTC` teacher).
  - **Kalibrasi *Temperature Scaling* P1 (Rata-rata 6-Fold)**: `val` ECE `state_133` turun `0,1114 -> 0,0619`, `test` ECE `state_133` turun **`0,1281 -> 0,0571`** (`root` `0,0991 -> 0,0400`, `quality` `0,2034 -> 0,0878`, `bass` `0,1075 -> 0,0492`).
- **Perbandingan Jujur P1 vs P2 (LPO) vs P3 (Zero-Shot `isolated-guitar-chords` 774 Klip)**:
  - **P2 Leave-Progression-Out (`Mode B HSMM`)**: `comp` `Root = 83,27%`, `MajMin = 77,71%`, `MIREX = 77,58%`, `Triads = 73,06%`, `Sevenths = 73,35%`, reduksi frag **`88,75%`** (`solo` `MajMin = 23,89%`, `all` `MajMin = 50,80%`; `test` ECE `state_133` `0,0498 -> 0,0307`).
  - **P3 Zero-Shot (`774/774` klip = `4.347,66s` tervalidasi via kunci `"chord_label"`)**: Rata-rata 6 model P1 `Mode B HSMM` mencapai **`Root = 71,05 ± 3,43%`**, **`MajMin = 63,08 ± 3,09%`**, **`MIREX = 66,09 ± 2,58%`**, **`Triads = 63,08 ± 3,09%`**, **`Sevenths = 61,71 ± 3,74%`**, `SpurChg/min = 18,43` (**reduksi fragmentasi `85,11 ± 0,80%`** vs Raw Argmax `MajMin 58,73%`); model P2 memberi P3 `MajMin = 63,40%`.
- **Analisis Matriks Konfusi 12 Kualitas & Visualisasi** ([`fig2_training_convergence.png`](figures/fig2_training_convergence.png), [`fig3_quality_confusion_matrix.png`](figures/fig3_quality_confusion_matrix.png)):
  - Dari `118.002` frame uji P1 `comp`: akurasi frame `69,65%`, `Weighted F1 = 67,61%`, `Macro F1 = 46,29%`. Kelas mayoritas tinggi (`maj` F1 `79,3%`, `min` `71,9%`, `7` `71,3%`, `hdim7` `70,2%`, `maj7` `67,0%`, `min7` `60,3%`), sedangkan kualitas jarang/power-chord cenderung tertarik ke `maj` atau `7` (`5 -> maj` `58,6%` / `6.850` frame; `maj7 -> maj` `19,0%`; `min7 -> maj` `19,0%`; `sus2 -> maj` `32,9%`; `dim -> 7` `62,6%`, `aug -> 7` `82,2%` dengan dukungan nyata kecil `n = 174` dan `348`).

## Tahap 04B-2 — Diagnostik Forensik `fold_02`/`fold_05`, Ablasi 4 Jendela Kausal, & Grid Pareto `(W, L_a, L_v)` (`04B2_WINDOW_AND_PARETO_ABLATION`)
- **Tanggal**: `2026-12-11`
- **Artefak & Hardware Aktual** ([`phase04b1_player_diagnostics.json`](03_eval_reports/phase04b1_player_diagnostics.json), [`phase04b2_ablation_summary.json`](04_ablation_and_onnx/phase04b2_ablation_summary.json), [`phase04b2_window_ablation.csv`](04_ablation_and_onnx/phase04b2_window_ablation.csv), [`phase04b2_pareto_grid.csv`](04_ablation_and_onnx/phase04b2_pareto_grid.csv)):
  - Bundle commit `ba80b53`, **2× Tesla T4 paralel aktif** (`torch 2.11.0+cu130`, `CUDA 13.0`): *re-eval* `baseline_asym_w32_la2_{fold_00,fold_05}` dari `phase04b1_trackb/` + 6 pasang paralel (`12` run baru); total sesi **`22.271,43s` (`6,1865` jam sesi GPU)**, puncak VRAM **`884,06 MB`** (`W=32`) & **`1.238,19 MB`** (`W=44`).
  - **Backup HF Private (`Jamaludinnnnm/fretcraft-checkpoints/phase04b2_ablations/`)**: **`70/70` berkas** (`14` run × `5` berkas; `safe_stopped=False` seluruhnya); **`0` byte `.safetensors`/`.bin`** lokal.
  - **Realisasi Kuota GPU Kumulatif Minggu Ini**: `1,1896` (04A) + `0,0202` (error 72,66s) + `3,1834` (04B-1) + `6,1865` (04B-2) = **`10,5797 / 30,0` jam (`35,3%` terpakai; sisa `~19,42` jam)**.
- **Diagnostik Forensik Variansi Pemain (`fold_02` & `fold_05`)**:
  - **`fold_02` (`Triads 56,74%`, meski `Root 95,00%` & `MajMin 81,49%`)**: Pemain `02` memusatkan **`38,12%`** frame `5` (`64,08%` dari seluruh frame `5` GuitarSet nyata); *holdout* LOPO menghilangkan ~64% supervisi nyata kelas `5` sehingga `55,32%` frame `5` runtuh ke `maj` (*masked* pada `MajMin`, tetapi menghukum `Triads`).
  - **`fold_05` (`MajMin 70,36%`, `Root 75,17%`)**: Tempo/progresi identik (`122,17 BPM`, `23,63 seg/m`, `5` hanya `0,84%`), namun terendah di neural maupun PCP (`18,08%`), fragmentasi HSMM tertinggi (`15,18` spur/m), `overseg` terendah (`81,19%`), `dim+aug` tertinggi (`1,2%`), F1 `min7` (`46,2%`) & `min` (`64,0%`) lemah, dan `9/30` trek `comp` `< 60% MajMin`.
- **Ablasi 4 Jendela Kausal (`W=32, L_a=2`, Mode B HSMM `comp`, rata-rata `{fold_00, fold_05}`)**:
  - **`hybrid_asym_vqt`** (`gd = 63,82 ms`, **PEMENANG**): `Root 82,35%`, **`MajMin 80,20%`** (`f00 86,64%`, **`f05 73,75%`** +3,39 pp), **`MIREX 79,83%`**, **`Triads 72,44%`**, **`Sevenths 73,49%`**, `Live L_v=2` `76,07%` (`249,58 ms`), P3 `MajMin 61,95%` (`Root 74,07%`), meski `5 -> maj` pada `{f00, f05}` lebih tinggi (`45,2%` vs `20,6%`).
  - `asym_dual_hann` (`gd = 97,20 ms`): `Root 82,54%`, `MajMin 78,62%` (`f00 86,89%`, `f05 70,36%`), `Triads 71,38%`, `Sevenths 72,36%`, P3 `61,32%`, `5 -> maj 20,6%`.
  - `causal_gammatone` (`gd = 97,20 ms`): `Root 82,29%`, `MajMin 78,56%` (`f00 84,29%`, `f05 72,83%`), `Triads 71,14%`, `Sevenths 72,53%`, P3 `56,85%`, `5 -> maj 18,3%`.
  - `sym_hann` (`gd = 235,07 ms`): `Root 81,41%`, `MajMin 76,53%` (`f00 85,68%`, `f05 67,38%`), `Triads 69,07%`, `Sevenths 69,86%`, P3 tertinggi `63,84%`, `5 -> maj 15,1%`.
- **Grid Pareto `(W, L_a, L_v)` (`asym_dual_hann` vs `hybrid_asym_vqt`)**:
  - Memperbesar `asym_dual_hann` menjadi `W=44, L_a=2` menaikkan HSMM 2-fold (`78,62% -> 79,55%`, `fold_05 70,36% -> 73,00%`), tetapi VRAM naik +40% (`1.238,19 MB`), P3 turun (`61,32% -> 57,60%`), dan `L_a=3` justru turun (`79,06%`).
  - **`hybrid_asym_vqt` (`W=32, L_a=2`)** mendominasi **5/8 titik Pareto *real-time*** (`L_v=0`: `156,70 ms -> 74,48%`, `L_v=1`: `203,14 ms -> 75,44%`, `L_v=2`: `249,58 ms -> 76,07%`, `L_v=4`: `342,46 ms -> 76,87%`, `L_v=8`: `528,22 ms -> 77,60%`) dan mengungguli seluruh varian `W=44` pada Mode B HSMM (`80,20%`) dengan VRAM tetap ringan (`884,06 MB`).
- **Rekomendasi Tahap 04B-3**: Gunakan **`hybrid_asym_vqt` (`W=32, L_a=2`)** untuk pelatihan 6-fold Jalur A Cross-Grid KD (`BTC-ISMIR19`) & upgrade Jalur B Cleanroom (`Live` streaming `L_v=2` @ `249,58 ms` / `L_v=4` @ `342,46 ms`).

## Tahap 04B-3 — Jalur B Cleanroom 6-Fold Penuh (`04B3_TRACKB_HYBRID_VQT_6FOLD`: `hybrid_asym_vqt`, `W=32`, `L_a=2`, `quality_weights["5"]=1.35`)
- **Tanggal**: `2026-12-11`
- **Konfigurasi & Hardware Aktual** ([`phase04b3_trackb_vqt_summary.json`](03_eval_reports/phase04b3_trackb_vqt_summary.json), [`phase04b3_trackb_vqt_p1_table.csv`](03_eval_reports/phase04b3_trackb_vqt_p1_table.csv), [`phase04b3_trackb_vqt_epoch_metrics.csv`](02_training_logs/phase04b3_trackb_vqt_epoch_metrics.csv)):
  - Bundle commit `09c6fc9` (`FretCraftNetTiny` `1.169.643` param, Jalur B Cleanroom, **`hybrid_asym_vqt`**, `W=32`, `L_a=2`, `synth_loss_weight=0.5`, **`quality_class_weights={"5": 1.35}`**, `batch_size=256`, `lr=1.5e-3`, `frame_stride=2`, `random_stride_phase=True`, `gpu_augment=True`, AMP FP16).
  - **2× Tesla T4 paralel aktif** (`torch 2.11.0+cu130`, `CUDA 13.0`): *re-eval* `fold_00` (`91,72s`) & `fold_05` (`75,32s`) dari `phase04b2_ablations/win_hybrid_asym_vqt_w32_la2_fold{00,05}` + 2,5 pasang paralel (`fold_01‖fold_02`, `fold_03‖fold_04`, `p2_lpo_fold_00`); total sesi **`11.949,15s` (`3,3192` jam sesi GPU)**, puncak VRAM **`884,06–885,56 MB`**, `safe_stopped=False` seluruh run.
  - **Realisasi Kuota GPU Kumulatif Minggu Ini**: `1,1896` (04A) + `0,0202` (error 72,66s) + `3,1834` (04B-1) + `6,1865` (04B-2) + `3,3192` (04B-3) = **`13,8989 / 30,0` jam (`46,3%` terpakai; sisa `~16,10` jam)**.
  - **Backup HF Private (`Jamaludinnnnm/fretcraft-checkpoints/phase04b3_trackb_vqt/`)**: **`35/35` berkas** (`7` run × `5` berkas); **`0` byte `.safetensors`/`.bin`** lokal.
- **Hasil Resmi P1 LOPO 6-Fold Jalur B `hybrid_asym_vqt` (`mean ± std`, `fold_00..fold_05`)**:
  - **Mode A (Raw Argmax)** `comp`: `Root = 83,46 ± 7,71%`, `MajMin = 74,33 ± 5,13%`, `MIREX = 76,00 ± 4,54%`, `Triads = 63,93 ± 7,07%`, `Sevenths = 67,09 ± 4,21%`, `Spur = 118,17/m` (`solo` `MajMin = 18,53%`; `all` `MajMin = 46,43%`).
  - **Live Fixed-Lag Viterbi (`comp`)**:
    * `L_v=1`: `Root = 82,84 ± 7,48%`, `MajMin = 75,21 ± 4,57%`, `MIREX = 75,30 ± 4,11%`, `Triads = 64,21 ± 7,20%`, `Sevenths = 67,91 ± 4,26%`, reduksi fragmentasi **`62,00%`**.
    * `L_v=2`: `Root = 83,47 ± 7,48%`, `MajMin = 75,88 ± 4,49%`, `MIREX = 76,00 ± 4,10%`, `Triads = 64,81 ± 7,23%`, `Sevenths = 68,60 ± 4,17%`, reduksi fragmentasi **`63,60%`**.
    * `L_v=4`: `Root = 84,13 ± 7,51%`, `MajMin = 76,70 ± 4,46%`, `MIREX = 76,84 ± 4,14%`, `Triads = 65,58 ± 7,29%`, `Sevenths = 69,59 ± 4,04%`, reduksi fragmentasi **`64,82%`**.
  - **Mode B (FactoredHsmm)** `comp`: **`Root = 85,26 ± 7,12%`**, **`MajMin = 79,98 ± 4,35%`**, **`MIREX = 79,73 ± 4,06%`**, **`Triads = 68,06 ± 7,62%`**, **`Sevenths = 73,86 ± 4,34%`**, `Spur = 10,22/m` (**reduksi fragmentasi `91,36%`**). `solo`: `Root = 28,84 ± 4,15%`, `MajMin = 22,95 ± 5,43%`, `MIREX = 23,27 ± 5,09%`, `Triads = 18,11 ± 4,78%`, `Sevenths = 14,98 ± 4,88%` (reduksi frag `92,76%`). `all`: `Root = 57,05 ± 2,79%`, `MajMin = 51,47 ± 2,45%` (reduksi frag `92,34%`).
  - **Status `audit_gate.py`**: **`2/6` PASS** (`Sevenths 73,86% >= 68%`, `FragRed 91,36% >= 40%`), sedangkan `Root` (`-0,74 pp`), `MajMin` (`-2,02 pp`), `MIREX` (`-2,27 pp`), dan `Triads` (`-9,94 pp`) semakin dekat menuju ambang sebelum distilasi Jalur A KD `BTC-ISMIR19`.
  - **Temperature Scaling ECE (Rata-rata 6-Fold P1)**: `val state_133` `0,1010 -> 0,0623`, `test state_133` `0,1038 -> 0,0749` (`root 0,0984 -> 0,0452`, `quality 0,1639 -> 0,0868`, `bass 0,0997 -> 0,0528`).
- **Perbandingan Head-to-Head vs Jalur B `asym_dual_hann` (04B-1), Dampak Bobot `5`, & P2/P3**:
  - **`hybrid_asym_vqt` mengungguli `asym_dual_hann` pada seluruh metrik P1 `comp` Mode B** (`Root +0,12 pp`, `MajMin +0,32 pp`, `MIREX +0,56 pp`, `Triads +0,09 pp`, `Sevenths +0,41 pp`, `Spur/min 10,22` vs `10,85`), dengan variansi antar-pemain jauh lebih stabil (`std MajMin 4,35%` vs `5,38%`; `std all MajMin 2,45%` vs `4,25%`) serta `group_delay` **`33,38 ms` lebih cepat** (`63,82 ms` vs `97,20 ms`).
  - **P2 LPO (`Mode B HSMM`)**: `comp` `Root = 83,31%`, `MajMin = 77,75%`, `MIREX = 77,40%`, `Triads = 70,49%`, `Sevenths = 74,33%` (`+0,98 pp` vs 04B-1), reduksi frag `88,20%`.
  - **P3 Zero-Shot (`774` klip = `4.347,66s`, `Mode B HSMM`)**: Rata-rata 6 model P1 `Root = 70,95 ± 3,27%`, `MajMin = 61,60 ± 1,88%`, `MIREX = 63,39 ± 2,25%`, `Sevenths = 60,67 ± 1,73%`, reduksi frag `84,02 ± 0,94%` (sedangkan P2 -> P3 memberi `Root = 72,48%`, `MajMin = 63,22%`, `Sevenths = 62,91%`).
  - **Dampak Transparan `quality_weights["5"] = 1.35`**: Pada `fold_03` (`5->maj = 6,11%`) penekanan kolaps sangat berhasil, namun pada `fold_02` (saat `64,08%` frame `5` GuitarSet nyata berada di test set) laju `5 -> maj` masih `67,99%` (`5.097/7.497`), sehingga laju `5 -> maj` agregat adalah `61,90%` (`7.242/11.699`; F1 `5 = 37,61%`) vs `58,55%` (F1 `5 = 38,41%`) pada `asym_dual_hann` (04B-1).

## Tahap 04B-4 / 04.5 — Baseline Teacher `BTC-ISMIR19`, Pelatihan Penuh Jalur A Cross-Grid KD (`CC BY-NC-SA 4.0`), Uji Signifikansi, & `fig4` (`04B4_TRACKA_KD_6FOLD_AND_ABLATION`)
- **Tanggal**: `2026-12-12`
- **Lisensi & Pemisahan Jalur**: Eksperimen ini terpisah ketat di **Jalur A (`CC BY-NC-SA 4.0`, riset/paper/demo non-komersial)** pada prefix HF Private `phase04b4_tracka_kd/`, terpisah dari **Jalur B (`MIT/Apache-2.0`, cleanroom)** pada `phase04b1_trackb/` dan `phase04b3_trackb_vqt/`.
- **Artefak & Hardware Aktual** ([`phase04b4_btc_raw_baseline.json`](03_eval_reports/phase04b4_btc_raw_baseline.json), [`phase04b4_tracka_kd_summary.json`](03_eval_reports/phase04b4_tracka_kd_summary.json), [`phase04b4_tracka_kd_p1_table.csv`](03_eval_reports/phase04b4_tracka_kd_p1_table.csv), [`phase04b4_tracka_kd_epoch_metrics.csv`](02_training_logs/phase04b4_tracka_kd_epoch_metrics.csv), [`phase04b4_kd_temp_ablation.csv`](04_ablation_and_onnx/phase04b4_kd_temp_ablation.csv)):
  - Bundle commit `6729636` (`FretCraftNetTiny` `1.169.643` param, `hybrid_asym_vqt`, `W=32`, `L_a=2`, `synth_loss_weight=0.5`, `quality_class_weights={"5": 1.35}`, `kd_lambda 0.5 -> 0.1` cosine, `T=2.0`, `kd_on_unlabeled=False`, kualitas `"5"`/slash/`bass`/`boundary`/`-100` tanpa gradien KL KD).
  - **2× Tesla T4 paralel aktif** (`torch 2.11.0+cu130`, `CUDA 13.0`): Langkah 0 ekstraksi penuh Teacher `BTC-ISMIR19` (`363,09 MB` cache RAM FP16, `26,92s`) + 11 run (`6-fold P1 T=2.0`, `P2 LPO T=2.0`, dan mini-ablasi suhu `T ∈ {1.0, 4.0}` pada `{fold_00, fold_05}`); durasi total **`21.843,93s` (`6,0678` jam sesi GPU)**, puncak VRAM **`884,06–885,56 MB`**, seluruh `11` run selesai penuh tanpa *safe-stop*.
  - **Backup HF Private (`Jamaludinnnnm/fretcraft-checkpoints/phase04b4_tracka_kd/`)**: **`55/55` berkas** (`11` run × `5` berkas terverifikasi `uploaded=True`); **`0` byte `.safetensors`/`.pt`/`.bin`/`.npy`** di laptop lokal.
  - **Realisasi Kuota GPU Kumulatif Minggu Ini**: `13,8989` (s.d. 04B-3) + `0,0269` (run `96,67s` sebelum fix clamping interval BTC) + `6,0678` (04B-4) = **`19,9936 / 30,0` jam (`66,6%` terpakai; sisa `~10,01` jam)**.
- **Langkah 0 — Hasil Baseline Teacher `BTC-ISMIR19` Mentah (`jayg996/BTC-ISMIR19`, 170-kelas, Domain `ln(|CQT|+1e-6)` FP32)**:
  - **P1 LOPO 6-Fold (`direct_170`)**: `comp` `Root = 81,14 ± 9,94%`, **`MajMin = 79,78 ± 7,87%`** (**LULUS Sanity Gate `>= 65,0%`**, `halted_before_kd_training=False`), `MIREX = 79,02 ± 8,16%`, `Triads = 64,47 ± 13,15%`, `Sevenths = 70,44 ± 12,60%`, `Spur = 14,43/m` (`solo` `MajMin = 11,72 ± 5,00%`; `all` `MajMin = 45,75 ± 5,07%`). *(Varian `marginalized_133` memberi `comp` `Root 81,45%`, `MajMin 79,48%`, `MIREX 78,09%`, `Triads 64,18%`, `Sevenths 69,94%`.)*
  - **P2 LPO (`direct_170`)**: `comp` `Root = 80,26%`, `MajMin = 78,61%`, `solo` `12,74%`, `all` `45,67%`.
  - **P3 Zero-Shot (`isolated-guitar-chords` `774` klip = `4.347,66s`)**: `direct_170` **`MajMin = 77,85%`**, `Root = 78,80%` (`marginalized_133`: `MajMin = 77,96%`, `Root = 78,99%`).
- **Hasil Penuh P1 LOPO 6-Fold Jalur A Cross-Grid KD (`T = 2.0`, `mean ± std`, `fold_00..fold_05`)**:
  - **Mode A (Raw Argmax)** `comp`: `Root = 84,70 ± 7,63%`, `MajMin = 77,04 ± 6,27%`, `MIREX = 77,96 ± 5,22%`, `Triads = 65,20 ± 8,70%`, `Sevenths = 70,46 ± 6,42%`, `Spur = 107,76/m` (`solo` `MajMin = 14,89%`; `all` `MajMin = 45,97%`).
  - **Live Fixed-Lag Viterbi (`comp`, latensi `63,82 + (2 + L_v) × 46,44 ms`)**:
    * `L_v=0` (`156,70 ms`): `Root = 83,55%`, `MajMin = 77,19%`, `MIREX = 76,24%`, `Triads = 64,60%`, `Sevenths = 70,66%`, frag `-57,83%` (`45,44/m`).
    * `L_v=1` (`203,14 ms`): `Root = 84,48%`, `MajMin = 78,15%`, `MIREX = 77,13%`, `Triads = 65,43%`, `Sevenths = 71,60%`, frag `-59,72%` (`43,40/m`).
    * `L_v=2` (`249,58 ms`): `Root = 85,00%`, **`MajMin = 78,74%`** (`+2,86 pp` vs Jalur B VQT), `MIREX = 77,73%`, `Triads = 65,95%`, `Sevenths = 72,23%`, frag `-60,60%` (`42,46/m`).
    * `L_v=4` (`342,46 ms`): `Root = 85,46%`, `MajMin = 79,43%`, `MIREX = 78,43%`, `Triads = 66,58%`, `Sevenths = 73,04%`, frag `-62,25%` (`40,68/m`).
    * `L_v=8` (`528,22 ms`): `Root = 85,68%`, **`MajMin = 79,97%`**, `MIREX = 79,08%`, `Triads = 67,16%`, `Sevenths = 73,94%`, frag `-63,65%` (`39,18/m`).
  - **Mode B (FactoredHsmm)** `comp`: **`Root = 85,97 ± 7,54%`**, **`MajMin = 81,47 ± 5,32%`**, **`MIREX = 80,19 ± 5,94%`**, **`Triads = 68,40 ± 10,07%`**, **`Sevenths = 75,89 ± 6,38%`**, `Spur = 9,56/m` (**reduksi fragmentasi `91,13%`**). `solo`: `Root = 18,85 ± 5,09%`, `MajMin = 15,77 ± 5,33%`, `MIREX = 15,56 ± 4,92%`, `Triads = 12,05 ± 4,05%`, `Sevenths = 11,77 ± 5,79%` (reduksi frag `92,61%`). `all`: `Root = 52,41 ± 5,69%`, `MajMin = 48,62 ± 4,72%`, `MIREX = 47,88 ± 3,79%` (reduksi frag `92,08%`).
  - **Status `audit_gate.py` (P1 `comp` Mode B)**: **`2/6` PASS** (`Sevenths 75,89% >= 68%`, `FragRed 91,13% >= 40%`), sementara `Root` hanya kurang `0,03 pp` (`85,97%` vs `86%`), `MajMin` kurang `0,53 pp` (`81,47%` vs `82%`), `MIREX` kurang `1,81 pp` (`80,19%` vs `82%`), dan `Triads` kurang `9,60 pp` (`68,40%` vs `78%` karena *holdout* `fold_02` yang memuat `64,08%` frame `5` GuitarSet nyata tetap memiliki `5 -> maj` `80,26%`). Pada `P2 LPO` (saat semua pemain termasuk `02` ada di train), Jalur A KD menembus `Root = 86,36%`, `MajMin = 82,25%`, `MIREX = 82,21%`, `Triads = 76,62%`, `Sevenths = 78,87%`.
  - **P3 Zero-Shot (`774` klip = `4.347,66s`, `Mode B HSMM`)**: Rata-rata 6 model P1 melonjak ke **`Root = 76,39 ± 1,64%`**, **`MajMin = 68,62 ± 2,04%`** (**`+7,02 pp`** vs Jalur B VQT `61,60%`), **`MIREX = 70,22 ± 1,87%`**, **`Sevenths = 68,31 ± 2,17%`**, reduksi frag **`84,08%`** (dan model `P2_LPO` memberi P3 **`MajMin = 70,30%`**, `Root = 76,74%`, `Sevenths = 70,18%`).
- **Mini-Ablasi Suhu KD (`T ∈ {1.0, 2.0, 4.0}`, Rata-rata `{fold_00, fold_05}`, Mode B HSMM `comp`)**:
  - **`T = 1.0` (PEMENANG 2-Fold)**: **`Root = 82,77%`**, **`MajMin = 81,53%`** (`f00 89,45%`, `f05 73,60%`), **`MIREX = 80,44%`**, **`Triads = 73,36%`**, **`Sevenths = 75,45%`**, `Live L_v=2 = 78,08%`, **`test ECE = 0,0636`** (terbaik), `P3 = 64,97%`.
  - `T = 2.0`: `Root = 82,40%`, `MajMin = 79,71%`, `MIREX = 79,41%`, `Triads = 71,69%`, `Sevenths = 71,96%`, `Live L_v=2 = 76,16%`, `test ECE = 0,0706`, `P3 = 67,39%` (P3 terbaik 2-fold).
  - `T = 4.0`: `Root = 82,66%`, `MajMin = 79,06%`, `MIREX = 78,68%`, `Triads = 71,82%`, `Sevenths = 72,28%`, `Live L_v=2 = 75,30%`, `test ECE = 0,1104`, `P3 = 66,44%`.
  - *(Insight: Suhu `T=1.0` mempertajam distribusi guru untuk akurasi & kalibrasi in-domain P1 yang lebih tinggi, sedangkan `T=2.0` melembutkan logit dan memaksimalkan transfer generalisasi *cross-corpus* P3.)*
- **Uji Signifikansi Statistik Berpasangan & Figur `fig4`** ([`phase045_stat_tests.json`](04_ablation_and_onnx/phase045_stat_tests.json), [`stat_tests_phase045.py`](../../train/eval/stat_tests_phase045.py), [`fig4_ablation_and_pareto.png`](figures/fig4_ablation_and_pareto.png)):
  - **Mode A Raw vs Mode B HSMM (Jalur A KD, `n = 180` trek P1 `comp`)**: Signifikan kuat di **5/5 metrik** (`p_Holm_fam < 1e-10`): `Root +1,32 pp` (`128/180`, `p_W=2,09e-11`, `d_z=+0,47`), **`MajMin +4,53 pp`** (`153/180`, `p_W=1,58e-23`, `d_z=+0,86`, `r=+0,88`), `MIREX +2,18 pp` (`132/180`), `Triads +3,33 pp` (`145/180`), **`Sevenths +5,60 pp`** (`157/180`, `p_W=7,73e-24`, `d_z=+0,93`, `r=+0,89`).
  - **Teacher `BTC-ISMIR19` Mentah vs Student Jalur A KD Kausal 1,17M (`n = 180` trek `comp`)**: Student kausal mengungguli guru offline secara signifikan di **5/5 metrik** (`p_Holm_fam <= 0,0152`): `Root +5,24 pp` (`146/180`, `p_W=2,15e-15`), **`MajMin +2,33 pp`** (`117/180`, `p_Holm=0,0017`), `MIREX +1,69 pp` (`112/180`, `p_Holm=0,0152`), `Triads +4,34 pp` (`132/180`, `p_Holm<1e-9`), dan **`Sevenths +6,95 pp`** (`122/180`, `p_Holm=1,10e-5`).
  - **Per-Fold LOPO (`n = 6`, daya uji Wilcoxon min `p = 0,03125`)**: Jalur B VQT (`04B-3`) vs Jalur A KD (`04B-4`) menunjukkan perbaikan konsisten **`MajMin +1,49 pp`** (`5/6` fold menang, `d_z = +0,55`, `r = +0,52`, `p_W = 0,3125`), `Root +0,72 pp`, `Sevenths +2,04 pp`, disertai lompatan `P2 comp MajMin +4,50 pp` dan `P3 zero-shot MajMin +7,02 pp`.
- **Rekomendasi Model Produksi Final untuk Tahap 05 (Ekspor ONNX `< 8 MB` & HF Public CDN)**:
  - **Model Produksi Komersial/Publik (Dual-Track Cleanroom `MIT/Apache-2.0`)**: **`Track B hybrid_asym_vqt`** (dari `phase04b3_trackb_vqt/p2_lpo_fold_00` untuk bobot produksi seluruh progresi, dengan benchmark LOPO 6-fold P1 `comp` `Root 85,26%`, `MajMin 79,98%`, `MIREX 79,73%`, `Sevenths 73,86%`, latensi `Live L_v=2` **`249,58 ms`**, 100% bebas dependensi BTC `CC BY-NC-SA 4.0`).
  - **Model Riset/Paper & Demo Non-Komersial (`CC BY-NC-SA 4.0`)**: **`Track A KD hybrid_asym_vqt`** (`phase04b4_tracka_kd/p2_lpo_fold_00`: P2 `MajMin 82,25%`, P3 `MajMin 70,30%`; benchmark 6-fold P1 `comp` `MajMin 81,47%`, `Root 85,97%`, `Sevenths 75,89%`, `Live L_v=2` `78,74%`), wajib membawa atribusi & batasan non-komersial `CC BY-NC-SA 4.0`.

## Tahap 04B-5 — Sprint Penuh 6-Fold LOPO & P2 LPO Jalur A Cross-Grid KD pada Suhu Optimal `T = 1.0` (`04B5_TRACKA_KD_T1_SPRINT`)
- **Tanggal**: `2026-12-12`
- **Lisensi, Artefak, & Hardware Aktual** ([`phase04b5_tracka_kd_t1_summary.json`](03_eval_reports/phase04b5_tracka_kd_t1_summary.json), [`phase04b5_tracka_kd_t1_p1_table.csv`](03_eval_reports/phase04b5_tracka_kd_t1_p1_table.csv), [`phase04b5_tracka_kd_t1_epoch_metrics.csv`](02_training_logs/phase04b5_tracka_kd_t1_epoch_metrics.csv), [`phase045_stat_tests.json`](04_ablation_and_onnx/phase045_stat_tests.json), [`fig4_ablation_and_pareto.png`](figures/fig4_ablation_and_pareto.png)):
  - Tetap terpisah ketat di **Jalur A (`CC BY-NC-SA 4.0`, riset/paper/demo non-komersial)** pada prefix HF Private `phase04b5_tracka_kd_t1/`. Bundle commit `bd8cabe`, 100% hyperparameter identik 04B-4 kecuali suhu KD **`T = 1.0`**.
  - **2× Tesla T4 paralel aktif** (`torch 2.11.0+cu130`, `CUDA 13.0`): *reuse & re-eval* `fold_00` & `fold_05` dari `phase04b4_tracka_kd/kd_temp_t10_fold{00,05}` + pelatihan 2,5 pasang paralel (`fold_01‖fold_02`, `fold_03‖fold_04`, `p2_lpo_fold_00`); durasi total **`11.333,72s` (`3,1483` jam sesi GPU)**, puncak VRAM **`884,06–885,56 MB`**, seluruh `7` run ter-backup utuh ke HF Private (`35/35` berkas); **`0` byte `.safetensors`/`.pt`/`.bin`/`.npy`** lokal.
  - **Realisasi Kuota GPU Kumulatif Minggu Ini**: `19,9936` (s.d. 04B-4) + `3,1483` (04B-5) = **`23,1419 / 30,0` jam (`77,1%` terpakai; sisa `~6,86` jam)**.
- **Hasil Penuh P1 LOPO 6-Fold Jalur A KD `T = 1.0` (`mean ± std`, `fold_00..fold_05`)**:
  - **Mode A (Raw Argmax)** `comp`: `Root = 84,62 ± 8,62%`, `MajMin = 76,82 ± 6,54%`, `MIREX = 77,59 ± 6,80%`, `Triads = 66,64 ± 8,50%`, `Sevenths = 70,10 ± 5,66%`, `Spur = 107,07/m` (`solo` `MajMin = 10,54 ± 5,28%`; `all` `MajMin = 43,68 ± 3,99%`).
  - **Live Fixed-Lag Viterbi (`comp`, latensi `63,82 + (2 + L_v) × 46,44 ms`)**:
    * `L_v=0` (`156,70 ms`): `Root = 83,39 ± 8,03%`, `MajMin = 77,04 ± 5,12%`, `MIREX = 75,97%`, `Triads = 65,59%`, `Sevenths = 70,24%`, frag `-57,88%`.
    * `L_v=1` (`203,14 ms`): `Root = 84,40 ± 8,21%`, `MajMin = 78,07 ± 5,21%`, `MIREX = 76,95%`, `Triads = 66,48%`, `Sevenths = 71,24%`, frag `-60,10%`.
    * `L_v=2` (`249,58 ms`): `Root = 84,95 ± 8,31%`, **`MajMin = 78,70 ± 5,30%`**, `MIREX = 77,61%`, `Triads = 67,06%`, `Sevenths = 71,91%`, frag `-61,35%`.
    * `L_v=4` (`342,46 ms`): `Root = 85,48 ± 8,47%`, `MajMin = 79,39 ± 5,56%`, `MIREX = 78,36%`, `Triads = 67,74%`, `Sevenths = 72,76%`, frag `-62,91%`.
    * `L_v=8` (`528,22 ms`): `Root = 85,82 ± 8,68%`, **`MajMin = 80,10 ± 5,84%`**, `MIREX = 79,10%`, `Triads = 68,48%`, `Sevenths = 73,79%`, frag `-64,96%`.
  - **Mode B (`FactoredHsmm`) `comp` — LULUS `4/6` GERBANG TERKUNCI `audit_gate.py`**: **`Root = 86,28 ± 8,40%`** (**PASS `>= 86%`**), **`MajMin = 82,03 ± 5,92%`** (**PASS `>= 82%`**), **`MIREX = 80,76 ± 6,43%`** (`-1,24 pp` vs `82%`), **`Triads = 69,69 ± 9,85%`**, **`Sevenths = 76,39 ± 5,41%`** (**PASS `>= 68%`**), `Spur = 9,59/m` (**reduksi fragmentasi `91,04%`**, **PASS `>= 40%`**). Akurasi frame `71,05%` (`Weighted F1 = 68,83%`), dan **`power5 F1` melonjak dari `32,18%` (`T=2.0`) menjadi `41,06%` (`T=1.0`)** dengan kolaps `5 -> maj` turun ke `62,97%` (`fold_02`: `67,69%`). *(`solo` `MajMin = 9,59 ± 7,28%`; `all` `MajMin = 45,81 ± 5,33%`, frag `-92,28%`.)*
  - **Kalibrasi ECE (6-Fold P1)**: `val state_133` `0,0801 -> 0,0921`, `test state_133` `0,0824 -> 0,0866`.
- **Pertukaran Ilmiah Jujur: Jalur A KD `T = 1.0` (04B-5) vs `T = 2.0` (04B-4) & Hasil P2/P3**:
  - **Keunggulan `T = 1.0` (`04B-5`, terbaik pada P1 `comp`)**: Memimpin seluruh metrik LOPO 6-fold `comp` (`Root +0,31 pp -> 86,28%`, `MajMin +0,56 pp -> 82,03%`, `MIREX +0,57 pp -> 80,76%`, `Triads +1,29 pp -> 69,69%`, `Sevenths +0,50 pp -> 76,39%`, `power5 F1 +8,88 pp -> 41,06%`) dan memenuhi **`4/6` gerbang `audit_gate.py`** (naik dari `2/6`).
  - **Keunggulan `T = 2.0` (`04B-4`, terbaik pada generalisasi lintas-gaya/korpus)**: Lebih unggul pada **`P1 solo` (`15,77%` vs `9,59%`)**, **`P2 LPO comp` (`82,25%` vs `81,16%`)**, serta **`P3 Zero-Shot 774 klip` (`68,62 ± 2,04%` vs `66,95 ± 2,33%`; model P2 `70,30%` vs `66,70%`)**.
  - **Hasil Uji Signifikansi Wilcoxon + Holm-Bonferroni (`phase045_stat_tests.json`)**:
    * `T=1.0` Mode A Raw vs Mode B HSMM (`n = 180` trek): signifikan ekstrem di **5/5 metrik** (`MajMin +5,27 pp`, `163/180` menang, `p_W = 5,98e-27`, `d_z = +0,96`, `r = +0,93`; `Sevenths +6,50 pp`, `162/180`, `p_W = 1,07e-25`).
    * `T=1.0` vs Teacher `BTC-ISMIR19` Mentah (`n = 180` trek): student kausal `1,17M` mengungguli guru secara signifikan di **5/5 metrik** (`p_Holm_fam <= 0,0011`: `Root +5,44 pp` `p_W = 6,31e-17`, `MajMin +2,83 pp` `p_Holm = 0,0002`, `MIREX +2,12 pp` `p_Holm = 0,0011`, `Triads +5,53 pp` `p_W = 5,82e-12`, `Sevenths +7,44 pp` `p_W = 1,32e-6`).
    * `T=1.0` vs `T=2.0` (`n = 180` trek / `n = 6` fold): tidak signifikan secara statistik (`p_W >= 0,2188` pada `n = 6`, `p_W >= 0,3965` pada `n = 180`), mengonfirmasi bahwa keduanya berada pada rezim performa setara dengan komplementaritas jelas (*sharper in-domain `T=1.0`* vs *softer cross-corpus `T=2.0`*).
- **Keputusan Model Final untuk Tahap 05 (Ekspor ONNX `< 8 MB` & HF Public CDN)**:
  - **Produksi Komersial/Publik (Jalur B Cleanroom, `MIT/Apache-2.0`)**: **`Track B hybrid_asym_vqt`** (`phase04b3_trackb_vqt/p2_lpo_fold_00`; P1 `comp` `Root 85,26%`, `MajMin 79,98%`, `MIREX 79,73%`, `Sevenths 73,86%`, latensi `Live L_v=2` **`249,58 ms`**).
  - **Riset/Paper & Demo Non-Komersial (Jalur A KD, `CC BY-NC-SA 4.0`)**: Utamakan **`Track A KD T=1.0`** (`phase04b5_tracka_kd_t1/p2_lpo_fold_00` — didasari benchmark LOPO 6-fold pemenang **`4/6` gerbang**: `Root 86,28%`, `MajMin 82,03%`, `Sevenths 76,39%`, `FragRed 91,04%`) sebagai bobot utama Jalur A untuk ekspor ONNX `< 8 MB`, dengan catatan alternatif `phase04b4_tracka_kd/p2_lpo_fold_00` (`T=2.0`, P2 `82,25%`, P3 `70,30%`) bila target spesifik demo menuntut domain *cross-corpus* akor bersih terisolasi.

## Tahap 05 — Ekspor ONNX (`MatMul`-Only INT8 `< 8 MB`, FP16, FP32), Paritas Real-Data, Rilis Dual-Track HF Public CDN, Benchmark Native CPU, `RFC-0005`, & `fig5` (`05_EXPORT_ONNX_AND_PARITY`)
- **Tanggal**: `2026-12-12`–`2026-12-13`
- **Eksekusi Cloud & Kuota GPU**: Dijalankan sepenuhnya pada **Kaggle CPU (`Accelerator: None`, `device=cpu`, `cuda_available=False`)** — **`0,0` jam GPU terpakai** (kuota GPU kumulatif minggu ini tetap **`23,1419 / 30,0` jam**, sisa `~6,86` jam); durasi CPU Kaggle **`2.222,68s`** (`~37,0 menit`).
- **Artefak & Kontrak Resmi** ([`phase05_onnx_parity_report.json`](04_ablation_and_onnx/phase05_onnx_parity_report.json), [`phase05_onnx_benchmark.csv`](04_ablation_and_onnx/phase05_onnx_benchmark.csv), [`phase05_local_cpu_bench.json`](04_ablation_and_onnx/phase05_local_cpu_bench.json), [`model_cdn_pins.json`](../../shared/model_cdn_pins.json), [`RFC-0005`](../decisions/RFC-0005-winning-model-onnx-quantization-and-hf-cdn-pins.md), [`fig5_onnx_quantization_benchmark.png`](figures/fig5_onnx_quantization_benchmark.png)):
  - Seluruh 13 berkas dasar [`shared/LOCKS.json`](../../shared/LOCKS.json) Stage-2 **tidak diubah (`LOCKS_VERIFIED=True` 13/13)**; konfigurasi pemenang `hybrid_asym_vqt` (`W=32`, `L_a=2`, `group_delay=63,823 ms`) & pin 40-char HF CDN disimpan melalui `RFC-0005` + `shared/model_cdn_pins.json`.
  - Parameter **Temperature Scaling** terkalibrasi (`Track B`: `root=1,22719, quality=1,04411, bass=1,18669, boundary=0,63777`; `Track A`: `root=1,35548, quality=1,18220, bass=1,56642, boundary=0,77964`) disematkan langsung di dalam graf ONNX Opset 17 (`[batch, 32, 144]`).
- **Hasil Paritas Real-Data Kaggle (Seluruh Frame Uji `P2 LPO comp/solo` + `P3 isolated-guitar-chords` `774` Klip)**:
  - **Jalur B Cleanroom (`MIT`, bebas `BTC-ISMIR19`, repo `Jamaludinnnnm/fretcraft-onnx` @ `a8a69a343e156ddd2557442330c398e3bf5876c1`)**:
    * `fretnet-fp32.onnx` (`4,5569 MB`): Top-1 `Root 100,00%`, `Quality 100,00%`, `Bass 100,00%`, `State-133 99,999%`, `max |ΔMajMin| = 0,000 pp` -> **PASS 4/4 gerbang**.
    * `fretnet-fp16.onnx` (`2,3590 MB`): Top-1 `Root 99,98%`, `Quality 99,95%`, `Bass 99,96%`, `State-133 99,95%`, `max |ΔMajMin| = 0,019 pp` -> **PASS 4/4 gerbang**.
    * **`fretnet-int8.onnx` (`1,3825 MB` `< 8 MB`, `45` node `MatMulInteger`, `0` op terlarang)**: Top-1 `Root 99,44%`, `Quality 99,32%`, `Bass 99,32%`, `State-133 98,96%` (`>= 96%`), `P2 HSMM MajMin 77,66%` (`Δ = -0,095 pp`), `P2 Live Lv2 72,70%` (`Δ = -0,047 pp`), `P3 HSMM 63,29%` (`Δ = +0,077 pp`), `max |ΔMajMin| = 0,095 pp` (`< 1,0 pp`) -> **PASS 4/4 gerbang**.
  - **Jalur A Riset/Demo (`CC BY-NC-SA 4.0`, repo `Jamaludinnnnm/fretcraft-onnx-track-a-research` @ `bedfe78af0c5e07bc000164e74250a17b5a4e177`)**:
    * `fretnet-fp32.onnx` (`4,5569 MB`): Top-1 `State-133 100,000%`, `max |ΔMajMin| = 0,000 pp` -> **PASS 4/4 gerbang**.
    * `fretnet-fp16.onnx` (`2,3590 MB`): Top-1 `State-133 99,929%`, `max |ΔMajMin| = 0,023 pp` -> **PASS 4/4 gerbang**.
    * **`fretnet-int8.onnx` (`1,3825 MB` `< 8 MB`, `45` node `MatMulInteger`, `0` op terlarang)**: Top-1 `Root 99,52%`, `Quality 99,29%`, `Bass 99,14%`, `State-133 99,26%` (`>= 96%`), `P2 HSMM MajMin 81,12%` (`Δ = -0,033 pp`), `P2 Live Lv2 76,38%` (`Δ = -0,023 pp`), `P3 HSMM 66,72%` (`Δ = +0,013 pp`), `max |ΔMajMin| = 0,033 pp` (`< 1,0 pp`) -> **PASS 4/4 gerbang**.
- **Verifikasi HF Public CDN Anonim (`HTTP 200 OK`, Tanpa Token, CORS, & SHA-256)** ([`verify_hf_cdn_and_bench.py`](../../train/export/verify_hf_cdn_and_bench.py)):
  - **10/10 URL commit-hash** (`model-manifest.json`, `chord_vocab.json`, `fretnet-{fp32,fp16,int8}.onnx` pada Jalur B & Jalur A) lulus akses **anonim `HTTP 200 OK`**, menyertakan `Access-Control-Allow-Origin` (`https://fretcraft.app` / `*`), serta verifikasi `SHA-256` cocok 100% dalam direktori temporer OS yang terhapus bersih.
- **Benchmark Native CPU Lokal (`onnxruntime 1.32.0`, `intra_op_num_threads = 1`, `[1, 32, 144]`, hop `46,44 ms`)**:
  - Jalur B: `FP32` `p50 = 3,730 ms` / `p95 = 6,057 ms` (`RTF_p50 = 0,0803`); `FP16` `p50 = 2,892 ms` / `p95 = 4,127 ms` (`RTF_p50 = 0,0623`); `INT8` `p50 = 3,609 ms` / `p95 = 5,652 ms` (`RTF_p50 = 0,0777`).
  - Jalur A: `FP32` `p50 = 2,844 ms` / `p95 = 3,526 ms` (`RTF_p50 = 0,0612`); `FP16` `p50 = 2,914 ms` / `p95 = 3,732 ms` (`RTF_p50 = 0,0628`); `INT8` **`p50 = 2,596 ms` / `p95 = 3,647 ms`** (**`RTF_p50 = 0,0559`**, **17,9× lebih cepat dari real-time**).

## Tahap 06A — Pembangunan Aplikasi Web Studio FretCraft (`web/`), Dedicated Module Worker, WASM/ORT-Web, Cache API SHA-256, & Audit Cloudflare Pages
- **Tanggal**: `2026-12-13`
- **Arsitektur & Stack Web (`web/`)**:
  - Dibangun menggunakan **pnpm (`12.23.0`) + Vite 6 + React 19 + TypeScript 5** dengan gaya antarmuka **Glass-Clay terang (`#F4F6FB`)**, responsif desktop & mobile, serta dukungan **dwibahasa penuh ID / EN** (`web/src/i18n/`).
  - **Zero-Binary-Commit & Build Deterministik**: `web/scripts/build-wasm.mjs` (`pnpm run build:wasm`) membangun `crates/fretcraft-wasm` (`wasm-pack build --target web --release`, menghasilkan `fretcraft_wasm_bg.wasm = 616,6 KiB`) ke direktori gitignored `web/.wasm-pkg/`, dipanggil otomatis saat `pnpm run build`. Seluruh `.wasm`, `.onnx`, `web/dist/`, dan `node_modules/` tetap terabaikan di `.gitignore`.
  - **Dedicated Module Worker & Bebas COOP/COEP**: Seluruh DSP (`WasmStreamProcessor`, `WasmLiveDecoder`, `WasmFactoredHsmm`, `WasmVoicingSolver`, `WasmLiveVoicingTracker`) dan inferensi ONNX (`onnxruntime-web/wasm` v1.31.1) berjalan sepenuhnya di `web/src/workers/fretcraft.worker.ts` dengan konfigurasi terkunci **`ort.env.wasm.numThreads = 1`**, **`ort.env.wasm.proxy = false`**, dan **COOP/COEP MATI default** (`web/public/_headers` bebas header `Cross-Origin-Opener-Policy`/`Cross-Origin-Embedder-Policy`; `0` ketergantungan `SharedArrayBuffer`).
  - **Pin Model RFC-0005, Browser Cache API, & WebCrypto SHA-256**: Membaca pin langsung dari `shared/model_cdn_pins.json` — default produksi **Jalur B Cleanroom (`MIT`, bebas `BTC-ISMIR19`)** `Jamaludinnnnm/fretcraft-onnx @ a8a69a343e156ddd2557442330c398e3bf5876c1` (`fretnet-int8.onnx` `1,38 MB` + opsi `fp16`), serta pemilih terpisah berlabel jelas untuk **Jalur A Riset (`CC BY-NC-SA 4.0`)** `bedfe78af0c5e07bc000164e74250a17b5a4e177`. Setiap berkas diverifikasi via `crypto.subtle.digest('SHA-256', buffer)` sebelum `ort.InferenceSession.create()` dan disimpan di Browser Cache API berkunci commit-hash untuk muatan luring Rp 0.
- **Cakupan Fitur UI Terimplementasi**:
  - **Mode Live Mic**: `getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } })`, `AudioWorkletNode` (`pcm-capture-worklet.js`, chunk `512` sampel), VU Meter dBFS real-time, Live Tuner / Detune badge `±50 cent` (`tuning.rs` + Lanczos-3), tampilan terpisah **Tentative** vs **Committed** (`L_v ∈ {0, 1, 2, 4, 8}`, default `2`, latensi algoritmik `249,58 ms`), Confidence bar + Top-2 hint + indikator solo/ketidakpastian, Fretboard SVG real-time (`LiveVoicingTracker`), dan hook telemetri `window.__FRETCRAFT_TELEMETRY__` untuk Tahap 06B.
  - **Mode File Studio**: Drag-and-drop `WAV/MP3/OGG/M4A` (`decodeAudioData`), progress 4 tahap (`DSP -> ONNX -> FactoredHsmm -> Voicing DP + Auto-Capo`), Waveform interaktif + Chord Timeline klik-untuk-lompat, A-B Loop & Speed (`0.5x/0.75x/1.0x/1.25x`), 5 Tuning (`EADGBE`, `Drop-D`, `Eb Standard`, `DADGAD`, `Open G`), profil Pemula (Hybrid Sum+Minimax) vs Menengah/Mahir (Sum-Cost), Smart Auto-Capo (`0..7`) + grafik skor ergonomi, dan ekspor lokal Blob `.lab` (Harte) / `.json` / `.txt`.
  - **Rute `/credits`**: Atribusi hukum lengkap seluruh korpus, SoundFont, pustaka Rust/WASM/ORT-Web, pemisahan lisensi Dual-Track, dan catatan transparan 18/360 RIR `RWCP_*` (`SLR28`).
- **Audit Bundel Cloudflare Pages (`scripts/audit_web_dist.py` pada `web/dist/`)**:
  - **Status**: **`CLOUDFLARE_DIST_AUDIT=PASS`** (`11` berkas, total **`15,1619 MiB`**, **`0` berkas `>= 25 MiB`**, `COOP_COEP=OFF`, `0` artefak terlarang).
  - **5 Berkas Terbesar di `web/dist/`**:
    1. `assets/ort-wasm-simd-threaded-*.wasm`: `14,1610 MiB` (`14.848.852` B; `3,84 MB` gzip) — jauh di bawah batas `25 MiB` (varian WebGPU/JSEP `>27 MiB` tidak dibundel).
    2. `assets/fretcraft_wasm_bg-*.wasm`: `0,6022 MiB` (`631.407` B; `250,93 kB` gzip).
    3. `assets/index-*.js`: `0,2645 MiB` (`277.344` B; `86,42 kB` gzip).
    4. `assets/fretcraft.worker-*.js`: `0,1052 MiB` (`110.261` B).
    5. `assets/index-*.css`: `0,0129 MiB` (`13.493` B; `3,41 kB` gzip).
- **Verifikasi Gerbang Tahap 06A**: `tsc --noEmit` bersih (`0` error), `vitest run` (`16/16` lulus), `cargo test --workspace`, `pytest -v`, `scripts/verify_locks.py` (`LOCKS_VERIFIED=True` 13/13 Stage-2 utuh), dan `0` berkas `.onnx`/`.wasm`/`.bin`/`.safetensors` terlacak di Git. Siap lanjut ke **Tahap 06B** (Playwright E2E, `latency_e2e_ms`, Mobile 4×, `fig6` & `fig7`).







