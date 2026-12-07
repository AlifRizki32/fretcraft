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
