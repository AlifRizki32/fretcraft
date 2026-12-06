# RFC-0003: Arsitektur Orkestrasi 5 Zona Rp 0, Thin Runner Kaggle, & Revisi Kurasi Korpus (Tahap 02A)

- **Status**: Disahkan (`Tahap 02A`)
- **Tanggal**: `2026-12-06`
- **RFC Terkait**: [`RFC-0001`](RFC-0001-core-dsp-and-parity-contract.md) · [`RFC-0002`](RFC-0002-chord-vocab-133-alignment.md)
- **Dokumen Terkait**: [`AGENT_RULES.md`](../../AGENT_RULES.md) · [`docs/01_BLUEPRINT_v1.2.md`](../01_BLUEPRINT_v1.2.md) · [`docs/02_PLAN_v1.2.md`](../02_PLAN_v1.2.md)

---

## 1. Latar Belakang (Temuan Audit Forensik Tahap 02A)

Percobaan awal eksekusi monolitik di `/tmp` Kaggle menyingkap empat kelemahan struktural:
1. **Jebakan Ephemeral `/tmp`**: Menggabungkan pengunduhan mentah multi-GB dengan analisis hilir menyebabkan kegagalan kecil di akhir skrip menghapus seluruh unduhan dan memaksa unduh ulang dari awal.
2. **Bottleneck Unduhan Sekuensial Hugging Face**: Loop 1-per-1 pada `severyn-k/isolated-guitar-chords` memakan `38,2 menit` akibat *rate-limit* per-request; digantikan dengan `snapshot_download(..., max_workers=8)`.
3. **Ketidakcocokan Domain Korpus `EGFxSet` & Anotasi `EGSet12`**:
   - `EGFxSet` (`8.970` klip, `12,46 jam`) berisi 100% petikan **1 nada monofonik** (`string-fret.wav`) tanpa anotasi akor sehingga tidak valid sebagai entri langsung `split_manifest` pengenalan akor (ACR).
   - `EGSet12` (`12` klip) memiliki anotasi JAMS ber-namespace `note_midi` 6-senar dan `pitch_contour` tanpa namespace `chord` siap pakai.
4. **False-Positive `fpcalc` pada Ekor Hening**: Pencocokan subfingerprint mentah berjendela pendek (`16` frame) tanpa masking segmen hening (`< -45 dBFS`) memicu tabrakan palsu pada ekor peluruhan senar dan menghentikan pipeline via `RuntimeError`.

---

## 2. Arsitektur 5 Zona Penyimpanan Rp 0 (Zero-Local-Dataset)

| Zona | Lokasi & Slug Resmi | Peran & Isi Konten | Batas & Aturan Keras |
|---|---|---|---|
| **Zona 1** | **Laptop Lokal** (Windows) | Kode sumber, kontrak terkunci, Golden Vectors (`< 5 MB`), `docs/paper/` (JSON/CSV/grafik 300 DPI `< 10 MB`), dry-run sintetis lokal, ekspor ONNX (`~4,6 MB` FP32 / `< 8 MB` INT8) | **0 GB dataset/audio/RIR/SFZ/fitur mentah** |
| **Zona 2** | **GitHub** (`AlifRizki32/fretcraft`) | Kode Rust/Python/Web, RFC, kontrak `shared/LOCKS.json`, `train/kaggle/`, `docs/paper/` | Bebas token, secret, & biner audio/dataset |
| **Zona 3** | **Kaggle Cloud (Persisten)** | • `johndoee32/fretcraft-code-bundle`: kode tipis (`< 2 MB`) + `kaggle_stage_mode.txt`<br>• `johndoee32/fretcraft-02a-ingest`: CPU Kernel Output persisten (`~3,1 GB` shard `curated_pcm_f32.bin` 22,05 kHz hasil `resample.rs` + `curated_index.json` + `annotations.tar.gz`)<br>• `johndoee32/fretcraft-cpu-runner`: Thin Runner + Dispatcher (`02A_ANALYZE`, `02B_SHARDS`) me-mount `kernel_sources` ingest<br>• `johndoee32/fretcraft-02b-shards`: shard fitur CQT `FP16` `log1p` mentah + sintesis/augmentasi | Tahap 02A & 02B **WAJIB CPU Kernel (`enable_gpu: false`)**; kuota GPU T4 30 jam/minggu utuh untuk Tahap 04 & 04.5 |
| **Zona 4** | **HF Private** (`Jamaludinnnnm/fretcraft-checkpoints`) | *Auto-backup* & *auto-resume* Tahap 04 (`fretcraft_pipeline_state.json`, `best_ckpt.safetensors`, `metrics.jsonl`, `audit_report.json`) + **safe-stop 675 menit** | Via Kaggle Secret `HF_TOKEN`; repo `private=True` |
| **Zona 5** | **HF Public CDN** | `Jamaludinnnnm/fretcraft-onnx` (Jalur B Cleanroom `MIT`/`Apache-2.0`) & repo terpisah Jalur A (`CC BY-NC-SA 4.0`) | Dipin via full commit-hash + SHA-256 di `shared/LOCKS.json` |

---

## 3. Keputusan Kurasi Korpus & Deduplikasi Sadar-Hening

1. **Eksklusi `EGFxSet` dari `split_manifest` ACR**:
   - `EGFxSet` dikeluarkan dari `split_manifest.json` karena seluruh 8.970 berkasnya monofonik tanpa label akor. Ketangguhan warna nada elektrik/distorsi di Tahap 02B dipenuhi oleh `Guitar-TECHS` elektrik (`P1_chords`, `P2_chords`, `P3_music`) + `spotify/pedalboard` offline clipping + IR kabinet bersih (`AIR v1.4` MIT / `PaRIRset d1-d3` CC0 / `SLR28` Apache-2.0) + sintesis SFZ `CC0` triad & power chord.
2. **Penanganan `EGSet12` & Protokol Zero-Shot P3**:
   - Skrip `02A_ANALYZE` menginspeksi berkas `.gp` (baik format biner GP3–GP5 via `pyguitarpro` maupun arsip XML GP7/GP8 `Content/score.gpif`) dan `.jams`.
   - Bila `.gp` memuat label akor eksplisit yang selaras waktu, label diekstrak; bila tidak ada label akor eksplisit, `EGSet12` ditandai sebagai **`p3_note_midi_aux`** (tanpa memaksakan konversi heuristik ke `mir_eval.chord`).
   - **`severyn-k/isolated-guitar-chords`** (`774` klip bersih non-`Noise/`) ditetapkan sebagai **korpus uji zero-shot akor P3 primer**, didampingi pelaporan terpisah subset akor elektrik `Guitar-TECHS` bila beranotasi akor.
3. **Spesifikasi Deduplikasi Lintas-Korpus Sadar-Hening**:
   - **Duplikat Eksak (`pcm_22k_md5` & `fpcalc_hash`)**: wajib `0` irisan pada `train ∩ val ∩ test`.
   - **Near-Duplicate `fpcalc` Sadar-Hening**:
     - Memangkas/masking frame hening **`< -45 dBFS`** serta subfingerprint bernilai konstan/`0` sebelum pencocokan.
     - Syarat kecocokan: **`min_overlap >= 32`** subfingerprint aktif, rasio cakupan **`overlap / min(len_a, len_b) >= 0.50`**, dan **`max_ber <= 0.10`**.
   - **Kebijakan Karantina Non-Destruktif**: Klip `train_aux` yang terdeteksi berbenturan dengan set evaluasi (`P1`/`P2`/`P3`) otomatis dikarantina ke `quarantined_train_aux` dan dicatat lengkap di `phase02a_corpus_audit.json` tanpa melempar `RuntimeError`. Pipeline hanya gagal keras apabila `train ∩ val ∩ test != ∅` masih tersisa sesudah karantina.
