# RFC-0005: Penguncian Model Pemenang, Kuantisasi `MatMul`-Only INT8 ONNX, & Pin HF Public CDN

- **Status**: Disetujui & Terverifikasi (Tahap 05 — `2026-12-13`)
- **Terhubung ke**: `RFC-0001`, `RFC-0002`, `RFC-0003`, `RFC-0004`
- **Berkas Kontrak Pendamping**: [`shared/model_cdn_pins.json`](../../shared/model_cdn_pins.json) *(seluruh 13 SHA-256 [`shared/LOCKS.json`](../../shared/LOCKS.json) Stage-2 tidak diubah)*

---

## 1. Konteks & Latar Belakang
Eksperimen Tahap 04B-1 hingga 04B-5 menetapkan dua jalur artefak lengkap untuk `FretCraftNetTiny` (`1.169.643` parameter):
1. **Konfigurasi DSP & Konteks Kausal Pemenang (Ablasi 04B-2 Pareto)**: `hybrid_asym_vqt` (`sr = 22.050 Hz`, `hop = 1.024` / `46,4399 ms`, `144` bin CQT 24-bpo, `gamma = 2.0`, `rho = 0.25`, `W = 32`, `L_a = 2`, *group delay* teoretis **`63,823 ms`**, total latensi algoritmik *default* `Live Viterbi L_v = 2` = **`249,58 ms`**), mendominasi 5/8 titik Pareto *real-time*.
2. **Dual-Track Licensing Separation** (`docs/licenses/AUDIT.md`):
   - **Jalur B Cleanroom (`MIT`)**: Dilatih murni tanpa `BTC-ISMIR19` (`phase04b3_trackb_vqt/p2_lpo_fold_00`; benchmark 6-fold LOPO `comp`: `Root = 85,26%`, `MajMin = 79,98%`, `MIREX = 79,73%`, `Sevenths = 73,86%`, reduksi fragmentasi `91,36%`, serta `solo = 22,95%`).
   - **Jalur A Riset (`CC BY-NC-SA 4.0`)**: Cross-Grid KD (`T = 1.0`) dari `jayg996/BTC-ISMIR19` (`phase04b5_tracka_kd_t1/p2_lpo_fold_00`; benchmark 6-fold LOPO `comp` meluluskan **`4/6` gerbang `audit_gate.py`**: `Root = 86,28%`, `MajMin = 82,03%`, `MIREX = 80,76%`, `Sevenths = 76,39%`, reduksi fragmentasi `91,04%`).

Untuk aplikasi Web Studio (Tahap 06) tanpa ketergantungan backend inference, bobot ONNX harus `< 8,0 MB`, memiliki *Temperature Scaling* statis di dalam graf, lolos paritas data audio nyata (`Top-1 >= 96%` & `|ΔMajMin| < 1,0 pp`), dan dilayani secara anonim via Hugging Face Public CDN (`CORS` aktif & SHA-256 terverifikasi).

---

## 2. Keputusan Arsitektur

### 2.1 Ekspor ONNX Opset 17 & Kuantisasi `MatMul`-Only INT8
- Skrip [`train/export/export_onnx.py`](../../train/export/export_onnx.py) menyematkan parameter skalar *Temperature Scaling* (`temp_root`, `temp_quality`, `temp_bass`, `temp_boundary`) ke dalam graf statis `forward_export` (Opset 17, input `cqt_window: [batch, 32, 144]`).
- **Tiga Varian Per Jalur**:
  - `fretnet-fp32.onnx` (`4,5569 MB`): Referensi presisi penuh.
  - `fretnet-fp16.onnx` (`2,3590 MB`): Konversi bobot matriks 2D+ (`Conv`/`MatMul`/`Gemm`) ke IEEE FP16 dengan node `Cast` ke `FLOAT` agar `LayerNorm`/`BatchNorm` & I/O tetap kompatibel penuh dengan `onnxruntime-web` WASM.
  - **`fretnet-int8.onnx` (`1,3825 MB`)**: Kuantisasi dinamis **`MatMul`-only INT8** (`op_types_to_quantize=["MatMul"]`, menghasilkan `45` node `MatMulInteger` dan **`0` node `ConvInteger`/`QLinearConv`/`QLinearGemm`**), menjaga `Conv`, `LayerNorm`, `BatchNorm`, dan proyeksi kepala tetap presisi penuh agar akurasi harmonik tidak terdegradasi.

### 2.2 Bundel Kontrak Inferensi Mandiri (`model-manifest.json`)
Setiap repo HF Public CDN mengemas artefak mandiri: `fretnet-int8.onnx`, `fretnet-fp16.onnx`, `fretnet-fp32.onnx`, `chord_vocab.json`, `README.md`, serta `model-manifest.json` (`allow_nan=False`, diagonal `-inf` disanitasi menjadi `-1e9`) berisi SHA-256, `norm_stats` 144-bin `P2_LPO/fold_00` (`hybrid_asym_vqt`), dan `decoder_priors` (`FactoredHsmm` dari GuitarSet real train `P2_LPO`).

### 2.3 Pemisahan & Pinning Commit Hash 40-Karakter Imutabel
Seluruh URL produksi disematkan pada [`shared/model_cdn_pins.json`](../../shared/model_cdn_pins.json):
- **Jalur B Default Produksi Web (`MIT`, bebas `BTC-ISMIR19`)**:
  - Repo: `Jamaludinnnnm/fretcraft-onnx` (`private=False`)
  - Commit Hash: **`a8a69a343e156ddd2557442330c398e3bf5876c1`**
  - Pengungkapan jujur: Mencantumkan catatan audit `18/360` RIR `RWCP_*` (`5,00%` pool RIR) pada shard 02B (`docs/licenses/AUDIT.md`).
- **Jalur A Riset/Demo Non-Komersial (`CC-BY-NC-SA-4.0`)**:
  - Repo: `Jamaludinnnnm/fretcraft-onnx-track-a-research` (`private=False`)
  - Commit Hash: **`bedfe78af0c5e07bc000164e74250a17b5a4e177`**
  - Atribusi eksplisit kepada teacher `jayg996/BTC-ISMIR19`.

---

## 3. Verifikasi Paritas Real-Data, CDN Anonim, & Performa CPU
Evaluasi CPU Kaggle (`device=cpu`, `0` jam GPU) pada seluruh frame uji **P2 LPO (`comp`/`solo`) + P3 `isolated-guitar-chords` (`774` klip)**:
- **Jalur B `MatMul-INT8`** (`1,3825 MB`): Top-1 `Root = 99,44%`, `Quality = 99,32%`, `Bass = 99,32%`, `State-133 = 98,96%`, `max |ΔMajMin| = 0,095 pp` (`< 1,0 pp` PASS).
- **Jalur A `MatMul-INT8`** (`1,3825 MB`): Top-1 `Root = 99,52%`, `Quality = 99,29%`, `Bass = 99,14%`, `State-133 = 99,26%`, `max |ΔMajMin| = 0,033 pp` (`< 1,0 pp` PASS).
- **Verifikasi CDN Anonim (tanpa token)** ([`verify_hf_cdn_and_bench.py`](../../train/export/verify_hf_cdn_and_bench.py)): 10/10 berkas (manifest, vocab, FP32, FP16, INT8 pada Jalur B & Jalur A) mengembalikan **`HTTP 200 OK`**, header CORS valid, dan **`SHA-256` cocok 100%**.
- **Benchmark Native CPU Lokal (`onnxruntime`, `intra_op_num_threads = 1`, `[1, 32, 144]`)**:
  - Jalur B: `INT8` `p50 = 3,609 ms` / `p95 = 5,652 ms` (`RTF_p50 = 0,0777`); `FP16` `p50 = 2,892 ms` (`RTF_p50 = 0,0623`).
  - Jalur A: `INT8` `p50 = 2,596 ms` / `p95 = 3,647 ms` (`RTF_p50 = 0,0559`); `FP16` `p50 = 2,914 ms` (`RTF_p50 = 0,0628`).
  - Seluruh varian **`> 12×` lebih cepat daripada batas hop `46,44 ms`** (`RTF_p95 <= 0,1304`).
