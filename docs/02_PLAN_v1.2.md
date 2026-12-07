# FretCraft v1.2 — Rencana Eksekusi Bertahap (11 Gerbang Riset & Rekayasa)

> **Referensi Utama**: [`AGENT_RULES.md`](../AGENT_RULES.md) · [`docs/01_BLUEPRINT_v1.2.md`](01_BLUEPRINT_v1.2.md) · [`docs/licenses/AUDIT.md`](licenses/AUDIT.md) · [`shared/README.md`](../shared/README.md)

Rencana ini memecah pengerjaan **FretCraft v1.2** menjadi **11 gerbang berurutan** (`00`, `01A`, `01B`, `02`, `03`, `04`, `04.5`, `05`, `06`, `06.5`, `07`) dengan kontrak numerik dan ilmiah yang dikunci bertahap melalui [`shared/LOCKS.json`](../shared/LOCKS.json). Setiap gerbang baru hanya boleh dimulai setelah seluruh kriteria *Exit Gate* tahap sebelumnya lulus penuh.

---

## Ringkasan Peta 11 Gerbang

| Tahap | Fokus Utama | Artefak Kunci & Angka Gerbang | Status |
|---|---|---|---|
| **00** | Bootstrap toolchain, tata kelola v1.2 & audit lisensi primer | `.gitignore`, `.venv/`, `AGENT_RULES.md`, Blueprint, Plan, `AUDIT.md` (0 sel tidak jelas) | **Selesai (`10a3b8b`)** |
| **01A** | Monorepo & Rust Core (`crates/fretcraft-core`) | `resample.rs`, `cqt.rs`, `tuning.rs`, `stream.rs`, `viterbi.rs`, `voicing.rs`; `cargo test` + `clippy -D warnings` + `fmt` | **Aktif (Sesi Ini)** |
| **01B** | Binding PyO3 & WASM, Golden Vectors v2, Baseline PCP & Kunci Awal `shared/LOCKS.json` | 200 batch + 50 stream (1–4096, 58–61) + 20 resample + 30 decoder (`< 1e-4`/exact), `python/pcp_baseline.py` (lulus uji sintetis; eksekusi GuitarSet `baseline_pcp.csv` di Tahap 02), `RFC-0001` | Aktif (Sesi Ini) |
| **02** | Korpus cleanroom, sintesis SFZ/SF3, dedupe multi-tahap, augmentasi & Kunci Penuh `shared/LOCKS.json` | `source_id` + hash PCM 22,05k + `fpcalc`, `train∩val∩test == ∅`, FP16 `log1p` `<= 4 GB`, kurikulum 70:30 + 25–30% SFZ alt-tuning, `chord_vocab.json`, `split_manifest.json`, `norm_stats.json`, `audit_gate.py` | Terjadwal |
| **03** | Model `FretCraftNet-Tiny`, KD Alignment & Dry-Run Lokal | Overfit 1 batch, paritas transposisi `100%`, uji alignment waktu KD (*centered* vs *causal*) | Terjadwal |
| **04** | Training Kaggle T4 Resumable (Jalur A Akademik vs Jalur B Cleanroom) | Checkpoint resumable, log terpisah Jalur A (`CC BY-NC-SA 4.0`) vs Jalur B (`MIT`/`Apache-2.0`) | Terjadwal |
| **04.5** | Evaluasi Terkunci P1/P2/P3, Baseline, Kalibrasi & Ablasi Pareto | P1 `comp`: MajMin `>= 82%`, Root `>= 86%`, MIREX `>= 82%`, Triads `>= 78%`, Sevenths `>= 68%`, reduksi fragmentasi `>= 40%`; PCP/Chordino/BTC; Temp Scaling + ECE; Pareto `(L_a, L_v, W)` | Terjadwal |
| **05** | Ekspor ONNX, Kuantisasi `MatMul`-only INT8/FP16 & HF CDN | ONNX `< 8 MB`, Top-1 Frame Agreement `>= 96%` vs PyTorch, `ΔMajMin < 1,0` poin, HF commit-hash pin | Terjadwal |
| **06** | Web Studio, Playwright & Pengujian Perangkat Nyata | `RTF < 0,10x`, Desktop `latency_e2e_ms < 250 ms`, Mobile 4x throttle, Android Chrome + iOS Safari `>= 16.4`, Cache API + SHA-256, UI lengkap + `/credits` | Terjadwal |
| **06.5** | User Study Within-Subject AB/BA (`N = 30–36`) | SUS Indonesia (Sharfina & Santoso 2016, target `>= 78,9`), Raw NASA-TLX, telemetri ergonomi, Shapiro-Wilk/Wilcoxon + Holm-Bonferroni, izin KEP & Informed Consent | Terjadwal |
| **07** | Naskah Jurnal SINTA 2 / SINTA 1 & Verifikasi DOI Crossref | Manuskrip lengkap dari artefak JSON/CSV di `docs/paper/`, 100% referensi terverifikasi DOI Crossref | Terjadwal |

---

## Rincian Tiap Gerbang & Kriteria Kelulusan

### Tahap 00 — Bootstrap Lingkungan, Spesifikasi v1.2 & Audit Lisensi Primer *(Selesai)*
- **Lingkup**:
  - Inisialisasi Git (`main` -> `https://github.com/AlifRizki32/fretcraft`) dengan `.gitignore` ketat (bebas `.env*`, `kaggle.json`, `*secret*`, `*token*`, biner audio/model).
  - Verifikasi toolchain lokal Windows (`rustc`, `cargo`, `wasm32-unknown-unknown`, `clippy`, `rustfmt`, `wasm-pack`, Python 3.11 + `.venv`, Node.js + `npm`/`pnpm`, `ffmpeg`, `fpcalc`).
  - Penulisan `AGENT_RULES.md`, `docs/01_BLUEPRINT_v1.2.md`, `docs/02_PLAN_v1.2.md`, dan audit primer HTTP/API/ZIP [`docs/licenses/AUDIT.md`](licenses/AUDIT.md) tanpa sel tidak jelas.
- **Exit Gate**: Commit `10a3b8b` lulus security gate dan ter-push ke `origin/main`.

---

### Tahap 01A — Monorepo & Rust Core (`crates/fretcraft-core`) *(Aktif)*
- **Lingkup**:
  - Workspace Cargo (`Cargo.toml` root + `crates/fretcraft-core`) tanpa binding PyO3/WASM (murni Rust deterministik).
  - `resample.rs`: berbasis `rubato` (`MIT OR Apache-2.0`, `SincFixedIn`, `sinc_len = 64`), mendukung `48000 -> 22050` dan `44100 -> 22050` dengan state persisten untuk mode streaming dan batch.
  - `cqt.rs`: 22.050 Hz mono, `hop = 1024` (46,44 ms), 6 oktaf `D2–C#8` (`bin-0 = D2 73,42 Hz`, `24 bpo`, `144` bin), `6× FFT 512` di atas `rustfft` + **Polyphase Half-Band IIR (HIIR) orde-7** (`80 dB` stopband, 2-path allpass/elliptic) + **Synced Ring-Buffer** lintas oktaf agar keenam oktaf sejajar pada stempel waktu Oct 0. Konfigurasi 4 jendela kausal: `(a) Sym Hann`, `(b) Asymmetric Dual-Hann (rho = 0.20)`, `(c) Causal Gammatone (m = 4, p = 0.20)`, `(d) Hybrid Asym-VQT (gamma = 2.0 Hz, rho = 0.25)`; penolakan keras `gamma >= 3.0 Hz`. Keluaran berupa `log1p` mentah (tanpa normalisasi fold).
  - `tuning.rs`: estimasi deviasi tuning polifonik (`±50` cent) via statistik sirkular terbobot pada puncak parabolik log-CQT (`< 1,2 kHz`) dengan confidence-gated EMA (`T_half = 2,0 s`, `|z| > 0,55`, spectral flux rendah); kompensasi sub-bin langsung pada magnitudo linier CQT sebelum `log1p` memakai interpolasi **Lanczos-3 Windowed-Sinc (6-tap)** dengan clamping non-negatif.
  - `stream.rs`: API `push(&[f32]) -> Vec<Frame>` dengan state filter persisten & kontinuitas fase dekimasi (delay line + offset `mod 2`) untuk chunk acak `1..4096` sampel yang identik dengan batch.
  - `viterbi.rs`: 133 state terfaktorisasi (`12 Root × 11 Quality + N`) + dekoding Bass (`13` kelas) terkondisi pada root pemenang; Live mode = *forward filtering* (tentatif) + *fixed-lag Viterbi* (`L_v ∈ {0, 1, 2, 4, 8}`) + *boundary-gated self-transition*; File mode = Factored HSMM $O(T(S^2 + S D))$, `D_max = 64` + ekor geometrik (`p_tail`).
  - `voicing.rs`: Algorithmic Voicing Generator multi-tuning (`EADGBE`, `Drop-D`, `Eb Standard`, `DADGAD`, `Open G`) + dukungan anchor open-chord `EADGBE` (skema kompatibel `chords-db`), biaya biomekanik milimeter logaritmik (`648 mm`), penalti barre (full vs partial), kelemahan jari, Right-Hand Complexity (RHC), guard larangan `open-string + fret > 4` di `EADGBE`, optimasi Sum-Cost DP (Menengah/Mahir), Hybrid Sum + Bottleneck/Minimax DP (Pemula), mode kausal daring (Live Mic), dan Smart Auto-Capo (`0..7`, regularisasi register `c > 5`).
- **Exit Gate**:
  - `cargo test --workspace` lulus 100% (mencakup uji sinus murni D2/E2/A2/A4, respons impuls lintas oktaf, paritas streaming chunk acak 58–61 & 1–4096 vs batch `max_abs_diff < 1e-4`, `tuning.rs` galat `< 2` cent + perbaikan L2 Lanczos-3, HSMM vs brute-force identik termasuk ekor `d > 64`, fixed-lag Viterbi/forward filtering pada transien, dan `voicing.rs` 133 state × capo 0..7 × 5 tuning 0 panic + guard EADGBE + Smart Auto-Capo `F#m-D-A-E-Bm-C#m`).
  - `cargo clippy --workspace --all-targets -- -D warnings` dan `cargo fmt --check` lulus bersih.

---

### Tahap 01B — Binding PyO3 & WASM, Golden Vectors v2, Baseline PCP & Kunci Awal `shared/LOCKS.json`
- **Lingkup**:
  - Bangun crate/binding PyO3 (`maturin` ke `.venv/`) dan WASM (`wasm-pack` target `wasm32-unknown-unknown`).
  - Hasilkan dan verifikasi **Golden Vectors v2** lintas Rust native ↔ Python PyO3 ↔ WASM (`node`):
    - **200** kasus *batch* CQT/tuning,
    - **50** kasus *streaming* chunk acak `1–4096` sampel (termasuk chunk kecil `58–61` sampel),
    - **20** kasus `resample.rs` (`48000 -> 22050` & `44100 -> 22050`),
    - **30** kasus `viterbi.rs` (Live forward/fixed-lag & File HSMM + ekor geometrik),
    - Toleransi wajib: `max_abs_diff < 1e-4` untuk fitur float dan *exact match* untuk state/voicing diskret.
  - Implementasikan **Baseline PCP klasik** (`python/pcp_baseline.py`, Krumhansl-Schmuckler + CQT PyO3 + HSMM `viterbi.rs`) dan lulus uji unit sintetis pada `pytest`. Catatan urutan riset: eksekusi resmi `docs/paper/tables/baseline_pcp.csv` pada GuitarSet P1 dijalankan di awal **Tahap 02** segera setelah korpus GuitarSet diunduh dan `split_manifest.json` terkunci.
  - Buat **kunci tahap awal `shared/LOCKS.json`** (SHA-256 Golden Vectors v2, kontrak DSP/tuning/stream/decoder/voicing, dan `RFC-0001`), diverifikasi otomatis via `scripts/verify_locks.py`.
- **Exit Gate**: 300/300 Golden Vectors v2 hijau lintas Rust, PyO3, dan Node-WASM; `pcp_baseline.py` lulus uji sintetis; `RFC-0001` dan `shared/LOCKS.json` (tahap 1) terkunci.

---

### Tahap 02 — Kurasi Korpus Cleanroom, Sintesis SFZ/SF3, Deduplikasi & Kunci Penuh `shared/LOCKS.json` *(Arsitektur 5 Zona `RFC-0003`)*
- **Orkestrasi 5 Zona Rp 0 & Thin Runner Kaggle (Mutlak)**:
  - **Zona 1 (Lokal = 0 GB Dataset)** & **Zona 2 (GitHub `AlifRizki32/fretcraft`)**: laptop lokal hanya menyimpan kode, Golden Vectors, serta menarik artefak JSON/CSV/grafik ringan (`< 10 MB`).
  - **Zona 3 (Kaggle CPU Cloud `enable_gpu: false` — 0 jam GPU terpakai)**:
    - `johndoee32/fretcraft-code-bundle`: Dataset kode tipis (`< 2 MB`) + `kaggle_stage_mode.txt`.
    - **Tahap 02A**:
      1. `johndoee32/fretcraft-02a-ingest`: mengunduh **1x** ke `/tmp/raw/` 4 korpus bersih (`GuitarSet` mono-mic+JAMS, `Guitar-TECHS` `P1/P2 chords + P3 music`, `EGSet12`, dan `severyn-k/isolated-guitar-chords` via `snapshot_download(..., max_workers=8)` tanpa `Noise/`; **`EGFxSet` dikeluarkan dari ACR** per `RFC-0003`), meresample ke 22,05 kHz `f32` via `resample.rs`, dan menyimpan shard persisten `curated_pcm_f32.bin` + `curated_index.json` + `annotations.tar.gz` (`~3,1 GB`).
      2. `johndoee32/fretcraft-cpu-runner` (mode `02A_ANALYZE`, me-mount `kernel_sources: ["johndoee32/fretcraft-02a-ingest"]`): audit `EGSet12` (`.gp`/`.jams`; `p3_note_midi_aux` jika tanpa label akor eksplisit, dengan `isolated-guitar-chords` sebagai P3 zero-shot akor primer), dedupe eksak (`pcm_22k_md5`, `fpcalc_hash`) + near-duplicate `fpcalc` sadar-hening (`< -45 dBFS` dimasking, `min_overlap >= 32`, `coverage >= 0.50`, `max_ber <= 0.10`, karantina otomatis `train_aux`), pembangkitan `split_manifest.json`, dan evaluasi resmi `baseline_pcp.csv` pada GuitarSet P1.
    - **Tahap 02B** (mode `02B_SHARDS` -> `johndoee32/fretcraft-02b-shards`): sintesis SFZ/SF3 (`sfizz`/`fluidsynth`), augmentasi offline `spotify/pedalboard` + IR kabinet bersih + noise cleanroom, ekstraksi fitur `FP16` `log1p` (`<= 4 GB`) + `norm_stats.json`, `fig1`, dan kunci penuh `shared/LOCKS.json` Stage-2.
- **Lingkup**:
  - **Audit & Filter Lisensi Otomatis (`audit_gate.py`)**: Menegakkan [`docs/licenses/AUDIT.md`](licenses/AUDIT.md) secara terprogram — 100% korpus HIJAU (`GuitarSet`, `Guitar-TECHS`, `EGSet12`, `EGFxSet`, `Slakh2100`, `SPDMX/PDMX`, `MUSAN`, `AIR v1.4`, `SLR28`, 4 SFZ CC0, `MuseScore_General.sf3`, `chords-db`) + filter wajib AMBER (`severyn-k` tanpa `Noise/` & tanpa duplikasi `rodriler`, `FSD50K` khusus `CC0`, `PaRIRset` khusus tag `d1_*`/`d2_*`/`d3_*`/`test/*_test.wav` dengan blokir `GP_ACE`/`GP_MIT`/`GP_SLR28`, isolasi offline `spotify/pedalboard` `GPL-3.0`) + penolakan keras seluruh Daftar Hitam.
  - **Deduplikasi Multi-Tahap & Pencegahan Kebocoran**:
    1. Pencocokan `source_id` / metadata karya,
    2. Hash deterministik PCM mono `22.050 Hz` hasil `resample.rs`,
    3. Sidik jari akustik `fpcalc` (Chromaprint),
    4. Pengujian otomatis wajib **`train ∩ val ∩ test == ∅`**.
  - **Ekstraksi Fitur & Anggaran Penyimpanan**: Ekstrak fitur **`FP16` `log1p` mentah** melalui PyO3 `fretcraft-core` dengan total jejak disk **`<= 4 GB`** (normalisasi statistik tidak dibake ke fitur mentah).
  - **Kurikulum Komposisi Data**: **`70%` gitar solo : `30%` synthetic full-band**, dengan **`25–30%`** kontribusi sintesis SFZ pada **alternate tuning** (`Drop-D`, `Eb Standard`, `DADGAD`, `Open G`).
  - **Spesifikasi Augmentasi Online**:
    - Pergeseran pitch **`±5` semitone** diikuti **rotasi siklik label & logit teacher** secara presisi,
    - Detuning halus **`±40` cent**,
    - Variasi gain **`-20..+6 dB`**, ditambah konvolusi RIR & injeksi noise cleanroom.
  - **Kunci Penuh `shared/LOCKS.json`**: Jalankan evaluasi resmi `python/pcp_baseline.py` pada GuitarSet P1 untuk menghasilkan `docs/paper/tables/baseline_pcp.csv`, lalu lengkapi `shared/LOCKS.json` dengan digest SHA-256 untuk **`chord_vocab.json`**, **`split_manifest.json`**, **`norm_stats.json`** (dihitung eksklusif per *training fold*), **`baseline_pcp.csv`**, dan **`audit_gate.py`**.
- **Exit Gate**: `audit_gate.py` lulus 0 pelanggaran, tes `train ∩ val ∩ test == ∅` lulus, ukuran fitur FP16 `<= 4 GB`, dan kunci penuh `shared/LOCKS.json` tersahkan.

---

### Tahap 03 — Model `FretCraftNet-Tiny`, KD Alignment & Dry-Run Lokal
- **Lingkup**:
  - Implementasi arsitektur `FretCraftNet-Tiny` (`~1,16M` parameter, ruang desain `W ∈ {32, 44}`, `L_a ∈ {1, 2, 3}`) dengan head terfaktorisasi 133 state + Bass (13) + boundary.
  - **Uji Gerbang Dry-Run Lokal (Wajib Sebelum GPU Cloud)**:
    1. **Overfit 1 batch**: memverifikasi gradien & loss turun mendekati nol pada 1 mini-batch tanpa NaN/bug masking.
    2. **Paritas Transposisi `100%`**: menguji bahwa pergeseran pitch `±k` semitone pada input/label + rotasi logit teacher menghasilkan kesesuaian label & kelas 100% eksak.
    3. **Uji Alignment Waktu KD (*Centered* vs *Causal*)**: mengukur offset frame antara teacher `BTC-ISMIR19` (jendela *centered*) dan student `FretCraftNet-Tiny` (jendela *causal* asimetris) untuk Jalur A agar distilasi tidak mengalami pergeseran fase (*lag bias*).
- **Exit Gate**: Overfit 1 batch lulus, paritas transposisi `100%`, alignment waktu KD terukur & terdokumentasi di `docs/paper/logs/`.

---

### Tahap 04 — Training Kaggle T4 Resumable (Jalur A vs Jalur B, Zona 4 Auto-Backup HF)
- **Lingkup**:
  - Eksekusi pelatihan terpisah dan *resumable* di lingkungan GPU Kaggle T4 yang me-mount `johndoee32/fretcraft-02b-shards`, dilengkapi *auto-backup* & *auto-resume* ke **Zona 4 (`Jamaludinnnnm/fretcraft-checkpoints` Private HF)** (`fretcraft_pipeline_state.json`, `best_ckpt.safetensors`, `metrics.jsonl`, `audit_report.json`) serta **safe-stop `675` menit** via Kaggle Secret `HF_TOKEN`:
    - **Jalur B (Cleanroom Produksi — `MIT`/`Apache-2.0`)**: 100% data HIJAU/AMBER terfilter tanpa distilasi BTC.
    - **Jalur A (Akademik / Riset — `CC BY-NC-SA 4.0`)**: menambahkan distilasi teacher `BTC-ISMIR19` dengan alignment waktu dari Tahap 03 (artefak terisolasi penuh dari Jalur B).
  - Menjalankan studi ablasi 4 jendela kausal (`Sym Hann`, `Asym Dual-Hann`, `Causal Gammatone`, `Hybrid Asym-VQT gamma=2.0 Hz`) serta eksplorasi grid `(W, L_a)`.
- **Proyeksi Anggaran GPU Kaggle `T4x2` `[TERUKUR NYATA — TAHAP 04A]`** *(diperbarui dari estimasi dry-run CPU `~26,0` jam ke pengukuran aktual `2× Tesla T4` AMP FP16 `bs=256`, `frame_stride=2`: **`207,70–209,27 s/epoch`**, puncak VRAM **`884,06 MB`**, `1,19` jam/pasang 2 run paralel; detail di [`phase04a_fold0_calibration_report.json`](paper/02_training_logs/phase04a_fold0_calibration_report.json))*:
  | Paket Eksperimen Tahap 04 | Cakupan Run | Proyeksi Jam Sesi `T4x2` `[TERUKUR NYATA]` |
  |---|---|---:|
  | **Tahap 04A — Kalibrasi `Fold 0` Jalur B** (`sw=1.0` vs `sw=0.5`, paralel `2×T4`) *(SELESAI)* | `2` run (`1` pasang) | **`1,19` jam** *(aktual)* |
  | Jalur B LOPO 6-Fold (`sw=0.5`, `asym_dual_hann`, `W=32, L_a=2`; sisa `5` fold / penuh `6` fold) | `5–6` fold (`3` pasang paralel) | `~3,57` jam |
  | Ablasi 3 Jendela Kausal Jalur B (`sym_hann`, `causal_gammatone`, `hybrid_asym_vqt`) | `3` run (`2` pasang paralel) | `~2,38` jam |
  | Jalur A Teacher-KD (`BTC-ISMIR19` LOPO 6-Fold + alignment lintas grid) | `6` fold (`3` pasang paralel) | `~3,90` jam |
  | Generalisasi P2 (`Leave-Progression-Out`) & Grid Pareto `(W ∈ {32,44}, L_a ∈ {1,2,3})` | `6` run (`3` pasang paralel) | `~3,57` jam |
  | **Total Proyeksi Tahap 04B (Sisa 21 Run / 11 Pasang `T4x2`)** | **`21` run (`11` pasang)** | **`~13,09` jam (`<= 30,0` jam/minggu, safe-stop `675` menit/sesi)** |
- **Exit Gate**: Seluruh fold LOPO dan eksperimen ablasi tersimpan rapi di `docs/paper/logs/` tanpa kontaminasi antar-jalur A/B.

---

### Tahap 04.5 — Evaluasi Terkunci P1/P2/P3, Baseline, Kalibrasi & Ablasi Pareto
- **Lingkup & Protokol Evaluasi Terkunci (`mir_eval`)**:
  - **P1 — LOPO 6-Fold GuitarSet**: Evaluasi terpisah sub-gaya **`comp`** vs **`solo`**.
  - **P2 — Leave-Progression-Out**: Menguji generalisasi ke progresi akor tak terlihat (*unseen chord progressions*).
  - **P3 — Zero-Shot Out-of-Domain**: Evaluasi lintas korpus pada **`EGSet12`** (gitar elektrik) + **`severyn-k/isolated-guitar-chords`** (tanpa folder `Noise/`).
  - **Ambang Kelulusan Keras P1 `comp`**:
    - `MajMin >= 82%`
    - `Root >= 86%`
    - `MIREX >= 82%`
    - `Triads >= 78%`
    - `Sevenths >= 68%`
    - **Reduksi fragmentasi segmen `>= 40%`** (HSMM/Viterbi vs *framewise argmax*).
  - **Perbandingan Baseline Wajib**: `PCP` (`baseline_pcp.csv`), **`Chordino / NNLS Chroma`**, dan **`BTC-ISMIR19` mentah**.
  - **Kalibrasi Probabilitas**: **Temperature Scaling** + pelaporan **ECE (*Expected Calibration Error*)** sebelum dan sesudah kalibrasi.
  - **Kurva Pareto**: Pemetaan akurasi vs latensi/ukuran pada ruang **`(L_a, L_v, W)`** (`L_a ∈ {1,2,3}`, `L_v ∈ {0,1,2,4,8}`, `W ∈ {32,44}`) untuk mengunci konfigurasi final lewat RFC di `docs/decisions/`.
- **Exit Gate**: Seluruh ambang P1 `comp` terpenuhi, seluruh tabel/grafik Pareto & kalibrasi tersimpan di `docs/paper/{tables,figs}/`.

---

### Tahap 05 — Ekspor ONNX, Kuantisasi `MatMul`-only INT8/FP16 & HF CDN
- **Lingkup**:
  - Ekspor model terpilih Jalur B (serta artefak Jalur A terpisah) ke format ONNX; buat varian **`MatMul`-only INT8** dan **FP16**.
  - **Ambang Kelulusan Kuantisasi**:
    - Ukuran artefak ONNX produksi **`< 8 MB`**,
    - **Top-1 Frame Agreement `>= 96%`** terhadap inferensi PyTorch FP32,
    - Degradasi akurasi **`ΔMajMin < 1,0` poin persentase**.
  - Publikasi bobot Jalur B (`MIT`/`Apache-2.0`) ke **Zona 5 (`Jamaludinnnnm/fretcraft-onnx` HF Public CDN)** dan artefak Jalur A (`CC BY-NC-SA 4.0`) ke repositori Hugging Face **terpisah**, lalu pin URL CDN menggunakan **commit-hash penuh** dan digest SHA-256 ke `shared/LOCKS.json`.
- **Exit Gate**: Seluruh ambang ukuran/paritas ONNX lulus; commit-hash & SHA-256 HF CDN terkunci.

---

### Tahap 06 — Web Studio, Playwright & Pengujian Perangkat Nyata
- **Lingkup Arsitektur Web**:
  - Aplikasi web (`pnpm`) menggunakan WASM `fretcraft-core` + `onnxruntime-web` di dalam **Dedicated Module Worker** (`numThreads = 1`, `proxy = false`), **COOP/COEP mati default**, dan `getUserMedia` raw audio (`echoCancellation/noiseSuppression/autoGainControl = false`).
  - Caching model berbasis **Cache API + verifikasi integritas SHA-256** terhadap `shared/LOCKS.json`.
  - **Antarmuka Lengkap (Glass-Clay terang `#F4F6FB`, dwibahasa ID/EN)**:
    - **VU meter** level input real-time,
    - **Live Tuner / Detune badge** (deviasi cent dari `tuning.rs`),
    - **Confidence & Top-2 chord hint** (stream tentatif vs committed),
    - **Waveform + chord timeline + A-B loop slowdown** untuk mode analisis berkas,
    - Visualisasi fretboard interaktif (5 tuning, profil Pemula/Menengah-Mahir, Smart Auto-Capo `0..7`),
    - **Ekspor anotasi `.lab` / `.json` / `.txt`**,
    - Halaman **`/credits`** yang menampilkan seluruh atribusi lisensi korpus & pustaka sesuai `AUDIT.md`.
- **Verifikasi Kinerja & Perangkat**:
  - **`RTF < 0,10x`** (*Real-Time Factor*).
  - Pengukuran **`latency_e2e_ms` empiris** melalui *fake media stream* berisi onset akor sintetis dengan target **Desktop `< 250 ms`**.
  - Pengujian **Playwright** (termasuk profil **Mobile 4x CPU throttle**).
  - Pengujian **perangkat nyata**: **Android low-end (Chrome)** dan **iOS Safari `>= 16.4`**.
  - Audit batas **Cloudflare Pages (`< 25 MiB` per berkas)** pada `web/dist/`.
- **Exit Gate**: Seluruh uji Playwright, target RTF/latensi, perangkat nyata Android+iOS, dan audit `< 25 MiB` lulus.

---

### Tahap 06.5 — User Study Within-Subject AB/BA (`N = 30–36`)
- **Lingkup & Desain Eksperimen**:
  - Studi pengguna ***Within-Subject* berdesain *counterbalanced* AB/BA** dengan **`N = 30–36` partisipan** (gitaris pemula hingga mahir) pada aplikasi Web Studio produksi.
  - **Etika Penelitian**: Pengajuan dan perolehan **izin KEP (Komisi Etik Penelitian)** serta formulir ***Informed Consent*** tertulis sebelum pengambilan data partisipan.
  - **Instrumen & Metrik Evaluasi Baku**:
    1. **SUS (*System Usability Scale*) Bahasa Indonesia** (adaptasi **Sharfina & Santoso, 2016**) dengan target kelulusan **`>= 78,9`**,
    2. **Raw NASA-TLX** untuk pengukuran beban kerja kognitif & operasional,
    3. **Telemetri ergonomi** & tingkat keberhasilan tugas (latensi pemilihan voicing, jumlah koreksi fingering, pemanfaatan Smart Auto-Capo).
  - **Analisis Statistik Formal**: Uji normalitas **Shapiro-Wilk**, uji perbandingan berpasangan **Wilcoxon signed-rank** (atau paired t-test bila normal), disertai koreksi perbandingan berganda **Holm-Bonferroni**; seluruh keluaran tersimpan ke `docs/paper/{logs,tables,figs}/`.
- **Exit Gate**: Izin KEP & *Informed Consent* terdokumentasi, data teranonimisasi lengkap (`N = 30–36`), skor SUS Indonesia `>= 78,9`, Raw NASA-TLX, telemetri ergonomi, serta analisis Shapiro-Wilk/Wilcoxon + Holm-Bonferroni terverifikasi.

---

### Tahap 07 — Naskah Jurnal SINTA 2 / SINTA 1 & Verifikasi DOI Crossref
- **Lingkup**:
  - Penyusunan naskah jurnal ilmiah lengkap (target publikasi **SINTA 2 / SINTA 1**) di `docs/paper/` yang **dihasilkan secara reprodusibel dari artefak JSON/CSV** (log eksperimen, tabel ablasi, kurva Pareto, hasil kuantisasi ONNX, metrik Web/perangkat nyata, serta hasil User Study `N = 30–36`).
  - **Verifikasi Bibliografi 100%**: Setiap sitasi dan DOI divalidasi langsung terhadap API **Crossref** (nol referensi fabrikasi atau DOI rusak).
- **Exit Gate**: Manuskrip siap kirim, seluruh angka/tabel/gambar bereprodusibilitas penuh dari artefak JSON/CSV di `docs/paper/`, dan 100% DOI lolos verifikasi Crossref.
