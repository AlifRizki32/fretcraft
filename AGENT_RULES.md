# AGENT_RULES.md — Kontrak Tata Kelola & Spesifikasi Terkunci FretCraft v1.2

Dokumen ini adalah hukum teknis mutlak bagi seluruh agen AI, skrip otomasi, dan kontributor pada repositori **FretCraft v1.2**. Setiap pelanggaran terhadap aturan di bawah ini wajib ditolak pada review kode maupun gerbang verifikasi otomatis.

---

## 1. Prinsip Arsitektur Inti Tunggal (Single Rust Core & Zero Duplication)
- **Satu Sumber Kebenaran (`crates/fretcraft-core`)**: Seluruh logika pemrosesan sinyal (`resample.rs`, `cqt.rs`, `stream.rs`), pelacakan tuning (`tuning.rs`), dekoder temporal (`viterbi.rs`), dan generator voicing (`voicing.rs`) **wajib** hidup di satu crate Rust tunggal `crates/fretcraft-core`.
- **Target Kompilasi Ganda**:
  - **PyO3 / `maturin`**: Menghasilkan modul Python native untuk prapemrosesan korpus, pelatihan, ablasi, dan evaluasi metrik `mir_eval`.
  - **WASM / `wasm-pack` (`wasm32-unknown-unknown`)**: Menghasilkan paket WebAssembly untuk runtime browser sisi klien.
- **Larangan Duplikasi**: Dilarang keras menulis ulang implementasi CQT, filter IIR, Viterbi/HSMM, atau voicing DP secara terpisah di Python maupun TypeScript/JavaScript. Uji paritas numerik lintas target (Rust native ↔ PyO3 ↔ WASM) adalah syarat mutlak lolos Tahap 01B.
- **Resampler Resmi**: Resampling wajib menggunakan crate Rust `rubato` (`MIT OR Apache-2.0`) dengan panjang sinc **`sinc_len = 64`**.

---

## 2. Frontend DSP & Matriks Ablasi Jendela Kausal
- **CQT 6 Oktaf (`D2–C#8`)**:
  - Total **`144` bin** pada resolusi **`24` bins per octave (`bpo`)**, dengan jarak langkah **`hop = 1024`** sampel.
- **Desimasi Lintas Oktaf**:
  - Menggunakan **Polyphase Half-Band IIR orde-7** dengan atenuasi stopband minimal **`80 dB`**.
  - Penyelarasan antar-oktaf **wajib** memakai **Synced Ring-Buffer** lintas oktaf agar frame dari seluruh 6 oktaf selaras waktu secara kausal pada setiap hop.
- **Ablasi Jendela Kausal Asimetris**:
  - Keempat varian berikut wajib diimplementasikan dan diadu dalam eksperimen ablasi Tahap 03:
    1. `Symmetric Hann` (baseline)
    2. `Asymmetric Dual-Hann`
    3. `Causal Gammatone`
    4. `Hybrid Asym-VQT` dengan parameter **`gamma = 2 Hz`**
  - **LARANGAN MUTLAK**: Variabel-Q Transform (`VQT`) dengan **`gamma >= 3 Hz`** **DILARANG KERAS** karena memperlebar bandwidth filter oktaf rendah secara berlebihan dan merusak pemisahan semitone pada rentang dasar gitar (`D2–E3`).
- **Keluaran Fitur Mentah (`log1p`)**:
  - Frontend Rust **wajib** mengeluarkan kompresi magnitudo **`log1p`** mentah **sebelum** normalisasi statistik (mean/std per-fold) agar bebas dari *data leakage* saat validasi silang.

---

## 3. Pelacakan Tuning & Kompensasi Pergeseran (`tuning.rs`)
- Estimasi deviasi penyeteman gitar (ref `A4 = 440 Hz` dalam satuan sen/bin) **wajib** menggunakan **statistik sirkular terbobot**:
  - Pita frekuensi aktif: **`< 1,2 kHz`**.
  - Penghalusan temporal: Exponential Moving Average (EMA) dengan waktu paruh **`T_half = 2,0 s`**.
  - Gerbang kepercayaan (*confidence gate*): hanya memperbarui estimasi aktif apabila resultan vektor sirkular **`|z| > 0,55`**.
- **Kompensasi Pergeseran Fraksional**: Menggeser kisi CQT secara fraksional menggunakan interpolasi **Lanczos-3 6-tap**.

---

## 4. Dekoder Temporal & Kosakata Akor (`viterbi.rs`)
- **Ruang State Terfaktorisasi (133 State + Bass)**:
  - **`133` state utama**: **`12` Root × `11` Quality + `1` state `N` (No-Chord)**.
  - Ditambah head **Bass terkondisi** (untuk *slash chord* / inversi akor).
- **Mode Live (Real-Time Streaming)**:
  - Jalur ganda: **Forward Filtering** untuk keluaran *tentatif* berlatensi minimal + **Fixed-Lag Viterbi** untuk keluaran *committed* yang stabil terhadap noise transien.
- **Mode File (Analisis Offline / Full-Track)**:
  - Menggunakan **HSMM (*Hidden Semi-Markov Model*)** dengan durasi eksplisit maksimum **`D_max = 64` frame** dan **ekor geometrik `p_tail`** untuk segmen akor berdurasi panjang.

---

## 5. Generator Voicing Algoritmik & Smart Auto-Capo (`voicing.rs`)
- **Multi-Tuning Terdukung**: Generator algoritmik wajib mendukung 5 penyeteman:
  1. `EADGBE` (Standard)
  2. `Drop-D` (`DADGBE`)
  3. `Eb Standard` (`Eb Ab Db Gb Bb Eb`)
  4. `DADGAD`
  5. `Open G` (`DGDGBD`)
- **Anchor Open-Chord**: Menggunakan `tombatossals/chords-db` (`MIT`) khusus sebagai **anchor open-chord pada tuning `EADGBE`**, dikombinasikan dengan generator algoritmik untuk seluruh tuning dan posisi leher.
- **Fungsi Biaya Ergonomi Fisik**:
  - Jarak fisik jari dihitung dalam **milimeter logaritmik** berdasarkan panjang skala standar **`648 mm`**: $x(f) = 648 \cdot (1 - 2^{-f/12})$.
  - Menambahkan penalti kontinuitas tangan **RHC** (*Reach/Register Hand Continuity*).
  - **Guard Keras EADGBE**: **Dilarang keras** menghasilkan fingering yang menggabungkan **senar terbuka (*open-string*) + fret `> 4`** pada tuning `EADGBE` (mencegah peregangan mustahil secara anatomi).
- **Dua Profil Dynamic Programming (DP) Lintas Progresi**:
  - **Profil Menengah / Mahir**: **Sum-Cost DP** (meminimalkan total biaya transisi dan posisi).
  - **Profil Pemula**: **Hybrid Sum + Bottleneck/Minimax DP** (meminimalkan total biaya sekaligus membatasi lonjakan transisi terburuk).
- **Smart Auto-Capo**:
  - Pencarian posisi capo **`0..7`** dengan **regularisasi penalti tambahan untuk `c > 5`** agar tidak memilih capo tinggi kecuali pengurangan kesukaran fingering signifikan.

---

## 6. Model Neural `FretCraftNet-Tiny` & Kuantisasi
- **Anggaran Kapasitas**: **`~1,16M` parameter** dengan ruang pencarian arsitektur **`W ∈ {32, 44}`** dan **`L_a ∈ {1, 2, 3}`**.
- **Format Kuantisasi Resmi**:
  - Produksi browser: **`MatMul`-only INT8** dengan batas ukuran keras **`< 8 MB`**.
  - Referensi / akselerasi presisi tinggi: **FP16**.
- Seluruh lapisan non-`MatMul` sensitif (normalisasi, proyeksi awal, head probabilitas) dipertahankan pada presisi tinggi guna menjaga akurasi kalibrasi Viterbi/HSMM.

---

## 7. Tata Kelola Lisensi Dual-Track (Mutlak — Jalur A vs Jalur B)
Proyek FretCraft memisahkan secara tegas dua jalur kepatuhan lisensi berdasarkan provenance data dan teacher model (lihat detail audit di [`docs/licenses/AUDIT.md`](docs/licenses/AUDIT.md)):

| Aspek | Jalur A — Akademik / Riset | Jalur B — Cleanroom Produksi |
|---|---|---|
| **Tujuan** | Eksperimen paper, benchmark teacher distillation | Rilis produk web komersial/open-source permisif |
| **Teacher Distillation** | Diizinkan menggunakan `BTC-ISMIR19` | **DILARANG KERAS** |
| **Data Latih** | Korpus HIJAU + AMBER sesuai aturan filter | **100% dataset berstatus HIJAU** (atau AMBER yang lolos filter cleanroom terverifikasi) |
| **Lisensi Bobot Turunan** | **`CC BY-NC-SA 4.0`** | **`MIT` / `Apache-2.0`** |
| **Isolasi Repositori** | Terpisah total pada artefak & repo Hugging Face | Terpisah total; haram tercemar bobot/pseudo-label Jalur A |

- **Alat Offline GPL-3.0 (`spotify/pedalboard`)**: Hanya boleh dijalankan sebagai skrip augmentasi audio offline terpisah di Tahap 02. **Dilarang keras** mengimpor, menautkan, atau membundelnya ke `crates/fretcraft-core`, binding PyO3 runtime, WASM, ataupun repositori distribusi web.
- **Daftar Hitam Mutlak (Dilarang Masuk ke Jalur Mana Pun)**: Spotify Basic Pitch, IDMT-SMT-Guitar, IDMT-SMT-Chords, bobot ChordMini, DEMAND, Zenodo ID `7791968`, MUSDB18/MUSDB18-HQ, MoisesDB, MedleyDB, MIT IR Survey (`Audio.zip`), serta bulk scraping TONE3000.

---

## 8. Kontrak Terkunci (`shared/LOCKS.json`) & Tata Kelola RFC
- Seluruh konstanta lintas komponen (DSP, `tuning.rs`, `stream.rs`, `viterbi.rs`, `voicing.rs`, skema tensor ONNX, Golden Vectors v2, manifest split, dan statistik normalisasi) dikunci bertahap dengan digest **SHA-256** di [`shared/LOCKS.json`](shared/LOCKS.json):
  - **Tahap 01B**: Mengunci Golden Vectors v2, Baseline PCP (`baseline_pcp.csv`), dan kontrak inti melalui `RFC-0001`.
  - **Tahap 02**: Melengkapi kunci penuh `chord_vocab.json`, `split_manifest.json`, `norm_stats.json`, dan `audit_gate.py`.
- Setelah `shared/LOCKS.json` terkunci, segala perubahan kontrak **wajib** diajukan melalui dokumen **RFC** di `docs/decisions/RFC-XXXX-<slug>.md` dan disetujui sebelum mengubah kode inti.

---

## 9. Arsitektur Web, UI/UX & Deployment
- **Runtime Inferensi**: ONNX Runtime Web berjalan pada **Dedicated Module Worker** dengan konfigurasi wajib **`numThreads = 1`** dan **`proxy = false`**.
- **Header Keamanan Browser**: **`COOP/COEP` MATI secara default** (aplikasi tidak boleh bergantung pada `SharedArrayBuffer` ataupun isolasi lintas-asal).
- **Akuisisi Audio Mikrofon**: `navigator.mediaDevices.getUserMedia` wajib meminta audio mentah tanpa pemrosesan browser:
  - `echoCancellation: false`
  - `noiseSuppression: false`
  - `autoGainControl: false`
- **Desain UI/UX**: Gaya **Glass-Clay terang** dengan warna latar kanvas utama **`#F4F6FB`**, mendukung pergantian bahasa **ID / EN** (*Bahasa Indonesia & English*).
- **Deployment & Hosting**:
  - Aplikasi Web & WASM di-deploy ke **Cloudflare Pages** dengan batas keras ukuran berkas **`< 25 MiB` per berkas**.
  - Bobot ONNX (`MatMul`-only INT8 `< 8 MB` & FP16) di-host di **Hugging Face CDN** dan wajib di-pin menggunakan **commit-hash** penuh (dilarang merujuk ke tag bergerak seperti `main` atau `latest`).

---

## 10. Keamanan Rahasia & Disiplin Git (Mutlak)
- Kredensial sistem (`HF_TOKEN`, `KAGGLE_API_TOKEN`) hanya boleh dibaca dari environment variable lokal pada saat eksekusi.
- **Dilarang keras** mencetak nilai token ke stdout/stderr/log, menyimpannya ke berkas repositori, atau membuat berkas `.env` yang tidak diabaikan `.gitignore`.
- Sebelum setiap `git commit` dan `git push origin main`, wajib memverifikasi bahwa tidak ada berkas rahasia (`.env*`, `kaggle.json`, `*secret*`, `*token*`), pola token aktif, maupun biner besar (`.wav`, `.mp3`, `.sf2`, `.sf3`, `.sfz`, `.onnx`, `.pt`, `.pth`, `.bin`, `.ckpt`) yang ikut di-stage.

---

## 11. Arsitektur 5 Zona Penyimpanan Rp 0 & Kebijakan Zero-Local-Dataset (Mutlak — `RFC-0003`)
- **Zona 1 — Laptop Lokal (0 GB Dataset)**: DILARANG KERAS mengunduh korpus audio mentah, RIR, noise, SoundFont (`.sf2`/`.sf3`/`.sfz`), arsip dataset, maupun fitur besar di laptop lokal. Laptop lokal HANYA menyimpan kode sumber, kontrak terkunci, Golden Vectors (`< 5 MB`), artefak `docs/paper/` (JSON/CSV/grafik 300 DPI `< 10 MB`), dry-run sintetis lokal, dan ekspor ONNX (`~4,6 MB` FP32 / `< 8 MB` INT8).
- **Zona 2 — GitHub (`AlifRizki32/fretcraft`)**: Menyimpan kode sumber, RFC (`docs/decisions/`), kontrak `shared/LOCKS.json`, skrip orkestrasi `train/kaggle/`, dan laporan `docs/paper/` (bebas secret & biner dataset).
- **Zona 3 — Kaggle Cloud Persisten (Thin Runner + `kernel_sources`)**:
  - `johndoee32/fretcraft-code-bundle`: Kaggle Dataset kode tipis (`< 2 MB`) + `kaggle_stage_mode.txt`.
  - `johndoee32/fretcraft-02a-ingest`: Kaggle CPU Kernel Output persisten (`~3,1 GB` shard `curated_pcm_f32.bin` 22,05 kHz hasil `resample.rs` + `curated_index.json` + `annotations.tar.gz`), diunduh **1x** lalu di-mount via `kernel_sources` ke seluruh kernel hilir tanpa unduh ulang Zenodo/HF.
  - `johndoee32/fretcraft-cpu-runner`: Thin Runner + Dispatcher (`02A_ANALYZE`, `02B_SHARDS`) dengan `enable_gpu: false` agar kuota GPU T4 gratis (`30` jam/minggu) utuh 100% untuk Tahap 04 & 04.5.
  - `johndoee32/fretcraft-02b-shards`: Shard fitur CQT `FP16` `log1p` mentah (`<= 4 GB`) + sintesis SFZ/SF3 & augmentasi offline (`sfizz`, `fluidsynth`, `fpcalc`, `spotify/pedalboard` dipasang langsung di Linux Kaggle).
- **Zona 4 — HF Private (`Jamaludinnnnm/fretcraft-checkpoints`)**: *Auto-backup* & *auto-resume* Tahap 04 (`fretcraft_pipeline_state.json`, `best_ckpt.safetensors`, `metrics.jsonl`, `audit_report.json`) dengan **safe-stop `675` menit** menggunakan Kaggle Secret `HF_TOKEN`.
- **Zona 5 — HF Public CDN**: `Jamaludinnnnm/fretcraft-onnx` untuk bobot produksi Jalur B Cleanroom (`MIT`/`Apache-2.0`) serta repositori terpisah untuk Jalur A (`CC BY-NC-SA 4.0`), dipin menggunakan commit-hash penuh.
- **Aturan Kurasi & Dedupe (`RFC-0003`)**: `EGFxSet` (monofonik 1-nada tanpa label akor) dieksklusi dari `split_manifest` ACR; `EGSet12` diaudit `.gp`/`.jams` (`p3_note_midi_aux` bila tanpa label akor eksplisit, dengan `severyn-k/isolated-guitar-chords` bersih sebagai P3 zero-shot akor primer); near-duplicate `fpcalc` wajib sadar-hening (`< -45 dBFS` dimasking, `min_overlap >= 32`, `coverage >= 0.50`, `max_ber <= 0.10`) dengan karantina otomatis `train_aux`.

---

## 12. Protokol Wajib *Pre-Cloud Finishing Gate* & Larangan Mutlak `kaggle kernels push` Pasca-Secret
Untuk mencegah kegagalan setelah antrean panjang GPU Cloud (`T4x2`), aturan berikut bersifat **wajib mutlak** sebelum mengunggah kode apa pun ke Kaggle Cloud:
1. **LARANGAN MUTLAK `kaggle kernels push` pada `johndoee32/fretcraft-gpu-trainer` Pasca-Pemasangan Secret**:
   - CLI `kaggle kernels push` secara arsitektural **menghapus ikatan Kaggle Web UI User Secrets (`Add-ons > Secrets > HF_TOKEN`)** karena payload CLI tidak memuat asosiasi secret.
   - Begitu Thin Runner (`runner_entry.py`), akselerator **`GPU T4 x2`**, dan secret **`HF_TOKEN`** telah terpasang di Kaggle Web UI, **DILARANG KERAS** menjalankan `kaggle kernels push` lagi terhadap `train/kaggle/gpu_trainer/`.
   - Seluruh pembaruan logika, perbaikan bug, dan pergantian mode (`kaggle_stage_mode.txt`) **WAJIB 100%** disalurkan melalui pembaruan dataset **`johndoee32/fretcraft-code-bundle`** (`build_code_bundle.py`), lalu dijalankan dari **Kaggle Web UI (`Save Version -> Save & Run All`)**.
2. **Wajib Lolos *Automated Pre-Cloud Finishing Gate* (`scripts/pre_cloud_finishing_gate.py`)**:
   - Skrip `train/kaggle/build_code_bundle.py` **wajib** menjalankan `scripts/pre_cloud_finishing_gate.py` secara otomatis dan menolak upload jika salah satu pemeriksaan gagal:
     * **Audit Sintaks & Impor Dinamis + Impor Kanonik**: Kompilasi AST/bytecode bersih pada seluruh modul `python/`, `train/`, `scripts/`, dan `tests/`, melarang AST *bare local import* (mis. `from audit_gate` tanpa prefiks `train.*`/`python.*`) di modul runtime aktif `train/`, serta wajib memanggil `importlib.invalidate_caches()` setelah instalasi wheel runtime (`fretcraft_core`) di proses induk.
     * **Keamanan `/dev/shm` & Multiprocessing Linux Container**: Pada mode `preload_ram=True` + `gpu_augment=True`, `DataLoader` **wajib** memakai *vectorized batch gathering* (`__getitems__`) dengan **`num_workers = 0`** agar bebas dari *deadlock* `fork()` pasca-inisialisasi CUDA maupun crash kehabisan `/dev/shm` (`Bus error`).
     * **Ketahanan Balapan Multi-GPU ke Hugging Face Hub (`412 Precondition Failed`)**: Upload paralel dari 2 proses GPU (`cuda:0` & `cuda:1`) ke repo HF Private yang sama **wajib** memakai *staggered jitter* + *exponential backoff retry* (`>= 5` percobaan) dan tidak boleh mematikan proses training bila terjadi gangguan jaringan transien di tengah epoch.
     * **Simulasi Subproses `T4x2` End-to-End Nyata di Environment Bersih**: Menjalankan simulasi 2 subproses paralel (`force_parallel_subprocesses=True`) dari `dispatch_gpu.py` termasuk subproses anak terisolasi dengan `PYTHONPATH=<bundle_dir>` bersih (meniru lingkungan `runner_entry.py` Kaggle tanpa `train/eval` di `sys.path`) hingga menghasilkan seluruh artefak JSON/CSV target dengan `0` berkas `.safetensors`/`.pt` di direktori output publik (`/kaggle/working/`).
     * **Verifikasi Kontrak & Keamanan**: `scripts/verify_locks.py` (`LOCKS_VERIFIED=True`), ukuran bundle `< 2048 KB`, dan `0` kebocoran token/dataset lokal.
