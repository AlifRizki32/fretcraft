# RFC-0001: Kontrak Inti DSP, Dekoder, Voicing & Paritas Lintas-Runtime (Tahap 01B)

- **Status**: Disahkan (`Tahap 01B`)
- **Tanggal**: `2026-12-05`
- **Berkas Kunci Terkait**: [`shared/LOCKS.json`](../../shared/LOCKS.json) · [`scripts/verify_locks.py`](../../scripts/verify_locks.py)

---

## 1. Konteks & Keputusan Arsitektural Terkunci

RFC ini mengesahkan kontrak teknis final untuk inti tunggal Rust (`crates/fretcraft-core`) beserta dua binding resminya (`crates/fretcraft-py` via PyO3 + `maturin` dan `crates/fretcraft-wasm` via `wasm-bindgen` + `wasm-pack`) pada gerbang **Tahap 01B**.

### 1.1 Resampling (`resample.rs`)
- Pustaka resmi: **`rubato` `v0.16.2`** (`MIT`, `default-features = false`) menggunakan `SincFixedIn<f32>` dengan **`sinc_len = 64`**, `f_cutoff = 0.95`, `oversampling_factor = 128`, interpolasi kubik, jendela `BlackmanHarris2`.
- Alasan pemilihan `0.16.2`: mempertahankan API sinkron `SincFixedIn` berlatensi deterministik dan bebas dependensi FFT/std kompleks pada target `wasm32-unknown-unknown`, dengan flush yang memotong padding ekor ke panjang proyeksi `(rem * 22050 / input_sr).round()`.

### 1.2 CQT 6 Oktaf, HIIR Orde-7 & Synced Ring-Buffer (`cqt.rs`, `stream.rs`)
- Parameter kanonis: laju kerja **`22.050 Hz` mono**, **`hop = 1024`** (`~46,44 ms`), **6 oktaf (`D2–C#8`)**, **`bin-0 = D2 (73,41619197935188 Hz)`**, **`24` bin/oktaf** = **`144` bin**, dievaluasi dengan **`6× FFT 512`** (`rustfft`).
- Dekimasi lintas oktaf: **Polyphase Half-Band IIR (HIIR) orde-7** 2-jalur *allpass/elliptic* dengan koefisien terverifikasi **`rs = 82,0 dB`** stopband (`A0 = [0.07600037663391893, 0.6979260718831183]`, `A1 = [0.3010409523198716]`, ripple passband `< 1e-4 dB` hingga `0,25 × Nyquist`) serta **Synced Ring-Buffer** yang menyelaraskan puncak jendela keenam oktaf ke stempel waktu native Oct-0 (`stage_delay = 3,0739` sampel).
- Empat varian jendela kausal untuk ablasi Tahap 03–04.5:
  1. `SymHann` (baseline v1.1)
  2. `AsymDualHann(rho = 0.20)`
  3. `CausalGammatone(m = 4, p = 0.20)`
  4. `HybridAsymVqt(gamma_hz = 2.0, rho = 0.25)` — dengan penolakan keras (`InvalidVqtGamma`) untuk **`gamma_hz >= 3.0 Hz`**.
- Output fitur frontend: **`log1p` mentah** tanpa normalisasi per-fold di dalam inti Rust.
- `stream.rs`: state filter HIIR persisten + fase dekimasi `mod 2` + FIFO resampler memastikan paritas chunk acak `1..4096` sampel (termasuk blok kecil `58..61` sampel) identik dengan pemrosesan batch.

### 1.3 Pelacakan Tuning & Kompensasi Lanczos-3 (`tuning.rs`)
- Estimasi deviasi tuning (`±50` cent) pada pita **`< 1,2 kHz`** (`max_bin = 96`) memakai statistik sirkular terbobot dengan **interpolasi parabolik pada log-magnitudo alami `ln(|X|)`** (menghilangkan bias kurvatura `log1p` pada deviasi `±25..±40` cent), EMA **`T_half = 2,0 s`**, gerbang kepercayaan **`|z| > 0,55`**, dan gerbang *spectral flux* rendah.
- Kompensasi pergeseran sub-bin menggunakan kernel **Lanczos-3 Windowed-Sinc (6-tap)** secara langsung pada **magnitudo linier CQT sebelum `log1p`** dengan clamping non-negatif (`>= 0.0`).

### 1.4 Dekoder Temporal 133-State (`viterbi.rs`)
- Ruang keadaan: **`133` state terfaktorisasi (`12 Root × 11 Quality + N`)** + head **Bass terkondisi (`13` kelas)** dengan prior harmonik.
- Mode Live: *forward filtering* (tentatif + Top-2 hint) + *fixed-lag Viterbi* (`L_v ∈ {0, 1, 2, 4, 8}`, committed) + *boundary-gated self-transition*.
- Mode File: **Factored HSMM** $O(T(S^2 + S D_{\max}))$, **`D_max = 64`** frame + **ekor geometrik eksak (`p_tail = 0.92`)** untuk durasi `d > 64`.

### 1.5 Generator Voicing & Kinerja Release (`voicing.rs`)
- Mendukung 5 tuning (`EADGBE`, `Drop-D`, `Eb Standard`, `DADGAD`, `Open G`), skema anchor `tombatossals/chords-db`, biaya milimeter logaritmik (`648 mm`, tabel LUT `FRET_MM_LUT`), barre full/partial, kelemahan jari, RHC, guard keras anti `open-string + fret > 4` di `EADGBE`, Sum-Cost DP, Hybrid Sum+Minimax DP, `LiveVoicingTracker`, dan Smart Auto-Capo `0..7` (regularisasi `c > 5`).
- Optimasi performa `--release` (`bench_voicing.rs`, progresi 100 segmen × capo `0..=7`): memoization kandidat `Arc<Vec<Voicing>>` berkunci `(state, bass, tuning, capo, profile)`, lookup tunggal per progresi, LUT `FRET_MM_LUT`, serta buffer DP datar memangkas latensi:
  - `IntermediateAdvanced`: `396.865 ms` cold / `502.894 ms` warm → **`351.406 ms` cold / `13.106 ms` warm** (`~38×` lebih cepat pada cache hangat, `~1,6 ms` per capaian capo).
  - `Beginner`: `2677.816 ms` cold / `2568.549 ms` warm → **`329.395 ms` cold / `23.604 ms` warm** (`~109×` lebih cepat).

---

## 2. Verifikasi 300 Golden Vectors v2 Lintas-Runtime

Seluruh 300 vektor deterministik di [`shared/golden_vectors/`](../../shared/golden_vectors/) (`200` batch + `50` stream + `20` resample + `30` decoder) diuji serentak terhadap **Rust Native**, **Python PyO3 (`fretcraft_core`)**, dan **Node.js WASM (`fretcraft-wasm` `--target nodejs --release`)**:

| Kategori | Jumlah Vektor | Syarat Gerbang | Rust Native | Python PyO3 | Node.js WASM |
|---|---|---|---|---|---|
| `gv_batch.json` | 200 | `max_abs_diff < 1e-4` | `3.815e-6` | `4.229e-6` | `4.229e-6` |
| `gv_stream.json` | 50 | `max_abs_diff < 1e-4` | `1.907e-6` | `2.297e-6` | `2.297e-6` |
| `gv_resample.json` | 20 | `max_abs_diff < 1e-4` | `5.066e-7` | `5.066e-7` | `5.595e-7` |
| `gv_decoder.json` | 30 | Exact Match `100%` | `30 / 30` | `30 / 30` | `30 / 30` |

---

## 3. Penjadwalan Baseline PCP (`baseline_pcp.csv`)

- Skrip baseline klasik [`python/pcp_baseline.py`](../../python/pcp_baseline.py) (Krumhansl-Schmuckler PCP + CQT PyO3 + HSMM `viterbi.rs`) telah diimplementasikan dan lulus uji unit sintetis pada Tahap 01B.
- Sesuai aturan batas sesi dan tata kelola riset, **eksekusi resmi `docs/paper/tables/baseline_pcp.csv` pada protokol P1 GuitarSet dijadwalkan di awal Tahap 02** segera setelah korpus GuitarSet diunduh dan `shared/split_manifest.json` terkunci pada `shared/LOCKS.json` tahap penuh.
