# FretCraft v1.2 — Blueprint Arsitektur & Spesifikasi Riset

> **Status**: Konsolidasi Final v1.2 (Tahap 00)  
> **Tata Kelola Terkait**: [`AGENT_RULES.md`](../AGENT_RULES.md) · [`docs/02_PLAN_v1.2.md`](02_PLAN_v1.2.md) · [`docs/licenses/AUDIT.md`](licenses/AUDIT.md)

---

## 1. Ringkasan Eksekutif & Evolusi v1.1 → v1.2

**FretCraft v1.2** adalah sistem pengenalan akor gitar *real-time* & *offline* sekaligus generator *voicing* fretboard ergonomis yang berjalan secara lokal di peramban (WebAssembly + ONNX Runtime Web) dan di pipeline pelatihan Python melalui satu inti Rust tunggal.

Perubahan arsitektural kunci dari v1.1 ke v1.2 berdasarkan temuan riset dan audit hukum primer:
1. **Satu Rust Core (`crates/fretcraft-core`)**: Mengeliminasi *training-serving skew* antara prapemrosesan Python (PyO3/`maturin`) dan inferensi browser (`wasm-pack`). Tidak ada logika DSP, Viterbi, atau voicing yang ditulis ulang di Python/TS.
2. **Desimasi IIR Orde-7 + Synced Ring-Buffer**: Menggantikan rantai FIR panjang dengan Polyphase Half-Band IIR orde-7 (`80 dB` stopband) + Synced Ring-Buffer lintas 6 oktaf untuk menjamin keselarasan fase/waktu antar oktaf secara kausal dan latensi rendah.
3. **Pelarangan VQT `gamma >= 3 Hz` & Ablasi 4 Jendela Kausal**: Pada gitar (`D2 = 73,42 Hz`), `gamma >= 3 Hz` melebarkan bandwidth filter rendah hingga mengaburkan semitone tetangga. v1.2 mengunci ablasi antara `Symmetric Hann`, `Asymmetric Dual-Hann`, `Causal Gammatone`, dan `Hybrid Asym-VQT (gamma = 2 Hz)` dengan keluaran `log1p` mentah pra-normalisasi.
4. **Dual-Track License Governance & Audit Primer Ketat**:
   - Memisahkan **Jalur A (Akademik, distilasi `BTC-ISMIR19`, `CC BY-NC-SA 4.0`)** dari **Jalur B (Cleanroom Produksi, 100% dataset HIJAU/terfilter, `MIT/Apache-2.0`)**.
   - Menghapus **DEMAND** (`CC BY-SA 3.0` + konflik metadata) dan **MIT IR Survey `Audio.zip`** (tidak memuat berkas lisensi apa pun -> *All Rights Reserved*), menggantinya dengan **MUSAN** (`SLR17`), **FSD50K (subset CC0)**, **PaRIRset (`d1/d2/d3` CC0)**, **AIR v1.4 (`MIT`)**, dan **OpenSLR SLR28 (`Apache-2.0`)**.
   - Memperbaiki ID keliru Zenodo `7791968` (software geofisika `gsynth`) dan memblokir korpus/bobot berisiko (`Basic Pitch`, `IDMT-SMT-Guitar/Chords`, bobot `ChordMini`, `MUSDB18`, `MoisesDB`, `MedleyDB`, scraping `TONE3000`).
5. **Kuantisasi Presisi Terarah**: Mengganti kuantisasi penuh agresif dengan **`MatMul`-only INT8 (`< 8 MB`)** + opsi **FP16** agar probabilitas emisi Viterbi/HSMM tetap terkalibrasi.

---

## 2. Arsitektur Sistem End-to-End

```text
[Mic getUserMedia (AEC/NS/AGC=false)] / [Audio File]
                      │
                      ▼
        crates/fretcraft-core :: resample.rs
           (rubato SincFixedIn, sinc_len = 64; 48k/44.1k -> 22.05k)
                      │
                      ▼
        crates/fretcraft-core :: cqt.rs + stream.rs
   6-Octave D2–C#8 (144 bins, 24 bpo, hop = 1024, 6x FFT 512)
   Polyphase Half-Band IIR-7 (80 dB) + Synced Ring-Buffer
   Causal Window (SymHann / DualHann rho=0.20 / Gammatone m=4,p=0.20 / Asym-VQT g=2Hz,rho=0.25)
                      │
                      ▼
        crates/fretcraft-core :: tuning.rs
   Weighted Circular Stats on Parabolic Log-CQT Peaks (< 1.2 kHz, EMA T_half=2.0s, |z|>0.55, low flux)
   + Lanczos-3 6-Tap Shift on Linear CQT Magnitude (clamped >= 0) -> Raw log1p Features
        (per-fold stats applied outside core)
                      │
                      ▼
   Dedicated Module Worker (numThreads=1, proxy=false, COOP/COEP=OFF)
        FretCraftNet-Tiny (ONNX MatMul-INT8 <8MB / FP16)
      Heads: 133 Chord States (12x11+N) + Conditional Bass (13) + Boundary
                      │
                      ▼
        crates/fretcraft-core :: viterbi.rs
   Live: Forward Filtering (Tentative) + Fixed-Lag Viterbi (L_v in {0,1,2,4,8}) + Boundary Gate
   File: Factored HSMM (D_max = 64 frames + geometric tail p_tail)
                      │
                      ▼
        crates/fretcraft-core :: voicing.rs
   5 Tunings (EADGBE, Drop-D, Eb, DADGAD, Open G) + chords-db Anchor
   Log-mm Cost (648mm) + RHC + Anti (Open+Fret>4) + Auto-Capo 0..7 (reg c>5)
   DP Profiles: Sum-Cost (Int/Adv), Hybrid Sum+Minimax (Beginner), & Causal Live Mic
                      │
                      ▼
      Web UI (Glass-Clay Light #F4F6FB, Bilingual ID/EN, Cloudflare Pages)
```

---

## 3. Spesifikasi DSP & Frontend (`crates/fretcraft-core`)

### 3.1 Resampling (`rubato`)
- Menggunakan crate Rust `rubato` (`MIT OR Apache-2.0`, v5.x) dengan interpolator sinc berparameter **`sinc_len = 64`**.
- Menyeragamkan seluruh input mikrofon (umumnya 48 kHz / 44,1 kHz) maupun berkas audio ke laju sampel kerja internal yang dikunci di `shared/LOCKS.json`.

### 3.2 CQT 6 Oktaf (`D2–C#8`), IIR Orde-7 & Synced Ring-Buffer
- **Rentang nada**: `D2` (~73,42 Hz) hingga `C#8` (~4434,92 Hz) = **6 oktaf**, **`24` bin per oktaf (`bpo`)**, total **`144` bin**.
- **Hop**: **`hop = 1024` sampel** pada laju sampel dasar.
- **Desimasi Oktaf**: Setiap penurunan oktaf menggunakan filter **Polyphase Half-Band IIR orde-7** dengan atenuasi stopband **`80 dB`**. Dibandingkan FIR simetris ber-tap panjang, polyphase half-band IIR orde-7 memangkas biaya komputasi dan *group delay* di sisi CPU/WASM.
- **Synced Ring-Buffer**: Karena laju desimasi membagi dua sampel per oktaf ($f_s / 2^k$), buffer cincin tersinkronisasi menyimpan riwayat sampel yang dikompensasi latensinya sehingga setiap hop menghasilkan irisan waktu yang selaras di seluruh 6 oktaf.

### 3.3 Jendela Kausal Asimetris & Batas `VQT`
Empat kandidat jendela diuji dalam matriks ablasi Tahap 03:
1. **Symmetric Hann**: Referensi klasik untuk mengukur penalti latensi & *pre-echo*.
2. **Asymmetric Dual-Hann**: Bagian kiri (sebelum puncak/masa lalu) panjang untuk resolusi frekuensi; bagian kanan (masa depan dekat) pendek untuk meminimalkan latensi kausal.
3. **Causal Gammatone**: Peluruhan eksponensial-polinomial kausal yang menyerupai respons koklea dan sangat responsif pada transien *pluck* gitar.
4. **Hybrid Asym-VQT (`gamma = 2 Hz`)**: Peningkatan resolusi temporal ringan pada frekuensi sangat rendah dengan jendela asimetris.
- **Invarian Keras**: `VQT` dengan **`gamma >= 3 Hz` dilarang**. Pada D2 (73,4 Hz) dan D#2 (77,8 Hz), selisih frekuensi hanya ~4,4 Hz; `gamma >= 3 Hz` memperlebar pita transisi hingga merusak separasi nada bas dan menyebabkan kebingungan root/inversi.

### 3.4 Keluaran `log1p` Mentah & Pencegahan Kebocoran Statistik
- CQT mengeluarkan magnitudo terkompresi $\tilde{X} = \ln(1 + |X|)$ (`log1p`) **tanpa** *mean/variance normalization* di dalam Rust frontend.
- Pada pelatihan, statistik $(\mu_f, \sigma_f)$ dihitung eksklusif pada *training split* tiap fold, lalu di-bake/disimpan sebagai vektor tetap di `shared/LOCKS.json` untuk inferensi.

### 3.5 Pelacakan Tuning & Kompensasi Lanczos-3 (`tuning.rs`)
- **Ekstraksi Deviasi**: Mendeteksi puncak spektral lokal dengan interpolasi parabolik pada log-CQT pita **`< 1,2 kHz`** (menghindari inharmonisitas parsial tinggi dan noise gesekan senar), mengonversi offset sub-bin ke sudut sirkular $\theta \in [-\pi, \pi)$ (`±50` cent), dan menerapkan gerbang *spectral flux* rendah agar transien serangan senar tidak menggeser estimasi tuning.
- **Statistik Sirkular Terbobot**: Resultan kompleks $z_t = (1 - \alpha) z_{t-1} + \alpha \sum_{p < 1.2\text{kHz}} w_p e^{i \theta_p}$ dengan EMA waktu paruh **`T_half = 2,0 s`**.
- **Gerbang Kepercayaan**: Pergeseran tuning hanya diperbarui jika **`|z| > 0,55`** dan *spectral flux* rendah; saat senyap, perkusi, atau akor sangat disonan, nilai tuning ditahan aman (*hold*).
- **Pergeseran Fraksional**: Mengoreksi **magnitudo linier CQT sebelum `log1p`** sebesar $-\Delta b$ bin menggunakan kernel **Lanczos-3 Windowed-Sinc 6-tap** dengan clamping non-negatif ($\ge 0$), baru kemudian diterapkan `log1p`.

### 3.6 Streaming Deterministik (`stream.rs`)
- Mengekspos API `push(&[f32]) -> Vec<Frame>` dengan state filter IIR-7 persisten, Synced Ring-Buffer, dan kontinuitas fase dekimasi (delay line + offset `mod 2`) sehingga pemrosesan chunk acak `1..4096` sampel (termasuk chunk kecil `58–61` sampel) identik dengan mode batch (`max_abs_diff < 1e-4`).

---

## 4. Dekoder Temporal & Kosakata (`viterbi.rs`)

- **Kosakata 133 State**:
  - `12` kelas root kromatik (`C..B`) × `11` kualitas akor dasar gitar (`maj`, `min`, `7`, `maj7`, `min7`, `hdim7`, `dim`, `aug`, `sus2`, `sus4`, `5` — dikunci selaras oleh [`RFC-0002`](decisions/RFC-0002-chord-vocab-133-alignment.md) dan [`shared/chord_vocab.json`](../shared/chord_vocab.json)) = `132` state + `1` state `N` (No-Chord) = **`133` state**.
- **Head Bass Terkondisi**: Memprediksi kelas bass (`12` pitch-class + `N/none`) secara terkondisi terhadap state akor utama untuk menangkap *slash chord* (`C/G`, `D/F#`, `Am/E`) yang krusial pada komposisi gitar tanpa meledakkan ruang state Viterbi ke $133 \times 12$.
- **Mode Live**:
  1. **Tentative Stream**: *Forward filtering* ($\alpha_t(s)$) menghasilkan prediksi instan setiap frame untuk umpan balik visual langsung.
  2. **Committed Stream**: *Fixed-lag Viterbi* menstabilkan segmen akor dan menghilangkan kedipan (*flicker*) transien pada serangan senar.
- **Mode File**:
  - **HSMM (*Hidden Semi-Markov Model*)**: Pemodelan durasi eksplisit hingga **`D_max = 64` frame**, dipadukan dengan **ekor geometrik `p_tail`** untuk durasi > 64 frame sehingga akor yang ditahan lama (*sustained chord*) tidak terpecah secara artifisial maupun melebihi kompleksitas $O(D_{\max})$.

---

## 5. Generator Voicing Algoritmik & Smart Auto-Capo (`voicing.rs`)

- **Cakupan Tuning**: `EADGBE`, `Drop-D`, `Eb Standard`, `DADGAD`, dan `Open G` dihasilkan secara algoritmik melalui enumerasi *search space* fretboard dengan batasan jangkauan jari dan konsistensi nada akor + bass.
- **Anchor `chords-db`**: `tombatossals/chords-db` (`MIT`) dipakai khusus sebagai referensi *open-chord* standar pada tuning `EADGBE` agar bentuk dasar populer tetap akrab bagi pemain.
- **Model Biaya Ergonomi Fisik**:
  - Posisi fisik fret ke-$f$ dari nut pada skala **`648 mm`** dihitung secara logaritmik: $x(f) = 648 \cdot (1 - 2^{-f/12})$.
  - Total biaya memadukan: jarak peregangan jari aktual dalam milimeter, jumlah jari aktif, penalti *barre* & senar teredam, serta **RHC** (*Reach/Register Hand Continuity*) antar-akor berurutan.
  - **Guard Keras EADGBE**: Kombinasi **`open-string + fret > 4`** pada tuning `EADGBE` ditolak keras di level pembangkit kandidat.
- **Profil DP Progresi**:
  - **Menengah / Mahir**: **Sum-Cost DP** ($\min \sum_t [E(v_t) + T(v_{t-1}, v_t)]$).
  - **Pemula**: **Hybrid Sum + Bottleneck/Minimax DP** (meminimalkan total biaya dengan penalti kuat pada transisi atau posisi terberat tunggal).
- **Smart Auto-Capo (`0..7`)**: Mengevaluasi pengurangan biaya progresi penuh lintas posisi capo `c ∈ {0..7}` dengan suku regularisasi penalti untuk **`c > 5`** agar posisi tinggi hanya dipilih saat sangat menguntungkan.

---

## 6. Model Neural `FretCraftNet-Tiny` & Strategi Kuantisasi

- **Kapasitas**: Target **`~1,16M` parameter** dengan ruang pencarian arsitektur terstruktur: lebar saluran **`W ∈ {32, 44}`** dan kedalaman blok atensi/temporal **`L_a ∈ {1, 2, 3}`**.
- **Kuantisasi (`MatMul`-only INT8 & FP16)**:
  - Model produksi diekspor ke ONNX menggunakan kuantisasi **`MatMul`-only INT8** dengan ukuran target **`< 8 MB`** (jauh di bawah batas `< 25 MiB` Cloudflare Pages maupun anggaran CDN HF).
  - Varian **FP16** disediakan untuk evaluasi referensi dan lingkungan berkapasitas tinggi.

---

## 7. Tata Kelola Lisensi Dual-Track & Korpus Cleanroom

Detail audit hukum seluruh sumber tercatat di [`docs/licenses/AUDIT.md`](licenses/AUDIT.md):
- **Jalur B (Cleanroom Produksi — `MIT / Apache-2.0`)**:
  - **Audio Nyata HIJAU**: `GuitarSet`, `Guitar-TECHS` (`P1_chords`, `P2_chords`, `P3_music`), `EGSet12` (diaudit `.gp`/`.jams`; `p3_note_midi_aux` bila tanpa label akor eksplisit), `Slakh2100`, `SPDMX` (hanya stem + `PDMX` dengan renderer SFZ CC0 / SF3 MIT). Catatan `RFC-0003`: `EGFxSet` dikeluarkan dari `split_manifest` ACR karena 100% monofonik 1-nada tanpa anotasi akor; ketangguhan elektrik/distorsi dipenuhi oleh `Guitar-TECHS` elektrik + `pedalboard` clipping + IR kabinet bersih + SFZ `CC0`.
  - **Audio Nyata AMBER Terfilter**: `severyn-k/isolated-guitar-chords` (**WAJIB buang folder `Noise/`**; `rodriler` hanya cadangan identik, dilarang digabung).
  - **Sintesis SFZ/SF3**: `karoryfer.emilyguitar`, `karoryfer.shinyguitar`, `karoryfer.black-and-green-guitars`, `freepats` (`spanish-classical-guitar`, `electric-guitar-FSBS-clean`) [semua `CC0-1.0`] + `MuseScore_General.sf3` [`MIT`].
  - **Noise & RIR Cleanroom**: `MUSAN` (`SLR17`, `CC BY 4.0`), `FSD50K` (**subset `CC0` saja**), `PaRIRset` (**hanya tag `d1_*`, `d2_*`, `d3_*`, `test/*_test.wav`** — wajib blokir `GP_ACE`, `GP_MIT`, `GP_SLR28`), `AIR v1.4` (`MIT`), `OpenSLR SLR28` (`Apache-2.0`).
  - **Alat Offline Terisolasi**: `spotify/pedalboard` (`GPL-3.0`) hanya dipakai sebagai generator augmentasi audio offline di kontainer Kaggle Tahap 02B; terpisah total dari runtime.
- **Arsitektur 5 Zona Rp 0 & Thin Runner Kaggle (`RFC-0003`)**:
  1. **Zona 1 (Laptop Lokal)**: 0 GB dataset/audio; hanya kode, kontrak terkunci, Golden Vectors (`< 5 MB`), `docs/paper/` (`< 10 MB`), dry-run sintetis, & ekspor ONNX (`~4,6 MB` FP32 / `< 8 MB` INT8).
  2. **Zona 2 (GitHub `AlifRizki32/fretcraft`)**: kode, RFC, `shared/LOCKS.json`, `train/kaggle/`, `docs/paper/`.
  3. **Zona 3 (Kaggle Cloud Persisten)**: `johndoee32/fretcraft-code-bundle` (`< 2 MB` + `kaggle_stage_mode.txt`), `johndoee32/fretcraft-02a-ingest` (`~3,1 GB` shard `f32` 22,05 kHz di-mount via `kernel_sources`), `johndoee32/fretcraft-cpu-runner` (`enable_gpu: false`), dan `johndoee32/fretcraft-02b-shards` (`FP16` `log1p`).
  4. **Zona 4 (HF Private `Jamaludinnnnm/fretcraft-checkpoints`)**: *auto-backup* & *auto-resume* Tahap 04 + **safe-stop 675 menit** via Kaggle Secret `HF_TOKEN`.
  5. **Zona 5 (HF Public CDN)**: `Jamaludinnnnm/fretcraft-onnx` (Jalur B `MIT`/`Apache-2.0`) & repo terpisah Jalur A (`CC BY-NC-SA 4.0`).
- **Jalur A (Akademik / Riset — `CC BY-NC-SA 4.0`)**:
  - Menambahkan distilasi dari teacher `BTC-ISMIR19` (kode MIT, bobot non-cleanroom) di atas korpus bersih. Artefak bobot wajib diasingkan di repositori HF terpisah berlisensi `CC BY-NC-SA 4.0`.

---

## 8. Arsitektur Web, Deployment & Kontrak `shared/LOCKS.json`

- **Eksekusi Worker**: Dedicated Module Worker (`numThreads = 1`, `proxy = false`), **COOP/COEP mati secara default** (kompatibel penuh dengan embed/CDN standar tanpa `SharedArrayBuffer`).
- **Audio Input**: `getUserMedia` dengan `echoCancellation: false`, `noiseSuppression: false`, `autoGainControl: false`.
- **Antarmuka**: Desain **Glass-Clay terang** berlatar **`#F4F6FB`**, dwibahasa **ID/EN**, menampilkan akor tentatif/committed, grafik tuning, dan fretboard interaktif multi-tuning + Auto-Capo.
- **Infrastruktur Hosting**:
  - Frontend & WASM di **Cloudflare Pages** (`< 25 MiB` per berkas).
  - Bobot ONNX di **Hugging Face CDN**, dirujuk secara deterministik melalui **commit-hash** penuh di [`shared/LOCKS.json`](../shared/LOCKS.json).
