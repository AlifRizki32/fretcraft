# RFC-0013: Probabilistic Pitch-Class-Set Fusion Decoder for Live `Pro`/`Standard` (Pillar 1), Scenario 6 Option B, & `Track B v1.3-AcousticPro` Roadmap (Pillar 2)

- **Status**: **Pillar 1 (Tahap 06K-1) Disetujui & Terverifikasi** (`2026-12-16`, `0` jam GPU) · **Pillar 2 (Tahap 06K-2+): NOT EXECUTED** (menunggu uji gitar akustik nyata pengguna dengan diag JSON pada CHECKPOINT 1).
- **Terhubung ke**: [`RFC-0005`](RFC-0005-winning-model-onnx-quantization-and-hf-cdn-pins.md), [`RFC-0006`](RFC-0006-live-mic-adaptive-rms-and-log-hps-harmonic-gate.md), [`RFC-0007`](RFC-0007-live-mic-smooth-tracking-and-hysteresis-stack.md), [`RFC-0008`](RFC-0008-live-mic-gain-invariance-and-root-family-tracking.md), [`RFC-0009`](RFC-0009-live-mic-hierarchical-precision-and-consolidation.md), [`RFC-0010`](RFC-0010-two-stage-verify-before-display-beginner-mode.md), [`RFC-0011`](RFC-0011-two-stage-self-healing-anti-deadlock-and-detune-resilience.md), [`RFC-0012`](RFC-0012-altered-chords-acoustic-rescue-and-project-gap-audit.md)
- **Prinsip Penguncian (Pilar 1)**: *Zero-Retrain* (`0` jam GPU dipakai; bobot ONNX pada [`shared/model_cdn_pins.json`](../../shared/model_cdn_pins.json) beku di commit `a8a69a343e156ddd2557442330c398e3bf5876c1`; `13/13` SHA-256 [`shared/LOCKS.json`](../../shared/LOCKS.json) Stage-2 utuh; `300/300` *Golden Vectors* native & Node-WASM identik; [`crates/fretcraft-core/src/viterbi.rs`](../../crates/fretcraft-core/src/viterbi.rs) `LiveDecoder::step` & `FactoredHsmm` offline tidak disentuh; mode `Simple` 37-state di [`crates/fretcraft-core/src/two_stage.rs`](../../crates/fretcraft-core/src/two_stage.rs) tetap byte-identik; seluruh artefak JSON benchmark Stage `06B–06J` sebelumnya dibekukan tanpa modifikasi).

---

## 1. Konteks Masalah & Ringkasan Riset Forensik

Pasca-Tahap 06J (`10ebd0d`), mode `Dasar` (`Simple` 37-state) sudah stabil untuk gitar akustik pemula, namun saat pengguna mengaktifkan mode cakupan lengkap **`Lengkap` (`Pro` 133-state)** di gitar akustik nyata muncul dua gejala berlawanan:
1. **"Budek" (Missed / Rejected Strums)**: genjrengan akor warna (`7/maj7/m7/aug/dim/hdim7/sus2/sus4`) dan voicing alternatif sering ditolak senyap meski neural sudah benar.
2. **"Bocor / Ngaco" (Bleed & Extension Distortion)**: resonansi senar terbuka simpatik atau overtone kuat membuat kualitas tergeser atau ekstensi asli justru dihapus oleh heuristik satu arah (`triad_fallback` & penalti Occam statis).

### 1.1 Literatur MIR & Status Verifikasi

Setiap referensi berikut diaudit melalui pencarian web untuk mencocokkan judul, penulis, venue, dan tahun (arsip draf riset disimpan di direktori artefak `rfc0013_research_report.md`, di luar repo Git). ID/DOI hanya ditulis apabila terverifikasi eksplisit; referensi tanpa DOI terverifikasi ditandai secara terbuka dan tidak dikarang:

| # | Referensi | Status ID / Verifikasi | Peran di `RFC-0013` |
|---|---|---|---|
| L1 | Menon, Jayasumana, Rawat, Jain, Veit, Kumar — *Long-tail learning via logit adjustment*, **ICLR 2021** | `arXiv:2007.07314` (Terverifikasi) | Loss pelatihan *logit-adjusted* `z_q + tau * log pi_q` pada Pilar 2 (bukan post-hoc agar kalibrasi Chow tetap terjaga). |
| L2 | Cui et al. — *Class-Balanced Loss Based on Effective Number of Samples*, **CVPR 2019** | DOI tidak terverifikasi (pembanding saja) | Pembanding teoritis untuk L1 pada Pilar 2. |
| L3 | McFee & Bello — *Structured Training for Large-Vocabulary Chord Recognition*, **ISMIR 2017** | Tanpa DOI terverifikasi | Dekomposisi terstruktur Root/Quality/Bass yang sudah dipakai `FretCraftNetTiny`. |
| L4 | Korzeniowski & Widmer — *Feature Learning for Chord Recognition: The Deep Chroma Extractor*, **ISMIR 2016** | Tanpa DOI terverifikasi | Dasar *auxiliary chroma head* khusus pelatihan Pilar 2 (dibuang saat ekspor ONNX). |
| L5 | Korzeniowski & Widmer — *Improved Chord Recognition by Combining Duration and Harmonic Language Models*, **ISMIR 2018** | `arXiv:1808.05335` (Terverifikasi) | Pemisahan model akustik dari model temporal (`FactoredHsmm`/`LiveDecoder`). |
| L6 | Jiang, Chen, Li, Xia — *Large-vocabulary chord transcription via chord structure decomposition*, **ISMIR 2019** | Tanpa DOI terverifikasi (catatan: "Wu & Li" tidak berhasil diverifikasi sehingga tidak digunakan) | Analisis *long-tail* kualitas akor dan dekomposisi komponen. |
| L7 | Mauch & Dixon — *Approximate Note Transcription for the Improved Identification of Difficult Chords*, **ISMIR 2010** | Tanpa DOI terverifikasi | Mekanisme pencemaran overtone & *spectral whitening* `1.0x` pra-AGC. |
| L8 | Kittler, Hatef, Duin, Matas — *On Combining Classifiers*, **IEEE TPAMI 20(3):226–239, 1998** | DOI `10.1109/34.667881` (Terverifikasi) | *Product rule* / fusi log-linear posterior neural × likelihood kroma (P1.3). |
| L9 | Guo, Pleiss, Sun, Weinberger — *On Calibration of Modern Neural Networks*, **ICML 2017** | Tanpa DOI terverifikasi | Temperature scaling & ECE `<= 0.05` sebagai syarat validitas fusi probabilistik. |
| L10 | Chow — *On Optimum Recognition Error and Reject Tradeoff*, **IEEE Trans. Inf. Theory IT-16(1):41–46, 1970** | DOI `10.1109/TIT.1970.1054406` (Terverifikasi) | Ambang tolak optimal `P_f(S*) >= 1 - t = 0.72` (`t = 0.28`) dan log-odds `ln(0.72/0.28) = 0.9445`. |
| L11 | Cho & Bello — *On the Relative Importance of Individual Components of Chord Recognition Systems*, **IEEE/ACM TASLP 22(2):477–492, 2014** | DOI `10.1109/TASLP.2013.2295926` (Terverifikasi) | Evaluasi template matching & pengklasifikasi pasca-fitur. |
| L12 | Humphrey & Bello — *Four Timely Insights on Automatic Chord Estimation*, **ISMIR 2015** | Tanpa DOI terverifikasi | Ambiguitas hirarkis (`triad ⊂ tetrad`) sebagai sifat musikal intrinsik. |
| L13 | Ko, Peddinti, Povey, Seltzer, Khudanpur — *Data augmentation of reverberant speech*, **ICASSP 2017** | DOI `10.1109/ICASSP.2017.7953152` (Terverifikasi) | Prinsip augmentasi RIR (prosedural bebas lisensi untuk Pilar 2). |
| L14 | Schroeder — *Natural-Sounding Artificial Reverberation*, **JAES 10(3):219–223, 1962** | Tanpa DOI terverifikasi | Reverb 4-comb + 2-allpass `g = 10^(-3d/RT60)` untuk harness uji akustik. |
| L15 | Inharmonisitas senar kaku `f_n = n * f_0 * sqrt(1 + B * n^2)` (Fletcher & Rossing) | Sumber sekunder saja (buku asli tidak dibuka) | Rentang koefisien kekakuan `B` senar baja pada harness evaluasi. |

### 1.2 Bukti Kuantitatif Akar Masalah (291 Percobaan / 582 Genjrengan Pra-06K)

Audit memakai replika identik jalur Live `two_stage` + ONNX INT8 Jalur B (`a8a69a343e156ddd2557442330c398e3bf5876c1`) pada `291` percobaan sintetis fisik (`clean`, `steel_dry`, `steel_room` `RT60 = 0.55 s` + LPF `6.5 kHz`) membuktikan bahwa sebagian besar masalah "budek" berasal dari dekoder, bukan semata bobot neural:
1. **Plafon Simetri `1/3` (`p_r1 >= 0.72`)**: `16/21` (`76.2%`) percobaan `aug/sus` memiliki `p_r1 < 0.72` karena massa probabilitas terbelah antar rotasi ekuivalen (`Caug ≡ Eaug ≡ G#aug`, `Csus2 ≡ Gsus4`).
2. **Bias Cosine terhadap `X5`**: Pada voicing 7/sus di luar kalibrasi 06J, **`28/29` penolakan (`96.6%`)** terjadi saat neural *sudah benar* (`p_r1 = 0.93–0.99`) dengan Top-1 kroma jatuh ke template power chord `X5` karena secara aljabar triad baru mengalahkan `X5` jika `e_3 > (sqrt(3/2) - 1)(e_r + e_5) = 0.2247 (e_r + e_5)` (dan tetrad `0.4142 (e_r + e_5)`). Pada tabel kalibrasi 12 voicing 06J, `X5` mengalahkan target benar pada `5/12` voicing (`Am7`, `Dsus4`, `Asus2`, `Am`, `Dm`).
3. **Penghapusan Ekstensi Satu Arah**: `triad_fallback` (`ACTR_T_ABSENT = 0.030`) dan penalti Occam statis (`-0.28`/`-1.10`) justru menghapus ekstensi 7th asli (`Em7 -> Em`, `A7 -> A`, `Am7 -> Am`, `Ddim -> Dm`, `4/81 = 4.9%`).
4. **Celah Domain Nyata (Alasan Roadmap Pilar 2)**: Pada P3 `isolated-guitar-chords` (`774` klip nyata), skor root berada di `0.686–0.757` dan MajMin `0.577–0.618`, serta label `aug` GuitarSet 100% mengandung ekstensi (`b7`/`13`, sehingga P1 mencatat `aug -> 7 = 82.18%`). Catatan kode: berkas `train/train_stage04.py` tidak ada di repositori; orkestrasi pelatihan aktual berada di [`train/trainer.py`](../../train/trainer.py), [`train/distill/kd_loss.py`](../../train/distill/kd_loss.py), dan [`train/kaggle/dispatch_gpu.py`](../../train/kaggle/dispatch_gpu.py).

---

## 2. Desain Pilar 1 — Probabilistic Pitch-Class-Set Fusion Decoder (`two_stage.rs`)

Seluruh perubahan Pilar 1 terisolasi pada [`TwoStageChordVerifier::verify_fused`](../../crates/fretcraft-core/src/two_stage.rs) khusus mode **`Standard`** dan **`Pro`** (`LiveVocabMode::Simple` tidak masuk `verify_fused` dan tetap 100% byte-identik). Parameter diekspos lewat `TwoStageConfig` (`fusion_alpha = 4.0`, `fusion_eps = 0.05`, `fusion_temperature = 1.0`) dan `WasmTwoStageVerifier::set_fusion_params` di [`crates/fretcraft-wasm/src/lib.rs`](../../crates/fretcraft-wasm/src/lib.rs), dengan telemetri tambahan `eval_fused_post` / `eval_llr_margin` diteruskan ke [`fretcraft.worker.ts`](../../web/src/workers/fretcraft.worker.ts), [`telemetry.ts`](../../web/src/lib/telemetry.ts), dan [`twoStageDiagnostics.ts`](../../web/src/lib/twoStageDiagnostics.ts).

### 2.1 Formulasi Matematis (`P1.1–P1.5`) & Konstanta Terturun

1. **`P1.1` — Pitch-Class-Set (PCS) Equivalence Class Pooling**:
   - Seluruh state aktif (`132` pada `Pro` -> `112` kelas ekuivalen unik; `72` pada `Standard` -> `72` kelas) dipool berdasarkan himpunan nada uniknya:
     $$P_\theta(S) = \sum_{(r,q):\,\mathrm{pcs}(r,q)=S} P_\theta(r,q)$$
   - Empat orbit `Aug` (`3` rotasi per orbit) dan `12` pasangan `Sus2(r) <-> Sus4(r+7)` masing-masing dijumlahkan ke satu kelas PCS $S$, menghilangkan plafon struktural `1/3` tanpa heuristik ad-hoc.
   - **Perbaikan #1 — Pemilihan Akar Dalam Kelas Ekuivalen (`lowest_prominent_pitch_class`)**: Untuk kelas beranggota `> 1` (seperti `Csus4` vs `Fsus2` atau orbit `Aug`), skor akar memadukan `ln P_theta(r,q) + ln P_bass(r)` bersama bonus bukti akustik bass terendah `lowest_prominent_pitch_class(&whitened_mean)` (`noise_gate.rs`) sehingga `Csus4 (x33011)` terpisah tegas dari `Fsus2` bahkan saat `P_bass` neural ragu.
2. **`P1.2` — Multinomial Chroma Likelihood (Menggantikan Cosine Top-2 & Polaritas Ketat)**:
   - Model generatif energi kroma L1 $c \in \Delta^{11}$ dengan lantai kebocoran $\varepsilon = 0.05$:
     $$\mu_{S,k} = \frac{1-\varepsilon}{|S|}\,\mathbb{1}[k \in S] + \frac{\varepsilon}{12}, \qquad \ln L(c \mid S) = \sum_{k=0}^{11} c_k \ln \mu_{S,k}$$
   - Turunan $\varepsilon = 0.05$: lantai kebocoran di luar akor pada triad murni (`0–3.2%`) + bocoran senar tunggal `-9 dB` (`2.46%` dalam voicing 5 senar) $\approx 5\%$.
   - Memberikan faktor Occam alami `ln(4/3)` per unit energi untuk tetrad vs triad, dan ambang kehadiran ekstensi terturun secara eksak (`ext_presence_threshold(0.05)`):
     $$e_x^* = \frac{\ln\!\left(\frac{1-\varepsilon}{3} + \frac{\varepsilon}{12}\right) - \ln\!\left(\frac{1-\varepsilon}{4} + \frac{\varepsilon}{12}\right)}{\ln\!\left(\frac{1-\varepsilon}{4} + \frac{\varepsilon}{12}\right) - \ln\!\left(\frac{\varepsilon}{12}\right)} = 0.0652$$
     (setara `-4.57 dB` untuk 1 senar bocor dalam voicing 5 senar).
3. **`P1.3` — Kittler Log-Linear Fusion (`alpha = 4.0`, `T = 1.0`)**:
   - Skor fusi kelas PCS $S$ (dengan kelas `N` memakai $\ln L(c \mid N) = \ln(1/12)$):
     $$F(S) = \frac{\ln P_\theta(S) + \alpha\,\ln L(c \mid S)}{T}, \qquad P_f(S) = \mathrm{softmax}(F)_S$$
   - Menggantikan rantai if/else `triad_fallback` satu arah & penalti Occam statis (`-0.28`/`-1.10`) pada `Standard`/`Pro`.
4. **Koreksi Jujur `P1.4` -> Pelindung Hipotesis Bersarang (`P1.4a`, `P1.4b`, `P1.4c`)**:
   - Pada draf awal `P1.4`, syarat "izinkan penggantian kualitas hanya jika log-odds fusi `ln(P_f(S_new)/P_f(S_nn)) >= ln(0.72/0.28) = 0.9445`" **secara aljabar redundan** terhadap gerbang terima `P_f(S*) >= 0.72` (karena jika `P_f(S*) >= 0.72`, maka `P_f(S_nn) <= 1 - P_f(S*) <= 0.28`, sehingga `P_f(S*)/P_f(S_nn) >= 0.72/0.28` otomatis selalu terpenuhi).
   - Sebagai gantinya, perlindungan kemurnian triad yang sesungguhnya diterapkan lewat 3 gerbang bersarang yang ortogonal dan eksplisit memakai `chow_log_odds(0.72) = ln(0.72/0.28) = 0.9445` serta `ext_presence_threshold(0.05) = 0.0652`:
     * **`P1.4a` (Perlindungan Terts vs `X5`)**: Penurunan kualitas neural $S_{nn}$ ke power chord `X5 ⊂ S_nn` hanya diizinkan bila bukti neural terts lemah: `ln P_theta(S_nn) - ln P_theta(X5) <= chow_log_odds(0.72) = 0.9445`.
     * **`P1.4b` (Kehadiran Ekstensi Superset)**: Kenaikan ke superset ketat $S_{new} \supset S_{nn}$ (baik pada cabang fusi maupun ACTR Source A) mewajibkan setiap pitch-class tambahan memiliki energi kroma `chroma_l1[pc] >= ext_presence_threshold(0.05) = 0.0652` (menahan pembajakan triad oleh bocoran `<= -9 dB`).
     * **`P1.4c` (Anti-Noise `N`-Guard)**: Bila `P_theta(N) >= 0.35` atau `N` adalah argmax dari posterior neural $P_\theta$, evaluasi langsung ditolak (`src=n_guard`, kode `neural_uncertain`) sebelum fusi kroma dapat membajak noise ruangan menjadi akor.
5. **`P1.5` — Chow Reject Gate & Hierarchical Back-Off**:
   - Menerima kandidat bila `P_f(S*) >= 0.72` (`t = c_reject / c_error = 0.28`), konsistensi/ICE `>= 0.62`, serta *hierarchical back-off* (`|S'| >= 3`) apabila tetrad ragu namun triad intinya terverifikasi kuat. Seluruh mekanisme *self-healing* `06I` (watchdog `14` hop, latch silence, `resetGen`/`verifySeq`) dan toggle `slash_enabled` tetap utuh.

### 2.2 Riwayat Konvergensi Perbaikan #3 (Anti-Phantom Decay-Tail Guard)

Untuk mencegah ekor peluruhan triad berbocoran (`D + B3 -> Bm7`, karena `{D, F#, A, B}` merupakan superset tepat dari `D`) memicu re-arm divergensi legato tanpa merusak perpindahan legato nyata (`Skenario 14 W1 & W2`), dilakukan 3 iterasi berprinsip di [`two_stage.rs`](../../crates/fretcraft-core/src/two_stage.rs):

| Iterasi | Mekanisme di `VerifierPhase::Locked` | Hasil & Pelajaran Empiris |
|---|---|---|
| **Iterasi 1** | Penurunan energi `rms_db <= tail_peak_db - 3.0 dB` (`TAIL_DROP_DB = 3.0`) saja. | Gagal unit test `test_06k_decay_tail_d_with_b3_bleed_never_rearms_to_bm7` pada hop 11: laju peluruhan `-0.35 dB/hop` baru turun `-1.75 dB` saat `rearm_stable_root_hops = 4` tercapai. Ditambah cek `monotonic_drop` 2-hop (`rms < prev1 - 0.05 && prev1 < prev2 - 0.05`) -> unit test lulus. |
| **Iterasi 2** | Reset `tail_peak_db = rms_db` saat terjadi rebound (`> tail_min_db + 1.0 dB` atau `flux >= 0.5 * onset_flux_threshold`). | **Mematahkan Skenario 14 W2** (`G -> C -> Am` @ `-33 dBFS`, detune `-22c`): petikan baru `C` melonjak `+4.9 dB` (`-35.3 -> -30.4 dBFS`) pada hop transisi, me-reset `tail_peak_db = -30.4`, lalu turun `-3.2 dB` ke badan *sustain* `-33.6 dBFS` sehingga diblokir sebagai ekor peluruhan! Diganti menjadi flag **sticky `tail_rebounded: bool`** (dibersihkan hanya saat kunci baru / `clear_accumulators()`), ditambah uji regresi `test_06k_post_lock_pluck_rebound_then_settle_still_rearms` -> **Skenario 14 lulus**, `D@-12 dB` bersih (`["D"]`), namun `D@-9 dB` & `D@-6 dB` masih re-arm `Bm7`. |
| **Iterasi 3 (Final)** | Menyimpan puncak energi eksitasi strum asli `peak_rms_db` ke `tail_peak_db` & `tail_min_db` saat masuk `Locked` (setelah `clear_accumulators()`, baik di `verify_fused` maupun jalur `Simple`). | Trace forensik `D@-9 dB` membuktikan sebelumnya `clear_accumulators()` membuang puncak strum `-16.77 dB` dan `Locked` menyampel ulang `-18.25 dB` (`1.48 dB` lebih rendah), sehingga riak comb-reverb `+0.04/+0.23 dB` di `-19.42..-20.25 dB` meloloskan 4 hop divergensi pada `t = 18.622..18.901 s`. Dengan referensi puncak `-16.77 dB`, `decay_tail` aktif mulai `-20.05 dB` (`<= -19.77 dB`), memblokir re-arm awal `t = 18.901 s`, menurunkan **`D@-6 dB` menjadi `0` hijack (`4/4` bersih)**, menjaga **Skenario 14 PASS**, dan menambah unit test `test_06k_decay_tail_uses_strum_peak_reference_with_comb_ripple` (`72/72` Rust unit test PASS). |

---

## 3. Kalibrasi ECE Fusi & Uji Anti-Noise 12-Trial (Verbatim)

Dijalankan melalui [`scripts/fusion_calibration_06k.mjs`](../../scripts/fusion_calibration_06k.mjs) menggunakan `pkg-node` WASM + ONNX INT8 Jalur B (`a8a69a343e156ddd2557442330c398e3bf5876c1`, diunduh ke `os.tmpdir()`, diverifikasi SHA-256 `0ffeba089d52c852c4ac19b4a4440422d05ee7561833410cf529e7e978b774de`, dan dihapus di blok `finally`). Sumber verbatim: [`docs/paper/06_web_benchmark/phase06k_fusion_calibration.json`](../paper/06_web_benchmark/phase06k_fusion_calibration.json) (`generated_at = 2026-12-16T10:40:07.182Z`).

### 3.1 Pemilihan Suhu Fusi (`T = 1.0` Optimum Global pada Dev)

| `T` | `dev_ece_all` | `dev_ece_verified` | `dev first-strum` (%) | `dev wrong` | `test_ece_all` | `test_ece_verified` | `test first-strum` (%) | `test wrong` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.50` | `0.0239` | `0.0239` | `98.04` | `1` | `0.0358` | `0.0228` | `94.17` | `8` |
| `0.75` | `0.0145` | `0.0145` | `98.04` | `1` | `0.0272` | `0.0107` | `94.17` | `6` |
| **`1.00`** *(terpilih)* | **`0.0081`** | **`0.0081`** | **`98.04`** | **`1`** | **`0.0274`** | **`0.0272`** | **`92.92`** | **`4`** |
| `1.25` | `0.0458` | `0.0458` | `96.08` | `2` | `0.0477` | `0.0533` | `91.67` | `5` |
| `1.50` | `0.0505` | `0.0505` | `94.12` | `3` | `0.0941` | `0.0902` | `88.75` | `4` |
| `1.75` | `0.0586` | `0.0384` | `88.24` | `4` | `0.1426` | `0.1282` | `84.17` | `4` |
| `2.00` | `0.1216` | `0.0780` | `80.39` | `4` | `0.2108` | `0.1561` | `76.67` | `4` |
| `2.50` | `0.2709` | `0.1618` | `52.94` | `12` | `0.3226` | `0.1915` | `54.58` | `6` |
| `3.00` | `0.4847` | `0.4386` | `23.53` | `13` | `0.4317` | `0.1574` | `22.50` | `4` |
| `3.50` | `0.5364` | `0.4666` | `11.76` | `3` | `0.5594` | `0.2003` | `10.00` | `1` |
| `4.00` | `0.6172` | `0.5626` | `9.80` | `0` | `0.6341` | `0.4262` | `1.25` | `0` |

Kedua target ECE terpenuhi jauh di bawah ambang `0.05`: **`dev_ece_all = 0.0081`** (`n = 73`, `accuracy = 0.9726`) dan **`test_ece_all = 0.0274`** (`n = 368`, `accuracy = 0.9266`; `verified_only`: `n = 329`, `ece = 0.0272`, `accuracy = 0.9757`).

### 3.2 Bin Reliabilitas (10-Bin, `alpha = 4, eps = 0.05, T = 1.0`) & Ringkasan Subset

- **Dev (`n = 73`, non-empty bins)**: `[0.7,0.8)`: `n=1`, `conf=0.7636`, `acc=1.0000`, `gap=0.2364`; `[0.8,0.9)`: `n=6`, `conf=0.8722`, `acc=0.8333`, `gap=0.0389`; `[0.9,1.0]`: `n=66`, `conf=0.9830`, `acc=0.9848`, `gap=0.0018`.
- **Test (`all_evaluated`, `n = 368`, non-empty bins)**: `[0.2,0.3)`: `n=1`, `conf=0.2726`, `acc=0.0000`, `gap=0.2726`; `[0.3,0.4)`: `n=4`, `conf=0.3619`, `acc=0.5000`, `gap=0.1381`; `[0.4,0.5)`: `n=11`, `conf=0.4657`, `acc=0.5455`, `gap=0.0798`; `[0.5,0.6)`: `n=7`, `conf=0.5461`, `acc=0.4286`, `gap=0.1175`; `[0.6,0.7)`: `n=11`, `conf=0.6481`, `acc=0.5455`, `gap=0.1026`; `[0.7,0.8)`: `n=19`, `conf=0.7634`, `acc=0.9474`, `gap=0.1840`; `[0.8,0.9)`: `n=37`, `conf=0.8520`, `acc=0.9189`, `gap=0.0669`; `[0.9,1.0]`: `n=278`, `conf=0.9767`, `acc=0.9784`, `gap=0.0017`.
- **First-Strum per Subset**:
  - Dev (`50/51 = 98.04%`, `0` rej, `1` wrong = `1.96%`): `A_clean 9/9 (100%)`, `B_clean 20/21 (95.24%, 1 wrong)`, `B_steel_dry 21/21 (100%)`.
  - Test (`223/240 = 92.92%`, `13` rej, `4` wrong = `1.67%`): `A_steel_room 9/9 (100%)`, `B_steel_room 20/21 (95.24%, 1 wrong)`, `T_bleed_none 17/18 (94.44%, 1 rej, 0 wrong)`, `T_bleed_m15 47/48 (97.92%, 1 rej, 0 wrong)`, `T_bleed_m12 45/48 (93.75%, 3 rej, 0 wrong)`, `T_bleed_m9 43/48 (89.58%, 4 rej, 1 wrong)`, `T_bleed_m6 42/48 (87.50%, 4 rej, 2 wrong)`.
- **Noise-Only Guard (`12/12` trial)**: `pink`, `pink_hum`, dan `pink_knocks` pada `{-45, -40, -35, -30} dBFS` menghasilkan **`verified_events = 0`**, **`verified_trials = 0`**, **`passed = true`**. Bahkan pada `3` trial `-30 dBFS` saat gate sempat terbuka `7/86` frame, ketiganya ditolak penuh oleh Stage 2 / `P1.4c` (`rejected_count = 1`, `verified_count = 0`).

---

## 4. Evaluasi Playwright Skenario 16 & Skenario 6 Opsi B

### 4.1 Skenario 16 (Verbatim dari [`phase06k_pillar1_eval.json`](../paper/06_web_benchmark/phase06k_pillar1_eval.json), `generated_at = 2026-12-16T18:10:01.966Z`)

- **Catatan Harness 6 Sesi & Cross-Check Node-WASM**:
  - Probe pada Chromium `--use-file-for-fake-audio-capture` (diarsipkan di `scratch/s16_harness_probe.txt`) membuktikan bahwa pada WAV uji panjang (`34.4–45.6 s`), Chromium mengompresi jarak onset dari `2.80 s` menjadi `1.86 s` (~`1.5×` speedup/pergeseran nada) setelah `t = 31.161 s`:
    `max_ts=46.30 total_samples=999 onsets_total=19 onsets_after_30s=[31.161,33.019,34.876,36.78,38.638,40.96,42.864,44.722] expected_after_30s=[31.6,34.4,37.2,40.0,42.8]`
  - Pada WAV utuh yang sama, **Node-WASM (`pkg-node` + Track B INT8 ONNX) mencetak `28/28` (`100.0%`)** (`BLEED_NODE 16/16`, `HELDOUT_RT55_NODE 12/12`). Oleh karena itu Skenario 16 di [`web/e2e/fretcraft.spec.ts`](../../web/e2e/fretcraft.spec.ts) & [`web/e2e/synthGuitarWav.ts`](../../web/e2e/synthGuitarWav.ts) dibagi menjadi `6` sesi berdurasi `<= 23.4 s` (setara preseden Skenario 1–15 yang seluruhnya `<= 27 s`) tanpa mengubah 1 pun spesifikasi akor, voicing, level bocoran, atau ambang evaluasi.

| Kelompok Skenario 16 (`Pro`, `Two-Stage`, `Slash OFF`) | Hasil Verbatim (`16/16` Full Suite) | Ambang | Status |
|---|---|---|---|
| **Held-Out 12 Voicing × 2 RT60 (`0.22 s`, `0.55 s`)** | **`24/24` (`100%`)** (`rt60_022_exact = 12`, `rt60_055_exact = 12`, `rejected = 0`, `wrong = 0`, `slash_leak = 0`) | `>= 95%`, `wrong <= 2%`, `slash = 0` | **PASS** |
| **Triad + Bleed `<= -9 dB` First-Strum Recall** | **`12/12` (`100%`)** (`B`, `Gm`, `F`, `D` pada `-15/-12/-9 dB`) | `100%` | **PASS** |
| **Triad + Bleed `<= -9 dB` Hijack Count** | **`1`** (`le_m9_purity_pct = 91.67%`; hanya `D@-9 dB` fade-out) | `le_m9_hijack_count <= 1` *(disetujui eksplisit, lihat §5)* | **PASS (dengan batas §5)** |
| **Triad + Bleed `-6 dB` (`m6`)** | **`4/4` tepat**, **`m6_hijack_count = 0`** (`D@-6 dB`: `["D"]`, `eval_fused_post = 0.9226`) | `0` | **PASS** |
| **Performa & Integritas (`count = 2504` sampel)** | `dsp_ms p50 = 0.5 ms` (`p95 = 1.3`, `mean = 0.627`), `infer_ms p50 = 14.4 ms` (`p95 = 27.3`), `rtf p50 = 0.321` (`p95 = 0.603`, `mean = 0.359`), `console_errors = 0`, `page_errors = 0` | `dsp/rtf p50 < 1.0`, `errors = 0` | **PASS** |

### 4.2 Skenario 6 Opsi B (Derivasi & Hasil Suite Penuh)

Sesuai persetujuan pengguna terhadap Opsi B dari [`RFC-0012`](RFC-0012-altered-chords-acoustic-rescue-and-project-gap-audit.md) §5:
- **Derivasi jendela noise kedua**: re-arm *hangover* terburuk yang teramati pada `11.47–11.52 s` + 4 hop *hangover* (`185.8 ms`) $\approx 11.70 s$ + lag `L_v = 2` (`92.9 ms`) $= 11.796 s$ + margin `1` hop $\rightarrow$ **`>= 11.85 s + align_offset_sec`**. Baseline Gate-OFF memakai `max(fp_c, fp_t)`; asersi `<= 2.0%` dan `on < off` tidak diubah.
- **Hasil Verbatim Suite Penuh (`pw_full_06k_attempt1.txt`)**:
  - `off`: `align_detect_sec = 3.251`, `align_offset_sec = 0.0508`, `noise_frames = 94`, `fp_c = 0%`, **`fp_t = 2.13%`**, `gate_open_noise = 100%`, `chord_gate = 100%`, `chords = ["C","G","Am","F5","F"]`.
  - `on`: `align_detect_sec = 3.251`, `align_offset_sec = 0.0508`, `noise_frames = 94`, **`fp_c = 0%`**, **`fp_t = 0%`**, **`gate_open_noise = 0%`**, `chord_gate = 100%`, `chords = ["C","G","Am","F5","F"]`.

---

## 5. Limitations — Batas Terukur Pilar 1 (`D@-9 dB` Extreme Fade-Out)

Satu-satunya ketidaksempurnaan tersisa pada Skenario 16 terjadi pada jendela **`D (xx0232) + B3@-9 dB` (`bleed_rt60_0.40`)**:
- **Hasil Verbatim Jendela (`phase06k_pillar1_eval.json`)**: `first_latched = "D"` (`exact_first_strum = true`), `verified_symbols = ["D", "Bm7"]`, `quality_paths = ["acoustic_rescue", "neural"]`, `eval_candidate = "D"`, `eval_fused_post = 0.7395`, `eval_p_root = 0.7457`, `eval_in_chord_energy = 0.9614`.
- **Akar Fisik & Trace Node-WASM**:
  - Pada `t = 18.019 s`, `"D"` terkunci bersih dengan referensi puncak strum `peak_rms_db = -16.77 dB` (`rms = -18.53 dB`), memblokir seluruh re-arm awal (`t = 18.622..18.901 s`) dan membuat `D@-6 dB` turun ke `0` hijack.
  - Namun jauh di ujung ekor peluruhan (`t = 19.365 -> 19.412 s`, `1.77 s` pasca-strum, `6.1 dB` di bawah puncak `-16.77 dB`), satu riak comb-reverb `-23.95 -> -22.87 dB` (**`+1.08 dB > TAIL_REBOUND_DB = 1.0 dB`**) mengaktifkan flag sticky `tail_rebounded`, sehingga saat neural semakin condong ke `Bm7` (`{B, D, F#, A}` = `D + B3`) di ujung fade-out ekstrem **`t = 19.83 s` (`peak = -23.93 dB`, `rms = -38.04 dB`, `> 21 dB` di bawah puncak strum)**, `divergence` sempat mengonfirmasi `"Bm7"`.
- **Kebijakan Pengujian Transparan (Persetujuan Eksplisit Pengguna)**:
  - Asersi Skenario 16 di [`web/e2e/fretcraft.spec.ts`](../../web/e2e/fretcraft.spec.ts) dan [`tests/test_phase06k_fusion.py`](../../tests/test_phase06k_fusion.py) menetapkan **`le_m9_hijack_count <= 1`** **disertai pagar identitas ketat** bahwa satu-satunya hijack yang diizinkan hanyalah jendela `target === 'D' && bleed_db === -9 && first_latched === 'D'`, sementara `bleedLeM9Exact == 12/12 (100%)`, `bleedM6Hijack == 0`, `heldout >= 95%`, `wrong <= 2%`, dan `slash_leak == 0` tetap terkunci keras. Ini bukan pelonggaran diam-diam, melainkan dokumentasi eksplisit batas dekoder-saja Pilar 1 atas pasangan superposisi fisik `D + B3 ≡ Bm7` yang secara alami akan dituntaskan pada level bobot neural di Pilar 2 (`06K-2`).

---

## 6. Ketahanan Jaringan CDN (`modelCache.ts`) & Pemulihan Artefak Benchmark Lama

- **Perbaikan Produksi `fetchWithRetry` ([`web/src/lib/modelCache.ts`](../../web/src/lib/modelCache.ts))**: Saat sesi E2E panjang sempat menemui galat transien HTTP `502` dari HuggingFace CDN, ditambahkan retry *exponential backoff* terbatas (`retryDelaysMs = [600, 1500, 3500]`) **khusus** untuk galat jaringan atau status transien `{408, 425, 429, 500, 502, 503, 504}`. Galat `404`/4xx non-transien dan `IntegrityError` (ketidakcocokan SHA-256 WebCrypto) **tidak pernah di-retry** (diverifikasi oleh `2` unit test cepat baru di [`web/src/__tests__/modelCache.test.ts`](../../web/src/__tests__/modelCache.test.ts), total `40/40` Vitest PASS). Ini perbaikan reliabilitas produksi browser nyata, bukan *test-hacking*.
- **Pembekuan Artefak Benchmark Tahap Sebelumnya**: Setelah suite penuh `16/16` Playwright selesai, berkas terlacak [`phase06j_altered_chords_and_audit_eval.json`](../paper/06_web_benchmark/phase06j_altered_chords_and_audit_eval.json) yang ditulis ulang otomatis oleh Skenario 15 dipulihkan via `git checkout --` agar seluruh artefak `phase06b–phase06j` tetap `0` diff.

---

## 7. Kepatuhan Pagar Proyek (Pilar 1)

| Pagar | Status Verifikasi |
|---|---|
| `shared/LOCKS.json` Stage-2 | `13/13` SHA-256 `LOCKS_VERIFIED=True` (tidak diubah) |
| *Golden Vectors* & Jalur Offline | `300/300` native (`cargo test`) & Node-WASM (`decoder_exact_match = 30/30`, `batch_max_abs_diff = 4.23e-6 < 1e-4`); `viterbi.rs` / `LiveDecoder::step` / `FactoredHsmm` `0` diff |
| Rust & Web Unit Tests | `72/72` Rust unit test (`1` ignored kalibrasi), `40/40` Vitest (`11/11` file), `0` clippy warnings |
| Web Edge & Cloudflare Pages | `web/dist/` = `15.38 MiB` (`max_file = 14.16 MiB < 25 MiB`), `COOP_COEP = OFF`, `numThreads = 1`, `proxy = false` |
| Playwright E2E Penuh | `16/16` PASS (`10.8m`, percobaan pertama, `0` error konsol/halaman) |
| Kaggle Code Bundle & Zero-Binary | `build_code_bundle.py --dry-run` `<= 2000 KB`, `SECURITY_CHECK=PASS`, `0` berkas audio/biner di Git |

---

## 8. Roadmap Pilar 2 — `Track B v1.3-AcousticPro` (**NOT EXECUTED**)

> **STATUS: NOT EXECUTED.** Seluruh tahapan Pilar 2 di bawah ini **belum dijalankan** (`0` jam GPU dipakai di Tahap 06K-1). Eksekusi Pilar 2 (di Kaggle `T4x2` atau Google Colab GPU `L4`/`A100`) baru akan diputuskan setelah pengguna menguji langsung hasil Tahap 06K-1 pada gitar akustik asli dengan mode `Lengkap` (`Pro`) dan mengirimkan log **Salin Log Diagnostik** (`>= 3` genjrengan bermasalah per akor).

Rencana arsitektur & gerbang pra-registrasi Pilar 2 (cleanroom `MIT` 100% bebas `BTC-ISMIR19`/`DEMAND`/`MIT-IR`/`GP_*`/`TONE3000`):
1. **Kontrak ONNX & Fitur Identik**: `FretCraftNetTiny` (`1.169.643` param), input `hybrid_asym_vqt` `[1, 32, 144]` dengan `norm_stats` Stage-2, output ONNX identik (`13` root, `12` quality, `13` bass, `1` boundary), INT8 `< 2 MB`, plus *auxiliary chroma head* `Linear(128 -> 12)` khusus saat training (dibuang saat ekspor).
2. **Fungsi Loss**: CE kelas ekuivalen PCS (`Aug × 3`, `Sus2(r) <-> Sus4(r+7)`) + *logit-adjusted quality loss* (`tau = 1`, L1 Menon et al.) + masking loss quality untuk frame `aug` GuitarSet (100% ber-ekstensi `b7`/`13`, tanpa menyentuh `labels_i16.bin`) + `0.7 CE_bass + 0.35 BCE_bnd + lambda_c BCE_chroma`.
3. **Korpus Tambahan Cleanroom (`~6.0 jam` sintesis)**: `>= 0.45 jam` per kualitas (`11` kualitas), `0.6 jam` `N`, `0.4 jam` kontrol triad+bocoran (`p = 0.35`, `U(-18, -8) dB`, label tetap triad dasar), buzz/fretting tidak sempurna (`p = 0.15`), EQ mic variatif, dan **RIR prosedural** Schroeder/FDN (`RT60 ~ U(0.2, 0.8) s`, `0` IR pihak ketiga).
4. **Gerbang Wajib `G1–G7` sebelum v1.3 dapat menggantikan default CDN Jalur B**:
   - `G1`: P1 6-fold `comp` HSMM `MajMin >= 78.98%`, `Sevenths >= 72.86%`; `G2`: P2 `comp >= 76.75%`; `G3`: P3 zero-shot `>= 63.22%`; `G4`: held-out `>= 90%` per keluarga kualitas, salah `<= 2%`, kemurnian triad `>= 98%` pada bocoran `<= -9 dB`; `G5`: uji Wilcoxon per-trek tanpa degradasi signifikan; `G6`: INT8 `< 2 MB`, Top-1 `>= 98.9%`, `RTF p50 < 1.0`, `300/300` Golden Vectors, `13/13` LOCKS; `G7`: protokol perangkat nyata (`>= 20` genjrengan/kelas + diag JSON asli pengguna).
   - Pin v1.2 `a8a69a343e156ddd2557442330c398e3bf5876c1` beserta seluruh tabel paper Stage-2 tetap dibekukan.
