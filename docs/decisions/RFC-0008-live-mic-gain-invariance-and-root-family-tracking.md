# RFC-0008: Live Mic Recall & Gain-Invariance Overhaul (Causal `L_a = 2` Phase Alignment, Branch-Isolated Soft Input Pre-AGC, & Hierarchical Root-Family Tracking)

- **Status**: Disetujui & Terverifikasi (Tahap 06F — `2026-12-13`)
- **Terhubung ke**: `RFC-0001`, `RFC-0002`, `RFC-0003`, `RFC-0005`, `RFC-0006`, `RFC-0007`
- **Prinsip Penguncian**: *Zero-Retrain* (bobot ONNX pada [`shared/model_cdn_pins.json`](../../shared/model_cdn_pins.json) tidak diubah; seluruh `13/13` SHA-256 [`shared/LOCKS.json`](../../shared/LOCKS.json) Stage-2 utuh; jalur *offline* `File Studio` (`FactoredHsmm`), evaluasi P1/P2/P3, dan `300/300` *Golden Vectors* native/PyO3/Node-WASM identik 100%).

---

## 1. Diagnosis Forensik Akar Masalah *Missed Chords* pada Gitar & Mikrofon Nyata

Audit forensik kode sumber pasca-Tahap 06E mengidentifikasi empat akar masalah deterministik pada jalur *streaming* `Live Mic`:

1. **Pemecahan Massa Probabilitas 133-State (*Probability Mass Splitting*) vs `N` Tunggal (`viterbi.rs` & `live_smoother.rs`)**:
   Pada rekaman mikrofon ruangan nyata, posterior akor gitar satu *Root* sering terpecah ke beberapa kualitas sepupu (mis. `C:maj = 0,24`, `C:5 = 0,15`, `C:maj7 = 0,12`, `C:sus2 = 0,07` → massa keluarga `Root C = 0,58`), sedangkan state `N` (`132`) tidak terpecah (`P(N) = 0,34`). Evaluasi *argmax* datar dan ambang konfirmasi *single-state* (`min_confirm_conf = 0,45`) menolak setiap sub-state kualitas (`0,24 < 0,45` dan `0,24 < 0,34`), ditambah penalti keluar-`N` seragam `p_n_exit = (1 - 0,94)/132` (`-7,70 nats`) serta reset `confirm_streak` saat serangan akor bergerak `F5 -> F:maj`.
2. **Desinkronisasi Fase Kausal `L_a = 2` (`92,88 ms`) di `fretcraft.worker.ts`**:
   `FretCraftNetTiny` memprediksi target pada indeks `W - 1 - L_a = 29` (`t - 2`), namun Worker sebelumnya memasangkan logit ONNX tersebut dengan keputusan `LiveNoiseGate` dan fitur `raw_log_cqt` milik frame terbaru `31` (`t`), sehingga *strum transient hold* terpicu prematur `2` hop sebelum transien tiba di jaringan dan ekor akor terpotong `92,88 ms` lebih awal.
3. **Sensitivitas Non-Linier `log1p(|CQT|)` terhadap Level Mikrofon Jauh Tanpa Pre-AGC (`norm_stats.json`)**:
   Distribusi `norm_stats` `P2_LPO/fold_00/hybrid_asym_vqt` memiliki median `mean = 0,0060` dan median `std = 0,0111`. Karena $\log(1 + g\cdot x) \approx g\cdot x$ untuk $|X| \ll 1$, sinyal gitar akustik/nilon pelan pada mikrofon internal laptop (`-45` s.d. `-38 dBFS` RMS) jatuh mendekati lantai Z-score keheningan (`~ -0,5\sigma`), sementara antrean `livePcmQueue.shift()` pada kondisi CPU lambat berisiko membuang PCM mentah dan fallback `AudioContext.sampleRate` non-standar dipaksa ke `48000 Hz`.
4. **Pemblokiran *False-Negative* pada `LiveNoiseGate` (`Log-HPS` & Plafon Kalibrasi Ruangan)**:
   Referensi lantai spektral persentil ke-50 (`median_lin`) mengalami *self-masking* pada akor polifonik 6 senar, pembatas harmonik atas terlalu menekan gitar nilon / mikrofon laptop dengan *roll-off* `> 4 kHz`, dan kalibrasi ruangan 2 detik di kamar bising dapat mengangkat `adapted_open_db` hingga `-24 dBFS`.

---

## 2. Arsitektur Perbaikan Tier 1 & Tier 2 (`Zero-Retrain`)

### Tier 1 — Perbaikan Paritas Arsitektural & Gain-Invariance Kausal
1. **Penyelarasan Delay Line `L_a = 2` (`liveMetaRing` di [`fretcraft.worker.ts`](../../web/src/workers/fretcraft.worker.ts))**:
   Menyimpan `{ fr, gateDec }` dalam FIFO sepanjang `L_a + 1 = 3` elemen sehingga keluaran ONNX pada indeks `29` (`t - 2`) dipasangkan tepat 1:1 dengan `raw_log_cqt`, `rms_db`, dan `gate_open` milik frame `t - 2`.
2. **Branch-Isolated Causal Soft Input Pre-AGC dengan *Noise-Floor Freeze* & *Decay-Preserving Ride* ([`noise_gate.rs`](../../crates/fretcraft-core/src/noise_gate.rs), [`stream.rs`](../../crates/fretcraft-core/src/stream.rs))**:
   - **Isolasi Cabang Mutlak**: `raw_rms_db` (`Frame::rms_db`), detektor *noise-floor freeze*, dan VU Meter dihitung pada sinyal pasca-HPF `60 Hz` **sebelum Pre-AGC**; `LiveNoiseGate::process_frame_with_agc` juga membatalkan skala `agc_gain_db` pada `cqt_peak_linear` sehingga AGC **mustahil** memompa noise untuk membuka gate.
   - **Noise-Floor Freeze & Konstanta Waktu**: Saat amplop daya berada di bawah `max(noise_floor_db + 7,5 dB, -50,0 dBFS)`, gain meluruh halus kembali ke `0,0 dB` (`\tau = 480 ms`). Saat gitar aktif di atas ambang lantai, gain bangun cepat dari diam (`\tau = 40 ms`) menuju target `-20,0 dBFS` RMS (batas `[-6, +22] dB` + *soft-knee `tanh` limiter* di `0,85`), meredam puncak baru dengan cepat (`\tau = 20 ms`), dan menahan penaikan gain secara lambat selama peluruhan *sustain* (`\tau = 650 ms`) agar kontras dinamika antar-akor di dalam jendela `W = 32` Conformer tetap terjaga.
3. **Resampling `AudioContext.sampleRate` Arbitrer (`8.000..=192.000 Hz`) & Antrean Aman Mobile 4×**:
   - [`resample.rs`](../../crates/fretcraft-core/src/resample.rs) dan [`LiveMicView.tsx`](../../web/src/components/LiveMicView.tsx) kini meneruskan `ctx.sampleRate` perangkat keras aktual (`16 kHz`, `32 kHz`, `44,1 kHz`, `48 kHz`, `96 kHz`) langsung ke `rubato::SincFixedIn`.
   - Pembuangan PCM mentah (`livePcmQueue.shift()`) dihapus total; setiap sampel wajib melewati `streamProc.push()` secara sekuensial (`~0,6 ms`) agar kontinuitas fase `rubato` dan desimator HIIR 5-tingkat tidak pernah robek. Saat CPU tercekik (`>= 6` chunk menumpuk pada Mobile CDP 4×), hanya inferensi ONNX hop tengah yang dilewati sambil memperbarui amplop smoother lewat `observe_skipped_frame`.

### Tier 2 — Kalibrasi Hirarkis *Root-Family Mass* & Pengaman UX
1. **Seleksi & Konfirmasi Berbasis *Root-Family Mass* $P_{\text{root}}(r) = \sum_{q=0}^{10} P(r, q)$ ([`viterbi.rs`](../../crates/fretcraft-core/src/viterbi.rs), [`live_smoother.rs`](../../crates/fretcraft-core/src/live_smoother.rs))**:
   - Pada `LiveDecoder::step_live_gated`, ketika `gate_open == true`, kekakuan bertahan di `N` dilonggarkan (`p_n_stay: 0,94 -> 0,38`) dan seleksi *Tentative* beserta `min_chord_confidence` dievaluasi pada massa keluarga *Root* $P_{\text{root}}(r)$ melawan $P(N)$.
   - Pada `LiveChordSmoother::post_decode`, konfirmasi `K`-frame melacak `candidate_root` (sehingga transisi serangan `F5 -> F` terkonfirmasi pada hop ke-2 tanpa me-reset *streak*), menyelamatkan state `N` yang kalah dari $P_{\text{root}}(r)$ saat gate terbuka, serta menerapkan *debounce* kualitas halus pada *Root* yang sama.
2. **Kalibrasi Ulang `Log-HPS` Persentil-35 & Pengaman Kalibrasi 2 Detik `<= -34 dBFS`**:
   - Lantai referensi `Log-HPS` diturunkan ke persentil ke-35 (`p35_lin`) dengan dukungan koinsidensi harmonik hangat (`f0 + 2f0` + harmonik atas terkuat) untuk gitar nilon dan mikrofon laptop LPF `4 kHz`, sambil tetap menolak dengung `50 Hz` dan noise kipas `>= 95%`.
   - Kalibrasi otomatis 2 detik dibatasi plafon aman **`-34,0 dBFS`** dan mendeteksi pencemaran petikan/suara (`> -32 dBFS`, beralih ke kuartil tenang `p25` + peringatan UI), sementara slider manual tetap bebas (`-60..-20 dBFS`).
3. **Harness Diagnostik *4-Way A/B Replay* & Detektor Pemotongan Sustain OS APO**:
   - Worker menyediakan aksi `live_diagnose_pcm` (`window.__FRETCRAFT_TELEMETRY__.diagnosePcm`) yang membandingkan `Studio HSMM` vs `Live Raw` vs `Live + Soft AGC` vs `Live Full 06F` beserta jejak *per-hop* (`killReason`, `rawRootMass`, `cqtZMax`, `agcGainDb`), dilengkapi kontrol UI `Auto-Gain Gitar` + `Penguat Mic` dan detektor peringatan *OS Audio Enhancements / Realtek Sustain Cut*.

---

## 3. Verifikasi Empiris (`docs/paper/06_web_benchmark/phase06f_live_recall_eval.json`)

Skenario 8 Playwright Chromium E2E menguji sinyal mikrofon laptop jarak jauh yang sulit (`14,5 dtk`, `48 kHz` mono: `2 dtk` noise ruangan `-49 dBFS` pink + `-47 dBFS` hum `50 Hz` → `C -> G -> Am -> F` @ `115 BPM` senar nilon hangat + LPF Butterworth `4,0 kHz` pada **`-42,0 dBFS` RMS** → petikan jari lembut `C` pada **`-44,5 dBFS` RMS** → `2 dtk` noise penutup):

- **Sebelum Tahap 06F (Unboosted Tanpa Pre-AGC + Ambang Pra-06F `-38 dBFS`)**: `event_chord_recall_pct = 0,00%` (**`5/5` akor terlewat**), `chord_recall_pct = 0,00%`, `soft_pluck_recall_pct = 0,00%`.
- **Sesudah Tahap 06F (Full Stack `RFC-0008`, Preset Default `Normal` + `Seimbang` + `Auto-Gain ON`)**:
  - **`event_chord_recall_pct = 100,00%` (`+100,00 pp`, `0/5` akor terlewat)** — seluruh bar `C`, `G`, `Am`, `F` (`115 BPM`, `-42,0 dBFS`) serta segmen petikan lembut `-44,5 dBFS` (`soft_pluck_recall_pct = 100,00%`) terdeteksi penuh (`chord_recall_pct = 97,81%`, `+97,81 pp`).
  - **Isolasi Noise & *Noise-Floor Freeze***: **`noise_fp_pct = 0,00%`** (`<= 2,0%`), dengan `mean_active_agc_gain_db = +20,30 dB` saat gitar berbunyi dan `mean_noise_agc_gain_db = +1,20 dB` pada segmen noise (murni ekor pelepasan halus).
  - **Kinerja Real-Time & Anti-Regresi**: `dsp_ms p50 = 0,60 ms`, `infer_ms p50 = 16,80 ms`, **`RTF p50 = 0,375×`** (`< 1,0×`), `latency_e2e_tentative p50 = 284,7 ms` (`min = 84,2 ms`), `latency_e2e_lv2 p50 = 357,1 ms` (`min = 219,6 ms`); Skenario 6 (06C Anti-Noise `0,00% <= 2,0%` FP) dan Skenario 7 (06D Smooth Tracking `spurious_flip_count = 0`) tetap lulus tanpa regresi.
