# RFC-0009: Live Mic Acoustic Precision, Hierarchical Vocabulary, & Stack Consolidation

- **Status**: Disetujui & Terverifikasi (Tahap 06G — `2026-12-14`)
- **Terhubung ke**: `RFC-0001`, `RFC-0002`, `RFC-0003`, `RFC-0005`, `RFC-0006`, `RFC-0007`, `RFC-0008`
- **Prinsip Penguncian**: *Zero-Retrain* (`0` jam GPU dipakai; bobot ONNX pada [`shared/model_cdn_pins.json`](../../shared/model_cdn_pins.json) tidak diubah; seluruh `13/13` SHA-256 [`shared/LOCKS.json`](../../shared/LOCKS.json) Stage-2 utuh; `300/300` *Golden Vectors* native & Node-WASM identik 100%; jalur *offline* `File Studio` (`FactoredHsmm`) serta skor evaluasi P1/P2/P3 utuh tanpa perubahan).

---

## 1. Diagnosis Forensik Akar Masalah Gitar Nyata & Perbandingan File Studio vs Live Mic

Setelah Tahap `06C` (`RFC-0006`), `06D` (`RFC-0007`), dan `06F` (`RFC-0008`) lulus *8/8* uji E2E sintetis, pengujian langsung pada gitar akustik & mikrofon ruangan asli memunculkan **tiga gejala simultan**: (1) *missed chords*, (2) *"anak chord"* / ekstensi & *slash bass* menempel (`C -> Cmaj7/G`, `C/E`), dan (3) akor palsu (*phantom chords* dari gesekan jari, ketukan bodi, petikan melodi tunggal, serta residu *drift* tuner saat hening).

Audit forensik lintas `crates/fretcraft-core` dan `web/src/` mengidentifikasi tujuh akar penyebab struktural:

1. **Penumpukan *Layer Bloat* & Dual-Source Konflik (`06C + 06D + 06F`)**:
   - Lapis 1 EMA 133-state pra-Viterbi memperlambat respons ~100 ms sebelum Viterbi; hack `p_n_stay.min(0.38)` memaksa Viterbi keluar terlalu mudah pada noise transien; hack *Root-Family Rescue* pasca-dekode dapat menukar kualitas saat transisi.
   - Tabel `LIVE_STABILITY_PRESETS` diduplikasi di TypeScript (`liveStabilityPresets.ts`) vs Rust (`live_smoother.rs`), tiga ambang *confidence* saling menimpa (`minChordConfidence`, `min_confirm_conf`, `isLowConfidenceOrSolo`), dan `liveHoldRing` belum menyelaraskan `transient_hold_active` / `gate_open` ke frame terkomit `t - L_v`.
2. **Kontaminasi Pre-AGC `Log-HPS` & `TuningTracker` Tidak Membeku Saat Hening**:
   - Sebelum `RFC-0009`, branch Pre-AGC berjalan di domain PCM pra-CQT, sehingga fitur non-linier `raw_log_cqt` & `TuningTracker` ikut terpengaruh kurva amplop AGC; saat `!gate_open`, `TuningTracker::update` tidak membekukan akumulator fase sirkular maupun mereset *drift* pasca-hening panjang.
   - Stereo Worklet yang men-downmix `0.5 * (ch0 + ch1)` pada antarmuka USB mono/asimetris kehilangan `~6 dB` SNR apabila satu kanal kosong, serta pemanggilan `getUserMedia` sebelum `audioWorklet.addModule()` membuang ratusan milidetik awal tangkapan.
3. **Kosakata 133-State Datar Memicu Kebocoran Ekstensi (`maj7` Overtone & `sus`) dan *Slash* Palsu**:
   - Di ruangan nyata, harmonik ke-3 (`+19 st`) dari nada ke-3 Mayor pada triad murni (mis. `B4` pada `E3` akor `C` atau `F#4` pada `D`) sering mengangkat probabilitas `maj7`, sementara tanpa penalti kompleksitas (*Occam's Razor*) dan tanpa pengecekan *Octave-Order* di CQT rendah (`bins 0..66`), nada akor atas (mis. `G` di `C`) terbaca sebagai *slash inversion* `C/G`.
4. **Hambatan Latensi & Stutter Main-Thread (`Layout` / `ScrollLayer` + Flood Render 94 Hz)**:
   - Pemanggilan `setVuState` tiap chunk `512` sampel (`~93,75 Hz`) dan pembacaan paksa `clientWidth`/`scrollWidth` di `useLayoutEffect` [`ChordDial.tsx`](../../web/src/components/ChordDial.tsx) memicu *forced synchronous layout* (`62,8–117,6 ms`) yang menghambat *React paint* `useEffect` (`domUpdates`), sementara penghapusan `confirm_streak` oleh `transient_hold_active` pada kandidat yang sedang berlanjut membuang +1 hop (`+46,44 ms`) pada *Matched* transisi.

### Perbandingan Eksplisit File Studio (`FactoredHsmm`) vs Live Mic (`LiveDecoder` + `LiveChordSmoother`) pada PCM Identik

| Aspek Pipeline | File Studio (`handleStudioAnalyze`, Offline) | Live Mic Pasca-06G (`drainLiveQueue`, Real-Time) | Alasan Arsitektural |
| :--- | :--- | :--- | :--- |
| **Pre-Filter & Kanal** | `live_hpf_enabled = false`, `rms` mentah offline | HPF Butterworth `60 Hz`, `channelCount: { ideal: 1 }`, pilih kanal mono dominan (`e1 < 0,01 * e0`) | Menahan dengung listrik `50/60 Hz` & hilangnya `-6 dB` SNR antarmuka mono tanpa menyentuh paritas `300/300` P1/P2/P3. |
| **Input Pre-AGC vs 1.0×** | Tidak aktif (`0 dB`) | Pre-AGC **pasca-CQT** hanya pada `tuned_log_cqt`; `CqtEngine`, `raw_log_cqt`, & side-channel murni **1.0×** | Menjaga skala fitur NN konstan untuk mic jauh sambil mencegah amplifikasi palsu pada detektor harmonik & bass. |
| **`tuning.rs` Shift** | `TuningTracker::process_frame` penuh pada seluruh lagu | `TuningTracker::update_live`: beku saat `!gate_open`, meluruh `× 0,85` sesudah `>= 96` hop tertutup (`~4,5 dtk`) | Menghindari drift *cents* acak ketika gitar diam di ruangan atau antar jeda bicara. |
| **Dekoder & Kosakata** | `FactoredHsmm` global `133`-state dengan `decoder_priors` P2 | `LiveDecoder::step_live_gated` + 3 Mode Hirarkis (`Simple` 37 / `Standard` 73 / `Pro` 133) + penalti Occam | Offline memiliki konteks global penuh (`D_max = 64`), sedangkan streaming kausal membutuhkan penyederhanaan probabilitas ekstensi & `N`-gating sehat. |
| **Emisi Bass / *Slash*** | `decode_conditioned_bass` (`-0,60 / -2,20`) pada segmen HSMM | `bassLp` EMA pendek (`α = 0,45`) + prior `Standard (-0,22 / -2,60)` + mask *Octave-Order* (`bins 0..66`) + debounce `confirm_k >= 2` | Mencegah inversi palsu dari *overtone* senar bass atas, termasuk saat Root ikut bergeser (`C -> D`). |

---

## 2. Konsolidasi Stack (*Anti-Layer-Bloat*) & Stabilitas Frontend

1. **Sumber Kebenaran Tunggal Preset (`get_live_stability_presets`)**:
   - [`live_smoother.rs`](../../crates/fretcraft-core/src/live_smoother.rs) mengekspor `LiveStabilityPreset::all_specs()` via [`lib.rs`](../../crates/fretcraft-wasm/src/lib.rs) ke [`liveStabilityPresets.ts`](../../web/src/lib/liveStabilityPresets.ts) dan [`fretcraft.worker.ts`](../../web/src/workers/fretcraft.worker.ts).
   - 3 ambang confidence yang sebelumnya tumpang tindih disatukan per profil: **`Responsive`** (`confirm_k = 1`, `stay_bias = 0,40`, `switch_margin = 0,05`, `min_chord_confidence = 0,30`, `transient_hold_hops = 0`), **`Balanced` Default** (`confirm_k = 2`, `stay_bias = 0,80`, `switch_margin = 0,08`, `min_chord_confidence = 0,36`, `transient_hold_hops = 1`), **`UltraStable`** (`confirm_k = 4`, `stay_bias = 1,55`, `switch_margin = 0,14`, `min_chord_confidence = 0,44`, `transient_hold_hops = 2`).
2. **Pemangkasan Lapis Redundan & Sinkronisasi Delay**:
   - Lapis 1 EMA pra-Viterbi (`ema_alpha = 1,0`), paksa `p_n_stay.min(0,38)` ([`viterbi.rs`](../../crates/fretcraft-core/src/viterbi.rs)), dan hack *Root-Family Rescue* pasca-dekode dihapus bersih.
   - `LiveDecoderConfig::default().lag` diselaraskan ke **`2`**, `liveHoldRing` menjajarkan `transientHold` dan `gateOpen` ke hop terkomit `t - L_v`, startup WebAudio (`AudioContext` + `audioWorklet.addModule()` + `worklet.port.onmessage`) dijalankan *sebelum* `getUserMedia()`, `coalesceThresholdChunks` diperbesar ke `~170 ms` (`>= 16` chunk @ 48 kHz) dengan progres `liveRingBuffer` *lockstep*, dan [`LiveMicView.tsx`](../../web/src/components/LiveMicView.tsx) + [`App.tsx`](../../web/src/App.tsx) memastikan `live_diagnose_pcm` memakai preset aktif UI.
3. **Eliminasi *Layout Thrashing* & *94 Hz VU Render Flood***:
   - [`LiveMicView.tsx`](../../web/src/components/LiveMicView.tsx) membatasi pembaruan React `setVuState` ke `~28 FPS` (`>= 36 ms`, kecuali *clipping*), sementara `recordAudioChunkLevel` & `onPushPcm` tetap menerima seluruh chunk `512`-sampel (`~93,75 Hz`).
   - [`ChordDial.tsx`](../../web/src/components/ChordDial.tsx) melepas pengukuran sinkron `clientWidth`/`scrollWidth` untuk simbol `<= 4` karakter, memakai `requestAnimationFrame` untuk `> 4` karakter, memasang `ResizeObserver` 1× saat mount, serta membungkus `ChordDial`, [`ChordCompositionPanel.tsx`](../../web/src/components/ChordCompositionPanel.tsx), dan [`FretboardSvg.tsx`](../../web/src/components/FretboardSvg.tsx) dengan `React.memo` plus isolasi layer CSS (`will-change: transform`, `contain: layout style / strict`) pada [`analog-studio.css`](../../web/src/styles/analog-studio.css).

---

## 3. Isolasi `1.0×` Pre-AGC, `TuningTracker::update_live`, & Side-Channel Kausal `< 0,05 ms`

1. **Isolasi Penuh Cabang `1.0×` ([`stream.rs`](../../crates/fretcraft-core/src/stream.rs))**:
   - `CqtEngine::push_linear_frames(active_pcm)` selalu memproses audio `1.0×` (pra-AGC). Magnitudo linear `1.0×` tersebut langsung membentuk `raw_log_cqt` dan memberi makan `TuningTracker::update_live` sebelum gain Pre-AGC (`applied_agc_db`) disuntikkan secara eksklusif ke cabang tensor NN `tuned_log_cqt` (*soft limiter* di atas `16,0`).
2. **`TuningTracker::update_live` ([`tuning.rs`](../../crates/fretcraft-core/src/tuning.rs))**:
   - Mempertahankan `TuningTracker::update()` bit-eksak (`300/300` *Golden Vectors*). Pada mode live, ketika `gate_open == false`, akumulator fase membeku, dan pasca `closed_gate_hops >= 96` (`~4,5 dtk` hening) meluruh mulus `× 0,85` menuju `0,0¢` (`|cents| < 0,15 -> 0,0`).
3. **Side-Channel Kausal `< 0,05 ms` pada `1.0×` CQT ([`noise_gate.rs`](../../crates/fretcraft-core/src/noise_gate.rs))**:
   - **Causal HPR (`L_t = 5`, `L_f = 11`)**: `check_broadband_percussive_reject` menolak ketukan bodi & *pick scrape* broadband (`broadband_fill > 0,46 && temporal_harm_ratio < 0,35 && harmonicity_score < min_harmonicity * 1,35`) saat gate belum terbuka.
   - **Intra-Frame Mauch-Dixon Spectral Whitening (`±12` bin, `0 ms` latency)**: `compute_whitened_cqt_1x` menekan kemiringan spektral badan gitar agar fitur side-channel bebas bias frekuensi rendah.
   - **Indeks Polifoni Harmonik-Terkompensasi $N_{\text{eff}} = 1 / \sum p_c^2$**: Mengurangi estimasi harmonik ke-3 (`+19 st`, `-0,78 * fund`) dan ke-5 (`+28 st`, `-0,55 * fund`) dari fundamental kuat sehingga petikan senar tunggal tidak menyamar menjadi akor; mengaktifkan `solo_likely` dengan histeresis bocor (`n_eff < 1,85` naik `+1` maks `12`, else turun `-4`; aktif bila `solo_streak > 6`, **tidak pernah** menutup `gate_open` atau menyalakan flag pada *power chord* `E5`).

---

## 4. Dekoder Hirarkis, Penalti Occam, Penjaga *Slash Octave-Order*, & Anti-Dropout

1. **3 Mode Kosakata Live Mic (`LiveVocabMode`, [`viterbi.rs`](../../crates/fretcraft-core/src/viterbi.rs))**:
   - **`Simple` (`37`-state)**: marginalisasi kualitas ke `Maj`, `Min`, `Power5` (`5`), dan `N`; seluruh *slash* dinonaktifkan.
   - **`Standard` (Default UI, `73`-state)**: `maj, min, 7, maj7, min7, 5, N` + *verified slash* (`aug` & `0,35 * (sus2 + sus4)` dilipat ke `maj`; `hdim7 + dim` ke `min`).
   - **`Pro` (`133`-state penuh + *verified slash*)**: seluruh 12 kualitas dengan penalti ekstensi terkalibrasi (`κ = 1,05` untuk `hdim7/dim/aug/sus2/sus4`; `κ = 0,25` untuk `7/maj7/min7`).
2. **Penalti Occam & *Overtone-Aware `maj7` Check***:
   - Pada `Standard`, ekstensi `7 / min7 / maj7` dikenai penalti Occam `κ = 0,42` nats; apabila `is_maj7_likely_third_overtone` mendeteksi energi `+11 st` didominasi oleh harmonik ke-3 (`+19 st`) dari *Major 3rd* terendah (`e_maj7_fund < 0,25 * e_maj3 && e_maj7_ot > 1,35 * max(e_maj7_fund, 1e-4)`), penalti `maj7` bertambah **`+0,65` nats** (`+0,55` di `Pro`).
3. **Pengawal Bass / *Slash* Universal & Penyelesaian Triad Same-Root**:
   - `bass_log_probs` diperhalus oleh EMA kausal singkat (`α = 0,45`), disaring prior (`Standard: -0,22 / -2,60`, `Pro: -0,20 / -2,20`) dan mask **`verify_octave_order_slash_bass`** (`bins 0..66`, *quarter-tone pooling* `±1` bin, mewajibkan puncak fundamental bass `Y` berada `>= 2` bin di bawah fundamental terendah Root `X`), lalu di-debounce **`confirm_k >= 2` pada semua transisi bass termasuk saat Root berganti** (`live_smoother.rs`).
   - `step_live_gated` menerapkan peralihan cepat adaptif saat `decisive_root_change` (`switch_div = 2,0`), transisi core triad same-root `Maj <-> Min` (`-1,35 nats`), serta penyelesaian `Sus2/Sus4/5 -> Maj/Min` (`-1,15 nats`), sementara `post_decode` melindungi `confirm_streak` aktif & komit triad tegas (`cand_prob >= 0,80`) dari reset `transient_hold_active`, menjaga `is_attack_triad_upgrade` ketat ke `cand_q <= 1`, dan menahan *sustain* gitar aktif melawan *dropout* `N` sesaat (`req_k = 28` saat `sustain_ringing`, lepas `1` hop begitu `!gate_open`).

---

## 5. Verifikasi Empiris (`docs/paper/06_web_benchmark/phase06g_live_precision_eval.json`)

Seluruh angka di bawah dikutip **100% verbatim** dari laporan resmi [`phase06g_live_precision_eval.json`](../paper/06_web_benchmark/phase06g_live_precision_eval.json) (`generated_at = 2026-12-14T09:30:03.041Z`, Playwright Chromium `12/12 PASS`, `0` error konsol/halaman, tanpa melemahkan `synthGuitarWav.ts` maupun `Balanced confirm_k = 2`):

1. **Suite A1 — Triad Akustik Murni (`C -> G -> Am -> F -> D`, Skenario 9)**:
   - **`exact_triad_recall_pct = 99.51%`** (`C: 41/41`, `G: 41/41`, `Am: 41/41`, `F: 39/40 [F5, F]`, `D: 41/41`; target `>= 80%`) — **LULUS**.
   - **`extension_leak_rate_pct = 0.49%`** (target `<= 10,0%`), **`slash_false_positive_rate_pct = 0%`** (target `<= 5,0%`), **`missed_chord_count = 0`** — **LULUS**.
   - **Performa & Latensi E2E**: `dsp_ms.p50 = 0.6 ms` (`p95 = 1`, `mean = 0.606`), `infer_ms.p50 = 14.6 ms` (`p95 = 22.9`, `mean = 15.684`), **`rtf.p50 = 0.325×`** (`p95 = 0.504`, `mean = 0.351`), **`latency_e2e_tentative_ms.p50 = 143.4 ms`** (`mean = 140.74`, `min = 114.9`, `max = 180.4`), **`latency_e2e_lv1_ms.p50 = 220.8 ms`** (`mean = 216.76`, `min = 191.8`, `max = 242.7`), **`latency_e2e_lv2_ms.p50 = 276.8 ms`** (`mean = 275.86`, `min = 261.4`, `max = 291.2`) — seluruhnya lolos jauh di bawah batas `230 / 280 / 320 ms`.
2. **Suite A2 — Ekstensi Disengaja, Power-5, & Verified Slash (`G7, Cmaj7, Am7, E5, D/F#`, Skenario 10)**:
   - **`intentional_7th_recall_pct = 96.24%`** (`G7: 45/45`, `Cmaj7: 44/44`, `Am7: 39/44`; target `>= 70%`) — **LULUS**.
   - **`power5_standard_recall_pct = 100%`** vs `power5_raw_onnx_recall_pct = 57.78%` (`+42.22 pp`).
   - **`slash_df_standard_recall_pct = 45.45%`** (`20/44`) vs `slash_df_raw_onnx_recall_pct = 29.55%` (`+15.90 pp`, unggul atas ONNX mentah).
   - Mode `Simple`: `simple_mode_e5_recall_pct = 100%`, **`simple_mode_slash_count = 0`**.
3. **Suite A3 — Artefak Akustik, Solo `N_eff`, & Arpeggio *Let-Ring* (Skenario 11)**:
   - **`noise_and_artifact_fp_pct = 0%`** (`67` frame squeak/buzz/scrape/noise; target `<= 2,0%`), **`solo_flag_rate_pct = 100%`** (`46` frame melodi tunggal; target `>= 70%`), **`arpeggio_lock_ms = 533.8 ms`** (target `<= 650 ms`).
4. **Suite A4 — Tuning Alternatif (`Drop-D`, `DADGAD`, `Capo 5`), `-25¢` Detune, Silence Reset, & Mobile `390×844` (Skenario 12)**:
   - **`event_recall_pct = 100%`**, **`root_recall_pct = 99.51%`**, **`mean_silence_reset_cents = 0`**, **`silence_noise_fp_pct = 0%`**, `mean_tuning_cents_measured = -25.07`, **`tuning_est_err_cents = 0.07`** (`<= 5,0¢`), **`spurious_changes_per_min = 3.41`** (`<= 8,0/min`), **`mobile_390x844_overflow_px = 0 px`**.
5. **Kepatuhan 6 Pagar Proyek**: `cargo test --workspace` (`33/33` unit test + `300/300` *Golden Vectors* native), `node tests/verify_wasm_parity.mjs` (`300/300` Node-WASM, `batch_max_abs_diff = 4.229492184038008e-6 < 1e-4`), `pnpm --dir web test` (`31/31` Vitest), `scripts/verify_locks.py` (`13/13`), dan `scripts/audit_web_dist.py` (`CLOUDFLARE_DIST_AUDIT=PASS`, `COOP_COEP=OFF`, berkas maks `< 25 MiB`) seluruhnya hijau dengan `0` artefak audio/bobot lokal di Git.
