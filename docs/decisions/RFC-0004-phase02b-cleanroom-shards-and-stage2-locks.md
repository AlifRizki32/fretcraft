# RFC-0004: Tahap 02B Cleanroom FP16 Shards, Data Calibration, & Kunci Penuh Stage-2 `LOCKS.json`

- **Status**: Diterima & Terkunci pada `shared/LOCKS.json` (`locked_stage = "02B"`)
- **Tanggal**: `2026-12-06`
- **Tahap Terkait**: Tahap 02B (`johndoee32/fretcraft-02b-shards`, `johndoee32/fretcraft-02b-labels`)
- **Rujukan**: [`RFC-0002`](RFC-0002-chord-vocab-133-alignment.md), [`RFC-0003`](RFC-0003-five-zone-kaggle-orchestration-and-corpus-audit.md), [`AUDIT.md`](../licenses/AUDIT.md)

---

## 1. Ringkasan Eksekutif & Zona 3 Persisten

Seluruh pekerjaan berat Tahap 02B dieksekusi 100% di **Kaggle CPU Cloud (`enable_gpu: false`, `0,0` jam GPU terpakai)** dengan **0 byte** audio atau shard fitur ditarik ke laptop lokal (hanya 3 artefak JSON/CSV ringan total `209,3 KB`):

1. **`johndoee32/fretcraft-02b-shards`** *(4.906,63 detik CPU, `2,720 GiB <= 4,0 GB`)*:
   - Mengekstrak **fitur `log1p` FP16 mentah** (`144` bin `D2–C#8`, *tanpa normalisasi fold* agar satu set shard melayani seluruh 6 fold LOPO tanpa kebocoran dan tetap kompatibel dengan augmentasi online `±5` semitone / `±40` cent / `-20..+6` dB di Tahap 04).
   - Menulis keempat jendela kausal `fretcraft_core.CqtEngine` dalam berkas terpisah:
     - `student_sym_hann_fp16.bin` (`643.423.680` B)
     - `student_asym_dual_hann_fp16.bin` (`643.423.680` B)
     - `student_causal_gammatone_fp16.bin` (`643.423.680` B)
     - `student_hybrid_asym_vqt_fp16.bin` (`643.423.680` B)
   - Mengisolasi penuh fitur Teacher **Jalur A (`CC BY-NC-SA 4.0`)** `librosa.cqt` (`C1`, `hop=2048`, `10,77 fps`, `144` bin FP16) pada berkas tersendiri `track_a_teacher_c1_2048_fp16.bin` (`322.502.976` B).
   - Menyertakan indeks `shards_index.json` (`1.755.388` B) dan statistik per-fold bebas-bocor `shared/norm_stats.json` (`205.311` B).
2. **`johndoee32/fretcraft-02b-labels`** *(36,62 detik CPU, `0,0` jam GPU)*:
   - Memverifikasi bahwa skrip awal v3 sempat mengambil tier `instructed` pada JAMS GuitarSet alih-alih tier `performed` (`semi-automatic`); perbaikan langsung diterapkan pada `build_02b_shards.py` (memilih `performed` 100%, selaras `stage_02a_analyze.py`) dan dijalankan lewat kernel ringan `fretcraft-02b-labels` (`360/360` induk GuitarSet + `720` salinan augmentasi = `1.080` klip relabeled -> `labels_i16.bin`, `22.341.100` B, SHA-256 `0cd9fbadb6f16762da59d821953cd017a502faa07d3590664d739dc65f8528d5`).
   - Total gabungan artefak aktif Tahap 02B tetap **`2.920.508.437` B (`2,720 GiB <= 4,0 GB`)**.

---

## 2. Kalibrasi Data Berbasis Temuan Empiris Tahap 02A

Mengacu langsung pada distribusi empiris `phase02a_corpus_audit.json` (100% *performed* GuitarSet, `0,0` detik kelas `N`):

1. **Injeksi Kelas `N` (*No-Chord*) Eksplisit (`0,0% -> 10,87–12,61%`)**:
   - Menyintesis `84` klip `N` dedikasi (hening/room tone, noise point-source `SLR28`, speech `LibriSpeech dev-clean`, perkusi non-harmonik Channel 9 via `MuseScore_General.sf3`, klik senar teredam) ditambah jeda pembuka/penutup progresi akor (`root=12, quality=11, bass=12, state=132`), menghasilkan **`12,61%`** kelas `N` pada rata-rata `P1_LOPO` train (`10,87%` pada gabungan bersih & train penuh).
2. **Upsampling 5 Kualitas Sangat Langka, `5`, & Slash Inversions**:
   - Memakai `fretcraft_core.VoicingSolver` + 5 repositori SFZ `CC0-1.0` (`python_sfz_multisample_engine`) & `fluidsynth` (`MuseScore_General.sf3` `MIT`), `dim` naik dari `0,15% -> 6,58%`, `aug` `0,29% -> 6,45%`, `sus2` `2,19% -> 6,54%`, `sus4` `1,98% -> 6,56%`, `hdim7` `2,56% -> 6,85%`, `5` terkalibrasi `9,20%`, dan *slash inversions* `28,47%` pada `P1_LOPO` train (`4.3469` jam sintesis bersih dalam `540` klip).
3. **Alternate Tuning (`26,11%`) & Label Concert-Pitch Eksak**:
   - Komposisi harmonik sintesis (`3.8424` jam): `EADGBE` `73,89%`, `Eb Standard` `8,20%`, `Drop-D` `6,23%`, `Open G` `6,07%`, `DADGAD` `5,61%` (**total alternate tuning `26,11%`**, berada tepat dalam rentang `25–30%`). Seluruh label akar & bas dihitung dari nada MIDI terendah yang benar-benar berbunyi pada *concert pitch*.
4. **Kurikulum Augmentasi Offline Terisolasi (`68,8%` Solo : `31,2%` Full-Band) — Khusus Train**:
   - `K = 2` salinan augmentasi (`720` GuitarSet + `1.080` Synth) HANYA pada kandidat train (`val` & `test` P1/P2 serta `isolated-guitar-chords` P3 nol augmentasi).
   - `68,75%` (`1.122` klip) rantai solo `spotify/pedalboard` + clipping asimetris + IR kabinet + RIR ruang bersih + noise latar; `31,25%` (`510` klip) *synthetic full-band* dengan bas & drum `MuseScore_General.sf3` selaras akor/tempo + interferensi vokal `0–15 dB` SNR.
5. **Audit Anotasi `Guitar-TECHS` (Masking Ketat `-100`)**:
   - Inspeksi 68 berkas `.mid` `Guitar-TECHS` di `annotations.tar.gz` memastikan hanya terdapat trek MIDI not per-senar heksafonik (`midi_chord_text_markers_found = 0`) tanpa label akor Harte eksplisit; seluruh frame `136` klip `Guitar-TECHS` dimasking ketat `IGNORE_INDEX = -100`.

---

## 3. Kepatuhan Lisensi Cleanroom & Isolasi `GPL-3.0`

- **Filter RIR & Noise**:
  - `enricguso/parirset`: **`760`** WAV berlisensi `CC0-1.0` terverifikasi (`train/00..01*_d{1,2,3}_*.wav` & `test/*_test.wav`); **`0` `GP_MIT`, `0` `GP_ACE`, `0` `GP_SLR28`**.
  - `AIR v1.4` (`MIT`, `219` berkas) + `OpenSLR SLR28` (`Apache-2.0`, `120` simulated RIR + `40` real RIR + `120` noises) -> `360` RIR terkurasi.
  - `LibriSpeech dev-clean` (`OpenSLR SLR12`, `CC BY 4.0`, `140` klip bicara) sebagai sumber *speech interference* setelah stream `musan.tar.gz` terputus sebelum folder `speech/`.
  - **`0` `DEMAND`, `0` `MIT IR Survey`, `0` `TONE3000`**.
- **Checkout Biner Aman `karoryfer.black-and-green-guitars`**:
  - Teridentifikasi `.gitattributes` berisi `* text eol=crlf` merusak arsip ZIP GitHub pada header WAV biner (`0x0a -> 0x0d 0x0a`); mitigasi permanen memakai `git clone` dengan `.git/info/attributes` (`*.wav -text`) pada commit terpin `b3b3249d37dc977a1a297bd2dc053e6d9b6b805c`.
- **IR Kabinet Gitar Fisik-Terpemodelan (`CC0-1.0`)**:
  - Kandidat GitHub `Celestion-Vox-Blue-IR-Collection-2026` terdeteksi berisiko merek dagang/lisensi komersial tak terverifikasi dan `TONE3000` terlarang; digantikan oleh **8 IR kabinet *minimum-phase* `CC0-1.0` biquad+pantulan kabinet internal** (`generate_cleanroom_cabinet_irs`).
- **Isolasi `spotify/pedalboard` (`GPL-3.0`)**:
  - Terisolasi mutlak hanya di `train/data/augment_offline.py` (`0` referensi di `crates/`, `python/`, `train/eval/`).

---

## 4. Kunci Penuh `shared/LOCKS.json` Stage-2

Seluruh artefak Fase 01B + Fase 02 (`13` berkas terkunci, `0` berstatus `pending_stage_02`) dikunci SHA-256-nya lewat `python scripts/verify_locks.py --write --stage 2`:
- Stage 01B (`7` berkas): 4 Golden Vectors v2 + `RFC-0001` + `RFC-0002` + `RFC-0003`.
- Stage 02 (`6` berkas): `shared/chord_vocab.json`, `shared/split_manifest.json`, `shared/norm_stats.json`, `train/eval/audit_gate.py`, `docs/paper/tables/baseline_pcp.csv`, dan `RFC-0004` (`docs/decisions/RFC-0004-phase02b-cleanroom-shards-and-stage2-locks.md`).
