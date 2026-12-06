# Audit Lisensi & Ketersediaan Primer — FretCraft v1.2 (Tahap 00)

- **Tanggal Audit Primer**: `2026-12-05`
- **Metode Verifikasi**: Kueri langsung HTTP/REST API (Zenodo API v1, GitHub REST API & `git ls-remote`, Hugging Face Datasets API & raw README, OpenSLR HTML, RWTH Aachen HTML/HEAD, MIT McDermott Lab HTML & inspeksi Central Directory `Audio.zip` via HTTP Range, FreePats raw README/HTML, OSUOSL HEAD & `MuseScore_General_License.md`, Fraunhofer IDMT HTML, MedleyDB HTML, TONE3000 Terms, crates.io API).
- **Aturan Gerbang**: Nol sel berstatus tidak jelas. Seluruh item tergolong tegas ke **HIJAU**, **AMBER** (wajib filter/isolasi eksplisit), atau **MERAH** (ditolak/daftar hitam).

---

## Legenda Status & Tata Kelola Jalur

| Status | Arti Kepatuhan | Jalur A (Akademik / `CC BY-NC-SA 4.0`) | Jalur B (Cleanroom Produksi / `MIT` atau `Apache-2.0`) |
|---|---|---|---|
| **HIJAU** | Lisensi permisif (`CC0-1.0`, `CC BY 4.0`, `MIT`, `Apache-2.0`) terverifikasi langsung pada sumber primer | Boleh | Boleh |
| **AMBER** | Lisensi campuran / berisi subset tak terverifikasi / alat GPL-3.0 terpisah / layanan sedang gangguan | Boleh dengan syarat filter/isolasi ketat | Boleh **HANYA** jika syarat filter/isolasi cleanroom terpenuhi 100% |
| **MERAH** | Melanggar syarat cleanroom (`NC`, `ND`, `SA`, tanpa lisensi, ID keliru, larangan scraping, atau kontaminasi provenance) | **Dilarang** *(kecuali teacher BTC-ISMIR19 yang berstatus AMBER khusus Jalur A)* | **DILARANG KERAS** |

---

## 1. Korpus Utama & Pendukung

| Sumber | URL Primer | ID / DOI / Versi / Commit Hash | HTTP (2026-12-05) | Lisensi Primer Terverifikasi | Tanggal Cek | Status | Redistribusi Bobot | Catatan Audit & Aturan Filter |
|---|---|---|---|---|---|---|---|---|
| **GuitarSet** | `https://zenodo.org/records/3371780` | `DOI:10.5281/zenodo.3371780` (`v1.1.0`, `2019-08-20`, 5 berkas) | 200 | `CC BY 4.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | 360 rekaman gitar akustik + anotasi akor & fret JAMS; atribusi wajib pada `NOTICE`/dokumentasi. |
| **Guitar-TECHS** | `https://zenodo.org/records/14963133` | `DOI:10.1109/ICASSP49660.2025.10887996` (Zenodo `14963133`, `2025-04-06`, 9 berkas) | 200 | `CC BY 4.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | Gitar elektrik multi-hardware (teknik, akor, tangga nada, ekses audio DI/amp); atribusi wajib. |
| **EGSet12** | `https://zenodo.org/records/11406378` | `DOI:10.48550/arXiv.2405.14679` (Zenodo `11406378`, `2024-06-01`, 37 berkas) | 200 | `CC BY 4.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | 12 performa solo gitar elektrik untuk evaluasi dan validasi gitar elektrik bersih. |
| **EGFxSet** | `https://zenodo.org/records/7044411` | `DOI:10.5281/zenodo.7044411` (`Version 1.0`, `2022-09-02`, 14 berkas) | 200 | `CC BY 4.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | Nada gitar elektrik melalui pedal efek fisik nyata (distorsi, modulasi, delay, reverb). |
| **`severyn-k/isolated-guitar-chords`** *(Sumber Primer)* | `https://huggingface.co/datasets/severyn-k/isolated-guitar-chords` | HF SHA `873968c2499d528e57e9909001d4329917f3d677` (`2025-12-12`, 782 berkas) | 200 | `CC BY 4.0` pada kartu dataset; folder `Noise/` berisi klip Freesound pihak ketiga tanpa metadata lisensi individual (`196463__paulw2k__...`, `473616__jimmygian__...`) | 2026-12-05 | **AMBER** | **Ya bersyarat** (Jalur A & B, **WAJIB buang folder `Noise/`**) | Rekaman Fender FA-15. Hanya kelas akor gitar yang boleh masuk pipeline; skrip Tahap 02 wajib menyingkirkan seluruh berkas di `Train/Noise/` dan `Test/Noise/`. |
| **`rodriler/isolated-guitar-chords`** *(Mirror Sekunder)* | `https://huggingface.co/datasets/rodriler/isolated-guitar-chords` | HF SHA `07371b25b9cdd830638c4ffd5ed8b8a150d7f696` (`2026-02-12`, 903 MB) | 200 | `CC BY 4.0` (mirror identik dari `severyn-k`, turut memuat folder `Noise/`) | 2026-12-05 | **AMBER** | **Ya bersyarat** (hanya cadangan jika `severyn-k` gagal diakses; **dilarang digabung ganda** & wajib buang `Noise/`) | Re-upload identik dataset Fender FA-15; penggabungan keduanya akan menyebabkan *data leakage* train/test. |
| **SFZ CC0: `emilyguitar`** | `https://github.com/sfzinstruments/karoryfer.emilyguitar` | Commit `b4920dc662fd9cad6dcaccdeecffdd91c8725d8c` | 200 | `CC0-1.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | Instrumen SFZ gitar akustik domain publik untuk sintesis Tahap 02. |
| **SFZ CC0: `shinyguitar`** | `https://github.com/sfzinstruments/karoryfer.shinyguitar` | Commit `57243cca85277dbcc120ce17c6178032f93c80f3` | 200 | `CC0-1.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | Instrumen SFZ gitar elektrik domain publik untuk sintesis Tahap 02. |
| **SFZ CC0: `blackgreen`** (`karoryfer.black-and-green-guitars`) | `https://github.com/sfzinstruments/karoryfer.black-and-green-guitars` | Commit `b3b3249d37dc977a1a297bd2dc053e6d9b6b805c` | 200 | `CC0-1.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | Catatan URL: nama repo resmi adalah `karoryfer.black-and-green-guitars` (slug lama `karoryfer.blackgreen` mengembalikan HTTP 404). |
| **SFZ CC0: `freepats` (Classical & Electric FSBS)** | `https://github.com/freepats/spanish-classical-guitar` & `https://github.com/freepats/electric-guitar-FSBS-clean` (`https://freepats.zenvoid.org/Guitar/acoustic-guitar.html`) | Classical `6f4eb1b092acc88f5448cea1a0001bd07b971af8` (`2019-06-18`); FSBS-clean `192cf0d9bf2c4ba6ead8e3524ba3f78818e4fe91` (`2026-08-07`) | 200 | `CC0-1.0` (terverifikasi pada `README.md` & `README.txt` primer) | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | Gitar klasik nilon & Fender elektrik clean domain publik. |
| **`MuseScore_General.sf3`** | `https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3` (`MuseScore_General_License.md`) | `v0.2` (`2020-05-13`, Last-Modified `2020-07-10`, `39.900.972` B) | 200 | `MIT` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B; sertakan notice MIT FluidR3/MuseScore) | SoundFont General MIDI untuk sintesis pengiring/multitrack di Tahap 02. |
| **`tombatossals/chords-db`** | `https://github.com/tombatossals/chords-db` | Commit `df06fa7b425cf5fd29485ff6591236b3557e3fac` | 200 | `MIT` | 2026-12-05 | **HIJAU** | **Ya** (boleh dibundel di runtime `MIT`/`Apache-2.0`) | Dipakai khusus sebagai anchor *open-chord* pada tuning `EADGBE` di `voicing.rs`. |

---

## 2. Pengganti Noise / RIR & Ekspansi Domain

| Sumber | URL Primer | ID / DOI / Versi / Commit Hash | HTTP (2026-12-05) | Lisensi Primer Terverifikasi | Tanggal Cek | Status | Redistribusi Bobot | Catatan Audit & Aturan Filter |
|---|---|---|---|---|---|---|---|---|
| **MUSAN** | `https://www.openslr.org/17/` | `OpenSLR SLR17` (`musan.tar.gz`, 11 GB) | 200 | `CC BY 4.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | Pengganti resmi noise latar menggantikan DEMAND (`CC BY-SA 3.0`). |
| **FSD50K (Subset CC0)** | `https://zenodo.org/records/4060432` | `DOI:10.5281/zenodo.4060432` (`v1.0`, `2020-10-02`, 11 berkas) | 200 | Lisensi per-klip Freesound campuran (`other-at`: CC0, CC BY, CC BY-NC, Sampling+) | 2026-12-05 | **AMBER** | **Ya bersyarat** (Jalur A & B, **HANYA subset klip berlisensi `CC0`**) | Skrip ingest Tahap 02 wajib memparsing metadata JSON/CSV FSD50K dan hanya meloloskan klip `CC0` (memblokir keras `CC BY-NC` & `Sampling+`). |
| **`PaRIRset` (tag `d1`/`d2`/`d3`)** | `https://huggingface.co/datasets/enricguso/parirset` | HF SHA `bb65010f3a0314fa27efe4f7ad60bd549f170f87`, `DOI:10.57967/hf/9774` (`arXiv:2607.27828`) | 200 | `CC0-1.0` untuk rekaman asli PaRIRset (`d1_orig`, `d1_auN`, `d2_capNN`, `d3_bfNN`, `test/*_test.wav`); **PERINGATAN**: `train/` ikut membundel berkas `GP_ACE`, `GP_MIT`, `GP_SLR28` | 2026-12-05 | **AMBER** | **Ya bersyarat** (Jalur A & B, **WAJIB whitelist hanya tag `d1_*`, `d2_*`, `d3_*`, `test/*_test.wav`**) | **Temuan audit kritis**: folder `train/` PaRIRset menggabungkan RIR pihak ketiga (`GP_MIT` berasal dari MIT IR Survey yang tidak berlisensi). Tahap 02 wajib memfilter keras hanya tag `d1_*`, `d2_*`, `d3_*`, dan `test/*_test.wav`. |
| **OpenAIR** | `https://www.openair.hosted.york.ac.uk/` (mirror `https://www.openairlib.net/`) | OpenAIR Library (University of York) | **502** *(Bad Gateway)* | `Creative Commons` per-aset (mayoritas `CC BY 4.0`, bervariasi per kontributor) | 2026-12-05 | **AMBER** | **Ya bersyarat** (hanya jika server pulih & tiap berkas terverifikasi `CC0`/`CC BY`) | Server York mengalami HTTP 502 saat audit primer (`2026-12-05`). Tidak dijadikan ketergantungan wajib; RIR utama bertumpu pada `PaRIRset (d1-d3)`, `AIR v1.4`, dan `SLR28`. |
| **AIR v1.4** | `https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/aachen-impulse-response-database/` (`https://www.iks.rwth-aachen.de/fileadmin/user_upload/downloads/forschung/tools-downloads/air_database_release_1_4.zip`) | Release `v1.4` (`2020-09-28`, `202.650.373` B) | 200 | `MIT` (dinyatakan eksplisit pada halaman primer RWTH Aachen & file lisensi di dalam arsip) | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | RIR ruangan nyata (kantor, aula, tangga, koridor, ponsel); arsip ZIP langsung tersedia. |
| **OpenSLR SLR28 (`simulated_rirs` + `pointsource_noises`)** | `https://www.openslr.org/28/` | `OpenSLR SLR28` (`rirs_noises.zip`, `61.880` entri ZIP) | 200 | `Apache-2.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | RIR tersimulasi dan noise point-source `16 kHz` berlisensi bersih `Apache-2.0` untuk Jalur B. |
| **OpenSLR SLR28 (`real_rirs_isotropic_noises` — 417 WAV)** *(Audit Pasca-02B)* | `https://www.openslr.org/28/` | `SLR28 real_rirs_isotropic_noises`: `184` `RWCP_*`, `126` `RVB2014_*`, `107` `air_*` | 200 | Campuran (`air`: `MIT`; `RWCP` historis riset non-komersial) | 2026-12-06 | **AMBER** *(Keputusan Pengguna Jalur B)* | **Hanya jika `RWCP`/`RVB2014` dibuang atau disetujui riset** | **Temuan audit pasca-02B (`seed=42`)**: dari `40` *real RIR* SLR28 yang terambil acak di `build_02b_shards.py`, tercatat **`18` `RWCP_*` (`5,00%` dari pool 360 RIR)**, **`10` `RVB2014_*` (`2,78%`)**, dan **`12` `air_*` (`3,33%`)**. Jangan jalankan ulang 02B dulu — dilapori eksplisit untuk keputusan pengguna sebelum rilis bobot Jalur B komersial ketat (`MIT`). |
| **MIT IR Survey (`Audio.zip`)** | `https://mcdermottlab.mit.edu/Reverb/IR_Survey.html` & `https://mcdermottlab.mit.edu/Reverb/IRMAudio/Audio.zip` | `Audio.zip` (`11.660.005` B, 275 entri ZIP; Traer & McDermott, PNAS 2016) | 200 | **NIHIL (*All Rights Reserved* secara bawaan)** — inspeksi langsung HTML & Central Directory `Audio.zip` menunjukkan **0 berkas `LICENSE`/`README`** (hanya 270 WAV + `.DS_Store`/`__MACOSX`) | 2026-12-05 | **MERAH (GANTI)** | **Tidak** | Klaim `CC BY 4.0` hanya ditemukan pada situs pihak ketiga/mirror tak resmi, bukan di halaman MIT atau isi `Audio.zip`. Digantikan oleh `PaRIRset (d1-d3)`, `AIR v1.4`, dan `SLR28`. |
| **Slakh2100** | `https://zenodo.org/records/4599666` | `DOI:10.5281/zenodo.4599666` (`2019-10-20`) | 200 | `CC BY 4.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B) | 2100 trek multitrack sintetis (stem gitar + mix) untuk generalisasi konteks band. |
| **SPDMX (+ PDMX)** | Kode: `https://github.com/pnlong/SPDMX`; Induk PDMX: `https://zenodo.org/records/13763756` | SPDMX Commit `46ee7c70056c7517f6844e4e051bf76e590926db`; PDMX `DOI:10.5281/zenodo.13763756` | 200 | Kode `MIT`; PDMX/SPDMX Audio `CC BY 4.0` | 2026-12-05 | **HIJAU** | **Ya** (Jalur A & B; gunakan jalur sintesis FluidSynth + SFZ CC0/SF3 MIT, hindari backend neural DDSP pihak ketiga jika bobotnya non-cleanroom) | Ekspansi domain multitrack dari skor domain publik MuseScore. |

---

## 3. Teacher Model & Perkakas DSP

| Sumber | URL Primer | ID / DOI / Versi / Commit Hash | HTTP (2026-12-05) | Lisensi Primer Terverifikasi | Tanggal Cek | Status | Redistribusi Bobot | Catatan Audit & Aturan Isolasi |
|---|---|---|---|---|---|---|---|---|
| **BTC-ISMIR19 (Kode)** | `https://github.com/jayg996/BTC-ISMIR19` | Commit `2682317be668032e6e4b269ded36adaa2ad57df0` | 200 | `MIT` (kode sumber) | 2026-12-05 | **HIJAU** *(Kode)* | N/A (kode referensi offline) | Kode arsitektur & skrip inferensi berlisensi MIT. |
| **BTC-ISMIR19 (Bobot Pretrained)** | `https://github.com/jayg996/BTC-ISMIR19` *(bagian Data pada README)* | Commit `2682317be668032e6e4b269ded36adaa2ad57df0` | 200 | **Non-Cleanroom** (dilatih pada audio berhak cipta Isophonics, Robbie Williams, UsPop2002 dari layanan musik online) | 2026-12-05 | **AMBER** *(Jalur A saja)* | **Hanya Jalur A (`CC BY-NC-SA 4.0`)**; **DILARANG di Jalur B** | Diperbolehkan semata-mata sebagai teacher distilasi untuk eksperimen akademik Jalur A; terisolasi penuh dari Jalur B. |
| **`spotify/pedalboard`** | `https://github.com/spotify/pedalboard` | Commit `ef2aa99cfd1f3e8fa27b253756036fdbcf229eec6` | 200 | `GPL-3.0` | 2026-12-05 | **AMBER** *(Isolasi Offline)* | **Ya** (keluaran WAV augmentasi & bobot model terlatih tidak terkena copyleft selama tidak menautkan/mengimpor `pedalboard` di runtime) | Wajib dijalankan **eksklusif** sebagai proses/skrip offline Tahap 02. Dilarang masuk `requirements` runtime, `crates/fretcraft-core`, WASM, atau repo distribusi MIT/Apache-2.0. |
| **`rubato` (Rust Crate)** | `https://crates.io/crates/rubato` (`https://github.com/HEnquist/rubato`) | `v5.1.0` | 200 | `MIT OR Apache-2.0` | 2026-12-05 | **HIJAU** | **Ya** (runtime `MIT/Apache-2.0`) | Resampler resmi di `crates/fretcraft-core` (`sinc_len = 64`). |

---

## 4. Daftar Hitam Eksplisit (MERAH — DILARANG MASUK PIPELINE)

| Sumber | URL Primer | ID / DOI / Commit Hash | HTTP (2026-12-05) | Lisensi Primer Terverifikasi | Tanggal Cek | Status | Redistribusi Bobot | Alasan Penolakan Eksplisit |
|---|---|---|---|---|---|---|---|---|
| **Spotify Basic Pitch** | `https://github.com/spotify/basic-pitch` | Commit `fa5997af0a8210982619003269994a1be25eddf3` (`arXiv:2203.09893`) | 200 | Kode `Apache-2.0`, namun bobot pretrained dilatih pada **MedleyDB** (`CC BY-NC-SA 4.0`) dan campuran korpus non-cleanroom | 2026-12-05 | **MERAH** | **Tidak** | Kontaminasi provenance data latih NC-SA pada bobot model; dilarang untuk pseudo-labeling atau distilasi. |
| **IDMT-SMT-Guitar** | `https://zenodo.org/records/7544110` | `DOI:10.5281/zenodo.7544110` (`2023-01-17`) | 200 | `CC BY-NC-ND 4.0` | 2026-12-05 | **MERAH** | **Tidak** | Mengandung klausul *NonCommercial* (`NC`) dan *NoDerivatives* (`ND`) yang melarang pelatihan model turunan komersial/terbuka. |
| **IDMT-SMT-Chords** | `https://zenodo.org/records/7544213` (`https://www.idmt.fraunhofer.de/en/publications/datasets/chords.html`) | `DOI:10.5281/zenodo.7544213` | 200 | `CC BY-NC-ND 4.0` | 2026-12-05 | **MERAH** | **Tidak** | Dibatasi khusus untuk evaluasi non-komersial dengan larangan karya turunan (`NC-ND`). |
| **Bobot ChordMini** | `https://github.com/ptnghia-j/ChordMini` | Commit `aa6e3a8d7b017f082fd2aaff9329d5c26af49c03` (`arXiv:2602.19778`) | 200 | Kode `MIT`, tetapi bobot pretrained (`btc_model_best.pth`, `2e1d_model_best.pth`, `btc_model_large_voca.pt`) dilatih/didistilasi dari teacher BTC & dataset berlabel yang dibatasi hak cipta | 2026-12-05 | **MERAH** | **Tidak** | README primer menyatakan dataset berlabel disembunyikan karena kendala hak cipta + menggunakan teacher BTC non-cleanroom. |
| **DEMAND** | `https://zenodo.org/records/1227121` | `DOI:10.5281/zenodo.1227121` (`v1.0`, `2013-06-09`) | 200 | **`CC BY-SA 3.0 Unported`** (dinyatakan di teks lisensi penulis; bertentangan dengan tag metadata Zenodo `cc-by-4.0`) | 2026-12-05 | **MERAH** | **Tidak** | Klausul copyleft *ShareAlike* (`SA`) + konflik lisensi primer vs metadata Zenodo; digantikan oleh `MUSAN (SLR17)` dan `FSD50K` subset CC0. |
| **Zenodo ID `7791968` (ID Keliru)** | `https://zenodo.org/records/7791968` | `DOI:10.5281/zenodo.7791968` (`Thomas-Loudis/gsynth v0.9.5`) | 200 | `other-open` (perangkat lunak geofisika gravity/Earth tides) | 2026-12-05 | **MERAH** | **Tidak** | Catatan ID keliru: bukan dataset gitar/sintesis audio melainkan perangkat lunak geofisika medan gravitasi bumi. |
| **MUSDB18 / MUSDB18-HQ** | `https://zenodo.org/records/1117372` & `https://zenodo.org/records/3338373` | `DOI:10.5281/zenodo.1117372` & `DOI:10.5281/zenodo.3338373` | 200 | `other-nc` (riset non-komersial) | 2026-12-05 | **MERAH** | **Tidak** | Terbatas riset non-komersial & hak cipta rekaman master; tidak kompatibel dengan Jalur B `MIT/Apache-2.0`. |
| **MoisesDB** | `https://github.com/moises-ai/moises-db` | Commit `1fbc5c784e24c6f0eb826d7ee782b53a5964b9b6` | 200 | `CC BY-NC-SA 4.0` | 2026-12-05 | **MERAH** | **Tidak** | Terikat klausul *NonCommercial* (`NC`) dan *ShareAlike* (`SA`). |
| **MedleyDB** | `https://medleydb.weebly.com/downloads.html` | NYU MARL MedleyDB (`v1`/`v2`) | 200 | `CC BY-NC-SA 4.0` | 2026-12-05 | **MERAH** | **Tidak** | Terikat klausul *NonCommercial* (`NC`), *ShareAlike* (`SA`), serta larangan republishing tanpa persetujuan. |
| **Bulk Scraping TONE3000** | `https://www.tone3000.com/terms` | TONE3000 Terms of Service (cek `2026-12-05`) | 200 | Proprietary Platform ToS | 2026-12-05 | **MERAH** | **Tidak** | Bagian *Prohibited Activities* melarang keras *Systematic downloading*, *Bulk collection*, *Data mining*, serta *Commercial redistribution*. |

---

## 5. Ringkasan Kepatuhan Gerbang Tahap 00

1. **Kelengkapan Audit**: Seluruh 29 entri di atas telah diverifikasi langsung melalui endpoint primer pada `2026-12-05` dengan **0 sel berstatus tidak jelas**.
2. **Penjagaan Cleanroom Jalur B (`MIT` / `Apache-2.0`)**: Tahap 02 wajib menerapkan 4 gerbang filter otomatis pada skrip ingest:
   - `severyn-k/isolated-guitar-chords`: eksklusi mutlak folder `Noise/` (dan tidak menggabungkan `rodriler` secara ganda).
   - `FSD50K`: whitelist hanya klip berlisensi `CC0`.
   - `PaRIRset`: whitelist hanya tag `d1_*`, `d2_*`, `d3_*`, dan `test/*_test.wav` (blokir keras `GP_ACE`, `GP_MIT`, `GP_SLR28`).
   - `spotify/pedalboard` (`GPL-3.0`): isolasi proses offline terpisah, nol impor di runtime/distribusi.
3. **Penggantian Aman RIR & Noise**: `DEMAND` dan `MIT IR Survey` resmi dieliminasi dan digantikan oleh `MUSAN (SLR17)`, `FSD50K (CC0)`, `PaRIRset (d1-d3)`, `AIR v1.4`, dan `OpenSLR SLR28`.
