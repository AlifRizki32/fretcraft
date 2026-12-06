# Aturan Penyusunan & Reprodusibilitas Manuskrip Paper — FretCraft v1.2

> **Berlaku untuk**: [`docs/paper/`](./) (`logs/`, `tables/`, `figs/`, `EXPERIMENT_LOG.md`, dan naskah final Tahap 07)

1. **Sumber Kebenaran Tunggal (*Artifact-Only Sourcing*)**:
   - Seluruh angka kinerja (`root`, `majmin`, `mirex`, `triads`, `sevenths`, `tetrads`, fragmentasi/menit, ECE, latensi E2E, parameter model, dan statistik AB/BA User Study) WAJIB dibaca secara programatik dari berkas JSON/CSV resmi di `docs/paper/logs/` dan `docs/paper/tables/`.
   - **Dilarang keras** menyalin angka secara manual, membulatkan tanpa mencatat presisi mentah sumber, atau mencantumkan angka perkiraan sebagai hasil eksperimen.
   - Setiap **estimasi anggaran** (mis. perkiraan jam GPU sebelum eksekusi penuh) wajib ditandai eksplisit sebagai `[ESTIMASI DRY-RUN]`.

2. **Keterlacakan & Pembekuan Kontrak (`shared/LOCKS.json`)**:
   - Setiap log JSON/CSV eksperimen wajib menyertakan `git_commit`, `schema_version`, `stage`, dan hash artefak kontrak dari [`shared/LOCKS.json`](../../shared/LOCKS.json).
   - Evaluasi P1/P2/P3 WAJIB memakai [`train/eval/audit_gate.py`](../../train/eval/audit_gate.py) yang terkunci dengan label Harte asli (`mir_eval.chord`) dan melaporkan **`comp`**, **`solo`**, dan **`all`** secara terpisah.

3. **Isolasi Ketat Jalur A vs Jalur B**:
   - **Jalur B (`MIT`/`Apache-2.0` Cleanroom)** dan **Jalur A (`CC BY-NC-SA 4.0` + Distilasi `BTC-ISMIR19`)** harus dilaporkan dalam kolom/baris terpisah tanpa pencampuran bobot maupun hasil klaim cleanroom.

4. **Standar Grafik Publikasi (`docs/paper/figs/`)**:
   - Setiap gambar diproduksi ulang deterministik oleh skrip di `train/eval/` dalam dua format: **PNG `300 DPI`** dan **PDF vektor**, memakai palet ramah buta warna (*Okabe-Ito*) serta label terbaca tanpa tumpang tindih.

5. **Integritas Bibliografi & Verifikasi Crossref 100%**:
   - Seluruh sitasi ilmiah pada naskah Tahap 07 wajib divalidasi langsung terhadap metadata primer (API Crossref / arXiv / Zenodo) dengan nol DOI rusak atau referensi fiktif.
