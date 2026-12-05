# Shared Contracts & Lock Registry — FretCraft v1.2

Direktori `shared/` menyimpan kontrak lintas-bahasa (Rust Core ↔ Python/PyO3 Training ↔ WASM/TypeScript Web Runtime):

- `LOCKS.json` *(akan dibuat dan dikunci pada Tahap 01B)*: Berkas kunci SHA-256 yang mematok versi kanonis untuk:
  1. Kontrak DSP frontend (`sample_rate`, `rubato` `sinc_len=64`, CQT 144-bin `D2–C#8`, `24 bpo`, `hop=1024`, Polyphase Half-Band IIR orde-7 `80 dB`, tipe jendela kausal terpilih dari ablasi, `log1p`, dan statistik normalisasi per-fold/inferensi).
  2. Parameter pelacakan tuning (`tuning.rs`: pita `< 1,2 kHz`, EMA `T_half = 2,0 s`, `|z| > 0,55`, Lanczos-3 6-tap).
  3. Kosakata dekoder 133 state (`12 Root × 11 Quality + N`) + Bass terkondisi (`viterbi.rs`) dan parameter HSMM (`D_max = 64`, `p_tail`).
  4. Tabel tuning & profil ergonomi (`voicing.rs`: EADGBE, Drop-D, Eb, DADGAD, Open G, skala `648 mm`, Smart Auto-Capo `0..7`).
  5. Skema I/O model `FretCraftNet-Tiny` ONNX (nama tensor, bentuk, opset, dan digest SHA-256 bobot terpin commit-hash Hugging Face).
- Dilarang mengubah `LOCKS.json` secara sepihak tanpa RFC di [`docs/decisions/`](../docs/decisions/README.md).
