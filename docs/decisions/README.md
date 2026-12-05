# Architecture Decision Records (RFC) — FretCraft v1.2

Direktori ini menyimpan seluruh *Request for Comments* (RFC) dan keputusan arsitektur formal proyek FretCraft.

## Aturan Penamaan & Perubahan Kontrak
- Penamaan berkas wajib mengikuti pola `RFC-XXXX-<slug>.md` (misal `RFC-0001-dsp-cqt-contract.md`).
- Setiap perubahan terhadap kontrak yang sudah dikunci oleh SHA-256 di [`shared/LOCKS.json`](../../shared/LOCKS.json) (parameter DSP, kosakata 133 state + Bass, skema tensor ONNX, atau parameter ergonomi voicing) **wajib** disahkan terlebih dahulu melalui dokumen RFC baru sebelum menyentuh kode inti di `crates/fretcraft-core` atau frontend web.
- Setiap RFC minimal memuat: konteks masalah, alternatif yang dipertimbangkan, keputusan yang diambil, dampak ke paritas PyO3/WASM/ONNX, dan rencana verifikasi regresi.
