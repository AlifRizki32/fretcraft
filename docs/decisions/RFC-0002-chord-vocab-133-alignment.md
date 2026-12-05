# RFC-0002: Penyelarasan Penuh Kosakata 133-State `ChordQuality` & `shared/chord_vocab.json` (Tahap 02A)

- **Status**: Disahkan (`Tahap 02A`)
- **Tanggal**: `2026-12-05`
- **RFC Induk**: [`RFC-0001-core-dsp-and-parity-contract.md`](RFC-0001-core-dsp-and-parity-contract.md)
- **Berkas Terkait**: [`crates/fretcraft-core/src/viterbi.rs`](../../crates/fretcraft-core/src/viterbi.rs) · [`crates/fretcraft-core/src/voicing.rs`](../../crates/fretcraft-core/src/voicing.rs) · [`shared/chord_vocab.json`](../../shared/chord_vocab.json) · [`shared/LOCKS.json`](../../shared/LOCKS.json)

---

## 1. Latar Belakang & Keputusan

Pada Tahap 01B, `ChordQuality` di `crates/fretcraft-core/src/viterbi.rs` memakai urutan awal `[Maj, Min, Dom7, Maj7, Min7, Sus2, Sus4, Dim, Aug, Power5, Add9]` yang menyisakan ketidakselarasan dengan spesifikasi akhir kosakata `shared/chord_vocab.json` pada gerbang Tahap 02A (yang menggantikan `add9` dengan **`hdim7`** untuk akor half-diminished `m7b5` pada progresi jazz/GuitarSet serta mengunci indeks urutan ke-11 kualitas).

Sesuai tata kelola RFC pada [`AGENT_RULES.md`](../../AGENT_RULES.md) §8, RFC-0002 ini mengesahkan indeks kanonis `0..10` berikut agar **100% identik** di Rust (`fretcraft-core`), PyO3 (`fretcraft_core`), WASM (`fretcraft-wasm`), Python (`shared/chord_vocab.json`, `python/pcp_baseline.py`), dan evaluator `mir_eval` (`train/eval/audit_gate.py`):

| Indeks (`0..10`) | Variant Rust (`ChordQuality`) | Kualitas Harte (`chord_vocab.json`) | Simbol Tampilan (`suffix()`) | Interval Semitone |
|---|---|---|---|---|
| `0` | `Maj` | `"maj"` | `""` | `[0, 4, 7]` |
| `1` | `Min` | `"min"` | `"m"` | `[0, 3, 7]` |
| `2` | `Dom7` | `"7"` | `"7"` | `[0, 4, 7, 10]` |
| `3` | `Maj7` | `"maj7"` | `"maj7"` | `[0, 4, 7, 11]` |
| `4` | `Min7` | `"min7"` | `"m7"` | `[0, 3, 7, 10]` |
| `5` | `Hdim7` | `"hdim7"` | `"m7b5"` | `[0, 3, 6, 10]` |
| `6` | `Dim` | `"dim"` | `"dim"` | `[0, 3, 6]` |
| `7` | `Aug` | `"aug"` | `"aug"` | `[0, 4, 8]` |
| `8` | `Sus2` | `"sus2"` | `"sus2"` | `[0, 2, 7]` |
| `9` | `Sus4` | `"sus4"` | `"sus4"` | `[0, 5, 7]` |
| `10` | `Power5` | `"5"` | `"5"` | `[0, 7]` |

- State `132` tetap `N` (*No-Chord*), memenuhi invarian **`root=N <=> quality=N <=> bass=N`**.
- Pemetaan OOV terkunci: `add9 -> maj`, `maj6 -> maj`, `min6 -> min`, `9 -> 7`, `maj9 -> maj7`, `min9 -> min7`, `minmaj7 -> min`, `dim7 -> dim`, `7sus4 -> sus4`, `11/13 -> kualitas 7 dasar`, serta `X -> MASK (-100)`.

## 2. Dampak pada Golden Vectors v2 & Binding

- Tiga set vektor DSP (`gv_batch.json`, `gv_stream.json`, `gv_resample.json`) **tidak berubah sama sekali** (*byte-identical*).
- Hanya `gv_decoder.json` (30 vektor dekoder + voicing) yang diregenerasi untuk merefleksikan indeks `0..10` baru + kelas `Hdim7`.
- Binding PyO3 (`fretcraft-py`) dan WASM (`fretcraft-wasm` `pkg-node`/`pkg-web`) dikompilasi ulang dan diverifikasi kembali 300/300 Golden Vectors v2 + kunci Stage-1 `shared/LOCKS.json`.
