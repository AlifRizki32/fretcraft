"""Cross-runtime parity test suite for all 300 Golden Vectors v2 (Rust <-> PyO3 <-> Node-WASM)."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

import fretcraft_core

ROOT = Path(__file__).resolve().parent.parent
GV_DIR = ROOT / "shared" / "golden_vectors"


def _lcg_jump_params(a: int, c: int, steps: int) -> tuple[int, int]:
    """Computes `(A, C)` such that `x_{n+steps} = (A * x_n + C) mod 2^32`."""
    cur_a, cur_c = a, c
    acc_a, acc_c = 1, 0
    k = steps
    while k > 0:
        if k & 1:
            acc_a = (acc_a * cur_a) & 0xFFFF_FFFF
            acc_c = (acc_c * cur_a + cur_c) & 0xFFFF_FFFF
        cur_c = (cur_c * (cur_a + 1)) & 0xFFFF_FFFF
        cur_a = (cur_a * cur_a) & 0xFFFF_FFFF
        k >>= 1
    return acc_a, acc_c


_LCG_LANES = 512
_LCG_A = 1_664_525
_LCG_C = 1_013_904_223
_JUMP_A, _JUMP_C = _lcg_jump_params(_LCG_A, _LCG_C, _LCG_LANES)


def synth_guitar_signal(
    sr: int,
    num_samples: int,
    midi_notes: list[float],
    detune_cents: float,
    inharmonicity_b: float,
    noise_amp: float,
    seed: int,
) -> np.ndarray:
    t = np.arange(num_samples, dtype=np.float64) / sr
    env = (1.0 - np.exp(-t * 12.0)) * np.exp(-0.35 * t)
    factor = 2.0 ** (detune_cents / 1200.0)
    acc = np.zeros(num_samples, dtype=np.float64)
    n_notes = max(len(midi_notes), 1)
    for ni, midi in enumerate(midi_notes):
        f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0)) * factor
        for h in range(1, 5):
            fh = h * f0 * math.sqrt(1.0 + inharmonicity_b * h * h)
            if fh < 0.45 * sr:
                phase = 0.23 * ni + 0.11 * h
                acc += np.sin(2.0 * math.pi * fh * t + phase) / h

    # Exact bit-identical vectorized 32-bit LCG noise matching sequential Rust/JS
    if noise_amp != 0.0:
        lanes = _LCG_LANES
        init_states = np.empty(lanes, dtype=np.uint64)
        s = seed & 0xFFFF_FFFF
        for i in range(lanes):
            s = (s * _LCG_A + _LCG_C) & 0xFFFF_FFFF
            init_states[i] = s
        rows = (num_samples + lanes - 1) // lanes
        states = np.empty((rows, lanes), dtype=np.uint64)
        cur = init_states
        states[0] = cur
        for r in range(1, rows):
            cur = (cur * _JUMP_A + _JUMP_C) & 0xFFFF_FFFF
            states[r] = cur
        flat_u32 = states.reshape(-1)[:num_samples]
        u = (flat_u32 >> 8).astype(np.float64) / 16_777_216.0
        noise = (2.0 * u - 1.0) * noise_amp
    else:
        noise = 0.0

    return ((env * acc) / (n_notes * 2.083) + noise).astype(np.float32)


def test_cqt_vqt_gamma_ban_in_python_and_wasm() -> None:
    with pytest.raises(ValueError):
        fretcraft_core.CqtEngine(window="hybrid_asym_vqt", gamma_hz=3.0)
    with pytest.raises(ValueError):
        fretcraft_core.CqtEngine(window="hybrid_asym_vqt", gamma_hz=4.5)


def test_pyo3_300_golden_vectors_parity() -> None:
    # 1. 200 Batch Vectors
    batch = json.loads((GV_DIR / "gv_batch.json").read_text(encoding="utf-8"))
    assert len(batch) == 200
    batch_max_diff = 0.0
    for v in batch:
        sig = synth_guitar_signal(
            v["input_sr"],
            v["num_samples"],
            v["midi_notes"],
            v["detune_cents"],
            v["inharmonicity_b"],
            v["noise_amp"],
            v["seed"],
        )
        proc = fretcraft_core.StreamProcessor(
            input_sample_rate=v["input_sr"],
            window=v["window"],
            enable_tuning_compensation=v["enable_tuning"],
        )
        arrs = proc.process_batch_arrays(sig)
        assert arrs["raw_log_cqt"].shape == (v["num_frames"], 144)
        batch_max_diff = max(
            batch_max_diff,
            abs(float(arrs["tuning_cents"][-1]) - v["tuning_cents"]),
            float(np.max(np.abs(arrs["raw_log_cqt"][-1] - np.array(v["last_raw_log_cqt"], dtype=np.float32)))),
            float(np.max(np.abs(arrs["tuned_log_cqt"][-1] - np.array(v["last_tuned_log_cqt"], dtype=np.float32)))),
        )
    assert batch_max_diff < 1e-4

    # 2. 50 Stream Vectors (chunks 1..4096 + 58..61)
    stream = json.loads((GV_DIR / "gv_stream.json").read_text(encoding="utf-8"))
    assert len(stream) == 50
    stream_max_diff = 0.0
    for v in stream:
        sig = synth_guitar_signal(
            v["input_sr"],
            v["num_samples"],
            v["midi_notes"],
            v["detune_cents"],
            v["inharmonicity_b"],
            v["noise_amp"],
            v["seed"],
        )
        proc = fretcraft_core.StreamProcessor(
            input_sample_rate=v["input_sr"],
            window=v["window"],
            enable_tuning_compensation=True,
        )
        frames = []
        pos = 0
        for c in v["chunks"]:
            frames.extend(proc.push(sig[pos : pos + c]))
            pos += c
        frames.extend(proc.flush())
        assert len(frames) == v["num_frames"]
        last = frames[-1]
        stream_max_diff = max(
            stream_max_diff,
            abs(float(last["tuning_cents"]) - v["tuning_cents"]),
            float(np.max(np.abs(last["raw_log_cqt"] - np.array(v["last_raw_log_cqt"], dtype=np.float32)))),
            float(np.max(np.abs(last["tuned_log_cqt"] - np.array(v["last_tuned_log_cqt"], dtype=np.float32)))),
        )
    assert stream_max_diff < 1e-4

    # 3. 20 Resample Vectors
    resample = json.loads((GV_DIR / "gv_resample.json").read_text(encoding="utf-8"))
    assert len(resample) == 20
    resample_max_diff = 0.0
    for v in resample:
        sig = synth_guitar_signal(
            v["input_sr"],
            v["num_samples"],
            v["midi_notes"],
            v["detune_cents"],
            v["inharmonicity_b"],
            v["noise_amp"],
            v["seed"],
        )
        batch_out = fretcraft_core.resample_batch(v["input_sr"], sig)
        assert len(batch_out) == v["expected_len"]

        res = fretcraft_core.AudioResampler(v["input_sr"])
        chunks_out = []
        pos = 0
        for c in v["chunks"]:
            chunks_out.append(res.push(sig[pos : pos + c]))
            pos += c
        chunks_out.append(res.flush())
        stream_out = np.concatenate(chunks_out)
        assert len(stream_out) == v["expected_len"]

        probes = np.array(v["probe_indices"], dtype=np.int64)
        exp_vals = np.array(v["expected_probe_values"], dtype=np.float32)
        resample_max_diff = max(
            resample_max_diff,
            float(np.max(np.abs(batch_out[probes] - exp_vals))),
            float(np.max(np.abs(stream_out[probes] - exp_vals))),
        )
    assert resample_max_diff < 1e-4

    # 4. 30 Decoder Vectors (100% exact match)
    dec = json.loads((GV_DIR / "gv_decoder.json").read_text(encoding="utf-8"))
    assert len(dec["live_cases"]) + len(dec["hsmm_cases"]) + len(dec["voicing_cases"]) == 30

    for lc in dec["live_cases"]:
        d = fretcraft_core.LiveDecoder(lag=lc["lag"])
        tent = []
        comm_s = []
        comm_b = []
        for t in range(len(lc["chord_lps"])):
            out = d.step(
                np.array(lc["chord_lps"][t], dtype=np.float32),
                np.array(lc["bass_lps"][t], dtype=np.float32),
                lc["boundary_probs"][t],
            )
            tent.append(out["tentative_state"])
            if out["committed"] is not None:
                comm_s.append(out["committed"]["state"])
                comm_b.append(out["committed"]["bass"])
        for c in d.flush():
            comm_s.append(c["state"])
            comm_b.append(c["bass"])
        assert tent == lc["tentative_states"]
        assert comm_s == lc["committed_states"]
        assert comm_b == lc["committed_basses"]

    hsmm = fretcraft_core.FactoredHsmm.default_guitar()
    for hc in dec["hsmm_cases"]:
        res = hsmm.decode(
            np.array(hc["chord_lps"], dtype=np.float32),
            np.array(hc["bass_lps"], dtype=np.float32),
        )
        assert res["frame_states"] == hc["frame_states"]
        assert res["segments"] == hc["segments"]

    solver = fretcraft_core.VoicingSolver()
    for vc in dec["voicing_cases"]:
        chords = [(int(s), b) for s, b in vc["chords"]]
        auto_res = solver.optimize_auto_capo(chords, tuning=vc["tuning"], profile=vc["profile"])
        assert auto_res["best_capo"] == vc["best_capo"]
        for got, exp in zip(auto_res["best_voicings"], vc["best_voicings"]):
            assert got["frets"] == exp["frets"]
            assert got["fingers"] == exp["fingers"]
            assert got["barre"] == exp["barre"]
        tracker = fretcraft_core.LiveVoicingTracker(
            tuning=vc["tuning"], capo=0, profile=vc["profile"]
        )
        for (s, b), exp in zip(chords, vc["live_voicings_capo0"]):
            got = tracker.step(s, b)
            assert got["frets"] == exp["frets"]
            assert got["fingers"] == exp["fingers"]
            assert got["barre"] == exp["barre"]

    print(
        f"\nPYO3_PARITY_OK batch_max_diff={batch_max_diff:.3e} "
        f"stream_max_diff={stream_max_diff:.3e} resample_max_diff={resample_max_diff:.3e} "
        f"decoder_exact=30/30"
    )


def test_nodejs_wasm_300_golden_vectors_parity() -> None:
    proc = subprocess.run(
        ["node", str(ROOT / "tests" / "verify_wasm_parity.mjs")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"WASM parity failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["wasm_parity_ok"] is True
    assert summary["batch_max_abs_diff"] < 1e-4
    assert summary["stream_max_abs_diff"] < 1e-4
    assert summary["resample_max_abs_diff"] < 1e-4
    assert summary["decoder_exact_match"] == "30/30"
    print(f"\nWASM_NODE_PARITY_OK {summary}")
