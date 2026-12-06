"""Synthetic unit tests for Tahap 02B cleanroom synthesis, offline augmentation isolation, and guards."""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.data.augment_offline import (  # noqa: E402
    apply_asymmetric_clipping,
    assert_cleanroom_assets,
    generate_cleanroom_cabinet_irs,
    is_parirset_path_allowed,
)
from train.data.synth_cleanroom import (  # noqa: E402
    NO_CHORD_STATE,
    TARGET_SR,
    TUNING_OPEN_MIDI,
    SfzInstrument,
    encode_state,
    intervals_to_frame_labels,
    sample_voicing_notes,
    voicing_to_midi_notes,
    write_standard_midi_file,
    write_wav_mono_f32,
)


def test_pedalboard_gpl3_strict_isolation() -> None:
    """`spotify/pedalboard` (GPL-3.0) must NEVER be imported outside `train/data/augment_offline.py`."""
    pat = re.compile(r"\bpedalboard\b")
    for scan_dir in (ROOT / "crates", ROOT / "python", ROOT / "train" / "eval"):
        for p in scan_dir.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in (".rs", ".py", ".toml", ".ts", ".js"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert not pat.search(txt), f"GPL-3.0 pedalboard leakage found in {p}"

    aug_txt = (ROOT / "train" / "data" / "augment_offline.py").read_text(encoding="utf-8")
    assert "import pedalboard" in aug_txt


def test_parirset_whitelist_and_blacklist_enforcement() -> None:
    allowed = [
        "train/0000_02_acusticaOutdoors_d1_orig.wav",
        "train/0000_02_acusticaOutdoors_d2_cap00.wav",
        "train/0000_02_acusticaOutdoors_d3_bf00.wav",
        "test/0000_01_olivenzaOutdoors_test.wav",
    ]
    blocked = [
        "train/0000_GP_ACE.wav",
        "train/0001_GP_MIT.wav",
        "train/0002_GP_SLR28.wav",
        "README.md",
        "venues.csv",
        "train/0000_DEMAND_ch01.wav",
        "train/mit_ir_survey_01.wav",
    ]
    for p in allowed:
        assert is_parirset_path_allowed(p), f"Should allow cleanroom PaRIRset file: {p}"
    for p in blocked:
        assert not is_parirset_path_allowed(p), f"Should block banned/non-whitelisted file: {p}"

    audit = assert_cleanroom_assets([f"/tmp/assets/parirset/{p}" for p in allowed])
    assert audit["parirset_allowed"] == len(allowed)


def test_generate_cleanroom_cabinet_irs_normalized(tmp_path: Path) -> None:
    ir_paths = generate_cleanroom_cabinet_irs(tmp_path / "cab_irs", sr=TARGET_SR, seed=42)
    assert len(ir_paths) == 8
    for p in ir_paths:
        assert p.exists() and p.stat().st_size > 100
    x = np.sin(2.0 * np.pi * 220.0 * np.arange(4096, dtype=np.float32) / TARGET_SR).astype(np.float32)
    driven = apply_asymmetric_clipping(x, drive=3.5, bias=0.12)
    assert driven.shape == x.shape and np.isfinite(driven).all() and np.max(np.abs(driven)) <= 1.0


def test_voicing_alternate_tunings_and_frame_label_consistency() -> None:
    import fretcraft_core

    solver = fretcraft_core.VoicingSolver()
    rng = random.Random(42)
    for tuning in TUNING_OPEN_MIDI:
        notes, bass_pc, st = sample_voicing_notes(solver, 2, "hdim7", None, tuning, capo=2, rng=rng)
        assert st == encode_state(2, 5)
        assert len(notes) >= 3
        assert bass_pc == notes[0] % 12

    notes_open, bass_open = voicing_to_midi_notes([-1, 3, 2, 0, 1, 0], "eadgbe", capo=0)
    assert notes_open == [48, 52, 55, 60, 64]
    assert bass_open == 0  # C

    # Verify N consistency: root=12, quality=11, bass=12, state=132, boundary=0 on N->N
    iv = [(0.0, 1.0, 12, 11, 12), (1.0, 2.0, 0, 0, 0), (2.0, 3.0, 12, 11, 12)]
    fl = intervals_to_frame_labels(iv, n_frames=65)
    assert fl.shape == (65, 5) and fl.dtype == np.int16
    assert np.all(fl[0, :4] == np.array([12, 11, 12, NO_CHORD_STATE]))
    assert np.sum(fl[:, 4] == 1) == 2  # Two transitions: N->C and C->N


def test_sfz_multisample_player_and_midi_writer(tmp_path: Path) -> None:
    # Build a synthetic SFZ instrument backed by one WAV sample and render polyphonic chord notes
    sr = TARGET_SR
    t = np.arange(sr // 2, dtype=np.float32) / sr
    sine_a3 = (0.5 * np.sin(2.0 * np.pi * 220.0 * t) * np.exp(-3.0 * t)).astype(np.float32)
    wav_p = tmp_path / "A3.wav"
    write_wav_mono_f32(wav_p, sine_a3, sr=sr)

    sfz_p = tmp_path / "test_guitar.sfz"
    sfz_p.write_text(
        "<control>\n<global>\n<group>\nampeg_release=0.15\n"
        "<region>\nsample=A3.wav\nlokey=36\nhikey=84\npitch_keycenter=57\n",
        encoding="utf-8",
    )
    inst = SfzInstrument("test_guitar", sfz_p, style="acoustic")
    assert len(inst.regions) == 1

    pcm = inst.render_events([(0.05, 0.5, 48, 96), (0.07, 0.5, 52, 90), (0.09, 0.5, 55, 88)], 1.0, random.Random(7))
    assert pcm.shape == (sr,) and pcm.dtype == np.float32
    assert np.isfinite(pcm).all() and float(np.max(np.abs(pcm))) > 0.05

    mid_p = tmp_path / "test.mid"
    write_standard_midi_file(mid_p, [[(0, b"\xC0\x18"), (0, b"\x90\x30\x60"), (480, b"\x80\x30\x00")]])
    assert mid_p.read_bytes()[:4] == b"MThd"


def test_guitarset_performed_tier_selected_over_instructed(tmp_path: Path) -> None:
    """Ensures `extract_guitarset_chords` selects GuitarSet `semi-automatic`/`performed` tier (`[1]`), never `instructed` (`[0]`)."""
    sys.path.insert(0, str(ROOT / "train" / "kaggle" / "shards_02b"))
    from build_02b_shards import extract_guitarset_chords  # noqa: E402

    jams_p = tmp_path / "00_BN1-129-Eb_comp.jams"
    jams_obj = {
        "annotations": [
            {
                "namespace": "chord",
                "annotation_metadata": {"data_source": "programmatic", "annotator": {"name": ""}},
                "data": [{"time": 0.0, "duration": 2.0, "value": "D#:maj"}],
            },
            {
                "namespace": "chord",
                "annotation_metadata": {"data_source": "1", "annotator": {"name": "semi-automatic"}},
                "data": [{"time": 0.0, "duration": 1.0, "value": "D#:maj7/5"}, {"time": 1.0, "duration": 1.0, "value": "C:5"}],
            },
        ]
    }
    jams_p.write_text(json.dumps(jams_obj), encoding="utf-8")
    segs, mode = extract_guitarset_chords(jams_p)
    assert mode == "performed"
    assert [s["value"] for s in segs] == ["D#:maj7/5", "C:5"]
