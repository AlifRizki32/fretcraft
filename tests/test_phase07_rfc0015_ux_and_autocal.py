"""Contract verification tests for RFC-0015 (Jalur C S1-S12):
v1.3-dual production default, zero-click auto room calibration, unified Advanced drawer,
honest G7 hardware status, and preserved Stage-2 / v1.2 frozen contracts.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_model_cdn_pins_promotes_v13_dual_while_preserving_v12_root_and_tracks() -> None:
    pins = json.loads((ROOT / "shared" / "model_cdn_pins.json").read_text(encoding="utf-8"))

    # Frozen v1.2 tracks B & A remain verbatim
    assert pins["default_production_track"] == "B"
    assert pins["tracks"]["B"]["hf_commit_sha"] == "a8a69a343e156ddd2557442330c398e3bf5876c1"
    assert pins["tracks"]["A"]["hf_commit_sha"] == "bedfe78af0c5e07bc000164e74250a17b5a4e177"

    # Published v1.3-dual promoted to production default
    v13 = pins["v13_dual_models"]
    assert v13["status"] == "published"
    assert v13["default_active"] is True
    assert v13["v12_root_preserved"] is True
    assert v13["fallback_track"] == "B"
    assert v13["variants"]["v1.3-acousticpro"]["hf_commit_sha"] == "3e3dc502378728787a20836637940721eff11bb6"
    assert v13["variants"]["v1.3-acousticpro"]["dsp_contract"]["lookahead"] == 2
    assert v13["variants"]["v1.3-studiosym"]["hf_commit_sha"] == "535e5a8a0e26ec50fc7d63c6b37ef669d1c4a2ba"
    assert v13["variants"]["v1.3-studiosym"]["dsp_contract"]["lookahead"] == 15


def test_g7_hardware_report_is_honestly_pending_and_stage06b_template_preserved() -> None:
    g7 = json.loads(
        (ROOT / "docs" / "paper" / "06_web_benchmark" / "phase07_g7_real_device_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert g7["status"] == "pending_manual_hardware_test"
    assert g7["devices_tested"] == []
    assert g7["live_mic_acoustic_guitar_trials"] == []
    assert g7["file_studio_real_song_trials"] == []

    # Stage 06B v1.2 pending template must remain intact
    stage06b_pending = ROOT / "docs" / "paper" / "06_web_benchmark" / "real_device_results_pending.json"
    assert stage06b_pending.exists()


def test_live_mic_ui_preserves_raw_capture_auto_cal_and_unified_advanced_drawer() -> None:
    live_src = (ROOT / "web" / "src" / "components" / "LiveMicView.tsx").read_text(encoding="utf-8")
    assert "echoCancellation: false" in live_src
    assert "noiseSuppression: false" in live_src
    assert "autoGainControl: false" in live_src
    assert "AdvancedSettingsDrawer" in live_src
    assert 'data-testid="auto-cal-status-badge"' in live_src
    assert 'data-testid="auto-cal-reset-btn"' in live_src
    assert 'data-testid="mic-error-retry-btn"' in live_src
    assert 'data-testid="bt-hfp-warning"' in live_src

    # Legacy model/track/precision selectors retired from ModelManagerBar production UI
    mmb_src = (ROOT / "web" / "src" / "components" / "ModelManagerBar.tsx").read_text(encoding="utf-8")
    assert 'data-testid="model-gen-v12"' not in mmb_src
    assert 'data-testid="model-gen-v13-dual"' not in mmb_src
    assert 'data-testid="model-v13-fallback-badge"' not in mmb_src
    assert 'data-testid="model-live-slot-badge"' in mmb_src
    assert 'data-testid="model-studio-slot-badge"' in mmb_src

    # RFC-0015 governance document present
    rfc15 = ROOT / "docs" / "decisions" / "RFC-0015-ux-simplification-auto-calibration-and-v13-default.md"
    assert rfc15.exists()
