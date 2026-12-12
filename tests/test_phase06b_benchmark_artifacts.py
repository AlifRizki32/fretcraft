"""Verification tests for Stage 06B Playwright benchmark artifacts, fig6/fig7, and real-device template."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "docs" / "paper" / "06_web_benchmark"
FIG_DIR = ROOT / "docs" / "paper" / "figures"


def test_phase06b_benchmark_json_and_csv_integrity() -> None:
    bench_json = BENCH_DIR / "phase06b_playwright_benchmark.json"
    bench_csv = BENCH_DIR / "phase06b_browser_latency.csv"
    assert bench_json.exists()
    assert bench_csv.exists()

    data = json.loads(bench_json.read_text(encoding="utf-8"))
    sc = data["scenarios"]
    for key in (
        "scenario1_cache_and_coop",
        "scenario2_file_studio",
        "scenario3_live_desktop",
        "scenario4_mobile_cdp_4x",
        "scenario5_credits_and_i18n",
    ):
        assert sc[key]["passed"] is True
        assert sc[key]["console_errors"] == 0
        assert sc[key]["page_errors"] == 0

    s1 = sc["scenario1_cache_and_coop"]
    assert s1["cross_origin_isolated"] is False
    assert s1["ort_num_threads"] == 1
    assert s1["ort_proxy"] is False
    assert s1["reload_onnx_network_requests"] == 0

    s3 = sc["scenario3_live_desktop"]
    assert s3["rtf"]["p50"] < 1.0
    assert s3["latency_e2e_tentative_ms"]["p50"] < 250.0
    assert s3["latency_e2e_lv2_ms"]["p50"] < 250.0

    with bench_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert {r["environment"] for r in rows} == {"desktop_chromium_wasm", "mobile_cdp_4x_wasm"}


def test_phase06b_fig6_fig7_and_pending_real_device_template() -> None:
    for fname in (
        "fig6_web_browser_benchmark.png",
        "fig6_web_browser_benchmark.pdf",
        "fig7_web_studio_interface.png",
        "fig7_web_studio_interface.pdf",
    ):
        p = FIG_DIR / fname
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or empty figure: {p}"

    proto = BENCH_DIR / "real_device_test_protocol.md"
    pending = BENCH_DIR / "real_device_results_pending.json"
    assert proto.exists() and pending.exists()

    tpl = json.loads(pending.read_text(encoding="utf-8"))
    assert tpl["status"] == "pending_manual_hardware_test"
    for dev in ("android_low_end_chrome", "ios_safari_ge_16_4"):
        d = tpl["devices"][dev]
        assert d["status"] == "pending_manual_hardware_test"
        # Ensure zero fabricated hardware numbers
        assert d["live_rtf_p50"] is None
        assert d["cold_load_ms"] is None
