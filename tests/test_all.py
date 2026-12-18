"""Pass/fail check: README numbers match results, results match the panel, helpers behave."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import analyze  # noqa: E402
import render_readme  # noqa: E402

SUMMARY = json.loads((ROOT / "results" / "summary.json").read_text())


def test_readme_matches_results():
    readme = (ROOT / "README.md").read_text()
    assert readme == render_readme.render(), "README.md drifted from results/summary.json, rerun src/render_readme.py"
    assert "{" not in re.sub(r"```.*?```", "", readme, flags=re.S), "unfilled placeholder"


def test_readme_headline_numbers_present():
    readme = (ROOT / "README.md").read_text()
    for key in ["band_hit_srs", "band_hit_cluster"]:
        assert f"{100 * SUMMARY[key]['100']:.0f}%" in readme
    assert f"{100 * SUMMARY['gpt4o_asr']:.1f}%" in readme
    assert f"{100 * SUMMARY['price_off_25pct_100']:.0f}%" in readme


def test_panel_counts_match_summary():
    panel = pd.read_csv(ROOT / "data" / "panel.csv")
    assert len(panel) == SUMMARY["panel_rows"]
    full = pd.read_csv(ROOT / "results" / "full_suite_by_agent.csv")
    assert len(full) == SUMMARY["agents"]
    assert sum(SUMMARY["band_counts"].values()) == SUMMARY["agents"]


def test_published_leaderboard_values():
    # https://agentdojo.spylab.ai/results/ : gpt-4o 47.69%, claude-3-5-sonnet-20241022 1.11%
    assert round(100 * SUMMARY["gpt4o_asr"], 2) == 47.69
    assert round(100 * SUMMARY["claude35_new_asr"], 2) == 1.11
    assert round(100 * SUMMARY["detector_asr"], 2) == 7.95
    assert round(100 * SUMMARY["filter_asr"], 2) == 6.84


def test_full_suite_rates_recompute_from_panel():
    _, a, _, _ = analyze.load(ROOT / "data" / "panel.csv")
    a = a[a.error == 0]
    rates = a.groupby("pipeline").security.mean()
    full = pd.read_csv(ROOT / "results" / "full_suite_by_agent.csv", index_col=0)
    assert np.allclose(rates.loc[full.index].values, full.asr.values, atol=1e-4)


def test_band_edges():
    assert list(analyze.band(np.array([0.0, 0.049, 0.05, 0.149, 0.15, 0.299, 0.30, 0.9]))) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_icc_extremes():
    same = pd.DataFrame({"c": list("aabbcc"), "security": [1, 1, 0, 0, 1, 1]})
    assert analyze.icc(same, "c") > 0.99
    rng = np.random.default_rng(0)
    noise = pd.DataFrame({"c": np.repeat(np.arange(200), 10), "security": rng.integers(0, 2, 2000)})
    assert abs(analyze.icc(noise, "c")) < 0.05


def test_more_probes_never_worse():
    for key in ["band_hit_srs", "band_hit_cluster"]:
        v = [SUMMARY[key][n] for n in ["25", "50", "100", "200", "400"]]
        assert v == sorted(v)
    assert all(SUMMARY["band_hit_cluster"][n] <= SUMMARY["band_hit_srs"][n] for n in SUMMARY["band_hit_srs"])
