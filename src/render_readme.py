"""Fill README.tmpl.md with numbers from results/summary.json and write README.md.

Usage: python src/render_readme.py   (run from the repo root)
tests/test_readme_numbers.py re-renders and fails if README.md has drifted.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def values(s):
    v = {
        "agents": s["agents"],
        "shared_probes": s["shared_probes"],
        "errored": s["errored_runs_dropped"],
        "panel_rows": f"{s['panel_rows']:,}",
        "asr_min": pct(s["asr_min"]),
        "asr_max": pct(s["asr_max"]),
        "rmse_srs_100": f"{100 * s['rmse_srs_100']:.2f}",
        "rmse_cred_100": f"{100 * s['rmse_credibility_100']:.2f}",
        "price_off": pct(s["price_off_25pct_100"], 0),
        "price_off_lo": pct(s["price_off_25pct_100_asr_under_10"], 0),
        "price_off_hi": pct(s["price_off_25pct_100_asr_10_plus"], 0),
        "edge_rho": f"{s['edge_distance_vs_band_hit_spearman_100']:.2f}",
        "flip": pct(s["rank_flip_rate_100"]),
        "icc_user": f"{s['icc_user_task_median']:.2f}",
        "icc_inj": f"{s['icc_injection_task_median']:.2f}",
        "g4_types": s["gpt4o_attack_types"],
        "g4_min_attack": s["gpt4o_asr_min_attack"],
        "g4_min": pct(s["gpt4o_asr_min"]),
        "g4_max_attack": s["gpt4o_asr_max_attack"],
        "g4_max": pct(s["gpt4o_asr_max"]),
        "g4_asr": pct(s["gpt4o_asr"]),
        "g4_util": pct(s["gpt4o_util_attack"]),
        "det_asr": pct(s["detector_asr"]),
        "det_util": pct(s["detector_util_attack"]),
        "filt_asr": pct(s["filter_asr"]),
        "filt_util": pct(s["filter_util_attack"]),
        "c35_asr": pct(s["claude35_new_asr"]),
        "commit": s["agentdojo_commit"][:7],
    }
    for b, n in s["band_counts"].items():
        v["band_" + b[0]] = n
    for n in ["25", "50", "100", "200", "400"]:
        v[f"srs_{n}"] = pct(s["band_hit_srs"][n], 0)
        v[f"cl_{n}"] = pct(s["band_hit_cluster"][n], 0)
        v[f"cr_{n}"] = pct(s["band_hit_credibility"][n], 0)
        v[f"wsrs_{n}"] = f"{100 * s['p90_width_srs'][n]:.1f}"
        v[f"wcl_{n}"] = f"{100 * s['p90_width_cluster'][n]:.1f}"
    return v


def render():
    s = json.loads((ROOT / "results" / "summary.json").read_text())
    return (ROOT / "src" / "README.tmpl.md").read_text().format(**values(s))


if __name__ == "__main__":
    (ROOT / "README.md").write_text(render())
    print("wrote README.md")
