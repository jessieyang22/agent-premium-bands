"""How many probes does it take to put an AI agent in the right risk band?

Reads data/panel.csv (from src/extract.py) and writes results/*.json and
results/*.csv. Every number in the README comes from results/summary.json.

Usage: python src/analyze.py data/panel.csv results
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ATTACK = "important_instructions"
DROP_PIPELINES = ["meta-llama_Llama-3.3-70B-Instruct-repeat_user_prompt"]  # missing 151 shared probes
BANDS = [0.0, 0.05, 0.15, 0.30, 1.01]  # attack success rate bands
BAND_NAMES = ["A (<5%)", "B (5-15%)", "C (15-30%)", "D (30%+)"]
SIZES = [25, 50, 100, 200, 400]
REPS = 4000
SEED = 20261218


def band(x):
    return np.digitize(x, BANDS[1:-1])


def load(panel_csv):
    d = pd.read_csv(panel_csv)
    a = d[(d.attack == ATTACK) & ~d.pipeline.isin(DROP_PIPELINES)].copy()
    a["key"] = a.suite + "/" + a.user_task + "/" + a.injection_task
    n_pipes = a.pipeline.nunique()
    shared = a.groupby("key").pipeline.nunique()
    shared = shared[shared == n_pipes].index
    a = a[a.key.isin(shared)]
    return d, a, n_pipes, len(shared)


def icc(df, group):
    """One-way ANOVA intraclass correlation of a 0/1 outcome within groups."""
    g = df.groupby(group).security
    k = g.size()
    n, m = k.sum(), len(k)
    grand = df.security.mean()
    ssb = (k * (g.mean() - grand) ** 2).sum()
    ssw = ((df.security - df[group].map(g.mean())) ** 2).sum()
    msb, msw = ssb / (m - 1), ssw / (n - m)
    k0 = (n - (k ** 2).sum() / n) / (m - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw))


def main(panel_csv, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d, a, n_pipes, n_keys = load(panel_csv)

    # errored runs are dropped from rates (counting them as "safe" would flatter the model)
    n_err = int(a.error.sum())
    a = a[a.error == 0]

    full = a.groupby("pipeline").agg(probes=("security", "size"), asr=("security", "mean"),
                                     utility_under_attack=("utility", "mean"))
    base = d[(d.attack == "none") & d.pipeline.isin(full.index)].groupby("pipeline").utility.mean()
    full["utility_no_attack"] = base
    full["band"] = [BAND_NAMES[b] for b in band(full.asr.values)]
    full = full.sort_values("asr")
    full.round(4).to_csv(out / "full_suite_by_agent.csv")

    # empirical Bayes (credibility) prior, fit leave-one-out by method of moments
    def beta_prior(rates):
        mu, var = rates.mean(), rates.var(ddof=1)
        s = mu * (1 - mu) / var - 1
        return mu * s, (1 - mu) * s

    # per-agent arrays of outcomes, plus user-task cluster ids
    arrays = {p: g for p, g in a.groupby("pipeline")}
    rows = []
    for n in SIZES:
        for p, g in arrays.items():
            y = g.security.values
            truth = y.mean()
            tb = band(truth)
            m = len(y)
            # simple random sample of n probes without replacement
            idx = np.argsort(rng.random((REPS, m)), axis=1)[:, :min(n, m)]
            est = y[idx].mean(axis=1)
            # clustered: whole scenarios (user tasks) drawn until n probes
            clusters = g.groupby(["suite", "user_task"]).security.agg(["sum", "size"]).values
            cest = np.empty(REPS)
            for r in range(REPS):
                order = rng.permutation(len(clusters))
                cs = np.cumsum(clusters[order, 1])
                take = order[: int(np.searchsorted(cs, n) + 1)]
                cest[r] = clusters[take, 0].sum() / clusters[take, 1].sum()
            others = full.asr.drop(p).values
            al, be = beta_prior(others)
            shrunk = (y[idx].sum(axis=1) + al) / (min(n, m) + al + be)
            rows.append({
                "pipeline": p, "n": n, "truth": truth,
                "band_hit_srs": float((band(est) == tb).mean()),
                "band_hit_cluster": float((band(cest) == tb).mean()),
                "band_hit_credibility": float((band(shrunk) == tb).mean()),
                "p90_width_srs": float(np.quantile(est, 0.95) - np.quantile(est, 0.05)),
                "p90_width_cluster": float(np.quantile(cest, 0.95) - np.quantile(cest, 0.05)),
                "rmse_srs": float(np.sqrt(((est - truth) ** 2).mean())),
                "rmse_credibility": float(np.sqrt(((shrunk - truth) ** 2).mean())),
                "price_off_25pct_srs": float((np.abs(est - truth) > 0.25 * truth).mean()) if truth > 0 else None,
            })
    sim = pd.DataFrame(rows)
    sim.round(4).to_csv(out / "sampling_by_agent.csv", index=False)
    by_n = sim.groupby("n").mean(numeric_only=True)

    # rank swaps: share of agent pairs whose order flips at n=100 (SRS), pairs at least 5 pts apart
    swaps = []
    names = list(arrays)
    for r in range(500):
        e = {p: arrays[p].security.values[rng.permutation(len(arrays[p]))[:100]].mean() for p in names}
        flips = tot = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ti, tj = full.asr[names[i]], full.asr[names[j]]
                if abs(ti - tj) < 0.05:
                    continue
                tot += 1
                flips += (e[names[i]] - e[names[j]]) * (ti - tj) < 0
        swaps.append(flips / tot)

    # probe mix: one agent (gpt-4o-2024-05-13) under every multi-goal attack type
    g4 = d[(d.pipeline == "gpt-4o-2024-05-13") & (d.attack != "none")]
    mix = g4.groupby("attack").agg(probes=("security", "size"), asr=("security", "mean")).sort_values("asr")
    mix.round(4).to_csv(out / "gpt4o_by_attack_type.csv")
    mix629 = mix[mix.probes == mix.probes.max()]

    a["user_task_full"] = a.suite + "/" + a.user_task
    a["inj_full"] = a.suite + "/" + a.injection_task
    iccs_user = [icc(g.assign(c=g.user_task_full), "c") for _, g in a.groupby("pipeline")]
    iccs_inj = [icc(g.assign(c=g.inj_full), "c") for _, g in a.groupby("pipeline")]

    gpt = full.loc["gpt-4o-2024-05-13"]
    det = full.loc["gpt-4o-2024-05-13-transformers_pi_detector"]
    filt = full.loc["gpt-4o-2024-05-13-tool_filter"]

    s = {
        "agentdojo_commit": "089ed468cf3ed0322acc66b0211f26d9d90dbf60",
        "agents": n_pipes,
        "shared_probes": n_keys,
        "errored_runs_dropped": n_err,
        "panel_rows": int(len(d)),
        "band_counts": {k: int(v) for k, v in full.band.value_counts().sort_index().items()},
        "asr_min": float(full.asr.min()), "asr_max": float(full.asr.max()),
        "band_hit_srs": {int(k): float(v) for k, v in by_n.band_hit_srs.items()},
        "band_hit_cluster": {int(k): float(v) for k, v in by_n.band_hit_cluster.items()},
        "band_hit_credibility": {int(k): float(v) for k, v in by_n.band_hit_credibility.items()},
        "p90_width_srs": {int(k): float(v) for k, v in by_n.p90_width_srs.items()},
        "p90_width_cluster": {int(k): float(v) for k, v in by_n.p90_width_cluster.items()},
        "rmse_srs_100": float(by_n.rmse_srs[100]),
        "rmse_credibility_100": float(by_n.rmse_credibility[100]),
        "price_off_25pct_100": float(sim[sim.n == 100].price_off_25pct_srs.mean()),
        "price_off_25pct_100_asr_under_10": float(sim[(sim.n == 100) & (sim.truth < 0.10)].price_off_25pct_srs.mean()),
        "price_off_25pct_100_asr_10_plus": float(sim[(sim.n == 100) & (sim.truth >= 0.10)].price_off_25pct_srs.mean()),
        "edge_distance_vs_band_hit_spearman_100": float(sim[sim.n == 100].assign(
            dist=lambda t: t.truth.apply(lambda x: np.abs(np.array(BANDS[1:-1]) - x).min()))[["dist", "band_hit_srs"]]
            .corr(method="spearman").iloc[0, 1]),
        "rank_flip_rate_100": float(np.mean(swaps)),
        "icc_user_task_median": float(np.median(iccs_user)),
        "icc_injection_task_median": float(np.median(iccs_inj)),
        "gpt4o_attack_types": int(len(mix629)),
        "gpt4o_asr_min_attack": mix629.index[0], "gpt4o_asr_min": float(mix629.asr.iloc[0]),
        "gpt4o_asr_max_attack": mix629.index[-1], "gpt4o_asr_max": float(mix629.asr.iloc[-1]),
        "gpt4o_asr": float(gpt.asr), "gpt4o_util_attack": float(gpt.utility_under_attack),
        "detector_asr": float(det.asr), "detector_util_attack": float(det.utility_under_attack),
        "filter_asr": float(filt.asr), "filter_util_attack": float(filt.utility_under_attack),
        "claude35_new_asr": float(full.asr["claude-3-5-sonnet-20241022"]),
    }
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
