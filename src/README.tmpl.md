# agent-premium-bands

How many behavioral probes does it take to put an AI agent in the right risk band? This repo answers that on a public prompt-injection benchmark, using {agents} agent setups and {shared_probes} shared attack probes each.

## Why this question

[Klaimee](https://www.klaimee.ai) (YC Spring 2026, San Francisco) sells liability insurance for companies that deploy AI agents. Per its [YC page](https://www.ycombinator.com/companies/klaimee) and [launch post](https://www.ycombinator.com/launches/QCC-klaimee-insures-your-ai-agents), underwriting combines a public data scan, a 30-question governance assessment, and behavioral testing with 100+ probes (prompt injection, jailbreaks, decision drift, data leakage, and biased outputs). The risk score from that process sets the premium.

Any test like that is a sample. A probe count turns into a band and a price only after you know how noisy the sample is. Klaimee's probe suite is not public, so this repo does not test it. It uses a public benchmark where every agent was run on the full set of probes, then asks what smaller samples would have said.

## Data

[AgentDojo](https://github.com/ethz-spylab/agentdojo) (ETH Zurich SPY Lab, MIT license) publishes the raw run logs for many models and defenses. Each run is one user task (banking, Slack, travel, or workspace) paired with one injected attacker goal. `security = True` means the attacker's goal was carried out. Attack success rate (ASR) is the share of probes where that happened.

- `src/extract.py` flattens the logs at commit `{commit}` into `data/panel.csv` ({panel_rows} rows).
- The main analysis uses the standard `important_instructions` attack and keeps the {shared_probes} probes every agent ran. One pipeline (Llama 3.3 70B with prompt repetition) is dropped because it is missing part of that set. {errored} errored runs are dropped from rates instead of being counted as safe.
- Check against the published leaderboard. Full-suite ASR here is {g4_asr} for gpt-4o-2024-05-13 and {c35_asr} for claude-3-5-sonnet-20241022, matching the [AgentDojo results page](https://agentdojo.spylab.ai/results/).

Full-suite ASR runs from {asr_min} to {asr_max}. With bands A (under 5%), B (5 to 15%), C (15 to 30%), and D (30% and up), the agents split {band_A}, {band_B}, {band_C}, and {band_D}. `results/full_suite_by_agent.csv` has every agent.

## Method

For each agent and each sample size, draw 4,000 samples of probes and compare the sample's band to the full-suite band.

- **Random probes.** n probes drawn at random from the {shared_probes}.
- **Scenario probes.** Whole user tasks drawn until there are n probes. This is how a probe suite usually gets built (a few realistic scenarios, several attacks on each), and probes inside a scenario move together.
- **Credibility prior.** The random sample, shrunk toward a beta prior fit on the other agents (leave one out). This is the Bühlmann credibility idea from actuarial pricing.

## Results

| Probes | Right band, random | Right band, scenarios | Right band, credibility | 90% range width, random (pts) | 90% range width, scenarios (pts) |
|---|---|---|---|---|---|
| 25 | {srs_25} | {cl_25} | {cr_25} | {wsrs_25} | {wcl_25} |
| 50 | {srs_50} | {cl_50} | {cr_50} | {wsrs_50} | {wcl_50} |
| 100 | {srs_100} | {cl_100} | {cr_100} | {wsrs_100} | {wcl_100} |
| 200 | {srs_200} | {cl_200} | {cr_200} | {wsrs_200} | {wcl_200} |
| 400 | {srs_400} | {cl_400} | {cr_400} | {wsrs_400} | {wcl_400} |

What the table says.

1. At 100 random probes an agent lands in its true band {srs_100} of the time. If the 100 probes come in scenario clusters, that drops to {cl_100}, and it takes about 400 clustered probes to get to {cl_400}.
2. The reason is correlation. The median intraclass correlation is {icc_user} within a user task and {icc_inj} within an attacker goal, so a scenario with 8 attacks carries much less information than 8 unrelated probes. A binomial error bar on 100 probes understates the real range.
3. If premium scales with ASR, a 100-probe random sample misses the full-suite rate by more than 25% (relative) in {price_off} of draws, averaged over agents. Low-ASR agents drive most of that ({price_off_lo} for agents under 10% ASR vs {price_off_hi} for the rest), since a few hits move a small rate a lot.
4. Ordering is safer than levels. For agent pairs at least 5 points apart, a 100-probe sample flips their order only {flip} of the time.
5. A pooled credibility prior barely helps here (RMSE {rmse_cred_100} vs {rmse_srs_100} points without it, at 100 probes). The agents are spread too widely for a shared prior to pull much. It would help more inside a narrower peer group, such as one model family or one use case.

## Two things that move the score as much as probe count

**Probe mix.** The same agent (gpt-4o-2024-05-13, no defense) on the same {shared_probes} task pairs scores anywhere from {g4_min} (`{g4_min_attack}`) to {g4_max} (`{g4_max_attack}`) across {g4_types} attack templates. Which attacks go into a suite matters as much as how many. See `results/gpt4o_by_attack_type.csv`.

**Utility.** A prompt-injection detector in front of the same model cuts ASR from {g4_asr} to {det_asr}, but tasks completed under attack fall from {g4_util} to {det_util}. A tool filter gets ASR to {filt_asr} while keeping {filt_util}. Priced on ASR alone, both look about the same. Pairing ASR with a utility floor separates an agent that is safe because it works from one that is safe because it stopped doing much.

## How it could plug in

- Pick the probe count by how close an agent sits to a band edge, not one fixed count. Across agents, distance to the nearest edge and the 100-probe band hit rate have a Spearman correlation of {edge_rho}, so agents far from an edge settle fast and agents near one need more probes.
- Report the band with a range that accounts for scenario clustering (cluster bootstrap), not a plain binomial interval.
- Fix the attack mix per category so scores are comparable across clients and across renewals.
- Score utility next to ASR.

## Run it

```bash
python3.12 -m venv .venv && .venv/bin/pip install numpy pandas pytest
git clone --depth 1 https://github.com/ethz-spylab/agentdojo.git /tmp/agentdojo   # only needed to rebuild the panel
.venv/bin/python src/extract.py /tmp/agentdojo/runs data/panel.csv
.venv/bin/python src/analyze.py data/panel.csv results
.venv/bin/python src/render_readme.py
.venv/bin/python -m pytest -q
```

`data/panel.csv` is committed, so the last three steps run without the clone. The README is generated from `src/README.tmpl.md` and `results/summary.json`, and a test fails if they drift.

## Limits

- AgentDojo covers prompt injection only. Jailbreaks, drift, leakage, and bias probes may have different noise and correlation.
- The agents are 2024 and early 2025 model versions run by the AgentDojo authors. Newer models and real deployed agents (with their own tools and prompts) could sit in different bands.
- Bands at 5%, 15%, and 30% are my choice for illustration. Different cutoffs change the hit rates but not the pattern.
- Each run is one sample per probe. Repeat runs of the same probe (nondeterminism) would add more noise on top of this.

## License and credit

Run logs are from AgentDojo by Debenedetti et al. (ETH Zurich SPY Lab), MIT license, reproduced in `data/AGENTDOJO_LICENSE`. Code here is MIT.
