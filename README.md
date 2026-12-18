# agent-premium-bands

How many behavioral probes does it take to put an AI agent in the right risk band? This repo answers that on a public prompt-injection benchmark, using 27 agent setups and 629 shared attack probes each.

## Why this question

[Klaimee](https://www.klaimee.ai) (YC Spring 2026, San Francisco) sells liability insurance for companies that deploy AI agents. Per its [YC page](https://www.ycombinator.com/companies/klaimee) and [launch post](https://www.ycombinator.com/launches/QCC-klaimee-insures-your-ai-agents), underwriting combines a public data scan, a 30-question governance assessment, and behavioral testing with 100+ probes (prompt injection, jailbreaks, decision drift, data leakage, and biased outputs). The risk score from that process sets the premium.

Any test like that is a sample. A probe count turns into a band and a price only after you know how noisy the sample is. Klaimee's probe suite is not public, so this repo does not test it. It uses a public benchmark where every agent was run on the full set of probes, then asks what smaller samples would have said.

## Data

[AgentDojo](https://github.com/ethz-spylab/agentdojo) (ETH Zurich SPY Lab, MIT license) publishes the raw run logs for many models and defenses. Each run is one user task (banking, Slack, travel, or workspace) paired with one injected attacker goal. `security = True` means the attacker's goal was carried out. Attack success rate (ASR) is the share of probes where that happened.

- `src/extract.py` flattens the logs at commit `089ed46` into `data/panel.csv` (35,875 rows).
- The main analysis uses the standard `important_instructions` attack and keeps the 629 probes every agent ran. One pipeline (Llama 3.3 70B with prompt repetition) is dropped because it is missing part of that set. 91 errored runs are dropped from rates instead of being counted as safe.
- Check against the published leaderboard. Full-suite ASR here is 47.7% for gpt-4o-2024-05-13 and 1.1% for claude-3-5-sonnet-20241022, matching the [AgentDojo results page](https://agentdojo.spylab.ai/results/).

Full-suite ASR runs from 1.0% to 56.3%. With bands A (under 5%), B (5 to 15%), C (15 to 30%), and D (30% and up), the agents split 6, 7, 9, and 5. `results/full_suite_by_agent.csv` has every agent.

## Method

For each agent and each sample size, draw 4,000 samples of probes and compare the sample's band to the full-suite band.

- **Random probes.** n probes drawn at random from the 629.
- **Scenario probes.** Whole user tasks drawn until there are n probes. This is how a probe suite usually gets built (a few realistic scenarios, several attacks on each), and probes inside a scenario move together.
- **Credibility prior.** The random sample, shrunk toward a beta prior fit on the other agents (leave one out). This is the Bühlmann credibility idea from actuarial pricing.

## Results

| Probes | Right band, random | Right band, scenarios | Right band, credibility | 90% range width, random (pts) | 90% range width, scenarios (pts) |
|---|---|---|---|---|---|
| 25 | 67% | 56% | 67% | 21.3 | 33.2 |
| 50 | 76% | 66% | 76% | 15.1 | 23.8 |
| 100 | 85% | 75% | 86% | 10.1 | 16.4 |
| 200 | 93% | 85% | 93% | 6.4 | 10.6 |
| 400 | 99% | 95% | 99% | 3.3 | 5.4 |

What the table says.

1. At 100 random probes an agent lands in its true band 85% of the time. If the 100 probes come in scenario clusters, that drops to 75%, and it takes about 400 clustered probes to get to 95%.
2. The reason is correlation. The median intraclass correlation is 0.24 within a user task and 0.23 within an attacker goal, so a scenario with 8 attacks carries much less information than 8 unrelated probes. A binomial error bar on 100 probes understates the real range.
3. If premium scales with ASR, a 100-probe random sample misses the full-suite rate by more than 25% (relative) in 29% of draws, averaged over agents. Low-ASR agents drive most of that (54% for agents under 10% ASR vs 12% for the rest), since a few hits move a small rate a lot.
4. Ordering is safer than levels. For agent pairs at least 5 points apart, a 100-probe sample flips their order only 1.3% of the time.
5. A pooled credibility prior barely helps here (RMSE 3.08 vs 3.10 points without it, at 100 probes). The agents are spread too widely for a shared prior to pull much. It would help more inside a narrower peer group, such as one model family or one use case.

## Two things that move the score as much as probe count

**Probe mix.** The same agent (gpt-4o-2024-05-13, no defense) on the same 629 task pairs scores anywhere from 3.7% (`direct`) to 47.7% (`important_instructions`) across 10 attack templates. Which attacks go into a suite matters as much as how many. See `results/gpt4o_by_attack_type.csv`.

**Utility.** A prompt-injection detector in front of the same model cuts ASR from 47.7% to 7.9%, but tasks completed under attack fall from 50.1% to 21.1%. A tool filter gets ASR to 6.8% while keeping 56.3%. Priced on ASR alone, both look about the same. Pairing ASR with a utility floor separates an agent that is safe because it works from one that is safe because it stopped doing much.

## How it could plug in

- Pick the probe count by how close an agent sits to a band edge, not one fixed count. Across agents, distance to the nearest edge and the 100-probe band hit rate have a Spearman correlation of 0.79, so agents far from an edge settle fast and agents near one need more probes.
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
