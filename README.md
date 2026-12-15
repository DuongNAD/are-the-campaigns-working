# Are the Campaigns Working? — campaign budget agent

My solution to **HackerRank Orchestrate, December 2026** (24-hour solo hackathon: build an AI agent, then defend it in a 30-minute AI interview).

**Result: #153 of 4,448 (top 3.4%), silver medal, final score 76.7 / 100.**

| Part | Score |
|---|---|
| Chat transcript | 9.0 / 10 |
| Output CSV | 23.9 / 30 |
| Code | 24.9 / 30 |
| AI interview | 18.9 / 30 |

## The task

For 500 marketing requests across 30 client campaigns, decide which ads to fund, in which eligible markets and placements, and how to split a fixed budget. Each client has a primary metric to improve and a secondary metric with a hard limit (for example returns at or below 8%). Only evidence published by the request's `as_of` date may be used; unsupported money stays unallocated. Plans can also recommend a creative edit or an A/B test, priced against the budget left.

## The design in one line

**One LLM agent reads the text; deterministic code computes and checks everything.** The model never writes a number that reaches the output.

```
request ──► agent loop (Nemotron 3.5 Super VL, ≤ 8 steps)
              │ tools: case, scopes, performance, ad limits, A/B tests, video segments,
              │        creative cards, placement review, allocate (engine), price_test (engine)
              ▼
           submit_plan ──► deterministic gate ──► CSV row
                               └─ rejected 3× or API error → deterministic baseline plan, flagged
```

- **Retrieval by the cutoff** in the data layer: later records are invisible to the agent.
- **Rules need verbatim quotes.** The agent passes rules (minimum outcomes, shared caps, indivisible bookings, exclusions) with a quote from the case text; the allocator refuses any quote it cannot find.
- **The gate** rebuilds money and metrics from the allocator, rejects sources dated after the cutoff, checks test and arm IDs and test prices, and cites the reports behind every pair it shows.
- **Media**: 88 images and videos are described once into cached creative cards (Gemini for video, Nemotron Super VL for images, with automatic failover on rate limits).
- **Evaluator**: tier 1 independent invariants from SQLite, tier 2 regression on the 37 worked samples (37/37), tier 3 LLM judge on a different model (final self-assessment 451 pass / 49 concern / 0 fail), plus mutation tests (10/10 faults caught).
- **Cost**: 3,791 model calls, 26.2M tokens, $0.00 actually paid on free tiers (about $11.55 at reference commercial prices).

Full write-up, commands and numbers: [`code/README.md`](code/README.md). Token and cost report: [`code/evaluation/usage_report.md`](code/evaluation/usage_report.md).

## What is not in this repository

The challenge dataset and problem statement belong to HackerRank and are not included, so the code does not run on its own. The scored traces, checkpoints, creative cards, the per-case judge verdicts (`code/evaluation/evaluation.md`, which quotes case details) and API keys are also left out. Place the challenge `dataset/` next to `code/` and add keys in a root `.env` (see `code/.env.example`) to run it.

## Lessons

- Deterministic layers made the output right; the interview was the weakest part (18.9 / 30). Defending decisions out loud needs practice of its own.
- `temperature=0` is not determinism for hosted reasoning models: the quote requirement and the gate are what keep reruns from moving money.
