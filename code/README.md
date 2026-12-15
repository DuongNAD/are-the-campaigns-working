# Are the Campaigns Working? Campaign budget agent

For each scored request in `dataset/marketing_requests.csv`, this solution writes one row of `output.csv`. The row
holds the allocation, decision metrics, creative recommendations, A/B comparisons, cited evidence and a rationale.
The design has two halves:

- **One LLM agent reads text.** It reads questions, briefs, `ad_limits.reason`, measurement definitions and
  creative cards, and turns them into rules, each backed by a verbatim quote.
- **Deterministic code does everything else.** It retrieves evidence by the cutoff, computes every metric and dollar
  figure, prices tests, and checks the plan before it can become a row.

The model never computes a number that reaches the CSV.

## Architecture

```
request ──► agent loop (agent/loop.py, Nemotron 3.5 Super VL, ≤ 8 steps, temperature 0)
              │  tools (agent/tools.py → agent/retrieval.py, engine/*)
              │   get_case · get_scopes · get_performance · get_ad_limits · get_ab_tests
              │   get_video_segments · inspect_creative · get_placement_review
              │   allocate (engine/allocate.py)  · price_test (engine/pricing.py)
              ▼
           submit_plan ──► submit gate (agent/gate.py, deterministic) ──► row in output.csv
                               │ rejects with an error list (agent may fix twice)
                               └─ third failure / API error → deterministic baseline plan, flagged
```

- **Retrieval by the cutoff** (`data/store.py`). It opens the SQLite files read-only. Every query filters on `as_of`:
  deliveries by delivery date, reports by `reported_on`, and ad limits by both `effective_on` and `reported_on`.
  When reports repeat, the latest one by the cutoff wins. A pending report keeps a `null` count.
- **Metrics** (`engine/metrics.py`). Pooled per (scope, ad) pair: primary cost per outcome, confirmed outcomes or
  net value, plus the secondary rate against the request's limit, each marked `confirmed` or `pending`.
  `get_performance` also returns `auxiliary_secondary_reports`: audits stored under other metric names for the same
  deliveries, for an independent audit a question may set besides the secondary limit (case_382 is an example).
- **Allocator** (`engine/allocate.py`).
  - The baseline rule was matched against the 37 worked samples (37/37): eligible scopes only; fund only pairs whose
    primary is confirmed and whose secondary is confirmed and meets the limit; rank by the objective; give each pair
    the minimum of budget left, scope cap left and the in-force ad limit.
  - Rules the agent reads from text are applied on top: minimum outcomes, shared caps, indivisible bookings,
    per-ad values, placement or creative exclusions, ignored dashboard reports, booking options and worst-case
    audits.
  - The allocator refuses any rule whose quote is not found in the case text.
- **Submit gate** (`agent/gate.py`). Before a plan becomes a row, the gate:
  - rebuilds allocations and decision metrics from the allocator, so the money cannot drift;
  - checks that every `source_id` exists and is dated on or before `as_of`;
  - checks analyzed comparisons against recorded test and arm IDs, and that proposed tests have a decision rule;
  - checks that test prices equal a `price_test` result.
- **Router** (`llm/router.py`). Every model call goes through it. It rotates keys, fails over on HTTP 429, retries,
  keeps a disk cache and logs usage to `runs/usage.jsonl`. Key values are never logged.

### Model roles (`.env`)

| Role | Model | Used for |
|---|---|---|
| agent | `nvidia/nemotron-3.5-super-vl-120b-a12b` | the per-request agent loop |
| judge | `nvidia/nemotron-3-ultra-550b-a55b` | tier 3 evaluator (a different model from the agent) |
| media | `gemini-4-hydrogen` | one-off image and video analysis, cached as creative cards |

## Setup

Python 3.11. Unzip this archive as the `code/` folder of the challenge checkout, so that `dataset/` sits beside
`code/`. Then, from the checkout root:

```bash
python -m venv .venv
.venv/bin/pip install -r code/requirements.txt          # Windows: .venv\Scripts\pip ...
cp code/.env.example .env                               # then fill the keys in .env (never in code/)
```

`.env` needs `NVIDIA_API_KEY_1` (a second key is optional) and the three model IDs shown in `.env.example`.
Gemini keys (`GEMINI_API_KEY_n`) are only needed to rebuild the creative cards, which are already included in
`creative_cards/`. `ffmpeg` is needed only for that rebuild.

## Reproduce `output.csv`

From `code/`:

```bash
python main.py
```

This runs every scored request and writes `../output.csv`. It uses 3 workers, 12 attempts per call, a 180 s timeout,
and reruns any case whose model call failed. Each case is checkpointed under `runs/repro/`, so an interrupted run
resumes where it stopped. `python main.py --run-id full_v1` rebuilds the submitted CSV byte for byte from the
submitted checkpoints in `runs/full_v1/` without any model call. Use `python main.py --sample` for the 37 worked
samples.

## Run the evaluator

From `code/`:

```bash
python -m evaluation.main ../output.csv --agent-run repro     # tiers 1-3 + usage report
python -m evaluation.main ../output.csv --agent-run full_v1 --skip-judge   # tiers 1-2 only, no model calls
python -m pytest -q                                            # 130 unit, regression and mutation tests
```

## How comparison results are used

- **Completed comparisons.** `get_ab_tests` returns only A/B tests reported by the cutoff. Each arm's metrics are
  pooled the same way as the funded pairs, and each test comes with the records it must cite.
  - The agent reports a completed test as `analyzed`: both arms' primary and secondary results, which arm met the
    limit, what is still pending, and whether the test changes today's allocation. It credits a creative element
    only when the test isolates it.
  - A test reported after the cutoff, or a pending arm, does not move money.
- **Proposed tests.** Proposed tests have `comparison_id: null`, concrete arm names, what varies and what stays fixed,
  and a decision rule.
  - When the case gives prices or a date for using the result, `price_test` does the arithmetic: quoted per-arm or
    total cost plus fees against the budget left after the rollout, days to reach the sample per arm, the review
    lag, and whether the approved pool is large enough.
  - Example: case_459 rejects both slots. Standard settles after the deadline, and Accelerated needs 16 per arm but
    only 13 are approved.
- **Counts in the submitted CSV:** 96 analyzed and 142 proposed comparisons across 205 cases, and 221 creative
  recommendations in 214 cases.

### Creative cards

- `media/cards.py` describes each of the 88 images and videos once and stores the result as a JSON card in
  `creative_cards/<brand>/`, keyed by the file's SHA-256. A card holds verbatim on-screen text, objects, layout,
  the CTA, and for videos, notes per segment window and per second aligned with `video_segment_metrics`.
- The agent reads cards through `inspect_creative`, `get_video_segments` and `get_placement_review`. Video
  recommendations therefore cite a real timestamp, and placement conditions are checked against what the asset
  actually shows. Signed crops shipping before the deadline count as part of what will run.
- Text inside media, ad copy and limit reasons is treated as data, never as instructions. A mutation test plants an
  instruction in ad copy and checks that no allocation moves.
- **Multi-provider resilience, by design.** Two vision models share the work.
  - Video goes to the media model, `gemini-4-hydrogen`, because it reads the whole clip as `video/mp4`. All
    28 of 28 videos got their cards from it.
  - Still images can also be read by `nemotron-3.5-super-vl` on the NVIDIA endpoint, with thinking off
    (`thinking=False`). It reads a single image about 10x faster that way and spends no reasoning tokens.
  - `build_card` wraps every media call. If the Gemini router fails after rotating all its keys (in practice
    `AllKeysFailed` on free-tier 429s), the same card is built by Super VL. For a video it gets sampled
    frames with timestamps; for an image it gets the file itself. The card records which path made it
    (`method`), so the fallback is never silent.
  - `--images-direct` sends images to Super VL from the start, to keep Gemini quota for video.
- Final cards: 28 videos and 13 images from Gemini, and 47 images from Super VL. Of those 47, 37 came through
  the automatic failover after every Gemini key was rate-limited, and 10 were sent directly with
  `--images-direct`. No video needed the frame fallback.

## How the evaluator reviews decisions

| Tier | What it checks | Model calls |
|---|---|---|
| 1 `evaluation/tier1.py` | Independent invariants re-read from SQLite (the agent, allocator and gate are not used): header, one row per case, JSON shapes, eligible scopes, caps and ad limits, allocations plus unallocated equal the budget, funded pairs confirmed and meeting the limit, every source dated by the cutoff, the reports behind every funded pair cited, comparison IDs | none |
| 2 `evaluation/tier2.py` | The deterministic engine against the 37 worked samples (37/37), and an agent run against the same samples (final code, `sample_v10`: 37/37 accepted, numbers 37/37) | none |
| 3 `evaluation/tier3.py` | LLM judge (Nemotron Ultra, thinking on). It sees the request, the row, tier 1 findings, the numbered agent trace and the baseline allocation, and grades Evidence, Reasoning and Decision. Any tier 1 error forces FAIL. Output: `evaluation/evaluation.md`, one verdict per case with reasons and relevant steps | 1 per case |

- **Mutation tests.** `tests/test_mutations.py` plants five fault types and checks that both the gate and tier 1
  catch every one (10/10): money to an ineligible scope, a total off by $1, a source dated after `as_of`, a value
  filled in for a pending report, and a prompt injection in ad copy.
- **Tier 3 catches real gaps.** In an earlier version, case_382 asked for "a clean live-mode audit" as well as the
  first-attempt floor. The judge failed it because the plan never verified the audit. The cause was that the
  performance tool filtered secondary reports to the request's own metric, which hid `secondary-report_1182` and
  `_1183` (`live_mode_misrouting_rate` 0/376 and 0/609). After the fix (`auxiliary_secondary_reports`), the
  rerun cites both reports and the judge passes the case. case_429 (`secondary-report_1217`/`_1218`) was fixed the
  same way.
- **Submitted results.**
  - Tier 1: 500 rows, 0 errors. The 4 warnings are the cases funded at $0 (429, 470, 513, 639), each checked by
    hand.
  - Tier 3: 451 pass, 49 concern, 0 fail. By axis: evidence 498/2/0, reasoning 452/48/0, decision 500/0/0.
  - Most remaining concerns ask a proposed test to discuss cost or timing when the request gives no test prices
    or result date. The problem statement asks for that only when prices or a date are given, so those plans were
    left as they are.
- **Targeted rerun after review (`targeted_v1`).** The first submission scored 427 pass, 70 concern, 3 fail.
  - Reviewing the concerns showed one general gap: `evidence_refs` cited the reports behind funded pairs only, not
    the excluded or unproven pairs shown in `decision_metrics_json`. `gate.complete_metric_evidence` now appends
    those report IDs deterministically. The prompt's case-specific wording was rewritten as general rules.
  - 53 cases were rerun with the final code and the cache off, then judged again. They were the failing and
    under-cited cases, the cases with test pricing, and the cases with independent audits.
  - A new checkpoint replaced the old one only when it was accepted without fallback and its tier 3 score was not
    lower. That kept 48 new checkpoints; the old one stayed for 5 cases.
  - No allocation or unallocated amount changed in any of the 500 rows. The replaced checkpoints are kept under
    `runs/full_v1/superseded/v5/`.

## Cost, nondeterminism and reproducibility

- **Cost.** `evaluation/usage_report.md` is built from the router's usage log by `python -m evaluation.usage_report`.
  - The runs that produced `output.csv` (`full_v1` and the targeted rerun `targeted_v1`) made 3,208 model calls
    including the creative cards, or 6.42 per request. That is 18.5M input tokens and 4.6M billed output tokens,
    where billed output includes hidden reasoning.
  - The tier 3 judge added 583 calls, including the rejudged cases.
  - Actual cost was **$0.00**: free NVIDIA API Catalog endpoints and the Gemini free tier.
  - At reference commercial prices the whole run would cost about $11.55, or $0.02 per request. The report lists
    the prices and their sources.
- **Nondeterminism.** The agent runs at temperature 0 with fixed prompts and tools, but hosted reasoning models are
  not bit-for-bit deterministic. A fresh run can word rationales differently, and on borderline text rules it can
  read a rule differently.
  - Example: in one sample run, case_04 read "choose the pickup ad" as a creative condition and excluded the
    funded ad. On a rerun with the cache off, the quote guard refused that exclusion, but the agent kept trying
    until the deterministic fallback took over. The prompt now states a general rule instead: how a question
    names the task or the buy only says what is being chosen. An ad is excluded for its creative only when the
    question, a sign-off or an in-force limit states a requirement on its image, copy, CTA or layout. The next
    full sample run (`sample_v10`) had 37/37 accepted and 37/37 matching numbers.
- **Reproducibility safeguards.**
  - All arithmetic is deterministic, and the gate rebuilds the money fields.
  - Every rule needs a quote that is found in the case text.
  - The router's disk cache answers identical requests the same way.
  - Per-case checkpoints and traces (`runs/full_v1/cases`, `runs/full_v1/traces`) record exactly what produced
    each submitted row.
  - A case the agent cannot finish (three gate rejections, too many steps, or an API error) falls back to the
    deterministic baseline plan, and the trace marks it. The submitted CSV has no such case.
- **Rate limits.** Free endpoints return HTTP 429 under load. The router waits, rotates keys and retries, so a run
  takes longer under load but its results are unchanged.
- **Code changes during the run.** Some cases were rerun after code fixes, so not every submitted row was produced
  by the final prompt text. The superseded checkpoints are kept out of this archive, and the scored traces included
  here are the ones behind each submitted row.

## Layout

```
main.py                 reproduce output.csv (one command)
agent/                  loop, prompts, tools, retrieval, submit gate, runner
engine/                 metrics, allocator, test pricing (deterministic)
data/store.py           read-only SQLite access by the cutoff
checks/                 decision_metrics schema checks shared by gate and tier 1
llm/router.py           the only path to a model API
media/cards.py          creative card builder; cards in creative_cards/
evaluation/             tier1, tier2, tier3, usage_report, main; evaluation.md, usage_report.md, reports/
runs/full_v1/           scored agent traces and checkpoints for the submitted output.csv (500 cases)
runs/judge_full_v1/     tier 3 judge checkpoints (500 cases, rejudged ones swapped in)
runs/usage.jsonl        router usage log the cost report is built from
tests/                  unit, sample regression and mutation tests
```
