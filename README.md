# LogPulse: predictive incident intelligence on Spark logs

Bosch hackathon. The plan is in [ROADMAP.md](ROADMAP.md) (also [LogPulse_Roadmap.pdf](LogPulse_Roadmap.pdf)). Findings: [Day 1](reports/day1_findings.md), [Day 2](reports/day2_findings.md), [scorecard](reports/scorecard.md). Why each method was chosen: [docs/MODEL_CHOICES.md](docs/MODEL_CHOICES.md).

## Run it

```bash
uv sync
```

Get the data (183 MB compressed, 2.7 GB of raw logs: 194 apps, 3,852 containers):

```bash
mkdir -p data/raw/spark && curl -L -o data/raw/Spark.tar.gz "https://zenodo.org/records/8196385/files/Spark.tar.gz?download=1" && tar -xzf data/raw/Spark.tar.gz -C data/raw/spark
```

Run the whole pipeline, Day 1 and Day 2 (about a minute on an M-series Mac; parsing is half of it):

```bash
uv run python -m logpulse.pipeline
```

Rerun only the Day 2 stages (correlate → predict → recommend → blackboard → evaluate, about 25 s):

```bash
uv run python -m logpulse.pipeline --from correlate
```

Planted root-cause test (host cascades and single-executor controls written into raw logs, in a sandbox):

```bash
uv run python -m logpulse.inject_rca all
```

Ask the advisor (Claude Opus 5.5 over the read-only blackboard; without credentials it answers from rules):

```bash
ant auth login   # or set ANTHROPIC_API_KEY
```

```bash
uv run python -m logpulse.advisor "Why did application_1485248649253_0068 fail?"
```

Cache the demo questions so the dashboard answers offline:

```bash
uv run python -m logpulse.advisor --precache
```

Run the same agents on all data instead of the filtered set (for comparison; outputs go to `data/processed/full/`):

```bash
LOGPULSE_DATASET=full uv run python -m logpulse.pipeline --from features
```

Open the dashboard:

```bash
uv run streamlit run app/streamlit_app.py
```

Run the tests:

```bash
uv run pytest -q
```

## Run order and configuration

| Command | What it does |
|---|---|
| `uv run python -m logpulse.orchestrator` | Runs all stages; skips stages whose outputs are newer than their inputs |
| `uv run python -m logpulse.orchestrator --dry-run` | Lists which stages would run |
| `uv run python -m logpulse.orchestrator --force` | Reruns every stage |
| `uv run python -m logpulse.inject_rca all` | Planted root-cause test, including `resource_exhaustion` (attack simulation) |
| `uv run python -m logpulse.inject all` | Planted-fault test (detector coverage) |
| `uv run pytest -q` | Unit tests |
| `uv run streamlit run app/streamlit_app.py` | Dashboard |

Environment variables:
- `LOGPULSE_RAW_DIR`: raw logs folder (default `data/raw/spark`)
- `LOGPULSE_CLEAN=0`: group templates on masked text instead of cleaned text
- `LOGPULSE_WORKERS`: ingest worker processes (default at most 4)
- `LOGPULSE_DATASET=full`: run downstream stages on all events

Stages: ingest, templates, filter, features, detect, findings, correlate, evidence, defects, predict, recommend, blackboard, evaluate. Each run is logged to `data/processed/run_log.json`.

Outputs:
- `evidence_graph.json`: incidents, alerts, containers, hosts and apps as one graph. `logpulse.evidence_graph.explain()` gives the blamed node and its supporting alerts.
- `defect_suggestions.csv`: per container, the defect its past alerts point to, and the alert type most likely to follow its latest one.

Cleaning (`logpulse/clean.py`) writes `clean_text` at ingest. It only decides which messages share a template, so raw text, masking, signals and evidence are unchanged.

Windows: the sandbox for planted tests uses hard links, so no admin rights are needed.

## Known limits

- Planted faults are placed only in apps the filter keeps, so the planted-fault test measures detection rather than sampling.
- Silent-exit and latency-spike faults are still weakly detected.
- The predictor's High tier warns on about 16 of 98 failed attempts; many failures give no log warning at all.
- The advisor's rules fallback does not use the knowledge base.
- Spark logs only, with no CPU metrics.

## Day 1 agents (`logpulse/`)

| Step | Module | Output in `data/processed/` |
|---|---|---|
| Parser | `parse.py`, `ingest.py`: regex split, stack traces attached, stdout dropped, masking; parallel per app | `events/*.parquet` |
| Templates | `templates.py`: Drain3 over the unique masked strings (473 → 470 templates); maps driver IPs to hosts | `events.parquet`, `templates.parquet` |
| Filter | `filter.py`: drops 7 no-signal INFO templates (counts kept), keeps every failing app and a 25% stratified sample of clean apps (weighted) | `events_filtered.parquet`, `dropped_counts.parquet`, `apps_manifest.parquet`, `filter_report.json` |
| Meaning | `signals.py`: which templates are failures, lifecycle noise, or metric sources | (shared definitions) |
| Metrics | `features.py`: 1-minute container windows, task latency from TID pairs, storage memory %, broadcast/fetch/Python latency, silence | `features.parquet` |
| Anomaly | `detect/`: L1 rules, L2 robust z, L3 Isolation Forest, L4 Markov sequence, L5 silent exit; ensemble with agreement or persistence; lifecycle suppression; evidence lines; `alert_at` | `scores.parquet`, `anomalies.parquet` |
| Findings | `findings.py`: checkpoint report, early-warning lead times, validation against YARN retries | `reports/day1_findings.md`, `findings.json` |

## Day 1 numbers

- 33,236,604 lines → 27,410,250 events → 470 templates. Parser grouping accuracy on loghub Spark_2k: **1.000**.
- Filter: 27.4M → **8.4M events (−69%)**, 228 → 72 MB, 194 → 112 apps. Features are identical to the full-data features for the same apps (tested); recall and lead time are unchanged.
- 68% of minutes with WARN/ERROR are normal executor shutdown; they are suppressed, not alerted.
- 1,493 alert windows. App level, against YARN retries (a label not used for detection): **recall 78%**, false-alarm rate 8% on the full data (7 of those 9 apps logged their own failure but were not retried).
- 62 of 106 failed attempts warned before the failure, median **9.4 min** ahead (measured from when the alert could be raised).

## Day 2 agents (`logpulse/`)

| Step | Module | Output in `data/processed/` |
|---|---|---|
| Correlation | `correlate.py`: service/environment/dependency enrichment, blame parsed from driver lines, incidents (alerts < 5 min apart), lead-lag graph with lift, PageRank, topology rules (dependency → host → application → executor → driver) | `alerts_enriched.parquet`, `incidents.parquet`, `leadlag_edges.parquet` |
| Predictor | `predict.py`: one row per app attempt per minute, "fails within 5 / 10 min", LightGBM vs logistic regression vs Day 1 score, folds by app, Platt calibration, TreeSHAP reasons, High/Medium/Low tiers; memory time-to-exhaustion | `predictions.parquet`, `mem_forecast.parquet`, `predictor_metrics.json`, `predictor_h10.txt` |
| Recommender | `recommend.py` + `runbook.yaml` (11 patterns): matched actions, confidence = match × risk, recovery time measured on past incidents | `recommendations.parquet` |
| Blackboard | `blackboard.py`: every table in one DuckDB file, opened read-only with external access off | `logpulse.duckdb` |
| Advisor | `advisor.py`: Claude Opus 5.5 with the SDK Tool Runner; tools `run_sql`, `list_risky_apps`, `get_incident`, `get_evidence`; rules fallback and answer cache | `advisor_cache.json` |
| Evaluation | `evaluate.py`, `inject_rca.py`: scorecard, case studies, planted root-cause test | `reports/day2_findings.md`, `reports/scorecard.md`, `reports/injected_root_cause.md` |

## Day 2 numbers

- 1,493 alert windows → **160 incidents**; 47 lead-lag edges among 12 alert types (memory pressure → memory kill: P = 0.73, lift 12.6).
- Root cause on planted faults: **10/10** (5 host cascades named the right host, 5 single-executor controls stayed executor-local). Real incidents: 88 application-wide, 47 driver/user code, 23 single executor, 1 host, 1 HDFS.
- Predictor, fail within 10 min, out-of-fold by app: PR-AUC **0.48** (logistic regression 0.36, Day 1 score 0.25, base rate 0.12).
- Medium+ risk: **49 of 98** failed attempts warned, median **6.2 min** ahead (32 at least 5 min ahead), 0.42 false alarms per hour. High: 18 of 98, 2.6 min, 0.07 per hour.
- Ceiling: 37 of 98 failed attempts showed no alert of any kind before failing (mostly user code exiting with status 1).
- 0 of 112 normal volume spikes alerted.
day2 work started
