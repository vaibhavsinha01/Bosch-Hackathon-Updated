# LogPulse × Spark: Hackathon Roadmap

> **Goal:** a multi-agent system that reads Spark logs, finds anomalies, links them across executors and hosts, predicts failures **before** they happen, and recommends fixes. Every claim it makes should come with evidence.

---

## 0. The winning thesis (say this in the first 30 seconds)

> "Spark logs carry **no labels and no CPU or memory metrics**. LogPulse builds both from the log text itself. It turns 33M raw lines into about 40–80 templates, pulls out hidden performance signals (task latency, free executor memory, shuffle fetch time), and **predicts executor and application failures N minutes ahead**. Every alert links to the log lines that caused it."

Most teams will run a generic Isolation Forest over error counts. You will win on four things:
1. **Signals pulled from the logs**, which the guidelines ask for ("CPU/memory if available"). Spark doesn't log CPU, but its log lines do contain memory, latency and spill numbers.
2. **Lead time, measured.** For example: "Predicted 6.5 min before the executor was lost."
3. **Evidence on every alert**: log snippets, the metric window and the root-cause graph.
4. **An honest test:** real failures mined from the data **plus** injected failures where the right answer is known.

---

## 1. Know your dataset (checked against loghub)

| Fact | Value | Implication |
|---|---|---|
| Source | Spark on YARN, CUHK lab cluster of **32 machines** | Multiple hosts mean you can do host-level root cause |
| Size | **33,236,604 lines, 2.75 GiB** | Don't hold it all in pandas. Use polars or DuckDB with Parquet |
| Labels | **None** ("N.A.", "provided as-is… normal and abnormal runs") | You must build weak labels and inject faults (§6) |
| Quirk | "3 machines repaired, some logs lost" | **Silence on a host is itself a signal**, so add gap detection |
| Line format | `17/06/09 20:10:40 INFO executor.Executor: Running task 0.0 in stage 1.0 (TID 8)` | `yy/MM/dd HH:mm:ss LEVEL component: message` with **1-second resolution**, so keep line order to break ties |
| 2k sample | `Spark/Spark_2k.log` has **36 templates**, all normal executor lifecycle | Good for testing the parser (ground truth is in `_structured.csv`), useless for anomalies |
| Full download | `https://zenodo.org/records/8196385/files/Spark.tar.gz?download=1` | Get it **before** the event and check the folder layout (likely one folder per application or container) |

**Hidden metrics inside the Spark templates (your differentiator):**

| Template (from the sample) | Metric you get |
|---|---|
| `Block <*> stored as values in memory (estimated size <*>, free <*>)` | **Free executor memory over time.** This is your memory-pressure signal |
| `MemoryStore started with capacity <*> GB` | Memory capacity per executor, to normalise free memory into a % |
| `Running task X in stage Y (TID n)` → `Finished task … (TID n)` | **Task latency**: pair the two lines on TID |
| `Times: total = <*>, boot = <*>, init = <*>, finish = <*>` (PythonRunner) | Python worker latency breakdown |
| `Reading broadcast variable <*> took <*> ms` | Broadcast latency |
| `Started <*> remote fetches in <*> ms` (full set) | Shuffle and network latency |
| `Starting executor ID <*> on host <*>` | Maps executor to host (needed for topology) |
| `Driver commanded a shutdown`, `RECEIVED SIGNAL`, `ERROR`/`WARN`, stack traces | Lifecycle markers and failure markers |

---

## 2. Architecture: "a system of collaborating agents"

```mermaid
flowchart LR
  RAW[(Spark logs<br/>2.75 GB)] --> P[1 Parser Agent<br/>regex + Drain3]
  P --> DB[(DuckDB / Parquet<br/>shared blackboard)]
  DB --> M[2 Metrics Agent<br/>windows + hidden metrics]
  M --> D[3 Anomaly Agent<br/>rules + stats + IForest]
  D --> C[4 Correlation Agent<br/>timeline + RCA graph]
  C --> F[5 Prediction Agent<br/>LightGBM risk + lead time]
  F --> R[6 Recommender<br/>runbook + confidence]
  DB <--> A[7 Advisor Agent<br/>Claude + tools]
  R --> UI[Streamlit dashboard<br/>+ replay mode + chat]
  A --> UI
```

**Design rule:** agents 1–6 are **plain Python modules**. They are deterministic, fast and testable. Only the **Advisor** is an LLM agent, and it calls the other agents as tools. All of them read and write one DuckDB file, which acts as the shared "blackboard". This is reliable, explainable, and still clearly multi-agent. Skip LangGraph or CrewAI unless you already know them well, because framework debugging eats hackathon hours.

### Stack (works on an M-series Mac with 16 GB, nothing heavy runs locally)
`python 3.11+`, `uv`, `polars`, `duckdb`, `pyarrow`, `drain3`, `scikit-learn`, `lightgbm`, `shap`, `networkx`, `plotly`, `streamlit`, `anthropic`

### Repo layout
```
bosch_hack/
  data/raw/  data/processed/           # gitignored
  logpulse/
    ingest.py      # untar, walk files, attach app/container/host ids
    parse.py       # regex split, multi-line stack traces, masking
    templates.py   # Drain3 over deduplicated masked messages
    features.py    # windowed metrics + hidden metrics
    detect/        # rules.py stats.py iforest.py ensemble.py
    correlate.py   # timeline, lead-lag graph, root-cause ranking
    predict.py     # labels, LightGBM, risk tiers, time-to-exhaustion
    recommend.py   # runbook.yaml → actions, confidence, ETA
    inject.py      # synthetic failure scenarios with known answers
    evaluate.py    # precision/recall, lead time, false alarms/hour
    advisor.py     # Claude tool-use agent
    orchestrator.py
  app/streamlit_app.py  app/pages/
  notebooks/01_eda.ipynb
  ROADMAP.md  README.md  pyproject.toml
```

---

## 3. Before Day 1 (do tonight if you can)

- [ ] Download the full set (≈2.75 GB). Venue Wi-Fi will be slow.
  ```bash
  mkdir -p data/raw && curl -L -o data/raw/Spark.tar.gz "https://zenodo.org/records/8196385/files/Spark.tar.gz?download=1"
  ```
- [ ] Extract it, then **profile** it: count files and folders, see whether paths contain `application_*`/`container_*`, count lines per file, and grep `ERROR|WARN|Exception|SIGTERM|OutOfMemory|lost|killed|refused|timeout` to list counts by message type. **This decides your failure scenarios.**
- [ ] `uv init` and add the dependencies; make a skeleton commit; write the `.gitignore` for `data/`.
- [ ] Get a Claude API credential working: `ant auth login` (or set `ANTHROPIC_API_KEY`). Check that a one-line call works.
- [ ] Agree on team roles (§9) and the DuckDB table schemas (§4.1) so people can work in parallel.

---

## 4. Day 1: "Build the System's Eyes"

**Checkpoint question:** *"Show us how you explored the logs, what key patterns you found, and what early signals indicate risk."*

### 4.1 Ingest and parse (Milestone 1), about 3 h
1. **Regex split** (fast, in polars):
   `^(\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}) (\w+) ([\w.$]+): (.*)$`
   Lines that **don't match** are stack-trace continuations. Attach them to the previous event as `stacktrace`. Exceptions live there.
2. **Attach IDs:** `app_id` and `container_id` (from the file path), `host` and `executor_id` (from `Starting executor ID X on host Y`), `line_no`.
3. **Mask** numbers, IPs, hex, paths, `rdd_\d+_\d+`, TIDs, then run **Drain3 only on unique masked messages**. Spark has few templates, so 33M lines shrink to perhaps a few thousand unique strings. This makes parsing take minutes instead of hours.
4. Keep the pulled-out parameters (TID, stage, size, ms, free) as typed columns.
5. Write `events.parquet` with columns: `ts, line_no, app_id, container_id, host, executor_id, level, component, template_id, template, params…, stacktrace`.
6. **Credibility metric:** run the parser on `Spark_2k.log` and score it against `Spark_2k.log_structured.csv` (grouping accuracy). Put the number on a slide.

```python
from drain3 import TemplateMiner
tm = TemplateMiner()
uniq = df.select("masked").unique()            # dedupe first
mapping = {m: tm.add_log_message(m)["cluster_id"] for m in uniq["masked"]}
```

**Tip:** do all development on about 5% of applications. Run on the full set only once the pipeline works.

### 4.2 Discover key events and metrics, about 2 h
Window = **1 min** (also try 30 s). Entity = application, host and executor.

| Feature group | Columns |
|---|---|
| Volume | `log_count`, `error_count`, `warn_count`, `error_rate`, `n_templates`, `new_template_count` (never seen in normal runs) |
| Tasks | `tasks_started`, `tasks_finished`, `tasks_failed`, `task_ms_p50/p95` (from TID pairing), `inflight_tasks` |
| Memory | `mem_free_min`, `mem_free_pct`, `mem_free_slope`, `spill_count/MB` |
| Latency | `broadcast_ms_p95`, `fetch_ms_p95`, `python_total_ms_p95` |
| Lifecycle | `executor_registrations`, `shutdowns`, `signals`, `silence_sec` (gap since the host last logged) |
| Sequence | Template-count vector (input to Isolation Forest/PCA) |

**EDA outputs for the checkpoint** (notebook plus a dashboard page): lines per app/host, level mix, top 20 templates, **rarest templates**, which apps contain errors, an error-rate timeline, free memory against time for a failing executor, and the task-latency distribution.

### 4.3 Detect early anomalies (Milestone 2), about 3 h
Build **layered detectors**, then combine them:

| Layer | Method | Catches |
|---|---|---|
| L1 Rules | Known bad templates and stack traces (OOM, SIGTERM, lost executor, fetch failure, connection refused) | High precision, and gives labels |
| L2 Statistical | Rolling **robust z-score** (median/MAD) or EWMA per metric, with a **separate baseline per lifecycle phase** (startup, running, shutdown) | Error ramps, latency spikes, memory decline |
| L3 ML | **Isolation Forest** on template-count vectors plus metrics (and, if time allows, a PCA residual, the classic log anomaly method) | Unusual mixes of messages |
| L4 Sequence (stretch) | n-gram/Markov transition probability over template sequences (a cheap stand-in for DeepLog) | Out-of-order lifecycles |
| L5 Silence | Host or executor stops logging while its app is still running | Lost machines (matches the "3 repaired" quirk) |

**Normal spikes vs real anomalies** (an explicit scenario on the slides):
- Bursts at **startup and shutdown** are normal, so baseline them per phase.
- Raise an alert only when **≥2 detectors agree** *and* the signal **persists** (k of the last n windows).
- Volume spikes **without** a rise in error or latency are just load, so suppress them.
- Show this as a concrete chart: "spike A suppressed (normal job start), spike B flagged (latency + errors + memory)".

Each anomaly record holds: `entity, window, score, detectors_fired, top_features, evidence_event_ids`.

### 4.4 Summarise and share insights, about 1 h (prepare the checkpoint)
- A one-page "Findings" view: the top 10 anomalies, the components and hosts affected, early-warning signals with the time window and log snippets.
- A one-line claim per signal, for example: "In X of Y failing executors, free memory dropped below 10% about N min before the failure." **Only use numbers you actually measured.**

### Day 1 evening stretch (if you have energy)
- Write `inject.py` (§6) and the prediction labels (§5.2), so Day 2 starts with modelling.

---

## 5. Day 2: "Build the System's Brain & Advisor"

**Checkpoint question:** *"Show the end-to-end working solution that correlates, predicts and recommends with clear evidence."*

### 5.1 Correlate and enrich events, about 2 h
- **Event timeline per app:** merge anomalies across executors and hosts, sorted by `(ts, line_no)`.
- **Enrich** each event with: service (component, such as `storage.BlockManager` or `executor.Executor`), environment (host), dependency (HDFS via `HadoopRDD`, the driver, YARN) and version, if logged.
- **Lead-lag graph:** for anomaly types A and B, compute `P(B within Δt | A)` and lift over the base rate. Add an edge A→B when lift > threshold. Build it with `networkx`.
- **Root-cause ranking** inside an incident burst. Use the earliest anomaly, weighted by out-degree or PageRank on the reversed graph, plus topology rules:
  - All executors on **one host** fail → host or node issue
  - All executors of **one app** fail at once → driver or application issue
  - **One executor** fails → executor-local issue (memory, skew)
  - Errors that start from `HadoopRDD` → storage or HDFS dependency

  This covers the slide scenario "Multiple service errors (root cause in one service)".

### 5.2 Predict incidents and failures (Milestone 3), about 2.5 h
- **Labels (weak supervision):** a failure event is an L1 rule hit, an abnormal executor end (signal or lost, with no clean shutdown) or an app that ends with errors. Check by reading about 10 of them yourself.
- **Target:** `y = 1` if the entity fails within the **next H minutes** (H = 5 and 10).
- **Features:** the current window plus lags (t-1 … t-5), slopes, rolling max/min, and detector scores.
- **Model:** LightGBM, with a logistic-regression baseline. **Split by application** (GroupKFold) so no data leaks between train and test.
- **Risk tiers:** calibrated probability. High ≥ 0.7, Medium 0.4–0.7, Low < 0.4.
- **Time-to-exhaustion forecast** (a great demo moment): fit a line through `mem_free_pct` over the last k windows to get "Executor 12 runs out of memory in about 4 min".
- **Explain** with SHAP: the top 3 features behind each prediction.
- **Metrics:** PR-AUC, recall at a fixed precision, **mean lead time**, false alarms per hour.

### 5.3 Generate actionable recommendations, about 1.5 h
`runbook.yaml` maps a pattern to an action, a confidence and an ETA. The LLM only *words* and *tailors* the advice; the rules ground it.

| Detected pattern | Recommended action |
|---|---|
| Free memory trending to 0, spills, OOM | Raise `spark.executor.memory` / `spark.executor.memoryOverhead`; add partitions; persist `MEMORY_AND_DISK`; unpersist unused RDDs |
| Executor lost, SIGTERM, container killed | Check node health; raise memoryOverhead; enable `spark.speculation`; exclude the bad node |
| Straggler tasks (p95 ≫ p50) | Turn on speculation; salt skewed keys; repartition |
| Shuffle fetch slow or failing | Raise `spark.shuffle.io.maxRetries`/`retryWait`; use an external shuffle service; check the network |
| Broadcast read slow | Make the broadcast smaller or lower the auto-broadcast threshold; raise the broadcast timeout |
| HDFS input errors | Check DataNode and replication health; retry the job |
| Driver disconnect | Raise driver memory and `spark.network.timeout`; check the heartbeat interval |
| Host goes silent | Drain or restart the node; reschedule its executors |

- **Confidence** = rule match strength × model probability.
- **Expected recovery time** is **taken from the data**: the median time from failure to the next executor registering or the app finishing in past incidents. That beats a made-up number.

### 5.4 Advisor Agent (Claude with tool use), about 2 h
Use the Anthropic Python SDK **Tool Runner**. Your Python functions become tools, and the SDK runs the call loop for you. Run it in-process with the Streamlit app so it can read the local DuckDB directly. (Managed Agents, where Anthropic hosts the loop, is the alternative, but a local loop is simpler here.)

```python
import anthropic, duckdb
from anthropic import beta_tool

client = anthropic.Anthropic()          # uses `ant auth login` or ANTHROPIC_API_KEY
con = duckdb.connect("data/processed/logpulse.duckdb", read_only=True)

@beta_tool
def run_sql(query: str) -> str:
    """Run a read-only SELECT on tables events, features, anomalies, incidents, predictions. Max 50 rows."""
    if not query.lstrip().lower().startswith("select"):
        return "Only SELECT is allowed."
    return con.execute(query).df().head(50).to_markdown()

@beta_tool
def get_incident(app_id: str) -> str:
    """Return timeline, root-cause ranking, risk and recommended actions for an application."""
    ...

@beta_tool
def get_evidence(entity: str, start: str, end: str) -> str:
    """Return raw log lines and metric values for an entity in a time window."""
    ...

runner = client.beta.messages.tool_runner(
    model="claude-opus-5-5",
    max_tokens=16000,
    system=("You are LogPulse, an SRE advisor for Spark. Answer only from tool results. "
            "Cite timestamps, hosts and log lines as evidence. Say what you don't know."),
    tools=[run_sql, get_incident, get_evidence],
    messages=[{"role": "user", "content": "Why did application_X fail and what should I do?"}],
)
final = runner.until_done()
```

- Demo questions: *"Why is memory high on executor 12?"*, *"What should I do?"*, *"Which host caused the cascade at 14:32?"*, *"Which apps are high risk right now?"*
- **Fallback:** if the venue network or the API fails, a rules-based template answer is built from `get_incident()`. Pre-cache 3 answers for the demo.

### 5.5 End-to-end integration and dashboard, about 2 h
Streamlit pages:
1. **Overview:** KPIs (apps analysed, anomalies, High-risk count), the risk table with actions
2. **Timeline:** log volume, error rate, free memory and task p95, with anomaly markers and a predicted-risk band
3. **Heatmap:** host × time anomaly score (shows cascades at a glance)
4. **Root cause:** incident graph (pyvis/networkx) with the top-ranked cause highlighted
5. **Evidence drawer:** click any alert to see its log lines, metric window and SHAP features
6. **Advisor chat**
7. **⭐ Replay mode:** a time slider replays a historical app "live". Risk climbs, the alert fires, and *then* the failure happens. **This is your demo's money shot.**

---

## 6. Validation: "at least one known failure scenario"

**A. Mined real failures.** Choose 2–3 apps with clear failures from your profiling. Write each one up as a case study with its timeline.

**B. Injected failures (`inject.py`).** Take a *normal* app's log and change it so you know the right answer:

| Scenario (from the slides) | Injection |
|---|---|
| Errors rising before a failure | Insert WARN/ERROR lines at a rising rate, then a lost-executor or signal line |
| Memory rising before degradation | Rewrite `free <*>` in MemoryStore lines to fall steadily toward 0, then an OOM |
| Response time spike before an outage | Stretch the gap between `Running task` and `Finished task` by 5–20× |
| Multiple service errors, one root cause | Fail one host, so every executor on it errors in a cascade |
| Normal spike vs real anomaly | Add a volume burst *without* errors or latency change. The system should **not** alert |

**Scorecard (put it on a slide):** detection precision/recall/F1, mean lead time, false alarms per hour, root-cause top-1 accuracy (on injected cascades), and parser grouping accuracy on Spark_2k. Label clearly which results come from injected data and which from real data. Judges reward honesty.

---

## 7. Coverage map: slide requirements → where you meet them

| Requirement | Where |
|---|---|
| Understand logs | §4.1 parser, templates, EDA |
| Detect anomalies | §4.3 layered detectors and ensemble |
| Correlate events | §5.1 timeline, lead-lag graph, topology root cause |
| Predict failures | §5.2 LightGBM risk + time-to-exhaustion |
| Recommend actions | §5.3 runbook + confidence + data-derived ETA |
| Advisor (NLP) | §5.4 Claude Tool Runner |
| Simple dashboard | §5.5 Streamlit + replay |
| Known failure for validation | §6 mined + injected |
| Out of scope respected | Offline replay only: no Grafana/Dynatrace, no production connection, no Kubernetes |

---

## 8. Demo script (5–7 min) and pitch

1. **Hook (30 s):** "Engineers read logs *after* an outage. LogPulse reads them *before*."
2. **Data (45 s):** 33M lines → N templates; no labels and no metrics, so we built both. Show the parser accuracy.
3. **Replay (2 min):** play a failing app. Risk turns Medium, then High. Alert: *"Executor 12 out of memory in about 4 min, 82% confidence."* Then the failure arrives. **Point out the lead time.**
4. **Evidence (45 s):** click the alert to show the log lines, the free-memory chart and the SHAP reasons.
5. **Root cause (45 s):** the cascade heatmap leads to host H as root cause, shown on the graph.
6. **Recommend + Advisor (1 min):** the actions table, then ask the advisor "What should I do?" and get an answer grounded in evidence.
7. **Scorecard (30 s):** precision/recall, lead time, false alarms/hour, and the suppressed normal spike.
8. **Close (15 s):** architecture slide and next steps (streaming ingestion, feedback loop).

**Record a backup video of the demo** before the final round.

---

## 9. Team split (assumes 4 people; with 3, merge C and D)

| Person | Day 1 | Day 2 |
|---|---|---|
| **A: Data** | Ingest, parser, Drain3, Parquet/DuckDB, parser accuracy | Event timeline, enrichment, `inject.py` |
| **B: ML** | Features, hidden metrics, detectors, ensemble | Labels, LightGBM, risk tiers, SHAP, `evaluate.py` |
| **C: Agent** | Runbook draft, credential setup, mining real failures | Correlation graph, root cause, recommender, Advisor agent |
| **D: UI/Pitch** | EDA visuals, Streamlit skeleton, checkpoint deck | Dashboard + replay, slides, demo rehearsal, backup video |

**Sync points:** freeze the schemas at Day 1 H+1. Integrate at the end of every block. **Feature freeze at Day 2 H-2.** After that, only rehearse and fix bugs.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| 33M lines too slow | Dedupe masked messages before Drain3; polars + Parquet; develop on 5% |
| No labels | Weak labels + injection + read 10 by hand; be explicit about it |
| Few real failures | Injected scenarios carry the scorecard; real ones become case studies |
| Data leaks between train and test | GroupKFold by application; build features only from past windows |
| LLM or network down at the venue | Rules fallback, cached answers, everything else runs locally |
| Scope creep | §7 coverage map is the contract: if it isn't on it, don't build it |
| Demo breaks live | Fixed replay app, pre-computed artifacts, backup video |

---

## 11. Hour-by-hour cheat sheet

**Day 1:** H0–1 setup and profiling · H1–4 parse and templates · H4–6 features and EDA · H6–9 detectors and ensemble · H9–10 findings and checkpoint deck · *(evening: injector and labels)*

**Day 2:** H0–2 correlation and root cause · H2–4.5 prediction and risk · H4.5–6 recommender · H6–8 advisor and dashboard/replay · H8–9 scorecard · H9–10 **freeze, rehearse ×3, record backup**
