# LogPulse Day 2: correlate, predict, recommend, advise
_Generated 2026-12-08 11:27 by `python -m logpulse.evaluate` on the filtered dataset._

Checkpoint question: *show the end-to-end working solution that correlates, predicts and recommends with clear evidence.* Every number below is computed by `python -m logpulse.pipeline` from the loghub Spark logs, on the filtered dataset (all failing apps, a weighted 25% sample of clean apps). Why each method was chosen: [docs/MODEL_CHOICES.md](../docs/MODEL_CHOICES.md). Scorecard: [scorecard.md](scorecard.md).

## 1. The agents

| agent | module | output |
|---|---|---|
| Correlation | `correlate.py`: enrich alerts, incidents, lead-lag graph, root cause | `alerts_enriched`, `incidents`, `leadlag_edges` |
| Prediction | `predict.py`: attempt-minute features, LightGBM, calibration, TreeSHAP, memory forecast | `predictions`, `predictor_metrics.json`, `mem_forecast` |
| Recommender | `recommend.py` + `runbook.yaml`: actions, confidence, measured recovery time | `recommendations` |
| Blackboard | `blackboard.py`: read-only DuckDB of every output | `logpulse.duckdb` |
| Advisor | `advisor.py`: Claude Tool Runner over the blackboard, rules fallback | answers in the dashboard |
| Evaluation | `evaluate.py` + `inject_rca.py` | this report, `scorecard.md`, `injected_root_cause.md` |

## 2. Correlate

1,493 alert windows become **160 incidents** in 68 apps (alerts of one attempt less than 5 min apart). Each alert is enriched with its service (logging component), host, role, cluster start-up, dependency (HDFS, JVM memory, YARN, shuffle, driver RPC, Python worker) and the executors and hosts its failure lines blame.

**Root-cause scope** (topology rules, roadmap 5.1):

| scope | scope_text | incidents | then_failed |
|---|---|---|---|
| application | application / driver issue | 88 | 0.89 |
| driver | driver / application code: the app exited with an error and no executor or host problem came first | 47 | 1.0 |
| executor | executor-local issue (memory, skew, bad task) | 23 | 0.78 |
| dependency | storage / HDFS dependency | 1 | 0.0 |
| host | host (node) issue | 1 | 1.0 |

**Lead-lag graph.** Edge A → B when B follows A within 5 min at least 2× more often than after a random minute, seen ≥ 5 times. 47 edges among 12 alert types. Strongest:

| A | B | P(B|A) | base rate | lift | n |
|---|---|---|---|---|---|
| rare_template_spike | unusual_mix | 0.8 | 0.007 | 113.9 | 12 |
| executor_crash | container_exit | 0.31 | 0.009 | 33.8 | 22 |
| memory_pressure | unusual_mix | 0.15 | 0.007 | 20.8 | 6 |
| container_exit | executor_crash | 0.58 | 0.028 | 20.6 | 11 |
| conn_err | container_exit | 0.15 | 0.009 | 16.5 | 28 |
| memory_pressure | silent_exit | 0.27 | 0.017 | 15.8 | 11 |
| exec_lost | container_exit | 0.12 | 0.009 | 12.8 | 10 |
| memory_pressure | mem_kill | 0.73 | 0.058 | 12.6 | 30 |
| conn_err | executor_crash | 0.34 | 0.028 | 11.9 | 63 |
| exec_lost | executor_crash | 0.33 | 0.028 | 11.6 | 28 |
| executor_crash | conn_err | 0.67 | 0.065 | 10.2 | 48 |
| silent_exit | mem_kill | 0.57 | 0.058 | 9.8 | 16 |

PageRank on the reversed graph ranks each type by how much it comes *before* others; root cause = earliest alert, weighted by that rank and by severity.

**Planted root causes:** 10/10 correct (100%): host_cascade 5/5, single_executor 5/5. Details: [injected_root_cause.md](injected_root_cause.md).

## 3. Predict

Target: the application attempt fails within **10 minutes** (also 5). One row per attempt per minute (5,795 rows, 153 attempts, 98 failed), features from the past only, 5-fold split **by application**. Base rate 12% (5 min: 6%).

| model | PR-AUC | ROC-AUC | Brier | recall @ 80% precision | timing AUC |
|---|---|---|---|---|---|
| LightGBM (calibrated) | 0.458 | 0.824 | 0.085 | 10% | 0.769 |
| Logistic regression | 0.365 | 0.724 | 0.108 | 10% | 0.659 |
| Day 1 ensemble score (max, last 10 min) | 0.252 | 0.680 | 0.121 | 2% | 0.646 |

*Timing AUC* is ROC-AUC inside failing attempts only: does risk rise as the failure approaches, rather than only telling failing jobs from clean ones?

**Ablation** (same folds): which features carry the signal.

| features | n | pr_auc | timing_auc |
|---|---|---|---|
| symptoms | 75 | 0.3 | 0.674 |
| symptoms + metrics | 96 | 0.458 | 0.769 |
| all (+ context) | 113 | 0.467 | 0.771 |

Job context (volume, elapsed time, job size) adds nothing, so the model uses symptoms and hidden metrics only; every reason it gives is then a sign of trouble.

**Operating points** (attempt level):

| alert at | failed attempts warned | median lead (min) | warned ≥ 5 min ahead | clean attempts alerted | false alarms / hour |
|---|---|---|---|---|---|
| High (p ≥ 0.70) | 16/98 | 2.6 | 2 | 3% | 0.07 |
| Medium+ (p ≥ 0.40) | 49/98 | 6.3 | 33 | 6% | 0.49 |

**Calibration** (out-of-fold, weighted):

| bin | rows | mean_predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 3232 | 0.043 | 0.044 |
| 0.1-0.2 | 1319 | 0.139 | 0.11 |
| 0.2-0.4 | 847 | 0.282 | 0.33 |
| 0.4-0.7 | 350 | 0.51 | 0.495 |
| 0.7-1.0 | 47 | 0.787 | 0.918 |

**What drives risk** (mean |TreeSHAP|):

| meaning | group | mean_abs_shap |
|---|---|---|
| Python worker p95 (ms) | metrics | 0.698 |
| executor start-ups (since start) | symptoms | 0.49 |
| task p95 (s) (max, last 5 min) | metrics | 0.371 |
| shuffle fetch p95 (ms) | metrics | 0.276 |
| broadcast read p95 (ms) | metrics | 0.267 |
| shuffle fetch p95 (ms) (max, last 5 min) | metrics | 0.245 |
| max robust z (max, last 5 min) | metrics | 0.242 |
| storage memory used (max, last 5 min) | metrics | 0.227 |
| rare-template lines (since start) | symptoms | 0.199 |
| task p95 (s) | metrics | 0.155 |

**The ceiling.** 37 of 98 failed attempts raised no alert at all before the failure line; most simply exit with an error (`User application exited with status 1`). No log-based model can warn about those from errors; case study 3 below is one.

**Python worker latency is the top feature, and partly a job fingerprint.** Median p95 by phase: clean attempts 308 ms, failing, earlier than 10 min 5,306 ms, failing, last 10 min 4,681 ms. It is high throughout failing PySpark jobs, not only just before the failure, so it says *this job is struggling* more than *it fails now*; the timing comes from the symptom features.

**Time-to-exhaustion.** A line through each executor's storage-memory % (last 5 readings) fired on 61 minutes of 39 executors in 7 apps; 75% of those were followed by an app failure within 30 min. Storage memory never exceeded 69% of capacity: the memory kills in this data come from YARN's physical/virtual limit (off-heap, Python workers), which Spark 1.6 does not log, so the forecast is a supporting signal, not the main predictor.

## 4. Recommend

Each incident is matched against `runbook.yaml` (root type or scope 1.0, another type in the incident 0.7, text only 0.6, times the pattern's strength). **Confidence = match strength × predicted risk.** **Recovery time is measured**: minutes from incident start until YARN started a new executor for the app or the app ended, median over past incidents with the same top pattern.

| title | incidents | median recovery (min) | replaced by new executor | then failed | median confidence |
|---|---|---|---|---|---|
| Shuffle fetch failing or slow | 45 | 2.0 | 0.87 | 0.96 | 0.37 |
| Application exited with an error | 40 | 1.0 | 0.57 | 1.0 | 0.12 |
| Executor lost or killed | 27 | 4.0 | 0.93 | 0.85 | 0.2 |
| Executors cannot reach the driver | 22 | 3.0 | 0.77 | 0.59 | 0.31 |
| Executor memory exhaustion | 20 | 1.5 | 0.85 | 1.0 | 0.4 |
| Unusual errors (no known pattern) | 4 | 1.0 | 1.0 | 1.0 | 0.04 |
| Straggler tasks | 1 | 5.0 | 0.0 | 1.0 | 0.09 |
| HDFS input errors | 1 | 3.0 | 1.0 | 0.0 | 0.17 |

## 5. Advisor

Claude (`claude-opus-5-5`) runs through the Anthropic SDK Tool Runner, in-process. Tools: `run_sql` (one read-only SELECT, 50 rows), `list_risky_apps`, `get_incident`, `get_evidence`. The DuckDB file is opened read-only with file and network access disabled and settings locked, so a query cannot write, read other files or re-enable access. Log text is passed as data. Without credentials or network it answers from the same tools with a rules-based template; demo answers can be cached (`python -m logpulse.advisor --precache`).

## 6. Case studies (real failures)

### YARN memory kills before the failure: `application_1485248649253_0056` attempt 1

19 alert window(s) in 1 incident(s) on 7 host(s). Peak 10-min risk **90%**, Medium **11.2 min** before the failure, High **4.2 min** before.

Reasons at peak risk (TreeSHAP): lost executors (last 10 min) = 63 (+0.88); lost executors (since start) = 63 (+0.73); task failures (since start) = 56 (+0.67)

| time | event | evidence |
|---|---|---|
| 2017-03-29 19:31:00 | risk crosses Medium (40%) |  |
| 2017-03-29 19:36:00 | incident: mem_kill (application: application_1485248649253_0056) | Container killed by YARN for exceeding memory limits. 46.3 GB of 46.2 GB virtual memory used. Consider boosting spark.yarn.executor.memoryOverhead. |
| 2017-03-29 19:38:00 | risk crosses High (70%) |  |
| 2017-03-29 19:42:12 | FAILURE (attempt ends with an error) |  |

**Recommended:** Executor memory exhaustion (confidence 0.81; past incidents with this pattern resolved in a median 2 min (n=20))

- Raise spark.yarn.executor.memoryOverhead (YARN kills the container when heap + off-heap exceed its limit), or spark.executor.memory if the trace says Java heap space.
- Add partitions (repartition, spark.default.parallelism) so each task holds less data.
- Persist cached RDDs with MEMORY_AND_DISK and unpersist the ones no longer used.

### Lost executors and shuffle fetch failures cascade: `application_1485248649253_0045` attempt 2

15 alert window(s) in 1 incident(s) on 4 host(s). Peak 10-min risk **91%**, Medium **8.6 min** before the failure, High **4.6 min** before.

Reasons at peak risk (TreeSHAP): task failures (since start) = 98 (+1.12); lost executors (last 10 min) = 108 (+1.03); lost executors (since start) = 108 (+0.89)

| time | event | evidence |
|---|---|---|
| 2017-03-28 11:39:00 | risk crosses Medium (40%) |  |
| 2017-03-28 11:42:00 | incident: fetch_fail (application: application_1485248649253_0045) | Exception in connection from mesos-master-3/10.10.34.13:41763 |
| 2017-03-28 11:43:00 | risk crosses High (70%) |  |
| 2017-03-28 11:47:35 | FAILURE (attempt ends with an error) |  |

**Recommended:** Shuffle fetch failing or slow (confidence 0.72; past incidents with this pattern resolved in a median 2 min (n=45))

- Raise spark.shuffle.io.maxRetries and spark.shuffle.io.retryWait so transient fetch errors do not fail the stage.
- Use the external shuffle service (spark.shuffle.service.enabled) so map output survives a lost executor.
- Check the network and the host that served the missing map output (named in the FetchFailed line).

### No alert before the failure: `application_1485248649253_0008` attempt 1

1 alert window(s) in 1 incident(s) on 1 host(s). Peak 10-min risk **57%**, Medium **4.5 min** before the failure.

The detectors saw nothing before the application exited with an error. Only the predictor's risk rose, from slow-running signs rather than errors; failures like this one come from the application's own code and are the limit of log-based prediction.

Reasons at peak risk (TreeSHAP): Python worker p95 (ms) = 4656 (+1.73); task p95 (s) (max, last 5 min) = 6 (+0.86); WARN lines = 1 (+0.69)

| time | event | evidence |
|---|---|---|
| 2017-03-14 21:08:00 | risk crosses Medium (40%) |  |
| 2017-03-14 21:12:00 | incident: app_failed (driver: container_1485248649253_0008_01_000001) | User application exited with status 1 |
| 2017-03-14 21:12:33 | FAILURE (attempt ends with an error) |  |

**Recommended:** Application exited with an error (confidence 0.12; past incidents with this pattern resolved in a median 1 min (n=40))

- Read the driver's stderr for the user exception: no executor or host problem came before the exit.
- Fix and resubmit; YARN's automatic retry runs the same code and usually fails the same way.

## 7. Caveats

- **Weak labels.** A failure is a terminal failure line or a YARN retry; there is no ground truth in loghub.
- **Detectors are fit on all data** (unsupervised, as on Day 1); their outputs are predictor features. The predictor itself is evaluated out-of-fold by application.
- **Few failures.** About 100 failed attempts: confidence intervals on PR-AUC and lead times are wide.
- **Recovery times** measure what YARN and Spark did in this cluster, not the effect of the recommended actions (the logs cannot show a fix that was never applied).
- **Root-cause accuracy** comes from planted cascades; real incidents have no labelled cause.
