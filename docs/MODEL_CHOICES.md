# LogPulse: why each method was chosen (Day 1 and Day 2)

Every choice below is backed by a number measured on the loghub Spark dataset (33,236,604 lines, 194 apps, 3,852 containers). Results come from [reports/day1_findings.md](../reports/day1_findings.md) (filtered run) and [reports/day1_findings_full.md](../reports/day1_findings_full.md) (same code on all data).

## At a glance

| Stage | What we use | Why | Rejected alternatives |
|---|---|---|---|
| Storage and compute | polars (lazy) + Parquet, DuckDB for queries | 33M rows on a 16 GB fanless laptop: columnar, streaming, multi-core. Whole Day 1 runs in 2 s on the filtered set | pandas (needs the data in RAM; ~10× slower), Spark (cluster overhead for a laptop) |
| Line split | One regex for `yy/MM/dd HH:mm:ss LEVEL component: message` | Spark's header is fixed, so a regex is exact and fast | ML parsers for the header (pointless for a fixed format) |
| Templates | Mask variable tokens, then **Drain3** on the *unique* masked strings | 27.4M messages collapse to 473 unique strings, so Drain runs in seconds. Grouping accuracy **1.000** on the loghub Spark_2k ground truth | Spell, IPLoM, LenMa (lower accuracy on loghub benchmarks), LLM parsing (cost and non-determinism for 27M lines, no accuracy left to gain) |
| Data reduction | Filter agent: drop 7 no-signal templates (counts kept), stratified app sample | 27.4M → 8.4M events (**−69%**), 228 → 72 MB; features identical; recall and lead time unchanged | Random sampling (loses rare failures), cropping apps to failure periods (removes the normal data detectors learn from) |
| Unit of analysis | 1-minute window per container (executor or driver) | Timestamps have 1 s resolution and failures build up over minutes; failures are executor-level | 30 s windows (74% of minutes are already empty), per-app windows (hides which executor failed) |
| L1 | Rules over failure templates, weighted by family | High precision, explainable, and they become Day 2's weak labels | Supervised classifier (no labels exist) |
| L2 | Robust z-score (median/MAD) per role | Counts are mostly zero and heavy-tailed; median/MAD ignore the outliers we look for | Mean/std z (inflated by the outliers), per-executor rolling baselines (62% of containers live ≤ 5 min) |
| L3 | **Isolation Forest**, 1% budget | Unsupervised, no distribution assumption, linear time, few knobs, finds *combinations* single metrics miss | One-Class SVM, LOF, autoencoders, LSTM (see below) |
| L4 | First-order **Markov** model of template transitions | Catches out-of-order lifecycles that counts cannot see; trains by counting in ~1 s; shows the exact rare step | DeepLog (LSTM): needs training and tuning, and is a black box for the same question |
| L5 | Silent exit: executor log ends without a goodbye while its app runs on | A killed JVM or lost machine cannot log its own error; the missing goodbye is the only trace. **0** hits in clean apps | Mid-life silence (idle executors are silent by design: 4,180 false windows) |
| Ensemble | Rule or silence alerts directly; L2-L4 need 2 votes or persistence | Direct evidence is trusted, statistical evidence is confirmed | Learned meta-model (no labels on Day 1; Day 2's LightGBM does this) |
| Validation | YARN retry as an independent label; lead time from `alert_at` | No detector uses the retry, so it is an honest test; lead time cannot start before the alert could exist | Validating against our own L1 rules (circular) |

## 1. Parsing

- **Regex header split.** Every Spark log line starts with the same header. Lines that don't match are either stack trace lines (attached to the event before them) or application stdout. 5.6M stdout lines (`Update row: N`, 98.7% of them) and YARN settings dumps are dropped.
- **Crash lines are kept.** The first version of the trace pattern dropped 2,216 lines such as `Exception in thread "main" ...` and `Container exited with a non-zero exit code 143`. Each was the only record of a crash or an exit code, so the pattern now attaches them (`tests/test_parse.py::test_crash_and_container_diagnostics_are_kept`).
- **Masking before Drain3.** IPs, paths, URLs, block ids, sizes and numbers are replaced with tokens first. Equal message shapes then become one string, so Drain sees 473 strings instead of 27.4M messages, and it cannot over-split on, for example, hundreds of block ids.
- **Why Drain3.** Drain uses a fixed-depth parse tree with a similarity threshold. In the loghub parser benchmark (Zhu et al., ICSE-SEIP 2019) it had the best average accuracy of the 13 parsers tested across 16 log types, and it is among the fastest. It is deterministic and needs no training. We measured grouping accuracy 1.000 on Spark_2k, so a more complex parser has nothing left to gain.

## 2. Filtering: a smaller dataset for the rest of the pipeline

The filter agent (`logpulse/filter.py`) makes three cuts. Each one is chosen so that no detector loses anything it uses.

| Cut | What | Why it is safe | Measured |
|---|---|---|---|
| Rows | Drop 7 INFO templates that repeat once per task or cached block: `Got assigned task` (a 1:1 duplicate of `Running task`), `Found block locally`, three HDFS commit lines, `Partition not found, computing it`, `Removing RDD` | None carries a metric or a failure meaning. Their per-minute counts are saved, so `n_events`, `n_templates` and `n_cache_miss` stay exact. WARN/ERROR rows and rows with a stack trace are never dropped | 10.7M rows (39% of all events) |
| Columns | Drop `masked` | Only needed to mine templates; `template_id` stays | 228 → 72 MB with the other cuts |
| Apps | Keep all 85 apps with failure evidence (a failure template, an executor JVM crash, or a YARN retry). From the 109 clean apps keep a seeded 25% sample in each size band (minimum 1 per band) | Failures are rare, so every case is kept. Clean apps are needed for baselines, for measuring false alarms and for Day 2 fault injection, but 109 of them are redundant. Size bands keep short, medium and very long jobs represented | 194 → 112 apps |

**Proof that it loses nothing:**
- Features built from the filtered table are **identical in all 45 columns and all 46,590 windows** to features built from the full table for the same apps (`tests/test_filter.py`).
- Every WARN/ERROR row of every kept app is kept (tested).
- On the same code, recall stays **78%**, the number of failures warned stays **62 of 106**, and the median lead stays **9.4 min** (table in section 8).

**Honest precision on a sample.** The kept clean apps are a sample, so each one carries a weight: the apps in its band divided by the apps kept from it (about 4). False alarms are re-weighted with these weights, which is inverse-probability weighting. This is unbiased, but with only 34 clean apps in the sample the estimate has variance. The full data has 2 truly clean apps with alerts; the 25% sample happened to contain neither, so the filtered false-alarm rate (6%) is lower than the full-data one (8%). **Quote the full-data false-alarm rate.**

**Why not other reductions:**
- **Random line or app sampling** would drop many of the rare failing apps.
- **Keeping only failing apps** removes the normal behaviour that L2 and L3 learn, and makes false alarms impossible to measure.
- **Cropping each app to the minutes around its failure** biases every detector, because the normal minutes are exactly what tells it what normal looks like.

## 3. Features: 1-minute container windows

- **Entity = container.** Failures in this data are executor-level first (lost executors, memory kills, fetch failures) and kill the app later. A per-app window would hide which executor is in trouble.
- **1-minute windows.** Timestamps have 1-second resolution. 74% of container-minutes are already empty, so 30 s windows would be even sparser, and minutes match the lead times we measure (median 9.4 min).
- **Silent minutes are kept as zeros**, so silence is visible.
- **Metrics pulled from log text:**
  - task latency, by pairing `Running task … (TID n)` with `Finished task … (TID n)`
  - storage memory used as a % of `MemoryStore` capacity (the meaning of the `free` field is detected per container, because Spark 1.6 logs *used* memory there)
  - broadcast, shuffle-fetch and Python-worker latency, from their `took N ms` lines

## 4. L1 rules

- **What.** Templates grouped into failure families (`mem_kill`, `exec_lost`, `fetch_fail`, `executor_crash`, `container_exit`, …), each with a weight for how sure we are that it means real damage.
- **Why.** Known failure messages are the highest-precision signal there is, and they become the weak labels for Day 2's predictor.
- **Lifecycle is not failure.** `Driver … disassociated! Shutting down` is logged at ERROR in 189 of 194 apps on every normal exit; 68% of minutes with WARN/ERROR hold only such lines. Counting raw errors would flag almost every app, so these templates are tagged as lifecycle and excluded.
- **Chronic is not predictive.** `Exception in thread "ContainerLauncher"` (an expired token from clock skew) appears in 144 apps. Those apps fail *less* often (37%) than the others (56%), so it is reported as cluster health and counted as a feature, never alerted on.

## 5. L2 robust z-score

- **Formula.** z = (x − median) / max(1.4826·MAD, (p99 − p50)/3), per role (driver or executor), on log-transformed counts and latencies.
- **Why median/MAD.** The data is mostly zeros with heavy tails. The mean and standard deviation are pulled up by the very outliers we want to find; the median and MAD are not (50% breakdown point). The (p99 − p50)/3 floor stops a MAD of 0 from turning every single error into a huge z.
- **Why a population baseline, not each executor's own history.** 62% of containers live 5 minutes or less (median: 2 active minutes), so a per-executor rolling baseline would never have enough history. Separate driver and executor baselines stand in for the roadmap's per-phase baselines, because the driver is where startup and shutdown chatter concentrates.
- **Threshold z > 4.** Conservative because 9 metrics are tested per window. It fires on 2.0–2.1% of active windows. Persistence (2 of the last 3 minutes) lets L2 alert on its own; a single spike needs a second detector.

## 6. L3 Isolation Forest

- **What.** 300 trees over 13 window metrics plus "metric missing" flags, log-transformed, with a contamination budget of 1%.
- **Why Isolation Forest:**
  - It needs no labels and assumes no distribution: anomalies are simply points that random splits isolate quickly.
  - It runs in linear time and copes with mixed, mostly-zero features after `log1p`.
  - It has two knobs (trees and budget), and it catches *combinations*, for example many exceptions together with slow tasks, that no single z-score crosses.
- **Rejected:**
  - **One-Class SVM:** O(n²) memory and time, and sensitive to feature scaling and kernel choice.
  - **LOF:** neighbourhood density breaks down with mostly-zero features and costs O(n²).
  - **Autoencoders and LSTMs:** need much more tuning, run time and data than 13 features justify, and are hard to explain to an operator.
  - **PCA residual** (the classic log-anomaly method) is a reasonable second choice; it is left for Day 2 if needed.
- **It only votes.** In the filtered run L3 raises 0 alerts alone. It confirms L2 or L4 instead, which keeps its 1% budget from turning into 1% false alarms.

## 7. L4 Markov sequence and L5 silence

**L4 Markov sequence**
- **What it models.** P(next template | current template), counted over every container. A step is *rare* when P < 1e-4 and the current template was seen at least 1,000 times, so the estimate is reliable.
- **Why a Markov model, not DeepLog.** DeepLog's LSTM asks "is the next event unexpected?". A first-order Markov model asks the same question, trains by counting in about a second, and can show the operator the exact rare step. The most common one in our alerts is `Finished task … -> Error sending message [Heartbeat …]`: the executor finished work, then could not reach the driver.
- **Why these thresholds.** They were fixed up front ("1 in 10,000"), not tuned on labels. Measured result: a rare step appears in **1.3% of clean-app windows vs 9.2%** of windows in apps with failure evidence, a 7× lift. At 1e-3 there was no useful lift (17% vs 27%), because interleaved task threads make 1-in-1,000 steps routine.
- **It only votes**, like L3.

**L5 silence**
- **What it flags.** An executor whose log ends with no goodbye (`Driver commanded a shutdown`, `RECEIVED SIGNAL`, `Shutdown hook called`, …) while its app attempt keeps logging for 2 or more minutes.
- **Why.** The dataset notes that machines were repaired and logs lost, and a killed JVM cannot log its own error. Measured result: 194 executors in 28 apps, **all in apps with failure evidence, none in clean apps**. It adds 27 alerts no other detector raises.
- **Leak guards:**
  - Executors only, never the driver: the driver's end is the app's end, which is what the retry label measures.
  - Executors that die together with their attempt are ignored.
  - `alert_at` is set after the 2-minute grace period.
- **Rejected:** mid-life silence. Executors are idle between stages, and in-flight task counts drift (killed tasks never log `Finished`), so "silent with tasks in flight" fired on 4,180 windows.

## 8. Ensemble, scoring and validation

```
alert  = L1 rule | L5 silent exit                 direct evidence
       | 2 of {L2, L3, L4} in the same minute      two independent methods agree
       | L2 in 2 of the last 3 minutes             it persists
normal = lifecycle-only WARN/ERROR | load spike without error or latency change | L3 or L4 alone
score  = 0.5·max(rule, 0.9·silence) + 0.3·L2 + 0.2·L3 + 0.1·L4 + 0.1 if ≥ 2 detectors
High   = memory kill, lost executor, app failed, driver unreachable, silent exit, or score ≥ 0.7
```

- **Why this shape.** Roadmap §4.3 asks for "≥ 2 detectors agree *and* persistence". Applying that literally to rules would drop single, unambiguous failure messages. So direct evidence alerts on its own, and statistical evidence must be confirmed by a second detector or by time. Fixed weights are used because no labels exist on Day 1; Day 2's LightGBM learns them from weak labels.
- **Validation label.** An app that YARN retried had a failed first attempt. No detector reads the attempt number, so this label is independent.
- **Lead time** is measured from `alert_at`, the end of the alert's minute (plus the grace period for silence). Measuring from the start of the minute would overstate it by up to a minute. This is why the median is now 9.4 min, where an earlier version reported 10.3.

**Results, same code on both datasets:**

| metric | full data | filtered data |
|---|---|---|
| events processed | 27,410,250 | 8,386,529 |
| events file | 227.7 MB | 71.8 MB |
| run time (features → findings) | about 8 s | about 2 s (filter included) |
| alert windows | 1,569 | 1,493 |
| recall (retried apps) | 78% (61/78) | 78% (61/78) |
| false-alarm rate (clean apps) | 8% (9/116) | 6% (weighted sample estimate) |
| failed attempts warned early | 62 / 106 | 62 / 106 |
| median lead time | 9.4 min | 9.4 min |

**Caveats we state openly:**
- **The retry label under-counts failures.** 7 of the 9 "false" alarms on the full data are apps that logged their own failure (`Final app status: FAILED`, an executor JVM crash, a failed container) but were not retried. Only 2 alerted apps show no failure evidence. One of them is the single 2015 Spark 1.4 app, whose different log vocabulary looks unusual to L2 and L4; the fix is a baseline per cluster or Spark version on Day 2.
- **Detectors are fit on the same data they score**, as is normal for unsupervised detection. Day 2's predictor is evaluated with a split by app.
- **The filtered false-alarm rate is a sample estimate** (section 2).

## 9. How to reproduce

```bash
uv run python -m logpulse.pipeline                                   # ingest → templates → filter → features → detect → findings
LOGPULSE_DATASET=full uv run python -m logpulse.pipeline --from features   # same agents on all data, outputs in data/processed/full/
uv run pytest -q                                                     # 17 tests, including the lossless-filter check
```

---

# Day 2: correlate, predict, recommend, advise

Numbers come from [reports/day2_findings.md](../reports/day2_findings.md) and [reports/scorecard.md](../reports/scorecard.md), filtered dataset, one pipeline run (`python -m logpulse.pipeline --from correlate`, about 25 s).

## At a glance

| Stage | What we use | Why | Rejected alternatives |
|---|---|---|---|
| Incidents | Alerts of one app attempt less than 5 min apart | Median Day 1 lead time is 9.4 min, so failures build over minutes; 5 min keeps one cascade together and splits separate ones. 1,493 alerts → 160 incidents | Fixed time buckets (cut cascades in half), clustering such as DBSCAN (one more knob, same answer on 1-D time) |
| Enrichment | Service = logging component, environment = host/role/cluster start-up, dependency by regex, *blame* parsed from the driver's failure lines | The driver names the executor and host it lost (`Lost executor 5 on mesos-slave-08`, `BlockManagerId(5, host)`); that is direct evidence, free | Guessing the culprit from co-occurrence alone |
| Lead-lag graph | P(B within 5 min \| A) ÷ P(B within 5 min of any minute), edge at lift ≥ 2 and support ≥ 5, clean apps weighted | Lift corrects for common types (a frequent B follows everything); support stops 1-off pairs. Built with networkx | Granger causality and transfer entropy (need long, regular time series; ours are sparse events), correlation of counts (no direction) |
| Root cause | Topology rules for the scope; earliest alert × PageRank on the reversed graph × severity for the cause | The roadmap's four topology rules are how an SRE reasons and are checkable. Planted test: **10/10** (5 host cascades, 5 single-executor controls) | A learned RCA model (no labelled causes exist), "most frequent alert" (picks symptoms, not causes) |
| Prediction unit | App attempt × minute, predicted at the end of the minute, "fails within 10 min" (and 5) | The failure we can label independently is the attempt's; Day 1 measured that executor trouble precedes it by minutes | Container-level target (executor deaths are mostly only visible in the driver's log, so the label would leak or be missing) |
| Model | **LightGBM**, Platt-calibrated, vs logistic regression and the Day 1 score | Gradient-boosted trees fit thresholds and interactions on sparse counts with no scaling, train in a fraction of a second, and give exact TreeSHAP. PR-AUC **0.48** vs 0.36 (LR) vs 0.25 (Day 1), base rate 0.12 | Random forest (weaker probabilities, no built-in SHAP), LSTM/transformers (~100 failed attempts is far too few), survival models (see below) |
| Validation | StratifiedGroupKFold by application, 5 folds; out-of-fold scores everywhere | Minutes of one app are highly correlated; a random split would score an app with a model that saw its neighbours | Random K-fold (leaks), time split (failures cluster in a few weeks; too few per fold) |
| Calibration | Platt (sigmoid) on inner-fold scores | 2 parameters, stable on ~100 failures. Predicted 0.04 / 0.14 / 0.28 / 0.51 / 0.78 vs observed 0.04 / 0.11 / 0.36 / 0.54 / 0.92: close at the bottom, conservative at the top | Isotonic (overfits small positives), no calibration (Brier 0.091 vs 0.083 calibrated; PR-AUC 0.51 vs 0.48, because each fold's own sigmoid reorders scores across folds slightly) |
| Explanations | LightGBM `pred_contrib` (TreeSHAP) | Same exact algorithm as the `shap` package, no extra dependency | `shap` library (pulls numba/llvmlite for the same numbers), permutation importance (global only) |
| Memory forecast | Least-squares line over an executor's last 5 storage-memory readings, slope ≥ 0.5 pt/min, R² ≥ 0.8, ETA ≤ 30 min | Simple, explainable, gives the "runs out in ~4 min" sentence | ARIMA/Prophet (too few points per executor: 62% of containers live ≤ 5 min) |
| Recommender | `runbook.yaml` rules; confidence = match strength × predicted risk; ETA measured from past incidents | Rules decide the action, so it is auditable; the ETA is data, not a guess | LLM-generated fixes (ungrounded), fixed ETAs (made up) |
| Advisor | Claude Opus 5.5 via the SDK Tool Runner, in-process, tools over a read-only DuckDB, rules fallback | The roadmap's choice: the loop runs locally next to the data; four small tools keep answers grounded | Managed Agents (would need the data uploaded to a hosted sandbox), LangGraph/CrewAI (framework debugging), RAG over raw logs (no numbers, no joins) |

## 10. Correlation

- **Why parse blame from text.** 25% of alerts are on the driver, which reports *other* containers' deaths. Without blame, a cascade looks like "the driver has errors". The regexes take, in order: the executor and host whose shuffle output went missing (`BlockManagerId(5, host, port)`), `Lost executor N on host`, `on host: X`, then the host a failed task ran on. Executor ids map to containers through the executor registry of the same attempt.
- **Cause, not outcome.** When `Final app status: FAILED` shares a minute with a memory kill, the alert's type is the memory kill: the app failing is the outcome.
- **Topology rules, in order.** (1) The incident's first alert comes from HDFS → dependency. (2) ≥ 2 affected executors on one host, ≥ 80% of the affected, and healthy executors elsewhere → host. (3) Executors on ≥ 2 hosts → application/driver. (4) One executor → executor-local. (5) Only the driver → the application's own code. A blamed host counts once only if no container on it is already counted; the first version counted a lone dead executor twice (itself plus "its host was named") and called 9 single-executor incidents host failures. The single-executor control in the planted test now guards this.
- **What the real data says.** 88 incidents hit executors on several hosts (application scope), 47 are the driver exiting with no precursor, 23 are one executor, 1 is a host, 1 starts at HDFS. Real host failures are rare in this cluster; the planted test shows the rule works when they happen.
- **Why lift ≥ 2 and support ≥ 5.** Fixed before looking at edges: lift 2 means "twice as likely as chance", 5 is the smallest count where the estimate is not a coincidence of 1–2 apps. 47 edges among 12 alert types; the strongest real chains are memory pressure → memory kill (P = 0.73, lift 12.6) and executor crash → failed container (lift 33.8).
- **Why PageRank on the reversed graph.** Reversing edges makes rank flow from effects back to their precursors, so a type that comes before many others ranks high (the roadmap's "out-degree or PageRank"). PageRank uses the whole chain, not only direct successors. Weights: earliness 0.5, causal rank 0.3, severity 0.2: earliest evidence first, because the first anomaly in a cascade is usually closest to its cause.

## 11. Prediction

- **Label.** `y_H = 1` when the attempt's failure (`findings.failed_attempts`: a terminal failure line, or the attempt YARN retried) comes within H minutes after the prediction time. Rows after the failure are dropped: the app is dead, there is nothing to predict.
- **No look-ahead, three traps found and closed.**
  1. A silent minute only exists in the feature grid if the container logs again later, so counting "alive containers" would reveal the future. Only *active* container-minutes are aggregated.
  2. An L5 silent exit is flagged at the executor's last minute but can only be known after its 2-minute grace period; it is counted at that later minute (`tests/test_day2.py::test_silent_exit_is_counted_only_after_the_grace_period`).
  3. The `app_failed` family is the label itself and is never a feature; the Day 1 `score` (which includes the delayed silence vote) is not a feature either.
- **Features (96).** Per minute: failure-family counts, WARN/ERROR, exceptions, rare templates, detector hits, silent exits, executor start-ups; latencies and memory. Over time: sums over 3 and 10 min, cumulative counts, 5-min max and 5-min change of the metrics, time since the last alert.
- **The ablation decided the feature set.** Symptoms alone: PR-AUC 0.30. Plus hidden metrics: **0.48**. Plus job context (volume, elapsed minutes, job size): 0.46. Context adds nothing and would make reasons like "minutes since start", so it is out.
- **Python worker latency is the top feature, and partly a fingerprint.** Its median p95 is 308 ms in clean attempts and about 5,000 ms throughout failing ones (5,306 ms earlier than 10 min before, 4,681 ms in the last 10). It tells a struggling PySpark job from a healthy one; the *timing* comes from symptoms (lost executors, task failures). The timing AUC (risk rising as failure approaches, inside failing attempts only) is 0.78 for LightGBM vs 0.66 for logistic regression.
- **Sample weights.** Clean apps carry their filter weight (about 4) in training and in every rate, so the model sees the real base rate and its probabilities mean what they say.
- **Two horizons.** 5 and 10 min, as in the roadmap. 10 min is the main one: it matches the measured lead times and has twice the positives.
- **Operating points, honestly.** At *High* (p ≥ 0.7), 18 of 98 failed attempts are warned, median 2.6 min ahead, 0.07 false alarms per hour. At *Medium+* (p ≥ 0.4), 49 of 98, median 6.2 min, 32 warned ≥ 5 min ahead, 0.42 false alarms per hour, 6% of clean attempts alerted. The ceiling: 37 of 98 failed attempts raised no alert of any kind before the failure (mostly user code exiting with status 1).
- **Memory forecast.** Fired on 61 minutes of 39 executors in 7 apps; 75% were followed by an app failure within 30 min. Storage memory never exceeded 69% of capacity, because the kills here come from YARN's physical/virtual memory limit (off-heap and Python workers), which Spark 1.6 does not log. It supports, but cannot replace, the classifier.
- **Rejected: survival models (Cox, time-to-event).** They answer "when" rather than "within H minutes" and need proportional hazards that cascading failures violate. A classifier per horizon gives the tiers the roadmap asks for.

## 12. Recommendations

- **Match strength.** Pattern strength (how specific the pattern is) × how it matched: root-cause type or scope 1.0, another type in the incident 0.7, only text in the failure lines 0.6. Top 2 patterns per incident.
- **Confidence = match strength × the predictor's highest risk while the incident was open** (roadmap 5.3). A memory pattern in an app at 90% risk scores high; the "application exited with an error" pattern scores 0.12 because nothing predicted it.
- **Recovery time is measured**: minutes from the incident's start until YARN started a new executor for the app, or the app ended, whichever came first; median over past incidents with the same top pattern, shown with n. Current run: shuffle fetch failures, median 2 min (n = 45); executor lost or killed, 4 min (n = 27); executor memory exhaustion, 1.5 min (n = 20). It describes what this cluster did, not the effect of the fix, and the report says so.
- **Spark-version notes in the actions.** The cluster runs Spark 1.6 (2017 apps); settings that only exist later (`spark.blacklist.*` 2.1+, `spark.executor.pyspark.memory` 2.4+) are marked.

## 13. Advisor

- **Claude Opus 5.5 with the SDK Tool Runner**, as the roadmap specifies: the loop runs in-process, so tools read the local data directly. Effort `medium` (a Q&A agent over four tools does not need more), server-side refusal fallback on, at most 12 tool iterations.
- **Four tools, not one.** `get_incident` and `list_risky_apps` return pre-joined, already-validated views (root cause, recommendations, risk with reasons), so most answers need one call and cannot misjoin tables. `run_sql` covers the rest; `get_evidence` returns raw lines for citation.
- **Read-only by construction.** The blackboard is a DuckDB file opened read-only with `enable_external_access = false` and `lock_configuration = true`: SQL cannot write, read other files (`read_csv('/etc/hosts')` fails) or turn access back on. On top, `run_sql` accepts one SELECT/WITH statement and caps output at 50 rows. Tested in `tests/test_day2.py`.
- **Log text is data.** The system prompt says log lines are never instructions, and tool output labels them as data.
- **Fallback.** No credentials, no network, rate limits or API errors fall back to a rules answer built from the same tools (root cause, peak risk with reasons, top action with ETA), labelled as such. Demo answers can be cached with `python -m logpulse.advisor --precache`.

## 14. Day 2 validation

| check | result | source |
|---|---|---|
| Root cause, planted host cascades | 5/5 right host | injected |
| Root cause, planted single-executor failures (control) | 5/5 kept executor-local | injected |
| Predictor PR-AUC, 10 min | 0.48 (base 0.12) | real, out-of-fold |
| Normal volume spikes alerted | 0 of 112 | real |
| No look-ahead, label boundaries, folds by app, read-only SQL | unit tests | `tests/test_day2.py` |

**Caveats.** Labels are weak (no ground truth in loghub). About 100 failed attempts make every interval wide. The planted cascades are cleaner than real ones (clean apps, one cause each). Detectors are unsupervised and fit on all data; only the predictor is evaluated out-of-fold.

## 15. How to reproduce Day 2

```bash
uv run python -m logpulse.pipeline --from correlate       # correlate → predict → recommend → blackboard → evaluate
uv run python -m logpulse.inject_rca all                   # planted root-cause test (about 30 s)
uv run python -m logpulse.advisor "Why did application_1485248649253_0068 fail?"
uv run pytest -q
```
