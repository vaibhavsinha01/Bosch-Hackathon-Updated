# LogPulse: Day 1 findings (Spark, loghub)
_Generated 2026-12-07 17:39 by `python -m logpulse.pipeline` on the **full** dataset. Why each model was chosen: [MODEL_CHOICES.md](../docs/MODEL_CHOICES.md)._

## 1. How we explored the logs
- **33,236,604 raw lines** in 194 applications, 3,852 YARN containers, 31 hosts, 2015-09-01 to 2017-07-27.
- Parsed into **27,410,250 events** (11,183 ERROR, 9,595 WARN, 8,205 with a stack trace). About 5.6M non-log lines were application stdout and were dropped; JVM crash lines and YARN exit-code diagnostics are kept attached to their event.
- Masking variable tokens and running Drain3 on the unique masked strings gives **470 templates** (85 WARN/ERROR). Parser grouping accuracy on the loghub Spark_2k ground truth: **1.000**.
- Windowed into 1-minute container windows: **71,827 container-minutes** in this run, with metrics recovered from the log text (task latency from TID pairs, storage memory, broadcast / shuffle-fetch / Python-worker latency).

## 2. Filtering the data (smaller set for the rest of the pipeline)
- **27,410,250 → 8,386,529 events** (69% fewer), 227.7 MB → 71.8 MB, 194 → 112 apps, 3,852 → 2,230 containers. From the 33,236,604 raw lines that is a 75% cut.
- **Rows:** 7 INFO templates that repeat once per task or cached block and carry no metric or failure meaning are dropped; their per-minute counts are kept, so features stay exact. A WARN/ERROR row or a row with a stack trace is never dropped (all WARN/ERROR rows of kept apps kept: **True**).
- **Apps:** every app with failure evidence is kept; clean apps are a seeded 25% sample per size band. Each kept clean app stands for `weight` apps when false alarms are counted.
- **Check:** features built from the filtered table are identical (all columns, all windows) to features built from the full table for the same apps (`tests/test_filter.py`).

| stratum | apps | kept | events_before | events_of_kept_apps | weight |
|---|---|---|---|---|---|
| clean a: <10k events | 37 | 9 | 32653 | 4156 | 4.11 |
| clean b: 10k-100k | 43 | 11 | 1975150 | 434407 | 3.91 |
| clean c: 100k-1M | 26 | 6 | 9095748 | 1428553 | 4.33 |
| clean d: 1M+ | 3 | 1 | 6857949 | 1451691 | 3.0 |
| failure evidence | 85 | 85 | 9448750 | 9448750 | 1.0 |

| signal | rows_dropped |
|---|---|
| task_assigned | 3671183 |
| block_local | 3393878 |
| committer_version | 744975 |
| output_saved | 744891 |
| task_committed | 744891 |
| partition_compute | 725780 |
| rdd_removed | 632968 |

## 3. Key patterns
- **Most WARN/ERROR lines are normal.** 68% of windows that contain WARN/ERROR only hold lifecycle messages (`Driver ... disassociated! Shutting down`, `driver disconnected`, `RECEIVED SIGNAL 15`). Spark 1.x executors log these on every normal exit. We treat them as lifecycle, not alerts.
- **Chronic clock skew:** in 144 of 194 apps the driver failed to start an executor (`Exception in thread "ContainerLauncher"`, `This token is expired`, `System times on machines may be out of sync`). Those apps fail *less* often (37%) than the rest (56%), so it predicts nothing: it is a cluster-health finding (sync NTP), counted but never alerted on by itself. Real executor JVM crashes (`Exception in thread "main"`) are rare: 20 apps.
- **Spark 1.6 logging quirk:** in `Block ... stored ... (estimated size X, free Y)` the *free* field is really cumulative *used* storage memory (the 2015 Spark 1.4 cluster logs true free memory). We detect the meaning per container.
- **Storage memory never fills** (peak about 70% of capacity), yet containers are killed for exceeding memory. The memory pressure is container-level (JVM overhead and Python workers), so the fix is `spark.yarn.executor.memoryOverhead`, not more storage memory.

Top real WARN/ERROR templates (lifecycle removed):

| template_id | severity | events | apps | template |
|---|---|---|---|---|
| T0197 | WARN | 2769 | 22 | Lost task <NUM> in stage <NUM> (TID <NUM>, <HOST>): ExecutorLostFailure (executor <NUM> exited caused by one o |
| T0078 | ERROR | 2616 | 26 | Exception while beginning fetch of <NUM> outstanding blocks (after <NUM> retries) |
| T0084 | ERROR | 982 | 1 | Failed to connect to driver at <IP>, retrying ... |
| T0088 | ERROR | 882 | 9 | Failed to get block(s) from <HOST>:<NUM> |
| T0035 | WARN | 552 | 17 | Container killed by YARN for exceeding memory limits. <SIZE> of <SIZE> virtual memory used. Consider boosting  |
| T0076 | ERROR | 501 | 28 | Exception in task <NUM> in stage <NUM> (TID <NUM>) |
| T0077 | ERROR | 422 | 23 | Exception while beginning fetch of <NUM> outstanding blocks |
| T0093 | ERROR | 396 | 23 | Failed while starting block fetches |
| T0189 | ERROR | 382 | 22 | Lost executor <NUM> on <HOST>: Container killed by YARN for exceeding memory limits. <SIZE> of <SIZE> <*> memo |
| T0361 | ERROR | 347 | 28 | Still have <NUM> requests outstanding when connection from <HOST>/<IP> is closed |
| T0327 | WARN | 344 | 40 | Stage <NUM> contains a task of very large size (<SIZE>). The maximum recommended task size is <SIZE>. |
| T0071 | ERROR | 311 | 18 | Error while invoking RpcHandler#receive() for one-way message. |

## 4. Anomalies detected (five layered detectors)
- **1,569 alert windows** in 830 containers and 70 apps: High 752, Medium 649, Low 168.
- Suppressed as normal: 4,236 windows (lifecycle WARN/ERROR, load spikes without error or latency change, single-detector hits).
- Alert = an L1 rule or an L5 silent exit, or 2 of {L2, L3, L4} in the same minute, or L2 in 2 of the last 3 minutes.

| detector | flags | windows_hit | hit_rate | in_alerts | raises_alone | apps |
|---|---|---|---|---|---|---|
| L1 rules | known failure templates and JVM crash traces | 1389 | 7.5% | 1389 | 566 | 67 |
| L2 stats | robust z > 4 on errors, exceptions, rare templates or latency | 370 | 2.0% | 343 | 60 | 35 |
| L3 iforest | unusual combination of the window's metrics (1% budget) | 185 | 1.0% | 180 | 0 | 29 |
| L4 sequence | a 1-in-10,000 template transition | 1965 | 10.6% | 592 | 3 | 49 |
| L5 silence | executor log ends without a goodbye while its app runs on | 194 | 1.1% | 194 | 27 | 28 |

Alerts by the detectors that fired:

| detectors | alert_windows |
|---|---|
| L1 rules | 566 |
| L1 rules + L4 sequence | 351 |
| L1 rules + L5 silence | 149 |
| L1 rules + L2 stats | 76 |
| L1 rules + L3 iforest + L4 sequence | 65 |
| L1 rules + L2 stats + L3 iforest + L4 sequence | 65 |
| L2 stats | 60 |
| L1 rules + L2 stats + L4 sequence | 53 |

By failure family:

| rule_family | alert_windows | apps |
|---|---|---|
| fetch_fail | 478 | 31 |
| conn_err | 306 | 28 |
| (no rule: L2-L5 only) | 180 | 20 |
| executor_crash | 164 | 20 |
| mem_kill | 140 | 23 |
| app_failed | 103 | 58 |
| task_fail | 91 | 28 |
| exec_lost | 74 | 11 |
| container_exit | 16 | 8 |
| stage_fail | 15 | 7 |
| driver_unreachable | 2 | 1 |

Hosts with the most High alerts:

| host | high_alerts | apps |
|---|---|---|
|  | 162 | 20 |
| mesos-slave-20 | 52 | 16 |
| mesos-slave-27 | 50 | 14 |
| mesos-master-2 | 42 | 9 |
| mesos-slave-13 | 42 | 9 |
| mesos-slave-18 | 41 | 11 |
| mesos-slave-26 | 33 | 10 |
| mesos-master-1 | 32 | 8 |

Components in alert evidence:

| component | alerts |
|---|---|
| server.TransportChannelHandler | 342 |
| netty.NettyRpcEndpointRef | 188 |
| YarnAllocator | 164 |
| shuffle.RetryingBlockFetcher | 146 |
| spark.SecurityManager | 138 |
| executor.Executor | 71 |
| TaskSetManager | 54 |
| spark.MapOutputTracker | 46 |

Highest-scoring alert per app (top 10):

| app_id | window | host | severity | score | detectors | rule_family | top_metrics | evidence |
|---|---|---|---|---|---|---|---|---|
| application_1485248649253_0031 | 2017-03-21 00:18 |  | High | 0.65 | L1 rules | app_failed |  | 00:18:01 ERROR ApplicationMaster: SparkContext did not initialize after waiting for 100000 ms. Please check ea |
| application_1485248649253_0070 | 2017-04-13 22:42 |  | High | 0.9 | L1 rules+L2 stats+L5 silence | executor_crash | err_rate z=7.0, n_rare z=3.0 | 22:42:15 WARN server.TransportChannelHandler: Exception in connection from /10.10.34.23:35836 |
| application_1485248649253_0073 | 2017-04-25 20:27 | mesos-slave-26 | High | 0.84 | L1 rules+L4 sequence | exec_lost | err_rate z=2.9 | 20:27:56 WARN TransportResponseHandler: Ignoring response for RPC 8993307992902035380 from mesos-slave-28/10.1 |
| application_1485248649253_0023 | 2017-03-14 22:36 | mesos-slave-14 | High | 0.54 | L1 rules | app_failed |  | 22:36:35 ERROR ApplicationMaster: User application exited with status 1 |
| application_1440487435730_0039 | 2015-09-01 18:16 | mesos-slave-30 | Medium | 0.55 | L2 stats+L4 sequence | - | n_rare z=16.2 | 18:16:43 INFO storage.MemoryStore: ensureFreeSpace(1097) called with curMem=0, maxMem=556038881 |
| application_1485248649253_0030 | 2017-03-16 20:26 | mesos-slave-28 | High | 0.73 | L1 rules+L4 sequence | app_failed |  | 20:26:27 ERROR ApplicationMaster: User application exited with status 1 |
| application_1485248649253_0064 | 2017-04-13 20:49 | mesos-slave-23 | High | 0.56 | L1 rules | app_failed |  | 20:49:17 ERROR ApplicationMaster: User application exited with status 1 |
| application_1485248649253_0051 | 2017-03-29 10:08 |  | High | 1.0 | L1 rules+L2 stats+L3 iforest | driver_unreachable | err_rate z=7.6, n_bad z=4.0, n_rare z=3.5 | 10:08:39 ERROR ApplicationMaster: Failed to connect to driver at 10.10.34.11:49939, retrying ... |
| application_1485248649253_0035 | 2017-03-21 10:11 | mesos-slave-07 | High | 0.88 | L1 rules+L4 sequence | mem_kill | n_bad z=2.6 | 10:11:28 WARN YarnAllocator: Container killed by YARN for exceeding memory limits. 62.8 GB of 46.2 GB virtual  |
| application_1474351042505_2578 | 2016-11-18 23:50 | mesos-slave-31 | High | 0.88 | L1 rules+L2 stats+L3 iforest+L4 sequence | fetch_fail | n_exceptions z=5.7, n_bad z=5.1, err_rate z=2.7 | 23:50:05 ERROR shuffle.RetryingBlockFetcher: Exception while beginning fetch of 1 outstanding blocks  |

## 5. Early signals that indicate risk
**106 failed attempts** (102 log `Final app status: FAILED` or a nonzero exit; the rest are attempt 1 of an app YARN retried). The failure time is the first terminal event. Only alerts in an earlier minute count, the terminal event itself never counts, and lead time runs from the moment the alert could be raised (end of its minute).

- Warned before the failure in **62 of 106** attempts.
- Median lead time **9.4 min** (p75 20.5 min); **44** warned 5+ min ahead. First High alert: median 6.1 min ahead.
- Most first warnings are executor-level trouble (lost executors, shuffle-fetch failures, memory kills, executors going silent) that comes before the whole application dies. That is the signal to predict from on Day 2.

Which signal fired first:

| first_signal | failed_attempts | median_lead_min |
|---|---|---|
| fetch_fail | 20 | 9.4 |
| mem_kill | 9 | 3.7 |
| conn_err | 7 | 14.4 |
| task_fail | 7 | 5.3 |
| exec_lost | 6 | 23.9 |
| executor_crash | 4 | 9.0 |
| silent exit (L5) | 2 | 32.1 |
| n_rare | 2 | 26.6 |
| mem_used_pct | 1 | 45.3 |
| err_rate | 1 | 80.0 |
| task_s_p95 | 1 | 0.1 |
| fetch_ms_p95 | 1 | 9.4 |
| driver_unreachable | 1 | 1.3 |

## 6. Validation (app level, label not used for detection)
- Retried (failed) apps with an alert: **61 / 78** (recall 78%).
- Clean apps with an alert: **9 / 116**. False-alarm rate **8%**, precision **87%**.
- Of those alerted "clean" apps, **7** logged their own failure (`Final app status: FAILED`, an executor JVM crash or a failed container) but YARN did not retry them, so the retry label misses them; **2** show no failure evidence at all. The retry label is used because it is independent of every detector; it under-counts failures.

## Into Day 2
- Link driver-side kill messages (`Lost executor N on host`) to the executor's container for per-executor labels.
- Correlate alerts across containers and hosts into incidents; rank the root cause.
- Train the failure predictor on the pre-failure windows (split by app); report lead time against this Day 1 baseline.
