# Planted-fault test
_Generated 2026-12-07 17:46 by `python -m logpulse.inject all` (seed 11, 5 per type)._

Faults with known answers were written into the **raw logs** of clean apps (no failure evidence, no alert in the main run), one fault per app, in one executor container. The unchanged pipeline (parse, templates, filter, features, detectors) then ran on the whole corpus, once on the reduced (filtered) events and once on all events. A fault counts as caught when its own container has an alert between the fault's first minute and 3 minutes after its last line.

- **Caught on full data: 23/30 (77%)**
- **Caught on reduced data: 11/30 (37%)**
- Planted apps the filter's clean-app sampling dropped entirely: 17 of 30
- Caught on full but lost after reduction: **12 because the whole app was sampled away**, 0 because rows were removed from a kept app
- Clean apps *without* a planted fault that alerted anyway (noise): full 2, reduced 0

| fault | planted | caught (full) | caught (reduced) | dropped by filter | median delay after fault (min) | should be caught by |
|---|---|---|---|---|---|---|
| silent_death | 5 | 5 | 0 | 5 | 2.3 | L5 silence |
| latency_spike | 5 | 1 | 0 | 5 | -0.2 | L2 stats on broadcast/fetch/Python latency |
| novel_error_once | 5 | 2 | 1 | 2 | 0.6 | nothing rule-based; L2 on errors/exceptions/rare templates if anything |
| novel_error_burst | 5 | 5 | 2 | 3 | -2.3 | L2 on errors/exceptions/rare templates (persists 3 min) |
| known_task_oom | 5 | 5 | 5 | 0 | 0.4 | L1 rule task_fail |
| rare_info_flood | 5 | 5 | 3 | 2 | -2.0 | L2 on rare templates |

## Every planted fault

| fault | app | container | full | reduced | kept by filter | detectors (full) | what was planted |
|---|---|---|---|---|---|---|---|
| silent_death | 1485248649253_0136 | 000029 | yes | **no** | no | L5 silence | log cut at 11:01:54, 120436 lines removed, no goodbye |
| silent_death | 1485248649253_0121 | 000012 | yes | **no** | no | L5 silence | log cut at 13:30:07, 100 lines removed, no goodbye |
| silent_death | 1485248649253_0129 | 000004 | yes | **no** | no | L5 silence | log cut at 16:14:14, 79 lines removed, no goodbye |
| silent_death | 1485248649253_0128 | 000017 | yes | **no** | no | L4 sequence + L5 silence | log cut at 15:53:50, 31374 lines removed, no goodbye |
| silent_death | 1485248649253_0139 | 000017 | yes | **no** | no | L5 silence | log cut at 15:48:43, 220727 lines removed, no goodbye |
| latency_spike | 1485248649253_0127 | 000017 | **no** | **no** | no | - | 2707 broadcast/fetch/Python times x40, all INFO |
| latency_spike | 1485248649253_0148 | 000004 | **no** | **no** | no | - | 7737 broadcast/fetch/Python times x40, all INFO |
| latency_spike | 1485248649253_0117 | 000009 | **no** | **no** | no | - | 4148 broadcast/fetch/Python times x40, all INFO |
| latency_spike | 1485248649253_0138 | 000016 | **no** | **no** | no | - | 7985 broadcast/fetch/Python times x40, all INFO |
| latency_spike | 1448006111297_0138 | 000011 | yes | **no** | no | L2 stats + L4 sequence | 25 broadcast/fetch/Python times x40, all INFO |
| novel_error_once | 1485248649253_0125 | 000006 | **no** | **no** | yes | - | ERROR storage.DiskBlockManager: Failed to write block shuffle_27_753_0 to local disk: No s |
| novel_error_once | 1485248649253_0120 | 000013 | **no** | **no** | yes | - | ERROR executor.Executor: Checksum mismatch while reading cached partition rdd_43_943 from  |
| novel_error_once | 1485248649253_0032 | 000002 | yes | **no** | no | L2 stats + L4 sequence | ERROR python.PythonWorkerFactory: Python worker for partition 22 exited unexpectedly with  |
| novel_error_once | 1485248649253_0033 | 000007 | yes | yes | yes | L2 stats + L4 sequence | ERROR hdfs.DFSClient: Could not obtain block blk_2845 from any datanode after 3 retries |
| novel_error_once | 1485248649253_0108 | 000017 | **no** | **no** | no | - | ERROR util.SparkUncaughtExceptionHandler: Uncaught exception in task launch worker-37 |
| novel_error_burst | 1485248649253_0145 | 000016 | yes | yes | yes | L2 stats + L4 sequence | 8x ERROR storage.DiskBlockManager: Failed to write block shuffle_43_967_0 to local disk: N |
| novel_error_burst | 1485248649253_0054 | 000002 | yes | **no** | no | L2 stats + L4 sequence | 8x ERROR executor.Executor: Checksum mismatch while reading cached partition rdd_8_807 fro |
| novel_error_burst | 1485248649253_0137 | 000150 | yes | **no** | no | L2 stats + L4 sequence | 8x ERROR python.PythonWorkerFactory: Python worker for partition 31 exited unexpectedly wi |
| novel_error_burst | 1485248649253_0131 | 000011 | yes | **no** | no | L2 stats | 8x ERROR hdfs.DFSClient: Could not obtain block blk_35651 from any datanode after 3 retrie |
| novel_error_burst | 1485248649253_0140 | 000017 | yes | yes | yes | L2 stats + L4 sequence | 8x ERROR util.SparkUncaughtExceptionHandler: Uncaught exception in task launch worker-50 |
| known_task_oom | 1485248649253_0109 | 000004 | yes | yes | yes | L1 rules + L4 sequence | ERROR executor.Executor: Exception in task 23.0 in stage 1.0 (TID 3032) |
| known_task_oom | 1485248649253_0111 | 000002 | yes | yes | yes | L1 rules + L4 sequence | ERROR executor.Executor: Exception in task 12.0 in stage 5.0 (TID 4326) |
| known_task_oom | 1485248649253_0135 | 000010 | yes | yes | yes | L1 rules + L4 sequence | ERROR executor.Executor: Exception in task 6.0 in stage 4.0 (TID 2350) |
| known_task_oom | 1485248649253_0133 | 000016 | yes | yes | yes | L1 rules + L4 sequence | ERROR executor.Executor: Exception in task 8.0 in stage 6.0 (TID 2384) |
| known_task_oom | 1485248649253_0144 | 000051 | yes | yes | yes | L1 rules + L2 stats | ERROR executor.Executor: Exception in task 18.0 in stage 2.0 (TID 2834) |
| rare_info_flood | 1485248649253_0172 | 000003 | yes | yes | yes | L2 stats + L4 sequence | 600x INFO storage.BlockManager: Retrying replication of block rdd_{a}_{b} to peer {a} (att |
| rare_info_flood | 1485248649253_0141 | 000030 | yes | **no** | no | L2 stats + L4 sequence | 600x INFO memory.ExecutionMemoryPool: Task {a} waiting for {b} bytes of execution memory,  |
| rare_info_flood | 1485248649253_0149 | 000014 | yes | yes | yes | L2 stats + L4 sequence | 600x INFO shuffle.ExternalSorter: Thread {a} spilling sort data of {b} MB to disk ({a} tim |
| rare_info_flood | 1485248649253_0134 | 000016 | yes | yes | yes | L2 stats | 600x INFO executor.HeartbeatSender: Heartbeat to driver delayed by {a} ms, re-sending in { |
| rare_info_flood | 1485248649253_0146 | 000012 | yes | **no** | no | L2 stats | 600x INFO storage.DiskStore: Re-reading block shuffle_{a}_{b}_0 from disk after checksum r |
