# Planted root-cause test
_Generated 2026-12-08 12:27 by `python -m logpulse.inject_rca all` (seed 21, 5 per scenario)._

Known causes were written into the **raw logs** of clean apps; the unchanged pipeline (parse → templates → filter → features → detectors → correlation) ran on the sandbox, on the filtered data. A plant is correct when the first incident overlapping it names the expected scope **and** target.

- **Root-cause top-1 accuracy: 11/11 (100%)**

| scenario | planted | incident found | scope right | scope and target right |
|---|---|---|---|---|
| host_cascade | 5 | 5 | 5 | 5 |
| single_executor | 5 | 5 | 5 | 5 |
| resource_exhaustion | 1 | 1 | 1 | 1 |

## Every plant

| scenario | app | victims | expected | got | root type | why |
|---|---|---|---|---|---|---|
| host_cascade | 1485248649253_0141 | 2 | host: mesos-master-1 | host: mesos-master-1 | task_fail | 2 affected executors are on mesos-master-1 while 12 executors on other hosts kept running |
| host_cascade | 1485248649253_0149 | 4 | host: mesos-master-2 | host: mesos-master-2 | exec_lost | 4 affected executors are on mesos-master-2 while 54 executors on other hosts kept running |
| host_cascade | 1485248649253_0121 | 2 | host: mesos-slave-26 | host: mesos-slave-26 | task_fail | 2 affected executors are on mesos-slave-26 while 14 executors on other hosts kept running |
| host_cascade | 1485248649253_0144 | 4 | host: mesos-slave-26 | host: mesos-slave-26 | task_fail | 4 affected executors are on mesos-slave-26 while 57 executors on other hosts kept running |
| host_cascade | 1448006111297_0138 | 2 | host: mesos-slave-11 | host: mesos-slave-11 | exec_lost | 2 affected executors are on mesos-slave-11 while 54 executors on other hosts kept running |
| single_executor | 1485248649253_0127 | 1 | executor: container_1485248649253_0127_01_000017 | executor: container_1485248649253_0127_01_000017 | exec_lost | one executor affected (container_1485248649253_0127_01_000017 on mesos-slave-14); the rest of the app was unaffected |
| single_executor | 1485248649253_0146 | 1 | executor: container_1485248649253_0146_01_000010 | executor: container_1485248649253_0146_01_000010 | exec_lost | one executor affected (container_1485248649253_0146_01_000010 on mesos-slave-27); the rest of the app was unaffected |
| single_executor | 1485248649253_0148 | 1 | executor: container_1485248649253_0148_01_000004 | executor: container_1485248649253_0148_01_000004 | exec_lost | one executor affected (container_1485248649253_0148_01_000004 on mesos-master-1); the rest of the app was unaffected |
| single_executor | 1485248649253_0117 | 1 | executor: container_1485248649253_0117_01_000012 | executor: container_1485248649253_0117_01_000012 | exec_lost | one executor affected (container_1485248649253_0117_01_000012 on mesos-slave-19); the rest of the app was unaffected |
| single_executor | 1485248649253_0131 | 1 | executor: container_1485248649253_0131_01_000005 | executor: container_1485248649253_0131_01_000005 | exec_lost | one executor affected (container_1485248649253_0131_01_000005 on mesos-slave-25); the rest of the app was unaffected |
| resource_exhaustion | 1485248649253_0136 | 2 | host: mesos-master-2 | host: mesos-master-2 | fetch_fail | 2 affected executors are on mesos-master-2 while 12 executors on other hosts kept running |
