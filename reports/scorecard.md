# LogPulse scorecard
_Generated 2026-12-08 11:27 by `python -m logpulse.evaluate` on the filtered dataset._

| metric | value | source |
|---|---|---|
| Parser grouping accuracy (loghub Spark_2k ground truth) | 1.000 | real, labelled |
| Detection recall, app level (YARN-retried apps) | 78% (61/78) | real, independent label |
| Detection precision / F1, app level | 90% / 0.84 | real (filtered sample, weighted) |
| False-alarm rate, clean apps (full data) | 8% | real |
| Failed attempts warned before failure / median lead | 62/106, 9.4 min | real |
| Predictor PR-AUC, fail within 10 min (LightGBM / logistic / Day 1 score / base rate) | 0.46 / 0.36 / 0.25 / 0.12 | real, out-of-fold by app |
| Predictor recall at 80% precision (window level) | 10% | real, out-of-fold |
| Medium+ risk tier: failed attempts warned / median lead / ≥ 5 min ahead | 49/98, 6.3 min, 33 | real, out-of-fold |
| Medium+ risk tier: false alarms per hour / clean attempts alerted | 0.49 / 6% | real, weighted |
| High risk tier: warned / median lead / false alarms per hour | 16/98, 2.6 min, 0.07 | real, out-of-fold |
| Planted faults caught (Day 1 harness, full / filtered data) | 23/30 / 11/30 | injected |
| Root-cause top-1 accuracy (planted host cascades + single-executor controls) | 10/10 (100%) | injected |
| Normal volume spikes (busiest 1% of minutes, no WARN/ERROR) that raised an alert | 0 of 112 alerted | real |
| Lifecycle WARN/ERROR minutes suppressed (normal executor exit) | 1486 windows | real |

**real** = measured on the loghub Spark logs; **injected** = faults planted in clean apps where the right answer is known. Predictor numbers are out-of-fold: every app is scored by a model trained without it. Clean apps carry their filter sample weight.
