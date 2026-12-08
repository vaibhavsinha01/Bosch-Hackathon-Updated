"""Prediction Agent: will this application attempt fail in the next H minutes?

Entity and unit: one row per application attempt per minute it is alive. The
prediction is made at the *end* of the minute (`t_pred`), from data logged up
to then. Day 1 measured that failures are executor-level first and kill the
app later, so the features aggregate every container of the attempt.

Label (weak supervision, defined once in findings.failed_attempts): the
attempt logged a terminal failure (`Final app status: FAILED`, user exit
code, max executor failures) or YARN retried it. y_H = 1 when that failure
comes within H minutes after t_pred. Rows after the failure are dropped.

No look-ahead:
  * only *active* container-minutes are aggregated (a row existing for a silent
    minute would reveal that the container logs again later);
  * an L5 silent exit is counted only once its grace period has passed;
  * `app_failed` lines (the label itself) are not a feature;
  * folds are split by application (StratifiedGroupKFold), and each app's
    risk comes from a model that never saw that app.

Models: LightGBM (main) against logistic regression and against the Day 1
ensemble used as a score. LightGBM probabilities are Platt-calibrated on
inner-fold predictions. Clean apps carry their filter sample weight in both
training and every reported rate, so numbers describe the full population.
Reasons: TreeSHAP contributions from LightGBM itself (`pred_contrib`).
Time-to-exhaustion: a line through each executor's storage-memory % over its
last 5 readings.

`python -m logpulse.predict` -> predictions.parquet, mem_forecast.parquet,
predictor_metrics.json, predictor_h10.txt (in the dataset's output folder)
"""
from __future__ import annotations

import json
import time
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from logpulse import config as C
from logpulse.ttl import ttl_expr
from logpulse.detect.silence import GRACE_MIN
from logpulse.findings import failed_attempts

KEYS = ["app_id", "container_id"]
ATT = ["app_id", "attempt"]
HORIZONS = (5, 10)
MAIN_H = 10
HIGH, MEDIUM = 0.7, 0.4  # risk tiers on calibrated probability (roadmap 5.2)
TARGET_PRECISION = 0.8
FOLDS, INNER_FOLDS, SEED = 5, 3, 7
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, n_jobs=1, verbose=-1)  # 1 thread: fastest on ~6k rows

SUMS = ["n_events", "n_error", "n_warn", "n_bad", "n_exceptions", "n_rare", "n_mem_kill", "n_exec_lost",
        "n_fetch_fail", "n_task_fail", "n_conn_err", "n_driver_unreachable", "n_stage_fail", "n_container_exit",
        "n_executor_crash", "n_launch_fail", "n_cache_miss", "n_startup", "n_shutdown", "n_driver_exit",
        "tasks_started", "tasks_finished", "n_rare_trans", "rule_hit", "stat_hit", "if_hit", "seq_hit", "alert_now"]
MAXES = ["task_s_p95", "task_s_max", "bcast_ms_p95", "fetch_ms_p95", "py_ms_p95", "mem_used_pct", "err_rate",
         "stat_z", "if_score", "rule_score", "inflight"]
ROLL = ["n_bad", "n_exceptions", "n_rare", "alert_now", "rule_hit", "stat_hit", "n_fetch_fail", "n_exec_lost",
        "n_mem_kill", "n_conn_err", "n_task_fail", "n_executor_crash", "n_container_exit", "silent_exits",
        "n_events", "n_active", "n_startup", "n_stage_fail"]
TREND = ["task_s_p95", "fetch_ms_p95", "mem_used_pct", "err_rate", "stat_z", "if_score"]

NICE = {  # feature -> words for the evidence drawer
    "alert_now": "alerts this minute", "rule_hit": "rule hits", "stat_hit": "statistical hits",
    "silent_exits": "executors gone silent", "n_active": "active containers", "elapsed_min": "minutes since start",
    "since_alert_min": "minutes since last alert", "executors_seen": "containers seen so far",
    "n_bad": "WARN/ERROR lines", "n_exceptions": "exceptions", "n_rare": "rare-template lines",
    "n_fetch_fail": "shuffle fetch failures", "n_exec_lost": "lost executors", "n_mem_kill": "memory kills",
    "n_conn_err": "connection errors", "n_task_fail": "task failures", "n_executor_crash": "executor JVM crashes",
    "n_container_exit": "failed containers", "n_stage_fail": "stage failures", "n_startup": "executor start-ups",
    "n_launch_fail": "container launch failures", "task_s_p95": "task p95 (s)", "fetch_ms_p95": "shuffle fetch p95 (ms)",
    "mem_used_pct": "storage memory used", "err_rate": "error rate", "stat_z": "max robust z",
    "if_score": "isolation-forest score", "rule_score": "rule severity", "n_events": "log volume",
    "py_ms_p95": "Python worker p95 (ms)", "bcast_ms_p95": "broadcast read p95 (ms)", "task_s_max": "slowest task (s)",
    "n_error": "ERROR lines", "n_warn": "WARN lines", "n_driver_unreachable": "driver unreachable",
    "n_rare_trans": "rare template transitions", "seq_hit": "sequence hits", "if_hit": "isolation-forest hits",
    "n_bad_lag1": "WARN/ERROR lines (1 min ago)", "alert_now_lag1": "alerts (1 min ago)",
}


def nice(feature: str) -> str:
    for suf, words in (("_r3", " (last 3 min)"), ("_r10", " (last 10 min)"), ("_cum", " (since start)"),
                       ("_max5", " (max, last 5 min)"), ("_d5", " (change over 5 min)"), ("_lag1", " (1 min ago)")):
        if feature.endswith(suf):
            base = feature[: -len(suf)]
            return NICE.get(base, base) + words
    return NICE.get(feature, feature)


# ------------------------------------------------------------------ features and labels

def attempt_minutes(scores: pl.DataFrame) -> pl.DataFrame:
    """Container-minutes -> attempt-minutes, using only what is known by the end of each minute."""
    s = scores.with_columns(
        (pl.col("is_anomaly") & (pl.col("alert_at") <= pl.col("window") + timedelta(minutes=1))).alias("alert_now"),
    )
    active = s.filter(pl.col("n_events") > 0)
    agg = active.group_by(*ATT, "window").agg(
        *[pl.col(c).cast(pl.Float64).sum().alias(c) for c in SUMS],
        *[pl.col(c).cast(pl.Float64).max().alias(c) for c in MAXES],
        pl.len().alias("n_active"),
        pl.col("is_driver").any().cast(pl.Float64).alias("driver_active"),
        pl.col("score").filter(pl.col("alert_now")).max().alias("day1_score"),
    )
    # an L5 silent exit is known GRACE_MIN minutes after the executor's last minute
    silent = (
        s.filter(pl.col("silence_hit"))
        .select(*ATT, (pl.col("window") + timedelta(minutes=GRACE_MIN)).alias("window"))
        .group_by(*ATT, "window").agg(pl.len().cast(pl.Float64).alias("silent_exits"))
    )
    first_seen = (
        active.group_by(*ATT, "container_id").agg(pl.col("window").min())
        .group_by(*ATT, "window").agg(pl.len().cast(pl.Float64).alias("new_containers"))
    )
    span = active.group_by(ATT).agg(pl.col("window").min().alias("w0"), pl.col("window").max().alias("w1"))
    grid = (span.with_columns(pl.datetime_ranges("w0", "w1", "1m").alias("window")).explode("window"))
    f = (
        grid.join(agg, on=[*ATT, "window"], how="left")
        .join(silent, on=[*ATT, "window"], how="left")
        .join(first_seen, on=[*ATT, "window"], how="left")
        .sort(*ATT, "window")
    )
    zero = [*SUMS, "n_active", "driver_active", "silent_exits", "new_containers", "day1_score"]
    f = f.with_columns(pl.col(zero).fill_null(0.0))
    f = f.with_columns(pl.col(MAXES).forward_fill().over(ATT))  # last known value
    roll = []
    for c in ROLL:
        roll += [pl.col(c).rolling_sum(3, min_samples=1).over(ATT).alias(f"{c}_r3"),
                 pl.col(c).rolling_sum(10, min_samples=1).over(ATT).alias(f"{c}_r10"),
                 pl.col(c).cum_sum().over(ATT).alias(f"{c}_cum")]
    for c in TREND:
        roll += [pl.col(c).rolling_max(5, min_samples=1).over(ATT).alias(f"{c}_max5"),
                 (pl.col(c) - pl.col(c).shift(5).over(ATT)).alias(f"{c}_d5")]
    last_alert = pl.when(pl.col("alert_now") > 0).then(pl.col("window")).forward_fill().over(ATT)
    f = f.with_columns(
        *roll,
        pl.col("n_bad").shift(1).over(ATT).fill_null(0).alias("n_bad_lag1"),
        pl.col("alert_now").shift(1).over(ATT).fill_null(0).alias("alert_now_lag1"),
        ((pl.col("window") - pl.col("w0")).dt.total_minutes()).cast(pl.Float64).alias("elapsed_min"),
        pl.col("new_containers").cum_sum().over(ATT).alias("executors_seen"),
        pl.col("day1_score").rolling_max(10, min_samples=1).over(ATT).alias("day1_r10"),
    ).with_columns(
        ((pl.col("window") - last_alert).dt.total_minutes().cast(pl.Float64).fill_null(999.0)).alias("since_alert_min"),
    )
    return f.drop("w0", "w1")


CONTEXT = {"n_events", "n_active", "elapsed_min", "executors_seen", "tasks_started", "tasks_finished", "inflight",
           "n_cache_miss", "driver_active", "n_shutdown", "n_driver_exit"}
METRIC = {"task_s_p95", "task_s_max", "bcast_ms_p95", "fetch_ms_p95", "py_ms_p95", "mem_used_pct", "err_rate",
          "stat_z", "if_score"}


def feature_group(feature: str) -> str:
    """symptoms: failures, WARN/ERROR, detector hits, silence (what an SRE calls trouble);
    metrics: latencies and memory pulled from the log text;
    context: volume, progress and size of the job (which kind of job, how far along)."""
    base = feature
    for suf in ("_r3", "_r10", "_cum", "_max5", "_d5", "_lag1"):
        if feature.endswith(suf):
            base = feature[: -len(suf)]
    return "context" if base in CONTEXT else "metrics" if base in METRIC else "symptoms"


# The ablation (predictor_metrics.json) showed context adds nothing (PR-AUC 0.46
# with it, 0.48 without), so the model uses symptoms and metrics only: every
# reason it gives is then a sign of trouble, not "this kind of job".
USE_GROUPS = ("symptoms", "metrics")


def feature_names(f: pl.DataFrame, groups=USE_GROUPS) -> list[str]:
    skip = {*ATT, "window", "t_pred", "fail_time", "weight", "new_containers", "day1_score", "day1_r10",
            *[f"y{h}" for h in HORIZONS]}
    return [c for c in f.columns if c not in skip and feature_group(c) in groups]


def label(f: pl.DataFrame, fails: pl.DataFrame) -> pl.DataFrame:
    """y_H = 1 when the attempt's failure comes within (t_pred, t_pred + H]."""
    f = (
        f.with_columns((pl.col("window") + timedelta(minutes=1)).alias("t_pred"))
        .join(fails.select(*ATT, "fail_time"), on=ATT, how="left")
        .filter(pl.col("fail_time").is_null() | (pl.col("fail_time") > pl.col("t_pred")))
    )
    lead = (pl.col("fail_time") - pl.col("t_pred")).dt.total_seconds() / 60
    return f.with_columns([(pl.col("fail_time").is_not_null() & (lead <= h)).cast(pl.Int8).alias(f"y{h}")
                           for h in HORIZONS])


# ------------------------------------------------------------------ models

def _lgb(X, y, w):
    m = lgb.LGBMClassifier(**LGB_PARAMS)
    m.fit(X, y, sample_weight=w)
    return m


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Platt:
    """Sigmoid calibration on the logit of a raw score (2 parameters: stable on
    the ~100 failing attempts we have, unlike isotonic regression)."""

    def __init__(self):
        self.lr = LogisticRegression(C=1e6)

    def fit(self, p, y, w):
        self.lr.fit(_logit(p).reshape(-1, 1), y, sample_weight=w)
        return self

    def __call__(self, p):
        return self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]

    def params(self) -> dict:
        return {"a": float(self.lr.coef_[0][0]), "b": float(self.lr.intercept_[0])}


def _splits(n_splits, y, groups):
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, groups)


def fit_calibrated(X, y, w, groups):
    """LightGBM on all of (X, y) + a Platt calibrator fit on inner out-of-fold scores."""
    inner = np.zeros(len(y))
    for tr, te in _splits(INNER_FOLDS, y, groups):
        inner[te] = _lgb(X[tr], y[tr], w[tr]).predict_proba(X[te])[:, 1]
    return _lgb(X, y, w), Platt().fit(inner, y, w)


def cross_validate(f: pl.DataFrame, feats: list[str], h: int) -> dict:
    """Out-of-fold predictions for every row, from models that never saw its app."""
    X = f.select(feats).to_numpy().astype(np.float64)
    y = f[f"y{h}"].to_numpy()
    w = f["weight"].to_numpy()
    groups = f["app_id"].to_numpy()
    p_lgb = np.zeros(len(y))
    p_raw = np.zeros(len(y))
    p_lr = np.zeros(len(y))
    contrib = np.zeros((len(y), len(feats) + 1))
    fold = np.zeros(len(y), dtype=int)
    Xl = np.log1p(np.clip(np.nan_to_num(X, nan=0.0), 0, None))  # LR: log1p counts, NaN -> 0
    for k, (tr, te) in enumerate(_splits(FOLDS, y, groups)):
        model, cal = fit_calibrated(X[tr], y[tr], w[tr], groups[tr])
        raw = model.predict_proba(X[te])[:, 1]
        p_raw[te], p_lgb[te] = raw, cal(raw)
        contrib[te] = model.predict(X[te], pred_contrib=True)
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
        lr.fit(Xl[tr], y[tr], logisticregression__sample_weight=w[tr])
        p_lr[te] = lr.predict_proba(Xl[te])[:, 1]
        fold[te] = k
    return {"lgb": p_lgb, "lgb_raw": p_raw, "lr": p_lr, "contrib": contrib, "fold": fold}


# ------------------------------------------------------------------ evaluation

def timing_auc(f: pl.DataFrame, y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float | None:
    """ROC-AUC inside failing attempts only: does risk rise as the failure
    approaches, or does the model only tell failing *jobs* from clean ones?"""
    m = f["fail_time"].is_not_null().to_numpy()
    if m.sum() == 0 or len(set(y[m])) < 2:
        return None
    return float(roc_auc_score(y[m], p[m], sample_weight=w[m]))


def ablation(f: pl.DataFrame, feats: list[str], h: int) -> list[dict]:
    """PR-AUC with growing feature groups, same folds and recipe."""
    y, w = f[f"y{h}"].to_numpy(), f["weight"].to_numpy()
    rows = []
    for name, groups in (("symptoms", {"symptoms"}), ("symptoms + metrics", {"symptoms", "metrics"}),
                         ("all (+ context)", {"symptoms", "metrics", "context"})):
        sub = [c for c in feats if feature_group(c) in groups]
        p = cross_validate(f, sub, h)["lgb"]
        rows.append({"features": name, "n": len(sub), "pr_auc": float(average_precision_score(y, p, sample_weight=w)),
                     "timing_auc": timing_auc(f, y, p, w)})
    return rows


def recall_at_precision(y, p, w, target=TARGET_PRECISION) -> tuple[float, float | None]:
    prec, rec, thr = precision_recall_curve(y, p, sample_weight=w)
    ok = np.where(prec[:-1] >= target)[0]
    if len(ok) == 0:
        return 0.0, None
    i = ok[np.argmax(rec[ok])]
    return float(rec[i]), float(thr[i])


def episodes(f: pl.DataFrame, col: str, thr: float) -> pl.DataFrame:
    """Alert episodes: rising edges of p >= thr within an attempt."""
    on = pl.col(col) >= thr
    return f.with_columns((on & ~on.shift(1).over(ATT).fill_null(False)).alias("_rise")).filter("_rise")


def operating(f: pl.DataFrame, col: str, thr: float) -> dict:
    """Attempt-level view of an alert threshold: lead time on failed attempts,
    false alarms on attempts that did not fail (weighted)."""
    failed = f.filter(pl.col("fail_time").is_not_null())
    first = (failed.filter(pl.col(col) >= thr).group_by(ATT)
             .agg(pl.col("t_pred").min(), pl.col("fail_time").first()))
    lead = ((first["fail_time"] - first["t_pred"]).dt.total_seconds() / 60).to_numpy()
    n_failed = failed.select(ATT).unique().height
    clean = f.filter(pl.col("fail_time").is_null())
    ep = episodes(clean, col, thr)
    hours = clean["weight"].sum() / 60
    clean_att = clean.group_by(ATT).agg(pl.col("weight").first(), (pl.col(col) >= thr).any().alias("hit"))
    return {
        "threshold": thr,
        "failed_attempts": n_failed,
        "warned": int(len(lead)),
        "warned_share": len(lead) / n_failed if n_failed else None,
        "median_lead_min": float(np.median(lead)) if len(lead) else None,
        "mean_lead_min": float(np.mean(lead)) if len(lead) else None,
        "warned_5min_ahead": int((lead >= 5).sum()),
        "clean_attempts_weighted": float(clean_att["weight"].sum()),
        "clean_attempts_alerted_weighted": float(clean_att.filter("hit")["weight"].sum()),
        "false_alarm_attempt_rate": float(clean_att.filter("hit")["weight"].sum() / clean_att["weight"].sum())
        if clean_att.height else None,
        "false_alarms_per_hour": float(ep["weight"].sum() / hours) if hours else None,
    }


def metrics(f: pl.DataFrame, y: np.ndarray, w: np.ndarray, scores: dict[str, np.ndarray]) -> dict:
    out = {}
    for name, p in scores.items():
        r, thr = recall_at_precision(y, p, w)
        out[name] = {
            "pr_auc": float(average_precision_score(y, p, sample_weight=w)),
            "roc_auc": float(roc_auc_score(y, p, sample_weight=w)),
            "brier": float(brier_score_loss(y, np.clip(p, 0, 1), sample_weight=w)),
            f"recall_at_p{int(TARGET_PRECISION * 100)}": r,
            "threshold_at_target_precision": thr,
        }
    out["base_rate"] = float(np.average(y, weights=w))
    return out


def reliability(y, p, w, bins=(0, 0.1, 0.2, 0.4, 0.7, 1.0001)) -> list[dict]:
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            rows.append({"bin": f"{lo:.1f}-{min(hi, 1):.1f}", "rows": int(m.sum()),
                         "mean_predicted": float(np.average(p[m], weights=w[m])),
                         "observed": float(np.average(y[m], weights=w[m]))})
    return rows


def top_reasons(contrib: np.ndarray, X: np.ndarray, feats: list[str], k: int = 3) -> list[list[str]]:
    out = []
    for c, x in zip(contrib[:, :-1], X):
        idx = np.argsort(-c)[:k]
        out.append([f"{nice(feats[i])} = {_fmt(x[i])} (+{c[i]:.2f})" for i in idx if c[i] > 0.05])
    return out


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:.0f}" if abs(v) >= 10 or float(v).is_integer() else f"{v:.2f}"


# ------------------------------------------------------------------ time to exhaustion

def memory_forecast(scores: pl.DataFrame, k: int = 5, min_slope: float = 0.005, min_r2: float = 0.8,
                    horizon_min: float = 30.0) -> pl.DataFrame:
    """Per executor and minute: a least-squares line through storage memory %
    over its last k readings. Kept when it rises >= 0.5 points/min with
    R^2 >= 0.8 and reaches 100% of capacity within `horizon_min`."""
    m = (
        scores.filter(~pl.col("is_driver") & (pl.col("n_events") > 0) & pl.col("mem_used_pct").is_not_null())
        .select(*KEYS, "attempt", "host", "executor_id", "window", "mem_used_pct", "mem_cap_mb")
        .sort(*KEYS, "window")
        .with_columns(((pl.col("window") - pl.col("window").min().over(KEYS)).dt.total_minutes())
                      .cast(pl.Float64).alias("t"))
    )
    r = lambda e: e.rolling_mean(k, min_samples=k).over(KEYS)  # noqa: E731
    t, y = pl.col("t"), pl.col("mem_used_pct")
    m = m.with_columns(
        r(t).alias("mt"), r(y).alias("my"), r(t * y).alias("mty"), r(t * t).alias("mtt"), r(y * y).alias("myy"),
    ).with_columns(
        (pl.col("mty") - pl.col("mt") * pl.col("my")).alias("cov"),
        (pl.col("mtt") - pl.col("mt") ** 2).alias("vt"),
        (pl.col("myy") - pl.col("my") ** 2).alias("vy"),
    ).with_columns(
        (pl.col("cov") / pl.col("vt")).alias("slope_per_min"),
        (pl.col("cov") ** 2 / (pl.col("vt") * pl.col("vy"))).alias("r2"),
    ).with_columns(((1.0 - y) / pl.col("slope_per_min")).alias("eta_min"))
    return (
        m.filter((pl.col("slope_per_min") >= min_slope) & (pl.col("r2") >= min_r2)
                 & (pl.col("eta_min") <= horizon_min))
        .select(*KEYS, "attempt", "host", "executor_id", "window", "mem_used_pct", "mem_cap_mb",
                "slope_per_min", "r2", "eta_min")
    )


# ------------------------------------------------------------------ main

SCORE_COLS = ["app_id", "container_id", "attempt", "window", "host", "executor_id", "is_driver", "is_anomaly",
              "alert_at", "silence_hit", "mem_cap_mb", "if_hit", "stat_hit", "seq_hit", "rule_hit"]


def build_frame(scores: pl.DataFrame, weights: dict[str, float]) -> pl.DataFrame:
    f = label(attempt_minutes(scores), failed_attempts())
    return f.with_columns(pl.col("app_id").replace_strict(weights, default=1.0, return_dtype=pl.Float64)
                          .alias("weight"))


def main() -> None:
    t0 = time.time()
    out = C.out_dir()
    scores = pl.read_parquet(out / "scores.parquet")
    manifest = pl.read_parquet(C.APPS_MANIFEST)
    weights = dict(zip(manifest["app_id"], manifest["weight"])) if C.dataset() == "filtered" else {}
    f = build_frame(scores, weights)
    feats = feature_names(f)
    X = f.select(feats).to_numpy().astype(np.float64)
    w = f["weight"].to_numpy()
    print(f"[{C.dataset()}] {f.height:,} attempt-minutes x {len(feats)} features | "
          f"{f['app_id'].n_unique()} apps, {f.select(ATT).unique().height} attempts")

    # Day 1 ensemble as a predictor: its strongest alert score in the last 10 minutes
    day1 = f["day1_r10"].to_numpy()

    report: dict = {"dataset": C.dataset(), "rows": f.height, "features": len(feats), "feature_groups": USE_GROUPS,
                    "apps": f["app_id"].n_unique(), "attempts": f.select(ATT).unique().height,
                    "failed_attempts": f.filter(pl.col("fail_time").is_not_null()).select(ATT).unique().height,
                    "folds": FOLDS, "horizons": {}}
    cols = {}
    for h in HORIZONS:
        cv = cross_validate(f, feats, h)
        y = f[f"y{h}"].to_numpy()
        m = metrics(f, y, w, {"lightgbm": cv["lgb"], "lightgbm_uncalibrated": cv["lgb_raw"],
                              "logistic_regression": cv["lr"], "day1_ensemble": day1})
        g = f.with_columns(pl.Series("p", cv["lgb"]))
        m["operating_high"] = operating(g, "p", HIGH)
        _, thr = recall_at_precision(y, cv["lgb"], w)
        if thr is not None:
            m["operating_target_precision"] = operating(g, "p", thr)
        m["reliability"] = reliability(y, cv["lgb"], w)
        m["timing_auc"] = {k: timing_auc(f, y, cv[v], w) for k, v in (("lightgbm", "lgb"), ("logistic_regression", "lr"))}
        m["timing_auc"]["day1_ensemble"] = timing_auc(f, y, day1, w)
        m["tiers"] = {t: operating(g, "p", thr) for t, thr in (("High", HIGH), ("Medium+", MEDIUM))}
        if h == MAIN_H:
            m["ablation"] = ablation(f, feature_names(f, ("symptoms", "metrics", "context")), h)
            print("ablation:", [(r["features"], round(r["pr_auc"], 3), round(r["timing_auc"] or 0, 3))
                                for r in m["ablation"]])
        imp = np.abs(cv["contrib"][:, :-1]).mean(axis=0)
        m["top_features"] = [{"feature": feats[i], "meaning": nice(feats[i]), "group": feature_group(feats[i]),
                              "mean_abs_shap": float(imp[i])}
                             for i in np.argsort(-imp)[:15]]
        report["horizons"][h] = m
        cols[f"risk{h}"] = cv["lgb"]
        cols[f"risk{h}_lr"] = cv["lr"]
        if h == MAIN_H:
            cols["reasons"] = top_reasons(cv["contrib"], X, feats)
            cols["fold"] = cv["fold"]
        print(f"H={h:>2}: PR-AUC lgb {m['lightgbm']['pr_auc']:.3f} | lr {m['logistic_regression']['pr_auc']:.3f} | "
              f"day1 {m['day1_ensemble']['pr_auc']:.3f} | base {m['base_rate']:.3f} | "
              f"recall@p80 {m['lightgbm']['recall_at_p80']:.2f} | High: warned "
              f"{m['operating_high']['warned']}/{m['operating_high']['failed_attempts']}, median lead "
              f"{m['operating_high']['median_lead_min']} min, FA/h {m['operating_high']['false_alarms_per_hour']:.3f}")

    risk = pl.col(f"risk{MAIN_H}")
    pred = f.select(*ATT, "window", "t_pred", "fail_time", "weight", *[f"y{h}" for h in HORIZONS],
                    "n_bad", "alert_now", "n_active", "mem_used_pct", "task_s_p95", "silent_exits").with_columns(
        *[pl.Series(k, v) for k, v in cols.items() if k != "reasons"],
        pl.Series("reasons", cols["reasons"], dtype=pl.List(pl.Utf8)),
    ).with_columns(
        pl.when(risk >= HIGH).then(pl.lit("High")).when(risk >= MEDIUM).then(pl.lit("Medium"))
        .otherwise(pl.lit("Low")).alias("tier"),
        ttl_expr(),  # rough minutes to failure, only when risk10 >= Medium
    )
    pred.write_parquet(out / "predictions.parquet")

    # deployable model: all data, same recipe
    y = f[f"y{MAIN_H}"].to_numpy()
    model, cal = fit_calibrated(X, y, w, f["app_id"].to_numpy())
    model.booster_.save_model(str(out / f"predictor_h{MAIN_H}.txt"))
    report["deploy"] = {"model": f"predictor_h{MAIN_H}.txt", "platt": cal.params(), "features": feats}

    mf = memory_forecast(scores)
    fails = failed_attempts()
    mfa = mf.join(fails.select(*ATT, "fail_time"), on=ATT, how="left").with_columns(
        (pl.col("fail_time").is_not_null() & (pl.col("fail_time") > pl.col("window"))
         & (pl.col("fail_time") <= pl.col("window") + timedelta(minutes=30))).alias("app_failed_within_30m"))
    mfa.write_parquet(out / "mem_forecast.parquet")
    report["memory_forecast"] = {
        "forecast_windows": mfa.height,
        "executors": mfa.select(KEYS).unique().height,
        "apps": mfa["app_id"].n_unique(),
        "app_failed_within_30m": float(mfa["app_failed_within_30m"].mean()) if mfa.height else None,
        "max_storage_memory_used_pct": float(scores.filter(~pl.col("is_driver"))["mem_used_pct"].max() or 0),
    }
    # ceiling: failed attempts where nothing alerted before the failure
    pre = f.filter(pl.col("fail_time").is_not_null()).group_by(ATT).agg(
        (pl.col("alert_now").sum() + pl.col("silent_exits").sum()).alias("alerts"))
    report["failed_without_prior_alert"] = int((pre["alerts"] == 0).sum())
    # is the top metric a precursor or a job fingerprint? median by phase
    phase = (pl.when(pl.col("fail_time").is_null()).then(pl.lit("clean attempts"))
             .when(pl.col(f"y{MAIN_H}") == 1).then(pl.lit(f"failing, last {MAIN_H} min"))
             .otherwise(pl.lit(f"failing, earlier than {MAIN_H} min")))
    report["py_ms_p95_median_by_phase"] = dict(
        f.group_by(phase.alias("phase")).agg(pl.col("py_ms_p95").median()).iter_rows())
    (out / "predictor_metrics.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"memory forecasts: {mfa.height} windows on {report['memory_forecast']['executors']} executors | "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
