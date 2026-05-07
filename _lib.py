"""
Shared library for the master's thesis:
"Early Prediction of Student Dropout in Online Learning Using
Behavioural Engagement Data and Explainable Machine Learning"
Author: İsmail Demircan

Contains:
  * Path constants
  * MOOCCube subset preprocessing (streaming JSON readers,
    course metadata loader, enrolment loader, activity dedup)
  * Feature engineering (per-week behavioural features per
    (user_id, core_course_id))
  * Window aggregation utilities (W1..W4, WF)
  * Dropout label derivation (completion-ratio < 50%)
  * Cross-validated model evaluation (Logistic Regression + XGBoost)
  * Common plotting helpers

Design choices (locked in with user):
  * Dropout label  = completion ratio (unique videos with >=50%
    video_progress / course video_order length) < 0.5
  * Sample filter  = course core_id with at least one user-course
    pair spanning >=4 active weeks (so W4 is meaningful)
  * Sampling       = use the entire active-user population

The library is intentionally dependency-light:
    pandas, numpy, scikit-learn, xgboost, shap, dice-ml,
    matplotlib  (no seaborn, no orjson — keeps M4/16 GB happy).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "MOOCCube_subset"
CACHE_DIR = HERE / "cache"
FIG_DIR = HERE / "figures"
TAB_DIR = HERE / "tables"

for _d in (CACHE_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

USER_VIDEO_ACT = DATA_DIR / "user_video_act.json"
USER_FILE = DATA_DIR / "user.json"
COURSE_FILE = DATA_DIR / "course.json"
USER_COURSE = DATA_DIR / "user-course.json"
VIDEO_FILE = DATA_DIR / "video.json"

# Cached parquet outputs
FEATURES_PARQUET = CACHE_DIR / "features_by_window.parquet"
LABELS_PARQUET = CACHE_DIR / "labels.parquet"
COURSE_META_PARQUET = CACHE_DIR / "course_meta.parquet"
ENROLL_PARQUET = CACHE_DIR / "enrollments.parquet"

# -----------------------------------------------------------------------------
# Constants & feature lists
# -----------------------------------------------------------------------------
RANDOM_SEED = 42
WINDOWS: List[str] = ["W1", "W2", "W3", "W4", "WF"]
WINDOW_WEEKS: Dict[str, Optional[int]] = {
    "W1": 1, "W2": 2, "W3": 3, "W4": 4, "WF": None,  # None = full course
}

# NOTE — leaky features removed (2026-05-01):
# The dropout label is defined as `completion_ratio < 0.5`. Any feature
# that is a *fraction-of-the-course* or a count of "videos completed"
# is therefore (partly or fully) the label arithmetic and leaks into
# the model. The four removed features below were the ones with direct
# leakage:
#   - completion_ratio       (direct label numerator/denominator)
#   - course_progress_pct    (same idea, different numerator)
#   - n_videos_completed     (label numerator)
#   - mean_video_progress    (per-video completion average)
# These columns still exist in the cached parquet for reference and
# can be re-introduced for ablation studies, but they are excluded
# from the model's predictor set so AUCs reflect genuine behavioural
# signal rather than re-stating the label.
BASE_FEATURES: List[str] = [
    "num_sessions",
    "num_active_days",
    "num_unique_videos",
    "total_watch_seconds",
    "avg_session_seconds",
    "n_rewatch_events",
    "active_days_std",
    "days_since_last_active",
    "wow_change_sessions",
    "wow_change_active_days",
    "regularity_session_std",
]

# -----------------------------------------------------------------------------
# Streaming JSONL reader
# -----------------------------------------------------------------------------
def iter_jsonl(path: Path) -> Iterable[dict]:
    """Yield one dict per line from a JSONL file."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


# -----------------------------------------------------------------------------
# Course metadata
# -----------------------------------------------------------------------------
def load_course_meta(force: bool = False) -> pd.DataFrame:
    """
    Build a per-course-version table with:
      course_id, core_id, n_videos, name
    Persists to parquet.
    """
    if COURSE_META_PARQUET.exists() and not force:
        return pd.read_parquet(COURSE_META_PARQUET)

    rows = []
    for c in iter_jsonl(COURSE_FILE):
        rows.append(
            {
                "course_id": c.get("id"),
                "core_id": c.get("core_id") or c.get("id"),
                "n_videos": len(c.get("video_order") or []),
                "name": c.get("name", ""),
            }
        )
    df = pd.DataFrame(rows).dropna(subset=["course_id"])
    # If a core_id is missing, use the course_id itself
    df["core_id"] = df["core_id"].fillna(df["course_id"])
    df.to_parquet(COURSE_META_PARQUET, index=False)
    return df


def core_video_count(course_meta: pd.DataFrame) -> Dict[str, int]:
    """
    Aggregate video count per core_id (max across versions, since
    sp and dated sessions usually share the same video list).
    """
    by_core = (
        course_meta.groupby("core_id")["n_videos"]
        .max()
        .replace(0, np.nan)
        .dropna()
        .astype(int)
        .to_dict()
    )
    return by_core


# -----------------------------------------------------------------------------
# Enrolments (per (user_id, course_id) -> enroll_time)
# -----------------------------------------------------------------------------
def load_enrollments(force: bool = False) -> pd.DataFrame:
    """
    Build a (user_id, course_id, enroll_time) table from user.json's
    parallel arrays course_order/enroll_time.
    """
    if ENROLL_PARQUET.exists() and not force:
        return pd.read_parquet(ENROLL_PARQUET)

    rows = []
    for u in iter_jsonl(USER_FILE):
        uid = u.get("id")
        co = u.get("course_order") or []
        et = u.get("enroll_time") or []
        n = min(len(co), len(et))
        for i in range(n):
            rows.append((uid, co[i], et[i]))
    df = pd.DataFrame(rows, columns=["user_id", "course_id", "enroll_time"])
    df["enroll_time"] = pd.to_datetime(df["enroll_time"], errors="coerce")
    df = df.dropna(subset=["enroll_time"])
    df.to_parquet(ENROLL_PARQUET, index=False)
    return df


def enroll_time_by_core(enrollments: pd.DataFrame, course_meta: pd.DataFrame) -> pd.DataFrame:
    """
    For each (user_id, core_id), pick the earliest enrolment time across
    all course versions belonging to that core.
    """
    cid_to_core = dict(zip(course_meta["course_id"], course_meta["core_id"]))
    enrollments = enrollments.copy()
    enrollments["core_id"] = enrollments["course_id"].map(cid_to_core)
    enrollments = enrollments.dropna(subset=["core_id"])
    earliest = (
        enrollments.groupby(["user_id", "core_id"])["enroll_time"].min().reset_index()
    )
    return earliest  # columns: user_id, core_id, enroll_time


# -----------------------------------------------------------------------------
# Activity stream + per-(user, core) feature build
# -----------------------------------------------------------------------------
def stream_activity_events(
    course_meta: pd.DataFrame,
    enroll_by_core: pd.DataFrame,
    progress_every: int = 5_000,
) -> pd.DataFrame:
    """
    Walk user_video_act.json line by line and emit a flat DataFrame of
    deduplicated events per (user_id, core_id, video_id) keeping the
    earliest local_start_time.

    The result includes: user_id, core_id, video_id, start_time,
    local_watching_time, video_progress_time, video_duration,
    watching_count, week_number (relative to enrolment, 1-indexed).
    """
    cid_to_core = dict(zip(course_meta["course_id"], course_meta["core_id"]))

    # Build (user, core) -> enroll_time lookup (datetime64[ns])
    et_lookup: Dict[Tuple[str, str], pd.Timestamp] = {
        (r.user_id, r.core_id): r.enroll_time
        for r in enroll_by_core.itertuples(index=False)
    }

    # Collect per-(user, core, video) earliest event in a dict, then
    # emit aggregated per-(user, core, week) rows on the fly.
    # To keep memory bounded we accumulate per-video data per user
    # then dump and clear. Each user line is independent.

    out_rows: List[tuple] = []

    t0 = time.time()
    user_count = 0
    for u in iter_jsonl(USER_VIDEO_ACT):
        uid = u.get("id")
        acts = u.get("activity") or []
        # dedup: (core_id, video_id) -> earliest event dict
        per_uv: Dict[Tuple[str, str], dict] = {}
        for ev in acts:
            cid = ev.get("course_id")
            core = cid_to_core.get(cid, cid)
            vid = ev.get("video_id")
            if core is None or vid is None:
                continue
            key = (core, vid)
            existing = per_uv.get(key)
            # Compare on local_start_time (ISO string, lexicographic == chronological)
            lst = ev.get("local_start_time") or ""
            if existing is None or lst < (existing.get("local_start_time") or ""):
                per_uv[key] = ev

        # Now emit one event row per dedup'd (core, video). Compute
        # course-relative week from the start time and the user's
        # enroll_time-by-core lookup.
        for (core, vid), ev in per_uv.items():
            et = et_lookup.get((uid, core))
            lst = ev.get("local_start_time")
            if not lst:
                continue
            try:
                ts = pd.to_datetime(lst, errors="coerce")
            except Exception:
                continue
            if pd.isna(ts):
                continue
            if et is None or pd.isna(et):
                # If we don't have an enroll_time, fall back to the
                # earliest event in this user-core
                # (we'll fix this in vectorised post-processing below)
                week = -1
            else:
                delta_days = (ts - et).days
                if delta_days < 0:
                    delta_days = 0
                week = delta_days // 7 + 1  # 1-indexed
            out_rows.append(
                (
                    uid,
                    core,
                    vid,
                    ts.value,  # int64 ns for compactness
                    float(ev.get("local_watching_time") or 0.0),
                    float(ev.get("video_progress_time") or 0.0),
                    float(ev.get("video_duration") or 0.0),
                    int(ev.get("watching_count") or 1),
                    week,
                )
            )
        user_count += 1
        if progress_every and user_count % progress_every == 0:
            dt = time.time() - t0
            print(
                f"  ...processed {user_count:,} users  "
                f"({len(out_rows):,} dedup events, {dt:.1f}s)"
            )

    df = pd.DataFrame(
        out_rows,
        columns=[
            "user_id", "core_id", "video_id", "start_ns",
            "local_watching_time", "video_progress_time", "video_duration",
            "watching_count", "week",
        ],
    )
    df["start_time"] = pd.to_datetime(df["start_ns"], unit="ns")
    df = df.drop(columns=["start_ns"])

    # Fix rows where we had no enroll_time: use the earliest event in
    # that (user, core) as the local enroll-equivalent.
    missing_mask = df["week"] == -1
    if missing_mask.any():
        first_per_uc = df.groupby(["user_id", "core_id"])["start_time"].min()
        df = df.merge(
            first_per_uc.rename("uc_first").reset_index(),
            on=["user_id", "core_id"],
            how="left",
        )
        delta_days = (df["start_time"] - df["uc_first"]).dt.days.clip(lower=0)
        new_week = (delta_days // 7) + 1
        df.loc[missing_mask, "week"] = new_week.loc[missing_mask].astype(int)
        df = df.drop(columns=["uc_first"])
    df["week"] = df["week"].astype(int)
    return df


# -----------------------------------------------------------------------------
# Feature engineering: per-week aggregation -> per-window aggregation
# -----------------------------------------------------------------------------
def per_week_aggregates(events: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate the dedup'd event table to per (user, core, week).
    Returns columns:
      user_id, core_id, week,
      n_sessions, n_active_days, n_unique_videos,
      total_watch_seconds, mean_session_seconds,
      n_videos_completed_50, mean_video_progress, n_rewatch_events,
      active_days_std, last_active_date, regularity_session_std
    """
    df = events.copy()
    df["date"] = df["start_time"].dt.date
    df["progress_pct"] = np.where(
        df["video_duration"] > 0,
        df["video_progress_time"] / df["video_duration"],
        0.0,
    ).clip(0, 1)

    grp = df.groupby(["user_id", "core_id", "week"], sort=True)
    agg = grp.agg(
        n_sessions=("video_id", "size"),
        n_unique_videos=("video_id", "nunique"),
        n_active_days=("date", "nunique"),
        total_watch_seconds=("local_watching_time", "sum"),
        mean_session_seconds=("local_watching_time", "mean"),
        mean_video_progress=("progress_pct", "mean"),
        n_videos_completed_50=("progress_pct", lambda x: int((x >= 0.5).sum())),
        n_rewatch_events=("watching_count", lambda x: int((x > 1).sum())),
        last_active_date=("start_time", "max"),
    )

    # Standard deviation of #sessions per active day, within the week
    # (regularity proxy)
    daily = (
        df.groupby(["user_id", "core_id", "week", "date"])["video_id"]
        .size()
        .rename("daily_sessions")
        .reset_index()
    )
    reg = (
        daily.groupby(["user_id", "core_id", "week"])["daily_sessions"]
        .agg(["std", "count"])
        .rename(columns={"std": "regularity_session_std", "count": "active_days_std_helper"})
    )
    reg["regularity_session_std"] = reg["regularity_session_std"].fillna(0.0)
    agg = agg.join(reg["regularity_session_std"])

    # active_days_std: std of session count across the 7 days of the
    # week including zero-days. Approximated as std of daily_sessions
    # padded to 7 days (zero for inactive days).
    def _std7(sub: pd.DataFrame) -> float:
        vals = sub["daily_sessions"].tolist()
        # pad with zeros up to 7 days
        vals = vals + [0] * max(0, 7 - len(vals))
        return float(np.std(vals[:7]))

    pad_std = (
        daily.groupby(["user_id", "core_id", "week"])
        .apply(_std7, include_groups=False)
        .rename("active_days_std")
    )
    agg = agg.join(pad_std)

    return agg.reset_index()


def build_window_features(
    weekly: pd.DataFrame,
    enroll_by_core: pd.DataFrame,
    course_meta: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate weekly features to the five evaluation windows:
    W1 = week 1 only, W2 = weeks 1-2 cumulative, W3 = 1-3, W4 = 1-4,
    WF = full course (all weeks observed).

    Rows: one per (user_id, core_id, window).

    IMPORTANT — every (user, core) pair that has *any* activity in the
    course (i.e., appears in WF) is included in W1..W4 too, even if the
    student had no activity in the early weeks. Their early-window
    features are zero. Without this, students who only show up later
    in the course (the ones most likely to drop out) would be silently
    excluded from early-window evaluation.
    """
    nv = core_video_count(course_meta)
    weekly = weekly.copy()
    weekly["course_n_videos"] = weekly["core_id"].map(nv).fillna(0)
    # cap weeks at 1+ (drop any weird zero-week artifacts)
    weekly = weekly[weekly["week"] >= 1].copy()

    # Master set of (user, core) pairs that ever had activity.
    master_pairs = (
        weekly[["user_id", "core_id"]].drop_duplicates().reset_index(drop=True)
    )
    master_pairs["course_n_videos"] = (
        master_pairs["core_id"].map(nv).fillna(0).astype(float)
    )
    master_pairs = master_pairs.set_index(["user_id", "core_id"])

    et = enroll_by_core.set_index(["user_id", "core_id"])["enroll_time"]

    out_blocks: List[pd.DataFrame] = []
    for win in WINDOWS:
        wmax = WINDOW_WEEKS[win]
        sub = weekly if wmax is None else weekly[weekly["week"] <= wmax]

        if sub.empty:
            agg = pd.DataFrame(index=master_pairs.index)
        else:
            agg = sub.groupby(["user_id", "core_id"], sort=False).agg(
                num_sessions=("n_sessions", "sum"),
                num_active_days=("n_active_days", "sum"),
                num_unique_videos=("n_unique_videos", "sum"),
                total_watch_seconds=("total_watch_seconds", "sum"),
                avg_session_seconds=("mean_session_seconds", "mean"),
                n_videos_completed=("n_videos_completed_50", "sum"),
                mean_video_progress=("mean_video_progress", "mean"),
                n_rewatch_events=("n_rewatch_events", "sum"),
                active_days_std=("active_days_std", "mean"),
                regularity_session_std=("regularity_session_std", "mean"),
                last_active_dt=("last_active_date", "max"),
                weeks_observed=("week", "nunique"),
                max_week=("week", "max"),
            )

        # Reindex to master set so silent-early students are included
        # with zero features. course_n_videos is always pulled from
        # the master_pairs table.
        agg = agg.reindex(master_pairs.index)
        agg["course_n_videos"] = master_pairs["course_n_videos"]

        # completion_ratio = unique videos completed (>=50% progress)
        # divided by course videos. Clipped to [0, 1] so the same
        # video counted in two weeks does not push the ratio above 1.
        agg["completion_ratio"] = np.where(
            agg["course_n_videos"] > 0,
            (agg["n_videos_completed"].fillna(0) / agg["course_n_videos"]).clip(0, 1.0),
            0.0,
        )

        # course_progress_pct = unique videos accessed / course videos.
        # Same clip: a video accessed in two weeks is one unique video.
        agg["course_progress_pct"] = np.where(
            agg["course_n_videos"] > 0,
            (agg["num_unique_videos"].fillna(0) / agg["course_n_videos"]).clip(0, 1.0),
            0.0,
        )

        # days_since_last_active: relative to end of window for W1-W4
        # (so absent students get the full window length); for WF we
        # use the user's actual last activity.
        et_aligned = et.reindex(agg.index)
        if wmax is None:
            ref = agg["last_active_dt"]
        else:
            ref = et_aligned + pd.to_timedelta(wmax * 7, unit="D")
        last_active = agg["last_active_dt"]
        # If the student had NO activity in the window, treat last
        # activity as the enroll_time → days_since = window length.
        last_active = last_active.fillna(et_aligned)
        agg["days_since_last_active"] = (
            (ref - last_active).dt.days.clip(lower=0).fillna(0)
        )

        # Week-over-week change features (always defined; may be 0 for
        # W1 since there's no previous week).
        if wmax in (2, 3, 4) or wmax is None:
            wow_max = wmax if wmax else int(weekly["week"].max())
            wow_src = weekly[weekly["week"].between(1, wow_max)]
            wow = wow_src.pivot_table(
                index=["user_id", "core_id"], columns="week",
                values=["n_sessions", "n_active_days"], fill_value=0,
            )
            try:
                last_w, prev_w = wow_max, wow_max - 1
                ses_last = wow["n_sessions"].get(last_w, pd.Series(0, index=wow.index))
                ses_prev = wow["n_sessions"].get(prev_w, pd.Series(0, index=wow.index))
                day_last = wow["n_active_days"].get(last_w, pd.Series(0, index=wow.index))
                day_prev = wow["n_active_days"].get(prev_w, pd.Series(0, index=wow.index))
                agg["wow_change_sessions"] = (
                    (ses_last - ses_prev).reindex(agg.index).fillna(0)
                )
                agg["wow_change_active_days"] = (
                    (day_last - day_prev).reindex(agg.index).fillna(0)
                )
            except Exception:
                agg["wow_change_sessions"] = 0.0
                agg["wow_change_active_days"] = 0.0
        else:
            agg["wow_change_sessions"] = 0.0
            agg["wow_change_active_days"] = 0.0

        agg["window"] = win
        agg = agg.reset_index()
        out_blocks.append(agg)

    out = pd.concat(out_blocks, ignore_index=True)
    # Final tidy-up: cast floats, fillna on numeric features
    for col in BASE_FEATURES:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(float)
    # Keep weeks_observed and max_week numeric for filter_eligible
    for col in ("weeks_observed", "max_week"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
    return out


# -----------------------------------------------------------------------------
# Dropout label
# -----------------------------------------------------------------------------
def make_labels(window_features: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """
    Label per (user_id, core_id) using the FULL-course (WF) window.
    dropout = 1 if completion_ratio < threshold else 0.

    Returns DataFrame: user_id, core_id, completion_ratio, dropout.
    """
    full = window_features[window_features["window"] == "WF"][
        ["user_id", "core_id", "completion_ratio", "course_n_videos", "max_week"]
    ].copy()
    full["dropout"] = (full["completion_ratio"] < threshold).astype(int)
    return full


# -----------------------------------------------------------------------------
# Sample filter: keep only (user, core) pairs where the core_id has at
# least one user-course pair with >=4 active weeks (so W4 is meaningful)
# -----------------------------------------------------------------------------
def filter_eligible(window_features: pd.DataFrame, min_weeks: int = 4) -> pd.DataFrame:
    wf = window_features[window_features["window"] == "WF"][
        ["user_id", "core_id", "max_week", "course_n_videos"]
    ]
    elig_courses = (
        wf.groupby("core_id")["max_week"].max().pipe(lambda s: s[s >= min_weeks]).index
    )
    elig_courses = set(elig_courses)
    keep = window_features[
        window_features["core_id"].isin(elig_courses)
        & (window_features["course_n_videos"] >= 5)
    ].copy()
    return keep


# -----------------------------------------------------------------------------
# Build full feature matrix end-to-end (orchestrator)
# -----------------------------------------------------------------------------
def build_or_load_features(force: bool = False, verbose: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Orchestrator. Returns (window_features, labels) after building
    everything from the raw JSON files, or loads them from cache.
    """
    if FEATURES_PARQUET.exists() and LABELS_PARQUET.exists() and not force:
        if verbose:
            print(f"[cache] loading cached features from {FEATURES_PARQUET}")
        wf = pd.read_parquet(FEATURES_PARQUET)
        lb = pd.read_parquet(LABELS_PARQUET)
        return wf, lb

    if verbose:
        print("[1/5] loading course metadata...")
    course_meta = load_course_meta(force=force)
    if verbose:
        print(f"      -> {len(course_meta):,} course versions, "
              f"{course_meta['core_id'].nunique():,} unique core_ids")

    if verbose:
        print("[2/5] loading enrolment table...")
    enrol = load_enrollments(force=force)
    enrol_core = enroll_time_by_core(enrol, course_meta)
    if verbose:
        print(f"      -> {len(enrol_core):,} (user, core_id) enrolments")

    if verbose:
        print("[3/5] streaming activity events (this is the slow step)...")
    events = stream_activity_events(course_meta, enrol_core)
    if verbose:
        print(f"      -> {len(events):,} dedup'd events for "
              f"{events['user_id'].nunique():,} active users")

    if verbose:
        print("[4/5] building per-week aggregates...")
    weekly = per_week_aggregates(events)
    if verbose:
        print(f"      -> {len(weekly):,} (user, core, week) rows")

    if verbose:
        print("[5/5] building window features and labels...")
    window_features = build_window_features(weekly, enrol_core, course_meta)
    window_features = filter_eligible(window_features, min_weeks=4)
    labels = make_labels(window_features, threshold=0.5)

    window_features.to_parquet(FEATURES_PARQUET, index=False)
    labels.to_parquet(LABELS_PARQUET, index=False)
    if verbose:
        n_pairs = labels.shape[0]
        n_drop = int(labels["dropout"].sum())
        print(
            f"      -> {n_pairs:,} eligible (user, core) pairs, "
            f"{n_drop:,} dropouts ({n_drop/max(n_pairs,1):.1%})"
        )
        print(f"[cache] wrote {FEATURES_PARQUET}")
        print(f"[cache] wrote {LABELS_PARQUET}")
    return window_features, labels


# -----------------------------------------------------------------------------
# Modeling helpers
# -----------------------------------------------------------------------------
def get_xy(
    window_features: pd.DataFrame,
    labels: pd.DataFrame,
    window: str,
    feature_list: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Return (X, y, meta) for a given window.
      X : DataFrame of features
      y : binary dropout label (0/1)
      meta : DataFrame with user_id, core_id (for traceability)
    """
    feats = feature_list or BASE_FEATURES
    sub = window_features[window_features["window"] == window].merge(
        labels[["user_id", "core_id", "dropout"]],
        on=["user_id", "core_id"],
        how="inner",
    )
    X = sub[feats].copy()
    y = sub["dropout"].astype(int)
    meta = sub[["user_id", "core_id"]].copy()
    return X, y, meta


def make_lr(seed: int = RANDOM_SEED):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="liblinear",
        max_iter=500,
        random_state=seed,
        class_weight="balanced",
    )


def make_xgb(seed: int = RANDOM_SEED, n_jobs: int = 4):
    from xgboost import XGBClassifier
    return XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        n_jobs=n_jobs,
        random_state=seed,
        tree_method="hist",
    )


def cv_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    model_factory,
    n_splits: int = 5,
    apply_smote: bool = True,
    smote_threshold: float = 0.30,
    standardize: bool = True,
    seed: int = RANDOM_SEED,
) -> Dict:
    """
    Stratified k-fold CV evaluation.
    Returns dict with per-fold and mean/std for AUC, F1, precision, recall,
    AP, balanced_accuracy, and cohen_kappa. Also returns the model trained
    on the LAST fold (for reuse).

    balanced_accuracy and cohen_kappa are class-imbalance-aware metrics:
    with the ~90% dropout prior, ordinary accuracy and F1 are dominated
    by the class prior; balanced_accuracy averages per-class recall, and
    Cohen's kappa corrects for chance agreement.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        roc_auc_score, f1_score, precision_score, recall_score,
        balanced_accuracy_score, cohen_kappa_score,
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    metrics = {"auc": [], "f1": [], "precision": [], "recall": [], "ap": [],
               "balanced_accuracy": [], "cohen_kappa": []}
    last_model = None
    last_scaler = None
    last_pred = None
    last_proba = None
    last_y = None
    last_X = None

    minority = float(min(y.mean(), 1 - y.mean()))
    use_smote = apply_smote and minority < smote_threshold

    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X.iloc[tr].copy(), X.iloc[te].copy()
        y_tr, y_te = y.iloc[tr].copy(), y.iloc[te].copy()

        scaler = StandardScaler() if standardize else None
        if scaler is not None:
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)
        else:
            X_tr_s = X_tr.values
            X_te_s = X_te.values

        if use_smote:
            try:
                from imblearn.over_sampling import SMOTE
                sm = SMOTE(random_state=seed, k_neighbors=5)
                X_tr_s, y_tr = sm.fit_resample(X_tr_s, y_tr)
            except Exception:
                # imblearn not installed -> fall back to class_weight
                pass

        model = model_factory()
        model.fit(X_tr_s, y_tr)
        proba = model.predict_proba(X_te_s)[:, 1]
        pred = (proba >= 0.5).astype(int)
        from sklearn.metrics import average_precision_score
        metrics["auc"].append(roc_auc_score(y_te, proba))
        metrics["f1"].append(f1_score(y_te, pred, zero_division=0))
        metrics["precision"].append(precision_score(y_te, pred, zero_division=0))
        metrics["recall"].append(recall_score(y_te, pred, zero_division=0))
        metrics["ap"].append(average_precision_score(y_te, proba))
        metrics["balanced_accuracy"].append(balanced_accuracy_score(y_te, pred))
        metrics["cohen_kappa"].append(cohen_kappa_score(y_te, pred))
        last_model = model
        last_scaler = scaler
        last_pred = pred
        last_proba = proba
        last_y = y_te
        last_X = X_te

    out = {k: {"folds": v, "mean": float(np.mean(v)), "std": float(np.std(v))}
           for k, v in metrics.items()}
    out["model"] = last_model
    out["scaler"] = last_scaler
    out["last_proba"] = last_proba
    out["last_y"] = last_y
    out["last_X"] = last_X
    out["last_pred"] = last_pred
    return out


# -----------------------------------------------------------------------------
# Plot helpers (matplotlib only, vector PDF output)
# -----------------------------------------------------------------------------
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")  # non-interactive default; notebooks override
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })


def save_pdf(fig, name: str) -> Path:
    """Save figure as PDF in figures/ and return the path."""
    out = FIG_DIR / name
    fig.savefig(out, bbox_inches="tight")
    return out


def save_csv(df: pd.DataFrame, name: str) -> Path:
    out = TAB_DIR / name
    df.to_csv(out, index=False)
    return out
