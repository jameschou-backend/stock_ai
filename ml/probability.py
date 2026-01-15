from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from configs.strategy_loader import load_strategy_config
from utils.db import db_conn


def _load_signals(start: date, end: date, features: List[str], prob_field: str) -> pd.DataFrame:
    cols = ["stock_id", "trading_date", "close"] + list(features)
    cols_sql = ", ".join(cols)
    with db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {cols_sql}
                FROM stock_signals_v2
                WHERE trading_date BETWEEN %s AND %s
                """,
                (start, end),
            )
            rows = cur.fetchall() or []
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    return df


def _load_daily(start: date, end: date) -> pd.DataFrame:
    with db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT stock_id, trading_date, high, close
                FROM stock_daily
                WHERE trading_date BETWEEN %s AND %s
                """,
                (start, end),
            )
            rows = cur.fetchall() or []
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    return df


def _compute_labels(df: pd.DataFrame, daily: pd.DataFrame, label_cfg: dict) -> pd.Series:
    mode = label_cfg.get("mode", "kpi_touch")
    horizon = int(label_cfg.get("horizon_days", 5) or 5)
    target = float(label_cfg.get("target_return", 0.0) or 0.0)
    price_source = str(label_cfg.get("price_source", "high"))

    daily = daily.sort_values(["stock_id", "trading_date"])
    daily_grp = daily.groupby("stock_id", sort=False)

    labels = []
    for _, row in df.iterrows():
        sid = row["stock_id"]
        d = row["trading_date"]
        entry_px = float(row.get("close") or 0.0)
        if entry_px <= 0:
            labels.append(0)
            continue
        if sid not in daily_grp.indices:
            labels.append(0)
            continue
        g = daily_grp.get_group(sid)
        idx = g.index[g["trading_date"] == d]
        if len(idx) == 0:
            labels.append(0)
            continue
        i = g.index.get_loc(idx[0])
        future = g.iloc[i + 1 : i + 1 + horizon]
        if future.empty:
            labels.append(0)
            continue
        if mode == "close_positive":
            px = float(future.iloc[-1]["close"])
            labels.append(1 if px > entry_px else 0)
            continue
        # kpi_touch
        if price_source == "close":
            px = float(future["close"].max())
        else:
            px = float(future["high"].max())
        labels.append(1 if px >= entry_px * (1.0 + target) else 0)
    return pd.Series(labels, index=df.index)


def train_and_update_probabilities(
    *,
    start: date,
    end: date,
    overrides: Optional[dict] = None,
) -> int:
    strategy_cfg, _, _ = load_strategy_config(overrides)
    prob_cfg = strategy_cfg.get("probability", {})
    if not prob_cfg.get("enabled", True):
        return 0
    features = prob_cfg.get("features", [])
    prob_field = prob_cfg.get("prob_field", "prob_kpi_5d_2pct_touch")
    label_cfg = prob_cfg.get("label", {})

    if not features:
        raise RuntimeError("probability.features is empty")

    df = _load_signals(start, end, features, prob_field)
    if df.empty:
        return 0
    daily = _load_daily(start, end)
    if daily.empty:
        return 0

    df["label"] = _compute_labels(df, daily, label_cfg)
    X = df[features].fillna(0.0)
    y = df["label"].astype(int)

    clf = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=-1,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
    )
    clf.fit(X, y)
    probs = clf.predict_proba(X)[:, 1]
    df["prob"] = probs

    rows = list(zip(df["prob"], df["stock_id"], df["trading_date"].dt.date))
    with db_conn(commit_on_success=True) as conn:
        with conn.cursor() as cur:
            cur.executemany(
                f"""
                UPDATE stock_signals_v2
                SET {prob_field} = %s
                WHERE stock_id = %s AND trading_date = %s
                """,
                rows,
            )
    return len(rows)
