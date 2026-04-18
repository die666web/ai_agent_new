from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def compute_forward_return(panel: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    df = panel.sort_values(["symbol", "datetime"]).copy()
    
    # Updated T+3 logic with transaction cost (0.005):
    # r(t) = (Close_{t+3} - Open_{t+1}) / Open_{t+1} - 0.005
    # - Signal generated at T0
    # - Buy at T+1 Open
    # - Sell at T+3 Close
    
    grouped = df.groupby("symbol")
    t1_open = grouped["open"].shift(-1)
    t3_close = grouped["close"].shift(-3)
    
    df["fwd_ret"] = (t3_close - t1_open) / t1_open - 0.005
    return df[["datetime", "symbol", "fwd_ret"]]


def _merge_factor_return(factor_df: pd.DataFrame, ret_df: pd.DataFrame) -> pd.DataFrame:
    merged = factor_df.merge(ret_df, on=["datetime", "symbol"], how="inner")
    return merged.dropna(subset=["factor", "fwd_ret"])


def _safe_corr(group: pd.DataFrame, method: str = "pearson") -> float:
    required = {"factor", "fwd_ret"}
    if not required.issubset(set(group.columns)):
        return float("nan")
    local = group[["factor", "fwd_ret"]].dropna()
    if len(local) < 5:
        return float("nan")
    if local["factor"].nunique() < 2 or local["fwd_ret"].nunique() < 2:
        return float("nan")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return float(local["factor"].corr(local["fwd_ret"], method=method))


def compute_ic_series(factor_df: pd.DataFrame, ret_df: pd.DataFrame) -> pd.Series:
    merged = _merge_factor_return(factor_df, ret_df)
    return merged.groupby("datetime").apply(lambda d: _safe_corr(d, method="pearson"))


def compute_rankic_series(factor_df: pd.DataFrame, ret_df: pd.DataFrame) -> pd.Series:
    merged = _merge_factor_return(factor_df, ret_df)
    return merged.groupby("datetime").apply(lambda d: _safe_corr(d, method="spearman"))


def compute_icir(ic_series: pd.Series) -> float:
    ic_series = ic_series.dropna()
    if ic_series.empty:
        return 0.0
    std = float(ic_series.std())
    if np.isnan(std) or np.isclose(std, 0.0):
        return 0.0
    return float(ic_series.mean() / std)


def summarize_ic_metrics(factor_df: pd.DataFrame, panel: pd.DataFrame) -> tuple[float, float, float]:
    ret_df = compute_forward_return(panel, horizon=1)
    ic_series = compute_ic_series(factor_df, ret_df)
    rankic_series = compute_rankic_series(factor_df, ret_df)
    ic = float(ic_series.dropna().mean()) if not ic_series.dropna().empty else 0.0
    rankic = float(rankic_series.dropna().mean()) if not rankic_series.dropna().empty else 0.0
    icir = compute_icir(ic_series)
    return ic, rankic, icir


def compute_time_split_cv_metrics(
    factor_df: pd.DataFrame,
    panel: pd.DataFrame,
    splits: int = 4,
) -> list[dict[str, float]]:
    if splits < 2:
        return []

    merged = factor_df.merge(panel[["datetime", "symbol", "close"]], on=["datetime", "symbol"], how="inner")
    if merged.empty:
        return []

    unique_dates = np.array(sorted(pd.to_datetime(merged["datetime"]).dropna().unique()))
    if len(unique_dates) < splits:
        return []

    folds = np.array_split(unique_dates, splits)
    out: list[dict[str, float]] = []

    for idx, fold_dates in enumerate(folds, start=1):
        if len(fold_dates) == 0:
            continue
        fold_panel = panel[panel["datetime"].isin(fold_dates)]
        fold_factor = factor_df[factor_df["datetime"].isin(fold_dates)]
        if fold_panel.empty or fold_factor.empty:
            continue

        ic, rankic, icir = summarize_ic_metrics(fold_factor, fold_panel)
        out.append(
            {
                "fold": float(idx),
                "ic": float(ic),
                "rankic": float(rankic),
                "icir": float(icir),
            }
        )

    return out
