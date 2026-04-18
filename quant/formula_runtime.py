from __future__ import annotations

import ast
import math
from typing import Callable

import numpy as np
import pandas as pd


def rank(x: pd.Series) -> pd.Series:
    return x.rank(pct=True)


def ts_mean(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).mean()


def ts_std(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).std()


def ts_sum(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).sum()


def ts_min(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).min()


def ts_max(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).max()


def ts_delta(x: pd.Series, n: int) -> pd.Series:
    return x.diff(n)


def ts_delay(x: pd.Series, n: int) -> pd.Series:
    return x.shift(n)


def ts_corr(x: pd.Series, y: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).corr(y)


def ts_cov(x: pd.Series, y: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).cov(y)


def ts_quantile(x: pd.Series, n: int, q: float) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).quantile(q)


def ts_rank(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).rank(pct=True)


def ts_argmin(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).apply(np.argmin, raw=True)


def ts_argmax(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=max(1, n // 2)).apply(np.argmax, raw=True)


def scale(x: pd.Series) -> pd.Series:
    return x / (x.abs().sum() + 1e-12)


def sign(x: pd.Series) -> pd.Series:
    return np.sign(x)


_ALLOWED_FIELDS = {"open", "high", "low", "close", "volume"}
_ALLOWED_FUNCS: dict[str, Callable] = {
    "rank": rank,
    "ts_mean": ts_mean,
    "ts_std": ts_std,
    "ts_sum": ts_sum,
    "ts_min": ts_min,
    "ts_max": ts_max,
    "ts_delta": ts_delta,
    "ts_delay": ts_delay,
    "ts_corr": ts_corr,
    "ts_cov": ts_cov,
    "ts_quantile": ts_quantile,
    "ts_rank": ts_rank,
    "ts_argmin": ts_argmin,
    "ts_argmax": ts_argmax,
    "scale": scale,
    "sign": sign,
    "abs": abs,
    "log": np.log,
    "sqrt": np.sqrt,
}


class UnsafeFormulaError(ValueError):
    pass


def _validate_ast(tree: ast.AST) -> None:
    banned = (ast.Attribute, ast.Subscript, ast.Import, ast.ImportFrom, ast.Lambda, ast.Dict, ast.ListComp, ast.SetComp)
    for node in ast.walk(tree):
        if isinstance(node, banned):
            raise UnsafeFormulaError(f"Forbidden node: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise UnsafeFormulaError("Dunder names are forbidden")
            if node.id not in _ALLOWED_FIELDS and node.id not in _ALLOWED_FUNCS:
                raise UnsafeFormulaError(f"Unknown symbol: {node.id}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
                raise UnsafeFormulaError("Only whitelisted functions are allowed")


def eval_formula(formula: str, panel: pd.DataFrame) -> pd.DataFrame:
    required_cols = {"datetime", "symbol"}.union(_ALLOWED_FIELDS)
    missing = required_cols.difference(panel.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")

    tree = ast.parse(formula, mode="eval")
    _validate_ast(tree)

    results: list[pd.DataFrame] = []
    for symbol, sdf in panel.groupby("symbol"):
        local = {name: sdf[name].astype(float) for name in _ALLOWED_FIELDS}
        local.update(_ALLOWED_FUNCS)
        values = eval(compile(tree, filename="<formula>", mode="eval"), {"__builtins__": {}}, local)
        out = pd.DataFrame(
            {
                "datetime": sdf["datetime"].values,
                "symbol": symbol,
                "factor": np.asarray(values, dtype=float),
            }
        )
        results.append(out)

    return pd.concat(results, ignore_index=True)
