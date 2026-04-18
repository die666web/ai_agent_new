from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ["datetime", "symbol", "open", "high", "low", "close", "volume"]

_COLUMN_ALIASES = {
    "TRADE_DATE": "datetime",
    "DATE": "datetime",
    "trading_date": "datetime",
    "SECURITY_CODE": "symbol",
    "TICKER": "symbol",
    "OPEN_PRICE": "open",
    "HIGH_PRICE": "high",
    "LOW_PRICE": "low",
    "CLOSE_PRICE": "close",
    "TOTAL_VOLUME": "volume",
    "VOLUME": "volume",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map: dict[str, str] = {}
    for col in df.columns:
        if col in REQUIRED_COLUMNS:
            rename_map[col] = col
            continue
        mapped = _COLUMN_ALIASES.get(str(col).strip())
        if mapped:
            rename_map[col] = mapped
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def load_ohlcv_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"OHLCV file not found: {path}")

    # Handle both CSV and Excel formats
    if p.suffix.lower() == '.xlsx':
        df = pd.read_excel(p)
    else:
        df = pd.read_csv(p, encoding='utf-8')
    df = _normalize_columns(df)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    # Source files may use dd/mm/yyyy format; let pandas infer with dayfirst support.
    df["datetime"] = pd.to_datetime(df["datetime"], dayfirst=True, errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["datetime", "symbol", "close"]).sort_values(["symbol", "datetime"])
