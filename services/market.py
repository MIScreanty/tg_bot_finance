from __future__ import annotations

import pandas as pd
from yahooquery import Ticker as YQTicker


def load_close_series(ticker: str, period: str = "2y") -> pd.Series:
    t = YQTicker(ticker)
    df = t.history(period=period, interval="1d")

    if df is None or df.empty:
        raise ValueError("Не удалось загрузить данные (пустой ответ от Yahoo Finance).")

    # yahooquery history is often indexed by (symbol, date) or by date only
    df = df.reset_index()

    # Ensure we have date column
    if "date" not in df.columns:
        raise ValueError("Неожиданный формат данных Yahoo (нет колонки date).")

    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce").dt.tz_convert(None)
    df = df.dropna(subset=["date"]).sort_values("date").set_index("date")

    if "symbol" in df.columns:
        if (df["symbol"] == ticker).any():
            df = df[df["symbol"] == ticker]
        else:
            # fallback: first available symbol
            df = df[df["symbol"] == df["symbol"].iloc[0]]

    close_col = "close" if "close" in df.columns else ("Close" if "Close" in df.columns else None)
    if close_col is None:
        raise ValueError("Неожиданный формат данных Yahoo (нет close/Close).")

    s = df[close_col].dropna().astype("float64")
    if len(s) < 120:
        raise ValueError("Слишком мало данных для обучения моделей (нужно хотя бы ~120 дней).")

    s.name = "Close"
    return s



def business_days_after(last_date: pd.Timestamp, steps: int) -> pd.DatetimeIndex:
    last_date = pd.Timestamp(last_date).normalize()
    return pd.bdate_range(last_date + pd.offsets.BDay(1), periods=steps)
