from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from typing import List

from .forecasting import Scores

LOG_PATH = os.path.join("logs", "logs.csv")


def ensure_header(path: str = LOG_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "timestamp_utc",
            "user_id",
            "ticker",
            "amount",
            "best_model",
            "rmse",
            "mape",
            "profit",
            "buy_days",
            "sell_days",
        ])


def append_row(
        user_id: int,
        ticker: str,
        amount: float,
        best_model: str,
        scores: Scores,
        profit: float,
        buy_days: List[str],
        sell_days: List[str],
        path: str = LOG_PATH,
) -> None:
    ensure_header(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            user_id,
            ticker,
            f"{amount:.2f}",
            best_model,
            f"{scores.rmse:.6f}",
            f"{scores.mape:.6f}",
            f"{profit:.2f}",
            "|".join(buy_days),
            "|".join(sell_days),
        ])
