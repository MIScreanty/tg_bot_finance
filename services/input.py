from __future__ import annotations

import re
from typing import Tuple


def parse_user_input(text: str) -> Tuple[str, float]:
    t = (text or "").strip()
    t = re.sub(r"[,\t;:]+", " ", t)
    parts = [p for p in t.split(" ") if p]
    if len(parts) != 2:
        raise ValueError("Введите *тикер* и *сумму* через пробел, например: `AAPL 10000`")
    ticker = parts[0].upper()
    if not re.fullmatch(r"[A-Z0-9\.\-]{1,10}", ticker):
        raise ValueError("Похоже, тикер введён некорректно. Пример: `AAPL` или `MSFT`.")
    try:
        amount = float(parts[1].replace(",", "."))
    except ValueError as e:
        raise ValueError("Сумма должна быть числом. Пример: `AAPL 10000`") from e
    if amount <= 0:
        raise ValueError("Сумма должна быть больше 0.")
    return ticker, amount
