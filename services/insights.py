from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def local_extrema_signals(forecast: pd.Series) -> Tuple[List[pd.Timestamp], List[pd.Timestamp]]:
    y = forecast.values.astype(float)
    idx = forecast.index

    if len(y) < 5:
        return [idx[0]], [idx[-1]]

    d = np.diff(y)
    s = np.sign(d)
    for i in range(1, len(s)):
        if s[i] == 0:
            s[i] = s[i - 1]

    buy_idx, sell_idx = [], []
    for i in range(1, len(s)):
        if s[i - 1] < 0 and s[i] > 0:
            buy_idx.append(i)
        if s[i - 1] > 0 and s[i] < 0:
            sell_idx.append(i)

    buy_days = [idx[i] for i in buy_idx]
    sell_days = [idx[i] for i in sell_idx]

    if not buy_days or not sell_days:
        buy_i = int(np.argmin(y))
        if buy_i >= len(y) - 1:
            buy_i = 0
        sell_i = buy_i + 1 + int(np.argmax(y[buy_i + 1:]))

        buy_days = [idx[buy_i]]
        sell_days = [idx[sell_i]]

    return buy_days, sell_days


def simulate_profit(forecast: pd.Series, amount: float, buy_days: List[pd.Timestamp],
                    sell_days: List[pd.Timestamp]) -> float:
    buy_set = set(pd.to_datetime(buy_days))
    sell_set = set(pd.to_datetime(sell_days))

    cash = float(amount)
    shares = 0.0

    for dt, price in forecast.items():
        p = float(price)
        if dt in buy_set and cash > 0 and p > 0:
            shares = cash / p
            cash = 0.0
        if dt in sell_set and shares > 0 and p > 0:
            cash = shares * p
            shares = 0.0

    last_price = float(forecast.iloc[-1])
    final_value = cash + shares * last_price
    return float(final_value - amount)


def best_single_trade(forecast: pd.Series):
    prices = forecast.values.astype(float)
    idx = forecast.index

    if len(prices) < 2:
        return None

    min_price = prices[0]
    min_i = 0

    best_profit_ratio = 0.0
    best_pair = None

    for j in range(1, len(prices)):
        p = prices[j]
        if min_price > 0:
            profit_ratio = p / min_price - 1.0
            if profit_ratio > best_profit_ratio:
                best_profit_ratio = profit_ratio
                best_pair = (min_i, j, min_price, p, best_profit_ratio)
        # обновляем минимум
        if p < min_price:
            min_price = p
            min_i = j

    if best_pair is None or best_profit_ratio <= 0:
        return None

    bi, sj, bp, sp, pr = best_pair
    return idx[bi], idx[sj], bp, sp, pr
