from __future__ import annotations

import io

import matplotlib.pyplot as plt
import pandas as pd


def build_plot(history: pd.Series, forecast: pd.Series) -> bytes:
    hist = history.copy()
    if len(hist) > 220:
        hist = hist.iloc[-220:]

    plt.figure(figsize=(10, 5))
    plt.plot(hist.index, hist.values, label="История")
    plt.plot(forecast.index, forecast.values, label="Прогноз")
    plt.title("Прогноз цены акции")
    plt.xlabel("Дата")
    plt.ylabel("Цена")
    plt.legend()
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140)
    plt.close()
    buf.seek(0)
    return buf.read()
