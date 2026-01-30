from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import Ridge
from statsmodels.tsa.arima.model import ARIMA
from tensorflow import keras

from .market import business_days_after
from .metrics import rmse, mape


@dataclass
class Scores:
    rmse: float
    mape: float


@dataclass
class ModelResult:
    name: str
    scores: Scores
    forecast: pd.Series


def _make_supervised(series: pd.Series) -> pd.DataFrame:
    s = series.copy()
    df = pd.DataFrame({"y": s})
    for lag in [1, 2, 3, 5, 10, 21]:
        df[f"lag_{lag}"] = s.shift(lag)
    for win in [5, 10, 21]:
        df[f"roll_mean_{win}"] = s.shift(1).rolling(win).mean()
        df[f"roll_std_{win}"] = s.shift(1).rolling(win).std()
    df["dow"] = s.index.dayofweek
    df["month"] = s.index.month
    df["target"] = s.shift(-1)
    return df.dropna()


def ridge_forecast(series: pd.Series, horizon: int, test_size: int = 60) -> Tuple[Scores, pd.Series]:
    df = _make_supervised(series)
    if len(df) <= test_size + 30:
        test_size = max(30, int(len(df) * 0.2))

    train = df.iloc[:-test_size]
    test = df.iloc[-test_size:]

    X_train = train.drop(columns=["target", "y"])
    y_train = train["target"].values
    X_test = test.drop(columns=["target", "y"])
    y_test = test["target"].values

    model = Ridge(alpha=1.0, random_state=0)
    model.fit(X_train, y_train)

    pred_test = model.predict(X_test)
    sc = Scores(rmse=rmse(y_test, pred_test), mape=mape(y_test, pred_test))

    s_hist = series.copy()
    future_idx = business_days_after(s_hist.index[-1], horizon)
    preds = []
    for dt in future_idx:
        row = {}
        for lag in [1, 2, 3, 5, 10, 21]:
            row[f"lag_{lag}"] = float(s_hist.iloc[-lag])
        for win in [5, 10, 21]:
            w = s_hist.iloc[-win:]
            row[f"roll_mean_{win}"] = float(w.mean())
            row[f"roll_std_{win}"] = float(w.std(ddof=1)) if len(w) > 1 else 0.0
        row["dow"] = int(pd.Timestamp(dt).dayofweek)
        row["month"] = int(pd.Timestamp(dt).month)

        y_next = float(model.predict(pd.DataFrame([row]))[0])
        preds.append(y_next)
        s_hist.loc[dt] = y_next

    forecast = pd.Series(preds, index=future_idx, name="forecast")
    return sc, forecast


def arima_forecast(series: pd.Series, horizon: int, test_size: int = 60) -> Tuple[Scores, pd.Series]:
    y = series.astype(float)
    if len(y) <= test_size + 30:
        test_size = max(30, int(len(y) * 0.2))

    train = y.iloc[:-test_size]
    test = y.iloc[-test_size:]

    candidates = [(1, 1, 0), (1, 1, 1), (2, 1, 1), (2, 1, 2)]
    best = None

    warnings.filterwarnings("ignore")
    for order in candidates:
        try:
            fit = ARIMA(train, order=order, enforce_stationarity=False, enforce_invertibility=False).fit()
            pred = fit.forecast(steps=len(test))
            sc = Scores(rmse=rmse(test.values, pred.values), mape=mape(test.values, pred.values))
            key = (sc.rmse, sc.mape)
            if best is None or key < (best[0].rmse, best[0].mape):
                best = (sc, order)
        except Exception:
            continue

    if best is None:
        pred_test = np.repeat(float(train.iloc[-1]), len(test))
        sc = Scores(rmse=rmse(test.values, pred_test), mape=mape(test.values, pred_test))
        future_idx = business_days_after(y.index[-1], horizon)
        forecast = pd.Series(np.repeat(float(y.iloc[-1]), horizon), index=future_idx, name="forecast")
        return sc, forecast

    sc_best, order_best = best
    fit = ARIMA(y, order=order_best, enforce_stationarity=False, enforce_invertibility=False).fit()
    future = fit.forecast(steps=horizon)
    future_idx = business_days_after(y.index[-1], horizon)
    forecast = pd.Series(future.values, index=future_idx, name="forecast")
    return sc_best, forecast


def _set_seeds(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _make_windows(arr: np.ndarray, lookback: int):
    X, y = [], []
    for i in range(lookback, len(arr)):
        X.append(arr[i - lookback:i])
        y.append(arr[i])
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    return X[..., None], y


def gru_forecast(series: pd.Series, horizon: int, test_size: int = 60, lookback: int = 30) -> Tuple[Scores, pd.Series]:
    _set_seeds(42)
    y = series.astype(float)

    if len(y) <= (test_size + lookback + 10):
        test_size = max(30, int(len(y) * 0.2))

    arr = y.values.astype(np.float32)
    minv = float(arr.min())
    maxv = float(arr.max())
    scale = (maxv - minv) if (maxv - minv) > 1e-9 else 1.0
    scaled = (arr - minv) / scale

    X, yy = _make_windows(scaled, lookback=lookback)
    split = len(yy) - test_size
    X_train, y_train = X[:split], yy[:split]
    X_test, y_test = X[split:], yy[split:]

    model = keras.Sequential([
        keras.layers.Input(shape=(lookback, 1)),
        keras.layers.GRU(32, activation="tanh"),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    model.fit(
        X_train, y_train,
        epochs=15,
        batch_size=32,
        verbose=0,
        validation_split=0.1,
        callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
    )

    pred_test = model.predict(X_test, verbose=0).reshape(-1)
    y_test_un = y_test * scale + minv
    pred_test_un = pred_test * scale + minv
    sc = Scores(rmse=rmse(y_test_un, pred_test_un), mape=mape(y_test_un, pred_test_un))

    last_window = scaled[-lookback:].astype(np.float32).reshape(1, lookback, 1)
    preds_scaled = []
    for _ in range(horizon):
        p = float(model.predict(last_window, verbose=0).reshape(-1)[0])
        preds_scaled.append(p)
        last_window = np.concatenate([last_window[:, 1:, :], np.array([[[p]]], dtype=np.float32)], axis=1)

    preds = np.array(preds_scaled) * scale + minv
    future_idx = business_days_after(y.index[-1], horizon)
    forecast = pd.Series(preds, index=future_idx, name="forecast")
    return sc, forecast


def pick_best(series: pd.Series, horizon: int) -> ModelResult:
    results: List[ModelResult] = []

    sc1, fc1 = ridge_forecast(series, horizon=horizon)
    results.append(ModelResult("Ridge (lags)", sc1, fc1))

    sc2, fc2 = arima_forecast(series, horizon=horizon)
    results.append(ModelResult("ARIMA", sc2, fc2))

    sc3, fc3 = gru_forecast(series, horizon=horizon)
    results.append(ModelResult("GRU", sc3, fc3))

    results.sort(key=lambda r: (r.scores.rmse, r.scores.mape))
    return results[0]
