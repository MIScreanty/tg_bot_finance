from __future__ import annotations

import os
import time

import dotenv
import pandas as pd
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters

from services.forecasting import pick_best
from services.input import parse_user_input
from services.insights import best_single_trade
from services.logbook import append_row
from services.market import load_close_series
from services.plotting import build_plot

dotenv.load_dotenv()
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
if not TOKEN:
    raise RuntimeError("Set TELEGRAM_BOT_TOKEN env var (see .env.example).")

FORECAST_DAYS = 30
HISTORY_PERIOD = "2y"

HELP_TEXT = (
    "Я прогнозирую цену акций на 30 ближайших *торговых* дней.\n\n"
    "Отправьте сообщение в формате:\n"
    "`TICKER сумма`\n"
    "Например: `AAPL 10000` или `MSFT 2500`\n\n"
    "Я:\n"
    "• загружу данные за последние 2 года\n"
    "• обучу 3 модели (ML, статистика, нейросеть)\n"
    "• выберу лучшую по RMSE/MAPE\n"
    "• построю прогноз + рекомендации buy/sell\n"
    "• посчитаю условную прибыль"
)


def _fmt_days(days, max_n: int = 6) -> str:
    if not days:
        return "—"
    out = [pd.Timestamp(d).date().isoformat() for d in days[:max_n]]
    more = f" …(+{len(days) - max_n})" if len(days) > max_n else ""
    return ", ".join(out) + more


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP_TEXT, parse_mode=ParseMode.MARKDOWN)


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP_TEXT, parse_mode=ParseMode.MARKDOWN)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    user_id = msg.from_user.id if msg and msg.from_user else 0

    try:
        ticker, amount = parse_user_input(msg.text or "")
    except ValueError as e:
        await msg.reply_text(str(e), parse_mode=ParseMode.MARKDOWN)
        return

    status = await msg.reply_text(f"Загружаю данные по {ticker}…")

    try:
        series = load_close_series(ticker, period=HISTORY_PERIOD)
    except Exception as e:
        await status.edit_text(f"Ошибка загрузки данных: {e}")
        return

    await status.edit_text("Обучаю модели и выбираю лучшую…")

    t0 = time.time()
    try:
        best = pick_best(series, horizon=FORECAST_DAYS)
    except Exception as e:
        await status.edit_text(f"Ошибка обучения/прогноза: {e}")
        return
    elapsed = time.time() - t0

    forecast = best.forecast

    trade = best_single_trade(forecast)

    if trade is None:
        buy_days, sell_days = [], []
        profit = 0.0
        trade_note = "По прогнозу нет выгодной сделки — входить не рекомендуется."
    else:
        buy_day, sell_day, buy_price, sell_price, pr = trade
        buy_days, sell_days = [buy_day], [sell_day]
        profit = amount * pr
        trade_note = (
            f"Сделка по прогнозу: купить по `{buy_price:.2f}`, продать по `{sell_price:.2f}` "
            f"(ожидаемо `{pr * 100:+.2f}%`)."
        )

    change_abs = float(forecast.iloc[-1] - series.iloc[-1])
    change_pct = float((forecast.iloc[-1] / series.iloc[-1] - 1.0) * 100.0)

    try:
        img = build_plot(series, forecast)
    except Exception as e:
        await status.edit_text(f"Ошибка построения графика: {e}")
        return

    try:
        append_row(
            user_id=user_id,
            ticker=ticker,
            amount=amount,
            best_model=best.name,
            scores=best.scores,
            profit=profit,
            buy_days=[pd.Timestamp(d).date().isoformat() for d in buy_days],
            sell_days=[pd.Timestamp(d).date().isoformat() for d in sell_days],
        )
    except Exception:
        pass

    caption = (
        f"*{ticker}* — лучшая модель: *{best.name}*\n"
        f"RMSE: `{best.scores.rmse:.4f}`  |  MAPE: `{best.scores.mape:.2f}%`\n"
        f"Время расчёта: `{elapsed:.1f}s`\n\n"
        f"Изменение цены к последнему дню (через {FORECAST_DAYS} торговых дней):\n"
        f"• Изменение, в валюте: `{change_abs:+.2f}`\n"
        f"• Изменение, в %: `{change_pct:+.2f}%`\n\n"
        f"*Рекомендации по прогнозу:*\n"
        f"• Покупать: {_fmt_days(buy_days)}\n"
        f"• Продавать: {_fmt_days(sell_days)}\n\n"
        f"*Условная прибыль* при сумме `{amount:.2f}`: `{profit:+.2f}`\n"
        f"{trade_note}\n\n"
    )

    await status.delete()
    await msg.reply_photo(photo=img, caption=caption, parse_mode=ParseMode.MARKDOWN)


def main() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    app = ApplicationBuilder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.run_polling(close_loop=False)


if __name__ == "__main__":
    main()
