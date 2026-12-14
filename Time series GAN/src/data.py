#### preprocessing and data loading
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from zoneinfo import ZoneInfo
from config.hyperparameter import DEMO_MODE, TICKER, START_DATE, END_DATE, DROP_INCOMPLETE_TODAY,TRAIN_RATIO,VAL_RATIO


FEATURES = ["Open", "High", "Low", "Close", "Volume"]
CLOSE = FEATURES.index("Close")   # 3
MV_IDX = [0, 1, 2, 4]             # multi-view inputs: Open, High, Low, Volume


def make_demo_prices(n_days=2700, seed=0):
    """Simulated OHLCV series, used only when DEMO_MODE = True."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-02", periods=n_days)
    vol = 0.01 * np.exp(0.4 * np.sin(np.arange(n_days) / 120))
    rets = 0.0004 + vol * rng.standard_normal(n_days)
    close = 2000 * np.exp(np.cumsum(rets))
    prev_close = np.r_[close[0], close[:-1]]
    open_ = prev_close * np.exp(0.003 * rng.standard_normal(n_days))
    high = np.maximum(open_, close) * (1 + np.abs(0.004 * rng.standard_normal(n_days)))
    low = np.minimum(open_, close) * (1 - np.abs(0.004 * rng.standard_normal(n_days)))
    volume = 3.5e9 * np.exp(0.25 * rng.standard_normal(n_days))
    return pd.DataFrame({"Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": volume}, index=dates)


def load_prices():
    if DEMO_MODE:
        print("DEMO_MODE: using simulated prices, not real market data.")
        return make_demo_prices()

    end = END_DATE or (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(TICKER, start=START_DATE, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("No data downloaded. Check the ticker, dates and internet connection.")
    if isinstance(raw.columns, pd.MultiIndex):          # newer yfinance returns (Price, Ticker)
        raw.columns = raw.columns.get_level_values(0)
    df = raw[FEATURES].astype(float).copy()
    df["Volume"] = df["Volume"].replace(0, np.nan).ffill()   # log(volume) needs positive values
    df = df.dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)

    if DROP_INCOMPLETE_TODAY:
        now_ny = pd.Timestamp.now(tz=ZoneInfo("America/New_York"))
        market_closed = now_ny >= now_ny.normalize() + pd.Timedelta(hours=16, minutes=15)
        if df.index[-1].date() == now_ny.date() and not market_closed:
            print(f"Dropping today's incomplete bar ({df.index[-1].date()}): US market still open.")
            df = df.iloc[:-1]
    return df


df = load_prices()
n_rows = len(df)
n_train = int(n_rows * TRAIN_RATIO)
n_val = int(n_rows * VAL_RATIO)

print(f"{TICKER}: {n_rows} trading days, {df.index[0].date()} → {df.index[-1].date()}")
split_info = pd.DataFrame({
    "start": [df.index[0].date(), df.index[n_train].date(), df.index[n_train + n_val].date()],
    "end":   [df.index[n_train - 1].date(), df.index[n_train + n_val - 1].date(), df.index[-1].date()],
    "days":  [n_train, n_val, n_rows - n_train - n_val], #### n_rows - n_train - n_val = n_test
}, index=["train", "validation", "test"])
print(split_info)
print(df.tail())

fig, ax = plt.subplots(figsize=(14, 4.5))
ax.plot(df.index, df["Close"], color="black", lw=1)
ax.axvspan(df.index[n_train], df.index[n_train + n_val - 1], color="orange", alpha=0.15, label="validation")
ax.axvspan(df.index[n_train + n_val], df.index[-1], color="red", alpha=0.10, label="test")
ax.set_title(f"{TICKER} close price and data splits")
ax.set_ylabel("Price")
ax.legend()
plt.show()