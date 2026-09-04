"""
Hammer-in-downtrend screener for NSE stocks/indices.

Logic:
1. Downtrend confirmation: close is below its N-day SMA (default 20),
   or the last M candles show lower highs / lower lows.
2. Hammer pattern on the latest candle:
   - small real body (<= body_pct of the day's range)
   - long lower wick (>= wick_ratio x body size)
   - small/no upper wick
   - closes in the upper portion of the range

Feed it a DataFrame with columns: Date, Open, High, Low, Close, Volume
(this is what nsepython / nselib historical calls return).
"""

import pandas as pd


def _coerce_numeric(value):
    if pd.isna(value):
        return float("nan")
    if isinstance(value, str):
        value = value.replace(",", "").replace("₹", "").strip()
    return pd.to_numeric(value, errors="coerce")


def is_hammer(row, body_pct=0.3, wick_ratio=2.0, upper_wick_max_pct=0.25):
    high = _coerce_numeric(row["High"])
    low = _coerce_numeric(row["Low"])
    open_price = _coerce_numeric(row["Open"])
    close_price = _coerce_numeric(row["Close"])

    rng = high - low
    if pd.isna(rng) or rng <= 0:
        return False
    body = abs(close_price - open_price)
    body_top = max(open_price, close_price)
    body_bottom = min(open_price, close_price)
    lower_wick = body_bottom - low
    upper_wick = high - body_top

    small_body = body <= body_pct * rng
    long_lower_wick = lower_wick >= wick_ratio * max(body, 1e-9)
    small_upper_wick = upper_wick <= upper_wick_max_pct * rng

    return bool(small_body and long_lower_wick and small_upper_wick)


def is_downtrend(df, lookback=10, sma_period=20):
    """
    True if the latest close is below its SMA and the last `lookback`
    sessions show a net decline (simple, robust check — not just one SMA test).
    """
    if len(df) < max(lookback, sma_period) + 1:
        return False
    closes = pd.to_numeric(
        df["Close"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    if closes.dropna().empty:
        return False
    sma = closes.rolling(sma_period).mean().iloc[-1]
    below_sma = closes.iloc[-1] < sma
    net_decline = closes.iloc[-1] < closes.iloc[-lookback]
    return bool(below_sma and net_decline)


def screen_hammer_in_downtrend(price_data: dict, **kwargs):
    """
    price_data: {symbol: DataFrame} with columns Date, Open, High, Low, Close, Volume,
                sorted ascending by date.
    Returns a list of symbols matching downtrend + hammer on the latest candle,
    with a volume-confirmation flag.
    """
    hits = []
    for symbol, df in price_data.items():
        if df is None or df.empty:
            continue

        if "Date" in df.columns:
            df = df.copy()
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(",", "", regex=False),
                    errors="coerce",
                )

        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        if len(df) < 25:
            continue

        latest = df.iloc[-1]
        if not is_downtrend(df):
            continue
        if not is_hammer(latest, **kwargs):
            continue

        avg_vol_20 = df["Volume"].iloc[-21:-1].mean() if "Volume" in df else None
        vol_confirmed = (
            avg_vol_20 is not None and latest.get("Volume", 0) > avg_vol_20
        )

        hits.append(
            {
                "symbol": symbol,
                "date": latest["Date"],
                "close": latest["Close"],
                "low": latest["Low"],
                "high": latest["High"],
                "volume_confirmed": vol_confirmed,
            }
        )
    return pd.DataFrame(hits)


# --- Example usage with nsepython / nselib ---
#
# from nselib import capital_market
# import pandas as pd
#
# symbols = ["RELIANCE", "TCS", "HDFCBANK", ...]  # or full NIFTY 500 list
# price_data = {}
# for sym in symbols:
#     hist = capital_market.price_volume_and_deliverable_position_data(
#         symbol=sym, from_date="01-08-2026", to_date="04-09-2026"
#     )
#     hist = hist.rename(columns={
#         "OpenPrice": "Open", "HighPrice": "High",
#         "LowPrice": "Low", "ClosePrice": "Close",
#         "TotalTradedQuantity": "Volume", "Date": "Date"
#     })
#     hist["Date"] = pd.to_datetime(hist["Date"])
#     price_data[sym] = hist.sort_values("Date")
#
# result = screen_hammer_in_downtrend(price_data)
# print(result)