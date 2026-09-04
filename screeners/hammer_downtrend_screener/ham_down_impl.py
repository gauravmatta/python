"""
Runner for the Hammer-in-Downtrend screener on NSE F&O stocks.

Timeframe : 15-minute candles (last 5 trading days via yfinance)
Data      : yfinance (.NS suffix) for equity; nselib for options
F&O list  : fetched dynamically from nselib.capital_market.fno_equity_list()

Output    : Matching stocks + their nearest-expiry ATM CE/PE option details.
"""

import os
import sys
import time
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

if __package__ in (None, ""):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

try:
    from screeners.hammer_downtrend_screener import screen_hammer_in_downtrend
except ModuleNotFoundError:
    try:
        from hammer_downtrend_screener.hammer_downtrend_screener import screen_hammer_in_downtrend
    except ModuleNotFoundError:
        from hammer_downtrend_screener import screen_hammer_in_downtrend


# ---------------------------------------------------------------------------
# F&O symbol list
# ---------------------------------------------------------------------------

def _get_fno_symbols() -> list[str]:
    try:
        from nselib import capital_market
        df = capital_market.fno_equity_list()
        if df is not None and not df.empty and "symbol" in df.columns:
            return df["symbol"].dropna().str.strip().tolist()
    except Exception:
        pass
    return [
        "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
        "BAJAJ-AUTO", "BAJAJFINSV", "BAJFINANCE", "BHARTIARTL", "BPCL",
        "BRITANNIA", "CIPLA", "COALINDIA", "DIVISLAB", "DRREDDY",
        "EICHERMOT", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE",
        "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK",
        "INFY", "ITC", "JSWSTEEL", "KOTAKBANK", "LT",
        "M&M", "MARUTI", "NESTLEIND", "NTPC", "ONGC",
        "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN",
        "SUNPHARMA", "TATACONSUM", "TATAMOTORS", "TATASTEEL", "TCS",
        "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO",
    ]


# ---------------------------------------------------------------------------
# 15-min price data via yfinance
# ---------------------------------------------------------------------------

def _fetch_15min(symbol: str) -> pd.DataFrame | None:
    try:
        df = yf.download(symbol + ".NS", period="5d", interval="15m",
                         progress=False, auto_adjust=True)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename_axis("Date").reset_index()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna()
        return df.sort_values("Date").reset_index(drop=True)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# ATM options lookup via nselib
# ---------------------------------------------------------------------------

def _get_atm_options(symbol: str, spot: float) -> dict:
    """
    Return ATM CE and PE option details (nearest expiry) for the given symbol.
    Keys: ce_strike, ce_ltp, ce_oi, ce_chg_oi, pe_strike, pe_ltp, pe_oi, pe_chg_oi, expiry
    Returns an empty dict on any failure.
    """
    from nselib import derivatives

    today = date.today()
    from_dt = (today - timedelta(days=5)).strftime("%d-%m-%Y")
    to_dt = today.strftime("%d-%m-%Y")
    # nselib requires from_date < to_date strictly
    if from_dt == to_dt:
        from_dt = (today - timedelta(days=6)).strftime("%d-%m-%Y")

    result: dict = {}
    try:
        ce_df = derivatives.option_price_volume_data(
            symbol=symbol, instrument="OPTSTK", option_type="CE",
            from_date=from_dt, to_date=to_dt
        )
        pe_df = derivatives.option_price_volume_data(
            symbol=symbol, instrument="OPTSTK", option_type="PE",
            from_date=from_dt, to_date=to_dt
        )
    except Exception:
        return result

    for df in (ce_df, pe_df):
        if df is None or df.empty:
            return result

    # keep only the latest timestamp
    ce_df = ce_df[ce_df["TIMESTAMP"] == ce_df["TIMESTAMP"].max()].copy()
    pe_df = pe_df[pe_df["TIMESTAMP"] == pe_df["TIMESTAMP"].max()].copy()

    # nearest expiry (parse dates for correct chronological sort)
    def nearest_expiry(df: pd.DataFrame) -> str:
        expiries = pd.to_datetime(df["EXPIRY_DT"], format="%d-%b-%Y", errors="coerce")
        future = expiries[expiries >= pd.Timestamp(today)]
        if future.empty:
            return expiries.sort_values().iloc[-1].strftime("%d-%b-%Y")
        return future.min().strftime("%d-%b-%Y")

    expiry = nearest_expiry(ce_df)

    ce_near = ce_df[ce_df["EXPIRY_DT"] == expiry].copy()
    pe_near = pe_df[pe_df["EXPIRY_DT"] == expiry].copy()

    if ce_near.empty or pe_near.empty:
        return result

    # ATM = strike closest to spot
    ce_atm = ce_near.iloc[(ce_near["STRIKE_PRICE"] - spot).abs().argsort()].iloc[0]
    pe_atm = pe_near.iloc[(pe_near["STRIKE_PRICE"] - spot).abs().argsort()].iloc[0]

    result = {
        "expiry":    expiry,
        "ce_strike": ce_atm["STRIKE_PRICE"],
        "ce_ltp":    ce_atm["LAST_TRADED_PRICE"],
        "ce_oi":     int(ce_atm["OPEN_INT"]),
        "ce_chg_oi": int(ce_atm["CHANGE_IN_OI"]),
        "pe_strike": pe_atm["STRIKE_PRICE"],
        "pe_ltp":    pe_atm["LAST_TRADED_PRICE"],
        "pe_oi":     int(pe_atm["OPEN_INT"]),
        "pe_chg_oi": int(pe_atm["CHANGE_IN_OI"]),
    }
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    symbols = _get_fno_symbols()
    print("Hammer-in-Downtrend Screener  |  F&O Stocks  |  15-min timeframe")
    print(f"F&O universe: {len(symbols)} symbols\n")

    # --- Step 1: fetch 15-min price data ---
    price_data: dict[str, pd.DataFrame] = {}
    failed: list[str] = []

    for i, sym in enumerate(symbols, 1):
        df = _fetch_15min(sym)
        if df is not None and len(df) >= 25:
            price_data[sym] = df
        else:
            failed.append(sym)
        if i % 25 == 0:
            print(f"  Price data: {i}/{len(symbols)} done — {len(price_data)} loaded")
        time.sleep(0.2)

    print(f"\nPrice data ready: {len(price_data)} stocks loaded, {len(failed)} skipped.\n")

    # --- Step 2: run hammer + downtrend screener ---
    result = screen_hammer_in_downtrend(price_data)

    sep = "=" * 80
    if result.empty:
        print(sep)
        print("  No hammer-in-downtrend patterns found on the 15-min timeframe.")
        print(sep)
        if failed:
            print(f"\nSkipped ({len(failed)}): {', '.join(failed[:20])}"
                  + (" ..." if len(failed) > 20 else ""))
        return

    print(sep)
    print(f"  HAMMER IN DOWNTREND  |  15-min  |  {len(result)} match(es)")
    print(sep)

    # --- Step 3: fetch ATM options for each match ---
    print("  Fetching ATM options for matching stocks ...\n")
    rows = []
    for _, row in result.iterrows():
        sym   = row["symbol"]
        spot  = float(row["close"])
        candle_time = pd.Timestamp(row["date"]).strftime("%Y-%m-%d %H:%M")
        vol_ok = "YES" if row["volume_confirmed"] else "no"

        opts = _get_atm_options(sym, spot)
        time.sleep(0.4)

        rows.append({
            "Symbol":      sym,
            "Candle Time": candle_time,
            "Spot":        f"{spot:.2f}",
            "Vol OK":      vol_ok,
            "Expiry":      opts.get("expiry", "—"),
            "CE Strike":   opts.get("ce_strike", "—"),
            "CE LTP":      f"{opts['ce_ltp']:.2f}" if "ce_ltp" in opts else "—",
            "CE OI":       opts.get("ce_oi", "—"),
            "CE ΔOI":      opts.get("ce_chg_oi", "—"),
            "PE Strike":   opts.get("pe_strike", "—"),
            "PE LTP":      f"{opts['pe_ltp']:.2f}" if "pe_ltp" in opts else "—",
            "PE OI":       opts.get("pe_oi", "—"),
            "PE ΔOI":      opts.get("pe_chg_oi", "—"),
        })

    display = pd.DataFrame(rows)
    print(display.to_string(index=False))
    print(sep)
    confirmed = result["volume_confirmed"].sum()
    print(f"  Volume-confirmed signals: {confirmed}/{len(result)}")
    print(sep)

    if failed:
        print(f"\nSkipped ({len(failed)}): {', '.join(failed[:20])}"
              + (" ..." if len(failed) > 20 else ""))


if __name__ == "__main__":
    main()
