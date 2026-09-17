"""
Runner for the Hammer-in-Downtrend screener on NSE F&O stocks and indices.

Timeframe : 15-minute candles (last 5 trading days via yfinance)
Data      : yfinance (.NS suffix) for equity, ^ prefix for indices; nselib for options
F&O list  : fetched dynamically from nselib.capital_market.fno_equity_list()
            + nselib.capital_market.fno_index_list()

Output    : Matching stocks/indices + trade levels + nearest-expiry ATM CE/PE options.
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


# yfinance tickers for F&O index symbols (confirmed to have 15-min data)
_INDEX_TICKER_MAP: dict[str, str] = {
    "NIFTY":      "^NSEI",
    "BANKNIFTY":  "^NSEBANK",
    "FINNIFTY":   "^CNXFIN",
    "MIDCPNIFTY": "^NSMIDCP",
}


# ---------------------------------------------------------------------------
# F&O symbol list
# ---------------------------------------------------------------------------

def _get_fno_symbols() -> list[str]:
    symbols: list[str] = []
    try:
        from nselib import capital_market
        eq_df = capital_market.fno_equity_list()
        if eq_df is not None and not eq_df.empty and "symbol" in eq_df.columns:
            symbols = eq_df["symbol"].dropna().str.strip().tolist()
    except Exception:
        pass
    if not symbols:
        symbols = [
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

    try:
        from nselib import capital_market
        idx_df = capital_market.fno_index_list()
        if idx_df is not None and not idx_df.empty and "symbol" in idx_df.columns:
            idx_syms = idx_df["symbol"].dropna().str.strip().tolist()
            symbols += [s for s in idx_syms if s in _INDEX_TICKER_MAP]
    except Exception:
        pass

    return symbols


# ---------------------------------------------------------------------------
# 15-min price data via yfinance
# ---------------------------------------------------------------------------

def _fetch_15min(symbol: str) -> pd.DataFrame | None:
    try:
        yf_ticker = _INDEX_TICKER_MAP.get(symbol, symbol + ".NS")
        df = yf.download(yf_ticker, period="5d", interval="15m",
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
# Trade level calculator
# ---------------------------------------------------------------------------

def _trade_levels(hammer_high: float, hammer_low: float,
                  df: pd.DataFrame, rr1: float = 1.5, rr2: float = 2.0) -> dict:
    """
    Compute buy price, stop loss, targets, and nearest resistance.

    Buy  = 0.1% above hammer high  (breakout entry)
    SL   = 0.1% below hammer low   (invalidation)
    T1   = buy + rr1 × risk
    T2   = buy + rr2 × risk
    Resistance = highest high in the last 20 candles (excluding current)
    """
    buf   = 0.001
    buy   = round(hammer_high * (1 + buf), 2)
    sl    = round(hammer_low  * (1 - buf), 2)
    risk  = round(buy - sl, 2)
    t1    = round(buy + rr1 * risk, 2)
    t2    = round(buy + rr2 * risk, 2)

    # nearest resistance: highest high in the prior 20 candles
    recent_highs = pd.to_numeric(df["High"].iloc[-21:-1], errors="coerce")
    resistance   = round(float(recent_highs.max()), 2) if not recent_highs.empty else None

    return {
        "buy":        buy,
        "sl":         sl,
        "risk":       risk,
        "t1":         t1,
        "t2":         t2,
        "resistance": resistance,
    }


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

    instrument = "OPTIDX" if symbol in _INDEX_TICKER_MAP else "OPTSTK"
    result: dict = {}
    try:
        ce_df = derivatives.option_price_volume_data(
            symbol=symbol, instrument=instrument, option_type="CE",
            from_date=from_dt, to_date=to_dt
        )
        pe_df = derivatives.option_price_volume_data(
            symbol=symbol, instrument=instrument, option_type="PE",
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
    print("Hammer-in-Downtrend Screener  |  F&O Stocks + Indices  |  15-min timeframe")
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

    # --- Step 3: enrich each match with trade levels + ATM options ---
    print("  Computing trade levels and fetching ATM options ...\n")

    for idx, (_, row) in enumerate(result.iterrows(), 1):
        sym         = row["symbol"]
        spot        = float(row["close"])
        h_high      = float(row["high"])
        h_low       = float(row["low"])
        candle_time = pd.Timestamp(row["date"]).strftime("%Y-%m-%d %H:%M")
        vol_tag     = "YES (volume confirmed)" if row["volume_confirmed"] else "no"

        levels = _trade_levels(h_high, h_low, price_data[sym])
        opts   = _get_atm_options(sym, spot)
        time.sleep(0.4)

        bar = "─" * 60
        print(f"[{idx}]  {sym}   {candle_time}   Vol: {vol_tag}")
        print(f"  {bar}")

        # --- stock trade levels ---
        res_note = (f"  (resistance at {levels['resistance']:.2f})"
                    if levels["resistance"] else "")
        print(f"  {'Spot':<10}: {spot:.2f}")
        print(f"  {'Buy above':<10}: {levels['buy']:.2f}   ← enter on breakout above hammer high")
        print(f"  {'Stop Loss':<10}: {levels['sl']:.2f}   ← exit if price falls below hammer low")
        print(f"  {'Risk/share':<10}: {levels['risk']:.2f}")
        print(f"  {'Target 1':<10}: {levels['t1']:.2f}   (+{levels['risk']*1.5:.2f} | 1.5:1 R:R)")
        print(f"  {'Target 2':<10}: {levels['t2']:.2f}   (+{levels['risk']*2.0:.2f} | 2.0:1 R:R){res_note}")

        # --- options ---
        if opts:
            exp = opts["expiry"]
            print(f"  {bar}")
            print(f"  Options  (Expiry: {exp})")
            print(f"  {'CE ' + str(int(opts['ce_strike'])):<10}  "
                  f"LTP: {opts['ce_ltp']:>7.2f}  "
                  f"OI: {opts['ce_oi']:>10,}  "
                  f"ΔOI: {opts['ce_chg_oi']:>+10,}")
            print(f"  {'PE ' + str(int(opts['pe_strike'])):<10}  "
                  f"LTP: {opts['pe_ltp']:>7.2f}  "
                  f"OI: {opts['pe_oi']:>10,}  "
                  f"ΔOI: {opts['pe_chg_oi']:>+10,}")
            # CE trade levels (approximate: buy CE LTP, SL = 50% of CE LTP)
            ce_buy = opts["ce_ltp"]
            ce_sl  = round(ce_buy * 0.50, 2)
            ce_t1  = round(ce_buy + (levels["risk"] * 1.5 * 0.5), 2)   # delta ≈ 0.5 for ATM
            ce_t2  = round(ce_buy + (levels["risk"] * 2.0 * 0.5), 2)
            print(f"  CE trade: Buy {ce_buy:.2f}  |  SL {ce_sl:.2f}  |  T1 {ce_t1:.2f}  |  T2 {ce_t2:.2f}")
        else:
            print(f"  Options  : data unavailable")

        print(f"  {sep}\n")

    confirmed = result["volume_confirmed"].sum()
    print(f"Volume-confirmed signals: {confirmed}/{len(result)}")

    if failed:
        print(f"\nSkipped ({len(failed)}): {', '.join(failed[:20])}"
              + (" ..." if len(failed) > 20 else ""))


if __name__ == "__main__":
    main()
