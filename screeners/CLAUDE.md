# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the screener

```bash
# Activate the venv first
source .venv/bin/activate

# Run the full hammer-in-downtrend screener (F&O stocks, 15-min candles)
python -m hammer_downtrend_screener

# Or run ham_down_impl directly
python hammer_downtrend_screener/ham_down_impl.py
```

## Dependencies

Key packages (installed in `.venv`, Python 3.14):
- `yfinance` — fetches 15-min OHLCV data for NSE stocks (`.NS` suffix)
- `nselib` — fetches F&O equity list and options chain data from NSE
- `pandas`, `numpy`

## Architecture

The screener is split into two layers:

**Core logic** (`hammer_downtrend_screener/hammer_downtrend_screener.py`):
- `is_hammer(row, ...)` — detects hammer candlestick pattern on a single OHLCV row
- `is_downtrend(df, ...)` — checks if latest close is below 20-day SMA AND below the close from N sessions ago
- `screen_hammer_in_downtrend(price_data: dict, **kwargs)` — takes `{symbol: DataFrame}` and returns a DataFrame of matching symbols with date, close, high, low, and a `volume_confirmed` flag

**Runner / enrichment** (`hammer_downtrend_screener/ham_down_impl.py`):
- Fetches F&O symbol list from `nselib` (falls back to hardcoded NIFTY 50 list)
- Downloads 15-min candles via `yfinance` for each symbol
- Calls the core screener
- Enriches matches with trade levels (`_trade_levels`: buy, SL, T1, T2, resistance) and ATM CE/PE option data from `nselib.derivatives`
- Prints a formatted report to stdout

**Package export** (`__init__.py`): re-exports `screen_hammer_in_downtrend` so callers can do `from screeners import screen_hammer_in_downtrend`.

## Data contract

The core screener expects DataFrames with columns `Date, Open, High, Low, Close, Volume` sorted ascending by date. Both comma-formatted strings (e.g., `"1,234.56"`) and plain numerics are handled internally.

## Hammer parameters

Default thresholds (all overridable via `**kwargs` to `screen_hammer_in_downtrend`):
- `body_pct=0.3` — body must be ≤ 30% of the day's range
- `wick_ratio=2.0` — lower wick must be ≥ 2× body size
- `upper_wick_max_pct=0.25` — upper wick must be ≤ 25% of range