import os
import sys

import pandas as pd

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


def main():
   from nselib import capital_market

   symbols = [
  "NIFTY2690823600CE",
  "NIFTY2690823650CE",
  "NIFTY2690823700CE",
  "NIFTY2690823750CE",
  "NIFTY2690823800CE",
  "NIFTY2690823850CE",
  "NIFTY2690823900CE",
  "NIFTY2690823950CE",
  "NIFTY2690824000CE",
  "NIFTY2690824050CE",
  "NIFTY2690824100CE",
  "NIFTY2690824150CE",
  "NIFTY2690824200CE",
  "NIFTY2690824250CE",
  "NIFTY2690824300CE",
  "NIFTY2690824350CE",
  "NIFTY2690824400CE"
]

   price_data = {}
   for sym in symbols:
       hist = capital_market.price_volume_and_deliverable_position_data(
           symbol=sym, from_date="01-08-2026", to_date="04-09-2026"
       )
       hist = hist.rename(columns={
           "OpenPrice": "Open", "HighPrice": "High",
           "LowPrice": "Low", "ClosePrice": "Close",
           "TotalTradedQuantity": "Volume", "Date": "Date"
       })
       hist["Date"] = pd.to_datetime(hist["Date"])
       price_data[sym] = hist.sort_values("Date")

   result = screen_hammer_in_downtrend(price_data)
   print(result)


if __name__ == "__main__":
   main()