"""Step 1a: Extract point-in-time yearly S&P 500 constituent lists (2015-2024)."""

import io
from pathlib import Path
import pandas as pd
import requests

DATA_DIR = Path(__file__).parent / "data"
PIT_SP500_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"


def extract_yearly_sp500(start_year: int = 2015, end_year: int = 2024) -> pd.DataFrame:
    """Slice S&P 500 membership intervals at each year-start (YYYY-01-01) to avoid look-ahead bias."""
    raw = pd.read_csv(io.StringIO(requests.get(PIT_SP500_URL, timeout=15).text))
    raw["ticker"] = raw["ticker"].str.replace(".", "-", regex=False).str.upper()
    raw["start_date"] = raw["start_date"].fillna("1900-01-01")
    raw["end_date"] = raw["end_date"].fillna("2099-12-31")

    yearly = []
    for year in range(start_year, end_year + 1):
        ref_date = f"{year}-01-01"
        sub = raw[(raw["start_date"] <= ref_date) & (raw["end_date"] >= ref_date)].copy()
        sub = sub.drop_duplicates("ticker")
        sub["year"] = year
        yearly.append(sub[["year", "ticker", "start_date", "end_date"]])

    out = pd.concat(yearly, ignore_index=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "sp500_yearly.csv"
    out.to_csv(out_path, index=False)

    print(out.groupby("year")["ticker"].count().rename("n_constituents").to_string())
    print(f"\nSaved {len(out)} rows ({out['ticker'].nunique()} unique tickers) to {out_path}")
    return out


if __name__ == "__main__":
    extract_yearly_sp500()
