"""Step 1b: Point-in-Time SEC EDGAR 10-K Panel Ingestion based on yearly S&P 500 lists."""

import argparse
import time
from pathlib import Path
import pandas as pd
import requests
from step1a_sp500_yearly import extract_yearly_sp500

DATA_DIR = Path(__file__).parent / "data"
FILINGS_DIR = DATA_DIR / "raw_10k"
SEC_HEADERS = {"User-Agent": "QuantResearchPanel/1.0 (contact@research.org)"}


def map_tickers_to_cik(tickers: list[str]) -> pd.DataFrame:
    """Map tickers to 10-digit SEC CIKs via company_tickers.json."""
    url = "https://www.sec.gov/files/company_tickers.json"
    sec_map = pd.DataFrame.from_dict(requests.get(url, headers=SEC_HEADERS, timeout=15).json(), orient="index")
    sec_map["ticker"] = sec_map["ticker"].str.upper()
    sec_map["cik"] = sec_map["cik_str"].astype(int).astype(str).str.zfill(10)
    return sec_map[sec_map["ticker"].isin(set(tickers))][["ticker", "cik"]].drop_duplicates("ticker")


def _filter_10k(block: dict, start_year: int, end_year: int) -> pd.DataFrame:
    df = pd.DataFrame(block)
    if df.empty:
        return df
    df = df[df["form"] == "10-K"].copy()
    df["year"] = df["filingDate"].str[:4].astype(int)
    return df[(df["year"] >= start_year) & (df["year"] <= end_year)]


def fetch_10k_metadata(cik: str, ticker: str, start_year: int = 2015, end_year: int = 2024) -> list[dict]:
    """Query SEC submissions API (including archive pages) for 10-K metadata."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    data = requests.get(url, headers=SEC_HEADERS, timeout=15).json()
    frames = [_filter_10k(data["filings"]["recent"], start_year, end_year)]

    for f in data["filings"].get("files", []):
        if int(f["filingFrom"][:4]) <= end_year and int(f["filingTo"][:4]) >= start_year:
            time.sleep(0.12)
            page = requests.get(f"https://data.sec.gov/submissions/{f['name']}", headers=SEC_HEADERS, timeout=15).json()
            frames.append(_filter_10k(page, start_year, end_year))

    df = pd.concat(frames, ignore_index=True).drop_duplicates("accessionNumber")
    cols = ["accessionNumber", "filingDate", "acceptanceDateTime", "reportDate", "primaryDocument", "year"]
    records = df[cols].to_dict("records")
    for r in records:
        r.update({"cik": cik, "ticker": ticker})
    return records


def download_10k(cik: str, accession: str, primary_doc: str) -> Path:
    """Download and cache a single 10-K primary HTML/text document."""
    acc_clean = accession.replace("-", "")
    out_path = FILINGS_DIR / cik / f"{acc_clean}_{primary_doc}"
    if out_path.exists():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_clean}/{primary_doc}"
    resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)
    return out_path


def build_panel(start_year: int = 2015, end_year: int = 2024, max_issuers: int = None, download_docs: bool = False) -> pd.DataFrame:
    """Build point-in-time 10-K panel matched strictly to each year's S&P 500 list."""
    yearly_path = DATA_DIR / "sp500_yearly.csv"
    yearly = pd.read_csv(yearly_path) if yearly_path.exists() else extract_yearly_sp500(start_year, end_year)

    cik_map = map_tickers_to_cik(yearly["ticker"].unique().tolist())
    if max_issuers is not None:
        cik_map = cik_map.head(max_issuers)
    print(f"Mapped {len(cik_map)}/{yearly['ticker'].nunique()} historical tickers to active SEC CIKs")

    all_records = []
    for i, (_, row) in enumerate(cik_map.iterrows(), 1):
        try:
            all_records.extend(fetch_10k_metadata(row["cik"], row["ticker"], start_year, end_year))
        except Exception as e:
            print(f"[WARN] {row['ticker']} ({row['cik']}): {e}")
        if i % 50 == 0 or i == len(cik_map):
            print(f"Metadata progress: {i}/{len(cik_map)} issuers", flush=True)
        time.sleep(0.12)

    panel = pd.DataFrame(all_records)
    # Keep only filings where ticker was in that year's S&P 500 snapshot
    panel = panel.merge(yearly[["year", "ticker"]], on=["year", "ticker"], how="inner")
    panel = panel.drop_duplicates("accessionNumber").sort_values(["acceptanceDateTime", "cik"]).reset_index(drop=True)

    if download_docs and not panel.empty:
        paths = []
        for i, (_, r) in enumerate(panel.iterrows(), 1):
            existed = (FILINGS_DIR / r["cik"] / f"{r['accessionNumber'].replace('-', '')}_{r['primaryDocument']}").exists()
            try:
                paths.append(str(download_10k(r["cik"], r["accessionNumber"], r["primaryDocument"])))
            except Exception as e:
                print(f"[WARN] Download failed {r['ticker']} {r['accessionNumber']}: {e}")
                paths.append(None)
            if i % 200 == 0 or i == len(panel):
                print(f"Download progress: {i}/{len(panel)} filings", flush=True)
            if not existed:
                time.sleep(0.12)
        panel["local_path"] = paths

    panel_path = DATA_DIR / "panel_meta.csv"
    panel.to_csv(panel_path, index=False)
    print("\nYearly 10-K coverage:")
    print(panel.groupby("year")["cik"].nunique().rename("n_issuers").to_string())
    print(f"\nSaved {len(panel)} PIT 10-K records to {panel_path}")
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-issuers", type=int, default=None)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    build_panel(max_issuers=args.max_issuers, download_docs=args.download)
