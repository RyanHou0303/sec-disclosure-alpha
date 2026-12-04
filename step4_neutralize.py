"""Step 4: Neutralize Disclosure-Change Signals against Fama-French, Style Factors, and Momentum."""

import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf

DATA_DIR = Path(__file__).parent / "data"
FF3_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
STYLE_COLS = ["beta_mkt", "beta_smb", "beta_hml", "log_dolvol", "vol_60d", "mom_12_1", "rev_1m"]


def fetch_ff3_daily() -> pd.DataFrame:
    """Download Fama-French 3 daily factors (Mkt-RF, SMB, HML, RF) in decimal returns."""
    raw = requests.get(FF3_URL, timeout=20).content
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        text = zf.read(csv_name).decode("latin1")

    lines = [ln for ln in text.splitlines() if ln.strip() and ln.strip()[:8].isdigit()]
    ff = pd.read_csv(io.StringIO("\n".join(lines)), header=None, names=["date", "mkt_rf", "smb", "hml", "rf"])
    ff["date"] = pd.to_datetime(ff["date"].astype(str), format="%Y%m%d")
    ff[["mkt_rf", "smb", "hml", "rf"]] /= 100.0
    return ff.set_index("date").sort_index()


def compute_pit_exposures(signals: pd.DataFrame, prices: pd.DataFrame, volumes: pd.DataFrame, ff: pd.DataFrame) -> pd.DataFrame:
    """Compute trailing point-in-time style, FF3 betas, and momentum exposures before filingDate."""
    rets = prices.pct_change()
    rows = []
    for idx, row in signals.iterrows():
        tkr, fdate = row["ticker"], pd.Timestamp(row["filingDate"])
        if tkr not in rets.columns:
            continue
        hist_r = rets[tkr].loc[:fdate].iloc[:-1].dropna()  # strictly before filingDate (t-1)
        hist_p = prices[tkr].loc[:fdate].iloc[:-1].dropna()
        hist_v = volumes[tkr].loc[:fdate].iloc[:-1].dropna()
        if len(hist_r) < 252:
            continue

        # Trailing 252-day FF3 factor loadings (Mkt-RF, SMB, HML)
        win = pd.concat([hist_r.iloc[-252:].rename("r"), ff], axis=1, join="inner").dropna()
        if len(win) < 120:
            continue
        X_ff = np.column_stack([np.ones(len(win)), win[["mkt_rf", "smb", "hml"]].to_numpy()])
        y_ex = (win["r"] - win["rf"]).to_numpy()
        _, b_mkt, b_smb, b_hml = np.linalg.lstsq(X_ff, y_ex, rcond=None)[0]

        # Barra-style liquidity/size proxy, volatility, 12-1 momentum, 1m reversal
        dolvol = np.log1p((hist_p.iloc[-60:] * hist_v.iloc[-60:]).mean())
        vol_60d = hist_r.iloc[-60:].std(ddof=1) * np.sqrt(252)
        mom_12_1 = hist_p.iloc[-21] / hist_p.iloc[-252] - 1.0
        rev_1m = hist_p.iloc[-1] / hist_p.iloc[-21] - 1.0

        rows.append({
            "idx": idx,
            "beta_mkt": b_mkt, "beta_smb": b_smb, "beta_hml": b_hml,
            "log_dolvol": dolvol, "vol_60d": vol_60d,
            "mom_12_1": mom_12_1, "rev_1m": rev_1m,
        })

    exp_df = pd.DataFrame(rows).set_index("idx")
    return signals.join(exp_df, how="inner")


def neutralize_cross_section(df: pd.DataFrame, signal_col: str = "raw_signal", group_col: str = "year") -> pd.DataFrame:
    """Regress raw signal on standardized style/FF/momentum factors within each year to extract orthogonal alpha."""
    out = df.copy()
    out["year"] = pd.to_datetime(out["filingDate"]).dt.year
    residuals = pd.Series(np.nan, index=out.index)

    for _, grp in out.groupby(group_col):
        if len(grp) <= len(STYLE_COLS) + 2:
            residuals.loc[grp.index] = grp[signal_col] - grp[signal_col].mean()
            continue
        X_raw = grp[STYLE_COLS].apply(lambda s: (s.clip(s.quantile(0.01), s.quantile(0.99)) - s.mean()) / (s.std() + 1e-12))
        X = np.column_stack([np.ones(len(grp)), X_raw.to_numpy()])
        y = grp[signal_col].to_numpy()
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        residuals.loc[grp.index] = (resid - resid.mean()) / (resid.std() + 1e-12)

    out["alpha_signal"] = residuals.round(4)
    return out


def run_neutralization() -> pd.DataFrame:
    """Load Step 3 signals, attach PIT factor exposures, and output orthogonal alpha_signal."""
    sig = pd.read_csv(DATA_DIR / "step3_signals.csv")
    sig = sig[~sig["ticker"].astype(str).str.isdigit()].copy()  # drop numeric CIK fallbacks, keep tickers like BRK-B
    tickers = sorted(sig["ticker"].unique().tolist())

    start = (pd.to_datetime(sig["filingDate"]).min() - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    end = (pd.to_datetime(sig["filingDate"]).max() + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    mkt = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = mkt["Close"] if isinstance(mkt.columns, pd.MultiIndex) else mkt[["Close"]].rename(columns={"Close": tickers[0]})
    volumes = mkt["Volume"] if isinstance(mkt.columns, pd.MultiIndex) else mkt[["Volume"]].rename(columns={"Volume": tickers[0]})

    ff = fetch_ff3_daily()
    panel = compute_pit_exposures(sig, prices, volumes, ff)
    panel = neutralize_cross_section(panel)

    out_path = DATA_DIR / "step4_neutralized.csv"
    panel.to_csv(out_path, index=False)
    print("Correlation with style factors (before vs after neutralization):")
    corr_tbl = pd.DataFrame({
        "raw_signal": panel[STYLE_COLS].corrwith(panel["raw_signal"]),
        "alpha_signal": panel[STYLE_COLS].corrwith(panel["alpha_signal"]),
    }).round(4)
    print(corr_tbl.to_string())
    print(f"\nSaved {len(panel)} neutralized signal rows to {out_path}")
    return panel


if __name__ == "__main__":
    run_neutralization()
