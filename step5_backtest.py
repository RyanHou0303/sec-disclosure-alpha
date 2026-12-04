"""Step 5: OOS Rank IC, t-stat Evaluation, and 1- to 5-Day Delayed Entry Alpha Decay."""

from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).parent / "data"
ET_TZ = ZoneInfo("America/New_York")


def resolve_base_trade_idx(row: pd.Series, trading_days: pd.DatetimeIndex) -> int:
    """Map UTC acceptanceDateTime to the first US/Eastern trading day index where filing is public by close."""
    acc = str(row.get("acceptanceDateTime", "")).strip()
    if acc and acc != "nan":
        dt_et = pd.Timestamp(acc).tz_convert(ET_TZ)
        base_date = dt_et.normalize().tz_localize(None)
        if dt_et.hour >= 16:  # after-hours filing -> next trading day
            base_date += pd.Timedelta(days=1)
    else:
        base_date = pd.Timestamp(row["filingDate"]) + pd.Timedelta(days=1)
    return int(trading_days.searchsorted(base_date, side="left"))


def compute_delayed_returns(panel: pd.DataFrame, prices: pd.DataFrame, delay: int, horizon: int = 21) -> pd.Series:
    """Compute forward excess return (vs equal-weight universe) entering `delay` trading days after filing."""
    tdays = prices.index
    univ_ret = prices.pct_change(horizon)
    fwd_rets = pd.Series(np.nan, index=panel.index)

    for idx, row in panel.iterrows():
        tkr = row["ticker"]
        if tkr not in prices.columns:
            continue
        entry_pos = resolve_base_trade_idx(row, tdays) + delay
        exit_pos = entry_pos + horizon
        if exit_pos >= len(tdays):
            continue
        p_in, p_out = prices[tkr].iloc[entry_pos], prices[tkr].iloc[exit_pos]
        if pd.notna(p_in) and pd.notna(p_out) and p_in > 0:
            raw_ret = p_out / p_in - 1.0
            mkt_ret = univ_ret.iloc[exit_pos].mean() if pd.notna(univ_ret.iloc[exit_pos].mean()) else 0.0
            fwd_rets.loc[idx] = raw_ret - mkt_ret
    return fwd_rets


def evaluate_rank_ic(df: pd.DataFrame, signal_col: str = "alpha_signal", ret_col: str = "fwd_ret",
                     oos_start_year: int = 2017) -> dict:
    """Compute OOS Spearman Rank IC, Newey-West-free cohort t-stat, ICIR, and Q5-Q1 spread."""
    oos = df[pd.to_datetime(df["filingDate"]).dt.year >= oos_start_year].dropna(subset=[signal_col, ret_col]).copy()
    if len(oos) < 5:
        return {"n_obs": len(oos), "n_cohorts": 0, "rank_ic": np.nan, "t_stat": np.nan, "icir": np.nan, "q5_q1_bps": np.nan}

    oos["cohort"] = pd.to_datetime(oos["filingDate"]).dt.to_period("Q")
    ics, spreads = [], []
    for _, grp in oos.groupby("cohort"):
        if len(grp) < 10 or grp[signal_col].nunique() < 3:
            continue
        ic = grp[signal_col].rank().corr(grp[ret_col].rank())
        if pd.notna(ic):
            ics.append(ic)
            q = pd.qcut(grp[signal_col].rank(method="first"), 5, labels=False)
            spreads.append(grp.loc[q == 4, ret_col].mean() - grp.loc[q == 0, ret_col].mean())

    # Fallback to pooled OOS Spearman IC if sample has < 3 quarterly cohorts (e.g. small dev sample)
    if len(ics) < 3:
        ic = oos[signal_col].rank().corr(oos[ret_col].rank())
        n = len(oos)
        t_stat = ic * np.sqrt((n - 2) / max(1.0 - ic**2, 1e-12))
        return {"n_obs": n, "n_cohorts": 1, "rank_ic": round(float(ic), 4),
                "t_stat": round(float(t_stat), 2), "icir": np.nan, "q5_q1_bps": np.nan}

    ic_arr = np.array(ics)
    mean_ic, std_ic = ic_arr.mean(), ic_arr.std(ddof=1)
    t_stat = mean_ic / (std_ic / np.sqrt(len(ic_arr)) + 1e-12)
    return {
        "n_obs": len(oos),
        "n_cohorts": len(ic_arr),
        "rank_ic": round(float(mean_ic), 4),
        "t_stat": round(float(t_stat), 2),
        "icir": round(float(mean_ic / (std_ic + 1e-12)), 2),
        "q5_q1_bps": round(float(np.mean(spreads) * 1e4), 1),
    }


def run_backtest(horizon: int = 21, oos_start_year: int = 2017) -> pd.DataFrame:
    """Evaluate OOS Rank IC and alpha decay across 1- to 5-day delayed entry windows."""
    panel = pd.read_csv(DATA_DIR / "step4_neutralized.csv")
    tickers = sorted(panel["ticker"].unique().tolist())

    start = pd.to_datetime(panel["filingDate"]).min().strftime("%Y-%m-%d")
    end = (pd.to_datetime(panel["filingDate"]).max() + pd.Timedelta(days=horizon * 2 + 15)).strftime("%Y-%m-%d")
    mkt = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = mkt["Close"] if isinstance(mkt.columns, pd.MultiIndex) else mkt[["Close"]].rename(columns={"Close": tickers[0]})

    decay_rows = []
    for delay in range(1, 6):
        panel["fwd_ret"] = compute_delayed_returns(panel, prices, delay=delay, horizon=horizon)
        stats = evaluate_rank_ic(panel, signal_col="alpha_signal", ret_col="fwd_ret", oos_start_year=oos_start_year)
        decay_rows.append({"delay_days": delay, "horizon_days": horizon, **stats})

    res = pd.DataFrame(decay_rows)
    out_path = DATA_DIR / "step5_alpha_decay.csv"
    res.to_csv(out_path, index=False)
    print(res.to_string(index=False))
    print(f"\nSaved alpha decay summary to {out_path}")
    return res


if __name__ == "__main__":
    run_backtest()
