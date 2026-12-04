"""Step 3: Construct YoY Disclosure-Change Signals from Isolated Non-Boilerplate Revisions."""

from concurrent.futures import ProcessPoolExecutor
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from step2_section_align import ITEM_PATTERNS, align_and_strip, extract_section, html_to_clean_text

DATA_DIR = Path(__file__).parent / "data"
TOKEN_RE = re.compile(r"[a-z]{3,}")

# Compact Loughran-McDonald financial sentiment / uncertainty / litigious word sets
LM_POS = {
    "achieve", "achieved", "benefit", "beneficial", "boost", "confident", "creative", "deliver",
    "efficiency", "efficient", "enhance", "enhanced", "exceed", "excellent", "expand", "expansion",
    "favorable", "gain", "gains", "growth", "improve", "improved", "improvement", "innovation",
    "leading", "opportunity", "opportunities", "optimistic", "outperform", "positive", "profit",
    "profitable", "progress", "record", "resilient", "strength", "strengthen", "strong", "success",
    "successful", "superior", "upside",
}
LM_NEG = {
    "adverse", "adversely", "alleged", "breach", "challenge", "challenges", "claim", "claims",
    "concern", "constrained", "crisis", "damage", "damages", "decline", "declined", "default",
    "deficit", "delay", "delayed", "deteriorate", "deterioration", "disruption", "disruptions",
    "downturn", "erosion", "fail", "failure", "harm", "impair", "impairment", "inability",
    "infringement", "investigation", "lawsuit", "liability", "litigation", "loss", "losses",
    "negative", "penalty", "recession", "restructuring", "shortage", "slowdown", "terminate",
    "termination", "threat", "unable", "unfavorable", "violation", "weakness", "writedown",
}
LM_UNCERT = {
    "anticipate", "approximate", "assume", "assumption", "believe", "contingency", "contingent",
    "could", "depend", "depends", "doubt", "estimate", "fluctuate", "fluctuations", "indefinite",
    "may", "might", "pending", "possible", "possibly", "potential", "potentially", "predict",
    "risk", "risks", "speculative", "uncertain", "uncertainties", "uncertainty", "unknown",
    "unpredictable", "volatile", "volatility",
}
LM_LITIG = {
    "allegation", "allegations", "arbitration", "claimant", "class", "complaint", "court",
    "defendant", "enforce", "enforcement", "indemnify", "injunction", "judgment", "judicial",
    "lawsuit", "legal", "litigation", "plaintiff", "prosecution", "regulatory", "settlement",
    "subpoena", "suit", "verdict",
}


def score_lm_tone(texts: list[str]) -> dict:
    """Compute Loughran-McDonald net tone, uncertainty, and litigiousness on isolated revisions."""
    tokens = TOKEN_RE.findall(" ".join(texts).lower())
    n = max(len(tokens), 1)
    cnt = Counter(tokens)
    pos, neg = sum(cnt[w] for w in LM_POS), sum(cnt[w] for w in LM_NEG)
    unc, lit = sum(cnt[w] for w in LM_UNCERT), sum(cnt[w] for w in LM_LITIG)
    return {
        "rev_net_tone": round((pos - neg) / n, 5),
        "rev_uncert": round(unc / n, 5),
        "rev_litig": round(lit / n, 5),
        "rev_words": len(tokens),
    }


def _pit_expanding_zscore(series: pd.Series, min_periods: int = 2) -> pd.Series:
    """Point-in-time expanding z-score using only filings observed up to t (zero look-ahead)."""
    mean = series.expanding(min_periods=min_periods).mean()
    std = series.expanding(min_periods=min_periods).std(ddof=0).replace(0, np.nan)
    return ((series - mean) / std).fillna(0.0)


def _process_issuer(args: tuple[str, list[dict]]) -> list[dict]:
    """Process all chronological 10-K filings for a single issuer."""
    cik, records = args
    prev_sections = None
    out = []
    for info in records:
        f = Path(info["local_path"])
        if not f.exists():
            continue
        try:
            text = html_to_clean_text(f)
        except Exception:
            continue
        curr_sections = {sec: extract_section(text, sec) for sec in ITEM_PATTERNS}
        if prev_sections is not None:
            rf = align_and_strip(prev_sections["item_1a"], curr_sections["item_1a"])
            mdna = align_and_strip(prev_sections["item_7"], curr_sections["item_7"])
            rf_ok = rf["n_prev"] >= 5 and rf["n_curr"] >= 5
            mdna_ok = mdna["n_prev"] >= 5 and mdna["n_curr"] >= 5
            if rf_ok or mdna_ok:
                texts = (rf["revised_texts"] if rf_ok else []) + (mdna["revised_texts"] if mdna_ok else [])
                tone = score_lm_tone(texts)
                if tone["rev_words"] >= 50:
                    out.append({
                        "cik": cik,
                        "ticker": info["ticker"],
                        "accession": info["accessionNumber"],
                        "filingDate": info["filingDate"],
                        "acceptanceDateTime": info["acceptanceDateTime"],
                        "rf_cosine_dist": rf["mean_revision_dist"] if rf_ok else np.nan,
                        "rf_rev_intensity": round((rf["n_revised"] + rf["n_added"]) / max(rf["n_curr"], 1), 4) if rf_ok else np.nan,
                        "rf_expansion": round((rf["n_added"] - rf["n_deleted"]) / max(rf["n_prev"], 1), 4) if rf_ok else np.nan,
                        "mdna_cosine_dist": mdna["mean_revision_dist"] if mdna_ok else np.nan,
                        "mdna_rev_intensity": round((mdna["n_revised"] + mdna["n_added"]) / max(mdna["n_curr"], 1), 4) if mdna_ok else np.nan,
                        **tone,
                    })
        prev_sections = curr_sections
    return out


def build_signals() -> pd.DataFrame:
    """Compute YoY disclosure-change signals in parallel across all issuers in panel_meta.csv."""
    meta = pd.read_csv(DATA_DIR / "panel_meta.csv", dtype={"cik": str})
    meta = meta.dropna(subset=["local_path"]).sort_values(["cik", "acceptanceDateTime"]).reset_index(drop=True)
    tasks = [(cik, grp.to_dict("records")) for cik, grp in meta.groupby("cik", sort=False)]

    rows = []
    with ProcessPoolExecutor() as pool:
        for i, res in enumerate(pool.map(_process_issuer, tasks), 1):
            rows.extend(res)
            if i % 50 == 0 or i == len(tasks):
                print(f"Signal extraction progress: {i}/{len(tasks)} issuers ({len(rows)} rows)", flush=True)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["filingDate", "acceptanceDateTime", "cik"]).reset_index(drop=True)
        avg_dist = df[["rf_cosine_dist", "mdna_cosine_dist"]].mean(axis=1)
        z_tone = _pit_expanding_zscore(df["rev_net_tone"])
        z_unc = _pit_expanding_zscore(df["rev_uncert"])
        z_dist = _pit_expanding_zscore(avg_dist)
        df["raw_signal"] = (z_tone - 0.5 * z_unc - 0.5 * z_dist).round(4)

    out_path = DATA_DIR / "step3_signals.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} disclosure-change signal rows to {out_path}")
    return df


if __name__ == "__main__":
    build_signals()
