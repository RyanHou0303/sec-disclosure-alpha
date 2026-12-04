"""New Branch: Sentence-Embedding (all-MiniLM-L6-v2) + Full Loughran-McDonald Dictionary (No GICS)."""

from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import pickle
import re
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import torch
from sentence_transformers import SentenceTransformer
import yfinance as yf

from step2_section_align import ITEM_PATTERNS, extract_section, html_to_clean_text
from step3_signals import _pit_expanding_zscore
from step4_neutralize import STYLE_COLS, compute_pit_exposures, fetch_ff3_daily, neutralize_cross_section
from step5_backtest import compute_delayed_returns, evaluate_rank_ic

DATA_DIR = Path(__file__).parent / "data"
LM_URL = "https://raw.githubusercontent.com/james-pavlicek/algorithmic-trading-with-artificial-intelligence/main/Loughran-McDonald_MasterDictionary.csv"
TOKEN_RE = re.compile(r"[a-z]{3,}")


def load_full_lm_dict() -> dict[str, set[str]]:
    """Download/cache official Loughran-McDonald Master Dictionary word sets."""
    lm_path = DATA_DIR / "lm_master_dict.csv"
    if not lm_path.exists():
        lm_path.write_text(requests.get(LM_URL, timeout=30).text, encoding="utf-8")
    df = pd.read_csv(lm_path)
    df["Word"] = df["Word"].astype(str).str.lower()
    return {
        "pos": set(df.loc[df["Positive"] > 0, "Word"]),
        "neg": set(df.loc[df["Negative"] > 0, "Word"]),
        "unc": set(df.loc[df["Uncertainty"] > 0, "Word"]),
        "lit": set(df.loc[df["Litigious"] > 0, "Word"]),
        "con": set(df.loc[df["Constraining"] > 0, "Word"]),
    }


def _extract_worker(row: dict) -> tuple[str, dict[str, list[str]]] | None:
    p = Path(str(row["local_path"]))
    if not p.exists():
        return None
    try:
        txt = html_to_clean_text(p)
        return row["accessionNumber"], {sec: extract_section(txt, sec) for sec in ITEM_PATTERNS}
    except Exception:
        return None


def load_or_extract_sections(meta: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """Extract and cache Item 1A & Item 7 paragraphs across all 10-Ks in parallel."""
    cache_path = DATA_DIR / "sections_cache.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    records = meta.to_dict("records")
    sections_map = {}
    with ProcessPoolExecutor() as pool:
        for i, res in enumerate(pool.map(_extract_worker, records), 1):
            if res is not None:
                sections_map[res[0]] = res[1]
            if i % 500 == 0 or i == len(records):
                print(f"Section extract: {i}/{len(records)}", flush=True)
    with open(cache_path, "wb") as f:
        pickle.dump(sections_map, f)
    return sections_map


def embed_unique_paragraphs(sections_map: dict, chunk_size: int = 25_000) -> tuple[dict[str, int], np.ndarray]:
    """Batch-encode deduplicated paragraphs in memory-safe chunks on MPS/CPU."""
    unique_paras = list({p for secs in sections_map.values() for lst in secs.values() for p in lst})
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Encoding {len(unique_paras)} unique paragraphs on {device}...", flush=True)
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    model.max_seq_length = 128

    n = len(unique_paras)
    mat = np.empty((n, 384), dtype=np.float16)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        vecs = model.encode(unique_paras[start:end], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        mat[start:end] = vecs.astype(np.float16)
        if device == "mps":
            torch.mps.empty_cache()
        print(f"Embedded {end}/{n}", flush=True)

    idx_map = {p: i for i, p in enumerate(unique_paras)}
    return idx_map, mat


def align_embed(prev_paras: list[str], curr_paras: list[str], idx_map: dict[str, int], mat: np.ndarray,
                unchanged_thr: float = 0.88, novel_thr: float = 0.55) -> dict:
    """Dynamically align YoY paragraphs using dense semantic embeddings."""
    v_prev = mat[[idx_map[p] for p in prev_paras]].astype(np.float32)
    v_curr = mat[[idx_map[p] for p in curr_paras]].astype(np.float32)
    sim = v_prev @ v_curr.T
    curr_best = sim.max(axis=0)
    prev_best = sim.max(axis=1)

    unchanged = curr_best >= unchanged_thr
    novel = curr_best < novel_thr
    revised = (~unchanged) & (~novel)
    deleted = prev_best < novel_thr
    active = curr_best[~unchanged]
    return {
        "n_prev": len(prev_paras), "n_curr": len(curr_paras),
        "n_revised": int(revised.sum()), "n_added": int(novel.sum()), "n_deleted": int(deleted.sum()),
        "mean_dist": round(float(1.0 - active.mean()), 4) if len(active) else 0.0,
        "revised_texts": [p for p, keep in zip(curr_paras, ~unchanged) if keep],
    }


def score_full_lm(texts: list[str], lm: dict[str, set[str]]) -> dict:
    tokens = TOKEN_RE.findall(" ".join(texts).lower())
    n = max(len(tokens), 1)
    cnt = Counter(tokens)
    pos = sum(cnt[w] for w in lm["pos"])
    neg = sum(cnt[w] for w in lm["neg"])
    return {
        "rev_net_tone": round((pos - neg) / n, 5),
        "rev_uncert": round(sum(cnt[w] for w in lm["unc"]) / n, 5),
        "rev_litig": round(sum(cnt[w] for w in lm["lit"]) / n, 5),
        "rev_constr": round(sum(cnt[w] for w in lm["con"]) / n, 5),
        "rev_words": len(tokens),
    }


def run_branch():
    lm = load_full_lm_dict()
    meta = pd.read_csv(DATA_DIR / "panel_meta.csv", dtype={"cik": str})
    meta = meta.dropna(subset=["local_path"]).sort_values(["cik", "acceptanceDateTime"]).reset_index(drop=True)
    sections_map = load_or_extract_sections(meta)
    idx_map, mat = embed_unique_paragraphs(sections_map)

    rows = []
    for cik, grp in meta.groupby("cik", sort=False):
        prev_sec = None
        for _, info in grp.iterrows():
            curr_sec = sections_map.get(info["accessionNumber"])
            if curr_sec is None:
                continue
            if prev_sec is not None:
                rf_ok = len(prev_sec["item_1a"]) >= 5 and len(curr_sec["item_1a"]) >= 5
                md_ok = len(prev_sec["item_7"]) >= 5 and len(curr_sec["item_7"]) >= 5
                if rf_ok or md_ok:
                    rf = align_embed(prev_sec["item_1a"], curr_sec["item_1a"], idx_map, mat) if rf_ok else None
                    md = align_embed(prev_sec["item_7"], curr_sec["item_7"], idx_map, mat) if md_ok else None
                    texts = (rf["revised_texts"] if rf else []) + (md["revised_texts"] if md else [])
                    tone = score_full_lm(texts, lm)
                    if tone["rev_words"] >= 50:
                        rows.append({
                            "cik": cik, "ticker": info["ticker"], "accession": info["accessionNumber"],
                            "filingDate": info["filingDate"], "acceptanceDateTime": info["acceptanceDateTime"],
                            "rf_emb_dist": rf["mean_dist"] if rf else np.nan,
                            "rf_rev_intensity": round((rf["n_revised"] + rf["n_added"]) / max(rf["n_curr"], 1), 4) if rf else np.nan,
                            "rf_expansion": round((rf["n_added"] - rf["n_deleted"]) / max(rf["n_prev"], 1), 4) if rf else np.nan,
                            "mdna_emb_dist": md["mean_dist"] if md else np.nan,
                            "mdna_rev_intensity": round((md["n_revised"] + md["n_added"]) / max(md["n_curr"], 1), 4) if md else np.nan,
                            **tone,
                        })
            prev_sec = curr_sec

    sig = pd.DataFrame(rows).sort_values(["filingDate", "acceptanceDateTime", "cik"]).reset_index(drop=True)
    sig = sig.dropna(subset=["rf_emb_dist", "rf_expansion", "rf_rev_intensity", "rev_uncert"]).copy()
    sig["raw_signal"] = -(
        _pit_expanding_zscore(sig["rf_emb_dist"])
        + _pit_expanding_zscore(sig["rf_expansion"])
        + _pit_expanding_zscore(sig["rf_rev_intensity"])
        + _pit_expanding_zscore(sig["rev_uncert"])
    ) / 4.0
    sig.to_csv(DATA_DIR / "step3_embed_signals.csv", index=False)

    # Step 4: 7 style/FF3/momentum factors ONLY (NO GICS neutralization)
    tickers = sorted(sig["ticker"].unique().tolist())
    start = (pd.to_datetime(sig["filingDate"]).min() - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    end = (pd.to_datetime(sig["filingDate"]).max() + pd.Timedelta(days=100)).strftime("%Y-%m-%d")
    mkt = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices, volumes = mkt["Close"], mkt["Volume"]
    panel = compute_pit_exposures(sig, prices, volumes, fetch_ff3_daily())
    panel = neutralize_cross_section(panel, signal_col="raw_signal")
    panel.to_csv(DATA_DIR / "step4_embed_neutralized.csv", index=False)

    # Step 5: Event-based 1-5 day delayed entry OOS Rank IC (2017-2024)
    oos_mask = pd.to_datetime(panel["filingDate"]).dt.year >= 2017
    decay_rows = []
    for d in range(1, 6):
        panel["fwd_ret"] = compute_delayed_returns(panel, prices, delay=d, horizon=21)
        unw = evaluate_rank_ic(panel, signal_col="alpha_signal", ret_col="fwd_ret", oos_start_year=2017)
        oos = panel[oos_mask].dropna(subset=["alpha_signal", "fwd_ret"]).copy()
        oos["cohort"] = pd.to_datetime(oos["filingDate"]).dt.to_period("Q")
        ics, ws = [], []
        for _, g in oos.groupby("cohort"):
            if len(g) >= 10:
                ics.append(g["alpha_signal"].rank().corr(g["fwd_ret"].rank()))
                ws.append(len(g))
        ics, ws = np.array(ics), np.array(ws, dtype=float)
        w = ws / ws.sum()
        w_ic = float((w * ics).sum())
        w_var = float((w * (ics - w_ic) ** 2).sum() / (1.0 - (w ** 2).sum()))
        w_t = w_ic / np.sqrt(w_var * (w ** 2).sum())
        p_ic = float(oos["alpha_signal"].rank().corr(oos["fwd_ret"].rank()))
        p_t = p_ic * np.sqrt((len(oos) - 2) / (1.0 - p_ic ** 2))
        decay_rows.append({"delay": d, "n_oos": len(oos), "w_ic": round(w_ic, 4), "w_t": round(w_t, 2),
                           "pool_ic": round(p_ic, 4), "pool_t": round(p_t, 2), "q5_q1_bps": unw["q5_q1_bps"]})

    res = pd.DataFrame(decay_rows)
    res.to_csv(DATA_DIR / "step5_embed_decay.csv", index=False)
    print("\n=== Embedding + Full LM Branch (No GICS) ===")
    print(res.to_string(index=False))


if __name__ == "__main__":
    run_branch()
