"""Step 2: Extract Item 1A & Item 7, Dynamic YoY Alignment, and TF-IDF Boilerplate Stripping."""

import re
from collections import Counter
from pathlib import Path
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
RAW_DIR = DATA_DIR / "raw_10k"

# Regex patterns for SEC 10-K section headers
ITEM_PATTERNS = {
    "item_1a": (re.compile(r"^\s*item\s+1a[\.\:\-\u2013\u2014\s]+risk\s+factors", re.I | re.M),
                re.compile(r"^\s*item\s+(?:1b|2)\b", re.I | re.M)),
    "item_7":  (re.compile(r"^\s*item\s+7[\.\:\-\u2013\u2014\s]+management.{0,20}discussion", re.I | re.M),
                re.compile(r"^\s*item\s+(?:7a|8)\b", re.I | re.M)),
}
TOKEN_RE = re.compile(r"[a-z]{3,}")


def html_to_clean_text(html_path: Path) -> str:
    """Parse 10-K HTML into newline-separated clean blocks, dropping scripts and numeric tables."""
    soup = BeautifulSoup(html_path.read_bytes(), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for tbl in soup.find_all("table"):
        txt = tbl.get_text(" ", strip=True)
        if txt and sum(c.isdigit() for c in txt) / len(txt) > 0.25:
            tbl.decompose()
    text = soup.get_text("\n").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def extract_section(text: str, section: str) -> list[str]:
    """Extract longest Item 1A or Item 7 span (skipping TOC) and split into paragraphs."""
    start_re, end_re = ITEM_PATTERNS[section]
    best_span = ""
    for m in start_re.finditer(text):
        tail = text[m.end() :]
        end_m = end_re.search(tail)
        span = tail[: end_m.start()] if end_m else tail[:150_000]
        if len(span) > len(best_span):
            best_span = span
    paras = [p.strip() for p in best_span.split("\n") if len(p.split()) >= 8]
    return paras


def tfidf_matrix(docs: list[str], max_df_ratio: float = 0.7) -> np.ndarray:
    """Compute L2-normalized TF-IDF vectors, stripping high-DF boilerplate terms."""
    tokenized = [TOKEN_RE.findall(d.lower()) for d in docs]
    n_docs = len(tokenized)
    if n_docs == 0:
        return np.zeros((0, 1))

    df = Counter(tok for toks in tokenized for tok in set(toks))
    kept = [tok for tok, c in df.items() if 1 <= c <= max(1, int(n_docs * max_df_ratio))]
    vocab = {tok: idx for idx, tok in enumerate(kept)}
    if not vocab:
        return np.zeros((n_docs, 1))

    mat = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for i, toks in enumerate(tokenized):
        counts = Counter(toks)
        for tok, cnt in counts.items():
            if tok in vocab:
                idf = np.log((n_docs + 1) / (df[tok] + 1)) + 1.0
                mat[i, vocab[tok]] = cnt * idf

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, np.maximum(norms, 1e-12))


def align_and_strip(prev_paras: list[str], curr_paras: list[str],
                    unchanged_thr: float = 0.92, novel_thr: float = 0.35) -> dict:
    """Dynamically align YoY paragraphs via cosine similarity and isolate genuine revisions."""
    if not prev_paras or not curr_paras:
        return {"n_prev": len(prev_paras), "n_curr": len(curr_paras), "n_unchanged": 0,
                "n_revised": 0, "n_added": len(curr_paras), "n_deleted": len(prev_paras),
                "mean_revision_dist": 1.0, "revised_texts": curr_paras}

    vecs = tfidf_matrix(prev_paras + curr_paras)
    v_prev, v_curr = vecs[: len(prev_paras)], vecs[len(prev_paras) :]
    sim = v_prev @ v_curr.T  # (n_prev, n_curr)

    curr_best_sim = sim.max(axis=0)
    prev_best_sim = sim.max(axis=1)

    unchanged = curr_best_sim >= unchanged_thr
    novel = curr_best_sim < novel_thr
    revised = (~unchanged) & (~novel)
    deleted = prev_best_sim < novel_thr

    isolated_texts = [p for p, keep in zip(curr_paras, ~unchanged) if keep]
    active_sims = curr_best_sim[~unchanged]
    mean_dist = float(1.0 - active_sims.mean()) if len(active_sims) else 0.0

    return {
        "n_prev": len(prev_paras),
        "n_curr": len(curr_paras),
        "n_unchanged": int(unchanged.sum()),
        "n_revised": int(revised.sum()),
        "n_added": int(novel.sum()),
        "n_deleted": int(deleted.sum()),
        "mean_revision_dist": round(mean_dist, 4),
        "revised_texts": isolated_texts,
    }


def run_sample_test() -> pd.DataFrame:
    """Run Step 2 on cached 10-K HTML files in data/raw_10k/."""
    rows = []
    for cik_dir in sorted(RAW_DIR.iterdir()):
        if not cik_dir.is_dir():
            continue
        files = sorted(cik_dir.glob("*.htm*"), key=lambda f: (f.name[10:12], f.name))
        prev_sections = None
        for f in files:
            text = html_to_clean_text(f)
            curr_sections = {sec: extract_section(text, sec) for sec in ITEM_PATTERNS}
            if prev_sections is not None:
                for sec in ITEM_PATTERNS:
                    res = align_and_strip(prev_sections[sec], curr_sections[sec])
                    rows.append({"cik": cik_dir.name, "file": f.name, "section": sec,
                                 **{k: v for k, v in res.items() if k != "revised_texts"}})
            prev_sections = curr_sections

    df = pd.DataFrame(rows)
    out_path = DATA_DIR / "step2_revisions_sample.csv"
    df.to_csv(out_path, index=False)
    print(df.head(12).to_string(index=False))
    print(f"\nSaved {len(df)} YoY section comparisons to {out_path}")
    return df


if __name__ == "__main__":
    run_sample_test()
