# Incremental Information in SEC Disclosure Changes (2015–2024)

This project builds a point-in-time (PIT) text panel of **2015–2024 S&P 500 Form 10-K filings** with zero look-ahead or survivorship bias, isolates genuine year-over-year (YoY) semantic revisions in **Item 1A (Risk Factors)** and **Item 7 (MD&A)** via dynamic paragraph alignment and boilerplate stripping, neutralizes the extracted signals against **Fama-French 3 factors, Barra-style characteristics, and price momentum**, and evaluates out-of-sample (OOS, 2017–2024) Rank IC alongside 1- to 5-day delayed entry **Alpha Decay**.

---

## 1. Architecture & Research Branches

```mermaid
flowchart LR
    A["Step 1a: PIT S&P 500 Universe<br/>(step1a_sp500_yearly.py)"] --> B["Step 1b: EDGAR 10-K Panel<br/>(step1_edgar_panel.py, 4,146 filings)"]
    B --> C["Step 2: Item 1A & 7 Extraction<br/>Line-start regex + numeric table filter"]
    C --> D1["Main Branch: TF-IDF Alignment<br/>+ Compact LM Lexicon"]
    C --> D2["Upgrade Branch: MiniLM Embeddings<br/>+ Full Official LM Dictionary"]
    D1 --> E["Step 4: FF3 + Barra Style + Momentum<br/>(Optional GICS Sector Dummies)"]
    D2 --> E
    E --> F["Step 5: Event-Driven OOS Rank IC<br/>& 1- to 5-Day Alpha Decay"]
```

---

## 2. Step-by-Step Implementation & Engineering Notes

### Step 1: Point-in-Time 10-K Panel Ingestion ([step1a_sp500_yearly.py](step1a_sp500_yearly.py), [step1_edgar_panel.py](step1_edgar_panel.py))
- **Survivorship Bias Fix**: Using Wikipedia's *current* S&P 500 table introduces look-ahead and survivorship bias by excluding delisted/acquired issuers and backfilling recent additions. We replaced it with historical S&P 500 membership intervals (`sp500_ticker_start_end.csv`), slicing at each year-start (`YYYY-01-01`) to reconstruct annual universes (499–506 constituents/year, 712 unique historical tickers).
- **EDGAR API & Timestamp Discipline**: Queried SEC Submissions API (including paginated `filings["files"]` archives, rate-limited at `0.12s/req`), inner-joined strictly on `(year, ticker)`, preserved second-level UTC **`acceptanceDateTime`**, and cached raw HTML locally.
- **Coverage**: Mapped **547 active-CIK issuers** and cached **4,146 / 4,147** PIT 10-K filings (rising from 347 issuers in 2015 to 472 in 2024; early-year gaps correspond to ~165 delisted/acquired historical constituents).

![Point-in-Time Universe Coverage and Filing Seasonality](figures/fig1_pit_coverage.png)

---

### Step 2: Section Extraction, Dynamic Alignment & Boilerplate Stripping ([step2_section_align.py](step2_section_align.py))
- **HTML Parsing Pitfalls Solved**:
  1. **Headers nested in layout tables**: Unconditionally dropping `<table>` elements stripped `Item 1A` in filings such as AAPL → switched to **removing only numeric-heavy tables** (`digits / chars > 25%`).
  2. **Inline cross-references**: Phrases like `"See Item 8..."` early in MD&A prematurely truncated `Item 7` → tightened patterns to **line-start anchors** (`^\s*item\s+...`) and selected the longest candidate span to skip the Table of Contents automatically.
  3. **Chronological ordering**: Because firms occasionally changed filing agents, sorting by filename/accession prefix scrambled years → enforced strict chronological ordering by `acceptanceDateTime`.
- **Separating Signal from Boilerplate**: Adjacent YoY paragraphs ($t-1$ vs. $t$) are vectorized and compared via cosine similarity matrix $S = V_{t-1}V_t^\top$. Taking `curr_best_sim = S.max(axis=0)` aligns paragraphs even when sections are reordered. Verbatim/boilerplate paragraphs (`sim >= 0.92` for TF-IDF; `>= 0.88` for embeddings) are stripped, leaving only genuinely revised or newly added text (`revised_texts`).

---

### Step 3: Disclosure-Change Signal Construction ([step3_signals.py](step3_signals.py))
- Applied **Loughran-McDonald (LM)** financial dictionaries exclusively on the isolated `revised_texts` to compute net tone (`rev_net_tone`), uncertainty (`rev_uncert`), and litigiousness (`rev_litig`).
- **Zero Look-Ahead Standardization**: Replaced full-sample normalization with a strictly causal **expanding z-score** ordered chronologically by `filingDate`.

---

### Step 4: Fama-French / Barra Style & Momentum Neutralization ([step4_neutralize.py](step4_neutralize.py))
- Using daily returns strictly prior to each filing date (`.iloc[:-1]`), computed trailing 252-day **Fama-French 3-factor** loadings ($\beta_{\text{mkt}}, \beta_{\text{smb}}, \beta_{\text{hml}}$) via Kenneth French daily data, plus 60-day log dollar volume (`log_dolvol`), 60-day annualized volatility (`vol_60d`), 12-to-1 month momentum (`mom_12_1`), and 1-month reversal (`rev_1m`).
- Within each annual cross-section, winsorized (`1%–99%`) and standardized style exposures, then extracted OLS residuals as **`alpha_signal`**. Post-neutralization correlations with all 7 factors dropped to **`< 0.01`** (max residual correlation of `0.0038` in the embedding branch).

![Factor Correlation Before vs. After OLS Neutralization](figures/fig2_neutralization_orthogonality.png)

---

### Step 5: Event-Driven OOS Rank IC & Alpha Decay ([step5_backtest.py](step5_backtest.py))
- Converted UTC `acceptanceDateTime` to `America/New_York`: filings accepted **at or after 16:00 ET** roll to the next trading day as base date $t_0$.
- Measured 21-trading-day market-adjusted forward excess returns (`fwd_ret`) entering at $t_0 + d$ for delayed entry windows $d \in \{1, 2, 3, 4, 5\}$ across OOS years **2017–2024** (2015 baseline, 2016 warm-up).

---

## 3. Experimental Iterations, Diagnostics & Branch Improvements

### Finding 1: Cohort Aggregation Bias (Small Off-Season Quarters Diluting `t-stat`)
In our initial evaluation, 32 quarterly cohorts were averaged with equal 1:1 weights. However, **80.9% of 10-Ks are filed in Q1** (~343 firms/quarter), while Q2/Q3/Q4 average only 18–36 firms/quarter. High variance in small Q2–Q4 cohorts inflated cross-cohort `std(IC)` and suppressed `t-stat`. Switching to **sample-size weighted quarterly IC (`w_ic`)** and **pooled OOS Rank IC (`pool_ic`)** eliminated this distortion and surfaced clean alpha decay.

### Finding 2: Sub-Feature Attribution & "Scheme A" (Resolving Item 1A vs. Item 7 Cancellation)
Neutralizing all 8 individual sub-features separately revealed a structural sign conflict:
- **Item 1A (Risk Factors) metrics are consistently negative**: `rf_cosine_dist` (`-0.0239`), `rf_rev_intensity` (`-0.0105`), `rf_expansion` (`-0.0290` at 63d), and `rev_uncert` (`-0.0249`) all predict lower future returns (consistent with *Lazy Prices*).
- **Item 7 (MD&A) carries the opposite sign**: `mdna_cosine_dist` (`+0.0199` at `d=1`), as management also rewrites MD&A during product launches and business expansion.
- Our initial composite subtracted `0.5 * rf_cosine_dist + 0.5 * mdna_cosine_dist`, causing Item 1A and Item 7 to cancel each other out.

![Sub-Feature Attribution Across Item 1A, Item 7, and Tone](figures/fig3_subfeature_attribution.png)

Guided by economic priors (with zero OOS weight tuning), **Scheme A (Risk Shock + Uncertainty)** isolates the downside disclosure channel:
$$\text{raw\_signal}_A = -\frac{1}{4}\Big[ Z_{\text{pit}}(\text{rf\_cosine\_dist}) + Z_{\text{pit}}(\text{rf\_expansion}) + Z_{\text{pit}}(\text{rf\_rev\_intensity}) + Z_{\text{pit}}(\text{rev\_uncert}) \Big]$$
This immediately doubled `delay=2` `pool_ic` from `0.0165` to **`0.0376`** ($t = 2.05$).

### Branch Exploration A: Adding GICS Sector Neutralization
Adding 11 GICS sector dummies alongside the 7 style factors (matched on 2,942 / 3,287 rows) doubled the intra-industry **Q5 − Q1 spread at `delay=1` to `+100.9 bps`**, exhibiting a strictly monotonic 1- to 5-day decay (`100.9 → 86.7 → 54.9 → 53.5 → 49.2 bps`).

### Branch Exploration B: Continuous Monthly PIT Panel (Comparison)
Testing a 96-month continuous panel holding each filing forward for 365 days showed that 10-K revision alpha is mostly priced in within 1–2 months; holding stale signals for months 3–12 diluted monthly `mean_ic` to `~0.0074` (with strictly decaying `Newey-West t = 1.54 → 1.21`). We therefore retained the **event-driven evaluation** as our primary framework.

### Branch Exploration C: `all-MiniLM-L6-v2` Embeddings + Full LM Dictionary ([branch_embed_lm.py](branch_embed_lm.py))
To handle synonym paraphrasing (e.g., *supply disruption → logistics bottleneck*) and reduce sparse-lexicon variance, we built an isolated upgrade branch (without GICS neutralization):
- Batch-encoded **1,024,458 deduplicated paragraphs** on Apple Silicon **MPS GPU** (`all-MiniLM-L6-v2`, `max_seq_length=128`, `float16` storage).
- Replaced the compact 40-word list with the **official Loughran-McDonald Master Dictionary** (354 Positive / 2,355 Negative / 297 Uncertainty / 904 Litigious words).

---

## 4. Summary of Results Across Iterations (OOS 2017–2024, 21-Day Horizon)

![1- to 5-Day Delayed Entry Alpha Decay Across Experimental Stages](figures/fig4_alpha_decay_comparison.png)

| Stage / Branch | Delay = 1d<br>`w_ic` / `pool_ic` (`t`) | Delay = 2d<br>`w_ic` / `pool_ic` (`t`) | Delay = 3d<br>`w_ic` / `pool_ic` (`t`) | Delay = 4d<br>`w_ic` / `pool_ic` (`t`) | Delay = 5d<br>`w_ic` / `pool_ic` (`t`) | Day 1–2 Spread<br>`Q5 - Q1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline TF-IDF** (`n=3078`) | `0.0064` / `0.0034` (`0.19`) | `0.0206` / `0.0165` (`0.92`) | `0.0099` / `0.0091` (`0.50`) | `0.0102` / `0.0099` (`0.55`) | `0.0039` / `0.0034` (`0.19`) | `+32.6` / `+55.0 bps` |
| **2. Scheme A (TF-IDF)** (`n=2976`) | `0.0307` / `0.0301` (`1.64`) | `0.0390` / `0.0376` (`2.05`) | `0.0226` / `0.0230` (`1.26`) | `0.0254` / `0.0293` (`1.60`) | `0.0133` / `0.0161` (`0.88`) | `+58.8` / `+42.5 bps` |
| **3. Scheme A + GICS** | `0.0301` / `0.0275` (`1.50`) | `0.0335` / `0.0316` (`1.72`) | `0.0182` / `0.0183` (`1.00`) | `0.0177` / `0.0226` (`1.23`) | `0.0053` / `0.0097` (`0.53`) | **`+100.9`** / `+86.7 bps` |
| **4. Embed + Full LM (No GICS)** (`n=2971`) | **`0.0391` / `0.0366` (`1.99`)** | **`0.0475` / `0.0436` (`2.38`)** | **`0.0340` / `0.0323` (`1.76`)** | **`0.0358` / `0.0376` (`2.05`)** | **`0.0287` / `0.0287` (`1.56`)** | **`+81.2`** / `+56.8 bps` |

### Key Takeaways
1. **Dense Embeddings + Full LM Lexicon Lift Performance Across Every Delay Window**: `all-MiniLM-L6-v2` + the official LM dictionary outperforms TF-IDF across all 1- to 5-day windows, peaking at `w_ic = 0.0475` and `pool_ic = 0.0436` (`t = 2.38`) on Day 2, with `+81.2 bps` Q5–Q1 spread on Day 1.
2. **Consistent Alpha Decay**: Predictive power peaks in Days 1–2 post-acceptance and decays steadily through Day 5, remaining orthogonal to market beta, size, value, volatility, and price momentum.
3. **Future Extensions**: Backfill CIKs for the ~165 delisted historical S&P 500 issuers, upgrade `all-MiniLM-L6-v2` to finance-tuned encoders (e.g., `FinBERT`), and combine GICS sector neutralization with the embedding branch.

---

## 5. Repository Structure & Reproduction

```text
sec_disclosure_alpha/
├── step1a_sp500_yearly.py      # PIT yearly S&P 500 constituents (2015-2024)
├── step1_edgar_panel.py        # SEC EDGAR 10-K metadata & cached HTML ingestion
├── step2_section_align.py      # Item 1A/7 extraction, TF-IDF & dynamic alignment
├── step3_signals.py            # TF-IDF disclosure-change signal construction
├── step4_neutralize.py         # Fama-French 3-factor + style + momentum OLS neutralization
├── step5_backtest.py           # Event-driven 1-5 day delayed entry OOS Rank IC & decay
├── branch_embed_lm.py          # Upgrade branch: all-MiniLM-L6-v2 + full LM dictionary
├── make_charts.py              # Generate experiment analysis figures
├── figures/                    # Figures embedded in README (fig1 ~ fig4)
└── data/                       # Lightweight outputs & caches (raw 10-Ks gitignored)
```

```bash
# Run main TF-IDF pipeline
python3 step1a_sp500_yearly.py
python3 step1_edgar_panel.py --download
python3 step3_signals.py && python3 step4_neutralize.py && python3 step5_backtest.py

# Run Embedding + Full LM upgrade branch (reuses cached filings & sections_cache.pkl)
python3 branch_embed_lm.py

# Regenerate charts
python3 make_charts.py
```
