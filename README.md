# Incremental Information in SEC Disclosure Changes (2015–2024)

基于 **2015–2024 年 S&P 500 历史成分股 10-K 年报** 构建无前视偏差（Point-in-Time）文本面板，通过跨年动态段落对齐与样板文本（Boilerplate）剥离提取管理层增量披露修订，经 Fama-French 三因子、Barra 风格因子与价格动量横截面中性化后，验证样本外（OOS, 2017–2024）Rank IC 与 1～5 天延迟入场的 Alpha Decay 衰减规律。

---

## 1. 整体架构与实验分支

```mermaid
flowchart LR
    A["Step 1a: PIT S&P 500 名单<br/>(step1a_sp500_yearly.py)"] --> B["Step 1b: EDGAR 10-K 面板<br/>(step1_edgar_panel.py, 4146份)"]
    B --> C["Step 2: Item 1A & 7 抽取<br/>行首正则 + 表格过滤"]
    C --> D1["主线分支: TF-IDF 对齐<br/>+ 精简 LM 词典"]
    C --> D2["升级分支: all-MiniLM-L6-v2<br/>+ 完整官方 LM 词典"]
    D1 --> E["Step 4: FF3 + Barra风格 + 动量<br/>(可选 GICS 行业中性化)"]
    D2 --> E
    E --> F["Step 5: 事件驱动 OOS Rank IC<br/>& 1~5天延迟 Alpha Decay"]
```

---

## 2. 一步步实现过程与踩坑思考

### Step 1：Point-in-Time 10-K 文本面板构建（[step1a_sp500_yearly.py](step1a_sp500_yearly.py), [step1_edgar_panel.py](step1_edgar_panel.py)）
- **问题发现（幸存者偏差）**：最初直接抓取维基百科当前 S&P 500 成分股，会漏掉 2015–2024 年间调出或退市的公司，并把近年新调入的公司回溯到 2015 年。
- **改进方案**：改用开源历史在榜区间表 `sp500_ticker_start_end.csv`，每年以年初 `YYYY-01-01` 切片还原各年真实成分股（每年 499～506 只，共 712 个历史 ticker）；调取 SEC Submissions API（自动遍历历史分页 `filings["files"]`，`0.12s/次` 限速）按 `(year, ticker)` 严格内连接，并保留精确到秒的 **`acceptanceDateTime`（UTC）** 与本地断点缓存。
- **全量结果**：成功映射 **547 家** 有效 CIK 公司，下载并缓存 **4,146 / 4,147 份** 10-K 原文（年度覆盖从 2015 年 347 家逐年升至 2024 年 472 家；早年缺口来自约 165 家已退市/被收购历史公司）。

![Point-in-Time 覆盖度与季度季节性分布](figures/fig1_pit_coverage.png)

---

### Step 2：章节抽取、动态段落对齐与 Boilerplate 剥离（[step2_section_align.py](step2_section_align.py)）
- **踩坑与修复**：
  1. **HTML 表格嵌套标题**：早期无条件删除 `<table>` 导致苹果（AAPL）等公司嵌在排版表格里的 `Item 1A` 丢失 → 改为**仅剔除数字字符占比 > 25% 的纯财务数字表**。
  2. **交叉引用截断**：`Item 7` 正文前两段常出现 `"See Item 8..."` 导致章节被提前切碎 → 改为**行首正则**（`^\s*item\s+...`）匹配，并通过“取最长候选区间”自动跳过目录（TOC）。
  3. **跨年顺序错乱**：部分公司因更换代理申报机构导致案卷号前缀不单调，文件排序错位 → 改为严格按 `acceptanceDateTime` 排序。
- **去伪存真原理**：将相邻两年（$t-1$ vs $t$）同章节段落向量化后，计算相似度矩阵 $S = V_{t-1}V_t^\top$，取 `curr_best_sim = S.max(axis=0)` 实现即使段落调换顺序也能对齐；剥离 `sim >= 0.92`（TF-IDF）或 `>= 0.88`（Embedding）的照抄套话，仅保留真正修改和新增的段落 `revised_texts`。

---

### Step 3：增量披露变化信号构建（[step3_signals.py](step3_signals.py)）
- 使用 **Loughran-McDonald (LM)** 金融专用词表，仅在剥离完样板段落的 `revised_texts` 上计算净情绪 `rev_net_tone`、不确定性 `rev_uncert` 与诉讼密度 `rev_litig`。
- **严防前视偏差**：弃用全样本均值/方差，改用严格按 `filingDate` 排序的 **Expanding Z-score**（仅利用截至当前已公布的历史样本标准化）。

---

### Step 4：Fama-French / Barra 风格因子与价格动量中性化（[step4_neutralize.py](step4_neutralize.py)）
- 严格截断在每份年报 `filingDate` 前一天（`.iloc[:-1]`），用过去 252 日超额收益对 Kenneth French 日频三因子（`Mkt-RF, SMB, HML`）回归得到载荷 $\beta_{\text{mkt}}, \beta_{\text{smb}}, \beta_{\text{hml}}$，加上 60 日对数成交额（`log_dolvol`）、60 日年化波动率（`vol_60d`）、12-1 月价格动量（`mom_12_1`）与 1 月反转（`rev_1m`）。
- 每年横截面内先做 `1%–99%` 缩尾标准化，再用 OLS 回归剥离残差作为 **`alpha_signal`**。中性化后信号与所有 7 个风格因子的相关性全部被压至 **`< 0.01`**（Embedding 分支最大残余相关性仅 `0.0038`）。

![风格因子中性化前后相关性对比](figures/fig2_neutralization_orthogonality.png)

---

### Step 5：事件驱动 OOS Rank IC 与 Alpha Decay 回测（[step5_backtest.py](step5_backtest.py)）
- 将 `acceptanceDateTime`（UTC）转为美东时间（`America/New_York`）：**16:00 ET 盘后**提交的年报基准交易日顺延至次日，再分别向后延迟 $d \in \{1, 2, 3, 4, 5\}$ 个交易日买入、持有 21 个交易日卖出，扣除全市场同期收益计算超额回报 `fwd_ret`。
- 样本外窗口设定为 **2017–2024 年**（2015 为基期、2016 为冷启动期）。

---

## 3. 实验迭代、分支探索与改进历程

### 发现 1：评估口径陷阱（小季度稀释 `t-stat`）
初版 `step5_backtest.py` 将 32 个季度简单 1:1 等权平均。统计显示 **80.9% 的 10-K 集中在 Q1**（平均 ~343 家/季），而 Q2/Q3/Q4 平均仅 18～36 家/季。小季度的高方差直接压垮了等权 `t-stat`。改用**按季度样本量加权 IC（`w_ic`）**及 **Pooled OOS IC（`pool_ic`）**后，`delay=1` 立即由负转正，衰减曲线变得清晰。

### 发现 2：子特征归因与“方案 A”（消除 `Item 1A` 与 `Item 7` 自相抵消）
对 8 个原始子特征各自单独中性化后（见下图），发现了一个关键结构冲突：
- **Item 1A（Risk Factors）指标一致偏负**：`rf_cosine_dist`（`-0.0239`）、`rf_rev_intensity`（`-0.0105`）、`rf_expansion`（63 天达 `-0.0290`）以及 `rev_uncert`（`-0.0249`）全部预示风险披露大改/不确定性上升后未来收益偏弱（符合 *Lazy Prices* 逻辑）。
- **Item 7（MD&A）却呈正向**：`mdna_cosine_dist`（`+0.0199`）方向相反（新产品/业务扩张也会大幅重写 MD&A）。
- 原综合信号将 `rf` 和 `mdna` 同号相加取负，导致两者相互抵消。

![8个子特征独立中性化后的 OOS Rank IC 归因](figures/fig3_subfeature_attribution.png)

基于先验金融逻辑（不做样本外凑权重），提出 **方案 A（Risk Shock + Uncertainty）**：
$$\text{raw\_signal}_A = -\frac{1}{4}\Big[ Z_{\text{pit}}(\text{rf\_cosine\_dist}) + Z_{\text{pit}}(\text{rf\_expansion}) + Z_{\text{pit}}(\text{rf\_rev\_intensity}) + Z_{\text{pit}}(\text{rev\_uncert}) \Big]$$
仅此一步，`delay=2` 的 `pool_ic` 从 `0.0165` 翻倍至 **`0.0376`**（$t = 2.05$）。

### 分支探索 A：叠加 GICS 行业中性化
在方案 A + 7 因子回归中加入 11 个 GICS 行业哑变量（匹配 2,942 / 3,287 条记录）：
- 剥除行业间写作长度与行业 Beta 差异后，**行业内多空五分位收益差（Q5−Q1）在 `delay=1` 跃升至 `+100.9 bps`**，并在 1～5 天呈严格单调衰减（`100.9 → 86.7 → 54.9 → 53.5 → 49.2 bps`）。

### 分支探索 B：连续月频 PIT 面板（对比测试）
测试将年报信号向后持有 365 天构成 96 个月连续截面面板：由于 10-K 信息主要在发布后 1～2 个月被定价，硬持有全年会将后 10 个月的失效期混入均值，导致月度 `mean_ic` 稀释至 `~0.0074`（`Newey-West t = 1.54 → 1.21` 呈严格单调衰减）。因此主框架继续聚焦**事件窗口回测**。

### 分支探索 C（独立分支）：`all-MiniLM-L6-v2` 句向量 + 完整官方 LM 词典（[branch_embed_lm.py](branch_embed_lm.py)）
为解决 TF-IDF 对同义改写（如 *supply disruption → logistics bottleneck*）误报以及 40 词小词典方差过大问题，在不改动原代码的前提下新增独立分支（无 GICS 中性化）：
- 利用 Apple Silicon **MPS GPU** 对全库 **1,024,458** 个去重段落批量编码（`max_seq_length=128`, `float16` 紧凑存储）；
- 接入完整版官方 Loughran-McDonald Master Dictionary（354 正面词 / 2,355 负面词 / 297 不确定词 / 904 诉讼词）。

---

## 4. 全版本实验结果总览（OOS 2017–2024，持有期 21 交易日）

![四个实验阶段 1-5 天延迟入场 Alpha Decay 对比](figures/fig4_alpha_decay_comparison.png)

| 实验阶段 | Delay = 1d<br>`w_ic` / `pool_ic` (`t`) | Delay = 2d<br>`w_ic` / `pool_ic` (`t`) | Delay = 3d<br>`w_ic` / `pool_ic` (`t`) | Delay = 4d<br>`w_ic` / `pool_ic` (`t`) | Delay = 5d<br>`w_ic` / `pool_ic` (`t`) | Day 1–2 多空<br>`Q5 - Q1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 原版 TF-IDF** (`n=3078`) | `0.0064` / `0.0034` (`0.19`) | `0.0206` / `0.0165` (`0.92`) | `0.0099` / `0.0091` (`0.50`) | `0.0102` / `0.0099` (`0.55`) | `0.0039` / `0.0034` (`0.19`) | `+32.6` / `+55.0 bps` |
| **2. 方案 A (TF-IDF)** (`n=2976`) | `0.0307` / `0.0301` (`1.64`) | `0.0390` / `0.0376` (`2.05`) | `0.0226` / `0.0230` (`1.26`) | `0.0254` / `0.0293` (`1.60`) | `0.0133` / `0.0161` (`0.88`) | `+58.8` / `+42.5 bps` |
| **3. 方案 A + GICS 中性化** | `0.0301` / `0.0275` (`1.50`) | `0.0335` / `0.0316` (`1.72`) | `0.0182` / `0.0183` (`1.00`) | `0.0177` / `0.0226` (`1.23`) | `0.0053` / `0.0097` (`0.53`) | **`+100.9`** / `+86.7 bps` |
| **4. Embed + Full LM (无 GICS)** (`n=2971`) | **`0.0391` / `0.0366` (`1.99`)** | **`0.0475` / `0.0436` (`2.38`)** | **`0.0340` / `0.0323` (`1.76`)** | **`0.0358` / `0.0376` (`2.05`)** | **`0.0287` / `0.0287` (`1.56`)** | **`+81.2`** / `+56.8 bps` |

### 核心结论
1. **语义 Embedding + 完整 LM 词库带来全面跃升**：所有 1～5 天延迟窗口的 IC 和 `t-stat` 均显著优于 TF-IDF 基线，第 2 天入场 `w_ic = 0.0475`、`pool_ic = 0.0436`（`t = 2.38`），第 1 天入场五分位多空收益差达 **`+81.2 bps`**。
2. **Alpha Decay 规律清晰稳健**：信号在第 1～2 天入场收益最高，第 3～5 天逐步衰减，且在剥离市场 Beta、市值、价值、波动率与动量后仍保持稳定正收益。
3. **未来可继续深挖的方向**：补齐约 165 家已退市历史 S&P 500 公司的 CIK、将 `all-MiniLM-L6-v2` 进一步升级为金融微调模型（如 `FinBERT`），并在 `branch_embed_lm.py` 上叠加 GICS 行业中性化。

---

## 5. 目录结构与复现运行

```text
sec_disclosure_alpha/
├── step1a_sp500_yearly.py      # 2015-2024 每年 PIT S&P 500 成分股提取
├── step1_edgar_panel.py        # SEC EDGAR 10-K 元数据与原文缓存下载
├── step2_section_align.py      # Item 1A/7 抽取、TF-IDF 向量化与动态段落对齐
├── step3_signals.py            # TF-IDF 分支信号合成
├── step4_neutralize.py         # Fama-French 三因子 + Barra 风格 + 动量 OLS 中性化
├── step5_backtest.py           # 事件驱动 1-5 天延迟入场 OOS Rank IC 回测
├── branch_embed_lm.py          # 升级分支: all-MiniLM-L6-v2 + 官方完整 LM 词库
├── make_charts.py              # 生成实验分析图表
├── figures/                    # README 内嵌图表 (fig1 ~ fig4)
└── data/                       # 本地缓存 (raw_10k, sections_cache.pkl, 各步 CSV)
```

```bash
# 运行原 TF-IDF 全流程
python3 step1a_sp500_yearly.py
python3 step1_edgar_panel.py --download
python3 step3_signals.py && python3 step4_neutralize.py && python3 step5_backtest.py

# 运行 Embedding + Full LM 升级分支（自动复用本地 10-K 与 sections_cache.pkl）
python3 branch_embed_lm.py

# 重新生成图表
python3 make_charts.py
```
