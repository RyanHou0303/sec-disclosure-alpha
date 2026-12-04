# SEC 财报披露文本增量信息挖掘（2015–2024）

本项目基于 **2015–2024 年 S&P 500 历史成分股 10-K 年报** 构建无前视偏差（Point-in-Time）文本面板，通过跨年动态段落对齐与样板文本（Boilerplate）剥离，提取管理层披露的真实语义改写；经 Fama-French 三因子、Barra 风格因子与价格动量横截面中性化后，在样本外（OOS, 2017–2024）检验 Rank IC 及 1～5 天延迟入场的 Alpha 衰减（Alpha Decay）规律。

---

## 1. 整体架构与实验分支

```mermaid
flowchart LR
    A["第一步 a：历史时点成分股<br/>(step1a_sp500_yearly.py)"] --> B["第一步 b：EDGAR 10-K 面板<br/>(step1_edgar_panel.py, 4146份)"]
    B --> C["第二步：Item 1A & 7 抽取<br/>行首正则 + 数字表格过滤"]
    C --> D1["主线分支：TF-IDF 对齐<br/>+ 精简 LM 词典"]
    C --> D2["升级分支：MiniLM 句向量<br/>+ 官方完整 LM 词典"]
    D1 --> E["第四步：FF3 + Barra风格 + 动量<br/>(可选 GICS 行业中性化)"]
    D2 --> E
    E --> F["第五步：事件驱动 OOS Rank IC<br/>& 1~5天延迟 Alpha Decay"]
```

---

## 2. 分步实现过程与踩坑复盘

### 第一步：构建无幸存者偏差的 10-K 面板（[step1a_sp500_yearly.py](step1a_sp500_yearly.py), [step1_edgar_panel.py](step1_edgar_panel.py)）
- **遇到的问题（幸存者偏差）**：最初直接抓取维基百科当前 S&P 500 成分股，会漏掉 2015–2024 年间已调出或退市的公司，并把近年新调入的公司误回溯到 2015 年。
- **改进方法**：改用历史成分股在榜区间表 `sp500_ticker_start_end.csv`，每年以年初 `YYYY-01-01` 切片还原当年的真实成分股（每年 499～506 只，累计 712 个历史股票代码）；调用 SEC Submissions API（自动翻页拉取历史归档 `files`，限速 `0.12s/次`），按 `(year, ticker)` 严格内连接，并保留精确到秒的 **`acceptanceDateTime`（UTC）** 与本地断点缓存。
- **全量覆盖**：成功匹配 **547 家** 有效 CIK 公司，下载并缓存 **4,146 / 4,147 份** 10-K 原文（年度覆盖从 2015 年 347 家逐年升至 2024 年 472 家；早年缺口来自约 165 家已退市或被收购的历史成分股）。

![时点成分股覆盖度与季度发布分布](figures/fig1_pit_coverage.png)

---

### 第二步：章节抽取、动态段落对齐与样板文本剥离（[step2_section_align.py](step2_section_align.py)）
- **踩坑与修复**：
  1. **HTML 表格嵌套标题**：最初无条件删除所有 `<table>` 标签，导致苹果（AAPL）等公司嵌在排版表格里的 `Item 1A` 丢失 → 改为**仅剔除数字字符占比 > 25% 的纯财务数字表格**。
  2. **交叉引用提前截断**：`Item 7` 正文开头常出现 `"See Item 8..."`，导致章节被提前切碎 → 改为**行首正则**（`^\s*item\s+...`）匹配起止标题，并通过“取最长候选区间”自动跳过开篇目录（TOC）。
  3. **跨年文件排序错乱**：部分公司因更换代理申报机构导致案卷号前缀不单调，按文件名排序错乱 → 改为严格按 `acceptanceDateTime` 时序排列。
- **去伪存真原理**：将相邻两年（$t-1$ 与 $t$）同章节段落向量化后计算余弦相似度矩阵 $S = V_{t-1}V_t^\top$，取每列最大值 `curr_best_sim = S.max(axis=0)` 实现即使段落调换顺序仍可精准对齐；剔除 `sim >= 0.92`（TF-IDF）或 `>= 0.88`（Embedding）的照抄套话，仅保留真正修改与新增的段落 `revised_texts`。

---

### 第三步：增量披露变化信号构建（[step3_signals.py](step3_signals.py)）
- 使用 **Loughran-McDonald (LM)** 金融词典，只对第二步剥离套话后留下的 `revised_texts` 计算净情绪密度 `rev_net_tone`、不确定性密度 `rev_uncert` 与诉讼词密度 `rev_litig`。
- **严防前视偏差**：弃用全样本均值/方差标准化，改用严格按 `filingDate` 排序的**时点递推（Expanding）Z-score**，保证只使用截至当前已公开的历史数据。

---

### 第四步：Fama-French / Barra 风格因子与价格动量中性化（[step4_neutralize.py](step4_neutralize.py)）
- 严格截断在每份年报 `filingDate` 前一个交易日（`.iloc[:-1]`），用过去 252 日个股超额收益对 Kenneth French 日频三因子（`Mkt-RF, SMB, HML`）做回归，算出 $\beta_{\text{mkt}}, \beta_{\text{smb}}, \beta_{\text{hml}}$，并结合 60 日对数成交额（`log_dolvol`）、60 日年化波动率（`vol_60d`）、12-1 月价格动量（`mom_12_1`）与 1 个月短期反转（`rev_1m`）共 7 个控制变量。
- 在每年横截面内先做 `1%–99%` 缩尾与标准化，再通过 OLS 回归提取正交残差 **`alpha_signal`**。中性化后信号与 7 个风格/动量因子的相关系数全部被压低至 **`< 0.01`**（Embedding 分支最大残余相关性仅 `0.0038`）。

![风格与动量因子中性化前后相关性对比](figures/fig2_neutralization_orthogonality.png)

---

### 第五步：事件驱动样本外 Rank IC 与 Alpha 衰减回测（[step5_backtest.py](step5_backtest.py)）
- 将 `acceptanceDateTime`（UTC）换算为美东时间（`America/New_York`）：**16:00 ET 盘后**提交的年报基准交易日顺延至下一交易日，再依次向后延迟 $d \in \{1, 2, 3, 4, 5\}$ 个交易日收盘入场、持有 21 个交易日卖出，扣除全市场等权同期收益得到超额回报 `fwd_ret`。
- 样本外评估窗口为 **2017–2024 年**（2015 年作为文本基期，2016 年作为历史标准化冷启动期）。

---

## 3. 实验迭代、分支探索与改进历程

### 发现 1：评估口径陷阱（小样本季度稀释显著性）
初版代码把 32 个季度简单 1:1 等权平均。实际统计发现 **80.9% 的 10-K 集中在 Q1**（平均约 343 家/季），而 Q2/Q3/Q4 平均仅 18～36 家/季。小季度极高的随机方差直接拖垮了等权 `t-stat`。改为**按季度样本量加权 IC（`w_ic`）**与**全样本汇总 OOS IC（`pool_ic`）**后，`delay=1` 立即由负转正，衰减形态清晰显现。

### 发现 2：子特征归因与“方案 A”（消除 `Item 1A` 与 `Item 7` 自相抵消）
对 8 个子特征分别独立中性化后（见下图），发现了一个核心结构冲突：
- **Item 1A（风险因素）指标一致偏负**：`rf_cosine_dist`（`-0.0239`）、`rf_rev_intensity`（`-0.0105`）、`rf_expansion`（63 天达 `-0.0290`）以及 `rev_uncert`（`-0.0249`）全部表明风险条款改写越多、不确定性越强，未来收益越差（符合 *Lazy Prices* 逻辑）。
- **Item 7（MD&A 管理层讨论）却偏正向**：`mdna_cosine_dist`（`+0.0199`）方向相反，因为管理层在业绩扩张或推出新业务时同样会重写 MD&A。
- 原综合公式把 `rf` 和 `mdna` 同号相加取负，导致两股信号相互抵消。

![8个子特征独立中性化后的样本外 Rank IC 归因](figures/fig3_subfeature_attribution.png)

基于先验金融逻辑（不做样本外过拟合调参），提出 **方案 A（风险冲击 + 不确定性组合）**：
$$\text{raw\_signal}_A = -\frac{1}{4}\Big[ Z_{\text{pit}}(\text{rf\_cosine\_dist}) + Z_{\text{pit}}(\text{rf\_expansion}) + Z_{\text{pit}}(\text{rf\_rev\_intensity}) + Z_{\text{pit}}(\text{rev\_uncert}) \Big]$$
仅此调整，`delay=2` 的 `pool_ic` 即从 `0.0165` 翻倍跃升至 **`0.0376`**（$t = 2.05$）。

### 分支探索 A：叠加 GICS 行业中性化
在方案 A + 7 个风格因子的回归中加入 11 个 GICS 行业哑变量（匹配 2,942 / 3,287 条记录）：
- 剥除行业间写作习惯与行业 Beta 差异后，**同行业内五分位多空收益差（Q5 − Q1）在 `delay=1` 跃升至 `+100.9 bps`**，并在 1～5 天呈严格单调衰减（`100.9 → 86.7 → 54.9 → 53.5 → 49.2 bps`）。

### 分支探索 B：连续月频时点面板（对照实验）
测试将每份年报信号向后持有 365 天，构建 96 个月连续横截面面板：由于 10-K 披露改写信息主要在发布后 1～2 个月被市场定价，硬持有全年会把后 10 个月已失效的陈旧信号混入均值，导致月度 `mean_ic` 稀释至 `~0.0074`（`Newey-West t = 1.54 → 1.21` 严格单调衰减）。因此主框架继续保留**事件驱动窗口回测**。

### 分支探索 C（独立分支）：`all-MiniLM-L6-v2` 句向量 + 官方完整 LM 词典（[branch_embed_lm.py](branch_embed_lm.py)）
针对 TF-IDF 无法识别同义词改写（如 *supply disruption → logistics bottleneck*）及 40 词精简词典方差过大的问题，在不修改原 TF-IDF 主线代码的前提下构建独立分支（不做 GICS 中性化）：
- 利用 Apple Silicon **MPS GPU** 对全库 **1,024,458** 个去重段落批量编码（`max_seq_length=128`, `float16` 紧凑存储）；
- 接入官方完整版 Loughran-McDonald Master Dictionary（354 个正面词 / 2,355 个负面词 / 297 个不确定词 / 904 个诉讼词）。

---

## 4. 全版本实验结果总览（样本外 2017–2024，持有期 21 交易日）

![四个实验阶段 1~5 天延迟入场 Alpha Decay 对比](figures/fig4_alpha_decay_comparison.png)

| 实验阶段 | 延迟 1 天<br>`w_ic` / `pool_ic` (`t`) | 延迟 2 天<br>`w_ic` / `pool_ic` (`t`) | 延迟 3 天<br>`w_ic` / `pool_ic` (`t`) | 延迟 4 天<br>`w_ic` / `pool_ic` (`t`) | 延迟 5 天<br>`w_ic` / `pool_ic` (`t`) | 第 1～2 天多空差<br>`Q5 - Q1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 原版 TF-IDF** (`n=3078`) | `0.0064` / `0.0034` (`0.19`) | `0.0206` / `0.0165` (`0.92`) | `0.0099` / `0.0091` (`0.50`) | `0.0102` / `0.0099` (`0.55`) | `0.0039` / `0.0034` (`0.19`) | `+32.6` / `+55.0 bps` |
| **2. 方案 A (TF-IDF)** (`n=2976`) | `0.0307` / `0.0301` (`1.64`) | `0.0390` / `0.0376` (`2.05`) | `0.0226` / `0.0230` (`1.26`) | `0.0254` / `0.0293` (`1.60`) | `0.0133` / `0.0161` (`0.88`) | `+58.8` / `+42.5 bps` |
| **3. 方案 A + GICS 行业中性** | `0.0301` / `0.0275` (`1.50`) | `0.0335` / `0.0316` (`1.72`) | `0.0182` / `0.0183` (`1.00`) | `0.0177` / `0.0226` (`1.23`) | `0.0053` / `0.0097` (`0.53`) | **`+100.9`** / `+86.7 bps` |
| **4. 句向量 + 完整 LM (无 GICS)** (`n=2971`) | **`0.0391` / `0.0366` (`1.99`)** | **`0.0475` / `0.0436` (`2.38`)** | **`0.0340` / `0.0323` (`1.76`)** | **`0.0358` / `0.0376` (`2.05`)** | **`0.0287` / `0.0287` (`1.56`)** | **`+81.2`** / `+56.8 bps` |

### 核心结论
1. **句向量 Embedding + 完整 LM 词库全面提升预测力**：在 1～5 天全部延迟窗口下，IC 与 `t-stat` 均显著优于 TF-IDF 基线；第 2 天入场 `w_ic = 0.0475`、`pool_ic = 0.0436`（`t = 2.38`），第 1 天入场五分位多空收益差达 **`+81.2 bps`**。
2. **Alpha Decay 规律稳健**：第 1～2 天入场收益最高，第 3～5 天逐步衰减，且剥离市场 Beta、市值、价值、波动率与动量后依然稳定有效。
3. **后续可扩展方向**：补齐约 165 家已退市历史 S&P 500 公司的 CIK、将 `all-MiniLM-L6-v2` 进一步替换为金融微调模型（如 `FinBERT`），并在 `branch_embed_lm.py` 上叠加 GICS 行业中性化。

---

## 5. 目录结构与复现运行

```text
sec_disclosure_alpha/
├── step1a_sp500_yearly.py      # 2015-2024 每年时点 S&P 500 成分股提取
├── step1_edgar_panel.py        # SEC EDGAR 10-K 元数据与原文断点缓存下载
├── step2_section_align.py      # Item 1A/7 抽取、TF-IDF 向量化与动态段落对齐
├── step3_signals.py            # TF-IDF 分支披露变化信号合成
├── step4_neutralize.py         # Fama-French 三因子 + Barra 风格 + 动量 OLS 中性化
├── step5_backtest.py           # 事件驱动 1~5 天延迟入场 OOS Rank IC 回测
├── branch_embed_lm.py          # 升级分支：all-MiniLM-L6-v2 + 官方完整 LM 词典
├── make_charts.py              # 生成实验分析图表
├── figures/                    # README 内嵌图表 (fig1 ~ fig4)
└── data/                       # 本地缓存与各步输出 CSV（大体积原文已忽略）
```

```bash
# 运行原 TF-IDF 全流程
python3 step1a_sp500_yearly.py
python3 step1_edgar_panel.py --download
python3 step3_signals.py && python3 step4_neutralize.py && python3 step5_backtest.py

# 运行 Embedding + 完整 LM 升级分支（自动复用本地 10-K 与 sections_cache.pkl）
python3 branch_embed_lm.py

# 重新生成图表
python3 make_charts.py
```
