# huijun

> Named in honor of Hui Jun — echoing *Jun* (君), the anchor role in multi-component design.


[English](#part-1-english) · [中文](#part-2-%E4%B8%AD%E6%96%87)

---

## Part 1: English

An **anti-leakage, falsifiability-first quantitative framework** for AI-driven drug discovery and multi-agent combination design—turning **Jun / Chen / Zuo (君臣佐使)** from poetic folklore into **testable functional-role grammar**, **frozen calibration scorecards**, and **audited coverage attribution** for HMS LINCS GRmax & GDSC Combos.

Research use only; not for clinical or treatment decisions.

### Position in AI Drug Discovery

Modern AI drug discovery rarely fails for lack of model capacity; it fails from **label leakage, uncalibrated small-$n$ optimism, and conflating coverage with synergy**. `huijun` is designed as a **governance & verification anchor** alongside generative/screening stacks:

* **Role-aware combination grammar (Jun / Chen / Zuo as testable priors)**: Rather than treating classical formulation concepts as fixed chemical weights or unverified laws, `huijun` frames multi-agent design around verifiable roles—**anchor/primary kill** (*Jun*), **complementary/orthogonal modulation** (*Chen*), and **supporting/buffering or redundancy checks** (*Zuo* / *Shi*)—so teams can distinguish true marginal lift from duplicated single-agent hits.
* **Separation of cytostasis vs. lethality**: Prevents "arrest-as-kill" illusions by anchoring on exogenous `GRmax` cutoffs and contrasting baseline expression axes against perturbation outcomes.
* **Epistemic discipline & refusal-to-fit**: Explicit `InsufficientDataError` guards, permutation testing with Benjamini–Hochberg `perm_q`, and provenance logging make *when not to claim* a first-class engineering output.

### Why `huijun`

High-throughput perturbation and drug screens often blur **cytostatic growth arrest** (slowing proliferation without net cell loss) with **true cell killing (`GRmax <= cutoff`)**, or over-read raw hit counts and unadjusted p-values on small panels.

`huijun` organizes screening evaluation around three complementary questions using baseline CCLE expression (and optional somatic mutations):

| Analysis | Core Question | Role Grammar / Audit Lens | Module |
| --- | --- | --- | --- |
| **Method X** | Does a 2-D (`arrest` × `kill`) logistic scorecard, frozen on a calibration split, separate true kills and reject naive "global shift" hits? | Calibration & anti-leakage gate for primary-kill (*Jun*) scoring | `scorecard.py` |
| **CV comparison** | Do `axes`, `mut`, and `axes+mut` beat `prior` / single-axis baselines under repeated stratified CV and permutation testing with BH FDR control? | Hypothesis falsification & feature-bloat guard | `cv.py` |
| **Method Y** | How much population coverage does a multi-drug set achieve (inclusion-exclusion over single-agent hits vs. best single agent and pairwise overlap)? | Redundancy vs. marginal-lift audit across candidate roles | `combo.py` |

* **Strict leakage control**: Scaling, label cutoffs, thresholds, and models are fitted on calibration/training rows only.
* **Mechanism & role perspective**: Separating arrest vs. kill readouts—and distinguishing broad set coverage from true marginal lift or synergy (checking whether an added component truly plays a distinct *Jun / Chen / Zuo* role rather than duplicating an already saturated agent)—keeps AI-prioritized combinations grounded.

### Install, Test, and Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest

huijun --gr-xlsx data/Screen20344_DrugSensitivity2.xlsx \
       --expr data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv \
       --model data/Model.csv --mutations data/OmicsSomaticMutations.csv \
       --drugs Cisplatin Alpelisib/BYL719 Palbociclib/PD0332991 \
       --mut-genes PIK3CA PTEN TP53 RB1 --n-perm 500 --repeats 5
# one analysis only:  --analysis method_x | cv | method_y      (default: all)
# real Hallmark sets: --gmt h.all.vXXXX.Hs.symbols.gmt
```

`python -m huijun ...` is equivalent.

### Inputs & Outputs

* **GR sensitivity table**: Sheet `Data` with `Cell_Line`, `Drug Name`, and `GRmax` (HMS LINCS exports). Duplicate rows are averaged; non-finite values are dropped.
* **DepMap / CCLE tables**: `Model.csv` (`ModelID`, `StrippedCellLineName`) and expression matrix with `SYMBOL (id)` gene columns (`IsDefaultEntryForModel` supported in newer releases).
* **Optional somatic mutations & copy number**: `OmicsSomaticMutations.csv` (`ModelID`, `HugoSymbol`, `VariantInfo`, ignoring silent variants; cell lines absent across all compared models are dropped consistently for identical row alignment) and copy-number tables (`OmicsCNGene.csv` or `OmicsCNGeneWGS.csv`).
* **Name normalization**: Cell-line names are matched after stripping punctuation (`MDA-MB-231` = `MDAMB231`), with unmatched lines reported.
* **Outputs (`--out-dir`, default `outputs/`)**: `features.csv`, `method_x_test_<DRUG>.csv` (per-line scores + provenance), `method_x_repeats_<DRUG>.csv`, and `cv_results.csv` (`perm_p`, `perm_q`, `null_auc_mean`).

### Reading Results

* **Null baseline & FDR**: Pooled out-of-fold AUC under a null model can sit **below 0.5**; compare against `null_auc_mean` and rely on BH-adjusted `perm_q` rather than raw p-values alone.
* **Absolute vs. relative cutoffs**: Method X uses an **absolute** kill cutoff (`GRmax <= --x-cutoff`, default `-0.10`). Drugs dominated by cytostatic responses without enough kills are skipped with a message—use CV (relative training-fold labels) to inspect them.
* **Provenance & global shift**: `prob_threshold` is user-specified and logged in provenance rather than learned; `naive_global_shift` (`mean |expression - pan-CCLE median|` across axis genes) serves as a baseline check against generic expression shifts.
* **Coverage vs. synergy**: Method Y reports descriptive set coverage via inclusion-exclusion (matching direct union count); high single-agent coverage or union coverage does **not** by itself prove combination synergy or marginal lift over the strongest single agent.

### HR+/HER2− Slice Analysis & Model Audit

`tools/run_hr_her2neg_brief.py` runs a focused check on an HR+ breast cancer slice across `Screen20269` and `Screen20344`, pairing drug response summaries with small-sample CV, permutation/BH testing, and cross-drug comparisons.

```bash
python tools/run_hr_her2neg_brief.py \
  --gr-20269 data/Screen20269_HeiserDS2.xlsx \
  --gr-20344 data/Screen20344_DrugSensitivity2.xlsx \
  --expr data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv \
  --model data/Model.csv \
  --mutations data/OmicsSomaticMutations.csv \
  --cn data/OmicsCNGene.csv \
  --out-dir outputs_hr_plus \
  --n-perm 100
```

Generated files in `--out-dir`: `hr_plus_features.csv`, `hr_plus_cv_results.csv`, `hr_plus_method_x_exploratory.csv`, `hr_plus_20344_grmax_matrix.csv`, `hr_plus_20344_control_summary.csv`, and `hr_plus_summary.json`.

#### 1. Sample Funnel & Method Y Coverage (`n = 11` complete HR+ lines, `GRmax <= -0.1`)

* **Alignment**: `14` HR+ lines in `Screen20269` -> `11` matched to CCLE baseline features (`600MPE`, `LY2`, and `ZR75B` unmatched; mutation counts: `PIK3CA=4`, `PTEN=3`, `TP53=6`, `RB1=0`); `n = 10` evaluated in CV.
* **Single-agent hit rates (`GRmax <= -0.1`)**: `Temsirolimus` `100.0%` (`11/11`), `Everolimus` `90.9%` (`10/11`), `(Z)-4-Hydroxytamoxifen` `54.5%` (`6/11`), `Sirolimus` `27.3%` (`3/11`).
* **Inclusion-exclusion union metrics**: union coverage `100.0%` | best single-agent coverage `100.0%` | lift over best single agent `+0.0%` | max pairwise overlap `100.0%`.

#### 2. Repeated Stratified CV & Permutation Testing (`n = 10` per drug)

| Drug (`mode`, `pos/total`) | Spec | AUC | `auc_sd_repeats` | Brier | `null_auc_mean` | `perm_p` | `perm_q` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Everolimus** (`quantile`, `3/10`) | `prior` | 0.368 | 0.175 | 0.247 | 0.396 | — | — |
|  | `arrest` | 0.283 | 0.151 | 0.292 | 0.473 | 0.802 | 0.802 |
|  | `kill` | 0.856 | 0.084 | 0.180 | 0.449 | 0.050 | 0.371 |
|  | `axes` | 0.415 | 0.089 | 0.294 | 0.480 | 0.644 | 0.802 |
|  | `mut` | 0.510 | 0.140 | 0.244 | 0.475 | 0.485 | 0.802 |
|  | `axes+mut` | 0.456 | 0.108 | 0.285 | 0.493 | 0.604 | 0.802 |
| **Temsirolimus** (`quantile`, `3/10`) | `prior` | 0.502 | 0.099 | 0.226 | 0.430 | — | — |
|  | `arrest` | 0.267 | 0.165 | 0.289 | 0.462 | 0.792 | 0.802 |
|  | `kill` | 0.324 | 0.155 | 0.247 | 0.494 | 0.733 | 0.802 |
|  | `axes` | 0.573 | 0.258 | 0.231 | 0.509 | 0.366 | 0.785 |
|  | `mut` | 0.487 | 0.127 | 0.234 | 0.465 | 0.455 | 0.802 |
|  | `axes+mut` | 0.593 | 0.202 | 0.230 | 0.516 | 0.347 | 0.785 |
| **(Z)-4-Hydroxytamoxifen** (`abs`, `5/10`) | `prior` | 0.360 | 0.000 | 0.267 | 0.360 | — | — |
|  | `arrest` | 0.296 | 0.155 | 0.300 | 0.467 | 0.733 | 0.802 |
|  | `kill` | 0.784 | 0.074 | 0.191 | 0.377 | 0.030 | 0.371 |
|  | `axes` | 0.680 | 0.072 | 0.226 | 0.451 | 0.178 | 0.535 |
|  | `mut` | 0.672 | 0.093 | 0.237 | 0.408 | 0.178 | 0.535 |
|  | `axes+mut` | 0.704 | 0.115 | 0.209 | 0.454 | 0.158 | 0.535 |

#### 3. Method X Exploratory & `Screen20344` Overlap (`CAMA1`, `HCC1428`, `MCF7`, `T47D`)

* **Method X (`GRmax <= -0.1`)**: `Everolimus` and `Temsirolimus` skipped (`pos=10, neg=0`); `(Z)-4-Hydroxytamoxifen` (`cal=6 / test=4`) yielded test `roc_auc = 0.250`, `brier_skill = -0.345`.
* **`Screen20344` descriptive hits (`GRmax <= -0.1`)**: `Taselisib/GDC0032` `3/4`, `Abemaciclib/LY2835219` `1/4`, `Palbociclib/PD0332991` `0/4`, `Alpelisib/BYL719` `0/4`.

#### 4. Takeaways

* **Clinical reputation vs. hard-kill readouts (`n = 4–11`)**: Small-panel hard `GRmax` cutoffs do not map 1-to-1 onto clinical reputation, tolerability, or isoform selectivity.
* **Multiple testing & small-$n$ fragility**: Nominal `perm_p` values (`0.050`, `0.030`) do not survive BH FDR control (`min perm_q = 0.371`).
* **Feature bloat, split variance, and non-synergistic coverage**: Adding features to Everolimus cut CV AUC by `0.400` (`0.856 -> 0.456`), and a `100.0%` union with `+0.0%` lift reflects redundancy rather than synergy.

### Known Limits & Docs

Small per-drug sample sizes (\~25–40 lines in broader runs, \~10–11 in the HR+ slice), compact default gene sets (\~16 genes per axis; use `--gmt`), p53-dependent arrest effects, and baseline-only expression proxies constrain generalization.

* Verification & dataset roles: [Data Alignment and Core Module Verification Guide](docs/data_code_test_steps.md)
* Layout: `src/huijun/` (`data.py`, `cv.py`, `scorecard.py`, `combo.py`, `cli.py`, `__main__.py`), `tests/`, `tools/` (`run_hr_her2neg_brief.py`, `prism_broad_generalization.py`, `gdsc_combos_negative_control.py`, `check_permutation_calibration.py`).

---

## Part 2: 中文

面向 AI 制药与多组分组合设计的**防泄漏、可证伪优先定量框架**——将**君臣佐使**从修辞隐喻转化为**可检验的功能角色语法**、**冻结校准评分卡**与**可审计的覆盖度归因**，用于 HMS LINCS `GRmax` 药敏响应分析。

仅供科研使用，不用于临床或治疗决策。

### 在 AI 制药中的定位

现代 AI 制药很少死于模型容量不足，而常败于**标签泄漏、小样本下的过度乐观校准，以及把覆盖度误判为协同**。`huijun` 定位为生成与筛选管线旁的**治理与验证锚点**：

* **角色化组合语法（将君臣佐使降级为可检验先验）**：不把经典配伍概念当成固定化学权重或已证定律，而是围绕可核查角色拆解——锚定/主杀（*君*）、互补/正交调节（*臣*）、缓冲/冗余核对（*佐*/*使*）——帮助团队区分真实边际提升与单药命中重复。
* **抑增殖与真杀伤分离**：以绝对 `GRmax` 阈值作外源锚点，对照基线表达轴与扰动结局，避免“把停滞当杀伤”。
* **认识论纪律与显式拒拟合**：通过 `InsufficientDataError`、置换检验与 Benjamini–Hochberg `perm_q` 及溯源记录，把“何时不该下结论”变成一等工程产物。

### 为什么是 `huijun`

高通量扰动与药敏筛选常把**细胞周期停滞**混同于**净杀伤（`GRmax <= cutoff`）**，或在中小面板上过度解读原始命中率与未校正 p 值。`huijun` 基于 CCLE 基线表达（及可选体细胞突变），围绕三个互补问题组织评估：

| 分析 | 核心问题 | 角色语法与审计视角 | 模块 |
| --- | --- | --- | --- |
| **Method X** | 冻结在标定切分上的二维（`arrest` × `kill`）逻辑评分卡，能否区分真杀伤并拒绝朴素“全局偏移”命中？ | 主杀（*君*）评分的校准与防泄漏闸门 | `scorecard.py` |
| **CV 对比** | 在重复分层交叉验证与 BH FDR 控制的置换检验下，`axes`、`mut`、`axes+mut` 是否优于 `prior` / 单轴基线？ | 假设证伪与特征膨胀守卫 | `cv.py` |
| **Method Y** | 多药集合的总体覆盖度有多高（包含-排除并集相对最佳单药的提升与两两重叠）？ | 候选角色间的冗余度与边际提升审计 | `combo.py` |

### 安装、测试与运行

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest

huijun --gr-xlsx data/Screen20344_DrugSensitivity2.xlsx \
       --expr data/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv \
       --model data/Model.csv --mutations data/OmicsSomaticMutations.csv \
       --drugs Cisplatin Alpelisib/BYL719 Palbociclib/PD0332991 \
       --mut-genes PIK3CA PTEN TP53 RB1 --n-perm 500 --repeats 5
```

### 输入、输出与结果解读

* **输入与对齐**：HMS LINCS `GRmax` 表格（去重均值、剔除无穷/缺失）、DepMap `Model.csv` 与表达矩阵、可选体细胞突变/拷贝数表，以及去标点细胞系名称对齐（如 `MDA-MB-231` = `MDAMB231`）。
* **输出（`--out-dir`，默认 `outputs/`）**：`features.csv`、`method_x_test_<DRUG>.csv`、`method_x_repeats_<DRUG>.csv` 与 `cv_results.csv`（含 `perm_p`、`perm_q`、`null_auc_mean`）。
* **解读红线**：零分布 AUC 可低于 0.5，优先看 `null_auc_mean` 与 BH `perm_q`；抑增殖为主的药物会触发 Method X 跳过并改走 CV；`prob_threshold` 为显式溯源参数；覆盖度不等于协同。

### HR+/HER2− 切片审计与核心结论

运行 `tools/run_hr_her2neg_brief.py`（产物见 `outputs_hr_plus/`：`hr_plus_features.csv`、`hr_plus_cv_results.csv`、`hr_plus_method_x_exploratory.csv`、`hr_plus_20344_grmax_matrix.csv`、`hr_plus_20344_control_summary.csv`、`hr_plus_summary.json`）：

* **样本漏斗与覆盖度（`n = 11`）**：`Screen20269` 14 系对齐 11 系（`Temsirolimus` 100.0%、`Everolimus` 90.9%、`(Z)-4-Hydroxytamoxifen` 54.5%、`Sirolimus` 27.3%）；并集覆盖 100.0%，相对最佳单药提升 `+0.0%`，体现冗余而非协同。
* **统计与跨平台对照**：`n = 10` CV 中名义 `perm_p`（0.050、0.030）均未通过 BH 校正（`min perm_q = 0.371`）；给 Everolimus 叠加特征使 CV AUC 下降 `0.400`（`0.856 -> 0.456`）；`Screen20344` 重叠 4 系下 `Taselisib/GDC0032` 为 `3/4`，`Abemaciclib` 为 `1/4`，`Palbociclib` 与 `Alpelisib` 均为 `0/4`。

### 已知局限与文档入口

单药样本量偏小、默认轴基因集精简（可用 `--gmt` 替换）、p53 相关停滞影响及仅用基线表达的局限均需在报告中保留。

* 验证与数据层级指南：[Data Alignment and Core Module Verification Guide](docs/data_code_test_steps.md)
* 目录结构：`src/huijun/`（`data.py`、`cv.py`、`scorecard.py`、`combo.py`、`cli.py`、`__main__.py`）、`tests/`、`tools/`（`run_hr_her2neg_brief.py`、`prism_broad_generalization.py`、`gdsc_combos_negative_control.py`、`check_permutation_calibration.py`）。

## Citation

If you use `huijun` in your work, please cite release `v0.2.1.8` and its Zenodo archive:

- DOI: `https://doi.org/10.5281/zenodo.25831530`
- Repository: `https://github.com/patrickxli/huijun`

```bibtex
@software{li_huijun_2026,
  author       = {Li, Patrick X.},
  title        = {huijun},
  version      = {0.2.1.8},
  year         = {2026},
  doi          = {10.5281/zenodo.25831530},
  url          = {https://github.com/patrickxli/huijun}
}
