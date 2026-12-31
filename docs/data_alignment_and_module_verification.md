# `huijun` Data Alignment and Core Module Verification Guide

`huijun` is an open-source Python reference implementation and honesty-first verification workflow for small-sample preclinical drug-sensitivity analysis (anchored to exogenous $GR_{\max}$). Its goal is not a commercial platform or clinical decision engine, but encoding leakage guards, explicit refusal-to-fit (`InsufficientDataError`), and boundary statements into reproducible code.

## 1. Positioning and Hard Boundaries

* **Positioning**: Academic/individual reference implementation and negative-control fixture that prioritizes falsifiable verification over victory narratives.
* **Prior handling**: Traditional framing ("sovereign-minister-assistant-courier") is never treated as fixed Western-drug weights or validated law; when invoked, it is downgraded to testable functional-role priors (role prior / functional role grammar).
* **Hard boundaries**:
  * Static baseline expression $\neq$ perturbation response
  * Single-agent coverage $\neq$ combination synergy
  * Hand-crafted mock cases posing as frozen scorecards, self-hashes of outputs, or dead state-machine paths are rejected as proof of validity.

## 2. Core Modules and Method Contracts

* **Data & feature alignment (`src/huijun/data.py`)**: Loads HMS LINCS $GR_{\max}$ tables (`Screen20269_HeiserDS2.xlsx` HR+ subset, `Screen20344_DrugSensitivity2.xlsx`), aligns cell lines via DepMap `Model.csv` using a single canonicalizer (`canon`), and extracts baseline `arrest`/`kill` expression axes (optional local MSigDB Hallmark GMT), `naive_global_shift`, mutation flags, and optional copy-number features.
* **Method X (`src/huijun/scorecard.py`)**: Fits `AxisScaler`, interaction terms, and the logistic scorecard strictly on the calibration split before freezing; evaluates calibrated probabilities, Brier score, Brier skill, and false-positive/false-negative shifts relative to the naive baseline; raises `InsufficientDataError` on single-class or underpowered splits.
* **Method Y (`src/huijun/combo.py`)**: Computes single-agent hit union coverage, lift over best single agent, and pairwise overlap via inclusion-exclusion (`union_ie == union_direct` by identity), strictly as a descriptive coverage metric rather than intracellular combination synergy.
* **CV & multiple testing (`src/huijun/cv.py`)**: Computes thresholds and scaling inside folds across `prior`, `arrest`, `kill`, `axes`, `mut`, and `axes+mut`, paired with permutation tests and Benjamini-Hochberg `perm_q`.
* **Workflows & controls (`tools/`)**: `run_hr_her2neg_brief.py` (HR+ five-step workflow), `prism_broad_generalization.py` (PRISM breadth control), `gdsc_combos_negative_control.py` (GDSC Combos negative control), and `check_permutation_calibration.py` (null-calibration check).

## 3. Role of the Five Data Resources in `huijun`

| Resource | Tier & Format | Readout & Endpoint | HR+ / Breast Fit | True Role in `huijun` |
| :--- | :--- | :--- | :--- | :--- |
| **HMS LINCS #20269** | Single-agent, cognate panel | $GR_{\max}$, $GR_{50}$, $GR_{\mathrm{AOC}}$ | High | **Primary validation set**: tests `scorecard.py` freezing/calibration and `combo.py` coverage |
| **HMS LINCS #20344** | Single-agent, high-content imaging | GR metrics + `Death_AUC` | Low-Med | **Orthogonal death anchor**: checks whether $GR_{\max} \le -0.10$ reflects actual cell kill |
| **DepMap PRISM** | Pooled barcoded screen | $\log_2\text{FC}$ viability readout | High (alignment) | **Breadth generalization control**: expands coverage, lacks `Death_AUC`, never merged into HR+ leaderboards |
| **GDSC Combos (GDSC²)** | Combination matrix + single-agent AUC | Synergistic wells / $\Delta\text{MaxE}$ | Med-High | **Mechanism negative control**: contrasts single-agent coverage vs synergy; never tunes `prob_threshold` |
| **DrugComb** | Multi-source combo matrices | Synergy scores & inhibition | Med | **External control / schema fixture**: cannot substitute for `combo.py` synergy claims |
| **MSigDB (Hallmark)** | Gene-set dictionary | No experimental readout | General | **External axis source**: supplies `arrest`/`kill` gene sets; does not fix batch noise |

## 4. Step-by-Step Verification Checklist for `scorecard.py` and `combo.py`

### 4.1 `scorecard.py`

1. **`canon` single source**: Confirm no duplicate `canon` copy drifts from `huijun.data.canon` (or package export).
2. **`AxisScaler` leakage guard**: Verify mean and sample std (`ddof=1`, fallback `1.0` on degenerate variance) come strictly from `cal`; `transform` only shifts/scales `test`.
3. **`fit_method_x` refusal & regularization**: Single-class or sub-threshold splits (without `allow_small=True`) must raise `InsufficientDataError`; verify regularization semantics stay aligned with `cv.py` (avoiding unintended `alpha=1/c_value` drift).
4. **`FrozenScorecard.predict` / `evaluate`**: Verify `[z_arrest, z_kill, z_arrest * z_kill]`, `naive_hit`, `scorecard_kill_hit`, splitting `naive_unconfirmed` into `rescued_false_positive` and `missed_kill`, and safe `brier_skill` handling when `brier_prior` is `0` or `NaN`.
5. **`split_cal_test` & `run_method_x`**: Cell-line-level splits without cross-row leakage; repeated splits diagnose stability only, not generalization CIs.

### 4.2 `combo.py`

1. **`coverage_inclusion_exclusion`**: For $n \ge 1, k \ge 2$, confirm inclusion-exclusion matches `union_direct` within tolerance and guards division-by-zero (`0.0` overlap when `min(singles[i], singles[j]) == 0`).
2. **`run_method_y` alignment & missingness**: Punctuation-insensitive drug matching, explicit missing-drug warnings, pivoting by `line_key` over complete lines, and safe `None` on empty intersection.
3. **Boundary labeling**: Outputs and docs explicitly mark single-agent $GR_{\max}$ coverage rather than DrugComb/GDSC Combos synergy claims.

## 5. Recommended Execution Order

1. Run synthetic and non-realdata unit tests first to verify `scorecard.py` and `combo.py` contracts.
2. Run primary HR+ validation with `#20269` (`tools/run_hr_her2neg_brief.py` $\rightarrow$ `outputs_hr_positive/`).
3. Run orthogonal death-anchor checks on overlapping `#20344` lines.
4. Run breadth and negative controls separately (`prism_broad_generalization.py`, `gdsc_combos_negative_control.py`) with isolated outputs.

---

# `huijun` 数据对齐与核心模块验证指南

`huijun` 是一套面向临床前小样本药敏分析（以 $GR_{\max}$ 为外源锚点）的开源 Python 参考实现与诚实性验证工作流。它的核心目标不是商业化平台或临床决策引擎，而是把防泄漏、显式拒拟合（`InsufficientDataError`）与边界声明写进可复现代码里。

## 1. 定位与硬边界

* **定位**：学术/个人级参考实现与负向对照夹具，把“可证伪验证”放在“报喜”之前。
* **先验处理**：“君臣佐使”不作为西药固定权重或已验证定律，仅在必要时降级为可检验的功能角色先验（role prior / functional role grammar）。
* **核心硬边界**：
  * 静态基线表达 $\neq$ 扰动响应
  * 单药覆盖 $\neq$ 联合协同
  * 禁止用手写假用例冒充冻结评分卡、输出自哈希或状态机死路径来充当验证通过。

## 2. 核心模块与方法契约

* **数据与特征对齐（`src/huijun/data.py`）**：加载 HMS LINCS $GR_{\max}$ 表（`Screen20269_HeiserDS2.xlsx` HR+ 子集、`Screen20344_DrugSensitivity2.xlsx`），通过 DepMap `Model.csv` 做去标点细胞系对齐（单一真源 `canon`），提取基线表达的 `arrest`/`kill` 双轴（可选本地 MSigDB Hallmark GMT）、`naive_global_shift`、突变标记与可选拷贝数特征。
* **Method X（`src/huijun/scorecard.py`）**：在标定切分（calibration split）内部拟合 `AxisScaler`、交互项与逻辑回归评分卡并冻结；评估校准后概率、Brier 评分、Brier Skill 与相对朴素基线的误报/漏报变化；单类或样本不足时显式抛出 `InsufficientDataError`。
* **Method Y（`src/huijun/combo.py`）**：用包含-排除原理统计单药命中并集、最佳单药提升与两两重叠度；恒等满足 `union_ie == union_direct`，明确为描述性覆盖指标而非细胞内联用协同。
* **CV 与多重检验（`src/huijun/cv.py`）**：在折内计算阈值与标准化，对比 `prior`、`arrest`、`kill`、`axes`、`mut`、`axes+mut`，配合置换检验与 Benjamini-Hochberg `perm_q`。
* **工作流与对照脚本（`tools/`）**：`run_hr_her2neg_brief.py`（HR+ 五步验证）、`prism_broad_generalization.py`（PRISM 广度泛化对照）、`gdsc_combos_negative_control.py`（GDSC Combos 负向对照）、`check_permutation_calibration.py`（零分布校准抽检）。

## 3. 五类数据资源在 `huijun` 中的角色

| 资源 | 层级与形态 | 读数与终点 | HR+ / 乳腺适配度 | 在 `huijun` 中的真实角色 |
| :--- | :--- | :--- | :--- | :--- |
| **HMS LINCS #20269** | 单药、同源面板 | $GR_{\max}$、$GR_{50}$、$GR_{\mathrm{AOC}}$ | 高 | **主验证集**：测 `scorecard.py` 冻结、校准与 `combo.py` 单药覆盖 |
| **HMS LINCS #20344** | 单药、高内涵成像 | GR 指标 + `Death_AUC` | 低–中 | **正交死亡锚点**：检验 $GR_{\max} \le -0.10$ 是否对应实际杀伤 |
| **DepMap PRISM** | 池化条形码单药复筛 | $\log_2\text{FC}$ 活性读数 | 高（对齐友好） | **广度泛化对照**：补覆盖面，缺显微 `Death_AUC`，不混入 HR+ 胜出榜 |
| **GDSC Combos (GDSC²)** | 组合矩阵与单药 AUC | 协同孔计数 / $\Delta\text{MaxE}$ | 中–高 | **组合机制负向对照**：核对单药覆盖与联合协同落差，不调 `prob_threshold` |
| **DrugComb** | 多源汇编组合矩阵 | 协同分值与抑制率 | 中 | **外部对照 / Schema 压力夹具**：不能替 `combo.py` 证明协同 |
| **MSigDB (Hallmark)** | 基因集词典 | 无实验读数 | 通用 | **外挂特征轴定义源**：提供 `arrest`/`kill` 基因集，不修复批次噪声 |

## 4. `scorecard.py` 与 `combo.py` 逐步验证清单

目标是确认每一步计算与防泄漏契约都达到 `huijun` 的设计标准：

### 4.1 `scorecard.py` 核查点

1. **`canon` 一致性**：确认模块内不再维护独立 `canon` 副本，统一收敛到 `huijun.data.canon`（或包导出），避免多处漂移。
2. **`AxisScaler` 防泄漏**：核对均值与样本标准差（`ddof=1`，退化方差回退 `1.0`）仅从 `cal` 拟合；`transform` 对 `test` 只做平移缩放。
3. **`fit_method_x` 拒拟合与正则化语义**：单类、低于 `min_rows`/`min_per_class`（未设 `allow_small=True`）必须抛 `InsufficientDataError`；核对正则化强度参数语义与 `cv.py` 保持一致（避免误用 `alpha=1/c_value` 导致契约偏差）。
4. **`FrozenScorecard.predict` / `evaluate`**：核对特征列 `[z_arrest, z_kill, z_arrest * z_kill]`、`naive_hit`、`scorecard_kill_hit`、`naive_unconfirmed` 拆分为 `rescued_false_positive` 与 `missed_kill` 的布尔逻辑，以及 `brier_skill` 在 `brier_prior == 0` 或 `NaN` 时的边界处理。
5. **`split_cal_test` 与 `run_method_x`**：细胞系级切分不跨行泄漏；重复切分结果仅作稳定性诊断，不冒充泛化置信区间。

### 4.2 `combo.py` 核查点

1. **`coverage_inclusion_exclusion`**：对 $n \ge 1, k \ge 2$ 校验包含-排除计算结果与 `union_direct` 在浮点容差内一致；除零保护（`min(singles[i], singles[j]) == 0` 时重叠度为 `0.0`）。
2. **`run_method_y` 对齐与缺口处理**：去标点匹配药物名、显式打印缺失药物、按 `line_key` 透视后仅保留全量测量细胞系；空交集时安全返回 `None`。
3. **边界声明**：输出与文档明确标注为单药 $GR_{\max}$ 覆盖度，不直接用于 DrugComb / GDSC Combos 协同宣称。

## 5. 推荐执行顺序

1. **先跑合成与非实测单测**：验证 `scorecard.py`、`combo.py` 契约与拒拟合路径。
2. **用 `#20269`（HR+）跑主验证**：核对 `tools/run_hr_her2neg_brief.py` 与 `outputs_hr_positive/`。
3. **用 `#20344` 做死活对照**：检查重叠细胞系上的 `Death_AUC` 与截断翻转。
4. **最后跑广度与负向对照**：分别执行 `prism_broad_generalization.py` 与 `gdsc_combos_negative_control.py`，各自落盘并独立解读。