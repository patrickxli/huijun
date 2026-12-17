# huijun

> Named in honor of Hui Jun — echoing *Jun* (君), the anchor role in multi-component design.

Leakage-safe biomarker scorecards, cross-validation, and coverage/attribution analysis for HMS LINCS `GRmax` drug response, built around **transparent biological axes, strict fit-on-train/calibration discipline, and explicit statistical boundaries** rather than opaque black-box scoring.

Research use only; not for clinical or treatment decisions.

---

## Why `huijun`

High-throughput perturbation and drug screens often blur **cytostatic growth arrest** (slowing proliferation without net cell loss) with **true cell killing (`GRmax <= cutoff`)**, or over-read raw hit counts and unadjusted p-values on small panels.

`huijun` organizes screening evaluation around three complementary questions using baseline CCLE expression (and optional somatic mutations):

| Analysis | Core Question | Module |
|---|---|---|
| **Method X** | Does a 2-D (`arrest` × `kill`) logistic scorecard, frozen on a calibration split, separate true kills and reject naive "global shift" hits? | `scorecard.py` |
| **CV comparison** | Do `axes`, `mut`, and `axes+mut` beat `prior` / single-axis baselines under repeated stratified CV and permutation testing with BH FDR control? | `cv.py` |
| **Method Y** | How much population coverage does a multi-drug set achieve (inclusion-exclusion over single-agent hits vs. best single agent and pairwise overlap)? | `combo.py` |

* **Strict leakage control**: Scaling, label cutoffs, thresholds, and models are fitted on calibration/training rows only.
* **Mechanism & role perspective**: Separating arrest vs. kill readouts—and distinguishing broad set coverage from true marginal lift or synergy (analogous to checking whether an added component truly plays a distinct *Jun / Chen / Zuo*—anchor, complementary, or supporting—role rather than duplicating an already saturated agent)—keeps claims grounded.

---

## Install, Test, and Run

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

---

## Inputs & Outputs

### Inputs
- **GR sensitivity table**: Sheet `Data` with `Cell_Line`, `Drug Name`, and `GRmax` (HMS LINCS exports). Duplicate rows are averaged; non-finite values are dropped.
- **DepMap / CCLE tables**: `Model.csv` (`ModelID`, `StrippedCellLineName`) and expression matrix with `SYMBOL (id)` gene columns (`IsDefaultEntryForModel` supported in newer releases).
- **Optional somatic mutations & copy number**: `OmicsSomaticMutations.csv` (`ModelID`, `HugoSymbol`, `VariantInfo`, ignoring silent variants; cell lines absent across all compared models are dropped consistently for identical row alignment) and copy-number tables (`OmicsCNGene.csv` or `OmicsCNGeneWGS.csv`).
- **Name normalization**: Cell-line names are matched after stripping punctuation (`MDA-MB-231` = `MDAMB231`), with unmatched lines reported.

### Outputs (`--out-dir`, default `outputs/`)
`features.csv`, `method_x_test_<DRUG>.csv` (per-line scores + provenance), `method_x_repeats_<DRUG>.csv`, and `cv_results.csv` (`perm_p`, `perm_q`, `null_auc_mean`).

---

## Reading Results

- **Null baseline & FDR**: Pooled out-of-fold AUC under a null model can sit **below 0.5**; compare against `null_auc_mean` and rely on BH-adjusted `perm_q` rather than raw p-values alone.
- **Absolute vs. relative cutoffs**: Method X uses an **absolute** kill cutoff (`GRmax <= --x-cutoff`, default `-0.10`). Drugs dominated by cytostatic responses without enough kills are skipped with a message—use CV (relative training-fold labels) to inspect them.
- **Provenance & global shift**: `prob_threshold` is user-specified and logged in provenance rather than learned; `naive_global_shift` (`mean |expression - pan-CCLE median|` across axis genes) serves as a baseline check against generic expression shifts.
- **Coverage vs. synergy**: Method Y reports descriptive set coverage via inclusion-exclusion (matching direct union count); high single-agent coverage or union coverage does **not** by itself prove combination synergy or marginal lift over the strongest single agent.

---

## HR+/HER2− Slice Analysis & Model Audit

`tools/run_hr_her2neg_brief.py` runs a focused check on an HR+ breast cancer slice across `Screen20269` and `Screen20344`, pairing drug response summaries with small-sample CV, permutation/BH testing, and cross-drug comparisons.

### Running the Script

Run from the repository root after installing `huijun` (override `--cn` if using `OmicsCNGeneWGS.csv`):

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

### Raw Run Results

#### 1. Sample Funnel & Method Y Coverage (`n = 11` complete HR+ lines, `GRmax <= -0.1`)
- **Alignment**: `14` HR+ lines in `Screen20269` -> `11` matched to CCLE baseline features (`600MPE`, `LY2`, and `ZR75B` unmatched; mutation counts: `PIK3CA=4`, `PTEN=3`, `TP53=6`, `RB1=0`); `n = 10` evaluated in CV.
- **Single-agent hit rates (`GRmax <= -0.1`)**:
  - `Temsirolimus`: `100.0%` (`11/11`)
  - `Everolimus`: `90.9%` (`10/11`)
  - `(Z)-4-Hydroxytamoxifen`: `54.5%` (`6/11`)
  - `Sirolimus`: `27.3%` (`3/11`)
- **Inclusion-exclusion union metrics**: union coverage `100.0%` | best single-agent coverage `100.0%` | lift over best single agent `+0.0%` | max pairwise overlap `100.0%`.

#### 2. Repeated Stratified CV & Permutation Testing (`n = 10` per drug)

| Drug (`mode`, `pos/total`) | Spec | AUC | `auc_sd_repeats` | Brier | `null_auc_mean` | `perm_p` | `perm_q` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Everolimus** (`quantile`, `3/10`) | `prior` | 0.368 | 0.175 | 0.247 | 0.396 | — | — |
| | `arrest` | 0.283 | 0.151 | 0.292 | 0.473 | 0.802 | 0.802 |
| | `kill` | 0.856 | 0.084 | 0.180 | 0.449 | 0.050 | 0.371 |
| | `axes` | 0.415 | 0.089 | 0.294 | 0.480 | 0.644 | 0.802 |
| | `mut` | 0.510 | 0.140 | 0.244 | 0.475 | 0.485 | 0.802 |
| | `axes+mut` | 0.456 | 0.108 | 0.285 | 0.493 | 0.604 | 0.802 |
| **Temsirolimus** (`quantile`, `3/10`) | `prior` | 0.502 | 0.099 | 0.226 | 0.430 | — | — |
| | `arrest` | 0.267 | 0.165 | 0.289 | 0.462 | 0.792 | 0.802 |
| | `kill` | 0.324 | 0.155 | 0.247 | 0.494 | 0.733 | 0.802 |
| | `axes` | 0.573 | 0.258 | 0.231 | 0.509 | 0.366 | 0.785 |
| | `mut` | 0.487 | 0.127 | 0.234 | 0.465 | 0.455 | 0.802 |
| | `axes+mut` | 0.593 | 0.202 | 0.230 | 0.516 | 0.347 | 0.785 |
| **(Z)-4-Hydroxytamoxifen** (`abs`, `5/10`) | `prior` | 0.360 | 0.000 | 0.267 | 0.360 | — | — |
| | `arrest` | 0.296 | 0.155 | 0.300 | 0.467 | 0.733 | 0.802 |
| | `kill` | 0.784 | 0.074 | 0.191 | 0.377 | 0.030 | 0.371 |
| | `axes` | 0.680 | 0.072 | 0.226 | 0.451 | 0.178 | 0.535 |
| | `mut` | 0.672 | 0.093 | 0.237 | 0.408 | 0.178 | 0.535 |
| | `axes+mut` | 0.704 | 0.115 | 0.209 | 0.454 | 0.158 | 0.535 |

#### 3. Method X Exploratory & `Screen20344` Overlap (`CAMA1`, `HCC1428`, `MCF7`, `T47D`)
- **Method X (`GRmax <= -0.1`)**: `Everolimus` and `Temsirolimus` skipped (`pos=10, neg=0`); `(Z)-4-Hydroxytamoxifen` (`cal=6 / test=4`) yielded test `roc_auc = 0.250`, `brier_skill = -0.345`.
- **`Screen20344` descriptive hits (`GRmax <= -0.1`)**:
  - `Taselisib/GDC0032`: `3/4`
  - `Abemaciclib/LY2835219`: `1/4`
  - `Palbociclib/PD0332991`: `0/4`
  - `Alpelisib/BYL719`: `0/4`

### Analysis & Takeaways

- **Clinical reputation vs. hard-kill readouts (`n = 4–11`)**: In the 4-line `Screen20344` HR+ overlap under `GRmax <= -0.1`, high-profile clinical agents `Palbociclib` (CDK4/6) and `Alpelisib` (PI3Kα) both scored `0/4`, whereas `Abemaciclib` reached `1/4` and `Taselisib` reached `3/4`; in `Screen20269` (`n = 11`), mTOR inhibitors `Temsirolimus` (`11/11`) and `Everolimus` (`10/11`) showed high hit rates at this cutoff. Clinical success, tolerability, isoform selectivity, and cytostatic growth arrest vs. net cell killing do not map 1-to-1 onto a single hard `GRmax` threshold on small panels.
- **Multiple testing & small-$n$ fragility**: Nominal `perm_p` values (`0.050` for Everolimus `kill`, `0.030` for `(Z)-4-Hydroxytamoxifen` `kill`) do not pass BH FDR control (`min perm_q = 0.371` at `n = 10`). Early signals here are exploratory leads, not settled proof.
- **Feature bloat, split variance, and non-synergistic coverage**: Adding features to Everolimus cut CV AUC by `0.400` (`0.856 -> 0.456`), and a single `6/4` split on `(Z)-4-Hydroxytamoxifen` gave `roc_auc = 0.250` (`brier_skill = -0.345`). Likewise, a `100.0%` union with `+0.0%` lift over the top single agent highlights redundancy rather than combination synergy.

---

## Known Limits

Small per-drug sample sizes (~25–40 lines in broader runs, and ~10–11 in the HR+ slice) carry wide uncertainty; default axis gene sets are compact (~16 genes per axis; supply `--gmt` for custom sets); p53 targets also influence arrest; and untreated baseline expression is only a partial proxy for drug response (PI3K/mTOR pathway alterations and assay readout definitions strongly shape observed patterns).

---

## Layout

```text
src/huijun/  data.py  cv.py  scorecard.py  combo.py  cli.py  __main__.py
tests/       conftest.py (synthetic DepMap-style fixtures)  test_huijun.py
tools/       check_permutation_calibration.py   (optional, ~2 min)
             run_hr_her2neg_brief.py            (HR+/HER2− slice & model audit)
```
