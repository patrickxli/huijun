# huijun

Baseline expression and mutation biomarker scorecards for HMS LINCS `GRmax`, with leakage-safe validation.
Research use only; not for clinical or treatment decisions.

> Named in honor of Huijun — and echoing Jun (君), the anchor role in multi-component formulation design.

## What it does
For each drug, using **untreated** CCLE expression (and optional somatic mutations) to explain measured `GRmax`:

| Analysis | Question | Module |
|---|---|---|
| **Method X** | Does a 2-D (arrest x kill) logistic scorecard, frozen on a calibration split, separate true kills and reject naive "global shift" hits? | `scorecard.py` |
| **CV comparison** | Do `axes`, `mut`, `axes+mut` beat `prior` / single-axis baselines, tested by permutation with BH correction? | `cv.py` |
| **Method Y** | How much population coverage does a drug combination add (inclusion-exclusion over single-agent hits)? | `combo.py` |

Everything that learns anything (z-scoring, quantile label cutoffs, naive threshold, model) is fitted on the calibration/training rows only.

## Install, test, run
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

## Inputs
- GR sheet `Data` with `Cell_Line`, `Drug Name`, `GRmax` (HMS LINCS dataset 20344 export). Duplicate rows are averaged; non-finite values dropped.
- DepMap `Model.csv` (`ModelID`, `StrippedCellLineName`) and an expression CSV with `SYMBOL (id)` gene columns (new format uses `IsDefaultEntryForModel`).
- Optional `OmicsSomaticMutations.csv` (`ModelID`, `HugoSymbol`, `VariantInfo`); silent variants ignored. Lines absent from this file are dropped for **all** models so rows are identical.
- Cell-line names are matched after removing punctuation (`MDA-MB-231` = `MDAMB231`); unmatched lines are listed.

## Outputs (`--out-dir`, default `outputs/`)
`features.csv`, `method_x_test_<DRUG>.csv` (per-line scores + provenance), `method_x_repeats_<DRUG>.csv`, `cv_results.csv`
(`perm_p`, `perm_q`, `null_auc_mean`).

## Reading results
- Pooled out-of-fold AUC of a null model sits **below 0.5**; compare with `null_auc_mean` and trust `perm_q`.
- Method X needs an **absolute** kill label (`GRmax <= --x-cutoff`, default -0.10). Cytostatic drugs without enough kills are skipped with a message; use the CV analysis (relative labels, cutoff from the training fold) for them.
- `prob_threshold` is a user choice (recorded in the scorecard provenance), not learned.
- `naive_global_shift` = mean |expression - pan-CCLE median| over the axis genes, a baseline analogue of a global shift.
- Method Y is descriptive: inclusion-exclusion equals the directly counted union, and single-agent GR is not combination efficacy.

## HR+/HER2− Slice Analysis & Model Audit

`tools/run_hr_her2neg_brief.py` evaluates drug response and baseline feature associations on an HR+ breast cancer slice while auditing small-sample statistical reliability, out-of-sample generalization, and readout-mechanism alignment.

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

Outputs written to `--out-dir` include `hr_plus_features.csv`, `hr_plus_cv_results.csv`, `hr_plus_method_x_exploratory.csv`, `hr_plus_20344_grmax_matrix.csv`, `hr_plus_20344_control_summary.csv`, and `hr_plus_summary.json`.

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

### Interpretation & Caveats
- **Multiple testing & small-$n$ fragility**: Nominal permutation `p`-values (`0.050` and `0.030`) do not survive Benjamini-Hochberg FDR control (`min perm_q = 0.371`) at `n = 10`. Treat single-test signals as hypothesis-generating rather than confirmed effects.
- **Feature expansion & split variance**: Adding predictors on small panels can degrade out-of-sample discrimination and calibration (Everolimus `kill` vs. `axes+mut`: `0.856 -> 0.456`, `-0.400` AUC; `(Z)-4-Hydroxytamoxifen` `6/4` split: `roc_auc = 0.250`, `brier_skill = -0.345`). Union coverage over single agents also reflects set coverage rather than combination synergy or incremental lift over an already saturated top agent.
- **Readout vs. mechanism**: A hard `GRmax <= -0.1` cutoff targets net cell loss/killing and can under-represent primarily cytostatic/growth-arrest responses (such as CDK4/6 inhibition in short-term assays), while differences in potency, selectivity, and tolerability separate in vitro killing from clinical profiles on small cell-line sets (`n = 4–11`).

## Known limits
About 25-40 cell lines per drug means wide uncertainty; the default gene lists have ~16 genes per axis (use `--gmt`);
P53 targets also drive arrest; baseline expression is a weak proxy for drug response (PI3K inhibitors are better
explained by PIK3CA/PTEN status).

## Layout
```text
src/huijun/  data.py  cv.py  scorecard.py  combo.py  cli.py  __main__.py
tests/       conftest.py (synthetic DepMap-style fixtures)  test_huijun.py
tools/       check_permutation_calibration.py   (optional, ~2 min)
             run_hr_her2neg_brief.py            (HR+/HER2− slice & model audit)
```
