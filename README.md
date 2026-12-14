# huijun

Baseline expression and mutation biomarker scorecards for HMS LINCS `GRmax`, with leakage-safe validation.
Research use only; not for clinical or treatment decisions.

> Named in honor of Huijun. 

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

## Known limits
About 25-40 cell lines per drug means wide uncertainty; the default gene lists have ~16 genes per axis (use `--gmt`);
P53 targets also drive arrest; baseline expression is a weak proxy for drug response (PI3K inhibitors are better
explained by PIK3CA/PTEN status).

## Layout
```text
src/huijun/  data.py  cv.py  scorecard.py  combo.py  cli.py  __main__.py
tests/       conftest.py (synthetic DepMap-style fixtures)  test_huijun.py
tools/       check_permutation_calibration.py   (optional, ~2 min)
```

