from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from huijun.data import canon

_SALT_RE = re.compile(
    r"\b("
    r"hcl|hydrochloride|dihydrochloride|mesylate|methanesulfonate|"
    r"maleate|fumarate|tosylate|besylate|tartrate|citrate|sulfate|sulphate|"
    r"phosphate|acetate|succinate|malate|oxalate|sodium|potassium|calcium|"
    r"hydrate|monohydrate|dihydrate|trihydrate|hemihydrate|free\s*base|salt"
    r")\b",
    flags=re.IGNORECASE,
)


def strip_salt_and_parens(name: str) -> str:
    s = re.sub(r"\([^)]*\)", " ", str(name))
    s = _SALT_RE.sub(" ", s)
    return canon(s)


def compact_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", canon(name))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs_gdsc_combos_negative_control"),
    )
    parser.add_argument(
        "--gdsc2",
        type=Path,
        default=Path("data/gdsc_combos/GDSC2_fitted_dose_response_27Oct23.xlsx"),
    )
    args, _ = parser.parse_known_args()

    unmatched_path = args.out_dir / "gdsc_combos_unmatched_drugs.csv"
    agg_path = args.out_dir / "gdsc_combos_pair_cell_aggregated.csv"
    unmatched = pd.read_csv(unmatched_path)
    agg = pd.read_csv(agg_path)

    pair_counts = (
        agg.groupby(["lib1_key", "lib2_key"], as_index=False)
        .agg(n_combo_rows=("cell_uid", "size"), n_cells=("cell_uid", "nunique"))
    )
    pairs = unmatched.merge(pair_counts, on=["lib1_key", "lib2_key"], how="left")

    gdsc2 = pd.read_excel(args.gdsc2, usecols=["DRUG_ID", "DRUG_NAME"]).drop_duplicates()
    gdsc2["drug_id_str"] = gdsc2["DRUG_ID"].astype(str).str.strip()
    gdsc2["canon_name"] = gdsc2["DRUG_NAME"].astype(str).map(canon)
    gdsc2["nosalt_name"] = gdsc2["DRUG_NAME"].astype(str).map(strip_salt_and_parens)
    gdsc2["compact_name"] = gdsc2["DRUG_NAME"].astype(str).map(compact_key)

    id_to_names = gdsc2.groupby("drug_id_str")["DRUG_NAME"].unique().to_dict()
    nosalt_to_names = gdsc2.groupby("nosalt_name")["DRUG_NAME"].unique().to_dict()
    compact_to_names = gdsc2.groupby("compact_name")["DRUG_NAME"].unique().to_dict()
    canon_set = set(gdsc2["canon_name"])

    def classify_side(key: str, drug_name: str, match_status: str) -> tuple[str, str]:
        if match_status != "unmatched":
            return "matched", ""
        key_s = str(key)
        if key_s.startswith("id:"):
            raw_id = key_s.split(":", 1)[1]
            if raw_id in id_to_names:
                return "id_in_gdsc2_name_mismatch", "; ".join(map(str, id_to_names[raw_id]))
        cn = canon(drug_name)
        if cn in canon_set:
            return "canon_exists_key_mismatch", drug_name
        ns = strip_salt_and_parens(drug_name)
        if ns and ns in nosalt_to_names:
            hits = nosalt_to_names[ns]
            tag = "salt_or_form_drift" if len(hits) == 1 else "salt_ambiguous"
            return tag, "; ".join(map(str, hits))
        ck = compact_key(drug_name)
        if ck and ck in compact_to_names:
            hits = compact_to_names[ck]
            tag = "punctuation_candidate" if len(hits) == 1 else "compact_ambiguous"
            return tag, "; ".join(map(str, hits))
        return "likely_true_gap", ""

    records = []
    unique_drug_audit: dict[str, dict[str, object]] = {}

    for _, r in pairs.iterrows():
        c1, h1 = classify_side(r["lib1_key"], r["lib1_drug"], r["lib1_match"])
        c2, h2 = classify_side(r["lib2_key"], r["lib2_drug"], r["lib2_match"])

        if c1 != "matched" and c2 != "matched":
            pair_bucket = "both_unmatched"
        elif c1 != "matched":
            pair_bucket = "lib1_only_unmatched"
        else:
            pair_bucket = "lib2_only_unmatched"

        records.append({
            **r.to_dict(),
            "pair_bucket": pair_bucket,
            "lib1_cause": c1,
            "lib1_gdsc2_candidates": h1,
            "lib2_cause": c2,
            "lib2_gdsc2_candidates": h2,
        })

        for side_key, drug, cause, cand in [
            (r["lib1_key"], r["lib1_drug"], c1, h1),
            (r["lib2_key"], r["lib2_drug"], c2, h2),
        ]:
            if cause == "matched":
                continue
            entry = unique_drug_audit.setdefault(
                str(side_key),
                {"drug_key": side_key, "drug_name": drug, "cause": cause, "candidates": cand, "n_pairs": 0},
            )
            entry["n_pairs"] = int(entry["n_pairs"]) + 1

    pair_audit_df = pd.DataFrame(records)
    drug_audit_df = pd.DataFrame(unique_drug_audit.values()).sort_values(
        ["cause", "n_pairs"], ascending=[True, False]
    )

    pair_audit_df.to_csv(args.out_dir / "gdsc_combos_unmatched_pair_audit.csv", index=False)
    drug_audit_df.to_csv(args.out_dir / "gdsc_combos_unmatched_drug_audit.csv", index=False)

    summary = {
        "n_skipped_pairs": int(len(pair_audit_df)),
        "pair_bucket_counts": pair_audit_df["pair_bucket"].value_counts().to_dict() if not pair_audit_df.empty else {},
        "unique_unmatched_drugs": int(len(drug_audit_df)),
        "unique_drug_cause_counts": drug_audit_df["cause"].value_counts().to_dict() if not drug_audit_df.empty else {},
        "top_true_gaps": drug_audit_df[drug_audit_df["cause"] == "likely_true_gap"].head(15).to_dict(orient="records"),
        "alias_expansion_candidates": drug_audit_df[
            drug_audit_df["cause"].isin(["id_in_gdsc2_name_mismatch", "salt_or_form_drift", "punctuation_candidate"])
        ].to_dict(orient="records"),
    }
    (args.out_dir / "gdsc_combos_unmatched_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
