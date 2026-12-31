import numpy as np
import pandas as pd
import pytest

import huijun as hj

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


N = 40


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("ccle")
    rng = np.random.default_rng(3)
    names = [f"MDA-MB-{100 + i}" if i % 2 == 0 else f"BT-{i}" for i in range(N)]  # hyphenated on purpose
    ids = [f"ACH-{i:06d}" for i in range(N)]
    latent_kill = rng.normal(size=N)
    latent_arrest = rng.normal(size=N)
    pik3ca = (rng.random(N) < 0.35).astype(int)

    arrest = sorted(set(hj.E2F) | set(hj.G2M))
    kill = sorted(set(hj.APOP) | set(hj.P53))
    background = [f"BG{i}" for i in range(40)]
    genes = arrest + kill + background

    def row(i):
        v = {g: rng.normal(4, 0.3) for g in genes}
        for g in arrest:
            v[g] -= 0.8 * latent_arrest[i]  # raw_arrest = -mean => rises with latent_arrest
        for g in kill:
            v[g] += 0.8 * latent_kill[i]
        return v

    rows = []
    for i, mid in enumerate(ids):
        rows.append({"": f"CDS-{i}", "ModelID": mid, "IsDefaultEntryForModel": "Yes", **{f"{g} ({1000 + k})": x for k, (g, x) in enumerate(row(i).items())}})
        if i < 10:  # extra non-default entry with garbage values that must be ignored
            junk = {f"{g} ({1000 + k})": 99.0 for k, g in enumerate(genes)}
            rows.append({"": f"CDS-x{i}", "ModelID": mid, "IsDefaultEntryForModel": "No", **junk})
    pd.DataFrame(rows).to_csv(d / "expr.csv", index=False)
    pd.DataFrame({"ModelID": ids, "StrippedCellLineName": [hj.canon(n) for n in names]}).to_csv(d / "Model.csv", index=False)

    mrows = [{"ModelID": ids[i], "HugoSymbol": "PIK3CA", "VariantInfo": "MISSENSE"} for i in range(N) if pik3ca[i]]
    mrows += [{"ModelID": ids[i], "HugoSymbol": "PTEN", "VariantInfo": "SILENT"} for i in range(0, N, 3)]  # must be ignored
    mrows += [{"ModelID": ids[i], "HugoSymbol": "TTN", "VariantInfo": "MISSENSE"} for i in range(5, N)]  # keeps most lines "in" file
    mut = pd.DataFrame(mrows)
    absent = set(ids[:3])  # these 3 models have NO record in the mutation file at all
    mut = mut[~mut["ModelID"].isin(absent)]
    mut.to_csv(d / "mut.csv", index=False)

    recs = []
    for i, n in enumerate(names):
        recs += [
            {"Cell_Line": n, "Drug Name": "Cisplatin", "GRmax": 0.1 - 0.35 * latent_kill[i] + rng.normal(0, 0.08)},
            {"Cell_Line": n, "Drug Name": "Alpelisib/BYL719", "GRmax": (-0.3 if pik3ca[i] else 0.3) + rng.normal(0, 0.08)},
            {"Cell_Line": n, "Drug Name": "Palbociclib/PD0332991", "GRmax": 0.3 + rng.normal(0, 0.1)},
            {"Cell_Line": n, "Drug Name": "Everolimus", "GRmax": rng.choice([-0.3, 0.2], p=[0.25, 0.75])},
            {"Cell_Line": n, "Drug Name": "Trametinib/GSK1120212", "GRmax": rng.choice([-0.3, 0.2], p=[0.25, 0.75])},
        ]
    gr = pd.DataFrame(recs)
    gr = pd.concat([gr, gr.iloc[:2], pd.DataFrame([{"Cell_Line": names[0], "Drug Name": "Bad", "GRmax": "Inf"},
                                                    {"Cell_Line": names[0], "Drug Name": "Bad2", "GRmax": "-Inf"}])])
    gr.to_excel(d / "gr.xlsx", sheet_name="Data", index=False)
    return {"dir": d, "names": names, "ids": ids, "latent_kill": latent_kill, "pik3ca": pik3ca, "absent": absent}
