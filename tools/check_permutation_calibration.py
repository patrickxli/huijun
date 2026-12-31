"""Optional (slow, ~2 min): empirical check that the permutation p-values are not anti-conservative on pure noise."""
import sys, time
import numpy as np, pandas as pd
import huijun as hj

t0 = time.time(); ps = []; aucs = []
specs_all = hj.make_specs([])
specs = {"kill": specs_all["kill"], "axes": specs_all["axes"]}
for seed in range(40):
    rng = np.random.default_rng(1000 + seed)
    n = 36
    X = pd.DataFrame({"raw_arrest": rng.normal(size=n), "raw_kill": rng.normal(size=n)})
    gr = rng.normal(0.3, 0.1, size=n)
    t, info = hj.evaluate_drug(X, gr, specs, "quantile", -0.1, 0.3, 5, 2, 39, seed)
    t = t.set_index("model"); ps.append(t.loc["axes", "perm_p"]); aucs.append(t.loc["axes", "auc"])
    if time.time() - t0 > 230: break
p = np.array(ps)
print(f"{len(p)} nulls, {time.time()-t0:.0f}s; mean p={p.mean():.2f} (ideal ~0.51), P(p<=0.1)={np.mean(p<=0.1):.2f} (ideal ~0.10), P(p<=0.25)={np.mean(p<=0.25):.2f} (ideal ~0.25); null AUC mean={np.mean(aucs):.3f}")
