"""
precompute.py — run the real LCMI (../../lcmi-ijgis/lcmi.py) on the Case-1 synthetic data and cache
everything the explainer scenes need in data/case1_fit.npz.

Same data-generating process and seed as `lcmi-ijgis/lcmi_case1_synthetic_comparison _10K.ipynb`:
100 × 100 grid (n = 10 000),
    y = β1(u,v)·X1 + β2(u,v)·sin(πX2) + β3(u,v)·X3² + ε,   ε ~ N(0, 0.5²)

Needs the full lcmi.py stack (numpy, scipy, pandas, scikit-learn, joblib, matplotlib).
Run once from this folder:   python precompute.py
"""

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "lcmi-ijgis")))
from lcmi import CMI  # noqa: E402

SEED = 42
GRID_SIZE = 100


def make_case1(seed=SEED, grid_size=GRID_SIZE):
    np.random.seed(seed)
    n = grid_size ** 2
    u_1d = np.linspace(0, 1, grid_size)
    UU, VV = np.meshgrid(u_1d, u_1d)
    coords = np.column_stack([UU.ravel(), VV.ravel()])
    b1 = 2.0 * (coords[:, 0] + coords[:, 1])
    b2 = 3.0 * np.exp(-((coords[:, 0] - 0.5) ** 2 + (coords[:, 1] - 0.5) ** 2) / (2 * 0.2 ** 2))
    b3_raw = 2.0 * np.cos(2 * np.pi * coords[:, 0]) * np.cos(2 * np.pi * coords[:, 1])
    b3 = 2.0 * (b3_raw - b3_raw.min()) / (b3_raw.max() - b3_raw.min())
    X1, X2, X3 = (np.random.normal(0, 1, n) for _ in range(3))
    noise = np.random.normal(0, 0.5, n)
    Y = b1 * X1 + b2 * np.sin(np.pi * X2) + b3 * (X3 ** 2) + noise
    return pd.DataFrame({"u": coords[:, 0], "v": coords[:, 1], "Y": Y, "X1": X1, "X2": X2, "X3": X3,
                         "beta1": b1, "beta2": b2, "beta3": b3})


def main():
    df = make_case1()
    xlist = ["X1", "X2", "X3"]
    t0 = time.perf_counter()
    model = CMI(df, u="u", v="v", y="Y", xlist=xlist, n_jobs=1, seed=SEED)
    model.fit()
    elapsed = time.perf_counter() - t0
    res = model.result
    meta = res.meta

    k_tab = res.k_search_table
    bw_tab = res.bw_search_table
    out = dict(
        grid=np.int32(GRID_SIZE),
        u=df["u"].values, v=df["v"].values,
        X=df[xlist].values, Y=df["Y"].values,
        B=df[["beta1", "beta2", "beta3"]].values,
        S=np.column_stack([res.cmi_surfaces[v] for v in xlist]),
        G=res.G, G_raw=res.G_raw, H=res.H, alpha=res.alpha,
        y_local=res.y_local_mean,
        y_hat=res.y_local_mean + res.H @ res.alpha,
        y_hat_wls=res.df_out["y_pred_wls"].values,
        beta_wls=res.beta_wls,
        y_resid=np.column_stack([meta["y_resids"][v] for v in xlist]),
        pdp_x=np.stack([res.pdp_curves[v][0] for v in xlist]),
        pdp_y=np.stack([res.pdp_curves[v][1] for v in xlist]),
        k_sel=np.array([meta["k_per_var"][v] for v in xlist]),
        bw_sel=np.array([meta["bw_per_var"][v] for v in xlist]),
        k_cand=k_tab.index.values, k_scores=k_tab[xlist].values,
        bw_cand=bw_tab.index.values, bw_scores=bw_tab[xlist].values,
        r2=np.float64(meta["r2"]), r2_wls=np.float64(meta["r2_wls"]),
        ridge_lambda=np.float64(meta["ridge_lambda"]),
        fit_seconds=np.float64(elapsed),
    )
    out = {k: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype == np.float64 and v.size > 1000 else v)
           for k, v in out.items()}
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    path = os.path.join(HERE, "data", "case1_fit.npz")
    np.savez_compressed(path, **out)
    print(f"saved {path}  ({os.path.getsize(path) / 1e6:.1f} MB)  fit {elapsed:.1f}s")
    for j, v in enumerate(xlist):
        r_raw = np.corrcoef(out["S"][:, j], out["B"][:, j])[0, 1]
        r_wls = np.corrcoef(out["beta_wls"][:, j], out["B"][:, j])[0, 1]
        print(f"  {v}: k={out['k_sel'][j]} bw={out['bw_sel'][j]}  r(S,β)={r_raw:.3f}  r(β_wls,β)={r_wls:.3f}")
    print(f"  R² = {float(out['r2']):.3f}   R²_wls = {float(out['r2_wls']):.3f}")


if __name__ == "__main__":
    main()
