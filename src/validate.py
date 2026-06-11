"""Phase 3: validate the trained reweighter.

Paper-style validation (CMS-HIG-20-012 Section 6):
  1. per-variable weighted KS distance, before vs after reweighting,
     in the CR holdout and in the (never-trained-on) VR
  2. discriminator test: an xgboost classifier trained to separate
     reweighted-3b from 4b should reach AUC ~ 0.5
  3. Fig.2-style overlay plots (4b points vs reweighted-3b model + ratio)
  4. yield table per region (paper Table 2 analogue)

Usage:
  python -m src.validate --model data/models/gbreweighter.pkl \\
      --ntuples data/ntuples/ --selection config/selection.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.train_reweighter import cr_split, load_ntuples, predict_corrected_weights
from src.utils import SEED, get_logger, load_yaml

log = get_logger("validate")

PLOT_RANGES = {
    "mX": (200, 2000), "mY": (0, 1200), "pt_b1": (0, 600), "pt_b2": (0, 400),
    "pt_b3": (0, 300), "pt_b4": (0, 200), "pt_H": (0, 600), "eta_H": (-3, 3),
    "pt_Y": (0, 600), "eta_Y": (-3, 3), "dR_H": (0, 5), "dR_Y": (0, 5),
    "boundary_dist": (-200, 1000),
}


def weighted_ks(x1, w1, x2, w2) -> float:
    """KS distance between two weighted samples."""
    grid = np.sort(np.concatenate([x1, x2]))
    o1 = np.argsort(x1)
    o2 = np.argsort(x2)
    c1 = np.concatenate([[0.0], np.cumsum(w1[o1])]) / np.sum(w1)
    c2 = np.concatenate([[0.0], np.cumsum(w2[o2])]) / np.sum(w2)
    e1 = c1[np.searchsorted(x1[o1], grid, side="right")]
    e2 = c2[np.searchsorted(x2[o2], grid, side="right")]
    return float(np.max(np.abs(e1 - e2)))


def discriminator_auc(df_src, w_src, df_tgt, w_tgt, features) -> float:
    """Train a classifier reweighted-3b vs 4b; AUC ~ 0.5 means success."""
    X = pd.concat([df_src[features], df_tgt[features]], ignore_index=True)
    y = np.concatenate([np.zeros(len(df_src)), np.ones(len(df_tgt))])
    w = np.concatenate([w_src, w_tgt])
    aucs = []
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=SEED).split(X, y):
        clf = xgb.XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.1,
            tree_method="hist", eval_metric="auc", random_state=SEED,
        )
        clf.fit(X.iloc[tr], y[tr], sample_weight=np.abs(w[tr]))
        score = clf.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y[te], score, sample_weight=np.abs(w[te])))
    return float(np.mean(aucs))


def overlay_plot(var, src, w_before, w_after, tgt, w_tgt, region, out_dir):
    lo, hi = PLOT_RANGES.get(var, (None, None))
    if lo is None:
        lo, hi = np.percentile(np.concatenate([src[var], tgt[var]]), [0.5, 99.5])
    bins = np.linspace(lo, hi, 30)
    centers = 0.5 * (bins[:-1] + bins[1:])

    h_tgt, _ = np.histogram(tgt[var], bins=bins, weights=w_tgt)
    h_tgt_err = np.sqrt(np.histogram(tgt[var], bins=bins, weights=w_tgt**2)[0])
    h_before, _ = np.histogram(src[var], bins=bins, weights=w_before)
    h_after, _ = np.histogram(src[var], bins=bins, weights=w_after)
    h_after_err = np.sqrt(np.histogram(src[var], bins=bins, weights=w_after**2)[0])

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(6, 6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06},
    )
    ax.stairs(h_after, bins, fill=True, alpha=0.5, color="crimson",
              label="3b reweighted (model)")
    ax.stairs(h_before * h_tgt.sum() / max(h_before.sum(), 1e-9), bins,
              color="gray", ls="--", label="3b before (norm.)")
    ax.errorbar(centers, h_tgt, yerr=h_tgt_err, fmt="ko", ms=3, label="4b (target)")
    ax.set_ylabel("events / bin")
    ax.set_title(f"{region}: {var}")
    ax.legend(fontsize=8)

    ratio = np.divide(h_tgt, h_after, out=np.ones_like(h_tgt),
                      where=h_after > 0)
    ratio_err = np.divide(h_tgt_err, h_after, out=np.zeros_like(h_tgt),
                          where=h_after > 0)
    band = np.divide(h_after_err, h_after, out=np.zeros_like(h_after),
                     where=h_after > 0)
    axr.errorbar(centers, ratio, yerr=ratio_err, fmt="ko", ms=3)
    axr.stairs(1 + band, bins, baseline=1 - band, fill=True,
               alpha=0.4, color="crimson")
    axr.axhline(1.0, color="k", lw=0.5)
    axr.set_ylim(0.4, 1.6)
    axr.set_ylabel("4b / model")
    axr.set_xlabel(var)

    out = Path(out_dir) / f"{region}_{var}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def validate_region(name, src, tgt, model, plot_dir):
    """Return summary dict and produce plots for one validation region."""
    features = model["features"]
    w_before = src["gen_w"].to_numpy().astype(float)
    w_tgt = tgt["gen_w"].to_numpy().astype(float)
    w_after = predict_corrected_weights(model, src)

    rows = []
    for var in features:
        x_s = src[var].to_numpy()
        x_t = tgt[var].to_numpy()
        ks_b = weighted_ks(x_s, w_before / w_before.sum(), x_t, w_tgt / w_tgt.sum())
        ks_a = weighted_ks(x_s, w_after / w_after.sum(), x_t, w_tgt / w_tgt.sum())
        rows.append({"variable": var, "ks_before": ks_b, "ks_after": ks_a})
        overlay_plot(var, src, w_before, w_after, tgt, w_tgt, name, plot_dir)

    auc_before = discriminator_auc(src, w_before, tgt, w_tgt, features)
    auc_after = discriminator_auc(src, w_after, tgt, w_tgt, features)

    return {
        "region": name,
        "ks": pd.DataFrame(rows),
        "auc_before": auc_before,
        "auc_after": auc_after,
        "yield_pred": float(w_after.sum()),
        "yield_obs": float(w_tgt.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/models/gbreweighter.pkl")
    ap.add_argument("--ntuples", default="data/ntuples/")
    ap.add_argument("--selection", default="config/selection.yaml")
    ap.add_argument("--plots", default="plots/")
    ap.add_argument("--report", default="reports/validation_summary.md")
    args = ap.parse_args()

    sel = load_yaml(args.selection)
    model = joblib.load(args.model)
    df = load_ntuples(args.ntuples)
    Path(args.plots).mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)

    # regions: CR holdout (unbiased closure) and VR (independent validation)
    split = cr_split(df, sel)
    _, src_hold = split["3b"]
    _, tgt_hold = split["4b"]
    regions = {
        "CRholdout": (df.loc[src_hold], df.loc[tgt_hold]),
        "VR": (df[(df.region == "VR") & (df.cat == "3b")],
               df[(df.region == "VR") & (df.cat == "4b")]),
        "SR": (df[(df.region == "SR") & (df.cat == "3b")],
               df[(df.region == "SR") & (df.cat == "4b")]),
    }

    results = []
    for name, (src, tgt) in regions.items():
        log.info("validating %s: %d (3b) vs %d (4b)", name, len(src), len(tgt))
        res = validate_region(name, src.reset_index(drop=True),
                              tgt.reset_index(drop=True), model, args.plots)
        results.append(res)
        log.info("%s: AUC %.3f -> %.3f | yield pred %.1f obs %.1f\n%s",
                 name, res["auc_before"], res["auc_after"],
                 res["yield_pred"], res["yield_obs"],
                 res["ks"].to_string(index=False, float_format="%.4f"))

    lines = ["# Reweighter validation summary\n"]
    for res in results:
        lines += [
            f"## {res['region']}\n",
            f"- discriminator AUC: **{res['auc_before']:.3f} -> "
            f"{res['auc_after']:.3f}** (target: 0.5)",
            f"- predicted 4b yield: **{res['yield_pred']:.1f}** "
            f"(observed: {res['yield_obs']:.1f})\n",
            res["ks"].to_markdown(index=False, floatfmt=".4f"), "",
        ]
    Path(args.report).write_text("\n".join(lines))
    log.info("report -> %s", args.report)


if __name__ == "__main__":
    main()
