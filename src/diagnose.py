"""Drift diagnosis: why does the CR-trained normalization overshoot in VR/SR?

Produces:
  1. plots/diagnostics/ratio_vs_mH.png — raw 4b/3b yield ratio vs mH,
     overlaid with the model's mean predicted weight for 3b events.
     If the reweighter captured the region drift, the curves would track.
  2. plots/diagnostics/feature_mH_correlation.png — |Spearman rho| of each
     input feature with mH (3b events): the only levers the BDT has to see
     the region dependence.
  3. reports/drift_diagnosis.md — numbers behind both.

Usage:
  python -m src.diagnose --model data/models/gbreweighter_v1.pkl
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
from scipy.stats import spearmanr

from src.train_reweighter import load_ntuples, predict_corrected_weights
from src.utils import get_logger, load_yaml

log = get_logger("diagnose")


def ratio_vs_mh(df: pd.DataFrame, model: dict, rcfg: dict, out_png: Path):
    lo = rcfg["h_mass"] - rcfg["cr_halfwidth"]
    hi = rcfg["h_mass"] + rcfg["cr_halfwidth"]
    bins = np.linspace(lo, hi, 25)
    centers = 0.5 * (bins[:-1] + bins[1:])

    m3 = df[df.cat == "3b"]
    m4 = df[df.cat == "4b"]
    n3, _ = np.histogram(m3["mH"], bins=bins)
    n4, _ = np.histogram(m4["mH"], bins=bins)
    ratio = np.divide(n4, n3, out=np.zeros_like(n4, float), where=n3 > 0)
    ratio_err = ratio * np.sqrt(
        np.divide(1.0, n4, out=np.zeros_like(ratio), where=n4 > 0)
        + np.divide(1.0, n3, out=np.zeros_like(ratio), where=n3 > 0)
    )

    # model's mean predicted weight per mH bin (3b events)
    w = predict_corrected_weights(model, m3)
    sum_w, _ = np.histogram(m3["mH"], bins=bins, weights=w)
    mean_w = np.divide(sum_w, n3, out=np.zeros_like(sum_w), where=n3 > 0)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(centers, ratio, yerr=ratio_err, fmt="ko", ms=4,
                label="observed N(4b)/N(3b)")
    ax.plot(centers, mean_w, "r-", lw=2, label="model: mean weight (3b)")
    for edge, ls in [(rcfg["sr_halfwidth"], "-"), (rcfg["vr_halfwidth"], "--")]:
        for sign in (-1, 1):
            ax.axvline(rcfg["h_mass"] + sign * edge, color="gray", ls=ls, lw=0.8)
    ax.set_xlabel("mH [GeV]")
    ax.set_ylabel("4b / 3b")
    ax.set_title("4b/3b yield ratio vs mH (lines: SR / VR boundaries)")
    ax.legend()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return pd.DataFrame({"mH": centers, "ratio_obs": ratio,
                         "ratio_err": ratio_err, "model_mean_w": mean_w})


def feature_correlations(df: pd.DataFrame, features: list[str], out_png: Path):
    m3 = df[df.cat == "3b"]
    rows = []
    for var in features:
        rho = spearmanr(m3[var], m3["mH"]).statistic
        rows.append({"feature": var, "spearman_mH": rho})
    tab = pd.DataFrame(rows).sort_values("spearman_mH", key=np.abs,
                                         ascending=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(tab["feature"], np.abs(tab["spearman_mH"]), color="steelblue")
    ax.set_xlabel("|Spearman rho(feature, mH)| in 3b events")
    ax.set_title("How visible is the region variable to the reweighter?")
    ax.invert_yaxis()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return tab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/models/gbreweighter_v1.pkl")
    ap.add_argument("--ntuples", default="data/ntuples/")
    ap.add_argument("--selection", default="config/selection.yaml")
    ap.add_argument("--plots", default="plots/diagnostics/")
    ap.add_argument("--report", default="reports/drift_diagnosis.md")
    args = ap.parse_args()

    sel = load_yaml(args.selection)
    model = joblib.load(args.model)
    df = load_ntuples(args.ntuples)
    plot_dir = Path(args.plots)
    plot_dir.mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)

    tab_ratio = ratio_vs_mh(df, model, sel["regions"],
                            plot_dir / "ratio_vs_mH.png")
    tab_corr = feature_correlations(df, model["features"],
                                    plot_dir / "feature_mH_correlation.png")
    log.info("ratio vs mH:\n%s", tab_ratio.to_string(index=False,
                                                     float_format="%.3f"))
    log.info("feature-mH correlations:\n%s",
             tab_corr.to_string(index=False, float_format="%.3f"))

    # per-region summary: observed ratio vs model mean weight
    rows = []
    for region in ("CR", "VR", "SR"):
        m3 = df[(df.region == region) & (df.cat == "3b")]
        n4 = ((df.region == region) & (df.cat == "4b")).sum()
        w = predict_corrected_weights(model, m3)
        rows.append({"region": region, "obs_ratio": n4 / len(m3),
                     "model_mean_w": w.mean(),
                     "pred_over_obs": w.sum() / n4})
    tab_reg = pd.DataFrame(rows)
    log.info("per-region:\n%s", tab_reg.to_string(index=False,
                                                  float_format="%.3f"))

    lines = [
        "# Drift diagnosis\n",
        "## Per-region: observed 4b/3b ratio vs model mean weight\n",
        tab_reg.to_markdown(index=False, floatfmt=".3f"),
        "\n## 4b/3b ratio vs mH (fine bins)\n",
        tab_ratio.to_markdown(index=False, floatfmt=".3f"),
        "\n## Feature-mH Spearman correlations (3b events)\n",
        tab_corr.to_markdown(index=False, floatfmt=".3f"),
    ]
    Path(args.report).write_text("\n".join(lines))
    log.info("report -> %s", args.report)


if __name__ == "__main__":
    main()
