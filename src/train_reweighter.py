"""Phase 2: train the GBReweighter (3b -> 4b) in the control region.

Implements the background-modeling strategy of CMS-HIG-20-012 Section 6:
the BDT reweighter (hep_ml, arXiv:1608.05806) is trained on CR(3b) as the
source and CR(4b) as the target. Half of the CR is held out for an unbiased
closure check; the VR is never touched during training.

Usage:
  python -m src.train_reweighter --ntuples data/ntuples/ \\
      --selection config/selection.yaml --out data/models/gbreweighter.pkl
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from hep_ml.reweight import GBReweighter
from sklearn.model_selection import train_test_split

from src.utils import get_logger, load_yaml

log = get_logger("train_reweighter")


def load_ntuples(ntuple_dir: str | Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(ntuple_dir) / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files in {ntuple_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    log.info("loaded %d events from %d files", len(df), len(files))
    return df


def predict_corrected_weights(model: dict, df: pd.DataFrame) -> np.ndarray:
    """Full model prediction: GBReweighter shape weight x global norm
    x (optional) mH-dependent normalization polynomial."""
    w = model["norm"] * model["reweighter"].predict_weights(
        df[model["features"]], df["gen_w"]
    )
    poly = model.get("norm_poly")
    if poly is not None:
        w = w * np.polyval(poly, df["mH"].to_numpy() - model["h_mass"])
    return w


def fit_norm_poly(df, src_train, tgt_train, reweighter, norm, features,
                  rcfg, nfit_cfg):
    """Fit 4b / (reweighted 3b) vs mH over the CR sidebands (polynomial in
    mH - 125). Returns coefficients for np.polyval, or None if degree == 0."""
    degree = nfit_cfg["degree"]
    if degree == 0:
        return None
    h = rcfg["h_mass"]
    nb = nfit_cfg["n_bins_per_sideband"]
    lo_sb = np.linspace(h - rcfg["cr_halfwidth"], h - rcfg["vr_halfwidth"], nb + 1)
    hi_sb = np.linspace(h + rcfg["vr_halfwidth"], h + rcfg["cr_halfwidth"], nb + 1)

    m3 = df.loc[src_train]
    m4 = df.loc[tgt_train]
    w3 = norm * reweighter.predict_weights(m3[features], m3["gen_w"])

    centers, ratios, errs = [], [], []
    for edges in (lo_sb, hi_sb):
        for k in range(len(edges) - 1):
            in3 = (m3["mH"] >= edges[k]) & (m3["mH"] < edges[k + 1])
            in4 = (m4["mH"] >= edges[k]) & (m4["mH"] < edges[k + 1])
            pred = w3[in3.to_numpy()].sum()
            obs = m4.loc[in4, "gen_w"].sum()
            if pred <= 0 or obs <= 0:
                continue
            r = obs / pred
            centers.append(0.5 * (edges[k] + edges[k + 1]) - h)
            ratios.append(r)
            # Poisson on obs dominates; include model stat term
            errs.append(r * np.sqrt(1.0 / obs + 1.0 / max(in3.sum(), 1)))
    coeffs = np.polyfit(centers, ratios, deg=degree, w=1.0 / np.asarray(errs))
    log.info("norm poly (deg %d) fit points:\n%s", degree,
             pd.DataFrame({"mH-125": centers, "ratio": ratios,
                           "err": errs}).to_string(index=False,
                                                   float_format="%.3f"))
    log.info("coefficients (highest order first): %s", coeffs)
    return coeffs


def cr_split(df: pd.DataFrame, sel: dict):
    """Split the CR into train/holdout halves, separately per b-tag category."""
    seed = sel["train"]["seed"]
    frac = sel["train"]["cr_holdout_fraction"]
    out = {}
    for cat in ("3b", "4b"):
        idx = df.index[(df["region"] == "CR") & (df["cat"] == cat)].to_numpy()
        train, holdout = train_test_split(idx, test_size=frac, random_state=seed)
        out[cat] = (np.sort(train), np.sort(holdout))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntuples", default="data/ntuples/")
    ap.add_argument("--selection", default="config/selection.yaml")
    ap.add_argument("--out", default="data/models/gbreweighter.pkl")
    args = ap.parse_args()

    sel = load_yaml(args.selection)
    rw_cfg = sel["reweighter"]
    features = rw_cfg["features"]

    df = load_ntuples(args.ntuples)
    log.info("yields:\n%s",
             df.groupby(["region", "cat"]).size().unstack(fill_value=0))

    split = cr_split(df, sel)
    src_train, src_hold = split["3b"]
    tgt_train, tgt_hold = split["4b"]
    log.info("CR(3b): %d train / %d holdout; CR(4b): %d train / %d holdout",
             len(src_train), len(src_hold), len(tgt_train), len(tgt_hold))

    reweighter = GBReweighter(
        n_estimators=rw_cfg["n_estimators"],
        learning_rate=rw_cfg["learning_rate"],
        max_depth=rw_cfg["max_depth"],
        min_samples_leaf=rw_cfg["min_samples_leaf"],
        gb_args=rw_cfg.get("gb_args") or {},
    )
    reweighter.fit(
        original=df.loc[src_train, features],
        target=df.loc[tgt_train, features],
        original_weight=df.loc[src_train, "gen_w"],
        target_weight=df.loc[tgt_train, "gen_w"],
    )

    # global normalization learned in the CR training half:
    # predicted 4b yield = sum of weights over the 3b sample
    w_train = reweighter.predict_weights(df.loc[src_train, features],
                                         df.loc[src_train, "gen_w"])
    norm = df.loc[tgt_train, "gen_w"].sum() / w_train.sum()
    log.info("normalization factor (CR train): %.4f", norm)

    # v2: mH-dependent normalization correction fitted on the CR sidebands
    norm_poly = fit_norm_poly(
        df, src_train, tgt_train, reweighter, norm, features,
        sel["regions"], sel.get("norm_fit", {"degree": 0}),
    )

    model = {"reweighter": reweighter, "norm": float(norm),
             "features": features, "norm_poly": norm_poly,
             "h_mass": sel["regions"]["h_mass"]}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    log.info("saved model -> %s", out_path)

    # quick closure numbers on the CR holdout (full check in src/validate.py)
    w_hold = predict_corrected_weights(model, df.loc[src_hold])
    log.info("CR holdout: predicted 4b yield %.1f, observed %.1f",
             w_hold.sum(), df.loc[tgt_hold, "gen_w"].sum())


if __name__ == "__main__":
    main()
