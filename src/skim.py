"""Phase 1: NanoAOD -> flat parquet for the 3b/4b reweighting study.

Replicates the event selection of CMS-HIG-20-012 (X -> YH -> bbbb):

  1. jet selection (pT, eta, jetId, puId), lepton veto
  2. offline trigger-proxy thresholds on the 4 leading jets and HT (2018)
  3. the four jets with the highest DeepJet score are the X/Y/H candidates
  4. b-tag categories: 4b (all medium) / 3b (3 medium + 1 loose-not-medium)
  5. H candidate = jet pair with mass closest to 125 GeV; Y = remaining pair
  6. analysis regions from mH: SR (<20), VR (20-30), CR (30-60)
  7. H kinematic constraint (four-momentum scaled to mH = 125) before mX

Usage:
  python -m src.skim --samples config/samples.yaml \\
                     --selection config/selection.yaml --out data/ntuples/
"""
from __future__ import annotations

import argparse
import glob as globmod
from pathlib import Path

import awkward as ak
import numpy as np
import pandas as pd
import uproot

from src.utils import get_logger, load_yaml

log = get_logger("skim")

BRANCHES = [
    "nJet", "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass",
    "Jet_btagDeepFlavB", "Jet_jetId", "Jet_puId",
    "Muon_pt", "Muon_eta", "Muon_pfRelIso04_all",
    "Electron_pt", "Electron_eta", "Electron_mvaFall17V2Iso_WP90",
    "genWeight",
]

# jet-index pairs and their complements for the H/Y pairing
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
COMPLEMENT = {0: (2, 3), 1: (1, 3), 2: (1, 2), 3: (0, 3), 4: (0, 2), 5: (0, 1)}


def four_vec(pt, eta, phi, mass):
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    e = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return px, py, pz, e


def inv_mass(p1, p2):
    px = p1[0] + p2[0]
    py = p1[1] + p2[1]
    pz = p1[2] + p2[2]
    e = p1[3] + p2[3]
    m2 = e**2 - px**2 - py**2 - pz**2
    return np.sqrt(np.maximum(m2, 0.0))


def delta_r(eta1, phi1, eta2, phi2):
    deta = eta1 - eta2
    dphi = np.mod(phi1 - phi2 + np.pi, 2 * np.pi) - np.pi
    return np.sqrt(deta**2 + dphi**2)


def vec_kin(px, py, pz, e):
    """pt, eta, phi, mass of a summed four-vector."""
    pt = np.hypot(px, py)
    p = np.sqrt(px**2 + py**2 + pz**2)
    eta = np.arcsinh(np.divide(pz, pt, out=np.zeros_like(pz), where=pt > 0))
    phi = np.arctan2(py, px)
    m = np.sqrt(np.maximum(e**2 - p**2, 0.0))
    return pt, eta, phi, m


def process_chunk(events: ak.Array, sel: dict) -> pd.DataFrame | None:
    jcfg, ecfg, lcfg = sel["jets"], sel["event"], sel["lepton_veto"]
    bcfg, rcfg = sel["btag"], sel["regions"]

    # --- lepton veto -------------------------------------------------------
    mu_veto = ak.any(
        (events["Muon_pt"] > lcfg["mu_pt"])
        & (abs(events["Muon_eta"]) < lcfg["abs_eta"])
        & (events["Muon_pfRelIso04_all"] < lcfg["mu_iso_max"]),
        axis=1,
    )
    el_veto = ak.any(
        (events["Electron_pt"] > lcfg["ele_pt"])
        & (abs(events["Electron_eta"]) < lcfg["abs_eta"])
        & events["Electron_mvaFall17V2Iso_WP90"],
        axis=1,
    )

    # --- jet selection -----------------------------------------------------
    jets_ok = (
        (events["Jet_pt"] > jcfg["pt_min"])
        & (abs(events["Jet_eta"]) < jcfg["abs_eta_max"])
        & ((events["Jet_jetId"] & jcfg["jet_id_bit"]) != 0)
        & (
            (events["Jet_pt"] >= jcfg["pu_id_pt_max"])
            | ((events["Jet_puId"] & jcfg["pu_id_bit"]) != 0)
        )
    )
    jet_pt = events["Jet_pt"][jets_ok]
    n_jets = ak.num(jet_pt)
    ht = ak.sum(jet_pt, axis=1)

    # --- event-level cuts: >=4 jets, leading-pT thresholds, HT --------------
    mask = (~mu_veto) & (~el_veto) & (n_jets >= 4) & (ht > ecfg["ht_min"])
    pt_sorted = ak.sort(jet_pt, axis=1, ascending=False)
    pt_pad = ak.fill_none(ak.pad_none(pt_sorted, 4, axis=1)[:, :4], 0.0)
    for i, thr in enumerate(ecfg["pt_leading"]):
        mask = mask & (pt_pad[:, i] > thr)

    if ak.sum(mask) == 0:
        return None

    ev = events[mask]
    sel_jets = jets_ok[mask]

    # --- four highest-DeepJet jets are the candidates ------------------------
    score = ev[bcfg["branch"]][sel_jets]
    order = ak.argsort(score, axis=1, ascending=False)[:, :4]
    cand = {
        v: ak.to_numpy(ev["Jet_" + v][sel_jets][order])
        for v in ("pt", "eta", "phi", "mass")
    }
    cscore = ak.to_numpy(score[order])  # (N, 4), descending

    # --- b-tag category ------------------------------------------------------
    n_medium = (cscore >= bcfg["medium"]).sum(axis=1)
    is_4b = n_medium == 4
    # 3 medium + the fourth (lowest-score) jet in [loose, medium)
    is_3b = (n_medium == 3) & (cscore[:, 3] >= bcfg["loose"]) & (cscore[:, 3] < bcfg["medium"])
    keep = is_4b | is_3b
    if not keep.any():
        return None

    cand = {k: v[keep] for k, v in cand.items()}
    cscore = cscore[keep]
    is_4b = is_4b[keep]
    gen_w = np.sign(ak.to_numpy(ev["genWeight"])[keep])

    # --- H/Y pairing: dijet mass closest to 125 GeV --------------------------
    p4 = [
        four_vec(cand["pt"][:, i], cand["eta"][:, i], cand["phi"][:, i], cand["mass"][:, i])
        for i in range(4)
    ]
    pair_m = np.stack([inv_mass(p4[i], p4[j]) for i, j in PAIRS], axis=1)  # (N, 6)
    best = np.argmin(np.abs(pair_m - rcfg["h_mass"]), axis=1)

    n = len(best)
    rows = np.arange(n)
    h_idx = np.array(PAIRS)[best]                       # (N, 2) jet indices of H
    y_idx = np.array([COMPLEMENT[b] for b in best])     # (N, 2) jet indices of Y

    def pair_p4(idx):
        comps = []
        for c in range(4):  # px, py, pz, e
            arr = np.stack([p4[i][c] for i in range(4)], axis=1)  # (N, 4)
            comps.append(arr[rows, idx[:, 0]] + arr[rows, idx[:, 1]])
        return comps

    h_p4 = pair_p4(h_idx)
    y_p4 = pair_p4(y_idx)
    m_h = pair_m[rows, best]
    _, _, _, m_y = vec_kin(*y_p4)

    # --- analysis regions from mH (before the kinematic constraint) ----------
    dm = np.abs(m_h - rcfg["h_mass"])
    region = np.full(n, "", dtype=object)
    region[dm < rcfg["sr_halfwidth"]] = "SR"
    region[(dm >= rcfg["sr_halfwidth"]) & (dm < rcfg["vr_halfwidth"])] = "VR"
    region[(dm >= rcfg["vr_halfwidth"]) & (dm < rcfg["cr_halfwidth"])] = "CR"
    in_region = region != ""
    if not in_region.any():
        return None

    # --- H kinematic constraint: scale H four-momentum to mH = 125 -----------
    scale = rcfg["h_mass"] / np.maximum(m_h, 1e-9)
    hc_p4 = [c * scale for c in h_p4]
    x_p4 = [hc + y for hc, y in zip(hc_p4, y_p4)]
    _, _, _, m_x = vec_kin(*x_p4)

    pt_h, eta_h, _, _ = vec_kin(*h_p4)
    pt_y, eta_y, _, _ = vec_kin(*y_p4)

    def pair_dr(idx):
        return delta_r(
            cand["eta"][rows, idx[:, 0]], cand["phi"][rows, idx[:, 0]],
            cand["eta"][rows, idx[:, 1]], cand["phi"][rows, idx[:, 1]],
        )

    pt_cand_sorted = np.sort(cand["pt"], axis=1)[:, ::-1]  # pT-sorted candidates

    df = pd.DataFrame({
        "mX": m_x,
        "mY": m_y,
        "mH": m_h,
        "pt_b1": pt_cand_sorted[:, 0],
        "pt_b2": pt_cand_sorted[:, 1],
        "pt_b3": pt_cand_sorted[:, 2],
        "pt_b4": pt_cand_sorted[:, 3],
        "pt_H": pt_h,
        "eta_H": eta_h,
        "pt_Y": pt_y,
        "eta_Y": eta_y,
        "dR_H": pair_dr(h_idx),
        "dR_Y": pair_dr(y_idx),
        "boundary_dist": (m_x - m_y - rcfg["h_mass"]) / np.sqrt(2.0),
        "cat": np.where(is_4b, "4b", "3b"),
        "region": region,
        "gen_w": gen_w,
    })
    return df[in_region]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="config/samples.yaml")
    ap.add_argument("--selection", default="config/selection.yaml")
    ap.add_argument("--out", default="data/ntuples/")
    ap.add_argument("--max-files", type=int, default=None,
                    help="override samples.yaml max_files")
    ap.add_argument("--file-offset", type=int, default=0,
                    help="skip the first N files (for parallel slices)")
    ap.add_argument("--tag", default=None,
                    help="output filename suffix (for parallel slices)")
    args = ap.parse_args()

    samples = load_yaml(args.samples)
    sel = load_yaml(args.selection)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, cfg in samples["pseudodata"].items():
        files = sorted(globmod.glob(cfg["path"]))
        n_files = args.max_files or cfg.get("max_files") or len(files)
        files = files[args.file_offset:args.file_offset + n_files]
        log.info("%s: %d files", name, len(files))

        chunks, n_seen = [], 0
        for events in uproot.iterate(
            [f + ":Events" for f in files],
            BRANCHES,
            step_size=cfg.get("step_size", "200 MB"),
        ):
            n_seen += len(events)
            df = process_chunk(events, sel)
            if df is not None and len(df):
                chunks.append(df)
            log.info("  processed %d events, kept %d so far",
                     n_seen, sum(len(c) for c in chunks))

        if not chunks:
            log.warning("%s: no events selected!", name)
            continue
        out = pd.concat(chunks, ignore_index=True)
        stem = f"{name}_{args.tag}" if args.tag else name
        path = out_dir / f"{stem}.parquet"
        out.to_parquet(path)
        log.info("%s: wrote %d events -> %s", name, len(out), path)
        log.info("yields:\n%s",
                 out.groupby(["region", "cat"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
