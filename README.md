# BDT Reweighting — 3b → 4b Background Modeling

Replication of the BDT-based background-estimation method used in the CMS
X → YH → bb̄bb̄ search ([CMS-HIG-20-012, arXiv:2605.02848](https://arxiv.org/abs/2605.02848)),
Section 6: a gradient-boosted reweighter
([hep_ml GBReweighter](https://arxiv.org/abs/1608.05806), the paper's Ref. [64])
learns per-event weights that morph the background-dominated **3b** control
sample into the signal-like **4b** sample.

```
NanoAOD ─► skim ─► 3b/4b × CR/VR/SR ─► GBReweighter (CR: 3b→4b) ─► validate
            uproot    parquet            hep_ml                    KS → 0
                                                                   AUC → 0.5
```

Follow-up to the [H→ZZ→4μ BDT classifier study](https://github.com/siunkim0/BDT)
— same conventions, but a fundamentally different BDT use-case:
density-ratio estimation instead of classification.

## Setup

| Item | Choice |
|------|--------|
| Pseudo-data | `TTToHadronic` 2018 NanoAODv9 MC (≈500M events) — plays the role of collision data, since no JetHT dataset is on disk |
| b tagging | DeepJet (`Jet_btagDeepFlavB`), 2018 UL WPs: loose 0.0490, medium 0.2783 |
| 4b / 3b | 4 medium tags / 3 medium + 4th in [loose, medium) — on the 4 highest-score jets |
| H/Y pairing | dijet mass closest to 125 GeV → H; remaining pair → Y |
| Regions | SR: \|mH−125\| < 20 · VR: 20–30 · CR: 30–60 GeV |
| Reweighter inputs | mX, mY, 4×b-jet pT, pT/η of H and Y, ΔR(H), ΔR(Y), boundary distance (mX−mY−125)/√2 — paper Section 6 list |
| Method | `hep_ml.reweight.GBReweighter`, trained CR(3b)→CR(4b), 50% CR holdout |
| Validation | weighted KS per variable + discriminator AUC=0.5 test, in CR holdout / VR / SR |

## Quick start

```bash
source .venv/bin/activate

# Phase 1 — skim (parallel slices)
for i in 0 1 2 3 4 5; do
  python -m src.skim --max-files 250 --file-offset $((i*250)) \
      --tag part$i --out data/ntuples/ > logs/skim_part$i.log 2>&1 &
done; wait

# Phase 2 + 3 — train + validate
bash scripts/run_all.sh            # TAG=v1 by default
```

Outputs: `data/models/gbreweighter_<TAG>.pkl`, `plots/<TAG>/<region>_<var>.png`
(Fig. 2-style overlay + ratio), `reports/validation_<TAG>.md`.

## Differences from the paper

- MC pseudo-data (tt̄ hadronic) instead of JetHT collision data; no trigger
  emulation — the Table 1 (2018) offline thresholds are applied directly.
- Single year (2018), no year-by-year fit, no signal extraction — this study
  targets the *background-modeling method* itself.
- SR(4b) is not blinded: with no signal in MC pseudo-data, the SR comparison
  is the final closure test (the paper's SR₂₀₅ trick serves this purpose).
- The H kinematic constraint is a simple four-momentum rescaling to
  mH = 125 GeV, not a per-jet fit within uncertainties.

## Iteration history

### v1 — baseline GBReweighter (1500 files, ≈72M events processed)

Skim yields (events):

| region | 3b | 4b | 4b/3b |
|--------|-----|-----|-------|
| CR | 38,361 | 11,320 | 0.295 |
| VR | 51,288 | 13,255 | 0.258 |
| SR | 323,700 | 78,769 | 0.243 |

Hyperparameters: `n_estimators=60, learning_rate=0.1, max_depth=3,
min_samples_leaf=200, subsample=0.6` (config defaults). Trained on the CR
training halves (19.2k 3b → 5.7k 4b); normalization factor 0.302 learned in
CR-train.

| Region | disc. AUC before → after | yield pred / obs | KS verdict |
|--------|--------------------------|------------------|------------|
| CR holdout | 0.545 → 0.524 | 5626 / 5564 (**+1.1%**) | improved in 13/13 variables |
| VR | 0.525 → 0.510 | 14,870 / 13,103 (**+13.5%**) | improved in 9/13 (largest: mY 0.033→0.011) |
| SR | 0.534 → 0.527 | 93,331 / 77,925 (**+19.8%**) | improved in 9/13 |

**Findings.**

1. *Shape morphing works.* In all regions the reweighted-3b shapes track the
   4b targets; the VR/SR ratio panels are flat. The discriminator AUC moves
   toward 0.5 everywhere.
2. *Cross-region yield transfer fails.* The 4b/3b ratio falls monotonically
   from CR (0.295) to SR (0.243), and the CR-learned global normalization
   over-predicts the 4b yield by exactly that ratio drift (+13.5% VR,
   +19.8% SR — cf. 0.295/0.243 = 1.21). The region-defining variable mH is
   *not* a reweighter input (by construction, as in the paper), so the model
   can only learn the yield drift through correlations of the 13 inputs with
   mH — and on tt̄ pseudo-data those correlations carry too little of it.
   The paper saw the same effect at a smaller scale (2018: VR +1.6%,
   SR(est)/SR(4b) +5.8% from Table 2).
3. On tt̄ pseudo-data the 3b/4b samples are far more alike than the paper's
   multijet data to begin with (raw discriminator AUC 0.53–0.55, several
   raw KS already < 0.01), so the shape part of the problem is easier here;
   the yield-transfer part is what's hard.

### v1 drift diagnosis (`src/diagnose.py`)

| region | observed 4b/3b | model mean weight | pred/obs |
|--------|---------------|-------------------|----------|
| CR | 0.295 | 0.292 | 0.990 |
| VR | 0.258 | 0.290 | 1.122 |
| SR | 0.243 | 0.288 | 1.185 |

`plots/diagnostics/ratio_vs_mH.png` shows the observed 4b/3b ratio is
**V-shaped in mH** — ≈0.38 at the low CR sideband, dipping to ≈0.24 at
mH ≈ 125, recovering to ≈0.35 at the high sideband — while the model's mean
predicted weight is flat at ≈0.29 (the CR average) across the entire range.

The feature scan (`plots/diagnostics/feature_mH_correlation.png`) shows why:
the largest |Spearman ρ(feature, mH)| among the 13 inputs is 0.19 (dR_H);
all others are below 0.1. The reweighter inputs are nearly orthogonal to the
region variable, so the yield drift is **unlearnable from the paper's input
set** on this sample. Hyperparameter tuning cannot fix this; the information
is absent, not under-exploited.

Note the geometry: the CR covers *both* mH sidebands, so adding mH as an
input would require the trees to **interpolate across the [95, 155] GeV gap**
(not extrapolate). The CR inner-edge ratio values (≈0.26–0.28) are already
much closer to the true VR/SR values (0.24–0.27) than the flat CR average
(0.295) — which motivates an mH-aware normalization correction.

### v2 — factorized mH normalization fit (production)

Fix for the v1 yield drift: the prediction is factorized into
**shape × normalization**,

> w(event) = norm × w_GBR(13 features) × c(mH),

where c(mH) is a quadratic in (mH − 125) fitted to the 4b/(reweighted 3b)
ratio in 12 bins over the two CR sidebands (`fit_norm_poly` in
`src/train_reweighter.py`) and *interpolated* across the VR/SR gap. The
GBReweighter itself is unchanged from v1. Configured by
`selection.yaml::norm_fit` (degree 0 restores v1).

| Region | yield pred/obs v1 | **v2** | disc. AUC after (v2) |
|--------|-------------------|--------|----------------------|
| CR holdout | +1.1% | **+0.7%** | 0.524 |
| VR | +13.5% | **+1.9%** | 0.511 |
| SR | +19.8% | **+1.2%** | 0.525 |

Per-region mean weight now tracks the observed ratio (CR 0.291/0.295,
VR 0.260/0.258, SR 0.244/0.243), and `plots/diagnostics_v2/ratio_vs_mH.png`
shows the model curve riding the observed V-shape through the interpolation
window. VR shape KS values are statistically unchanged from v1 (the
correction is a slowly-varying function of mH, so it barely perturbs
non-mH shapes).

**Lesson.** The GBReweighter learns the density ratio *restricted to the
manifold its inputs span*. Any drift along a direction orthogonal to the
inputs (here: mH, deliberately excluded) silently becomes a constant in the
prediction. The fix does not require adding the variable to the BDT — a
factorized 1-D parametric correction, fitted in the control region and
validated in an independent region, is enough, and keeps the
tree-interpolation pathology out of the model.

## Author

**Siun Kim**
Department of Physics, Sungkyunkwan University
