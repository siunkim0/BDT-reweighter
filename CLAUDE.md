# CLAUDE.md — BDT reweighting (3b → 4b background modeling)

Project guide for Claude Code. Read this first.

**Update this file when making significant changes to the codebase.**

## Project goal

Replicate the BDT-based background-modeling method of CMS-HIG-20-012
(X → YH → bb̄bb̄ search, arXiv:2605.02848, `2605.02848v1-3.pdf` in repo root):
a GBReweighter (hep_ml, paper Ref. [64] = arXiv:1608.05806) learns per-event
weights that morph the background-dominated **3b** sample into the **4b**
sample. Train in CR, validate in VR (KS distances → 0, discriminator
AUC → 0.5), apply in SR.

This is a follow-up methodology study to the
[H→ZZ→4μ classifier project](https://github.com/siunkim0/BDT)
(see its CLAUDE.md / README.md for conventions, which this repo inherits).

## Data

- **Pseudo-data**: `TTToHadronic` Run2 2018 NanoAODv9 MC plays the role of
  collision data (chosen because no JetHT primary dataset is on disk; tt̄
  hadronic has real b jets and huge statistics — 7195 files ≈ 500M events).
- Storage: lab NanoAOD area (path in `config/samples.yaml`, which is
  **gitignored** — the committed template is `config/samples.yaml.example`).
  The storage area is **strictly read-only: never write there**.
- Cuts and hyperparameters in `config/selection.yaml`.
  **Never hardcode paths in scripts.**

## Environment

- Python 3.11 venv at `.venv/` (created from
  `~/miniconda3/envs/ml-tutorial/bin/python`).
- **CentOS 7 / glibc 2.17**: pip wheels must be manylinux2014 →
  pins `numpy<2`, `pyarrow<15`, `xgboost<2.1` (see requirements.txt).
  Do not upgrade these.
- If a ROOT-dependent command fails, prefix with the user's alias: `rot && …`
  (uproot-based code does not need this).

## Pipeline

```
NanoAOD ─► src/skim.py ─► data/ntuples/*.parquet
        ─► src/train_reweighter.py ─► data/models/gbreweighter.pkl
        ─► src/validate.py ─► plots/, reports/validation_summary.md
```

- `src/skim.py` — paper Section 5 selection: jet cuts, lepton veto, 2018
  trigger-proxy thresholds (pT > 95/80/60/60, HT > 450), top-4 DeepJet jets,
  3b/4b categories (2018 UL WPs: loose 0.0490, medium 0.2783), H/Y pairing
  (dijet mass closest to 125), CR/VR/SR from |mH−125| (30–60/20–30/<20 GeV),
  H kinematic constraint (4-momentum scaled to mH=125) before mX.
  Supports parallel slices: `--max-files N --file-offset M --tag partK`.
- `src/train_reweighter.py` — GBReweighter on CR(3b)→CR(4b), 50% CR holdout,
  global yield normalization learned in CR-train.
- `src/validate.py` — weighted KS per variable (before/after), discriminator
  AUC test (3-fold xgboost), Fig.2-style overlay+ratio plots, yield table.
  Regions: CR holdout, VR, SR (SR unblinded — MC pseudo-data has no signal).

## Conventions (inherited from the BDT classifier repo)

- pathlib everywhere; parquet intermediates; seed 42 (`src/utils.py::SEED`);
  `logging` not `print()`; matplotlib Agg, PNG 300 dpi to `plots/`, never
  `plt.show()`.
- The CR train/holdout split is recreated deterministically from the seed via
  `src/train_reweighter.py::cr_split` — validate.py must call the same
  function, never re-implement the split.

## Common gotchas

1. **GBReweighter normalization is arbitrary** — always apply the `norm`
   factor stored in the model pickle (learned in CR-train) when predicting
   yields.
2. The pairing choice (closest to 125) sculpts mH toward the SR: region
   populations are SR-heavy on tt̄ pseudo-data, unlike the paper's
   multijet data. Expected, not a bug.
3. `Jet_jetId & 2` = tight; `Jet_puId & 4` = loose, only applied for pT < 50.
4. genWeight signs kept via `gen_w = sign(genWeight)` (≈ all +1 for powheg
   TTToHadronic).
