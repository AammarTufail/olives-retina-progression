# OLIVES retinal progression & stratification

![OLIVES Retina Progression workflow: data and visits, image embeddings, quality control, progression modelling of BCVA, patient stratification, reproducible report](olives_retina_progression_workflow.png)

A complete, reproducible mini-project that mirrors the core of a retinal-imaging bioinformatics role:

> **retinal OCT images → deep-learning embeddings → longitudinal mixed-effects models of visual acuity → data-driven patient stratification → clinically interpretable report**

It runs end-to-end on **macOS (Apple Silicon GPU via MPS)**, **Linux (CUDA or CPU)** and **Windows**, and downloads the open **OLIVES** dataset straight from Zenodo.

| Mode       | What it does                                                          | Download | Time                  |
| ---------- | --------------------------------------------------------------------- | -------- | --------------------- |
| `demo`   | Synthetic OLIVES-like data, whole pipeline                            | none     | ~1 min                |
| `labels` | Real OLIVES clinical labels (BCVA, CST, biomarkers)                   | 6 MB     | ~2 min                |
| `full`   | + 34 GB OCT archive, central B-scans embedded with a CNN/ViT/RETFound | 34 GB    | download + 10–60 min |

### DINOv3 results (run locally on an Apple M4 MacBook)

**→ Full write-up with all figures: [dinov3/README.md](dinov3/README.md)**  ·  step-by-step workflow page: [dinov3/workflow.html](dinov3/workflow.html) (self-contained, open in a browser)

- **Frozen DINOv3 understands OCT far better than ImageNet ResNet-50:** 15 expert-labelled biomarkers detected on held-out patients with macro AUROC **0.761 vs 0.662** (linear probe, 5-fold CV by patient, 9,408 B-scans); better on 13 of 15 biomarkers, e.g. intraretinal fluid 0.92 vs 0.84, subretinal fluid 0.93 vs 0.84. LoRA fine-tuning of 0.3 M parameters (110 min on the M4) lifts it to **0.833**, better than ResNet-50 on all 15.
- **No OCT training needed for anatomy:** DINOv3 patch features already separate the retinal layers and oedema.
- **Progression is a different story:** once each trial gets its own average slope, no baseline feature set (DINOv3, ResNet-50 or the expert labels) explains how fast vision changes in these 96 treated eyes.

![Frozen DINOv3 patch features follow the retinal layers](dinov3/figures/patch_pca.png)
![Biomarker detection on held-out patients: DINOv3 vs ResNet-50](dinov3/figures/biomarker_auroc.png)

---

## 1. The dataset: OLIVES

**OLIVES** (*Ophthalmic Labels for Investigating Visual Eye Semantics*; Prabhushankar et al., NeurIPS 2022 Datasets and Benchmarks) is one of very few **open, longitudinal** retinal datasets: the same eyes were scanned with OCT and tested for visual acuity at many visits over about two years. It is free under **CC BY 4.0** on Zenodo (record **7105232**, doi:10.5281/zenodo.7105232).

### Cohort

The data come from two clinical trials of **treated** patients with diabetic eye disease.

|                                 | PRIME | TREX-DME | All |
| ------------------------------- | ----: | -------: | --: |
| Disease focus                   | diabetic retinopathy (DR) | diabetic macular oedema (DME) | |
| Patients                        | 40 | 47 | **87** |
| Eyes                            | 40 | 56 | **96** |
| Eye-visits                      | 660 | 934 | **1,594** |
| Labelled OCT B-scans            | 32,337 | 45,848 | **78,185** |
| Visits per eye (median)         | 19 | 16 | 17 (range 3–27) |
| Baseline BCVA, ETDRS letters (mean) | 83.3 | 67.9 | 74.3 |
| Baseline central subfield thickness, µm (mean) | 270 | 469 | 386 |
| Final ΔBCVA from baseline (median) | +1 | +10 | +5 |

Nine patients contribute both eyes, all in TREX-DME. **PRIME demographics** (from `OCT-DR.xlsx`): mean age 50.8 years (25–72), 24 men and 16 women, 35 with type 2 diabetes, median 15 years since diagnosis, median baseline HbA1c 8.45%, two treatment arms of 20, all receiving injections.

### What you download

```
Zenodo record 7105232
├── OLIVES_Dataset_Labels.zip        6 MB, labels only
│   ├── ml_centric_labels/
│   │   ├── Clinical_Data_Images.xlsx            78,185 rows, one per B-scan
│   │   └── Biomarker_Clinical_Data_Images.csv   9,408 rows = 96 eyes × 2 visits × 49 B-scans
│   └── full_labels/
│       ├── OCT-DR.xlsx      PRIME patients: age, sex, ethnicity, diabetes type and duration, HbA1c, BMI, arm, DRSS
│       └── OCT-DME.xlsx     TREX-DME per-visit ETDRS, Snellen and OCT thickness
└── OLIVES.zip                       31.6 GB, the images
    └── OLIVES/
        ├── TREX_DME.zip     19.5 GB ┐ zips inside the zip:
        └── Prime_FULL.zip   14.4 GB ┘ 161,081 images (OCT B-scans + near-infrared fundus images)
```

### Label tables

`Clinical_Data_Images.xlsx` has one row per B-scan:

| Column | Meaning | Example |
| --- | --- | --- |
| `File_Path` | path of the B-scan (encodes trial, arm, patient, visit, eye, slice) | `/TREX DME/GILA/0234GOD/V1/OD/TREXW_000027.tif` |
| `Patient_ID` | person; both eyes share it, so all splits are by patient | 234 |
| `Eye_ID` | eye | 12 |
| `BCVA` | best-corrected visual acuity at that visit, ETDRS letters (0–100) | 73 |
| `CST` | central subfield thickness at that visit, µm | 517 |

`Biomarker_Clinical_Data_Images.csv` adds 16 expert yes/no labels per B-scan at each eye's first and last visit: atrophy/thinning of retinal layers, EZ disruption, DRIL, intraretinal haemorrhages, hyperreflective foci, partially/fully attached vitreous face, preretinal tissue/haemorrhage, vitreous debris, vitreomacular traction, diffuse retinal thickening/macular oedema, intraretinal fluid (IRF), subretinal fluid (SRF), RPE disruption, serous PED and subretinal hyperreflective material.

### How a file path carries the metadata

```
/TREX DME / GILA / 0201GOD / V1 / OD / TREXJ_000024.tif
 trial      arm    patient   visit eye  B-scan 24 of 49 (centre of the volume)
/Prime_FULL / 01-001 / W0 / OS / 27.png          PRIME: visits are labelled by week (W0 = week 0)
```

OD = right eye, OS = left eye. Each eye-visit has an OCT **volume** of about 49 parallel B-scans across the macula. All 78,185 paths parse (100%).

### What this project uses

- **Outcome:** ΔBCVA, the change in letters from each eye's own first visit; time = visit number since baseline.
- **Images:** the 3 most central B-scans (through the fovea) of every eye-visit: 4,782 images (1.1 GB), 100% matched to the labels, streamed out of the nested zips in one pass (about 5 minutes).
- **Image features:** ResNet-50 (ImageNet weights, frozen) → 2,048 numbers per B-scan, averaged per visit; each eye's **baseline** vector is reduced to 5 principal components (25% of variance), so later outcomes never leak into the features.
- **Clinical features** (labels mode and robustness check): baseline biomarker prevalence (share of an eye's B-scans showing each biomarker) + CST.
- **Not yet used:** demographics and HbA1c (`OCT-DR.xlsx`), injection records, PRIME's week-based visit times.

### Data quality

Missing BCVA/CST 0.06%; no duplicate eye-visits; no BCVA outside 0–100; 11 visit-to-visit jumps larger than 15 letters; no eye with a single visit. **Shortcut check:** a classifier predicts the trial from the baseline image features with 94% balanced accuracy (cross-validated by patient), so the features largely encode trial/site/device. Every model adjusts for trial, and clusters are interpreted with care.

---

## 2. Results summary

From the full-mode run (ResNet-50 embeddings, 3 central B-scans per visit, 5 PCs, seed in `config.yaml`). The command-line pipeline and `notebooks/olives_full_analysis.ipynb` reproduce each other's numbers exactly.

### Headline

1. **Vision improves slowly on average:** +0.16 ETDRS letters per visit (95% CI 0.09 to 0.23; p < 0.001), about +2.6 letters over 16 visits.
2. **Eyes differ a lot:** the SD of eye-specific slopes is 0.28 letters per visit, almost twice the average. TREX-DME eyes mostly improve (median final ΔBCVA +10); PRIME eyes, which start near normal, change little (+1).
3. **Generic image features add little:** adding the image PCs does not improve the model (likelihood-ratio test p = 0.84) and lowers held-out prediction error only from 7.11 to 6.77 letters. *Update: in a fresh environment (statsmodels 0.15) the M1 fit reaches a better optimum (AIC 8,490) and the LR test gives p = 0.0005, but p = 0.20 once both models get a trial × time slope; the conclusion stands for that reason. See [dinov3/README.md §4](dinov3/README.md#4-robustness-image-signal-or-trial-signal).*
4. **Expert biomarker labels do help:** replacing the image features with the 16 biomarkers + CST gives a significant improvement (p = 0.010).
5. **Baseline strata are not reliable:** k-means finds 4 groups whose later slopes look different, but they are unstable and largely re-discover the two trials.

### Longitudinal mixed model (statsmodels, REML)

`ΔBCVA ~ time + baseline BCVA + trial + PC1–5 + time × PC1–5`, random intercept and slope per eye, 1,497 follow-up visits of 96 eyes.

| Term | Estimate | 95% CI | p |
| --- | ---: | ---: | ---: |
| time (average slope, letters/visit) | +0.161 | 0.087 to 0.235 | < 0.001 |
| baseline BCVA (per letter, centred) | −0.384 | −0.535 to −0.234 | < 0.001 |
| trial TREX-DME vs PRIME | −1.66 | −5.59 to 2.27 | 0.41 |
| time × PC1 | +0.184 | 0.111 to 0.258 | < 0.001 |
| time × PC2–PC5 | ≈ 0 | all CIs include 0 | 0.73–0.97 |
| SD of eye-specific slopes | 0.283 | | |

Eyes that start worse gain more (room to improve, regression to the mean). PC1 is largely the axis that separates the two trials, so its interaction with time should not be read as a disease signal. Model comparison M0 (clinical) vs M1 (+ image PCs): AIC 8,502 vs 8,516, LR χ² = 5.66 on 10 df, p = 0.84.

### Prediction for new patients

Trained on 71 eyes, tested on 25 eyes of 22 held-out patients (PCA refitted on training eyes only); mean absolute error of ΔBCVA in letters:

| Model | MAE | RMSE |
| --- | ---: | ---: |
| No change (ΔBCVA = 0) | 7.50 | 9.41 |
| M0: time + baseline BCVA + trial | 7.11 | 10.29 |
| M1: + image PCs | 6.77 | 10.19 |
| M1 with clinical biomarker features instead | 6.94 | |
| Bayesian M1 | 6.75 | |

### Stratification

k chosen from 2–5 by silhouette and bootstrap stability: **k = 4** (23, 25, 34 and 14 eyes), silhouette 0.20, bootstrap ARI 0.37. No k reached the 0.75 stability target. Later slopes differ by stratum on a Kruskal–Wallis test (p = 0.0003), but the stratum × time terms in a mixed model are not significant (p = 0.93, 0.25, 0.16). The strata partly mirror the trials (Cramér's V 0.52; one stratum is entirely TREX-DME). **Treat them as exploratory.**

### Robustness: trial or disease?

| Baseline features | Trial probe (balanced acc.) | LR test p, M1 vs M0 | Held-out MAE, M1 |
| --- | ---: | ---: | ---: |
| ResNet-50 image embeddings | 0.94 | 0.84 | 6.77 |
| Same, trial means subtracted | removed | 0.27 | 6.81 |
| Clinical labels: 16 biomarkers + CST | 0.86 | **0.010** | 6.94 |

Removing the trial effect also dissolves the image strata (agreement with the original strata ARI 0.24). The ImageNet features are the weak link; a retina-specific backbone (RETFound) is the next thing to test.

### Bayesian hierarchical model (PyMC + nutpie)

Correlated eye-level intercepts and slopes, weakly informative priors, 4 chains × 1,000 draws; R-hat ≤ 1.01, ESS ≥ 700, no divergences.

| Quantity | Posterior |
| --- | --- |
| Average slope | +0.162 letters/visit (94% CrI 0.093 to 0.233); P(slope > 0) > 0.999 |
| SD of eye slopes | 0.289 (0.220 to 0.367); ~95% of eyes between −0.40 and +0.73 |
| Intercept–slope correlation | −0.01 (−0.28 to 0.27) |
| Eyes credibly improving / worsening | 26 / 5 (65 uncertain) |
| LOO: image features vs clinical only | tie (elpd difference 0.3) |
| LOO: Student-t vs Normal errors | Student-t better by 3.3 SE; ν ≈ 3.6 (heavy tails) |
| Held-out 90% predictive intervals | cover 83% of visits (slightly too narrow) |
| Posterior predictive check | 93.5% of observed visits inside their 90% interval |

The Bayesian and frequentist estimates agree closely. The Bayesian model adds an interval for the between-eye spread, a probability for every eye, and evidence that visit-to-visit changes are heavy-tailed, so a Student-t likelihood should be the default for prediction.

### What the results support, and what they don't

| Supported | Not supported |
| --- | --- |
| A small average gain in vision under treatment (+0.16 letters/visit) | Generic ImageNet features predicting the rate of change |
| Large between-eye differences in that rate | Stable, clinically meaningful baseline strata |
| More gain when baseline vision is worse | Natural-history rates (all eyes were treated) |
| Expert biomarker labels explaining the rate of change | Transfer of the estimates to GA or Stargardt (the pipeline transfers, the numbers don't) |

### Where to see the results

- `results/report.html`: single-file interactive report (open in a browser); `results/REPORT.md` for text.
- `results/*.json`, `per_eye_slopes.csv`, `strata.csv`: all numbers above.
- `notebooks/olives_full_analysis.ipynb`: the whole analysis A–Z with explanations and interactive charts.
- `presentation/index.html`: step-by-step walkthrough for presenting, with annotated OCT scans (figures rebuilt by `presentation/make_figures.py`).

---

## 3. Quick start (conda, all three systems)

The setup scripts build one **conda environment** (`olives-retina`, Python 3.11, conda-forge) and the run scripts use it automatically, so you never need `conda activate` for the scripted runs. Re-running setup updates the environment instead of duplicating it.

**Need conda?** Any of Miniforge (recommended), Miniconda or Anaconda works. No conda yet: add `--install-conda` (macOS/Linux) or `-InstallConda` (Windows) and the script installs Miniforge for you.

### macOS (Apple Silicon or Intel)

```bash
cd olives-retina-progression
chmod +x scripts/*.sh
./scripts/setup_mac.sh --images   # conda env + PyTorch with Apple GPU (MPS); --all adds PyMC
./scripts/run_mac.sh demo         # synthetic test run, opens the report
./scripts/run_mac.sh labels       # real OLIVES clinical data
./scripts/run_mac.sh full         # real OCT images (asks before the 34 GB download)
./scripts/run_mac.sh test         # unit + smoke tests
```

### Linux (workstation or HPC)

```bash
chmod +x scripts/*.sh
./scripts/setup_linux.sh --images     # CUDA build of PyTorch if an NVIDIA driver is found, else CPU
./scripts/run_linux.sh demo
./scripts/run_linux.sh full --yes
```

On a cluster: `module load miniforge3` (name varies) first. To get the CUDA build from a login node without a GPU: `CONDA_OVERRIDE_CUDA=12.4 ./scripts/setup_linux.sh --images`.

### Windows 10/11 (PowerShell or double-click)

```powershell
.\scripts\setup_windows.ps1 -Images     # or double-click scripts\setup_windows.bat
.\scripts\run_windows.ps1 demo
.\scripts\run_windows.ps1 labels
.\scripts\run_windows.ps1 full --yes
```

Works from a normal PowerShell window (no `conda init` needed). If PowerShell blocks scripts: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use the `.bat` files.

### Setup options

| macOS / Linux       | Windows           | What it does                                                                                |
| ------------------- | ----------------- | ------------------------------------------------------------------------------------------- |
| `--images`        | `-Images`       | add PyTorch, torchvision, timm, huggingface_hub, transformers, peft (full mode, DINOv3)      |
| `--bayes`         | `-Bayes`        | add PyMC + ArviZ + nutpie (`--bayes` model; nutpie needs no C++ compiler)                 |
| `--all`           | `-All`          | images + Bayesian                                                                           |
| `--name NAME`     | `-EnvName NAME` | use another environment name (remembered in `.conda-env`)                                 |
| `--install-conda` | `-InstallConda` | install Miniforge if no conda is found                                                      |
| `--recreate`      | `-Recreate`     | delete and rebuild the environment                                                          |
| `--pip-torch`     | `-PipTorch`     | PyTorch from pip wheels instead of conda-forge (fallback is automatic if conda-forge fails) |

Setup also registers a Jupyter kernel, *Python (olives-retina)*, for the notebooks (`notebooks/olives_full_analysis.ipynb`).

### By hand

```bash
conda env create -f environment.yml          # core; or environment-all.yml for everything
conda activate olives-retina
python run_pipeline.py --mode demo
```

Without conda, `pip install -r requirements.txt` (+ `requirements-images.txt`, `requirements-bayes.txt`) in a virtualenv still works.

---

## 4. What the pipeline does

| Step           | Module                                                                                                                                                                                           | Output                                                        |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------- |
| 1 download     | `steps/s01_download.py` – Zenodo REST API, resumable, md5-checked, disk-space check                                                                                                           | `data/raw/*.zip`                                            |
| 2 labels       | `steps/s02_labels.py` – finds the label tables, auto-detects columns, parses trial/visit/eye from image paths                                                                                 | `data/processed/images.csv`, `visits.csv`                 |
| 3 images       | `steps/s03_images.py` – keeps the *k* most central B-scans per eye-visit, extracts only those from the zip                                                                                  | `data/interim/image_index.csv`                              |
| 4 embeddings   | `steps/s04_embeddings.py` – ResNet-50, DINOv2 or **RETFound**, pooled per eye-visit (MPS/CUDA/CPU)                                                                                      | `data/processed/visit_embeddings.npz`                       |
| 5 QC           | `steps/s05_qc.py` – missingness, visits per eye, implausible values, both-eye patients, **trial/site probe** on embeddings                                                              | `results/qc_report.json`, figure                            |
| 6 longitudinal | `steps/s06_longitudinal.py` – mixed model of ΔBCVA with eye-level random intercept + slope; M0 vs M1 (+ baseline imaging PCs and PC×time); held-out **patients**; optional PyMC model | `results/longitudinal.json`, `per_eye_slopes.csv`, figure |
| 7 stratify     | `steps/s07_stratify.py` – k-means/GMM on **baseline** features, silhouette + bootstrap ARI, validated on **later** slopes                                                         | `results/stratification.json`, `strata.csv`, figure       |
| 8 report       | `steps/s08_report.py` – self-contained HTML + Markdown                                                                                                                                        | `results/report.html`, `REPORT.md`                        |

Design choices worth discussing in an interview (see `docs/INTERVIEW_TALKING_POINTS.md`):

- **Patient-level splits** everywhere (both eyes of a patient never straddle train/test).
- **Baseline-only features** for stratification, so validating strata on later progression is not circular.
- **PCA fitted on training eyes only** for the held-out evaluation.
- **ΔBCVA from baseline** as outcome, adjusted for baseline BCVA (regression to the mean).
- **Site/trial probe**: if embeddings predict the trial almost perfectly, clusters may be site artefacts.

## 5. Configuration

Everything lives in `config.yaml`: backbone (`resnet50`, `dinov2_small`, `retfound_oct`, `dinov3_vits16` / `dinov3_vitb16` / `dinov3_vitl16` / `dinov3_vith16plus` / `dinov3_vit7b16`, `timm:<name>`), B-scans per visit, number of PCs, candidate *k*, bootstrap count, held-out fraction, and the `finetune:` defaults for DINOv3.

**If the label columns are not detected** (OLIVES releases have used slightly different names):

```bash
./scripts/run_mac.sh inspect        # prints every table, its columns and the detected mapping
```

then copy the exact names into the `labels:` block of `config.yaml`.

**RETFound** (retinal foundation model, Nature 2023) is gated on Hugging Face: open `https://huggingface.co/YukunZhou/RETFound_mae_natureOCT`, accept the terms, run `huggingface-cli login`, then set `backbone: retfound_oct`. Its weights are CC BY-NC 4.0 (research use).

**Already downloaded OLIVES?** Set `images.root: /path/to/unzipped/OLIVES` to skip the zip.

## 6. Re-running parts

```bash
python run_pipeline.py --mode labels --steps longitudinal,stratify,report
python run_pipeline.py --mode full --steps embeddings,qc,longitudinal,stratify,report
python run_pipeline.py --mode labels --bayes          # adds the PyMC model
```

### DINOv3: frozen features and fine-tuning

[DINOv3](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) (Meta AI, August 2025) runs **on top of** the main pipeline in its own folder, [`dinov3/`](dinov3/README.md): results in `dinov3/results/<run>/`, caches in `dinov3/cache/`, features in `dinov3/features/`; the raw data in `data/` is shared and the ResNet-50 results stay untouched. `./dinov3/run_all.sh` reproduces every run in the DINOv3 write-up.

1. Once: `./scripts/setup_mac.sh --images`. Optional: accept the DINOv3 licence on Hugging Face and `huggingface-cli login`; without a login the code loads timm's ungated copy of the same weights.
2. Main pipeline done once: `./scripts/run_mac.sh full`.
3. Run:

```bash
./scripts/run_dinov3.sh --quick          # 2 folds, 1 epoch: checks everything works
./scripts/run_dinov3.sh                  # frozen DINOv3 + fine-tuning + comparison (defaults: finetune: in config.yaml)
./scripts/run_dinov3.sh --model dinov3_vitl16 --strategy lora --epochs 20 --batch-size 16
python run_finetune.py finetune --strategy linear_probe   # minutes; or frozen | finetune | compare | all
```

or step by step with explanations in `notebooks/dinov3_finetuning.ipynb`.

- **Frozen:** DINOv3 embeds the 4,782 central B-scans; the full analysis runs in `dinov3/results/<model>_frozen/`.
- **Fine-tuned:** the network learns the **16 expert biomarkers** on 9,408 labelled B-scans (not the 96 progression slopes, which are far too few). Strategies: `linear_probe`, `last_blocks`, `lora` (default), `full`.
- **No leakage:** 5-fold cross-validation **by patient**, balanced by trial; early stopping on training patients only; every eye's features come from the fold model that never saw that patient (out-of-fold). The mixed models, strata and report then run unchanged in `dinov3/results/<model>_<strategy>/` (and `…_probs/` for the 16 predicted biomarker probabilities).
- **Compare:** `dinov3/results/comparison.csv` puts the ResNet-50 run and every DINOv3 run side by side (trial probe, LR test, held-out MAE, strata stability, biomarker AUROC).

Measured on an Apple M4 (16 GB): frozen embeddings + full analysis ViT-S 1 min, ViT-B 2 min, ViT-L 6 min; linear probes 2–11 min; LoRA ViT-S 5 folds × ≤10 epochs about 2 h (bf16 on MPS, ~2.3 min per epoch).

## 7. Project layout

```
olives-retina-progression/
├── run_pipeline.py            one entry point (modes, steps, inspect)
├── run_finetune.py            DINOv3 frozen / fine-tuning / comparison (scripts/run_dinov3.sh wraps it)
├── dinov3/                    DINOv3 study: README with results, figures/, run_all.sh, robustness.py, make_figures.py
├── config.yaml                all settings
├── src/retprog/               package: utils, columns, features, synthetic, finetune (DINOv3), steps/s01…s08
├── scripts/                   setup + run for macOS, Linux, Windows (.sh / .ps1 / .bat)
├── tests/                     pytest: path parsing, column detection, leakage, zip matching, full demo
├── notebooks/                 olives_full_analysis.ipynb (A–Z analysis), dinov3_finetuning.ipynb, walkthrough.ipynb
├── presentation/              index.html walkthrough for presenting + make_figures.py
├── docs/DATA.md               dataset details, licence, citation
├── docs/INTERVIEW_TALKING_POINTS.md
├── requirements*.txt, environment.yml, pyproject.toml, Makefile
├── data/                      (created) raw / interim / processed
└── results/                   (created) JSON, CSV, figures, report.html
```

## 8. Limitations (say these before you are asked)

- OLIVES is small (≈96 eyes), treated DR/DME patients from two trials: slopes reflect treatment, not natural history, and the disease is not GA or Stargardt. The **pipeline** transfers; the **estimates** do not.
- Random effects are per eye; a patient-level effect (eye nested in patient) is the natural next step.
- ImageNet backbones are not retina-specific. DINOv3 detects the expert biomarkers much better ([dinov3/README.md](dinov3/README.md)) but, like every feature set here, does not explain progression beyond the trial; RETFound is the next backbone to compare.
- Embedding-based strata must be checked against site/device effects before clinical interpretation.

## 9. Data & citation

OLIVES: Prabhushankar M., Kokilepersaud K., Logan Y., Trejo Corona S., AlRegib G., Wykoff C. *OLIVES Dataset: Ophthalmic Labels for Investigating Visual Eye Semantics.* NeurIPS 2022 Datasets and Benchmarks. Data: doi:10.5281/zenodo.7105232, licence **CC BY 4.0**. Code in this repository: MIT.

DINOv3 (used in [dinov3/](dinov3/README.md)): Siméoni O., Vo H.V., Seitzer M., Baldassarre F., Oquab M., Jose C., Khalidov V., Szafraniec M., Yi S., Ramamonjisoa M., Massa F., Haziza D., Wehrstedt L., Wang J., Darcet T., Moutakanni T., Sentana L., Roberts C., Vedaldi A., Tolan J., Brandt J., Couprie C., Mairal J., Jégou H., Labatut P., Bojanowski P. *DINOv3.* 2025. [arXiv:2508.10104](https://arxiv.org/abs/2508.10104). Weights under the DINOv3 licence.

Source trials: PRIME, Yu H.J. *et al.*, Am J Ophthalmol 2021;226:126–136, [doi:10.1016/j.ajo.2021.01.024](https://doi.org/10.1016/j.ajo.2021.01.024); TREX-DME, Payne J.F. *et al.*, Ophthalmology 2017;124(1):74–81, [doi:10.1016/j.ophtha.2016.09.021](https://doi.org/10.1016/j.ophtha.2016.09.021). BibTeX for OLIVES and DINOv3: [dinov3/README.md#references](dinov3/README.md#references).
