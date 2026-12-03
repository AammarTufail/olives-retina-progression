# OLIVES retinal progression & stratification

A complete, reproducible mini-project that mirrors the core of a retinal-imaging bioinformatics role:

> **retinal OCT images → deep-learning embeddings → longitudinal mixed-effects models of visual acuity → data-driven patient stratification → clinically interpretable report**

It runs end-to-end on **macOS (Apple Silicon GPU via MPS)**, **Linux (CUDA or CPU)** and **Windows**, and downloads the open **OLIVES** dataset straight from Zenodo.

| Mode       | What it does                                                          | Download | Time                  |
| ---------- | --------------------------------------------------------------------- | -------- | --------------------- |
| `demo`   | Synthetic OLIVES-like data, whole pipeline                            | none     | ~1 min                |
| `labels` | Real OLIVES clinical labels (BCVA, CST, biomarkers)                   | 6 MB     | ~2 min                |
| `full`   | + 34 GB OCT archive, central B-scans embedded with a CNN/ViT/RETFound | 34 GB    | download + 10–60 min |

---

## 1. Quick start (conda, all three systems)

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
.\scripts
un_windows.ps1 demo
.\scripts
un_windows.ps1 labels
.\scripts
un_windows.ps1 full --yes
```

Works from a normal PowerShell window (no `conda init` needed). If PowerShell blocks scripts: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use the `.bat` files.

### Setup options

| macOS / Linux       | Windows           | What it does                                                                                |
| ------------------- | ----------------- | ------------------------------------------------------------------------------------------- |
| `--images`        | `-Images`       | add PyTorch, torchvision, timm, huggingface_hub (full mode)                                 |
| `--bayes`         | `-Bayes`        | add PyMC + ArviZ (`--bayes` model)                                                        |
| `--all`           | `-All`          | images + Bayesian                                                                           |
| `--name NAME`     | `-EnvName NAME` | use another environment name (remembered in `.conda-env`)                                 |
| `--install-conda` | `-InstallConda` | install Miniforge if no conda is found                                                      |
| `--recreate`      | `-Recreate`     | delete and rebuild the environment                                                          |
| `--pip-torch`     | `-PipTorch`     | PyTorch from pip wheels instead of conda-forge (fallback is automatic if conda-forge fails) |

Setup also registers a Jupyter kernel, *Python (olives-retina)*, for `notebooks/walkthrough.ipynb`.

### By hand

```bash
conda env create -f environment.yml          # core; or environment-all.yml for everything
conda activate olives-retina
python run_pipeline.py --mode demo
```

Without conda, `pip install -r requirements.txt` (+ `requirements-images.txt`, `requirements-bayes.txt`) in a virtualenv still works.

---

## 2. What the pipeline does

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

## 3. Configuration

Everything lives in `config.yaml`: backbone (`resnet50`, `dinov2_small`, `retfound_oct`, `timm:<name>`), B-scans per visit, number of PCs, candidate *k*, bootstrap count, held-out fraction.

**If the label columns are not detected** (OLIVES releases have used slightly different names):

```bash
./scripts/run_mac.sh inspect        # prints every table, its columns and the detected mapping
```

then copy the exact names into the `labels:` block of `config.yaml`.

**RETFound** (retinal foundation model, Nature 2023) is gated on Hugging Face: open `https://huggingface.co/YukunZhou/RETFound_mae_natureOCT`, accept the terms, run `huggingface-cli login`, then set `backbone: retfound_oct`. Its weights are CC BY-NC 4.0 (research use).

**Already downloaded OLIVES?** Set `images.root: /path/to/unzipped/OLIVES` to skip the zip.

## 4. Re-running parts

```bash
python run_pipeline.py --mode labels --steps longitudinal,stratify,report
python run_pipeline.py --mode full --steps embeddings,qc,longitudinal,stratify,report
python run_pipeline.py --mode labels --bayes          # adds the PyMC model
```

## 5. Project layout

```
olives-retina-progression/
├── run_pipeline.py            one entry point (modes, steps, inspect)
├── config.yaml                all settings
├── src/retprog/               package: utils, columns, features, synthetic, steps/s01…s08
├── scripts/                   setup + run for macOS, Linux, Windows (.sh / .ps1 / .bat)
├── tests/                     pytest: path parsing, column detection, leakage, zip matching, full demo
├── notebooks/walkthrough.ipynb
├── docs/DATA.md               dataset details, licence, citation
├── docs/INTERVIEW_TALKING_POINTS.md
├── requirements*.txt, environment.yml, pyproject.toml, Makefile
├── data/                      (created) raw / interim / processed
└── results/                   (created) JSON, CSV, figures, report.html
```

## 6. Limitations (say these before you are asked)

- OLIVES is small (≈96 eyes), treated DR/DME patients from two trials: slopes reflect treatment, not natural history, and the disease is not GA or Stargardt. The **pipeline** transfers; the **estimates** do not.
- Random effects are per eye; a patient-level effect (eye nested in patient) is the natural next step.
- ImageNet backbones are not retina-specific; RETFound features are preferable when access is available.
- Embedding-based strata must be checked against site/device effects before clinical interpretation.

## 7. Data & citation

OLIVES: Prabhushankar M., Kokilepersaud K., Logan Y., Trejo Corona S., AlRegib G., Wykoff C. *OLIVES Dataset: Ophthalmic Labels for Investigating Visual Eye Semantics.* NeurIPS 2022 Datasets and Benchmarks. Data: doi:10.5281/zenodo.7105232, licence **CC BY 4.0**. Code in this repository: MIT.
