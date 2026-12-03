# Data notes

## OLIVES (Ophthalmic Labels for Investigating Visual Eye Semantics)
- Source: Zenodo record **7105232** (doi:10.5281/zenodo.7105232), licence **CC BY 4.0**.
- Files: `OLIVES_Dataset_Labels.zip` (~6.3 MB) and `OLIVES.zip` (~33.9 GB).
- Content (from the paper): OCT volumes (≥49 B-scans) and near-IR fundus images from two clinical trials,
  **PRIME** (diabetic retinopathy) and **TREX-DME** (diabetic macular oedema), with clinical labels (BCVA, CST,
  Patient ID, Eye ID), 16 expert biomarker labels and multiple visits per eye over ≥2 years.
- Code: https://github.com/olivesgatech/OLIVES_Dataset · Hugging Face mirror: `gOLIVES/OLIVES_Dataset`.

## How the pipeline reads the labels
1. Unzips the labels archive into `data/interim/labels/` and lists every CSV/XLSX.
2. Picks the image-level clinical table (name containing `Clinical_Data_Images`, otherwise the best-scoring
   table) and the biomarker table (name containing `Biomarker`).
3. Detects columns case-insensitively (path, Patient_ID, Eye_ID, BCVA, CST, scan).
4. Parses each image path, e.g. `/TREX DME/GILA/0201GOD/V1/OD/12.tif` →
   trial `TREX_DME`, visit `V1`, eye `OD`, B-scan 12. Visits written as `W<weeks>` become time in years;
   visits written as `V<n>` become a visit index.
5. Aggregates to one row per eye-visit (`visits.csv`) with ΔBCVA from baseline and biomarker prevalence.

If your copy of the labels differs, run `python run_pipeline.py --mode labels --inspect` and set the
`labels:` block in `config.yaml` (table names, path/patient/eye/BCVA/CST/visit columns).

## Matching images to labels
Zip members and label paths are matched on their **last four path components**
(`folder/visit/eye/file`, lower-case, spaces removed), so differences in the top-level folder name or
slashes (Windows vs macOS) don't matter. Check `results/images_report.json` → `match_rate`.

## Disk and time
- `labels` mode: ~10 MB disk, seconds.
- `full` mode: ~34 GB zip + a small extracted subset (3 B-scans per eye-visit by default).
  The download is resumable: re-run the same command after an interruption.
- Embeddings: on an M-series Mac (MPS) ResNet-50 embeds a few hundred B-scans per minute.

## Other open retinal datasets you could plug in
- Kermany OCT (CNV/DME/drusen/normal, cross-sectional), RETOUCH (multi-vendor fluid segmentation),
  Duke SD-OCT AMD. Most are cross-sectional; OLIVES is unusual in being longitudinal and open.
- AREDS (AMD, longitudinal) is available via dbGaP with an application – closest to geographic atrophy work.
