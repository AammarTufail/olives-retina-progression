# OLIVES retinal progression analysis
_Generated 2026-12-14 23:48 · mode: `full`_

## Key findings
- **Data:** 96 eyes from 87 patients, 1594 eye-visits; trials: {'PRIME': 40, 'TREX_DME': 56}.
- **Features:** image embeddings (dinov3_vitl16 linear_probe on biomarkers, out-of-fold probs, 16-d); 1594 images embedded with `dinov3_vitl16 linear_probe on biomarkers, out-of-fold probs`.
- **Average change:** ΔBCVA 0.16 letters per visit (95% CI 0.09 to 0.23).
- **Heterogeneity:** SD of eye-specific slopes 0.26 letters per visit.
- **Do baseline features add information?** LR test p = < 0.001 (AIC 8501.9 → 8485.8).
- **Held-out patients (n=22):** MAE of ΔBCVA – no change: 7.50, M0 clinical: 7.11, M1 clinical + features: 7.81.
- **Strata:** k = 2 (silhouette 0.18, bootstrap ARI 0.24); later slopes differ: Kruskal–Wallis p = < 0.001.

## Quality control
- Missing BCVA: 0.1% · median visits per eye: 17.0 · eyes with one visit: 0
- Patients contributing both eyes: 9 (handled by patient-level splits)
- Trial predictable from baseline features: balanced accuracy 0.90 – Features strongly encode the trial/site; adjust for trial in models and interpret clusters with care.

## Limitations
- Small cohort (OLIVES ≈ 96 eyes), two trials and treated eyes: rates reflect treatment, not natural history.
- Disease is DR/DME, not GA or Stargardt: the pipeline transfers, the estimates do not.
- Random effects are per eye; with both eyes from some patients a patient-level effect would be ideal.
- Embeddings from general or foundation models may encode device/site; see the trial probe above.

## Figures
![QC](figures/qc_overview.png)
![Longitudinal](figures/longitudinal.png)
![Strata](figures/stratification.png)

_Data: OLIVES (Prabhushankar et al., NeurIPS 2022), CC BY 4.0, doi:10.5281/zenodo.7105232._