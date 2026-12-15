# DINOv3 on OLIVES: does a 2025 self-supervised vision foundation model understand retinal OCT?

This folder is a self-contained DINOv3 study on top of the main OLIVES pipeline (see the [project README](../README.md)).
It reuses the same raw data (`data/raw`, the 34 GB Zenodo archive) and the same analysis code, and writes only under `dinov3/`.
**Every number below was computed locally on one MacBook (Apple M4, 16 GB, PyTorch on the Apple GPU via MPS); no cloud.**

> **Bottom line.**
> 1. **Yes for image understanding.** With *frozen* DINOv3 features and only a linear read-out, 15 expert-labelled OCT biomarkers are detected on **held-out patients** with macro AUROC **0.761** vs **0.662** for an ImageNet ResNet-50 (better on 13 of 15 biomarkers; intraretinal fluid 0.92 vs 0.84, subretinal fluid 0.93 vs 0.84, DRT/macular oedema 0.95 vs 0.92). **Fine-tuning** only 0.3 M LoRA parameters (1.4 % of the model, 110 min on the laptop GPU) raises this to **0.833**, better than ResNet-50 on all 15 biomarkers.
> 2. **Without any OCT training, its patch features already follow the retinal layers** (figure 1).
> 3. **Not (yet) for predicting progression.** No baseline feature set (DINOv3, ResNet-50 or even the expert labels themselves) explains how fast vision changes once the two trials are allowed their own average slope. That is a property of this cohort (96 treated eyes, two trials), not of DINOv3, and it is shown in figure 5.

---

## 1. Frozen DINOv3 sees retinal anatomy with zero OCT training

![DINOv3 patch features: PCA to RGB on six OCT B-scans](figures/patch_pca.png)

Each B-scan is cut into 28 × 28 patches; DINOv3 ViT-L/16 (frozen, never trained on OCT) gives one 1,024-d vector per patch.
One PCA fitted jointly on all six scans maps every patch to a colour. The same colours land on the same layers in every eye and in both trials:
inner retina (green/blue), outer retina and RPE (purple), choroid (red/orange). In the right-hand DME eye the cystoid oedema gets its own olive colour. No labels were used.

## 2. Biomarker detection on held-out patients: DINOv3 vs ResNet-50

![Out-of-fold AUROC per biomarker](figures/biomarker_auroc.png)

**Task.** 9,408 B-scans (96 eyes × first and last visit × 49 scans) carry 16 yes/no expert labels. Each backbone embeds every scan once (frozen);
a logistic regression per biomarker is trained on 4 folds of **patients** and scored on the 5th (5-fold CV by patient, both eyes of a patient always together, folds balanced by trial).
Serous PED cannot be scored out-of-fold (all its positive scans come from one fold), which leaves 15 biomarkers.

| Frozen backbone + linear probe | feature dim | macro AUROC | macro AP | time on M4 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50 (ImageNet, 2015) | 2,048 | 0.662 | 0.343 | 3 min |
| **DINOv3 ViT-S/16** (21 M params) | 384 | **0.761** | **0.410** | 1.5 min |
| DINOv3 ViT-B/16 (86 M) | 768 | 0.748 | 0.401 | 4 min |
| DINOv3 ViT-L/16 (300 M) | 1,024 | 0.740 | 0.397 | 10 min |
| **DINOv3 ViT-S/16, LoRA fine-tuned** | 384 | **0.833** | **0.458** | 110 min |

![ROC curves of the four most balanced biomarkers](figures/roc_curves.png)

The gain is largest exactly where clinicians look first: fluid (IRF, SRF), hyper-reflective foci and the vitreoretinal interface.
The smallest model is the best here: with ~9k labelled scans and a linear read-out, the extra capacity of ViT-B/L does not pay off.

### Fine-tuning with LoRA: +0.07 AUROC for 0.3 M trained parameters

Rank-16 LoRA adapters on the attention projections of DINOv3 ViT-S/16 (0.30 M of 21.9 M parameters trainable) plus a 16-way head were trained per fold on the training patients only,
then scored on the held-out fold, exactly like the probes. Out-of-fold macro AUROC rises from 0.761 (frozen) to **0.833** (macro AP 0.410 → 0.458);
14 of 15 biomarkers improve (EZ disruption 0.68 → 0.85, atrophy 0.74 → 0.88, partially attached vitreous 0.77 → 0.85). Only DRIL (≈ 30 positive scans) drops, 0.71 → 0.64.

![LoRA training curves](figures/training_curves.png)

Each fold took about 22 min (10 epochs × ~130 s, bf16 on MPS). Validation AUROC (on held-out *training* patients) was still creeping up at epoch 10 in every fold, so early stopping never fired and a longer run would likely add a little more.
The fold-to-fold spread (0.77–0.88) reflects which patients land in each fold, the same heterogeneity the progression analysis runs into.

### Raw feature space, no read-out

![t-SNE of 4,000 labelled B-scans](figures/embedding_map.png)

Without any training, a 15-nearest-neighbour classifier in the raw feature space (patients held out) separates the most balanced label slightly better with DINOv3 (AUROC 0.66 vs 0.60).
Nearest-neighbour *retrieval* across all 9,408 scans is a tie: for scans with a biomarker, the 10 nearest scans of *other* patients carry it 2.4× more often than its base rate with DINOv3 ViT-S and 2.2× with ResNet-50 (median over biomarkers 1.44× vs 1.52×). DINOv3's advantage shows once a read-out is learned, not in raw cosine distance.

## 3. Downstream: the same longitudinal analysis with DINOv3 features

Every feature set was run through the unchanged pipeline (steps 5–8 of the project): QC with the trial "shortcut" probe, a mixed model of ΔBCVA
(eye random intercept + slope; M0 clinical vs M1 + 5 baseline PCs and PC × time), held-out patients, and baseline stratification.

![Downstream comparison](figures/progression.png)

| Baseline features | trial probe ↓ | LR test A, p | held-out MAE (letters) | strata: k | bootstrap ARI |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 embeddings | 0.94 | 0.0005 | **6.77** | 4 | 0.37 |
| DINOv3 ViT-S embeddings | 0.94 | 0.0002 | 6.92 | 4 | 0.42 |
| DINOv3 ViT-B embeddings | **0.89** | 0.0002 | 6.88 | 4 | 0.34 |
| DINOv3 ViT-L embeddings | 0.91 | 0.0010 | 6.80 | 4 | 0.38 |
| DINOv3 ViT-B → 16 predicted biomarkers | 0.91 | 0.0006 | 6.91 | 5 | **0.67** |
| DINOv3 ViT-S **LoRA** embeddings | 0.97 | 0.00005 | 7.00 | 4 | 0.48 |
| DINOv3 ViT-S **LoRA** → 16 predicted biomarkers | 0.91 | 0.003 | 7.50 | 4 | 0.48 |

Reference: no change 7.50, clinical-only M0 7.11 letters. Held-out = 25 eyes of 22 patients never seen in fitting.

- DINOv3 encodes the trial (site, device, protocol) a little less than ResNet-50 (0.89–0.91 vs 0.94), and strata built on its 16 predicted biomarkers are much more reproducible (bootstrap ARI 0.67 vs 0.37), though still below the 0.75 target.
- For predicting the next visits of new patients, all frozen image embeddings are within 0.15 letters of each other (6.77–6.92); none is clearly better.
- Fine-tuning makes the biomarker read-out better but not the progression model: LoRA embeddings encode the trial even more strongly (0.97) and do not lower the held-out error (7.00). Better biomarker detection does not translate into better progression prediction here, consistent with section 4.

## 4. Robustness: image signal or trial signal?

The pipeline's M0 adjusts for trial with an intercept, but not with a trial-specific **slope**. Image features predict the trial with ~90% balanced accuracy,
so "M1 beats M0" could simply mean "TREX-DME eyes improve faster than PRIME eyes". [`robustness.py`](robustness.py) repeats the test four ways for every feature set:

![Robustness of the LR test](figures/robustness.png)

| Test | ResNet-50 | DINOv3 S | DINOv3 B | DINOv3 L | DINOv3 S LoRA | DINOv3 B → biomarkers | expert labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A original (trial intercept) | 0.0005 | 0.0002 | 0.0002 | 0.001 | 0.00005 | 0.0006 | 0.010 |
| B + trial × time in both models | 0.20 | 0.23 | 0.24 | 0.12 | 0.17 | 0.31 | 0.55 |
| C B + features centred within trial | 0.18 | 0.18 | 0.27 | 0.09 | 0.09 | 0.30 | 0.33 |
| D within TREX-DME only (56 eyes) | 0.19 | 0.25 | 0.38 | 0.22 | 0.11 | 0.06 | 0.68 |

All 11 feature sets, including the LoRA-predicted biomarkers (A 0.003, B 0.50, C 0.42, D 0.60), are in [`figures/robustness.csv`](figures/robustness.csv).

**Every feature set passes A and fails B–D,** including the 16 expert labels. In OLIVES the baseline image (or what a retina specialist annotates on it) does not explain the eye-to-eye differences in the rate of vision change beyond the trial difference.
96 treated eyes are too few for that; the right test is a larger, untreated, single-protocol cohort (e.g. geographic atrophy natural history).

## 5. What this shows, and what it doesn't

| Supported | Not supported |
| --- | --- |
| Frozen DINOv3 is a much better OCT feature extractor than ImageNet ResNet-50 (+0.10 macro AUROC on held-out patients, 13/15 biomarkers); LoRA fine-tuning adds another +0.07 (0.833, 15/15 vs ResNet-50) | That DINOv3 (or any baseline imaging feature here) predicts the rate of vision change beyond the trial |
| A 21 M-parameter ViT-S is enough; larger DINOv3 models do not help with a linear read-out on 9k scans | That raw DINOv3 similarity search beats ResNet-50 (it is a tie) |
| Its patch features align with retinal layers and oedema without any OCT training | Clinical use: two trials, 96 treated DR/DME eyes, one device per trial |
| Everything runs on a laptop GPU (frozen features: minutes; LoRA: about 2 h) | That better biomarker detection (LoRA) improves progression prediction: it does not (held-out MAE 7.00) |

**A correction to the main README.** Re-running the ResNet-50 mixed models in a fresh environment (statsmodels 0.15) finds a better maximum of the M1 likelihood
(AIC 8,490 instead of 8,516) and therefore LR test p = 0.0005, not p = 0.84; the held-out MAEs are unchanged. The conclusion "generic image features add little" still holds,
but for the reason in section 4 (trial-specific slopes), not because the LR test was null.

## 6. Method details

- **Weights.** DINOv3 LVD-1689M (Meta AI, Aug 2025). The official `facebook/dinov3-*` repositories need a licence approval; when they cannot be loaded, the code uses timm's copy of the same weights (`timm/vit_*_patch16_dinov3.lvd1689m`), which needs no login. Embedding = CLS token after the final norm; 224 × 224 input, grey B-scan repeated on 3 channels, ImageNet normalisation.
- **Images.** Biomarker task: all 9,408 labelled B-scans. Progression: the 3 most central B-scans of each of 1,594 eye-visits (4,782 images), averaged per visit; only each eye's **baseline** visit enters the models.
- **No leakage.** Folds by patient; early stopping on a split of the training patients; every eye's fine-tuned features and predicted biomarkers come from the fold model that never saw that patient; PCA for the held-out evaluation fitted on training eyes only.
- **LoRA.** Rank-16 adapters on the attention q/v projections (0.3 M trainable of 21.9 M parameters), class-weighted masked BCE, AdamW, cosine schedule, bf16 autocast on MPS, light augmentation, 10 epochs max, early stopping (patience 3) on validation macro AUROC.
- **Mixed models.** statsmodels MixedLM, eye random intercept + slope (falls back to intercept-only if needed, same structure for M0 and M1), ML fits for LR tests, REML for estimates.

## 7. Reproduce

```bash
./scripts/setup_mac.sh --images     # conda env (native arm64, PyTorch with MPS)
./scripts/run_mac.sh full           # main pipeline once: labels, central B-scans, ResNet-50 baseline
./dinov3/run_all.sh                 # all runs below, ~3 h on an M4 (./dinov3/run_all.sh fast: ~25 min, no LoRA)
python dinov3/robustness.py         # section 4
python dinov3/make_figures.py --model dinov3_vits16   # figures + tables in dinov3/figures/
```

| Path | Content | In git |
| --- | --- | --- |
| `dinov3/figures/` | figures, `comparison.csv`, `biomarker_auroc.csv`, `robustness.csv`, `summary.json` | yes |
| `dinov3/results/<run>/` | per run: `report.html`, mixed models, strata, out-of-fold predictions, fold metrics | no (regenerate) |
| `dinov3/cache/`, `dinov3/features/` | frozen embeddings, per-visit features | no |
| `dinov3/run_all.sh`, `robustness.py`, `make_figures.py` | the exact commands and analysis code | yes |

DINOv3: Siméoni O. *et al.* DINOv3. arXiv:2508.10104 (2025); weights under the DINOv3 licence. OLIVES: Prabhushankar M. *et al.*, NeurIPS 2022 Datasets and Benchmarks, CC BY 4.0.
