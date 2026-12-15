# DINOv3 on OLIVES: does a 2025 self-supervised vision foundation model understand retinal OCT?

This folder is a self-contained DINOv3 study on top of the main OLIVES pipeline (see the [project README](../README.md)).
It reuses the same raw data (`data/raw`, the 34 GB Zenodo archive) and the same analysis code, and writes only under `dinov3/`.
**Every number below was computed locally on one MacBook (Apple M4, 16 GB, PyTorch on the Apple GPU via MPS); no cloud.**

> **Bottom line.**
> 1. **Yes for image understanding.** With *frozen* DINOv3 features and only a linear read-out, 15 expert-labelled OCT biomarkers are detected on **held-out patients** with macro AUROC **0.761** vs **0.662** for an ImageNet ResNet-50 (better on 13 of 15 biomarkers; intraretinal fluid 0.92 vs 0.84, subretinal fluid 0.93 vs 0.84, DRT/macular oedema 0.95 vs 0.92). **Fine-tuning** only 0.3 M LoRA parameters (1.4 % of the model, 110 min on the laptop GPU) raises this to **0.833**, better than ResNet-50 on all 15 biomarkers.
> 2. **Without any OCT training, its patch features already follow the retinal layers** (figure 1).
> 3. **Not (yet) for predicting progression.** No baseline feature set (DINOv3, ResNet-50 or even the expert labels themselves) explains how fast vision changes once the two trials are allowed their own average slope. That is a property of this cohort (96 treated eyes, two trials), not of DINOv3, and it is shown in figure 5.

---

## Workflow at a glance

**Standalone page:** [`workflow.html`](workflow.html) walks through every step below with its command, settings, tables and figures in one self-contained file (figures embedded; download it and open it in any browser, no internet needed).

```mermaid
flowchart TD
    RAW["data/raw: OLIVES Zenodo archive<br/>PRIME + TREX-DME, 96 eyes, 87 patients"]
    RAW --> PIPE["Main pipeline (./scripts/run_mac.sh full)<br/>labels, clinical table, B-scan extraction"]
    PIPE --> BIO["9,408 biomarker-labelled B-scans<br/>16 expert yes/no labels"]
    PIPE --> CEN["4,782 central B-scans<br/>3 per eye-visit, 1,594 visits"]

    W["DINOv3 LVD-1689M weights<br/>Hugging Face, or timm copy (no login)"] --> ENC

    BIO --> ENC["Encode each scan<br/>224 px, CLS token"]
    CEN --> ENC

    ENC --> FRZ["A. Frozen backbone<br/>ViT-S / ViT-B / ViT-L + ResNet-50 baseline"]
    ENC --> LORA["B. LoRA fine-tuning (ViT-S)<br/>0.3 M trainable params, bf16 on MPS"]

    FRZ --> CV["5-fold CV by patient<br/>linear probe per biomarker"]
    LORA --> CV2["5-fold CV by patient<br/>fold model never sees its test patients"]

    CV --> AUC["Biomarker detection, out-of-fold<br/>macro AUROC: ResNet 0.662, DINOv3 0.761, LoRA 0.833"]
    CV2 --> AUC

    CV --> FEAT["Per-visit features (out-of-fold)<br/>embeddings or 16 predicted biomarkers"]
    CV2 --> FEAT
    FRZ --> FEAT

    FEAT --> DOWN["Downstream (pipeline steps 5–8)<br/>trial shortcut probe, mixed model of ΔBCVA<br/>M0 clinical vs M1 + 5 PCs, held-out patients, strata"]
    DOWN --> ROB["robustness.py: LR test A/B/C/D<br/>+ trial × time, centring within trial, TREX-DME only"]

    AUC --> FIG["make_figures.py → dinov3/figures/<br/>PNG figures, CSV tables, summary.json"]
    DOWN --> FIG
    ROB --> FIG
    FIG --> README["This README"]
```

| Step | Command | Code | Output |
| --- | --- | --- | --- |
| 0. Environment | `./scripts/setup_mac.sh --images` | [`scripts/setup_mac.sh`](../scripts/setup_mac.sh) | conda env `olives-retina` (arm64, MPS) |
| 1. Data and B-scans | `./scripts/run_mac.sh full` | [`src/retprog/steps/`](../src/retprog/steps/) | `data/interim/images`, clinical tables |
| 2. Load DINOv3 + embed | (inside steps 3–4) | [`s04_embeddings.py`](../src/retprog/steps/s04_embeddings.py) | `dinov3/cache/` |
| 3. Frozen runs | `run_finetune.py frozen --model dinov3_vits16` | [`finetune.py`](../src/retprog/finetune.py) | `dinov3/features/`, `dinov3/results/<run>/` |
| 4. Linear probes | `run_finetune.py finetune --strategy linear_probe --feature-kind probs` | [`finetune.py`](../src/retprog/finetune.py) | out-of-fold AUROC + predicted biomarkers |
| 5. LoRA | `run_finetune.py finetune --strategy lora` | [`finetune.py`](../src/retprog/finetune.py) | fine-tuned embeddings, history, AUROC |
| 6. Compare | `run_finetune.py compare` | [`run_finetune.py`](../run_finetune.py) | `dinov3/results/comparison.csv` |
| 7. Robustness | `python dinov3/robustness.py` | [`robustness.py`](robustness.py) | `dinov3/results/robustness.csv` |
| 8. Figures | `python dinov3/make_figures.py --model dinov3_vits16` | [`make_figures.py`](make_figures.py) | `dinov3/figures/` |

Steps 3–8 are all run by [`run_all.sh`](run_all.sh), with the exact arguments used here (`./dinov3/run_all.sh fast` skips the LoRA step).

---

## The data: OLIVES

**OLIVES** (*Ophthalmic Labels for Investigating Visual Eye Semantics*) [[1]](#references) is one of very few open, **longitudinal** retinal datasets:
the same eyes were imaged with OCT and tested for visual acuity at many visits over about two years (Zenodo, CC BY 4.0 [[2]](#references)).
It comes from two randomised trials of **treated** diabetic eye disease:

- **PRIME** [[3]](#references): phase 2 trial, 40 eyes with non-proliferative or proliferative diabetic retinopathy (DR) without macular oedema; intravitreal aflibercept, re-treatment guided by DR severity or an ultra-widefield leakage index.
- **TREX-DME** [[4]](#references): multicentre trial of ranibizumab 0.3 mg for centre-involving diabetic macular oedema (DME), monthly vs treat-and-extend with or without angiography-guided laser; OLIVES contains 56 of its eyes.

|  | PRIME | TREX-DME | All |
| --- | ---: | ---: | ---: |
| Patients / eyes | 40 / 40 | 47 / 56 | **87 / 96** |
| Eye-visits | 660 | 934 | **1,594** |
| Labelled OCT B-scans | 32,337 | 45,848 | **78,185** |
| Baseline BCVA, ETDRS letters (mean) | 83.3 | 67.9 | 74.3 |
| Final ΔBCVA from baseline (median) | +1 | +10 | +5 |

At every visit there is an OCT volume of about 49 B-scans through the macula, plus **BCVA** (visual acuity, ETDRS letters) and **CST** (central subfield thickness).
At each eye's first and last visit, experts marked **16 biomarkers** yes/no on every B-scan (fluid, hyper-reflective foci, vitreous interface, EZ/RPE disruption, DRIL and others).
This study uses two subsets: **9,408 labelled B-scans** (96 eyes × 2 visits × 49) for biomarker detection, and **4,782 central B-scans** (3 per eye-visit) for the vision-change models.
The full data description is in the [project README](../README.md#1-the-dataset-olives).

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

- **Weights.** DINOv3 LVD-1689M (Meta AI, Aug 2025) [[5]](#references). The official `facebook/dinov3-*` repositories need a licence approval; when they cannot be loaded, the code uses timm's copy of the same weights (`timm/vit_*_patch16_dinov3.lvd1689m`), which needs no login. Embedding = CLS token after the final norm; 224 × 224 input, grey B-scan repeated on 3 channels, ImageNet normalisation.
- **Images.** Biomarker task: all 9,408 labelled B-scans. Progression: the 3 most central B-scans of each of 1,594 eye-visits (4,782 images), averaged per visit; only each eye's **baseline** visit enters the models.
- **No leakage.** Folds by patient; early stopping on a split of the training patients; every eye's fine-tuned features and predicted biomarkers come from the fold model that never saw that patient; PCA for the held-out evaluation fitted on training eyes only.
- **LoRA** [[6]](#references). Rank-16 adapters on the attention q/v projections (0.3 M trainable of 21.9 M parameters), class-weighted masked BCE, AdamW, cosine schedule, bf16 autocast on MPS, light augmentation, 10 epochs max, early stopping (patience 3) on validation macro AUROC.
- **Mixed models.** statsmodels MixedLM, eye random intercept + slope (falls back to intercept-only if needed, same structure for M0 and M1), ML fits for LR tests, REML for estimates.

## 7. Reproduce

```bash
./scripts/setup_mac.sh --images     # conda env (native arm64, PyTorch with MPS)
./scripts/run_mac.sh full           # main pipeline once: labels, central B-scans, ResNet-50 baseline
./dinov3/run_all.sh                 # everything: runs, robustness (section 4), figures; ~2 h 20 min on an M4
                                    # (./dinov3/run_all.sh fast: < 30 min, no LoRA)
```

| Path | Content | In git |
| --- | --- | --- |
| `dinov3/figures/` | figures, `comparison.csv`, `biomarker_auroc.csv`, `robustness.csv`, `summary.json` | yes |
| `dinov3/results/<run>/` | per run: `report.html`, mixed models, strata, out-of-fold predictions, fold metrics | yes (79 MB) |
| `dinov3/features/` | per-visit features (frozen, LoRA, predicted biomarkers) that feed the progression models | yes (15 MB) |
| `dinov3/logs/` | run logs: timings, per-epoch validation AUROC | yes |
| `dinov3/cache/` | per-scan embeddings (179 MB) | no (regenerate with `run_all.sh`) |
| `dinov3/run_all.sh`, `robustness.py`, `make_figures.py`, `make_workflow_html.py`, `scrub_paths.py` | the exact commands and analysis code | yes |

## References

1. Prabhushankar M, Kokilepersaud K, Logan Y, Trejo Corona S, AlRegib G, Wykoff C. *OLIVES Dataset: Ophthalmic Labels for Investigating Visual Eye Semantics.* NeurIPS 2022 Track on Datasets and Benchmarks. [arXiv:2209.11195](https://arxiv.org/abs/2209.11195)
2. OLIVES data, Zenodo, CC BY 4.0. [doi:10.5281/zenodo.7105232](https://doi.org/10.5281/zenodo.7105232)
3. Yu HJ, Ehlers JP, Sevgi DD, *et al.*, Wykoff CC. *Real-Time Photographic- and Fluorescein Angiographic-Guided Management of Diabetic Retinopathy: Randomized PRIME Trial Outcomes.* Am J Ophthalmol 2021;226:126–136. [doi:10.1016/j.ajo.2021.01.024](https://doi.org/10.1016/j.ajo.2021.01.024)
4. Payne JF, Wykoff CC, Clark WL, Bruce BB, Boyer DS, Brown DM; TREX-DME Study Group. *Randomized Trial of Treat and Extend Ranibizumab with and without Navigated Laser for Diabetic Macular Edema: TREX-DME 1 Year Outcomes.* Ophthalmology 2017;124(1):74–81. [doi:10.1016/j.ophtha.2016.09.021](https://doi.org/10.1016/j.ophtha.2016.09.021)
5. Siméoni O, Vo HV, Seitzer M, Baldassarre F, Oquab M, Jose C, Khalidov V, Szafraniec M, Yi S, Ramamonjisoa M, Massa F, Haziza D, Wehrstedt L, Wang J, Darcet T, Moutakanni T, Sentana L, Roberts C, Vedaldi A, Tolan J, Brandt J, Couprie C, Mairal J, Jégou H, Labatut P, Bojanowski P. *DINOv3.* 2025. [arXiv:2508.10104](https://arxiv.org/abs/2508.10104). Weights under the DINOv3 licence.
6. Hu EJ, Shen Y, Wallis P, Allen-Zhu Z, Li Y, Wang S, Wang L, Chen W. *LoRA: Low-Rank Adaptation of Large Language Models.* 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
7. He K, Zhang X, Ren S, Sun J. *Deep Residual Learning for Image Recognition.* CVPR 2016. [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90)

If you use this analysis, please cite OLIVES and DINOv3:

```bibtex
@inproceedings{prabhushankar2022olives,
  title     = {{OLIVES} Dataset: Ophthalmic Labels for Investigating Visual Eye Semantics},
  author    = {Prabhushankar, Mohit and Kokilepersaud, Kiran and Logan, Yash-yee and Trejo Corona, Stephanie and AlRegib, Ghassan and Wykoff, Charles},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track},
  year      = {2022},
  eprint    = {2209.11195},
  archivePrefix = {arXiv}
}

@misc{simeoni2025dinov3,
  title     = {{DINOv3}},
  author    = {Sim{\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Micha{\"e}l and Massa, Francisco and Haziza, Daniel and Wehrstedt, Luca and Wang, Jianyuan and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Sentana, Leonel and Roberts, Claire and Vedaldi, Andrea and Tolan, Jamie and Brandt, John and Couprie, Camille and Mairal, Julien and J{\'e}gou, Herv{\'e} and Labatut, Patrick and Bojanowski, Piotr},
  year      = {2025},
  eprint    = {2508.10104},
  archivePrefix = {arXiv}
}
```
