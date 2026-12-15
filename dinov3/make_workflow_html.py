"""Build dinov3/workflow.html: one self-contained page (no internet, figures embedded) that walks through
the DINOv3 workflow step by step, from the raw OLIVES archive to the final results.

Tables are read from dinov3/figures/*.csv and summary.json, so the page always matches the last run of
make_figures.py / robustness.py.

    python dinov3/make_workflow_html.py
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "workflow.html"

GREY, BLUE, ORANGE, AQUA = "#8a8a8a", "#257de0", "#f47230", "#00b894"


# ---------------------------------------------------------------------------------------------- helpers
def img(name: str, alt: str) -> str:
    p = FIG / name
    if not p.exists():
        return f'<p class="missing">[{html.escape(name)} not found: run make_figures.py]</p>'
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>'


def model_label(run: str) -> str:
    if run.startswith("resnet50"):
        return "ResNet-50 (ImageNet)"
    for k, v in {"vits16": "ViT-S/16", "vitb16": "ViT-B/16", "vitl16": "ViT-L/16"}.items():
        if k in run:
            return f"DINOv3 {v}"
    return run


def pretty(run: str) -> str:
    if run == "clinical_labels":
        return "Expert labels: 16 biomarkers + CST"
    m = model_label(run)
    if run.endswith("_linear_probe_probs"):
        return f"{m} → 16 predicted biomarkers (linear probe)"
    if run.endswith("_lora_probs"):
        return f"{m} LoRA → 16 predicted biomarkers"
    if run.endswith("_lora"):
        return f"{m} LoRA fine-tuned embeddings"
    return f"{m} embeddings (frozen)"


def swatch(run: str) -> str:
    c = GREY if run.startswith("resnet50") or run == "clinical_labels" else (AQUA if "probs" in run else BLUE)
    return f'<span class="sw" style="background:{c}"></span>'


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "–"
    s = f"{p:.2g}" if p < 0.01 else f"{p:.2f}"
    return f'<b class="sig">{s}</b>' if p < 0.05 else s


def table(head: list[str], rows: list[list[str]], num_from: int = 1) -> str:
    th = "".join(f'<th class="{"num" if i >= num_from else ""}">{h}</th>' for i, h in enumerate(head))
    trs = "".join("<tr>" + "".join(f'<td class="{"num" if i >= num_from else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
                  for r in rows)
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def code(cmd: str) -> str:
    return f"<pre><code>{html.escape(cmd)}</code></pre>"


# ---------------------------------------------------------------------------------------------- data
summary = json.loads((FIG / "summary.json").read_text())
bm = summary["biomarker_auroc"]
comp = pd.read_csv(FIG / "comparison.csv")
rob = pd.read_csv(FIG / "robustness.csv")
auroc = pd.read_csv(FIG / "biomarker_auroc.csv", index_col=0)

resnet_m = bm["resnet50_linear_probe_probs"]["macro_common"]
frozen_s = bm["dinov3_vits16_linear_probe_probs"]["macro_common"]
lora_m = bm.get("dinov3_vits16_lora", {}).get("macro_common", float("nan"))
n_bm = bm["dinov3_vits16_linear_probe_probs"]["n_common"]

# biomarker probe table
probe_meta = {  # run -> (dim, params, time on M4: frozen embedding of 9,408 scans + probe, or LoRA training)
    "resnet50_linear_probe_probs": ("2,048", "25 M", "3 min"),
    "dinov3_vits16_linear_probe_probs": ("384", "21 M", "1.5 min"),
    "dinov3_vitb16_linear_probe_probs": ("768", "86 M", "4 min"),
    "dinov3_vitl16_linear_probe_probs": ("1,024", "300 M", "10 min"),
    "dinov3_vits16_lora": ("384", "21 M (0.3 M trained)", "110 min"),
}
probe_rows = []
for r, (dim, par, t) in probe_meta.items():
    if r not in bm:
        continue
    strat = "LoRA fine-tuned" if "lora" in r else "frozen + linear probe"
    best = r == "dinov3_vits16_lora"
    f = (lambda x: f"<b>{x}</b>") if best else (lambda x: x)
    col = ORANGE if "lora" in r else (GREY if r.startswith("resnet") else BLUE)  # same colours as the AUROC chart
    probe_rows.append([f'<span class="sw" style="background:{col}"></span>{model_label(r)}, {strat}', dim, par, f(f"{bm[r]['macro_common']:.3f}"),
                       f(f"{bm[r]['macro_ap_common']:.3f}"), t])

# per-biomarker table (sorted by LoRA)
cols = [c for c in auroc.columns if c != "prevalence"]
pick = {"ResNet-50": next((c for c in cols if c.startswith("ResNet")), None),
        "DINOv3 frozen": next((c for c in cols if "ViT-S" in c and "frozen" in c), None),
        "DINOv3 LoRA": next((c for c in cols if "LoRA" in c), None)}
sub = auroc[[c for c in pick.values() if c]].copy()
sub["prevalence"] = auroc["prevalence"]
sub = sub.dropna().sort_values(pick["DINOv3 LoRA"] or pick["DINOv3 frozen"], ascending=False)
bm_rows = [[html.escape(b), f"{100 * row['prevalence']:.1f}%"] + [f"{row[c]:.2f}" for c in pick.values() if c]
           for b, row in sub.iterrows()]

# downstream table
order = ["resnet50_frozen", "dinov3_vits16_frozen", "dinov3_vitb16_frozen", "dinov3_vitl16_frozen",
         "dinov3_vits16_lora", "resnet50_linear_probe_probs", "dinov3_vits16_linear_probe_probs",
         "dinov3_vitb16_linear_probe_probs", "dinov3_vitl16_linear_probe_probs", "dinov3_vits16_lora_probs"]
c = comp.set_index("run")
down_rows = [[swatch(r) + html.escape(pretty(r)), f"{c.loc[r, 'trial probe']:.2f}", fmt_p(c.loc[r, "LR p (M1 vs M0)"]),
              f"{c.loc[r, 'MAE M1']:.2f}", f"{int(c.loc[r, 'k'])}", f"{c.loc[r, 'bootstrap ARI']:.2f}"]
             for r in order if r in c.index]
mae_none, mae_m0 = comp["MAE no change"].iloc[0], comp["MAE M0"].iloc[0]

# robustness table
rob_order = ["clinical_labels", "resnet50"] + [r for r in order if r not in ("resnet50_frozen",)]
rb = rob.set_index("run")
rob_rows = [[swatch(r) + html.escape(pretty("resnet50_frozen") if r == "resnet50" else pretty(r)),
             fmt_p(rb.loc[r, "A_original_p"]), fmt_p(rb.loc[r, "B_trial_x_time_p"]),
             fmt_p(rb.loc[r, "C_trial_centred_p"]), fmt_p(rb.loc[r, "D_trex_only_p"]),
             f"{rb.loc[r, 'MAE_M1_trialxtime']:.2f}"]
            for r in rob_order if r in rb.index]
mae_m0_tt = rob["MAE_M0_trialxtime"].iloc[0]

# ---------------------------------------------------------------------------------------------- page
STEPS = [
    ("s0", "Environment", "setup"),
    ("s1", "Data (OLIVES)", "data"),
    ("s2", "Load DINOv3", "model"),
    ("s3", "Patch features", "model"),
    ("s4", "Frozen + linear probe", "model"),
    ("s5", "LoRA fine-tuning", "model"),
    ("s6", "Raw feature space", "model"),
    ("s7", "Progression models", "stats"),
    ("s8", "Robustness", "stats"),
    ("s9", "Final results", "result"),
]
flow = '<span class="arr">→</span>'.join(
    f'<a class="chip {k}" href="#{i}"><span class="n">{n}</span>{t}</a>' for n, (i, t, k) in enumerate(STEPS))

CSS = """
:root{--text:#191919;--text2:#666;--grid:#e6e6e6;--bg:#fafaf8;--card:#fff;--blue:#257de0;--orange:#f47230;--aqua:#00b894;--grey:#8a8a8a}
*{box-sizing:border-box}
body{margin:0;font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:var(--text);background:var(--bg)}
main{max-width:1080px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:30px;line-height:1.25;margin:0 0 8px}
h2{font-size:22px;margin:0 0 4px}
h3{font-size:16px;margin:22px 0 6px}
.sub{color:var(--text2);margin:0 0 24px}
.hero{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0 8px}
.tile{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:16px 18px}
.tile .v{font-size:32px;font-weight:700;line-height:1.1}
.tile .l{color:var(--text2);font-size:13px;margin-top:4px}
.tile .bar{height:4px;border-radius:2px;margin-bottom:10px}
.flow{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:28px 0 36px;padding:16px;background:var(--card);border:1px solid var(--grid);border-radius:10px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:6px 10px;border-radius:999px;font-size:13px;text-decoration:none;color:var(--text);border:1px solid var(--grid);background:#fff}
.chip:hover{border-color:var(--text2)}
.chip .n{display:inline-grid;place-items:center;width:20px;height:20px;border-radius:50%;font-size:11px;font-weight:700;color:#fff;background:var(--grey)}
.chip.data .n{background:#555}.chip.model .n{background:var(--blue)}.chip.stats .n{background:var(--aqua)}.chip.result .n{background:var(--orange)}
.arr{color:var(--text2)}
section.step{position:relative;background:var(--card);border:1px solid var(--grid);border-radius:12px;padding:24px 28px;margin:0 0 18px}
section.step::before{content:"";position:absolute;left:44px;top:-19px;height:18px;border-left:2px dashed #cfcfcf}
section.step:first-of-type::before{display:none}
.head{display:flex;align-items:baseline;gap:14px;margin-bottom:10px}
.num{font-variant-numeric:tabular-nums}
.badge{flex:none;display:inline-grid;place-items:center;width:34px;height:34px;border-radius:50%;color:#fff;font-weight:700;background:var(--grey)}
.data .badge{background:#555}.model .badge{background:var(--blue)}.stats .badge{background:var(--aqua)}.result .badge{background:var(--orange)}
.io{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:12px 0}
.io div{background:#f6f6f4;border-radius:8px;padding:10px 12px;font-size:13.5px}
.io.four{grid-template-columns:repeat(4,1fr)}
.io b{display:block;font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--text2);margin-bottom:2px}
pre{background:#1f1f1f;color:#f0f0f0;border-radius:8px;padding:12px 14px;overflow-x:auto;font-size:13px;line-height:1.5}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
p code,li code,td code{background:#f0f0ee;padding:1px 5px;border-radius:4px;font-size:13px}
figure{margin:16px 0}
figure img{width:100%;height:auto;border:1px solid var(--grid);border-radius:8px;background:#fff}
figcaption{color:var(--text2);font-size:13px;margin-top:6px}
.tw{overflow-x:auto;margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:7px 10px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--text2);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:8px;vertical-align:baseline}
.sig{color:var(--text)}
.note{border-left:3px solid var(--orange);background:#fff7f2;padding:10px 14px;border-radius:0 8px 8px 0;font-size:14px}
.ok{border-left-color:var(--aqua);background:#f0fbf8}
.two{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.two h3{margin-top:0}
ul{padding-left:20px}
footer{color:var(--text2);font-size:13px;margin-top:30px}
.missing{color:#b00}
a.ref{font-size:11px;vertical-align:super;text-decoration:none;color:var(--blue);margin-left:1px}
ol.refs{padding-left:22px;font-size:14px}
ol.refs li{margin-bottom:8px}
ol.refs li:target{background:#fff7d6}
a{color:var(--blue)}
section.refs::before{display:none}
@media (max-width:760px){.hero,.io,.io.four,.two{grid-template-columns:1fr}main{padding:24px 14px}section.step{padding:18px}}
"""

CMD_DOWN = code("python run_finetune.py frozen --model dinov3_vits16    # frozen embeddings → same downstream analysis\n"
                "python run_finetune.py compare")
CMD_ALL = code("./scripts/setup_mac.sh --images\n./scripts/run_mac.sh full\n"
               "./dinov3/run_all.sh            # steps 2–8 and all figures (./dinov3/run_all.sh fast: no LoRA, < 30 min)\n"
               "python dinov3/make_workflow_html.py   # this page")

body = f"""
<h1>DINOv3 on OLIVES retinal OCT: the full workflow, step by step</h1>
<p class="sub">From the raw OLIVES archive (PRIME + TREX-DME trials, 96 eyes, 87 patients) to biomarker detection and longitudinal
vision-change models. Everything was computed locally on one MacBook (Apple M4, 16 GB, PyTorch on the Apple GPU via MPS); no cloud.</p>

<div class="hero">
  <div class="tile"><div class="bar" style="background:{GREY}"></div><div class="v num">{resnet_m:.3f}</div>
    <div class="l">ResNet-50 (ImageNet), frozen + linear probe: macro AUROC, {n_bm} biomarkers, held-out patients</div></div>
  <div class="tile"><div class="bar" style="background:{BLUE}"></div><div class="v num">{frozen_s:.3f}</div>
    <div class="l">DINOv3 ViT-S/16, frozen + linear probe (no OCT training of the backbone)</div></div>
  <div class="tile"><div class="bar" style="background:{ORANGE}"></div><div class="v num">{lora_m:.3f}</div>
    <div class="l">DINOv3 ViT-S/16, LoRA fine-tuned (0.3 M trained parameters, 110 min on the M4)</div></div>
</div>

<div class="flow">{flow}</div>

<section class="step setup" id="s0">
  <div class="head"><span class="badge">0</span><h2>Environment</h2></div>
  <p>A conda environment with native arm64 Python so PyTorch can use the Apple GPU (MPS). The setup script forces
  <code>CONDA_SUBDIR=osx-arm64</code> on Apple Silicon: a global <code>subdir: osx-64</code> setting otherwise builds an Intel-only env without GPU.</p>
  {code("./scripts/setup_mac.sh --images        # env 'olives-retina': torch (MPS), timm, peft, statsmodels, scikit-learn")}
</section>

<section class="step data" id="s1">
  <div class="head"><span class="badge">1</span><h2>Data: the OLIVES dataset</h2></div>
  <p><b>OLIVES</b> (<i>Ophthalmic Labels for Investigating Visual Eye Semantics</i>)<a class="ref" href="#r1">[1]</a> is one of very few open, <b>longitudinal</b>
  retinal datasets: the same eyes were imaged with optical coherence tomography (OCT) and tested for visual acuity at many visits over about two years.
  It is published on Zenodo under CC BY 4.0<a class="ref" href="#r2">[2]</a>. The data come from two randomised clinical trials of <b>treated</b> diabetic eye disease:</p>
  <ul>
    <li><b>PRIME</b><a class="ref" href="#r3">[3]</a>: phase 2 trial of 40 eyes with non-proliferative or proliferative diabetic retinopathy (DR) without macular oedema. Eyes received monthly
    intravitreal aflibercept until the DR severity scale improved by ≥ 2 steps, then were randomised to as-needed re-treatment guided by DR severity or by an ultra-widefield leakage index.</li>
    <li><b>TREX-DME</b><a class="ref" href="#r4">[4]</a>: multicentre trial of ranibizumab 0.3 mg for centre-involving diabetic macular oedema (DME): monthly dosing vs treat-and-extend
    with or without angiography-guided macular laser (the <code>TREX</code> and <code>GILA</code> arms in the file paths). OLIVES contains 56 of its eyes.</li>
  </ul>
  {table(["", "PRIME", "TREX-DME", "All"], [
      ["Disease focus", "DR", "DME", ""],
      ["Patients", "40", "47", "<b>87</b>"],
      ["Eyes", "40", "56", "<b>96</b>"],
      ["Eye-visits", "660", "934", "<b>1,594</b>"],
      ["Labelled OCT B-scans", "32,337", "45,848", "<b>78,185</b>"],
      ["Visits per eye (median)", "19", "16", "17 (3–27)"],
      ["Baseline BCVA, ETDRS letters (mean)", "83.3", "67.9", "74.3"],
      ["Baseline central subfield thickness, µm (mean)", "270", "469", "386"],
      ["Final ΔBCVA from baseline (median)", "+1", "+10", "+5"]])}
  <h3>What is measured</h3>
  <ul>
    <li><b>OCT volumes:</b> at every visit, about 49 parallel cross-sectional images (<b>B-scans</b>) through the macula; the central ones pass through the fovea.</li>
    <li><b>BCVA</b> (best-corrected visual acuity, ETDRS letters 0–100) and <b>CST</b> (central subfield thickness, µm) at every visit: the clinical outcomes.</li>
    <li><b>16 expert biomarker labels</b> (yes/no per B-scan) at each eye's first and last visit: atrophy/thinning of retinal layers, EZ disruption, DRIL,
    intraretinal haemorrhages, hyper-reflective foci, partially/fully attached vitreous face, preretinal tissue/haemorrhage, vitreous debris, vitreomacular traction,
    diffuse retinal thickening/macular oedema, intraretinal fluid (IRF), subretinal fluid (SRF), RPE disruption, serous PED and subretinal hyper-reflective material (SHRM).</li>
    <li>Patient and eye identifiers (both eyes of a patient share an ID, so every split here is by patient), visit and trial arm, all encoded in the file path.</li>
  </ul>
  <h3>What this study uses</h3>
  <div class="io"><div><b>Input</b><code>data/raw</code>: 34 GB archive (161,081 images + label tables), shared with the main pipeline</div>
  <div><b>Biomarker task</b>9,408 B-scans (96 eyes × first and last visit × 49) with the 16 labels</div>
  <div><b>Progression task</b>4,782 central B-scans (3 per eye-visit, 1,594 visits), averaged per visit; outcome ΔBCVA from each eye's first visit</div></div>
  {code("./scripts/run_mac.sh full              # labels, clinical table, B-scan extraction, ResNet-50 baseline")}
  <p style="color:var(--text2);font-size:13px">Caveat for everything below: the two trials differ in disease, treatment, visit schedule and baseline vision, and
  images alone identify the trial with ~94% balanced accuracy. Every model therefore adjusts for trial (step 7) and step 8 tests whether that is enough.</p>
</section>

<section class="step model" id="s2">
  <div class="head"><span class="badge">2</span><h2>Load DINOv3 and encode every scan</h2></div>
  <p><b>DINOv3</b><a class="ref" href="#r5">[5]</a> is a self-supervised vision foundation model from Meta AI (2025), trained without labels on a curated set of about 1.7 billion images (LVD-1689M); it was never trained on OCT. The ResNet-50<a class="ref" href="#r7">[7]</a> baseline is the ImageNet-supervised CNN used by the main pipeline. The official <code>facebook/dinov3-*</code> repositories need licence approval, so the loader falls back to
  timm's copy of the same weights (<code>timm/vit_*_patch16_dinov3.lvd1689m</code>, no login). Each grey B-scan is resized to 224 × 224, repeated on 3 channels,
  ImageNet-normalised; the embedding is the CLS token after the final norm.</p>
  {table(["Backbone", "Parameters", "Embedding", "Inference on M4"], [
      ["DINOv3 ViT-S/16", "21 M", "384-d", "124 images/s"],
      ["DINOv3 ViT-B/16", "86 M", "768-d", "43 images/s"],
      ["DINOv3 ViT-L/16", "300 M", "1,024-d", "14 images/s"]])}
  <p>Code: <code>src/retprog/steps/s04_embeddings.py</code> (<code>DINOV3_SOURCE=auto|timm|hf</code>). Embeddings are cached in <code>dinov3/cache/</code>.</p>
</section>

<section class="step model" id="s3">
  <div class="head"><span class="badge">3</span><h2>Sanity check: frozen patch features follow retinal anatomy</h2></div>
  <p>Before any training: each B-scan is cut into 28 × 28 patches (448 px input), DINOv3 ViT-L/16 gives one vector per patch, and one PCA fitted on all six scans maps
  each patch to a colour. The same colours land on the same layers in every eye and both trials, and the cystoid oedema in the DME eye gets its own colour. No labels were used.</p>
  {img("patch_pca.png", "Frozen DINOv3 ViT-L/16 patch features, PCA to RGB, six OCT B-scans")}
</section>

<section class="step model" id="s4">
  <div class="head"><span class="badge">4</span><h2>Frozen backbone + linear probe: biomarker detection on held-out patients</h2></div>
  <p>One logistic regression per biomarker on top of the frozen embedding, trained on 4 folds of <b>patients</b> and scored on the 5th
  (both eyes of a patient always together, folds balanced by trial). Serous PED cannot be scored out-of-fold (all positive scans in one fold), which leaves {n_bm} biomarkers.</p>
  <div class="io"><div><b>Input</b>9,408 embeddings + 16 labels</div><div><b>Validation</b>5-fold CV by patient, out-of-fold predictions</div>
  <div><b>Output</b>per-biomarker AUROC/AP + 16 predicted probabilities per scan (used in step 7)</div></div>
  {code("python run_finetune.py finetune --model dinov3_vits16 --strategy linear_probe --feature-kind probs")}
  {table(["Model", "Dim", "Parameters", "Macro AUROC", "Macro AP", "Time on M4"], probe_rows)}
  <p>The smallest DINOv3 is the best frozen model: with ~9k labelled scans and a linear read-out, ViT-B/L's extra capacity does not pay off.
  Frozen DINOv3-S beats ResNet-50 on 13 of {n_bm} biomarkers.</p>
  {img("biomarker_auroc.png", "Out-of-fold AUROC per biomarker: ResNet-50 vs frozen DINOv3 ViT-S/16 vs LoRA fine-tuned")}
  {img("roc_curves.png", "ROC curves on held-out patients for the four most balanced biomarkers")}
</section>

<section class="step model" id="s5">
  <div class="head"><span class="badge">5</span><h2>LoRA fine-tuning of DINOv3 ViT-S/16</h2></div>
  <p>LoRA<a class="ref" href="#r6">[6]</a> freezes the pretrained weights and learns small low-rank updates. Rank-16 LoRA adapters on the attention q/v projections plus a 16-way head (0.30 M of 21.9 M parameters trainable). Class-weighted masked BCE, AdamW,
  cosine schedule, light augmentation, bf16 autocast on MPS, batch 32, up to 10 epochs with early stopping (patience 3) on a validation split of the
  <i>training</i> patients. Same 5 patient folds as step 4; each eye's predictions and fine-tuned features come from the fold model that never saw that patient.</p>
  {code("python run_finetune.py finetune --model dinov3_vits16 --strategy lora --epochs 10 --patience 3 --batch-size 32")}
  <div class="io"><div><b>Speed</b>~40 training images/s; ~130 s per epoch</div><div><b>Total</b>5 folds × 10 epochs = 110 min</div>
  <div><b>Result</b>macro AUROC {frozen_s:.3f} → <b>{lora_m:.3f}</b>; better than ResNet-50 on all {n_bm}</div></div>
  {img("training_curves.png", "LoRA training loss and early-stopping validation AUROC per fold")}
  <p>Validation AUROC was still rising slightly at epoch 10 in every fold, so early stopping never fired; a longer run would probably add a little more.</p>
  <h3>Per-biomarker AUROC (out-of-fold, sorted by LoRA)</h3>
  {table(["Biomarker", "Prevalence"] + [k for k, v in pick.items() if v], bm_rows)}
  <p style="color:var(--text2);font-size:13px">Biomarkers under 1% prevalence (VMT, RPE disruption, DRIL, SHRM) have ≤ 76 positive scans; their AUROCs are noisy.</p>
</section>

<section class="step model" id="s6">
  <div class="head"><span class="badge">6</span><h2>Raw feature space, no read-out</h2></div>
  <p>Without any training, a 15-nearest-neighbour classifier (patients held out) separates the most balanced label slightly better with DINOv3
  (AUROC 0.66 vs 0.60). Nearest-neighbour retrieval over all 9,408 scans is a tie with ResNet-50, so DINOv3's advantage appears once a read-out is learned.</p>
  {img("embedding_map.png", "t-SNE of 4,000 labelled B-scans in ResNet-50 and DINOv3 ViT-S feature space")}
</section>

<section class="step stats" id="s7">
  <div class="head"><span class="badge">7</span><h2>Downstream: longitudinal models of vision change</h2></div>
  <p>Every feature set (frozen embeddings, LoRA embeddings, or the 16 predicted biomarkers) goes through the unchanged project pipeline, using only each eye's <b>baseline</b> visit:</p>
  <ul>
    <li><b>Shortcut check:</b> can the trial be predicted from the features? (balanced accuracy; 0.5 = no trial signal)</li>
    <li><b>Mixed model</b> of ΔBCVA (letters from baseline) with eye random intercept + slope. M0: time + baseline BCVA + trial. M1: M0 + 5 baseline PCs + PC × time. Likelihood-ratio test M1 vs M0 (10 df).</li>
    <li><b>Held-out patients:</b> 25 eyes of 22 patients never seen in fitting; mean absolute error of predicted ΔBCVA.</li>
    <li><b>Stratification:</b> k-means on baseline features, k by silhouette, reproducibility by bootstrap ARI.</li>
  </ul>
  {CMD_DOWN}
  {table(["Baseline features", "Trial probe", "LR test p", "Held-out MAE", "k", "Bootstrap ARI"], down_rows)}
  <p>Reference held-out MAE: no change {mae_none:.2f}, clinical-only M0 {mae_m0:.2f} letters. All image features predict the trial with ~90% balanced accuracy,
  and LoRA embeddings even more so (0.97): better biomarker detection does not give better progression prediction.</p>
  {img("progression.png", "Downstream comparison: LR test, held-out MAE and trial shortcut per feature set")}
</section>

<section class="step stats" id="s8">
  <div class="head"><span class="badge">8</span><h2>Robustness: image signal or trial signal?</h2></div>
  <p>M0 adjusts for trial with an intercept only. Because the features encode the trial, "M1 beats M0" might just mean "TREX-DME eyes improve faster than PRIME eyes".
  <code>dinov3/robustness.py</code> repeats the LR test four ways for every feature set:</p>
  <div class="io four"><div><b>A</b>original test (trial intercept only)</div><div><b>B</b>+ trial × time (trial-specific slope) in M0 and M1</div>
  <div><b>C</b>B, with features centred within each trial</div><div><b>D</b>within TREX-DME only (56 eyes)</div></div>
  {code("python dinov3/robustness.py")}
  {table(["Baseline features", "A original", "B + trial×time", "C centred", "D TREX-DME", "MAE (M1)"], rob_rows)}
  <p>Bold: p &lt; 0.05. MAE (M1): held-out error in letters with trial × time in the model; M0 with trial × time: {mae_m0_tt:.2f}.</p>
  {img("robustness.png", "LR test under four model specifications, and held-out MAE with trial-specific slopes")}
  <div class="note">Every feature set passes A and fails B, C and D, <b>including the 16 expert labels</b>. Here the baseline image does not explain eye-to-eye
  differences in the rate of vision change beyond the trial difference.</div>
</section>

<section class="step result" id="s9">
  <div class="head"><span class="badge">9</span><h2>Final results</h2></div>
  <div class="two">
    <div><h3>Supported</h3><ul>
      <li>Frozen DINOv3 is a much better OCT feature extractor than ImageNet ResNet-50: macro AUROC {frozen_s:.3f} vs {resnet_m:.3f} on held-out patients.</li>
      <li>LoRA fine-tuning of 0.3 M parameters raises it to {lora_m:.3f}, better than ResNet-50 on all {n_bm} biomarkers.</li>
      <li>A 21 M-parameter ViT-S is enough; larger DINOv3 models do not help with a linear read-out on 9k scans.</li>
      <li>Patch features align with retinal layers and oedema without any OCT training.</li>
      <li>All of it runs on a laptop GPU: frozen runs in minutes, LoRA in under 2 h, the full workflow in about 2 h 20 min.</li></ul></div>
    <div><h3>Not supported</h3><ul>
      <li>That DINOv3, ResNet-50 or the expert labels predict the <i>rate</i> of vision change beyond the trial (tests B–D).</li>
      <li>That better biomarker detection (LoRA) improves progression prediction.</li>
      <li>That raw DINOv3 similarity search beats ResNet-50 (a tie).</li>
      <li>Clinical use: two trials, 96 treated DR/DME eyes, one device per trial. The right next test is a larger, single-protocol, untreated cohort.</li></ul></div>
  </div>
  <div class="note ok"><b>Correction to the earlier project README.</b> Re-fitting the ResNet-50 mixed models in a fresh environment finds a better M1 optimum
  (AIC 8,490 vs 8,516): LR test p = 0.0005, not 0.84. The held-out MAE is unchanged; the conclusion that image features add little still holds, for the reason in step 8.</div>
  <h3>Run time on the M4 (one full run)</h3>
  {table(["Step", "Time"], [["Frozen embeddings + downstream, ViT-S / B / L", "1 / 2 / 6 min"],
                            ["Linear probes on 9,408 scans (ResNet-50 + 3 DINOv3)", "~19 min"],
                            ["LoRA fine-tuning of ViT-S (5 folds × 10 epochs)", "1 h 50 min"],
                            ["Comparison, robustness, figures", "~4 min"],
                            ["<b>Total</b>", "<b>~2 h 20 min</b>"]])}
  <h3>Reproduce everything</h3>
  {CMD_ALL}
</section>

<section class="step refs" id="refs">
  <div class="head"><h2>References</h2></div>
  <ol class="refs">
    <li id="r1">Prabhushankar M, Kokilepersaud K, Logan Y, Trejo Corona S, AlRegib G, Wykoff C. <i>OLIVES Dataset: Ophthalmic Labels for Investigating Visual Eye Semantics.</i>
      NeurIPS 2022 Track on Datasets and Benchmarks. <a href="https://arxiv.org/abs/2209.11195">arXiv:2209.11195</a></li>
    <li id="r2">OLIVES data on Zenodo, CC BY 4.0. <a href="https://doi.org/10.5281/zenodo.7105232">doi:10.5281/zenodo.7105232</a></li>
    <li id="r3">Yu HJ, Ehlers JP, Sevgi DD, et al., Wykoff CC. <i>Real-Time Photographic- and Fluorescein Angiographic-Guided Management of Diabetic Retinopathy: Randomized PRIME Trial Outcomes.</i>
      Am J Ophthalmol 2021;226:126–136. <a href="https://doi.org/10.1016/j.ajo.2021.01.024">doi:10.1016/j.ajo.2021.01.024</a></li>
    <li id="r4">Payne JF, Wykoff CC, Clark WL, Bruce BB, Boyer DS, Brown DM; TREX-DME Study Group. <i>Randomized Trial of Treat and Extend Ranibizumab with and without Navigated Laser for Diabetic Macular Edema: TREX-DME 1 Year Outcomes.</i>
      Ophthalmology 2017;124(1):74–81. <a href="https://doi.org/10.1016/j.ophtha.2016.09.021">doi:10.1016/j.ophtha.2016.09.021</a></li>
    <li id="r5">Siméoni O, Vo HV, Seitzer M, Baldassarre F, Oquab M, Jose C, Khalidov V, Szafraniec M, Yi S, Ramamonjisoa M, Massa F, Haziza D, Wehrstedt L, Wang J, Darcet T,
      Moutakanni T, Sentana L, Roberts C, Vedaldi A, Tolan J, Brandt J, Couprie C, Mairal J, Jégou H, Labatut P, Bojanowski P. <i>DINOv3.</i> 2025.
      <a href="https://arxiv.org/abs/2508.10104">arXiv:2508.10104</a>. Weights under the DINOv3 licence.</li>
    <li id="r6">Hu EJ, Shen Y, Wallis P, Allen-Zhu Z, Li Y, Wang S, Wang L, Chen W. <i>LoRA: Low-Rank Adaptation of Large Language Models.</i> 2021.
      <a href="https://arxiv.org/abs/2106.09685">arXiv:2106.09685</a></li>
    <li id="r7">He K, Zhang X, Ren S, Sun J. <i>Deep Residual Learning for Image Recognition.</i> CVPR 2016.
      <a href="https://doi.org/10.1109/CVPR.2016.90">doi:10.1109/CVPR.2016.90</a></li>
  </ol>
  <p style="color:var(--text2);font-size:13px">Generated by <code>dinov3/make_workflow_html.py</code> from <code>dinov3/figures/</code>.
  If you use this analysis, cite OLIVES [1] and DINOv3 [5].</p>
</section>
"""

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DINOv3 on OLIVES: workflow and results</title><style>{CSS}</style></head>
<body><main>{body}</main></body></html>
"""
OUT.write_text(page, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
