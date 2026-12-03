"""Step 8 – write a self-contained HTML + Markdown report from the step outputs."""
from __future__ import annotations

import base64
import datetime as dt
import html

from .. import interactive as ix
from ..utils import Ctx, log, read_json

FIGURES = ("qc_overview", "longitudinal", "stratification")


def _fig(ctx: Ctx, name: str) -> tuple[str, bool]:
    """Interactive Plotly fragment when available, else the static PNG. Returns (html, is_interactive)."""
    frag = ctx.figures / f"{name}.html"
    png = ctx.figures / f"{name}.png"
    if ix.HAVE_PLOTLY and frag.exists() and (not png.exists() or frag.stat().st_mtime >= png.stat().st_mtime - 60):
        return f'<div class="fig">{frag.read_text(encoding="utf-8")}</div>', True
    return _img(png), False


def _img(path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{path.stem}">'


def _f(x, nd=2):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "–"


def _p(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "–"
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def build(ctx: Ctx) -> tuple[str, str]:
    lab = read_json(ctx.results / "labels_report.json")
    qc = read_json(ctx.results / "qc_report.json")
    emb = read_json(ctx.results / "embeddings_report.json")
    lon = read_json(ctx.results / "longitudinal.json")
    st = read_json(ctx.results / "stratification.json")
    unit = lon.get("time_unit", lab.get("time_unit", "visits"))
    demo = ctx.mode == "demo"
    ps = lon.get("population_slope", {})
    mc = lon.get("model_comparison", {})
    ho = lon.get("held_out", {})
    kw = st.get("kruskal_wallis", {})
    chosen = next((r for r in st.get("selection", []) if r["k"] == st.get("chosen_k")), {})

    md = [f"# OLIVES retinal progression analysis{' (SYNTHETIC DEMO DATA)' if demo else ''}",
          f"_Generated {dt.datetime.now():%Y-%m-%d %H:%M} · mode: `{ctx.mode}`_", "",
          "## Key findings",
          f"- **Data:** {lab.get('n_eyes', '–')} eyes from {lab.get('n_patients', '–')} patients, "
          f"{lab.get('n_eye_visits', '–')} eye-visits; trials: {lab.get('trials', {})}.",
          f"- **Features:** {lon.get('feature_source', '–')}"
          + (f"; {emb.get('n_images')} images embedded with `{emb.get('backbone')}`." if emb else "."),
          f"- **Average change:** ΔBCVA {_f(ps.get('estimate'))} letters per {unit[:-1]} "
          f"(95% CI {_f(ps.get('ci_low'))} to {_f(ps.get('ci_high'))}).",
          f"- **Heterogeneity:** SD of eye-specific slopes {_f(lon.get('final_model', {}).get('random_slope_sd'))} "
          f"letters per {unit[:-1]}.",
          f"- **Do baseline features add information?** LR test p = {_p(mc.get('lr_p'))} "
          f"(AIC {_f(mc.get('M0_aic'), 1)} → {_f(mc.get('M1_aic'), 1)}).",
          f"- **Held-out patients (n={ho.get('n_test_patients', '–')}):** MAE of ΔBCVA – " + ", ".join(
              f"{k}: {_f(val)}" for k, val in ho.get("mae", {}).items()) + ".",
          f"- **Strata:** k = {st.get('chosen_k', '–')} (silhouette {_f(chosen.get('silhouette'))}, "
          f"bootstrap ARI {_f(chosen.get('ari_stability'))}); later slopes differ: Kruskal–Wallis p = {_p(kw.get('p'))}.",
          "", "## Quality control",
          f"- Missing BCVA: {_f(qc.get('missing_bcva_pct'), 1)}% · median visits per eye: "
          f"{qc.get('visits_per_eye', {}).get('median', '–')} · eyes with one visit: {qc.get('eyes_with_single_visit', '–')}",
          f"- Patients contributing both eyes: {qc.get('two_eyes_per_patient', '–')} (handled by patient-level splits)",
          f"- Trial predictable from baseline features: balanced accuracy {_f(qc.get('trial_probe_balanced_accuracy'))} "
          f"– {qc.get('trial_probe_note', 'n/a')}",
          "", "## Limitations",
          "- Small cohort (OLIVES ≈ 96 eyes), two trials and treated eyes: rates reflect treatment, not natural history.",
          "- Disease is DR/DME, not GA or Stargardt: the pipeline transfers, the estimates do not.",
          "- Random effects are per eye; with both eyes from some patients a patient-level effect would be ideal.",
          "- Embeddings from general or foundation models may encode device/site; see the trial probe above.",
          "", "## Figures", "![QC](figures/qc_overview.png)", "![Longitudinal](figures/longitudinal.png)",
          "![Strata](figures/stratification.png)",
          "", "_Data: OLIVES (Prabhushankar et al., NeurIPS 2022), CC BY 4.0, doi:10.5281/zenodo.7105232._"]
    md_text = "\n".join(md)

    body = "".join(f"<li>{html.escape(line[2:]).replace('**', '')}</li>" for line in md if line.startswith("- "))
    fe_rows = "".join(
        f"<tr><td>{html.escape(r['term'])}</td><td>{_f(r['estimate'])}</td><td>{_f(r['ci_low'])} to {_f(r['ci_high'])}</td>"
        f"<td>{_p(r['p'])}</td></tr>" for r in lon.get("final_model", {}).get("fixed_effects", []))
    figs = [_fig(ctx, n) for n in FIGURES]
    figs_html = "".join(h for h, _ in figs)
    interactive = any(i for _, i in figs)
    js = f"<script>{ix.plotly_js()}</script>" if interactive else ""
    hint = ('<p><small>Interactive: hover for eye/patient details, drag to zoom, double-click to reset, '
            'click legend entries to show or hide series, camera icon to save a PNG.</small></p>') if interactive else ""
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OLIVES progression report</title>{js}<style>
body{{font:16px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:0 auto;padding:24px;color:#17120f}}
h1{{font-size:30px;margin:0 0 4px}} h2{{margin-top:28px;border-bottom:2px solid #e8590c;padding-bottom:4px}}
.demo{{background:#fff4e6;border-left:5px solid #e8590c;padding:10px 14px;border-radius:8px}}
img{{max-width:100%;border:1px solid #eee;border-radius:8px;margin:10px 0}} table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{border-bottom:1px solid #eee;padding:6px 8px;text-align:left}} th{{background:#f8f5f2}} small{{color:#666}}
.fig{{border:1px solid #eee;border-radius:8px;margin:12px 0;padding:4px}}
</style></head><body><h1>OLIVES retinal progression analysis</h1><small>Generated {dt.datetime.now():%Y-%m-%d %H:%M} · mode {ctx.mode}</small>
{'<p class="demo"><b>Synthetic demo data.</b> Numbers illustrate the pipeline only. Run with --mode labels or --mode full for real results.</p>' if demo else ''}
<h2>Summary</h2><ul>{body}</ul>
<h2>Final mixed model (ΔBCVA, {html.escape(lon.get('final_model', {}).get('structure', ''))})</h2>
<table><tr><th>Term</th><th>Estimate</th><th>95% CI</th><th>p</th></tr>{fe_rows}</table>
<h2>Figures</h2>{hint}{figs_html}
<p><small>Data: OLIVES (Prabhushankar et al., NeurIPS 2022 Datasets &amp; Benchmarks), CC BY 4.0, doi:10.5281/zenodo.7105232.</small></p></body></html>"""
    return md_text, page


def run(ctx: Ctx) -> dict:
    md, page = build(ctx)
    (ctx.results / "REPORT.md").write_text(md, encoding="utf-8")
    (ctx.results / "report.html").write_text(page, encoding="utf-8")
    log.info("Report written: %s", ctx.results / "report.html")
    return {"report": str(ctx.results / "report.html")}
