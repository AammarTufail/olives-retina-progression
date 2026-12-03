"""Interactive (Plotly) versions of the pipeline figures.

Each step saves an HTML fragment next to its PNG (figures/<name>.html). The report embeds the
fragments and inlines plotly.js once, so report.html stays a single offline file. Plotly is
optional: without it, the steps write only the PNGs and the report uses those.
"""
from __future__ import annotations

from pathlib import Path

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    HAVE_PLOTLY = True
except ImportError:  # pragma: no cover - depends on the environment
    go = make_subplots = None
    HAVE_PLOTLY = False

PLOT_CONFIG = {"displaylogo": False, "responsive": True,
               "toImageButtonOptions": {"format": "png", "scale": 2}}


def style(fig, height: int = 430):
    """Shared look: white background, light grid, legend on top."""
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=55, r=20, t=70, b=50),
                      font=dict(family="-apple-system, Segoe UI, Roboto, sans-serif", size=13),
                      legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
                      hoverlabel=dict(font_size=12))
    return fig


def save(fig, path: Path) -> Path | None:
    """Write a Plotly figure as an embeddable HTML fragment (no plotly.js inside)."""
    if not HAVE_PLOTLY or fig is None:
        return None
    path.write_text(fig.to_html(full_html=False, include_plotlyjs=False, div_id=path.stem,
                                config=PLOT_CONFIG), encoding="utf-8")
    return path


def plotly_js() -> str:
    """The plotly.js bundle, inlined once in the report."""
    from plotly.offline import get_plotlyjs

    return get_plotlyjs()
