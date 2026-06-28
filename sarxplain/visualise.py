"""
visualise.py — Chart generation for SARxplain v4
=================================================
Static Matplotlib PNGs and interactive Plotly HTML charts.
All functions accept the report dict from engine.full_report().
"""
from __future__ import annotations
import os
from typing import Optional
from collections import defaultdict
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MPL_OK = True
except ImportError:
    MPL_OK = False

try:
    import plotly.graph_objects as go
    PLOTLY_OK = True
except ImportError:
    PLOTLY_OK = False

# ── colour palette ────────────────────────────────────────────
GRN  = "#276749"; RED  = "#822727"; AMB  = "#744210"
BLU  = "#2b6cb0"; PUR  = "#553c9a"; MUT  = "#a0aec0"
BG   = "#f7f8fa"; SURF = "#ffffff"; BORD = "#e2e8f0"
TXT  = "#2d3748"

_PLOTLY_LAYOUT = dict(
    paper_bgcolor=SURF, plot_bgcolor=BG,
    font=dict(family="monospace", color=TXT, size=11),
    xaxis=dict(gridcolor=BORD, zerolinecolor=BORD),
    yaxis=dict(gridcolor=BORD, zerolinecolor=BORD),
    margin=dict(l=55, r=20, t=40, b=40),
)

def _mpl_light():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": BG,
        "axes.edgecolor": BORD, "axes.labelcolor": TXT,
        "xtick.color": MUT, "ytick.color": MUT, "text.color": TXT,
        "grid.color": BORD, "grid.linewidth": 0.5,
        "font.family": "monospace", "axes.titlesize": 11,
        "axes.labelsize": 10, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "legend.fontsize": 9,
        "legend.facecolor": SURF, "legend.edgecolor": BORD,
    })


# ── 1. Activity distribution ──────────────────────────────────

def plot_activity_distribution(report: dict, activity_col: str = "Activity",
                                out_path: Optional[str] = None) -> Optional[str]:
    if not MPL_OK: return None
    seen = {}
    for p in report["pairs"]:
        seen[p["id_a"]] = p["act_a"]; seen[p["id_b"]] = p["act_b"]
    acts = list(seen.values())
    _mpl_light()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(acts, bins=min(len(acts), 15), color=BLU, alpha=0.7,
            edgecolor=BORD, linewidth=0.5)
    ax.axvline(np.mean(acts), color=AMB, linewidth=1.5, linestyle="--",
               label=f"mean={np.mean(acts):.2f}")
    ax.set_xlabel(activity_col); ax.set_ylabel("Count")
    ax.set_title(f"Activity Distribution  (n={len(acts)})")
    ax.legend(); ax.grid(True, alpha=0.4); fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig); return out_path

def plotly_activity_distribution(report: dict, activity_col: str = "Activity") -> str:
    if not PLOTLY_OK: return "<p>Plotly not installed.</p>"
    seen = {}
    for p in report["pairs"]: seen[p["id_a"]] = p["act_a"]; seen[p["id_b"]] = p["act_b"]
    acts = list(seen.values())
    fig = go.Figure(go.Histogram(x=acts, nbinsx=min(len(acts),15),
                                  marker_color=BLU, opacity=0.8,
                                  marker_line_color=BORD, marker_line_width=0.5))
    fig.add_vline(x=float(np.mean(acts)), line_color=AMB, line_dash="dash",
                  annotation_text=f"mean={np.mean(acts):.2f}", annotation_font_color=AMB)
    fig.update_layout(title=f"Activity Distribution — {activity_col}",
                      xaxis_title=activity_col, yaxis_title="Count", **_PLOTLY_LAYOUT)
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


# ── 2. Δ activity by atom diff ────────────────────────────────

def plot_delta_by_diff(report: dict, activity_col: str = "Activity",
                       out_path: Optional[str] = None) -> Optional[str]:
    if not MPL_OK: return None
    groups = defaultdict(list)
    for p in report["pairs"]: groups[p["atom_diff"]].append(p["delta"])
    _mpl_light()
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = sorted(groups.keys()); data = [groups[k] for k in labels]
    colors = [GRN, AMB, RED, PUR, BLU]
    bp = ax.boxplot(data, labels=[f"Δ{k} atom{'s' if k>1 else ''}" for k in labels],
                    patch_artist=True, medianprops=dict(color=TXT, linewidth=1.5))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col); patch.set_alpha(0.4)
    ax.axhline(0, color=MUT, linewidth=0.8, linestyle="--")
    ax.set_ylabel(f"Δ {activity_col}")
    ax.set_title("Δ Activity Distribution by Atom Difference")
    ax.grid(True, alpha=0.4); fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig); return out_path

def plotly_delta_by_diff(report: dict, activity_col: str = "Activity") -> str:
    if not PLOTLY_OK: return "<p>Plotly not installed.</p>"
    groups = defaultdict(list)
    for p in report["pairs"]: groups[p["atom_diff"]].append(p["delta"])
    palette = [GRN, AMB, RED, PUR, BLU]
    fig = go.Figure()
    for i, d in enumerate(sorted(groups.keys())):
        fig.add_trace(go.Box(y=groups[d], name=f"Δ{d} atom{'s' if d>1 else ''}",
                              marker_color=palette[i % len(palette)], boxmean=True))
    fig.add_hline(y=0, line_color=MUT, line_dash="dash")
    fig.update_layout(title=f"Δ {activity_col} by Atom Difference",
                      yaxis_title=f"Δ {activity_col}", showlegend=False,
                      **_PLOTLY_LAYOUT)
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


# ── 3. Atom XAI bar ──────────────────────────────────────────

def plot_atom_effects(report: dict, activity_col: str = "Activity",
                      out_path: Optional[str] = None) -> Optional[str]:
    if not MPL_OK: return None
    core = set(report.get("core_atoms", []))
    ae = {k: v for k, v in report.get("xai_atom_effects", {}).items()
          if k not in core}
    if not ae: return None
    syms = list(ae.keys())[:12]
    means = [ae[s]["mean_delta"] for s in syms]
    stds  = [ae[s]["std_delta"]  for s in syms]
    colors = [GRN if m > 0 else RED for m in means]
    _mpl_light()
    fig, ax = plt.subplots(figsize=(7, max(4, len(syms) * 0.45)))
    y = np.arange(len(syms))
    ax.barh(y, means, xerr=stds, color=colors, alpha=0.75,
            error_kw=dict(ecolor=MUT, capsize=3, linewidth=0.8))
    ax.set_yticks(y); ax.set_yticklabels(syms)
    ax.axvline(0, color=MUT, linewidth=0.8, linestyle="--")
    ax.set_xlabel(f"Mean Δ {activity_col}")
    ax.set_title("Per-Atom Activity Effect (XAI) — Non-Scaffold Only")
    for bar, mean, sym in zip(ax.patches, means, syms):
        cnt = ae[sym]["count"]
        ax.text(mean + (0.02 if mean >= 0 else -0.02),
                bar.get_y() + bar.get_height() / 2,
                f"n={cnt}", va="center",
                ha="left" if mean >= 0 else "right",
                fontsize=8, color=MUT)
    ax.grid(True, axis="x", alpha=0.4); fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig); return out_path

def plotly_atom_effects(report: dict, activity_col: str = "Activity") -> str:
    if not PLOTLY_OK: return "<p>Plotly not installed.</p>"
    core = set(report.get("core_atoms", []))
    ae = {k: v for k, v in report.get("xai_atom_effects", {}).items()
          if k not in core}
    if not ae: return "<p>No non-scaffold atom data.</p>"
    syms   = list(ae.keys())[:14]
    means  = [ae[s]["mean_delta"] for s in syms]
    stds   = [ae[s]["std_delta"]  for s in syms]
    counts = [ae[s]["count"]      for s in syms]
    colors = [GRN if m > 0 else RED for m in means]
    fig = go.Figure(go.Bar(
        x=means, y=syms, orientation="h",
        error_x=dict(type="data", array=stds, visible=True, color=MUT),
        marker_color=colors, opacity=0.8,
        text=[f"n={c}" for c in counts], textposition="outside",
        hovertemplate="<b>%{y}</b><br>Mean Δ=%{x:.3f}<br>n=%{text}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=MUT, line_dash="dash")
    fig.update_layout(
        title=f"Per-Atom Activity Effect (XAI) — Non-Scaffold Only",
        xaxis_title=f"Mean Δ {activity_col}",
        **_PLOTLY_LAYOUT, height=max(350, len(syms) * 38))
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


# ── 4. Activity cliff scatter ─────────────────────────────────

def plotly_cliff_scatter(report: dict, activity_col: str = "Activity") -> str:
    if not PLOTLY_OK: return "<p>Plotly not installed.</p>"
    pairs = report.get("pairs", [])
    x = [p["tanimoto"] for p in pairs]
    y = [abs(p["delta"]) for p in pairs]
    texts = [f"{p['id_a']}→{p['id_b']}<br>Δatoms={p['atom_diff']}<br>Δact={p['delta']:+.3f}"
             for p in pairs]
    colors = [RED if p["is_cliff"] else GRN if p["delta"] > 0.3 else AMB if p["delta"] < -0.3 else MUT
              for p in pairs]
    sizes = [10 + abs(p["delta"]) * 5 for p in pairs]
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(color=colors, size=sizes, opacity=0.75,
                    line=dict(color=BORD, width=0.5)),
        text=texts, hovertemplate="%{text}<extra></extra>",
    ))
    if y:
        fig.add_shape(type="rect", x0=0, y0=0.8, x1=0.5, y1=max(y)+0.2,
                      fillcolor="rgba(130,39,39,0.05)", line_color=RED, line_width=0.8)
        fig.add_annotation(x=0.25, y=max(y)+0.1, text="⚡ Cliff zone",
                           font=dict(color=RED, size=10), showarrow=False)
    fig.update_layout(title="Activity Cliff Map: Similarity vs |Δ Activity|",
                      xaxis_title="Tanimoto Similarity",
                      yaxis_title=f"|Δ {activity_col}|", **_PLOTLY_LAYOUT)
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


# ── 5. SAR heatmap ────────────────────────────────────────────

def plotly_sar_heatmap(report: dict, activity_col: str = "Activity",
                       max_mols: int = 20) -> str:
    if not PLOTLY_OK: return "<p>Plotly not installed.</p>"
    pairs = report.get("pairs", [])
    ids = []; seen_ids = set()
    for p in pairs:
        for side in ("a","b"):
            mid = p[f"id_{side}"]
            if mid not in seen_ids: ids.append(mid); seen_ids.add(mid)
    ids = ids[:max_mols]; n = len(ids); idx = {m: i for i, m in enumerate(ids)}
    mat = np.full((n, n), np.nan)
    for p in pairs:
        ia = idx.get(p["id_a"]); ib = idx.get(p["id_b"])
        if ia is not None and ib is not None:
            mat[ia, ib] = p["delta"]; mat[ib, ia] = -p["delta"]
    fig = go.Figure(go.Heatmap(
        z=mat, x=ids, y=ids,
        colorscale=[[0, RED], [0.5, BG], [1, GRN]], zmid=0,
        text=[[f"{v:+.2f}" if not np.isnan(v) else "" for v in row] for row in mat],
        texttemplate="%{text}",
        hovertemplate="A=%{y}<br>B=%{x}<br>Δ=%{z:.3f}<extra></extra>",
        colorbar=dict(title=f"Δ {activity_col}", tickfont=dict(color=TXT)),
    ))
    fig.update_layout(title=f"SAR Heatmap — Δ {activity_col} between all pairs",
                      **_PLOTLY_LAYOUT,
                      height=max(400, n*28), width=max(500, n*28+100))
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


# ── 6. Per-molecule XAI chart ─────────────────────────────────

def plotly_per_molecule_xai(report: dict, activity_col: str = "Activity") -> str:
    """Grouped bar: per-molecule non-scaffold atom effects."""
    if not PLOTLY_OK: return "<p>Plotly not installed.</p>"
    core = set(report.get("core_atoms", []))
    per_mol = report.get("xai_per_molecule", {})
    entries = [(n, d) for n, d in per_mol.items()
               if any(s not in core for s in d.get("effects", {}))]
    entries.sort(key=lambda x: x[1]["activity"], reverse=True)
    entries = entries[:12]
    if not entries:
        return "<p>No per-molecule non-scaffold effects.</p>"
    all_syms = sorted({s for _, d in entries
                       for s in d.get("effects", {}) if s not in core})
    palette = [GRN, RED, AMB, BLU, PUR, "#c05621", "#2c7a7b", "#6b46c1"]
    fig = go.Figure()
    for i, sym in enumerate(all_syms[:8]):
        x_vals = [n for n, _ in entries]
        y_vals = [d["effects"].get(sym, {}).get("mean_delta", 0) for _, d in entries]
        fig.add_trace(go.Bar(
            name=sym, x=x_vals, y=y_vals,
            marker_color=palette[i % len(palette)], opacity=0.8,
        ))
    fig.add_hline(y=0, line_color=MUT, line_dash="dash")
    fig.update_layout(title=f"Per-Molecule XAI — Non-Scaffold Atom Effects on {activity_col}",
                      barmode="group", xaxis_title="Molecule",
                      yaxis_title=f"Mean Δ {activity_col}",
                      **_PLOTLY_LAYOUT, height=420)
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


# ── 7. Full static grid ───────────────────────────────────────

def plot_full_grid(report: dict, activity_col: str = "Activity",
                   out_path: Optional[str] = None) -> Optional[str]:
    if not MPL_OK: return None
    _mpl_light()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"SARxplain — {activity_col}", color=TXT, fontsize=13, fontweight="bold")

    # Activity histogram
    ax = axes[0,0]
    seen = {}
    for p in report["pairs"]: seen[p["id_a"]]=p["act_a"]; seen[p["id_b"]]=p["act_b"]
    acts = list(seen.values())
    ax.hist(acts, bins=min(len(acts),12), color=BLU, alpha=0.7, edgecolor=BORD)
    ax.axvline(np.mean(acts), color=AMB, linestyle="--", linewidth=1.2,
               label=f"mean={np.mean(acts):.2f}")
    ax.set_title("Activity Distribution"); ax.legend(); ax.grid(True,alpha=0.4)
    ax.set_xlabel(activity_col); ax.set_ylabel("Count")

    # Delta by diff box
    ax = axes[0,1]
    grp = defaultdict(list)
    for p in report["pairs"]: grp[p["atom_diff"]].append(p["delta"])
    labels=sorted(grp.keys()); data=[grp[k] for k in labels]
    bp=ax.boxplot(data,labels=[f"Δ{k}" for k in labels],patch_artist=True,
                  medianprops=dict(color=TXT,linewidth=1.5))
    for patch,col in zip(bp["boxes"],[GRN,AMB,RED,PUR,BLU]):
        patch.set_facecolor(col); patch.set_alpha(0.4)
    ax.axhline(0,color=MUT,linewidth=0.8,linestyle="--")
    ax.set_title("Δ Activity by Atom Diff"); ax.grid(True,alpha=0.4)
    ax.set_xlabel("Atom difference"); ax.set_ylabel(f"Δ {activity_col}")

    # Atom XAI bar (non-core only)
    ax = axes[1,0]
    core=set(report.get("core_atoms",[]))
    ae={k:v for k,v in report.get("xai_atom_effects",{}).items() if k not in core}
    syms=list(ae.keys())[:10]; means=[ae[s]["mean_delta"] for s in syms]
    ax.barh(syms, means, color=[GRN if m>0 else RED for m in means], alpha=0.75)
    ax.axvline(0,color=MUT,linewidth=0.8,linestyle="--")
    ax.set_title("Non-Scaffold Atom XAI Effect"); ax.grid(True,alpha=0.4,axis="x")
    ax.set_xlabel(f"Mean Δ {activity_col}")

    # Cliff scatter
    ax = axes[1,1]
    tans=[p["tanimoto"] for p in report["pairs"]]
    deltas=[abs(p["delta"]) for p in report["pairs"]]
    cliffs=[p["is_cliff"] for p in report["pairs"]]
    ax.scatter(tans,deltas,c=[RED if c else BLU for c in cliffs],
               alpha=0.65,s=30,edgecolors=BORD,linewidths=0.3)
    ax.axhline(0.8,color=AMB,linestyle="--",linewidth=0.8,label="cliff threshold")
    ax.axvline(0.5,color=AMB,linestyle="--",linewidth=0.8)
    ax.set_title("Activity Cliff Map"); ax.legend()
    ax.set_xlabel("Tanimoto"); ax.set_ylabel(f"|Δ {activity_col}|"); ax.grid(True,alpha=0.4)

    fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig); return out_path


# ── 8. Full HTML dashboard ────────────────────────────────────

def build_html_dashboard(report: dict, activity_col: str = "Activity",
                         out_path: Optional[str] = None) -> str:
    s = report["summary"]
    core = report.get("core_atoms", [])

    c_act  = plotly_activity_distribution(report, activity_col)
    c_delta= plotly_delta_by_diff(report, activity_col)
    c_atom = plotly_atom_effects(report, activity_col)
    c_cliff= plotly_cliff_scatter(report, activity_col)
    c_heat = plotly_sar_heatmap(report, activity_col)
    c_mol  = plotly_per_molecule_xai(report, activity_col)

    rules_rows = ""
    for r in report.get("xai_sar_rules", [])[:10]:
        ch = r["atom_change"]
        chstr = f"{ch.get('symbol','?')}: {ch.get('from','?')}→{ch.get('to','?')}" if ch else "?"
        sign = "+" if r["delta"] > 0 else ""
        col = GRN if r["delta"] > 0 else RED
        rules_rows += f"""<tr>
          <td>{r['mol_a']} → {r['mol_b']}</td>
          <td style="color:{AMB}">{chstr}</td>
          <td style="color:{col};font-weight:700">{sign}{r['delta']:.3f}</td>
          <td style="color:{col}">{r['strength']}</td>
          <td style="color:{MUT}">{r['tanimoto']:.3f}</td>
        </tr>"""

    cliff_rows = ""
    core_set = set(core)
    for p in report.get("xai_cliffs", [])[:8]:
        chg = ", ".join(f"{c['symbol']}:{c['from']}→{c['to']}"
                        for c in p.get("changed_atoms",[])
                        if c["symbol"] not in core_set)[:50] \
              or ", ".join(f"{c['symbol']}:{c['from']}→{c['to']}"
                           for c in p.get("changed_atoms",[])[:2])
        sign = "+" if p["delta"] > 0 else ""
        col = GRN if p["delta"] > 0 else RED
        cliff_rows += f"""<tr>
          <td>⚡</td><td>{p['id_a']} → {p['id_b']}</td>
          <td style="color:{AMB};font-size:11px">{chg}</td>
          <td>{p['atom_diff']}</td>
          <td style="color:{col};font-weight:700">{sign}{p['delta']:.3f}</td>
          <td style="color:{MUT}">{p['tanimoto']:.3f}</td>
        </tr>"""
    if not cliff_rows:
        cliff_rows = f'<tr><td colspan="6" style="color:{MUT};text-align:center">No significant cliffs detected.</td></tr>'

    core_badges = "".join(
        f'<span style="font-size:10px;padding:2px 6px;border-radius:4px;background:#e2e8f0;color:#4a5568;margin:2px;font-family:monospace;display:inline-block">{s}</span>'
        for s in core) or f'<span style="color:{MUT}">None detected</span>'

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>SARxplain Report — {activity_col}</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:{BG};color:{TXT};font-family:'Segoe UI',monospace,sans-serif;padding:0}}
.page{{max-width:1200px;margin:0 auto;padding:24px}}
h1{{font-size:24px;font-weight:700;margin-bottom:4px}}
h1 span{{color:{BLU}}}
.sub{{font-size:13px;color:{MUT};margin-bottom:24px}}
.stat-grid{{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-bottom:28px}}
.stat{{background:{SURF};border:1px solid {BORD};border-radius:10px;padding:14px}}
.sv{{font-size:22px;font-weight:700;font-family:monospace}}
.sl{{font-size:11px;color:{MUT};margin-top:4px}}
.section{{margin-bottom:28px}}
.section-title{{font-size:11px;font-weight:600;letter-spacing:.8px;text-transform:uppercase;
  color:{MUT};margin-bottom:12px;border-bottom:1px solid {BORD};padding-bottom:8px}}
.chart-grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
.chart-card{{background:{SURF};border:1px solid {BORD};border-radius:12px;overflow:hidden}}
.chart-card.full{{grid-column:1/-1}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th{{text-align:left;padding:7px 10px;border-bottom:1px solid {BORD};
  font-size:10px;text-transform:uppercase;letter-spacing:.8px;color:{MUT};font-family:monospace}}
td{{padding:7px 10px;border-bottom:1px solid {BG};font-family:monospace}}
tr:hover td{{background:{BG}}}
.tcard{{background:{SURF};border:1px solid {BORD};border-radius:12px;overflow:hidden;margin-bottom:16px}}
.footer{{text-align:center;color:{MUT};font-size:11px;font-family:monospace;
  margin-top:32px;padding-top:16px;border-top:1px solid {BORD}}}
</style></head>
<body><div class="page">
<h1>SAR<span>xplain</span> Report</h1>
<div class="sub">Activity: {activity_col} &nbsp;·&nbsp; v4 — MMP/XAI Pipeline</div>

<div class="stat-grid">
  <div class="stat"><div class="sv">{s['n_molecules']}</div><div class="sl">Molecules</div></div>
  <div class="stat"><div class="sv">{s['n_pairs']}</div><div class="sl">MMP pairs</div></div>
  <div class="stat"><div class="sv">{s['activity_min']}–{s['activity_max']}</div><div class="sl">{activity_col} range</div></div>
  <div class="stat"><div class="sv" style="color:{GRN}">+{s['gains']}</div><div class="sl">Activity gains</div></div>
  <div class="stat"><div class="sv" style="color:{RED}">{s['losses']}</div><div class="sl">Activity losses</div></div>
  <div class="stat"><div class="sv" style="color:{AMB}">⚡{s['cliffs']}</div><div class="sl">Cliffs</div></div>
</div>

<div class="section">
  <div class="section-title">Core scaffold atoms (excluded from XAI)</div>
  <div style="background:{SURF};border:1px solid {BORD};border-radius:8px;padding:10px 14px">{core_badges}</div>
</div>

<div class="section">
  <div class="section-title">Activity overview</div>
  <div class="chart-grid">
    <div class="chart-card">{c_act}</div>
    <div class="chart-card">{c_delta}</div>
  </div>
</div>

<div class="section">
  <div class="section-title">XAI — Non-scaffold atom attribution</div>
  <div class="chart-grid">
    <div class="chart-card">{c_atom}</div>
    <div class="chart-card full">{c_mol}</div>
  </div>
</div>

<div class="section">
  <div class="section-title">SAR landscape</div>
  <div class="chart-grid">
    <div class="chart-card full">{c_cliff}</div>
    <div class="chart-card full">{c_heat}</div>
  </div>
</div>

<div class="section">
  <div class="section-title">Single-atom SAR rules (Δ1 pairs)</div>
  <div class="tcard"><table>
    <thead><tr><th>Pair</th><th>Atom change</th><th>Δ {activity_col}</th><th>Strength</th><th>Tanimoto</th></tr></thead>
    <tbody>{rules_rows or f'<tr><td colspan="5" style="color:{MUT};text-align:center">No single-atom pairs.</td></tr>'}</tbody>
  </table></div>
</div>

<div class="section">
  <div class="section-title">Activity cliffs (Δatoms≤2, |Δact|≥0.8)</div>
  <div class="tcard"><table>
    <thead><tr><th></th><th>Pair</th><th>Atom change</th><th>Δatoms</th><th>Δ {activity_col}</th><th>Tanimoto</th></tr></thead>
    <tbody>{cliff_rows}</tbody>
  </table></div>
</div>

<div class="footer">SARxplain v4 · MMP/XAI Pipeline · Generated automatically</div>
</div></body></html>"""

    if out_path:
        os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f: f.write(html)
    return html
