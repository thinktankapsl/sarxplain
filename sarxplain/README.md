# SARxplain v5 — Structure-Activity Relationship XAI Pipeline

A complete cheminformatics pipeline using **Matched Molecular Pair (MMP) Analysis**
and **Explainable AI (XAI)** to explain how structural changes drive activity differences.

---

## What's new in v5

| Feature | Details |
|---|---|
| **Sidebar zoom slider** | Drag the slider (40–260%) to resize ALL structures instantly. No click-to-modal needed. |
| **Zoom preset buttons** | One-click 60% / 100% / 140% / 180% / 220% in sidebar |
| **Semitransparent highlighting** | Changed atoms get an rgba() fill (18% opacity) + thick coloured border + outer glow. The atom symbol is always clearly readable on top. |
| **Light-mode UI** | Clean white/gray theme throughout |
| **Full SMILES shown** | Complete SMILES string under every structure |
| **MMP table with structures** | Both molecules rendered with highlighted atoms in the table |
| **Core scaffold exclusion** | Atoms present in every molecule auto-detected and excluded from XAI |
| **Per-molecule XAI** | Each molecule gets its own attribution card |

---

## Project Structure

```
sarxplain/
├── setup.sh / setup_windows.bat   # One-command env setup
├── requirements.txt
├── engine.py          # MMP engine, RDKit SVG, core scaffold, per-mol XAI
├── app.py             # Flask web server — full light UI + zoom slider
├── sarxplain.py       # CLI entry point
├── utils.py           # I/O, validation, CSV/JSON/ZIP export
├── visualise.py       # Matplotlib + Plotly charts + HTML dashboard
├── config.py          # Global settings
├── tests/
│   ├── test_engine.py
│   └── test_utils.py
├── notebooks/
│   └── demo_analysis.ipynb
└── data/
    └── demo_ionic_liquids.tsv
```

---

## Quick Start

### 1. Setup

```bash
# Linux / Mac
bash setup.sh
source venv/bin/activate

# Windows
setup_windows.bat
venv\Scripts\activate
```

### 2. Web UI

```bash
python app.py
# Open http://localhost:5000
# Upload CSV → pick columns → Run SAR analysis
# Drag the ZOOM SLIDER to resize all structures at once
```

### 3. CLI

```bash
python sarxplain.py \
  --input data/demo_ionic_liquids.tsv \
  --smiles SMILES --activity "log10(EC50)"

# With export
python sarxplain.py --input data.csv --smiles smi --activity pIC50 \
  --max-diff 3 --sort delta \
  --output outputs/report.json --save-images
```

### 4. Python API

```python
import pandas as pd
from engine import SAREngine, find_core_atoms
from visualise import build_html_dashboard
from utils import bundle_zip

df = pd.read_csv("data/demo_ionic_liquids.tsv", sep="\t")
engine = SAREngine(df=df, smiles_col="SMILES",
                   activity_col="log10(EC50)", max_atom_diff=3)
engine.build_pairs()
report = engine.full_report(sort_by="delta")

print("Core scaffold:", report["core_atoms"])
build_html_dashboard(report, "log10(EC50)", out_path="outputs/dashboard.html")
bundle_zip(report, "outputs/bundle.zip")
```

---

## Zoom Guide

| Control | Action |
|---|---|
| Drag slider | Resize all structures 40%–260% |
| − / + buttons | Decrease / increase by 25% |
| Preset buttons | Jump to 60% / 100% / 140% / 180% / 220% |

All molecule boxes in SAR pairs, MMP table, and All Molecules tab update simultaneously.

---

## Atom Highlight Design (v5)

Changed atoms now use **semitransparent shading** so the atom label is never obscured:

- **Fill**: `rgba(colour, 0.18)` — subtle colour wash behind the atom
- **Border**: 2px solid coloured ring around the atom circle
- **Outer glow**: faint larger circle for visibility on dense structures
- **Text**: dark, high-contrast colour on top — always readable

| Colour | Meaning |
|---|---|
| Green ring + fill | Changed atom → activity gain |
| Red ring + fill | Changed atom → activity loss |
| Amber ring + fill | Changed atom → mixed/neutral effect |
| Plain gray | Unchanged scaffold atom |

---

## XAI Methodology

1. **Core scaffold** — atoms in every molecule are invariant and excluded
2. **Overall effects** — mean Δ activity per non-scaffold atom type across all pairs
3. **Per-molecule** — for each molecule, which atom substitutions drive its activity
4. **Activity cliffs** — Δatoms ≤ 2 and |Δact| ≥ 0.8

---

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--input` | required | CSV/TSV file |
| `--smiles` | required | SMILES column |
| `--activity` | required | Activity column |
| `--max-diff` | 3 | Max atom difference (1–5) |
| `--sort` | delta | delta / diff / tanimoto |
| `--output` | None | Save JSON report |
| `--save-images` | False | Save SVG images |
| `--summary-only` | False | Summary only |
| `--no-color` | False | Disable ANSI |

---

## Run Tests

```bash
python -m pytest tests/ -v
```

## Requirements

- Python 3.9+
- RDKit (for proper atom highlighting)
- See `requirements.txt`
