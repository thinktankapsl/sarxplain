"""
utils.py — Shared utilities for SARxplain v4
=============================================
File I/O, validation, CSV/JSON/ZIP export helpers.
"""
from __future__ import annotations
import io, json, os, re, zipfile
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np


# ── CSV / TSV loading ─────────────────────────────────────────

def detect_separator(text: str) -> str:
    first = text.split("\n")[0]
    if "\t" in first: return "\t"
    if ";" in first: return ";"
    return ","

def load_dataframe(source) -> pd.DataFrame:
    if isinstance(source, (str, Path)) and os.path.exists(str(source)):
        with open(source, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    elif isinstance(source, str):
        content = source
    else:
        content = source.read().decode("utf-8", errors="replace")
    sep = detect_separator(content)
    df = pd.read_csv(io.StringIO(content), sep=sep)
    df.columns = [c.strip() for c in df.columns]
    return df

def guess_smiles_column(columns: list[str]) -> Optional[str]:
    for c in columns:
        if re.search(r"smiles", c, re.I): return c
    return columns[0] if columns else None

def guess_activity_column(columns: list[str]) -> Optional[str]:
    patterns = [r"ec50", r"ic50", r"pic50", r"pki", r"ki", r"kd",
                r"act", r"log", r"pot", r"prop", r"value", r"y"]
    for pat in patterns:
        for c in columns:
            if re.search(pat, c, re.I) and not re.search(r"smiles", c, re.I):
                return c
    for c in columns[1:]:
        if not re.search(r"smiles|name|id", c, re.I): return c
    return columns[1] if len(columns) > 1 else None


# ── Validation ────────────────────────────────────────────────

def validate_dataframe(df: pd.DataFrame, smiles_col: str, activity_col: str) -> dict:
    errors, warnings = [], []
    if smiles_col not in df.columns:
        errors.append(f"SMILES column '{smiles_col}' not found. Available: {list(df.columns)}")
    if activity_col not in df.columns:
        errors.append(f"Activity column '{activity_col}' not found. Available: {list(df.columns)}")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}
    empty = df[smiles_col].isna().sum()
    if empty > 0:
        warnings.append(f"{empty} rows with empty SMILES will be skipped.")
    df_act = pd.to_numeric(df[activity_col], errors="coerce")
    non_num = df_act.isna().sum() - df[activity_col].isna().sum()
    if non_num > 0:
        warnings.append(f"{non_num} non-numeric activity values will be skipped.")
    valid = (df[smiles_col].notna() & df_act.notna()).sum()
    if valid < 2:
        errors.append(f"Only {valid} valid rows found. Need at least 2.")
    return {"ok": len(errors) == 0, "errors": errors,
            "warnings": warnings, "n_valid": int(valid), "n_total": len(df)}


# ── Report export ─────────────────────────────────────────────

def _json_serial(obj):
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.ndarray,)): return obj.tolist()
    raise TypeError(f"Type {type(obj)} not serialisable")

def report_to_csv(report: dict, activity_col: str = "Activity") -> str:
    rows = []
    for p in report.get("pairs", []):
        chg = "; ".join(f"{c['symbol']}:{c['from']}->{c['to']}"
                        for c in p.get("changed_atoms", []))
        rows.append({
            "Mol_A": p["id_a"], "Mol_B": p["id_b"],
            "SMILES_A": p["smiles_a"], "SMILES_B": p["smiles_b"],
            f"{activity_col}_A": p["act_a"], f"{activity_col}_B": p["act_b"],
            f"Delta_{activity_col}": p["delta"],
            "Atom_diff": p["atom_diff"], "Tanimoto": p["tanimoto"],
            "Direction": p["direction"], "Is_cliff": p["is_cliff"],
            "Changed_atoms": chg,
        })
    return pd.DataFrame(rows).to_csv(index=False)

def report_to_json(report: dict, include_svg: bool = False) -> str:
    svg_keys = ("svg_a", "svg_b", "svg_a_zoom", "svg_b_zoom")
    if not include_svg:
        pairs = [{k: v for k, v in p.items() if k not in svg_keys}
                 for p in report.get("pairs", [])]
        out = {k: v for k, v in report.items() if k != "pairs"}
        out["pairs"] = pairs
    else:
        out = report
    return json.dumps(out, indent=2, default=_json_serial)

def save_report(report: dict, output_path: str,
                fmt: str = "json", activity_col: str = "Activity") -> str:
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".",
                exist_ok=True)
    if fmt == "csv":
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report_to_csv(report, activity_col))
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report_to_json(report))
    return output_path

def save_svgs(report: dict, out_dir: str, limit: int = 10) -> list[str]:
    """Save normal + zoom SVGs for the top N pairs."""
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    svg_keys = [("svg_a","a",""),("svg_b","b",""),
                ("svg_a_zoom","a","_zoom"),("svg_b_zoom","b","_zoom")]
    for i, p in enumerate(report.get("pairs", [])[:limit]):
        for key, side, suffix in svg_keys:
            svg = p.get(key, "")
            if svg:
                fname = os.path.join(
                    out_dir,
                    f"pair_{i+1:02d}_mol{side}{suffix}_{p[f'id_{side}']}.svg")
                with open(fname, "w", encoding="utf-8") as f:
                    f.write(svg)
                saved.append(fname)
    return saved

def bundle_zip(report: dict, out_path: str, activity_col: str = "Activity") -> str:
    """Create a zip with report.json, pairs.csv, summary.txt, SVG images."""
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".",
                exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("report.json", report_to_json(report, include_svg=False))
        zf.writestr("pairs.csv",   report_to_csv(report, activity_col))
        s = report.get("summary", {})
        core = report.get("core_atoms", [])
        summary_lines = [f"{k}: {v}" for k, v in s.items()]
        summary_lines.append(f"core_scaffold_atoms: {', '.join(core) or 'none'}")
        zf.writestr("summary.txt", "\n".join(summary_lines))
        svg_keys = [("svg_a","a",""),("svg_b","b",""),
                    ("svg_a_zoom","a","_zoom"),("svg_b_zoom","b","_zoom")]
        for i, p in enumerate(report.get("pairs", [])):
            for key, side, suffix in svg_keys:
                svg = p.get(key, "")
                if svg:
                    zf.writestr(
                        f"images/pair_{i+1:02d}_mol{side}{suffix}_{p[f'id_{side}']}.svg",
                        svg)
    return out_path


# ── Convenience helpers ───────────────────────────────────────

def activity_percentile(value: float, all_values: list[float]) -> float:
    arr = np.array(all_values)
    return float(np.mean(arr <= value) * 100)

def top_n_mols(report: dict, n: int = 5, highest: bool = True) -> list[dict]:
    seen = {}
    for p in report.get("pairs", []):
        for side in ("a", "b"):
            mid = p[f"id_{side}"]
            if mid not in seen:
                seen[mid] = {"id": mid, "smiles": p[f"smiles_{side}"],
                             "activity": p[f"act_{side}"],
                             "svg": p.get(f"svg_{side}", ""),
                             "svg_zoom": p.get(f"svg_{side}_zoom", "")}
    mols = sorted(seen.values(), key=lambda m: m["activity"], reverse=highest)
    return mols[:n]

def cliff_summary(report: dict) -> str:
    cliffs = report.get("xai_cliffs", [])
    core = set(report.get("core_atoms", []))
    if not cliffs:
        return "No activity cliffs detected — smooth SAR landscape."
    lines = [f"⚡ {len(cliffs)} activity cliff(s) detected:\n"]
    for p in cliffs[:5]:
        chg = ", ".join(
            f"{c['symbol']}:{c['from']}→{c['to']}"
            for c in p.get("changed_atoms", [])
            if c["symbol"] not in core)[:50] \
            or ", ".join(f"{c['symbol']}:{c['from']}→{c['to']}"
                         for c in p.get("changed_atoms", [])[:2])
        sign = "+" if p["delta"] > 0 else ""
        lines.append(
            f"  {p['id_a']} → {p['id_b']}: "
            f"Δact={sign}{p['delta']:.3f}  [{chg}]  "
            f"Δatoms={p['atom_diff']}  Tan={p['tanimoto']:.3f}")
    return "\n".join(lines)
