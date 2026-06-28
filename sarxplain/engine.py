"""
engine.py — Core SAR/XAI analysis engine for SARxplain v4
==========================================================
- MMP pair generation with atom-diff filtering
- RDKit molecule rendering: only differing atoms highlighted
- find_core_atoms(): scaffold detection (atoms in every mol)
- xai_per_molecule(): per-molecule atom attribution
- full_report() includes core_atoms + xai_per_molecule keys
"""
from __future__ import annotations
import re, itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    from rdkit.Chem.Draw import rdMolDraw2D
    RDKIT_OK = True
except ImportError:
    RDKIT_OK = False
    print("WARNING: RDKit not found. pip install rdkit")

# ── atom helpers ─────────────────────────────────────────────
_TWO = {"Cl","Br","Si","Se","Na","Li","Mg","Al","Ca","Fe","Zn"}

def atom_freq_smiles(smi: str) -> dict:
    freq = {}
    i = 0
    while i < len(smi):
        c = smi[i]
        if c == '[':
            j = i+1; buf = ''
            while j < len(smi) and smi[j] != ']': buf += smi[j]; j += 1
            raw = re.sub(r'[@+\-Hh0-9:]','',buf)
            m = re.match(r'[A-Z][a-z]?', raw.capitalize() if raw else 'X')
            if m: freq[m.group()] = freq.get(m.group(),0)+1
            i = j+1; continue
        matched = False
        for t in _TWO:
            if smi.startswith(t, i):
                freq[t] = freq.get(t,0)+1; i += len(t); matched = True; break
        if matched: continue
        if c.isupper():
            sym = c
            if i+1 < len(smi) and smi[i+1].islower() and smi[i+1] not in 'cnos':
                sym += smi[i+1]
            freq[sym] = freq.get(sym,0)+1; i += len(sym); continue
        if c.islower():
            sym = c.upper(); freq[sym] = freq.get(sym,0)+1
        i += 1
    return freq

def atom_diff_count(s1, s2):
    f1, f2 = atom_freq_smiles(s1), atom_freq_smiles(s2)
    all_k = set(f1) | set(f2)
    return int(np.ceil(sum(abs(f1.get(k,0)-f2.get(k,0)) for k in all_k)/2))

def diff_atoms_list(s1, s2):
    f1, f2 = atom_freq_smiles(s1), atom_freq_smiles(s2)
    all_k = set(f1) | set(f2)
    return [{"symbol":k,"from":f1.get(k,0),"to":f2.get(k,0),"delta":f2.get(k,0)-f1.get(k,0)}
            for k in sorted(all_k) if f2.get(k,0)!=f1.get(k,0)]

def find_core_atoms(smiles_list: list[str]) -> list[str]:
    """Atoms present in every molecule — the invariant scaffold."""
    if not smiles_list: return []
    freqs = [atom_freq_smiles(s) for s in smiles_list]
    all_syms = set(k for f in freqs for k in f)
    return sorted(sym for sym in all_syms if all(f.get(sym,0)>0 for f in freqs))

# ── RDKit helpers ─────────────────────────────────────────────
def rdkit_freq(mol) -> dict:
    f = defaultdict(int)
    for a in mol.GetAtoms(): f[a.GetSymbol()] += 1
    return dict(f)

def rdkit_atom_diff(m1, m2) -> int:
    if m1 is None or m2 is None: return 999
    f1, f2 = rdkit_freq(m1), rdkit_freq(m2)
    return int(np.ceil(sum(abs(f1.get(k,0)-f2.get(k,0)) for k in set(f1)|set(f2))/2))

def rdkit_diff_atoms(m1, m2) -> list[dict]:
    if m1 is None or m2 is None: return []
    f1, f2 = rdkit_freq(m1), rdkit_freq(m2)
    return [{"symbol":k,"from":f1.get(k,0),"to":f2.get(k,0),"delta":f2.get(k,0)-f1.get(k,0)}
            for k in sorted(set(f1)|set(f2)) if f2.get(k,0)!=f1.get(k,0)]

# ── SVG rendering ─────────────────────────────────────────────
# RDKit highlight colours (R,G,B) in 0-1 range.
# We use relatively muted values; RDKit applies its own alpha blending.
# The SVG fallback renderer uses explicit rgba() fills (see mol_to_svg_fallback).
_COLORS = {
    "gain":    (0.11, 0.60, 0.30),   # green  — semitransparent in RDKit
    "loss":    (0.82, 0.22, 0.22),   # red
    "neutral": (0.71, 0.47, 0.08),   # amber
}

# Fallback SVG highlight spec (used when RDKit SVG not available in browser)
_SVG_HI = {
    "gain":    {"fill":"rgba(27,152,77,0.18)",  "stroke":"#1B984D","text":"#155C30","glow":"rgba(27,152,77,0.22)"},
    "loss":    {"fill":"rgba(210,55,55,0.18)",  "stroke":"#D23737","text":"#7B1F1F","glow":"rgba(210,55,55,0.22)"},
    "neutral": {"fill":"rgba(180,120,20,0.18)", "stroke":"#B47814","text":"#6B4A09","glow":"rgba(180,120,20,0.22)"},
}

def mol_to_svg(mol, hi_atoms: list[int], direction: str,
               w: int = 300, h: int = 200) -> str:
    """Render molecule SVG, highlighting only the differing atoms."""
    if mol is None:
        return f'<svg width="{w}" height="{h}"><text x="{w//2}" y="{h//2}" text-anchor="middle" fill="#a0aec0" font-size="10">Invalid</text></svg>'
    drawer = rdMolDraw2D.MolDraw2DSVG(w, h)
    opts = drawer.drawOptions()
    opts.addStereoAnnotation = False
    opts.addAtomIndices = False
    opts.bondLineWidth = 1.5
    opts.padding = 0.15
    opts.highlightBondWidthMultiplier = 8
    opts.fillHighlights = True
    color = _COLORS.get(direction, _COLORS["neutral"])
    atom_cols = {ai: color for ai in hi_atoms}
    hi_bonds = []
    bond_cols = {}
    if hi_atoms:
        hi_set = set(hi_atoms)
        for bond in mol.GetBonds():
            if bond.GetBeginAtomIdx() in hi_set and bond.GetEndAtomIdx() in hi_set:
                hi_bonds.append(bond.GetIdx())
                bond_cols[bond.GetIdx()] = color
    try:
        drawer.DrawMolecule(mol,
                            highlightAtoms=hi_atoms,
                            highlightAtomColors=atom_cols,
                            highlightBonds=hi_bonds,
                            highlightBondColors=bond_cols)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        svg = re.sub(r'<\?xml[^>]+\?>','',svg).strip()
        return svg
    except:
        return f'<svg width="{w}" height="{h}"><text x="10" y="20" font-size="10" fill="#822727">Draw error</text></svg>'

def mol_to_svg_zoom(mol, hi_atoms: list[int], direction: str) -> str:
    """Larger SVG for the zoom modal."""
    return mol_to_svg(mol, hi_atoms, direction, w=480, h=340)

def find_hi_atom_indices(mol, changed_symbols: set) -> list[int]:
    """Indices of atoms whose element is in the changed set."""
    if mol is None: return []
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() in changed_symbols]

# ── Data classes ──────────────────────────────────────────────
@dataclass
class Molecule:
    idx: int
    smiles: str
    activity: float
    name: str
    mol: object = field(default=None, repr=False)
    fp:  object = field(default=None, repr=False)

    def __post_init__(self):
        if RDKIT_OK and self.mol is None:
            self.mol = Chem.MolFromSmiles(self.smiles)
            if self.mol:
                self.fp = AllChem.GetMorganFingerprintAsBitVect(self.mol, 2, 2048)

@dataclass
class MMPair:
    mol_a: Molecule
    mol_b: Molecule
    atom_diff: int
    delta: float
    tanimoto: float
    changed_atoms: list[dict]
    svg_a: str = ""
    svg_b: str = ""
    svg_a_zoom: str = ""
    svg_b_zoom: str = ""
    hi_a: list[int] = field(default_factory=list)
    hi_b: list[int] = field(default_factory=list)

    @property
    def direction(self): return "gain" if self.delta>0.3 else "loss" if self.delta<-0.3 else "neutral"
    @property
    def is_cliff(self): return self.atom_diff<=2 and abs(self.delta)>=0.8
    @property
    def diff_class(self): d=self.atom_diff; return "d1" if d==1 else "d2" if d==2 else "d3" if d==3 else "dn"

    def to_dict(self):
        return {
            "id_a": self.mol_a.name, "id_b": self.mol_b.name,
            "smiles_a": self.mol_a.smiles, "smiles_b": self.mol_b.smiles,
            "act_a": round(self.mol_a.activity,3), "act_b": round(self.mol_b.activity,3),
            "delta": round(self.delta,3), "atom_diff": self.atom_diff,
            "tanimoto": round(self.tanimoto,3),
            "changed_atoms": self.changed_atoms,
            "direction": self.direction, "is_cliff": self.is_cliff,
            "diff_class": self.diff_class,
            "svg_a": self.svg_a, "svg_b": self.svg_b,
            "svg_a_zoom": self.svg_a_zoom, "svg_b_zoom": self.svg_b_zoom,
            "hi_a": self.hi_a, "hi_b": self.hi_b,
        }

# ── Engine ────────────────────────────────────────────────────
class SAREngine:
    def __init__(self, df: pd.DataFrame, smiles_col: str, activity_col: str,
                 name_col: Optional[str]=None, max_atom_diff: int=3):
        self.smiles_col = smiles_col
        self.activity_col = activity_col
        self.max_atom_diff = max_atom_diff
        self.molecules: list[Molecule] = []
        for i, row in df.iterrows():
            smi = str(row[smiles_col]).strip()
            try: act = float(row[activity_col])
            except: continue
            name = str(row[name_col]) if name_col and name_col in row else f"Mol-{i+1}"
            self.molecules.append(Molecule(idx=i, smiles=smi, activity=act, name=name))
        self.pairs: list[MMPair] = []

    def build_pairs(self, show_progress=True):
        mols = self.molecules
        combos = list(itertools.combinations(range(len(mols)),2))
        it = tqdm(combos, desc="Building pairs") if show_progress else combos
        self.pairs = []
        for i,j in it:
            a, b = mols[i], mols[j]
            if RDKIT_OK and a.mol and b.mol:
                da = rdkit_atom_diff(a.mol, b.mol)
                changed = rdkit_diff_atoms(a.mol, b.mol)
            else:
                da = atom_diff_count(a.smiles, b.smiles)
                changed = diff_atoms_list(a.smiles, b.smiles)
            if da<1 or da>self.max_atom_diff: continue
            tan = float(DataStructs.TanimotoSimilarity(a.fp,b.fp)) if RDKIT_OK and a.fp and b.fp else 0.0
            delta = round(b.activity - a.activity, 4)
            direction = "gain" if delta>0.3 else "loss" if delta<-0.3 else "neutral"
            svg_a = svg_b = svg_az = svg_bz = ""; hi_a = hi_b = []
            if RDKIT_OK and a.mol and b.mol:
                changed_syms = {c["symbol"] for c in changed}
                dir_a = "loss" if delta>0 else "gain"
                dir_b = direction
                hi_a = find_hi_atom_indices(a.mol, changed_syms)
                hi_b = find_hi_atom_indices(b.mol, changed_syms)
                svg_a  = mol_to_svg(a.mol, hi_a, dir_a, 280, 190)
                svg_b  = mol_to_svg(b.mol, hi_b, dir_b, 280, 190)
                svg_az = mol_to_svg_zoom(a.mol, hi_a, dir_a)
                svg_bz = mol_to_svg_zoom(b.mol, hi_b, dir_b)
            self.pairs.append(MMPair(
                mol_a=a, mol_b=b, atom_diff=da, delta=delta,
                tanimoto=tan, changed_atoms=changed,
                svg_a=svg_a, svg_b=svg_b,
                svg_a_zoom=svg_az, svg_b_zoom=svg_bz,
                hi_a=hi_a, hi_b=hi_b
            ))
        return self.pairs

    def sort_pairs(self, by="delta"):
        if by=="delta": self.pairs.sort(key=lambda p: abs(p.delta), reverse=True)
        elif by=="diff": self.pairs.sort(key=lambda p: (p.atom_diff,-abs(p.delta)))
        elif by=="tanimoto": self.pairs.sort(key=lambda p: p.tanimoto, reverse=True)
        return self.pairs

    def summary_stats(self):
        acts = [m.activity for m in self.molecules]
        return {
            "n_molecules": len(self.molecules), "n_pairs": len(self.pairs),
            "activity_min": round(min(acts),3), "activity_max": round(max(acts),3),
            "activity_mean": round(float(np.mean(acts)),3),
            "activity_std": round(float(np.std(acts)),3),
            "gains": len([p for p in self.pairs if p.delta>0.3]),
            "losses": len([p for p in self.pairs if p.delta<-0.3]),
            "cliffs": len([p for p in self.pairs if p.is_cliff]),
            "by_atom_diff": {str(d): len([p for p in self.pairs if p.atom_diff==d])
                             for d in range(1, self.max_atom_diff+1)},
        }

    def xai_atom_effects(self) -> dict:
        effects: dict[str,list] = defaultdict(list)
        for p in self.pairs:
            for ch in p.changed_atoms:
                effects[ch["symbol"]].append(p.delta)
        result = {}
        for sym, deltas in effects.items():
            arr = np.array(deltas)
            result[sym] = {
                "symbol": sym, "mean_delta": round(float(arr.mean()),4),
                "std_delta": round(float(arr.std()),4), "count": len(deltas),
                "gains": int((arr>0.3).sum()), "losses": int((arr<-0.3).sum()),
                "neutrals": int((np.abs(arr)<=0.3).sum()),
            }
        return dict(sorted(result.items(), key=lambda x: abs(x[1]["mean_delta"]), reverse=True))

    def xai_per_molecule(self, core_atoms: list[str]) -> dict:
        """Per-molecule atom attribution, excluding core scaffold atoms."""
        core_set = set(core_atoms)
        mol_map: dict[str,dict] = {}
        for p in self.pairs:
            for (mol, act, partner_delta) in [
                (p.mol_a, p.mol_a.activity, p.delta),
                (p.mol_b, p.mol_b.activity, -p.delta),
            ]:
                if mol.name not in mol_map:
                    mol_map[mol.name] = {"activity": mol.activity, "effects": defaultdict(list)}
                for ch in p.changed_atoms:
                    if ch["symbol"] in core_set: continue
                    mol_map[mol.name]["effects"][ch["symbol"]].append(partner_delta)
        result = {}
        for name, data in mol_map.items():
            effs = {}
            for sym, deltas in data["effects"].items():
                arr = np.array(deltas)
                effs[sym] = {
                    "symbol": sym, "mean_delta": round(float(arr.mean()),4),
                    "count": len(deltas),
                    "gains": int((arr>0.3).sum()), "losses": int((arr<-0.3).sum()),
                }
            result[name] = {"activity": data["activity"], "effects": effs}
        return result

    def xai_two_atom_combos(self, core_atoms: list[str]) -> dict:
        core_set = set(core_atoms)
        combos: dict[str,list] = defaultdict(list)
        for p in self.pairs:
            non_core = [c for c in p.changed_atoms if c["symbol"] not in core_set]
            if p.atom_diff==2 and len(non_core)>=2:
                key = "+".join(sorted(c["symbol"] for c in non_core[:2]))
                combos[key].append(p.delta)
        result = {}
        for key, deltas in combos.items():
            arr = np.array(deltas)
            result[key] = {"combo": key, "mean_delta": round(float(arr.mean()),4), "count": len(deltas)}
        return dict(sorted(result.items(), key=lambda x: abs(x[1]["mean_delta"]), reverse=True))

    def xai_sar_rules(self, core_atoms: list[str]) -> list[dict]:
        core_set = set(core_atoms)
        singles = [p for p in self.pairs if p.atom_diff==1]
        singles.sort(key=lambda p: abs(p.delta), reverse=True)
        rules = []
        for p in singles:
            ch = next((c for c in p.changed_atoms if c["symbol"] not in core_set),
                      p.changed_atoms[0] if p.changed_atoms else {})
            strength = "strong" if abs(p.delta)>1.0 else "moderate" if abs(p.delta)>0.4 else "marginal"
            rules.append({"mol_a": p.mol_a.name, "mol_b": p.mol_b.name, "atom_change": ch,
                           "delta": round(p.delta,3), "direction": p.direction,
                           "strength": strength, "tanimoto": round(p.tanimoto,3)})
        return rules

    def xai_cliffs(self) -> list[dict]:
        return [p.to_dict() for p in self.pairs if p.is_cliff]

    def full_report(self, sort_by="delta") -> dict:
        self.sort_pairs(sort_by)
        core = find_core_atoms([m.smiles for m in self.molecules])
        return {
            "summary": self.summary_stats(),
            "pairs": [p.to_dict() for p in self.pairs],
            "core_atoms": core,
            "xai_atom_effects": self.xai_atom_effects(),
            "xai_per_molecule": self.xai_per_molecule(core),
            "xai_two_atom_combos": self.xai_two_atom_combos(core),
            "xai_sar_rules": self.xai_sar_rules(core),
            "xai_cliffs": self.xai_cliffs(),
        }


# ── Browser-side fallback SVG renderer ───────────────────────
# Used when RDKit SVGs are not available (e.g. no RDKit installed).
# Returns an SVG string with semitransparent atom highlights.
# This matches the JS renderer in app.py exactly.
_FALLBACK_ATOM_COLORS = {
    "N": "#185FA5", "O": "#A32D2D", "F": "#276749",
    "S": "#854F0B", "P": "#854F0B", "B": "#993556",
    "Cl": "#276749", "Br": "#633806",
}

def fallback_svg_info() -> dict:
    """Return the SVG highlight spec for use in templates."""
    return _SVG_HI
