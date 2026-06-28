#!/usr/bin/env python3
"""
sarxplain.py — CLI entry point for SARxplain v4

Usage:
  python sarxplain.py --input data/demo_ionic_liquids.tsv \
                      --smiles SMILES --activity "log10(EC50)"

  python sarxplain.py --input mydata.csv --smiles smi --activity pIC50 \
                      --max-diff 3 --sort delta \
                      --output outputs/report.json --save-images
"""
import argparse, json, os, sys, textwrap
import pandas as pd
from engine import SAREngine, find_core_atoms, RDKIT_OK

A = {"reset":"\033[0m","bold":"\033[1m","green":"\033[92m","red":"\033[91m",
     "cyan":"\033[96m","yellow":"\033[93m","gray":"\033[90m","blue":"\033[94m"}
def c(text,*codes): return "".join(A[k] for k in codes)+str(text)+A["reset"]
def hline(ch="─",w=70): print(c(ch*w,"gray"))
def section(title): hline(); print(c(f"  {title}","bold","cyan")); hline()

def detect_sep(path):
    with open(path,"r",encoding="utf-8",errors="replace") as f:
        first=f.readline()
    return "\t" if "\t" in first else ";" if ";" in first else ","

def print_banner():
    print(); hline("═")
    print(c("  SARxplain v4 — SAR/XAI Pipeline","bold","cyan"))
    print(c(f"  RDKit: {'✓ available' if RDKIT_OK else '✗ not found (fallback mode)'}",
            "green" if RDKIT_OK else "yellow"))
    hline("═"); print()

def print_summary(s, acol):
    section("Dataset Summary")
    print(f"  {'Molecules:':<24} {c(s['n_molecules'],'bold')}")
    print(f"  {'Pairs:':<24} {c(s['n_pairs'],'bold')}")
    print(f"  {'Activity range:':<24} {c(s['activity_min'],'cyan')} – {c(s['activity_max'],'cyan')}  ({acol})")
    print(f"  {'Mean ± std:':<24} {s['activity_mean']:.3f} ± {s['activity_std']:.3f}")
    print(f"  {'Gains (Δ>0.3):':<24} {c('+'+str(s['gains']),'green')}")
    print(f"  {'Losses (Δ<-0.3):':<24} {c(str(s['losses']),'red')}")
    print(f"  {'Activity cliffs:':<24} {c('⚡ '+str(s['cliffs']),'yellow')}")
    print()
    print(c("  Pairs by Δ atom count:","gray"))
    for d,n in sorted(s["by_atom_diff"].items()):
        pct=n/max(s["n_pairs"],1)
        bar="█"*int(pct*30)+"░"*int((1-pct)*30)
        print(f"    Δ{d} atom{'s' if int(d)>1 else ''}:  {c(bar,'blue')}  {n}")

def print_core(core, acol):
    section("Core Scaffold Atoms (excluded from XAI)")
    if core:
        print(f"  {c(', '.join(core),'bold','yellow')}")
        print(c(f"\n  These atoms appear in every molecule and cannot explain","gray"))
        print(c(f"  activity differences — excluded from all attributions.","gray"))
    else:
        print(c("  None detected — all atoms vary across the dataset.","gray"))

def print_pairs(pairs, limit, acol):
    section(f"Top {min(limit,len(pairs))} SAR Pairs  (by |Δ {acol}|)")
    hdr = f"  {'#':<4} {'Mol A':<12} {'Mol B':<12} {'Δatoms':>7} {'Act A':>8} {'Act B':>8} {'Δ Act':>9}  Changes"
    print(c(hdr,"gray"))
    for i,p in enumerate(pairs[:limit]):
        chg=", ".join(f"{ch['symbol']}:{ch['from']}→{ch['to']}" for ch in p["changed_atoms"][:3])
        ds=f"{'+' if p['delta']>0 else ''}{p['delta']:.3f}"
        dcol="green" if p["delta"]>0.3 else "red" if p["delta"]<-0.3 else "gray"
        cliff=c(" ⚡","yellow") if p["is_cliff"] else ""
        print(f"  {i+1:<4}{p['id_a']:<12}{p['id_b']:<12}"
              f"  {c(str(p['atom_diff']),'bold'):>7}"
              f"  {p['act_a']:>8.3f}  {p['act_b']:>8.3f}"
              f"  {c(ds,dcol):>9}"
              f"  {c(chg,'gray')}{cliff}")

def print_core_atoms_excluded(core, acol):
    if core:
        print(c(f"\n  [Core scaffold: {', '.join(core)} — excluded from below]","gray"))

def print_xai_atoms(effects, core, acol):
    section(f"XAI — Non-Scaffold Atom Effects on {acol}")
    print(c("  Mean Δ activity when each non-scaffold atom type changes across all MMP pairs\n","gray"))
    core_set=set(core)
    non_core={k:v for k,v in effects.items() if k not in core_set}
    if not non_core:
        print(c("  All atom types are part of the core scaffold.","gray")); return
    maxA=max(abs(v["mean_delta"]) for v in non_core.values() or [{"mean_delta":1}])
    for sym,d in list(non_core.items())[:12]:
        avg=d["mean_delta"]; bar="█"*int(abs(avg)/maxA*28)
        col="green" if avg>0 else "red"
        print(f"  {c(sym,'bold'):>6}  {c(bar,col):<30}"
              f"  {c(('+' if avg>0 else '')+f'{avg:.3f}',col)}"
              f"  (n={d['count']}, ↑{d['gains']} ↓{d['losses']})")

def print_per_mol(per_mol, core, acol):
    section("XAI — Per-Molecule Atom Attribution")
    print(c(f"  For each molecule: non-scaffold atom changes and their mean Δ {acol}\n","gray"))
    core_set=set(core)
    entries=[(n,d) for n,d in per_mol.items() if d.get("effects")]
    entries.sort(key=lambda x: x[1]["activity"], reverse=True)
    for name,data in entries[:12]:
        effs={k:v for k,v in data["effects"].items() if k not in core_set}
        if not effs: continue
        top=sorted(effs.items(), key=lambda x: abs(x[1]["mean_delta"]), reverse=True)[:4]
        parts=[]
        for sym,v in top:
            avg=v["mean_delta"]
            col="green" if avg>0 else "red"
            parts.append(c(f"{sym}:{'+' if avg>0 else ''}{avg:.2f}(n={v['count']})",col))
        print(f"  {c(name,'bold'):<14} {acol}={data['activity']:.2f}  →  "+" · ".join(parts))

def print_two_combos(combos, core, acol):
    section("XAI — 2-Atom Combination Effects")
    print(c(f"  Average Δ {acol} when these two non-scaffold atom types change together\n","gray"))
    if not combos:
        print(c("  No 2-atom pairs found at current max diff setting.","gray")); return
    maxA=max(abs(v["mean_delta"]) for v in combos.values() or [{"mean_delta":1}])
    for combo,d in list(combos.items())[:8]:
        avg=d["mean_delta"]; col="green" if avg>0 else "red"
        bar="█"*int(abs(avg)/maxA*24)
        print(f"  {c(combo,'bold'):>12}  {c(bar,col):<26}"
              f"  {c(('+' if avg>0 else '')+f'{avg:.3f}',col)}"
              f"  (n={d['count']})")

def print_sar_rules(rules, core, acol):
    section("XAI — Single-Atom SAR Rules  (Δ1 pairs)")
    print(c("  Most reliable XAI signal: one atom changed, everything else constant\n","gray"))
    if not rules:
        print(c("  No single-atom pairs found. Try --max-diff 1 or a more congeneric dataset.","gray")); return
    for i,r in enumerate(rules[:10]):
        ch=r["atom_change"]
        chstr=f"{ch.get('symbol','?')}: {ch.get('from','?')}→{ch.get('to','?')}" if ch else "?"
        dcol="green" if r["delta"]>0 else "red"
        scol="yellow" if r["strength"]=="strong" else "blue" if r["strength"]=="moderate" else "gray"
        print(f"  {i+1:>2}. {r['mol_a']:<12} → {r['mol_b']:<12}"
              f"  atom: {c(chstr,'bold'):<22}"
              f"  Δ={c(('+' if r['delta']>0 else '')+f\"{r['delta']:.3f}\",dcol)}"
              f"  [{c(r['strength'],scol)}]"
              f"  Tan={r['tanimoto']:.3f}")

def print_cliffs(cliffs, core, acol):
    section(f"Activity Cliffs  (Δatoms≤2, |Δ{acol}|≥0.8)")
    if not cliffs:
        print(c("  No significant activity cliffs detected. SAR landscape appears smooth.","gray")); return
    core_set=set(core)
    for p in cliffs[:8]:
        chg=", ".join(f"{ch['symbol']}:{ch['from']}→{ch['to']}"
                      for ch in p["changed_atoms"]
                      if ch["symbol"] not in core_set)[:60] \
            or ", ".join(f"{ch['symbol']}:{ch['from']}→{ch['to']}"
                         for ch in p["changed_atoms"][:3])
        dcol="green" if p["delta"]>0 else "red"
        ds='+' if p["delta"]>0 else ''
        print(f"  ⚡ {p['id_a']:<12} → {p['id_b']:<12}"
              f"  Δatoms={p['atom_diff']}"
              f"  Δact={c(ds+f\"{p['delta']:.3f}\",dcol)}"
              f"  [{c(chg,'gray')}]"
              f"  Tan={p['tanimoto']:.3f}")

def save_svgs(pairs, out_dir, limit=10):
    os.makedirs(out_dir, exist_ok=True)
    saved=0
    for i,p in enumerate(pairs[:limit]):
        for side in ("a","b"):
            for suffix,key in [("","svg_"+side),("_zoom","svg_"+side+"_zoom")]:
                svg=p.get(key,"")
                if svg:
                    fname=os.path.join(out_dir,f"pair_{i+1:02d}_mol{side}{suffix}_{p[f'id_{side}']}.svg")
                    with open(fname,"w",encoding="utf-8") as f: f.write(svg)
                    saved+=1
    print(c(f"  ✓ {saved} SVG files saved → {out_dir}/","green"))
    return saved

def main():
    parser=argparse.ArgumentParser(
        prog="sarxplain",
        description="SARxplain v4 — SAR/XAI Pipeline with zoom-ready SVG export",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
        Examples:
          python sarxplain.py --input data/demo_ionic_liquids.tsv \\
                              --smiles SMILES --activity "log10(EC50)"

          python sarxplain.py --input data.csv --smiles smi --activity pIC50 \\
                              --max-diff 3 --sort delta \\
                              --output outputs/report.json --save-images
        """))
    parser.add_argument("--input","-i",required=True,help="CSV/TSV input file")
    parser.add_argument("--smiles","-s",required=True,help="SMILES column name")
    parser.add_argument("--activity","-a",required=True,help="Activity column name")
    parser.add_argument("--name-col",default=None,help="Molecule name column (optional)")
    parser.add_argument("--max-diff",type=int,default=3,choices=[1,2,3,4,5],
                        help="Max atom difference for pairs (default: 3)")
    parser.add_argument("--sort",default="delta",choices=["delta","diff","tanimoto"],
                        help="Sort pairs by: delta|diff|tanimoto (default: delta)")
    parser.add_argument("--output","-o",default=None,help="Save JSON report to this path")
    parser.add_argument("--save-images",action="store_true",
                        help="Save SVG molecule images (normal + zoom size)")
    parser.add_argument("--image-dir",default="outputs/images",
                        help="Directory for SVG output (default: outputs/images)")
    parser.add_argument("--summary-only",action="store_true",help="Print summary only")
    parser.add_argument("--limit",type=int,default=20,help="Max pairs shown (default: 20)")
    parser.add_argument("--no-color",action="store_true",help="Disable ANSI colors")
    args=parser.parse_args()

    if args.no_color:
        for k in A: A[k]=""

    print_banner()

    if not os.path.exists(args.input):
        print(c(f"ERROR: File not found: {args.input}","red")); sys.exit(1)

    sep=detect_sep(args.input)
    df=pd.read_csv(args.input,sep=sep,encoding="utf-8",errors="replace")
    df.columns=[col.strip() for col in df.columns]
    print(c(f"  Loaded {len(df)} rows from {args.input}","green"))
    print(c(f"  Columns: {', '.join(df.columns.tolist())}","gray"))

    for label,val in [("smiles",args.smiles),("activity",args.activity)]:
        if val not in df.columns:
            print(c(f"ERROR: Column '{val}' not found. Available: {', '.join(df.columns)}","red"))
            sys.exit(1)

    print(c(f"\n  Building MMP pairs (max Δatoms={args.max_diff})...","cyan"))
    engine=SAREngine(df=df, smiles_col=args.smiles, activity_col=args.activity,
                     name_col=args.name_col, max_atom_diff=args.max_diff)
    engine.build_pairs(show_progress=True)
    engine.sort_pairs(args.sort)
    print()

    core=find_core_atoms([m.smiles for m in engine.molecules])
    report=engine.full_report(sort_by=args.sort)

    print_summary(report["summary"], args.activity)
    print_core(core, args.activity)

    if not args.summary_only:
        print_pairs(report["pairs"], args.limit, args.activity)
        print_xai_atoms(report["xai_atom_effects"], core, args.activity)
        print_per_mol(report["xai_per_molecule"], core, args.activity)
        print_two_combos(report["xai_two_atom_combos"], core, args.activity)
        print_sar_rules(report["xai_sar_rules"], core, args.activity)
        print_cliffs(report["xai_cliffs"], core, args.activity)

    if args.output:
        os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
        compact={k:v for k,v in report.items() if k!="pairs"}
        compact["pairs"]=[{kk:vv for kk,vv in p.items()
                           if kk not in ("svg_a","svg_b","svg_a_zoom","svg_b_zoom")}
                          for p in report["pairs"]]
        with open(args.output,"w",encoding="utf-8") as f:
            json.dump(compact,f,indent=2,default=str)
        print(c(f"\n  ✓ JSON report saved → {args.output}","green"))

    if args.save_images:
        if not RDKIT_OK:
            print(c("  WARNING: RDKit required for SVG export.","yellow"))
        else:
            print(c(f"\n  Saving SVG images to {args.image_dir}/ ...","cyan"))
            save_svgs(report["pairs"], args.image_dir)

    hline("═")
    print(c("  Done.\n","bold","green"))

if __name__=="__main__":
    main()
