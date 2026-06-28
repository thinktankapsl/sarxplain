"""
app.py — Flask web server for SARxplain v5
==========================================
Changes in v5:
  - Zoom slider in sidebar resizes ALL structures simultaneously (no click-modal)
  - Preset zoom buttons: 60% / 100% / 140% / 180% / 220%
  - Semitransparent atom highlighting: fill is rgba so atom label always visible
  - Strong coloured border + outer glow ring to mark changed atoms clearly
  - Full SMILES shown below every structure
  - Core scaffold excluded from XAI
  - Per-molecule XAI breakdown
  - Light-mode UI throughout

Run:  python app.py   →   http://localhost:5000
"""

import io, json, os, re
from pathlib import Path
import pandas as pd
from flask import Flask, jsonify, render_template_string, request
from flask_cors import CORS
from engine import SAREngine, RDKIT_OK, find_core_atoms

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
_session_df = None

def detect_sep(content):
    first = content.split("\n")[0]
    if "\t" in first: return "\t"
    if ";" in first: return ";"
    return ","

def load_df(content):
    sep = detect_sep(content)
    df = pd.read_csv(io.StringIO(content), sep=sep)
    df.columns = [c.strip() for c in df.columns]
    return df


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SARxplain v5</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#f7f8fa;color:#1a202c;font-family:'Segoe UI',system-ui,sans-serif;font-size:13px;height:100vh;overflow:hidden}
.app{display:grid;grid-template-rows:44px 1fr;height:100vh}
.hdr{background:#fff;border-bottom:1px solid #e2e8f0;display:flex;align-items:center;gap:10px;padding:0 18px;z-index:10}
.logo{font-size:17px;font-weight:700;color:#1a202c}.logo span{color:#3182ce}
.pill{font-size:10px;padding:2px 7px;border-radius:4px;font-family:monospace;background:#ebf8ff;border:1px solid #bee3f8;color:#2b6cb0}
.hdr-r{margin-left:auto;font-size:11px;color:#718096;font-family:monospace;display:flex;gap:8px;align-items:center}
.rdkit-ok{font-size:10px;padding:2px 7px;border-radius:4px;background:#f0fff4;border:1px solid #9ae6b4;color:#276749}
.rdkit-no{font-size:10px;padding:2px 7px;border-radius:4px;background:#fffbeb;border:1px solid #fbd38d;color:#744210}
.body{display:grid;grid-template-columns:280px 1fr;overflow:hidden}
.sidebar{background:#fff;border-right:1px solid #e2e8f0;overflow-y:auto;display:flex;flex-direction:column}
.panel{padding:13px 14px;border-bottom:1px solid #e2e8f0}
.ptitle{font-size:10px;font-weight:600;letter-spacing:1.2px;text-transform:uppercase;color:#a0aec0;margin-bottom:10px}
.upload-z{border:2px dashed #cbd5e0;border-radius:8px;padding:16px;text-align:center;cursor:pointer;position:relative;transition:.2s}
.upload-z:hover{border-color:#3182ce;background:#ebf8ff}
.upload-z input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.upload-ico{font-size:20px;margin-bottom:5px;opacity:.35}
.upload-txt{font-size:12px;color:#718096}.upload-txt b{color:#3182ce}
.flabel{font-size:11px;color:#718096;display:block;margin:7px 0 3px}
.sel{width:100%;background:#fff;border:1px solid #e2e8f0;color:#1a202c;font-size:11px;font-family:monospace;padding:5px 7px;border-radius:6px;outline:none}
.sel:focus{border-color:#3182ce}
.btn-run{width:100%;background:#3182ce;border:1px solid #2b6cb0;color:#fff;font-size:12px;font-weight:600;padding:8px;border-radius:6px;cursor:pointer;transition:.15s;margin-top:7px}
.btn-run:hover{background:#2b6cb0}
.btn-run:disabled{opacity:.4;cursor:not-allowed}
/* ── zoom panel ── */
.zoom-title{font-size:10px;font-weight:600;letter-spacing:1.2px;text-transform:uppercase;color:#a0aec0;margin-bottom:8px}
.zoom-row{display:flex;align-items:center;gap:8px;margin-bottom:8px}
.zoom-btn{width:28px;height:28px;border-radius:5px;border:1px solid #e2e8f0;background:#f7f8fa;color:#4a5568;font-size:16px;cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;line-height:1}
.zoom-btn:hover{background:#ebf8ff;border-color:#bee3f8;color:#2b6cb0}
.zoom-pct{font-family:monospace;font-size:12px;font-weight:600;min-width:40px;text-align:center;color:#2d3748}
.zoom-slider{flex:1;accent-color:#3182ce;cursor:pointer}
.zoom-presets{display:flex;gap:4px;flex-wrap:wrap}
.preset-btn{font-size:10px;padding:3px 8px;border-radius:4px;border:1px solid #e2e8f0;background:#f7f8fa;color:#718096;cursor:pointer;transition:.15s}
.preset-btn:hover,.preset-btn.on{background:#ebf8ff;border-color:#bee3f8;color:#2b6cb0}
/* ── legend ── */
.leg-item{display:flex;align-items:center;gap:8px;font-size:11px;color:#718096;margin-bottom:7px}
.leg-swatch{width:30px;height:14px;border-radius:3px;flex-shrink:0}
/* ── summary ── */
.prow{display:flex;justify-content:space-between;align-items:center;padding:3px 0;font-size:11px}
.pname{color:#a0aec0;font-family:monospace;font-size:10px}
.pval{font-family:monospace;font-weight:600;font-size:12px}
.pbar{height:3px;background:#edf2f7;border-radius:2px;overflow:hidden;margin-top:3px}
.pbar-fill{height:100%;border-radius:2px}
/* ── main ── */
.content{display:flex;flex-direction:column;overflow:hidden}
.tabs{display:flex;background:#fff;border-bottom:1px solid #e2e8f0;padding:0 14px}
.tab{padding:10px 14px;font-size:12px;font-weight:600;cursor:pointer;color:#a0aec0;border-bottom:2px solid transparent;transition:.15s}
.tab.on{color:#2d3748;border-bottom-color:#3182ce}
.tab:hover:not(.on){color:#4a5568}
.tc{flex:1;overflow-y:auto;padding:16px;background:#f7f8fa}
.sg{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}
.sc{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:11px 13px}
.sv{font-size:19px;font-weight:700;font-family:monospace;color:#2d3748}
.sl{font-size:11px;color:#a0aec0;margin-top:2px}
.frow{display:flex;gap:7px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
.fsel{font-size:11px;padding:5px 7px;border-radius:5px;border:1px solid #e2e8f0;background:#fff;color:#1a202c}
.pcard{background:#fff;border:1px solid #e2e8f0;border-radius:10px;margin-bottom:10px;overflow:hidden}
.pcard:hover{border-color:#bee3f8}
.phd{padding:8px 13px;border-bottom:1px solid #e2e8f0;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.dbadge{font-size:10px;padding:2px 7px;border-radius:4px;font-weight:600;font-family:monospace}
.d1{background:#f0fff4;color:#276749;border:1px solid #9ae6b4}
.d2{background:#fffbeb;color:#744210;border:1px solid #fbd38d}
.d3{background:#fff5f5;color:#822727;border:1px solid #feb2b2}
.dn{background:#faf5ff;color:#553c9a;border:1px solid #d6bcfa}
.pbody{display:grid;grid-template-columns:1fr 88px 1fr}
.mside{display:flex;flex-direction:column;align-items:center;padding:12px 8px;gap:4px}
.mlbl{font-size:10px;color:#a0aec0;font-family:monospace}
/* molecule box: size controlled by JS via inline style */
.mbox{border-radius:7px;overflow:hidden;background:#f7f8fa;border:1px solid #e2e8f0;flex-shrink:0;transition:width .15s,height .15s}
.mbox svg,.mbox-sm svg{width:100%;height:100%;display:block}
.mbox-sm{border-radius:6px;overflow:hidden;background:#f7f8fa;border:1px solid #e2e8f0;display:inline-flex;align-items:center;justify-content:center;vertical-align:middle;flex-shrink:0;transition:width .15s,height .15s}
.mact{font-size:12px;font-weight:600;font-family:monospace}
.msmiles{font-size:9px;color:#a0aec0;font-family:monospace;word-break:break-all;text-align:center;line-height:1.4;margin-top:2px;padding:0 4px}
.midcol{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;padding:8px 4px;border-left:1px solid #e2e8f0;border-right:1px solid #e2e8f0}
.arw{font-size:18px;color:#cbd5e0}
.dchip{border-radius:6px;padding:5px 8px;text-align:center;background:#f7f8fa;border:1px solid #e2e8f0}
.dval{font-size:14px;font-weight:700;font-family:monospace}
.dlbl{font-size:9px;color:#a0aec0;margin-top:1px}
.chtxt{font-size:9px;color:#a0aec0;font-family:monospace;text-align:center;line-height:1.5;white-space:pre}
.mmptbl{width:100%;border-collapse:collapse;font-size:11px}
.mmptbl th{text-align:left;padding:7px 9px;border-bottom:1px solid #e2e8f0;font-size:9px;font-weight:600;color:#a0aec0;text-transform:uppercase;letter-spacing:.6px;font-family:monospace;background:#f7f8fa;white-space:nowrap}
.mmptbl td{padding:6px 9px;border-bottom:1px solid #f0f4f8;font-family:monospace;vertical-align:middle}
.mmptbl tr:hover td{background:#f7fafc}
.xcard{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:13px 15px;margin-bottom:13px}
.xtitle{font-size:13px;font-weight:600;margin-bottom:4px;color:#2d3748}
.xsub{font-size:11px;color:#a0aec0;margin-bottom:11px}
.brow{display:flex;align-items:center;gap:8px;margin-bottom:6px}
.bkey{font-size:11px;font-family:monospace;color:#718096;min-width:50px;text-align:right}
.btrack{flex:1;height:12px;background:#f7f8fa;border-radius:3px;overflow:hidden;border:1px solid #e2e8f0}
.bfill{height:100%;border-radius:3px}
.mol-xai-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px;margin-top:8px}
.mol-xai-card{background:#f7f8fa;border:1px solid #e2e8f0;border-radius:7px;padding:10px 12px}
.mol-xai-name{font-size:11px;font-weight:600;font-family:monospace;margin-bottom:7px;color:#2d3748}
.mol-xai-row{display:flex;align-items:center;gap:6px;margin-bottom:4px;font-size:11px;font-family:monospace}
.mol-xai-bar{flex:1;height:10px;background:#fff;border-radius:2px;overflow:hidden;border:1px solid #e2e8f0}
.mol-xai-fill{height:100%;border-radius:2px}
.cliff-card{background:#f7f8fa;border:1px solid #e2e8f0;border-radius:7px;padding:8px 12px;margin-bottom:7px;display:flex;align-items:center;gap:10px}
.core-badge{display:inline-block;font-size:10px;padding:2px 6px;border-radius:4px;font-family:monospace;background:#e2e8f0;color:#4a5568;margin:2px}
.empty-s{text-align:center;padding:50px 20px;color:#a0aec0}
.spinner{display:none;text-align:center;padding:24px;font-size:13px;color:#3182ce}
.spinner.on{display:block}
.toast{position:fixed;bottom:16px;right:16px;background:#fff;border:1px solid #e2e8f0;color:#2b6cb0;font-family:monospace;font-size:11px;padding:8px 14px;border-radius:7px;z-index:9999;opacity:0;transition:opacity .3s;box-shadow:0 2px 8px rgba(0,0,0,.08)}
.toast.on{opacity:1}
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:#f7f8fa}
::-webkit-scrollbar-thumb{background:#cbd5e0;border-radius:3px}
</style>
</head>
<body>
<div class="app">
<div class="hdr">
  <div class="logo">SAR<span>xplain</span></div>
  <span class="pill">XAI Pipeline</span><span class="pill">MMP Analysis</span><span class="pill">RDKit</span>
  <div class="hdr-r">
    <span class="{{ 'rdkit-ok' if rdkit_ok else 'rdkit-no' }}">RDKit {{ '✓' if rdkit_ok else '✗ fallback' }}</span>
    <span id="hdrInfo"></span>
  </div>
</div>

<div class="body">
<div class="sidebar">

  <div class="panel">
    <div class="ptitle">📂 Data input</div>
    <div class="upload-z">
      <input type="file" accept=".csv,.tsv,.txt" id="fileIn" onchange="handleFile(event)">
      <div class="upload-ico">⬆</div>
      <div class="upload-txt">Drop CSV / TSV or <b>click to upload</b><br><span style="font-size:10px">SMILES + activity columns</span></div>
    </div>
  </div>

  <div class="panel" id="cfgPanel" style="display:none">
    <div class="ptitle">⚙ Configuration</div>
    <div class="flabel">SMILES column</div><select class="sel" id="smilesCol"></select>
    <div class="flabel">Activity / property</div><select class="sel" id="actCol"></select>
    <div class="flabel">Max atom difference</div>
    <select class="sel" id="maxDiff">
      <option value="1">1 atom</option><option value="2">2 atoms</option>
      <option value="3" selected>3 atoms</option><option value="4">4 atoms</option><option value="5">5 atoms</option>
    </select>
    <div class="flabel">Sort pairs by</div>
    <select class="sel" id="sortBy">
      <option value="delta">Largest Δ activity first</option>
      <option value="diff">Smallest atom diff first</option>
      <option value="tanimoto">Highest similarity first</option>
    </select>
    <button class="btn-run" id="runBtn" onclick="runAnalysis()">▶ Run SAR analysis</button>
  </div>

  <div class="panel" id="zoomPanel" style="display:none">
    <div class="zoom-title">🔍 Structure zoom</div>
    <div class="zoom-row">
      <button class="zoom-btn" onclick="setZoom(_zPct-25)">−</button>
      <input type="range" class="zoom-slider" id="zoomSlider" min="40" max="260" value="100" step="5" oninput="setZoom(+this.value)">
      <button class="zoom-btn" onclick="setZoom(_zPct+25)">+</button>
      <span class="zoom-pct" id="zoomPctLbl">100%</span>
    </div>
    <div class="zoom-presets">
      <button class="preset-btn" onclick="setZoom(60)">60%</button>
      <button class="preset-btn on" onclick="setZoom(100)">100%</button>
      <button class="preset-btn" onclick="setZoom(140)">140%</button>
      <button class="preset-btn" onclick="setZoom(180)">180%</button>
      <button class="preset-btn" onclick="setZoom(220)">220%</button>
    </div>
    <div style="margin-top:7px;font-size:10px;color:#a0aec0">Resizes all structures instantly</div>
  </div>

  <div class="panel" id="legPanel" style="display:none">
    <div class="ptitle">🎨 Atom highlights</div>
    <div class="leg-item">
      <div class="leg-swatch" style="background:rgba(27,152,77,0.18);border:2px solid #1B984D"></div>
      Changed — activity gain
    </div>
    <div class="leg-item">
      <div class="leg-swatch" style="background:rgba(210,55,55,0.18);border:2px solid #D23737"></div>
      Changed — activity loss
    </div>
    <div class="leg-item">
      <div class="leg-swatch" style="background:rgba(180,120,20,0.18);border:2px solid #B47814"></div>
      Changed — mixed
    </div>
    <div class="leg-item">
      <div class="leg-swatch" style="background:#f7f8fa;border:1px solid #e2e8f0"></div>
      Scaffold / unchanged
    </div>
    <div style="font-size:10px;color:#a0aec0;margin-top:5px">Semitransparent shading — atom labels always visible</div>
  </div>

  <div class="panel" id="sumPanel" style="display:none">
    <div class="ptitle">📊 Summary</div><div id="sumContent"></div>
  </div>

</div>

<div class="content">
  <div class="tabs">
    <div class="tab on" onclick="swTab('pairs',this)">SAR pairs</div>
    <div class="tab" onclick="swTab('mmp',this)">MMP table</div>
    <div class="tab" onclick="swTab('mols',this)">All molecules</div>
    <div class="tab" onclick="swTab('xai',this)">XAI insights</div>
  </div>
  <div class="spinner" id="spinner">⏳ Running analysis…</div>
  <div class="tc" id="tc">
    <div class="empty-s">
      <div style="font-size:36px;margin-bottom:12px;opacity:.2">⚗</div>
      <p style="font-size:16px;font-weight:600;margin-bottom:6px;color:#4a5568">Upload your CSV to begin</p>
      <p style="font-size:12px;color:#a0aec0">Load a dataset with SMILES + activity columns.<br>Use the zoom slider to resize all structures at once.<br>Highlighted atoms use semitransparent shading<br>so atom labels remain clearly visible.</p>
    </div>
  </div>
</div>
</div>
</div>

<div class="toast" id="toast"></div>

<script>
let report=null, activeTab='pairs', _fD='all', _fDir='all', _zPct=100;
const BASE_W=195, BASE_H=138, SM_W=110, SM_H=82;

function molW(){return Math.round(BASE_W*_zPct/100);}
function molH(){return Math.round(BASE_H*_zPct/100);}
function smW(){ return Math.round(SM_W*_zPct/100);}
function smH(){ return Math.round(SM_H*_zPct/100);}

function setZoom(pct){
  _zPct=Math.min(260,Math.max(40,Math.round(pct)));
  document.getElementById('zoomSlider').value=_zPct;
  document.getElementById('zoomPctLbl').textContent=_zPct+'%';
  document.querySelectorAll('.preset-btn').forEach(b=>{
    b.classList.toggle('on',parseInt(b.textContent)===_zPct);
  });
  /* resize all existing mbox and mbox-sm elements */
  document.querySelectorAll('.mbox').forEach(el=>{
    el.style.width=molW()+'px'; el.style.height=molH()+'px';
    const svg=el.querySelector('svg');
    if(svg){svg.setAttribute('width',molW());svg.setAttribute('height',molH());}
  });
  document.querySelectorAll('.mbox-sm').forEach(el=>{
    el.style.width=smW()+'px'; el.style.height=smH()+'px';
    const svg=el.querySelector('svg');
    if(svg){svg.setAttribute('width',smW());svg.setAttribute('height',smH());}
  });
}

/* ── file handling ── */
function handleFile(e){
  const f=e.target.files[0]; if(!f)return;
  const form=new FormData(); form.append('file',f);
  fetch('/upload',{method:'POST',body:form}).then(r=>r.json()).then(d=>{
    if(d.error){toast(d.error,'red');return;}
    initCols(d.columns); toast('Loaded '+d.rows+' molecules');
  });
}
function initCols(cols){
  ['cfgPanel','legPanel','zoomPanel'].forEach(id=>document.getElementById(id).style.display='block');
  const sc=document.getElementById('smilesCol'), ac=document.getElementById('actCol');
  sc.innerHTML=''; ac.innerHTML='';
  cols.forEach(h=>{
    sc.appendChild(Object.assign(document.createElement('option'),{value:h,textContent:h}));
    ac.appendChild(Object.assign(document.createElement('option'),{value:h,textContent:h}));
  });
  sc.value=cols.find(h=>/smiles/i.test(h))||cols[0];
  ac.value=cols.find(h=>/ec50|ic50|act|pic|ki|kd|log/i.test(h)&&!/smiles/i.test(h))||cols[1];
}

/* ── run analysis ── */
function runAnalysis(){
  const btn=document.getElementById('runBtn');
  btn.disabled=true; btn.textContent='⏳ Running…';
  document.getElementById('spinner').classList.add('on');
  document.getElementById('tc').style.display='none';
  const body={smiles_col:document.getElementById('smilesCol').value,
    activity_col:document.getElementById('actCol').value,
    max_diff:parseInt(document.getElementById('maxDiff').value),
    sort_by:document.getElementById('sortBy').value};
  fetch('/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
    .then(r=>r.json()).then(d=>{
      btn.disabled=false; btn.textContent='▶ Run SAR analysis';
      document.getElementById('spinner').classList.remove('on');
      document.getElementById('tc').style.display='';
      if(d.error){toast(d.error,'red');return;}
      report=d;
      document.getElementById('hdrInfo').textContent=d.summary.n_molecules+' mols · '+d.summary.n_pairs+' pairs';
      updateSummary(d.summary); document.getElementById('sumPanel').style.display='block';
      renderTab(); toast('✓ '+d.summary.n_pairs+' pairs computed');
    }).catch(err=>{
      btn.disabled=false; btn.textContent='▶ Run SAR analysis';
      document.getElementById('spinner').classList.remove('on');
      document.getElementById('tc').style.display='';
      toast('Error: '+err,'red');
    });
}

function updateSummary(s){
  let h=`<div class="prow"><span class="pname">Molecules</span><span class="pval">${s.n_molecules}</span></div>
    <div class="prow"><span class="pname">Pairs</span><span class="pval">${s.n_pairs}</span></div>
    <div class="prow"><span class="pname">Range</span><span class="pval" style="color:#2b6cb0">${s.activity_min}–${s.activity_max}</span></div>
    <div class="prow"><span class="pname">Gains</span><span class="pval" style="color:#276749">+${s.gains}</span></div>
    <div class="prow"><span class="pname">Losses</span><span class="pval" style="color:#822727">${s.losses}</span></div>
    <div class="prow"><span class="pname">Cliffs</span><span class="pval" style="color:#744210">${s.cliffs}</span></div>
    <div style="margin-top:8px;font-size:10px;font-weight:600;letter-spacing:.8px;text-transform:uppercase;color:#a0aec0;margin-bottom:4px">By Δ atoms</div>`;
  Object.entries(s.by_atom_diff).sort((a,b)=>a[0]-b[0]).forEach(([d,n])=>{
    const pct=(n/Math.max(s.n_pairs,1)*100).toFixed(0);
    const col=d==='1'?'#276749':d==='2'?'#744210':'#822727';
    h+=`<div class="prow"><span class="pname">Δ${d} atom${d>'1'?'s':''}</span><span class="pval">${n}</span></div>
    <div class="pbar"><div class="pbar-fill" style="width:${pct}%;background:${col}"></div></div>`;
  });
  document.getElementById('sumContent').innerHTML=h;
}

function swTab(name,el){
  activeTab=name; document.querySelectorAll('.tab').forEach(t=>t.classList.remove('on')); el.classList.add('on'); renderTab();
}
function renderTab(){
  if(!report)return; const c=document.getElementById('tc');
  if(activeTab==='pairs')renderPairs(c);
  else if(activeTab==='mmp')renderMMP(c);
  else if(activeTab==='mols')renderMols(c);
  else if(activeTab==='xai')renderXAI(c);
}

const dc=v=>v>0.3?'#276749':v<-0.3?'#822727':'#a0aec0';
const sign=v=>v>0?'+':'';
const dcls=d=>d===1?'d1':d===2?'d2':d===3?'d3':'dn';
const dlbl=d=>`Δ${d} atom${d>1?'s':''}`;
const isCliff=p=>p.atom_diff<=2&&Math.abs(p.delta)>=0.8;

function mboxEl(svg,cls){
  const w=cls==='mbox'?molW():smW(), h=cls==='mbox'?molH():smH();
  const resizedSvg=svg.replace(/(<svg[^>]*)(width="[^"]*")/,'$1width="'+w+'"')
                       .replace(/(<svg[^>]*)(height="[^"]*")/,'$1height="'+h+'"');
  return `<div class="${cls}" style="width:${w}px;height:${h}px">${resizedSvg}</div>`;
}

/* ── SAR PAIRS ── */
function renderPairs(c){
  const s=report.summary;
  let h=`<div class="sg">
    <div class="sc"><div class="sv">${s.n_pairs}</div><div class="sl">Matched pairs</div></div>
    <div class="sc"><div class="sv">${s.by_atom_diff['1']||0}</div><div class="sl">Single-atom Δ</div></div>
    <div class="sc"><div class="sv" style="color:#276749">+${s.gains}</div><div class="sl">Activity gains</div></div>
    <div class="sc"><div class="sv" style="color:#822727">${s.losses}</div><div class="sl">Activity losses</div></div>
  </div>
  <div class="frow"><span style="font-size:11px;color:#a0aec0">Filter:</span>
    <select class="fsel" id="fD" onchange="_fD=this.value;applyFilter()">
      <option value="all">All Δ atoms</option><option value="1">Δ1 atom</option><option value="2">Δ2 atoms</option><option value="3">Δ3 atoms</option>
    </select>
    <select class="fsel" id="fDir" onchange="_fDir=this.value;applyFilter()">
      <option value="all">All</option><option value="gain">Gain</option><option value="loss">Loss</option><option value="cliff">Cliffs ⚡</option>
    </select>
    <span style="font-size:11px;color:#a0aec0" id="pairCnt">${report.pairs.length} pairs</span>
  </div><div id="pairList"></div>`;
  c.innerHTML=h;
  document.getElementById('fD').value=_fD; document.getElementById('fDir').value=_fDir;
  applyFilter();
}

function applyFilter(){
  const filtered=report.pairs.filter(p=>{
    if(_fD!=='all'&&p.atom_diff!==parseInt(_fD))return false;
    if(_fDir==='gain'&&p.delta<=0.3)return false;
    if(_fDir==='loss'&&p.delta>=-0.3)return false;
    if(_fDir==='cliff'&&!isCliff(p))return false;
    return true;
  });
  const cnt=document.getElementById('pairCnt'); if(cnt)cnt.textContent=filtered.length+' pairs';
  const acol=report.activity_col||'Activity';
  let h='';
  filtered.slice(0,25).forEach(p=>{
    const dclr=dc(p.delta),ds=sign(p.delta);
    const cliff=isCliff(p)?'<span style="font-size:10px;color:#744210;font-weight:600;background:#fffbeb;padding:1px 6px;border-radius:4px;border:1px solid #fbd38d">⚡ cliff</span>':'';
    const chgD=p.changed_atoms.slice(0,4).map(ch=>`<span style="font-size:10px;font-family:monospace;color:${ch.delta>0?'#276749':'#822727'}">${ch.symbol}:${ch.from}→${ch.to}</span>`).join(' ');
    const svgA=p.svg_a||''; const svgB=p.svg_b||'';
    const boxA=svgA?mboxEl(svgA,'mbox'):`<div class="mbox" style="width:${molW()}px;height:${molH()}px;display:flex;align-items:center;justify-content:center;font-size:9px;color:#a0aec0;padding:4px;font-family:monospace;word-break:break-all">${p.smiles_a.substring(0,40)}</div>`;
    const boxB=svgB?mboxEl(svgB,'mbox'):`<div class="mbox" style="width:${molW()}px;height:${molH()}px;display:flex;align-items:center;justify-content:center;font-size:9px;color:#a0aec0;padding:4px;font-family:monospace;word-break:break-all">${p.smiles_b.substring(0,40)}</div>`;
    h+=`<div class="pcard"><div class="phd">
      <span class="dbadge ${dcls(p.atom_diff)}">${dlbl(p.atom_diff)}</span>${cliff}
      <span style="font-size:10px;color:#a0aec0">${chgD}</span>
      <span style="margin-left:auto;font-size:14px;font-weight:700;font-family:monospace;color:${dclr}">${ds}${p.delta.toFixed(3)}</span>
    </div><div class="pbody">
      <div class="mside"><div class="mlbl">${p.id_a}</div>${boxA}
        <div class="mact" style="color:${p.act_a>=p.act_b?'#276749':'#a0aec0'}">${acol} = ${p.act_a.toFixed(3)}</div>
        <div class="msmiles" style="max-width:${molW()}px">${p.smiles_a}</div></div>
      <div class="midcol"><div class="arw">→</div>
        <div class="dchip"><div class="dval" style="color:${dclr}">${ds}${p.delta.toFixed(3)}</div><div class="dlbl">Δ activity</div></div>
        <div class="chtxt">${p.changed_atoms.slice(0,3).map(ch=>ch.symbol+' '+ch.from+'→'+ch.to).join('\n')}</div>
        <div style="font-size:9px;color:#a0aec0;font-family:monospace">Tan=${p.tanimoto.toFixed(3)}</div></div>
      <div class="mside"><div class="mlbl">${p.id_b}</div>${boxB}
        <div class="mact" style="color:${p.act_b>p.act_a?'#276749':'#a0aec0'}">${acol} = ${p.act_b.toFixed(3)}</div>
        <div class="msmiles" style="max-width:${molW()}px">${p.smiles_b}</div></div>
    </div></div>`;
  });
  if(filtered.length>25)h+=`<div style="text-align:center;padding:12px;color:#a0aec0;font-size:12px">Showing 25 of ${filtered.length} pairs — use filters above</div>`;
  const pl=document.getElementById('pairList'); if(pl)pl.innerHTML=h;
}

/* ── MMP TABLE ── */
function renderMMP(c){
  const acol=report.activity_col||'Activity';
  let h=`<div style="background:#fff;border:1px solid #e2e8f0;border-radius:10px;overflow:auto">
  <table class="mmptbl"><thead><tr>
    <th>Mol A</th><th>Structure A</th><th>Mol B</th><th>Structure B</th>
    <th>Δatoms</th><th>${acol} A</th><th>${acol} B</th><th>Δ ${acol}</th><th>Tan.</th><th>Changed atoms</th>
  </tr></thead><tbody>`;
  report.pairs.slice(0,60).forEach(p=>{
    const dclr=dc(p.delta),ds=sign(p.delta);
    const chg=p.changed_atoms.slice(0,3).map(ch=>ch.symbol+':'+ch.from+'→'+ch.to).join(' | ');
    const svgA=p.svg_a||''; const svgB=p.svg_b||'';
    const boxA=svgA?mboxEl(svgA,'mbox-sm'):`<div class="mbox-sm" style="width:${smW()}px;height:${smH()}px;font-size:8px;color:#a0aec0;padding:3px;word-break:break-all">${p.smiles_a.substring(0,25)}</div>`;
    const boxB=svgB?mboxEl(svgB,'mbox-sm'):`<div class="mbox-sm" style="width:${smW()}px;height:${smH()}px;font-size:8px;color:#a0aec0;padding:3px;word-break:break-all">${p.smiles_b.substring(0,25)}</div>`;
    h+=`<tr><td style="font-weight:600;white-space:nowrap">${p.id_a}</td><td>${boxA}</td>
      <td style="font-weight:600;white-space:nowrap">${p.id_b}</td><td>${boxB}</td>
      <td><span class="dbadge ${dcls(p.atom_diff)}">${p.atom_diff}</span></td>
      <td>${p.act_a.toFixed(3)}</td><td>${p.act_b.toFixed(3)}</td>
      <td style="color:${dclr};font-weight:700">${ds}${p.delta.toFixed(3)}</td>
      <td style="color:#a0aec0">${p.tanimoto.toFixed(3)}</td>
      <td style="font-size:10px;color:#a0aec0">${chg}</td></tr>`;
  });
  h+=`</tbody></table></div>`;c.innerHTML=h;
}

/* ── ALL MOLECULES ── */
function renderMols(c){
  const seen={};
  report.pairs.forEach(p=>{
    if(!seen[p.id_a])seen[p.id_a]={id:p.id_a,smiles:p.smiles_a,svg:p.svg_a,act:p.act_a};
    if(!seen[p.id_b])seen[p.id_b]={id:p.id_b,smiles:p.smiles_b,svg:p.svg_b,act:p.act_b};
  });
  const mols=Object.values(seen).sort((a,b)=>b.act-a.act);
  const acts=mols.map(m=>m.act),mn=Math.min(...acts),mx=Math.max(...acts);
  const actClr=v=>{const t=(v-mn)/(mx-mn||1);return t>.7?'#276749':t>.4?'#2b6cb0':t>.2?'#744210':'#822727';};
  let h='<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px">';
  mols.forEach(m=>{
    const box=m.svg?mboxEl(m.svg,'mbox'):`<div class="mbox" style="width:${molW()}px;height:${molH()}px;display:flex;align-items:center;justify-content:center;font-size:8px;color:#a0aec0;padding:6px;font-family:monospace;word-break:break-all">${m.smiles.substring(0,55)}</div>`;
    h+=`<div class="pcard"><div class="phd">
      <span style="font-size:11px;font-family:monospace;font-weight:600">${m.id}</span>
      <span class="dbadge" style="margin-left:auto;background:#f7f8fa;color:${actClr(m.act)};border-color:#e2e8f0">${m.act.toFixed(3)}</span>
    </div><div style="background:#f7f8fa;display:flex;align-items:center;justify-content:center;overflow:hidden">${box}</div>
    <div style="padding:6px 10px"><div style="font-size:9px;color:#a0aec0;font-family:monospace;word-break:break-all;line-height:1.4">${m.smiles}</div></div></div>`;
  });
  h+='</div>';c.innerHTML=h;
}

/* ── XAI INSIGHTS ── */
function renderXAI(c){
  const acol=report.activity_col||'Activity';
  const coreAtoms=new Set(report.core_atoms||[]);
  const oe=report.xai_atom_effects||{};
  const perMol=report.xai_per_molecule||{};
  const cliffs=report.xai_cliffs||[];

  const coreHTML=(report.core_atoms||[]).length
    ?(report.core_atoms).map(s=>`<span class="core-badge">${s}</span>`).join('')
    :'<span style="color:#a0aec0;font-size:12px">None detected</span>';

  const oeArr=Object.values(oe).filter(e=>!coreAtoms.has(e.symbol)).sort((a,b)=>Math.abs(b.mean_delta)-Math.abs(a.mean_delta));
  const maxAbs=Math.max(...oeArr.map(e=>Math.abs(e.mean_delta)),0.01);
  let aeH=oeArr.length?oeArr.slice(0,10).map(e=>{
    const avg=e.mean_delta,col=avg>0?'#276749':'#822727',pct=Math.min(Math.abs(avg)/maxAbs*100,100).toFixed(0);
    return `<div class="brow"><span class="bkey">${e.symbol}</span>
      <div class="btrack"><div class="bfill" style="width:${pct}%;background:${col}"></div></div>
      <span class="bnum" style="color:${col}">${sign(avg)}${avg.toFixed(3)}</span>
      <span style="font-size:10px;color:#a0aec0">(n=${e.count}, ↑${e.gains} ↓${e.losses})</span></div>`;
  }).join(''):'<div style="color:#a0aec0;font-size:12px">No non-scaffold atom effects.</div>';

  const molEntries=Object.entries(perMol).filter(([,v])=>Object.keys(v.effects||{}).length>0).sort((a,b)=>b[1].activity-a[1].activity);
  let molH=molEntries.slice(0,20).map(([id,m])=>{
    const effArr=Object.values(m.effects).sort((a,b)=>Math.abs(b.mean_delta)-Math.abs(a.mean_delta));
    const maxE=Math.max(...effArr.map(e=>Math.abs(e.mean_delta)),0.01);
    const rows=effArr.slice(0,5).map(e=>{
      const avg=e.mean_delta,col=avg>0?'#276749':'#822727',pct=Math.min(Math.abs(avg)/maxE*100,100).toFixed(0);
      return `<div class="mol-xai-row"><span style="min-width:28px;color:#718096">${e.symbol}</span>
        <div class="mol-xai-bar"><div class="mol-xai-fill" style="width:${pct}%;background:${col}"></div></div>
        <span style="min-width:46px;font-size:10px;color:${col}">${sign(avg)}${avg.toFixed(2)}</span>
        <span style="font-size:9px;color:#a0aec0">n=${e.count}</span></div>`;
    }).join('');
    return `<div class="mol-xai-card"><div class="mol-xai-name">${id} <span style="font-weight:400;color:#a0aec0">(${acol}=${m.activity.toFixed(2)})</span></div>${rows}</div>`;
  }).join('');
  if(!molEntries.length)molH='<div style="color:#a0aec0;font-size:12px">No per-molecule non-scaffold effects.</div>';

  let cliffH=cliffs.length?cliffs.slice(0,8).map(p=>{
    const dclr=dc(p.delta),ds=sign(p.delta);
    const chg=p.changed_atoms.filter(ch=>!coreAtoms.has(ch.symbol)).slice(0,2).map(ch=>ch.symbol+':'+ch.from+'→'+ch.to).join(', ')||p.changed_atoms.slice(0,2).map(ch=>ch.symbol+':'+ch.from+'→'+ch.to).join(', ');
    return `<div class="cliff-card">
      <div style="font-size:14px;color:${dclr}">⚡</div>
      <div style="flex:1"><div style="font-size:11px;font-family:monospace;font-weight:600">${p.id_a} → ${p.id_b}</div>
        <div style="font-size:10px;color:#a0aec0;margin-top:2px;font-family:monospace">${chg} · Δatoms=${p.atom_diff} · Tan=${p.tanimoto.toFixed(3)}</div></div>
      <div style="font-size:15px;font-weight:700;font-family:monospace;color:${dclr}">${ds}${p.delta.toFixed(3)}</div>
    </div>`;
  }).join(''):'<div style="color:#a0aec0;font-size:12px;padding:6px">No cliffs detected.</div>';

  c.innerHTML=`
  <div class="xcard">
    <div class="xtitle">Core scaffold atoms (excluded from XAI)</div>
    <div class="xsub">Present in every molecule — invariant scaffold, cannot explain activity differences</div>
    <div>${coreHTML}</div>
  </div>
  <div class="xcard">
    <div class="xtitle">Overall non-scaffold atom effects on ${acol}</div>
    <div class="xsub">Mean Δ ${acol} across all MMP pairs where each non-scaffold atom type changes</div>
    ${aeH}
  </div>
  <div class="xcard">
    <div class="xtitle">Per-molecule XAI — atom-level activity drivers</div>
    <div class="xsub">For each molecule: which non-scaffold atom changes correlate with activity gain/loss across all pairs it participates in</div>
    <div class="mol-xai-grid">${molH}</div>
  </div>
  <div class="xcard">
    <div class="xtitle">Activity cliffs (Δatoms≤2, |Δ${acol}|≥0.8)</div>
    <div class="xsub">Minimal structural change, large activity jump</div>
    ${cliffH}
  </div>`;
}

function toast(msg,col='blue'){
  const t=document.getElementById('toast');t.textContent=msg;
  t.style.color=col==='red'?'#822727':'#2b6cb0';
  t.classList.add('on');clearTimeout(t._t);t._t=setTimeout(()=>t.classList.remove('on'),2800);
}
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML, rdkit_ok=RDKIT_OK)

@app.route("/upload", methods=["POST"])
def upload():
    global _session_df
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    content = f.read().decode("utf-8", errors="replace")
    try:
        _session_df = load_df(content)
        return jsonify({"columns": _session_df.columns.tolist(), "rows": len(_session_df)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/analyze", methods=["POST"])
def analyze():
    global _session_df
    if _session_df is None:
        return jsonify({"error": "No data loaded. Upload a file first."}), 400
    data = request.get_json()
    smiles_col   = data.get("smiles_col", "")
    activity_col = data.get("activity_col", "")
    max_diff     = int(data.get("max_diff", 3))
    sort_by      = data.get("sort_by", "delta")
    if smiles_col not in _session_df.columns:
        return jsonify({"error": f"Column '{smiles_col}' not found"}), 400
    if activity_col not in _session_df.columns:
        return jsonify({"error": f"Column '{activity_col}' not found"}), 400
    try:
        engine = SAREngine(df=_session_df, smiles_col=smiles_col,
                           activity_col=activity_col, max_atom_diff=max_diff)
        engine.build_pairs(show_progress=False)
        report = engine.full_report(sort_by=sort_by)
        report["activity_col"] = activity_col
        return jsonify(report)
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    print(f"\n  SARxplain v5  |  RDKit: {'✓' if RDKIT_OK else '✗ fallback'}")
    print(f"  Open: http://localhost:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=args.debug)
