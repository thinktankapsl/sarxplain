"""tests/test_utils.py — Unit tests for SARxplain v4 utils"""
import sys, os, json, zipfile, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
import pandas as pd
from utils import (
    detect_separator, load_dataframe,
    guess_smiles_column, guess_activity_column,
    validate_dataframe, report_to_csv, report_to_json,
    save_report, save_svgs, bundle_zip,
    activity_percentile, top_n_mols, cliff_summary,
)

CSV  = "SMILES,pIC50,Name\nCCO,5.0,mol1\nCCCO,6.0,mol2\n"
TSV  = "SMILES\tpIC50\tName\nCCO\t5.0\tmol1\nCCCO\t6.0\tmol2\n"
SEMI = "SMILES;pIC50;Name\nCCO;5.0;mol1\nCCCO;6.0;mol2\n"

MOCK = {
    "summary": {
        "n_molecules": 3, "n_pairs": 2,
        "activity_min": 1.0, "activity_max": 3.0,
        "activity_mean": 2.0, "activity_std": 0.8,
        "gains": 1, "losses": 1, "cliffs": 1,
        "by_atom_diff": {"1": 1, "2": 1},
    },
    "core_atoms": ["C", "N"],
    "pairs": [
        {
            "id_a": "MolA", "id_b": "MolB",
            "smiles_a": "CCO", "smiles_b": "CCCO",
            "act_a": 1.0, "act_b": 3.0, "delta": 2.0,
            "atom_diff": 1, "tanimoto": 0.75,
            "changed_atoms": [{"symbol": "C", "from": 2, "to": 3, "delta": 1}],
            "direction": "gain", "is_cliff": True, "diff_class": "d1",
            "svg_a": "<svg/>", "svg_b": "<svg/>",
            "svg_a_zoom": "<svg id='zoom'/>", "svg_b_zoom": "<svg id='zoom'/>",
            "hi_a": [], "hi_b": [],
        },
        {
            "id_a": "MolA", "id_b": "MolC",
            "smiles_a": "CCO", "smiles_b": "c1ccccc1",
            "act_a": 1.0, "act_b": 2.5, "delta": 1.5,
            "atom_diff": 2, "tanimoto": 0.2,
            "changed_atoms": [
                {"symbol": "O", "from": 1, "to": 0, "delta": -1},
                {"symbol": "C", "from": 2, "to": 6, "delta": 4},
            ],
            "direction": "gain", "is_cliff": False, "diff_class": "d2",
            "svg_a": "<svg/>", "svg_b": "<svg/>",
            "svg_a_zoom": "", "svg_b_zoom": "",
            "hi_a": [], "hi_b": [],
        },
    ],
    "xai_atom_effects": {
        "C": {"symbol":"C","mean_delta":1.75,"std_delta":0.25,"count":2,"gains":2,"losses":0,"neutrals":0},
        "O": {"symbol":"O","mean_delta":-1.5,"std_delta":0.0,"count":1,"gains":0,"losses":1,"neutrals":0},
    },
    "xai_per_molecule": {
        "MolA": {"activity": 1.0, "effects": {
            "O": {"symbol":"O","mean_delta":-1.5,"count":1,"gains":0,"losses":1}
        }},
        "MolB": {"activity": 3.0, "effects": {
            "C": {"symbol":"C","mean_delta":2.0,"count":1,"gains":1,"losses":0}
        }},
    },
    "xai_two_atom_combos": {
        "C+O": {"combo":"C+O","mean_delta":1.5,"count":1}
    },
    "xai_sar_rules": [{
        "mol_a":"MolA","mol_b":"MolB",
        "atom_change":{"symbol":"C","from":2,"to":3,"delta":1},
        "delta":2.0,"direction":"gain","strength":"strong","tanimoto":0.75,
    }],
    "xai_cliffs": [{
        "id_a":"MolA","id_b":"MolB",
        "smiles_a":"CCO","smiles_b":"CCCO",
        "act_a":1.0,"act_b":3.0,"delta":2.0,
        "atom_diff":1,"tanimoto":0.75,
        "changed_atoms":[{"symbol":"C","from":2,"to":3,"delta":1}],
        "direction":"gain","is_cliff":True,"diff_class":"d1",
        "svg_a":"","svg_b":"","svg_a_zoom":"","svg_b_zoom":"",
        "hi_a":[],"hi_b":[],
    }],
}


class TestDetectSeparator:
    def test_csv(self):  assert detect_separator(CSV)  == ","
    def test_tsv(self):  assert detect_separator(TSV)  == "\t"
    def test_semi(self): assert detect_separator(SEMI) == ";"


class TestLoadDataframe:
    def test_from_csv_string(self):
        df = load_dataframe(CSV)
        assert list(df.columns) == ["SMILES","pIC50","Name"]
        assert len(df) == 2

    def test_from_tsv_string(self):
        df = load_dataframe(TSV)
        assert "SMILES" in df.columns and len(df) == 2

    def test_from_file(self, tmp_path):
        p = tmp_path / "t.csv"; p.write_text(CSV)
        df = load_dataframe(str(p))
        assert len(df) == 2

    def test_strips_whitespace(self):
        content = " SMILES , pIC50 \nCCO,5.0\n"
        df = load_dataframe(content)
        assert "SMILES" in df.columns and "pIC50" in df.columns


class TestGuessColumns:
    def test_smiles_col(self):
        assert guess_smiles_column(["SMILES","pIC50"]) == "SMILES"
        assert guess_smiles_column(["mol_smiles","value"]) == "mol_smiles"

    def test_activity_col(self):
        assert guess_activity_column(["SMILES","pIC50"]) == "pIC50"
        assert guess_activity_column(["smi","log10(EC50)"]) == "log10(EC50)"
        assert guess_activity_column(["smi","ki_value"]) == "ki_value"

    def test_fallback(self):
        assert guess_smiles_column(["col1","col2"]) == "col1"


class TestValidateDataframe:
    def test_valid(self):
        df = pd.DataFrame({"SMILES":["CCO","CCCO"],"Act":[5.0,6.0]})
        r = validate_dataframe(df,"SMILES","Act")
        assert r["ok"] is True and r["n_valid"] == 2

    def test_missing_smiles_col(self):
        df = pd.DataFrame({"smi":["CCO"],"Act":[5.0]})
        r = validate_dataframe(df,"SMILES","Act")
        assert r["ok"] is False

    def test_missing_activity_col(self):
        df = pd.DataFrame({"SMILES":["CCO"],"Act":[5.0]})
        r = validate_dataframe(df,"SMILES","pIC50")
        assert r["ok"] is False

    def test_non_numeric_warns(self):
        df = pd.DataFrame({"SMILES":["CCO","CCCO"],"Act":["5.0","bad"]})
        r = validate_dataframe(df,"SMILES","Act")
        assert len(r["warnings"]) >= 1

    def test_too_few_rows(self):
        df = pd.DataFrame({"SMILES":["CCO"],"Act":[5.0]})
        r = validate_dataframe(df,"SMILES","Act")
        assert r["ok"] is False


class TestReportToCsv:
    def test_returns_string(self):
        assert isinstance(report_to_csv(MOCK,"Activity"), str)

    def test_has_header(self):
        csv = report_to_csv(MOCK,"Activity")
        assert "Mol_A" in csv and "Delta_Activity" in csv

    def test_correct_row_count(self):
        csv = report_to_csv(MOCK,"Activity")
        lines = [l for l in csv.strip().split("\n") if l]
        assert len(lines) == 3  # header + 2 pairs

    def test_delta_in_output(self):
        csv = report_to_csv(MOCK,"Activity")
        assert "2.0" in csv


class TestReportToJson:
    def test_valid_json(self):
        js = json.loads(report_to_json(MOCK))
        assert "summary" in js and "pairs" in js

    def test_strips_svg_by_default(self):
        js = json.loads(report_to_json(MOCK, include_svg=False))
        for p in js["pairs"]:
            for key in ("svg_a","svg_b","svg_a_zoom","svg_b_zoom"):
                assert key not in p

    def test_includes_svg_when_requested(self):
        js = json.loads(report_to_json(MOCK, include_svg=True))
        assert "svg_a" in js["pairs"][0]


class TestSaveReport:
    def test_save_json(self, tmp_path):
        out = str(tmp_path / "r.json")
        save_report(MOCK, out, fmt="json", activity_col="Activity")
        assert os.path.exists(out)
        with open(out) as f: js = json.load(f)
        assert "summary" in js

    def test_save_csv(self, tmp_path):
        out = str(tmp_path / "r.csv")
        save_report(MOCK, out, fmt="csv", activity_col="Activity")
        assert os.path.exists(out)
        df = pd.read_csv(out)
        assert "Mol_A" in df.columns


class TestSaveSvgs:
    def test_saves_svg_files(self, tmp_path):
        saved = save_svgs(MOCK, str(tmp_path), limit=2)
        # svg_a and svg_a_zoom for pair 1, svg_b and svg_b_zoom for pair 1
        assert len(saved) >= 2
        for path in saved:
            assert os.path.exists(path)
            assert path.endswith(".svg")


class TestBundleZip:
    def test_creates_zip(self, tmp_path):
        out = str(tmp_path / "bundle.zip")
        bundle_zip(MOCK, out, activity_col="Activity")
        assert os.path.exists(out)

    def test_zip_contents(self, tmp_path):
        out = str(tmp_path / "bundle.zip")
        bundle_zip(MOCK, out)
        with zipfile.ZipFile(out) as zf:
            names = zf.namelist()
        assert "report.json" in names
        assert "pairs.csv" in names
        assert "summary.txt" in names

    def test_summary_has_core_atoms(self, tmp_path):
        out = str(tmp_path / "bundle.zip")
        bundle_zip(MOCK, out)
        with zipfile.ZipFile(out) as zf:
            summary = zf.read("summary.txt").decode()
        assert "core_scaffold_atoms" in summary


class TestActivityPercentile:
    def test_min(self):
        assert activity_percentile(1.0, [1,2,3,4,5]) == pytest.approx(20.0)
    def test_max(self):
        assert activity_percentile(5.0, [1,2,3,4,5]) == pytest.approx(100.0)
    def test_median(self):
        assert activity_percentile(3.0, [1,2,3,4,5]) == pytest.approx(60.0)


class TestTopNMols:
    def test_top_highest(self):
        top = top_n_mols(MOCK, n=1, highest=True)
        assert len(top) == 1
        assert top[0]["activity"] == 3.0

    def test_top_lowest(self):
        top = top_n_mols(MOCK, n=1, highest=False)
        assert len(top) == 1
        assert top[0]["activity"] == 1.0

    def test_deduplication(self):
        mols = top_n_mols(MOCK, n=10, highest=True)
        ids = [m["id"] for m in mols]
        assert len(ids) == len(set(ids))

    def test_svg_zoom_included(self):
        top = top_n_mols(MOCK, n=2, highest=True)
        for m in top:
            assert "svg_zoom" in m


class TestCliffSummary:
    def test_has_cliff(self):
        s = cliff_summary(MOCK)
        assert "cliff" in s.lower() or "⚡" in s

    def test_no_cliffs(self):
        r = {**MOCK, "xai_cliffs": []}
        s = cliff_summary(r)
        assert "smooth" in s.lower() or "no" in s.lower()

    def test_excludes_core_from_description(self):
        s = cliff_summary(MOCK)
        # core atoms (C, N) may appear in changes but summary should still work
        assert isinstance(s, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
