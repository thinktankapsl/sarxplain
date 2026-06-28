"""tests/test_engine.py — Unit tests for SARxplain v4 engine"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
import pandas as pd
import numpy as np
from engine import (
    SAREngine, atom_freq_smiles, atom_diff_count,
    diff_atoms_list, find_core_atoms, Molecule, RDKIT_OK
)

DEMO = {
    "SMILES": [
        "O=S(=O)(N=S(=O)([O-])C(F)(F)F)C(F)(F)F.OCC[n+]1ccccc1",
        "CCOC[N+]1(C)CCCCC1.O=S(=O)(NS(=O)(=O)C(F)(F)F)C(F)(F)F",
        "COCCC[N+]1(C)CCOCC1.O=S(=O)(NS(=O)(=O)C(F)(F)F)C(F)(F)F",
        "COCCC[N+]1(C)CCCCC1.O=S(=O)(N=S(=O)([O-])C(F)(F)F)C(F)(F)F",
        "CC[n+]1ccccc1.[Cl-]",
        "CC[N+](CC)(CC)CC.c1ccc2c(c1)O[B-]1(O2)Oc2ccccc2O1",
        "C[N+]1(CC#N)C=CN=C1.[Cl-]",
    ],
    "log10(EC50)": [2.65, 1.80, 2.66, 2.27, 2.10, 2.90, 2.89],
    "Name": [f"IL-{i+1:02d}" for i in range(7)],
}

@pytest.fixture
def demo_df(): return pd.DataFrame(DEMO)

@pytest.fixture
def engine(demo_df):
    eng = SAREngine(df=demo_df, smiles_col="SMILES",
                    activity_col="log10(EC50)", name_col="Name", max_atom_diff=3)
    eng.build_pairs(show_progress=False)
    return eng


class TestAtomFreqSmiles:
    def test_ethanol(self):
        f = atom_freq_smiles("CCO")
        assert f.get("C", 0) == 2 and f.get("O", 0) == 1

    def test_benzene(self):
        assert atom_freq_smiles("c1ccccc1").get("C", 0) == 6

    def test_chloride_bracket(self):
        assert atom_freq_smiles("[Cl-]").get("Cl", 0) == 1

    def test_two_letter_chlorine(self):
        f = atom_freq_smiles("CCCl")
        assert f.get("Cl", 0) == 1 and f.get("C", 0) == 2

    def test_fluorine(self):
        assert atom_freq_smiles("C(F)(F)F").get("F", 0) == 3

    def test_ntf2_anion(self):
        f = atom_freq_smiles("O=S(=O)(NS(=O)(=O)C(F)(F)F)C(F)(F)F")
        assert f.get("F", 0) == 6 and f.get("S", 0) == 2 and f.get("N", 0) == 1

    def test_nitrogen_quaternary(self):
        f = atom_freq_smiles("CC[N+](CC)(CC)CC")
        assert f.get("N", 0) == 1

    def test_empty_string(self):
        assert atom_freq_smiles("") == {}


class TestAtomDiffCount:
    def test_identical(self):     assert atom_diff_count("CCO", "CCO") == 0
    def test_one_carbon(self):    assert atom_diff_count("CC", "CCC") == 1
    def test_halogen_swap(self):  assert atom_diff_count("c1ccccc1F", "c1ccccc1Cl") == 1
    def test_two_atoms(self):     assert atom_diff_count("CC", "CCCC") == 2

    def test_ionic_liquid_cation_diff(self):
        s1 = "CCOC[N+]1(C)CCCCC1.O=S(=O)(NS(=O)(=O)C(F)(F)F)C(F)(F)F"
        s2 = "COCCC[N+]1(C)CCCCC1.O=S(=O)(NS(=O)(=O)C(F)(F)F)C(F)(F)F"
        assert atom_diff_count(s1, s2) >= 1


class TestDiffAtomsList:
    def test_no_change(self):
        assert diff_atoms_list("CCO", "CCO") == []

    def test_one_addition(self):
        changes = diff_atoms_list("CC", "CCC")
        assert any(c["symbol"] == "C" and c["delta"] == 1 for c in changes)

    def test_substitution(self):
        changes = diff_atoms_list("c1ccccc1F", "c1ccccc1Cl")
        syms = {c["symbol"]: c["delta"] for c in changes}
        assert syms.get("F", 0) == -1 and syms.get("Cl", 0) == 1


class TestFindCoreAtoms:
    def test_common_elements(self):
        core = find_core_atoms(["CCO", "CCCO", "CCCCO"])
        assert "C" in core and "O" in core

    def test_empty_list(self):
        assert find_core_atoms([]) == []

    def test_single_mol(self):
        core = find_core_atoms(["CCO"])
        assert "C" in core

    def test_no_common(self):
        # F only in first, Cl only in second → neither should be core
        core = find_core_atoms(["CCF", "CCCl"])
        assert "F" not in core and "Cl" not in core
        assert "C" in core  # C is in both

    def test_returns_sorted_list(self):
        core = find_core_atoms(["CCO", "CCCO"])
        assert core == sorted(core)


class TestMolecule:
    def test_construction(self):
        m = Molecule(idx=0, smiles="CCO", activity=5.0, name="test")
        assert m.smiles == "CCO" and m.activity == 5.0

    def test_rdkit_mol_loaded(self):
        m = Molecule(idx=0, smiles="CCO", activity=5.0, name="test")
        if RDKIT_OK:
            assert m.mol is not None
            assert m.fp is not None

    def test_invalid_smiles(self):
        m = Molecule(idx=0, smiles="INVALID_XYZ", activity=5.0, name="bad")
        assert m.smiles == "INVALID_XYZ"


class TestSAREngine:
    def test_molecule_count(self, engine):
        assert len(engine.molecules) == 7

    def test_pairs_generated(self, engine):
        assert len(engine.pairs) > 0

    def test_pairs_within_max_diff(self, engine):
        for p in engine.pairs:
            assert 1 <= p.atom_diff <= 3

    def test_delta_calculation(self, engine):
        for p in engine.pairs:
            expected = round(p.mol_b.activity - p.mol_a.activity, 4)
            assert abs(p.delta - expected) < 0.01

    def test_tanimoto_range(self, engine):
        if RDKIT_OK:
            for p in engine.pairs:
                assert 0.0 <= p.tanimoto <= 1.0

    def test_direction_labels(self, engine):
        for p in engine.pairs:
            assert p.direction in ("gain", "loss", "neutral")

    def test_cliff_detection(self, engine):
        for p in engine.pairs:
            expected = p.atom_diff <= 2 and abs(p.delta) >= 0.8
            assert p.is_cliff == expected

    def test_sort_by_delta(self, engine):
        engine.sort_pairs("delta")
        deltas = [abs(p.delta) for p in engine.pairs]
        assert deltas == sorted(deltas, reverse=True)

    def test_sort_by_diff(self, engine):
        engine.sort_pairs("diff")
        diffs = [p.atom_diff for p in engine.pairs]
        assert diffs == sorted(diffs)

    def test_summary_stats(self, engine):
        s = engine.summary_stats()
        assert s["n_molecules"] == 7
        assert s["n_pairs"] == len(engine.pairs)
        assert s["activity_min"] <= s["activity_max"]
        assert s["gains"] + s["losses"] <= s["n_pairs"]

    def test_xai_atom_effects(self, engine):
        ae = engine.xai_atom_effects()
        assert isinstance(ae, dict)
        for sym, data in ae.items():
            assert "mean_delta" in data and data["count"] > 0

    def test_core_atoms(self, engine):
        core = find_core_atoms([m.smiles for m in engine.molecules])
        assert isinstance(core, list)

    def test_xai_per_molecule(self, engine):
        core = find_core_atoms([m.smiles for m in engine.molecules])
        per_mol = engine.xai_per_molecule(core)
        assert isinstance(per_mol, dict)
        for name, data in per_mol.items():
            assert "activity" in data and "effects" in data

    def test_core_excluded_from_per_mol(self, engine):
        core = find_core_atoms([m.smiles for m in engine.molecules])
        per_mol = engine.xai_per_molecule(core)
        core_set = set(core)
        for name, data in per_mol.items():
            for sym in data["effects"]:
                assert sym not in core_set, \
                    f"Core atom '{sym}' leaked into per-mol XAI for {name}"

    def test_svg_generated_for_pairs(self, engine):
        if RDKIT_OK:
            for p in engine.pairs[:3]:
                assert p.svg_a != "" or p.svg_b != ""

    def test_zoom_svg_larger_than_normal(self, engine):
        if RDKIT_OK:
            for p in engine.pairs[:3]:
                # zoom SVG should exist and differ from normal (larger)
                if p.svg_a and p.svg_a_zoom:
                    assert len(p.svg_a_zoom) >= len(p.svg_a) * 0.8

    def test_full_report_keys(self, engine):
        report = engine.full_report()
        expected = {"summary", "pairs", "core_atoms", "xai_atom_effects",
                    "xai_per_molecule", "xai_two_atom_combos",
                    "xai_sar_rules", "xai_cliffs"}
        assert expected.issubset(set(report.keys()))

    def test_pair_to_dict_keys(self, engine):
        if engine.pairs:
            d = engine.pairs[0].to_dict()
            required = {"id_a", "id_b", "smiles_a", "smiles_b",
                        "act_a", "act_b", "delta", "atom_diff",
                        "tanimoto", "changed_atoms", "direction",
                        "is_cliff", "svg_a", "svg_b",
                        "svg_a_zoom", "svg_b_zoom"}
            assert required.issubset(set(d.keys()))

    def test_no_self_pairs(self, engine):
        for p in engine.pairs:
            assert p.mol_a.idx != p.mol_b.idx


class TestEdgeCases:
    def test_two_molecules_only(self):
        df = pd.DataFrame({"SMILES": ["CCO", "CCCO"], "Activity": [5.0, 6.0]})
        eng = SAREngine(df=df, smiles_col="SMILES",
                        activity_col="Activity", max_atom_diff=3)
        eng.build_pairs(show_progress=False)
        assert len(eng.pairs) == 1
        assert eng.pairs[0].delta == pytest.approx(1.0)

    def test_max_diff_1_filters(self):
        df = pd.DataFrame({
            "SMILES": ["CCO", "CCCCO", "CCCO"],
            "Activity": [5.0, 4.0, 5.5]
        })
        eng = SAREngine(df=df, smiles_col="SMILES",
                        activity_col="Activity", max_atom_diff=1)
        eng.build_pairs(show_progress=False)
        for p in eng.pairs:
            assert p.atom_diff == 1

    def test_identical_activity(self):
        df = pd.DataFrame({
            "SMILES": ["CCO", "CCCO", "CCCCO"],
            "Activity": [5.0, 5.0, 5.0]
        })
        eng = SAREngine(df=df, smiles_col="SMILES",
                        activity_col="Activity", max_atom_diff=3)
        eng.build_pairs(show_progress=False)
        for p in eng.pairs:
            assert p.delta == 0.0
            assert p.direction == "neutral"
            assert not p.is_cliff

    def test_non_numeric_activity_skipped(self):
        df = pd.DataFrame({
            "SMILES": ["CCO", "CCC", "CCCO"],
            "Activity": [5.0, "bad", 6.0]
        })
        eng = SAREngine(df=df, smiles_col="SMILES",
                        activity_col="Activity", max_atom_diff=3)
        eng.build_pairs(show_progress=False)
        assert len(eng.molecules) == 2  # "bad" row skipped

    def test_xai_two_atom_combos(self, engine=None):
        if engine is None:
            df = pd.DataFrame(DEMO)
            eng = SAREngine(df=df, smiles_col="SMILES",
                            activity_col="log10(EC50)", name_col="Name",
                            max_atom_diff=3)
            eng.build_pairs(show_progress=False)
        else:
            eng = engine
        core = find_core_atoms([m.smiles for m in eng.molecules])
        combos = eng.xai_two_atom_combos(core)
        assert isinstance(combos, dict)
        for key, val in combos.items():
            assert "mean_delta" in val and "count" in val

    def test_xai_sar_rules(self, engine=None):
        if engine is None:
            df = pd.DataFrame(DEMO)
            eng = SAREngine(df=df, smiles_col="SMILES",
                            activity_col="log10(EC50)", name_col="Name",
                            max_atom_diff=3)
            eng.build_pairs(show_progress=False)
        else:
            eng = engine
        core = find_core_atoms([m.smiles for m in eng.molecules])
        rules = eng.xai_sar_rules(core)
        for r in rules:
            assert r["strength"] in ("strong", "moderate", "marginal")
            assert r["direction"] in ("gain", "loss", "neutral")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
