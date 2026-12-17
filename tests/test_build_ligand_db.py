"""Offline tests for scripts/build_ligand_db.py (the ligand-library builder)."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_ligand_db as b  # noqa: E402
from trackmypdb import extraction as ex  # noqa: E402
from trackmypdb.ligand_db import load_ligand_db  # noqa: E402


@pytest.fixture
def stub(monkeypatch, fake_api):
    monkeypatch.setattr(ex, "get_session", lambda: fake_api)
    return fake_api


def test_builds_a_clean_library(tmp_path, stub):
    out = tmp_path / "lib.csv"
    assert b.main(["--pdb-ids", "1ABC", "2XYZ", "-o", str(out)]) == 0

    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(df.columns) == b.CSV_COLUMNS
    # water, sulfate and the polymer component MSE are excluded; GSH has no
    # SMILES here (its lookup fails and the local fallback is off), so it is
    # dropped too, leaving only the real ligand.
    assert set(df.Heteroatom_Code) == {"BRL"}
    assert df.iloc[0].Chemical_Name == "ROSIGLITAZONE"
    assert df.iloc[0].Status == "NON-POLYMER"
    # the result must load through the library's own loader
    assert "Component_Type" in load_ligand_db(out).columns


def test_writes_provenance_metadata(tmp_path, stub):
    out = tmp_path / "lib.csv"
    b.main(["--pdb-ids", "1ABC", "-o", str(out)])
    meta = json.loads((tmp_path / "lib.meta.json").read_text())
    assert meta["trackmypdb_version"]
    assert meta["built"].endswith("UTC")
    assert meta["structures_requested"] == 1
    assert meta["filters"]["solvent_ions_buffers_excluded"] is True
    assert "RCSB PDB coordinate files (mmCIF)" in meta["sources"]


def test_keep_all_and_keep_solvent(tmp_path, stub):
    out = tmp_path / "lib.csv"
    b.main(["--pdb-ids", "1ABC", "-o", str(out), "--keep-all", "--keep-solvent"])
    codes = set(pd.read_csv(out, dtype=str, keep_default_na=False).Heteroatom_Code)
    assert {"HOH", "SO4", "MSE", "BRL"} <= codes


def test_merge_keeps_existing_rows_and_cleans_on_request(tmp_path, stub):
    out = tmp_path / "lib.csv"
    pd.DataFrame([
        {"PDB_ID": "9OLD", "Heteroatom_Code": "AAA", "SMILES": "CCO",
         "Chemical_Name": "ETHANOL", "Formula": "C2 H6 O", "Status": "non-polymer"},
        {"PDB_ID": "9JNK", "Heteroatom_Code": "ZZZ", "SMILES": "",
         "Chemical_Name": "", "Formula": "", "Status": ""},
    ], columns=b.CSV_COLUMNS).to_csv(out, index=False)

    b.main(["--pdb-ids", "1ABC", "-o", str(out), "--merge"])
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert set(df.Heteroatom_Code) == {"AAA", "ZZZ", "BRL"}  # existing rows kept as they were

    b.main(["--pdb-ids", "1ABC", "-o", str(out), "--merge", "--clean-existing"])
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert "ZZZ" not in set(df.Heteroatom_Code)              # row without SMILES removed
    assert {"AAA", "BRL"} <= set(df.Heteroatom_Code)
    assert not df.duplicated(["PDB_ID", "Heteroatom_Code"]).any()


def test_reads_pdb_ids_from_a_csv_column(tmp_path, stub):
    src = tmp_path / "kinases.csv"
    pd.DataFrame({"Kinase_PDB_ID": ["1abc", "1ABC", "2xyz"],
                  "Ligand_Name": ["x", "x", "y"]}).to_csv(src, index=False)
    out = tmp_path / "lib.csv"
    assert b.main(["--pdb-csv", str(src), "--column", "Kinase_PDB_ID", "-o", str(out)]) == 0
    assert json.loads((tmp_path / "lib.meta.json").read_text())["structures_requested"] == 2


def test_csv_column_is_guessed_when_unambiguous(tmp_path):
    src = tmp_path / "k.csv"
    pd.DataFrame({"Kinase_PDB_ID": ["1ABC"], "Ligand_Name": ["x"]}).to_csv(src, index=False)
    assert b.pdb_ids_from_csv(src, None) == ["1ABC"]


def test_requires_an_input():
    with pytest.raises(SystemExit):
        b.main([])
