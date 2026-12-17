#!/usr/bin/env python3
"""
Rebuild or extend the bundled ligand library (``trackmypdb/data/pdb_ligands.csv``).

The library is built from the PDB itself: every structure is downloaded, its
HETATM components are read from the coordinates, and each distinct chemical
component code is resolved once through the RCSB Chemical Component Dictionary.
Nothing is copied from third-party compound collections, so every row has the
same provenance and the build can be repeated.

The structures to cover are given as PDB IDs (a plain list, or a column of a
CSV such as a kinase-inhibitor list) and/or as UniProt accessions.

Examples
--------
Extend the library with the PDB entries named in a CSV column::

    python scripts/build_ligand_db.py --pdb-csv pkidb_kinases_ligands.csv \
        --column Kinase_PDB_ID --merge

Rebuild from scratch for a set of proteins::

    python scripts/build_ligand_db.py --uniprot P00519 P37231 --output new.csv

A sidecar ``<output>.meta.json`` records the build date, the inputs and the
counts, so a paper can state exactly which build it used.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trackmypdb import __version__                                    # noqa: E402
from trackmypdb.extraction import EXCLUDED_CODES, HeteroatomExtractor  # noqa: E402
from trackmypdb.ligand_db import default_db_path                      # noqa: E402

log = logging.getLogger("build_ligand_db")

#: Column order of the bundled CSV. ``Status`` holds the chemical-component
#: type; ``load_ligand_db`` reads it as ``Component_Type``.
CSV_COLUMNS = ["PDB_ID", "Heteroatom_Code", "SMILES", "Chemical_Name", "Formula", "Status"]


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #

def pdb_ids_from_csv(path: Path, column: str | None) -> list[str]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if column is None:
        candidates = [c for c in df.columns if "pdb" in c.lower()]
        if len(candidates) != 1:
            raise SystemExit(f"Pass --column; {path.name} has columns: {', '.join(df.columns)}")
        column = candidates[0]
    if column not in df.columns:
        raise SystemExit(f"No column {column!r} in {path.name}: {', '.join(df.columns)}")
    return [v.strip().upper() for v in df[column] if v and v.strip()]


def pdb_ids_from_text(path: Path) -> list[str]:
    text = path.read_text()
    return [t.strip().upper() for t in text.replace(",", " ").split() if t.strip()]


def collect_pdb_ids(args, extractor: HeteroatomExtractor) -> list[str]:
    ids: list[str] = []
    if args.pdb_csv:
        ids += pdb_ids_from_csv(Path(args.pdb_csv), args.column)
    if args.pdb_list:
        ids += pdb_ids_from_text(Path(args.pdb_list))
    if args.pdb_ids:
        ids += [p.upper() for p in args.pdb_ids]
    for acc in args.uniprot or []:
        try:
            mapped = extractor.get_pdbs_for_uniprot(acc)
        except Exception as exc:                                       # noqa: BLE001
            log.warning("UniProt %s: %s", acc, exc)
            mapped = []
        log.info("UniProt %s -> %d structures", acc, len(mapped))
        ids += mapped
    ids = [p for p in ids if len(p) == 4 and p.isalnum()]
    return list(dict.fromkeys(ids))


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #

def fetch_structures(extractor: HeteroatomExtractor, pdb_ids: list[str]
                     ) -> tuple[dict[str, set[str]], list[str]]:
    """Download each structure and return {PDB_ID: {component codes}} and failures."""
    found: dict[str, set[str]] = {}
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=extractor.workers) as pool:
        futures = {pool.submit(extractor.fetch_structure_hets, p): p for p in pdb_ids}
        for n, fut in enumerate(as_completed(futures), 1):
            pdb = futures[fut]
            try:
                found[pdb] = set(fut.result())
            except Exception as exc:                                   # noqa: BLE001
                log.warning("could not read %s: %s", pdb, exc)
                failed.append(pdb)
            if n % 25 == 0 or n == len(pdb_ids):
                print(f"\r  structures {n}/{len(pdb_ids)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return found, failed


def resolve_codes(extractor: HeteroatomExtractor, codes: list[str]) -> dict:
    infos = {}
    with ThreadPoolExecutor(max_workers=extractor.workers) as pool:
        futures = {pool.submit(extractor.lookup_ligand, c): c for c in codes}
        for n, fut in enumerate(as_completed(futures), 1):
            infos[futures[fut]] = fut.result()
            if n % 25 == 0 or n == len(codes):
                print(f"\r  ligands {n}/{len(codes)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return infos


def build_rows(found: dict[str, set[str]], infos: dict, keep_all: bool) -> pd.DataFrame:
    rows = []
    for pdb, codes in sorted(found.items()):
        for code in sorted(codes):
            info = infos.get(code)
            if info is None:
                continue
            if not keep_all and (not info.smiles or info.is_polymer_component):
                continue
            rows.append({"PDB_ID": pdb, "Heteroatom_Code": code, "SMILES": info.smiles,
                         "Chemical_Name": info.name, "Formula": info.formula,
                         "Status": info.component_type})
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def merge(existing: pd.DataFrame, new: pd.DataFrame, prefer_new: bool) -> pd.DataFrame:
    """Combine two tables on (PDB_ID, Heteroatom_Code)."""
    frames = [new, existing] if prefer_new else [existing, new]
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(["PDB_ID", "Heteroatom_Code"], keep="first")
    return out.sort_values(["PDB_ID", "Heteroatom_Code"], kind="mergesort").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("structures to cover")
    src.add_argument("--pdb-csv", help="CSV file containing a column of PDB IDs")
    src.add_argument("--column", help="name of that column (guessed if omitted)")
    src.add_argument("--pdb-list", help="text file of whitespace/comma separated PDB IDs")
    src.add_argument("--pdb-ids", nargs="+", help="PDB IDs given directly")
    src.add_argument("--uniprot", nargs="+", help="UniProt accessions to expand to structures")

    out = p.add_argument_group("output")
    out.add_argument("-o", "--output", help="output CSV (default: the bundled library)")
    out.add_argument("--merge", action="store_true",
                     help="keep the rows already in the library and add the new ones")
    out.add_argument("--prefer-new", action="store_true",
                     help="with --merge, let freshly fetched rows win over existing ones")
    out.add_argument("--clean-existing", action="store_true",
                     help="with --merge, also drop existing rows that have no SMILES or are "
                          "water/ions/buffers/polymer components")
    out.add_argument("--keep-all", action="store_true",
                     help="keep components without SMILES and polymer-linking residues")
    out.add_argument("--keep-solvent", action="store_true",
                     help="keep water, ions, buffers and cryo-protectants")
    out.add_argument("--workers", type=int, default=6, help="parallel requests (default 6)")
    out.add_argument("--limit", type=int, help="only process the first N structures (for a test run)")
    out.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    if not any([args.pdb_csv, args.pdb_list, args.pdb_ids, args.uniprot]):
        p.error("give at least one of --pdb-csv, --pdb-list, --pdb-ids, --uniprot")

    excluded = frozenset() if args.keep_solvent else EXCLUDED_CODES
    extractor = HeteroatomExtractor(workers=args.workers, use_local_db=False,
                                    exclude_codes=excluded,
                                    exclude_polymer_components=not args.keep_all)
    started = time.time()

    pdb_ids = collect_pdb_ids(args, extractor)
    if args.limit:
        pdb_ids = pdb_ids[:args.limit]
    if not pdb_ids:
        raise SystemExit("No valid PDB IDs found in the inputs.")
    print(f"Structures to read: {len(pdb_ids)}", file=sys.stderr)

    found, failed = fetch_structures(extractor, pdb_ids)
    codes = sorted({c for cs in found.values() for c in cs if c.upper() not in excluded})
    print(f"Distinct component codes: {len(codes)}", file=sys.stderr)
    infos = resolve_codes(extractor, codes)

    new = build_rows(found, infos, keep_all=args.keep_all)
    target = Path(args.output) if args.output else default_db_path()

    existing = pd.DataFrame(columns=CSV_COLUMNS)
    if args.merge and target.exists():
        existing = pd.read_csv(target, dtype=str, keep_default_na=False)
        for col in CSV_COLUMNS:
            if col not in existing.columns:
                existing[col] = ""
        existing = existing[CSV_COLUMNS]
        before = len(existing)
        if args.clean_existing:
            keep = (existing.SMILES.str.strip() != "")
            keep &= ~existing.Heteroatom_Code.str.upper().isin(excluded)
            keep &= ~existing.Status.str.upper().str.contains(
                "PEPTIDE LINKING|PEPTIDE-LIKE|RNA LINKING|DNA LINKING", na=False)
            existing = existing[keep]
            print(f"Cleaned existing rows: {before} -> {len(existing)}", file=sys.stderr)

    final = merge(existing, new, prefer_new=args.prefer_new) if args.merge else new
    target.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(target, index=False)

    meta = {
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "trackmypdb_version": __version__,
        "sources": ["RCSB PDB coordinate files (mmCIF)",
                    "RCSB Chemical Component Dictionary"],
        "structures_requested": len(pdb_ids),
        "structures_failed": sorted(failed),
        "rows": int(len(final)),
        "pdb_entries": int(final.PDB_ID.nunique()),
        "distinct_ligands": int(final.Heteroatom_Code.nunique()),
        "rows_added_this_build": int(len(final) - len(existing)) if args.merge else int(len(final)),
        "filters": {
            "solvent_ions_buffers_excluded": not args.keep_solvent,
            "polymer_components_excluded": not args.keep_all,
            "rows_without_smiles_excluded": not args.keep_all,
        },
        "inputs": {k: v for k, v in
                   [("pdb_csv", args.pdb_csv), ("column", args.column),
                    ("pdb_list", args.pdb_list), ("uniprot", args.uniprot)] if v},
        "build_seconds": round(time.time() - started, 1),
    }
    meta_path = target.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"\nWrote {target} - {meta['rows']:,} rows, {meta['pdb_entries']:,} PDB entries, "
          f"{meta['distinct_ligands']:,} distinct ligands", file=sys.stderr)
    if failed:
        print(f"{len(failed)} structure(s) could not be read: {', '.join(failed[:10])}"
              + (" ..." if len(failed) > 10 else ""), file=sys.stderr)
    print(f"Provenance written to {meta_path.name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
