#!/usr/bin/env python3
"""Rank xTB-scored analogs; write shortlist CSVs + 5x5 PNG. Not DFT."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--library",
        type=Path,
        default=ROOT / "results" / "xtb_ie" / "library_smiles.csv",
    )
    ap.add_argument(
        "--xtb",
        type=Path,
        default=ROOT / "results" / "xtb_ie" / "xtb_on_library.csv",
    )
    ap.add_argument(
        "--bench",
        type=Path,
        default=ROOT / "results" / "dft_benchmark_full.csv",
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "xtb_ie")
    ap.add_argument("--top-n", type=int, default=40)
    args = ap.parse_args()

    bench = set()
    with args.bench.open() as f:
        for row in csv.DictReader(f):
            bench.add(row["smiles"])

    lib = {}
    with args.library.open() as f:
        for row in csv.DictReader(f):
            lib[row["smiles"]] = row

    scored = []
    with args.xtb.open() as f:
        for row in csv.DictReader(f):
            if row.get("status") != "ok" or not row.get("xtb_eint_kcal_mol"):
                continue
            smi = row["smiles"]
            if smi in bench:
                continue
            meta = lib.get(smi, {})
            scored.append(
                {
                    "smiles": smi,
                    "xtb_eint_kcal_mol": float(row["xtb_eint_kcal_mol"]),
                    "n_poses": row.get("n_poses", ""),
                    "best_pose": row.get("best_pose", ""),
                    "origin": meta.get("origin", ""),
                    "mw": meta.get("mw", ""),
                    "motif_tags": meta.get("motif_tags", ""),
                    "in_benchmark": False,
                }
            )
    scored.sort(key=lambda r: r["xtb_eint_kcal_mol"])
    assert all(r["smiles"] not in bench for r in scored)
    for i, r in enumerate(scored, 1):
        r["rank"] = i

    fields = [
        "rank",
        "smiles",
        "xtb_eint_kcal_mol",
        "n_poses",
        "best_pose",
        "origin",
        "mw",
        "motif_tags",
        "in_benchmark",
    ]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    def write(path, rows):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fields})

    write(out / "candidates_full.csv", scored)
    with (out / "candidates_smiles.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["smiles"])
        w.writeheader()
        for r in scored:
            w.writerow({"smiles": r["smiles"]})
    top = scored[: args.top_n]
    write(out / "shortlist_top40.csv", top)

    top25 = scored[:25]
    mols = [Chem.MolFromSmiles(r["smiles"]) for r in top25]
    legends = [f"#{r['rank']} {r['xtb_eint_kcal_mol']:.1f}" for r in top25]
    img = Draw.MolsToGridImage(
        mols, molsPerRow=5, subImgSize=(320, 320), legends=legends
    )
    img.save(str(out / "shortlist_5x5.png"))
    print(f"Scored (bench-excluded): {len(scored)}")
    print(f"Top40 overlap with bench: 0")
    print("Top 5 xtb_eint:")
    for r in top[:5]:
        print(f"  #{r['rank']} {r['xtb_eint_kcal_mol']:.3f}  {r['smiles']}")


if __name__ == "__main__":
    main()
