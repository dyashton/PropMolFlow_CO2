#!/usr/bin/env python3
"""Canonicalize pasted DFT SMILES/EInt into results/dft_benchmark_full.csv."""
from __future__ import annotations

import csv
from pathlib import Path

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "dft_benchmark_full_raw.tsv"
OUT = ROOT / "results" / "dft_benchmark_full.csv"
FAIL = ROOT / "results" / "xtb_ie" / "bench_parse_failures.csv"


def canon(smi: str) -> str | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return Chem.MolToSmiles(m)


def main() -> None:
    FAIL.parent.mkdir(parents=True, exist_ok=True)
    best: dict[str, tuple[str, float]] = {}
    failures: list[dict] = []
    n_raw = 0
    with RAW.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("SMILES"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                failures.append(
                    {"smiles": line, "dft_eint_kcal_mol": "", "reason": "bad_row"}
                )
                continue
            smi, e_raw = parts
            n_raw += 1
            try:
                e = float(e_raw)
            except ValueError:
                failures.append(
                    {"smiles": smi, "dft_eint_kcal_mol": e_raw, "reason": "bad_energy"}
                )
                continue
            c = canon(smi)
            if c is None:
                failures.append(
                    {
                        "smiles": smi,
                        "dft_eint_kcal_mol": e,
                        "reason": "rdkit_parse",
                    }
                )
                continue
            if c not in best or e < best[c][1]:
                best[c] = (smi, e)

    rows = sorted(
        (
            {
                "smiles": c,
                "input_smiles": src,
                "dft_eint_kcal_mol": e,
            }
            for c, (src, e) in best.items()
        ),
        key=lambda r: r["dft_eint_kcal_mol"],
    )
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["smiles", "input_smiles", "dft_eint_kcal_mol"]
        )
        w.writeheader()
        w.writerows(rows)
    with FAIL.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["smiles", "dft_eint_kcal_mol", "reason"]
        )
        w.writeheader()
        w.writerows(failures)
    print(f"Raw rows: {n_raw}")
    print(f"Canonical unique: {len(rows)}")
    print(f"Parse failures: {len(failures)}")
    print(f"Best IE: {rows[0]['dft_eint_kcal_mol']}  {rows[0]['smiles']}")
    print(f"Wrote {OUT}")
    print(f"Wrote {FAIL}")


if __name__ == "__main__":
    main()
