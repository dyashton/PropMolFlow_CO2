#!/usr/bin/env python3
"""Recompute absolute REF_STATS / _BASE_RANGES for apol, TopoPSA, basicity.

Prints Python snippets to paste into propmolflow/objectives/co2/scoring.py.
Uses the same hard gate as scripts/build_co2_large_corpus.py.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from mordred import Calculator
from mordred.EState import AtomTypeEState
from mordred.Polarizability import APol
from mordred.TopoPSA import TopoPSA
from rdkit import Chem
from rdkit.Chem import Descriptors

from propmolflow.objectives.co2.helpers import count_amine_n
from propmolflow.objectives.co2.scoring import pad_range

_ALLOWED = frozenset({"C", "H", "N", "O", "F", "Cl", "Br", "I", "S"})
MW_LO, MW_HI = 100.0, 350.0


def _safe(x) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else 0.0
    except Exception:
        return 0.0


def load_smiles(path: Path, max_mols: int | None) -> list[str]:
    if path.suffix.lower() == ".csv":
        import pandas as pd

        df = pd.read_csv(path)
        col = next(
            (c for c in df.columns if c.lower() in ("smiles", "smi", "canonical_smiles")),
            None,
        )
        if col is None:
            raise ValueError(f"No SMILES column in {path}")
        raw = [str(x) for x in df[col].tolist()]
    else:
        raw = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.upper().startswith("SMILES"):
                continue
            raw.append(line.split()[0].split(",")[0])

    out: list[str] = []
    seen: set[str] = set()
    for smi in raw:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol, canonical=True)
        if can in seen:
            continue
        seen.add(can)
        out.append(can)
        if max_mols is not None and len(out) >= max_mols:
            break
    return out


def passes_gate(mol: Chem.Mol, *, min_amines: int, max_heavy: int) -> bool:
    if Chem.GetFormalCharge(mol) != 0:
        return False
    if any(a.GetSymbol() not in _ALLOWED for a in mol.GetAtoms()):
        return False
    mw = float(Descriptors.MolWt(mol))
    if mw < MW_LO or mw > MW_HI:
        return False
    if mol.GetNumHeavyAtoms() > max_heavy:
        return False
    if int(count_amine_n(mol)) < min_amines:
        return False
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smiles", type=Path, required=True)
    p.add_argument("--min-amines", type=int, default=1)
    p.add_argument("--max-heavy", type=int, default=35)
    p.add_argument("--max-mols", type=int, default=None)
    p.add_argument("--sample", type=int, default=20000, help="Cap gated mols for speed")
    args = p.parse_args()

    smiles = load_smiles(args.smiles, args.max_mols)
    calc = Calculator(
        [
            APol(),
            TopoPSA(),
            AtomTypeEState("sum", "aaN"),
            AtomTypeEState("sum", "dNH"),
            AtomTypeEState("sum", "sNH2"),
            AtomTypeEState("sum", "ssNH"),
            AtomTypeEState("sum", "sOH"),
        ],
        ignore_3D=True,
    )

    apol_v: list[float] = []
    tpsa_v: list[float] = []
    bas_v: list[float] = []

    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not passes_gate(
            mol, min_amines=args.min_amines, max_heavy=args.max_heavy
        ):
            continue
        res = calc(mol)
        apol_v.append(_safe(res["apol"]))
        tpsa_v.append(_safe(res["TopoPSA(NO)"]))
        bas_v.append(
            _safe(res["SaaN"])
            + _safe(res["SdNH"])
            + _safe(res["SsNH2"])
            + _safe(res["SssNH"])
            + _safe(res["SsOH"])
        )
        if len(apol_v) >= args.sample:
            break

    if len(apol_v) < 100:
        raise SystemExit(f"Too few gated mols: {len(apol_v)}")

    def stats(arr: list[float]) -> tuple[float, float, float, float]:
        a = np.asarray(arr, dtype=np.float64)
        return (
            float(a.mean()),
            float(a.std(ddof=0)),
            float(np.quantile(a, 0.10)),
            float(np.quantile(a, 0.90)),
        )

    print(f"n_gated_scored={len(apol_v)}")
    keys = [
        ("apol", apol_v),
        ("TopoPSA", tpsa_v),
        ("basicity", bas_v),
    ]
    print("\n# Paste into scoring.py REF_STATS / _BASE_RANGES:\n")
    print("_BASE_RANGES updates (p10/p90):")
    for name, vals in keys:
        mu, sigma, lo, hi = stats(vals)
        print(f'    "{name}": ({lo:.6g}, {hi:.6g}),  # pad_range applied below')
    print("\nREF_STATS:")
    for name, vals in keys:
        mu, sigma, lo, hi = stats(vals)
        print(f'    "{name}": ({mu:.6g}, {sigma:.6g}),')
    print("\nAfter pad_range:")
    for name, vals in keys:
        _mu, _sigma, lo, hi = stats(vals)
        plo, phi = pad_range(lo, hi)
        print(f'    "{name}": ({plo:.6g}, {phi:.6g}),')


if __name__ == "__main__":
    main()
