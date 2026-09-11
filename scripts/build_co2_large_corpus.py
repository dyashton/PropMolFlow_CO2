#!/usr/bin/env python3
"""Build GuacaMol-derived SDF+CSV labeled with the CO2 physchem heuristic.

Pipeline: SMILES → hard gate + MW window → ETKDG 3D → score → co2_large.sdf/csv

Scoring uses ``propmolflow.objectives.co2`` (no external MGW checkout).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

from propmolflow.objectives.co2 import CO2HeurScorer
from propmolflow.objectives.co2.helpers import count_amine_n

# Defaults match CO2 objective atom / MW windows.
_ALLOWED = frozenset({"C", "H", "N", "O", "F", "Cl", "Br", "I", "S"})
MW_LO, MW_HI = 100.0, 350.0


def load_smiles(path: Path, max_mols: int | None) -> list[str]:
    """Load SMILES from .smi/.txt (one per line) or CSV with a SMILES column."""
    text = path.read_text().splitlines()
    out: list[str] = []
    seen: set[str] = set()
    if path.suffix.lower() == ".csv":
        import pandas as pd

        df = pd.read_csv(path)
        col = None
        for c in df.columns:
            if c.lower() in ("smiles", "smi", "canonical_smiles"):
                col = c
                break
        if col is None:
            raise ValueError(f"No SMILES column in {path}")
        raw = [str(x) for x in df[col].tolist()]
    else:
        raw = []
        for line in text:
            line = line.strip()
            if not line or line.upper().startswith("SMILES"):
                continue
            raw.append(line.split()[0].split(",")[0])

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


def passes_hard_gate(mol: Chem.Mol, *, min_amines: int, max_heavy: int) -> bool:
    if Chem.GetFormalCharge(mol) != 0:
        return False
    if any(a.GetSymbol() not in _ALLOWED for a in mol.GetAtoms()):
        return False
    mw = float(Descriptors.MolWt(mol))
    if mw < MW_LO or mw > MW_HI:
        return False
    n_ha = mol.GetNumHeavyAtoms()
    if n_ha > max_heavy:
        return False
    if int(count_amine_n(mol)) < min_amines:
        return False
    return True


def embed_3d(mol: Chem.Mol, seed: int) -> Chem.Mol | None:
    """Return an explicit-H mol with one conformer, or None on failure."""
    m = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    rc = AllChem.EmbedMolecule(m, params)
    if rc != 0:
        rc = AllChem.EmbedMolecule(m, AllChem.ETKDG())
    if rc != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=200)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(m, maxIters=200)
        except Exception:
            pass
    return m


def score_batch(
    scorer: CO2HeurScorer, smiles: list[str]
) -> list[float | None]:
    """Per-mol co2_heur (physchem after penalties)."""
    out: list[float | None] = []
    for s in scorer.score_smiles_batch(smiles):
        if s != s:  # NaN
            out.append(None)
        else:
            out.append(float(s))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--smiles",
        type=Path,
        required=True,
        help="GuacaMol (or other) SMILES file: .smi/.txt/.csv",
    )
    p.add_argument(
        "--extra-smiles",
        type=Path,
        nargs="*",
        default=[],
        help="Optional extra SMILES files (e.g. AxelRolov) to union",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/co2_large_raw"),
        help="Writes co2_large.sdf and co2_large.csv here",
    )
    p.add_argument("--max-mols", type=int, default=None, help="Cap SMILES after dedupe")
    p.add_argument("--max-keep", type=int, default=None, help="Stop after this many scored 3D mols")
    p.add_argument("--min-amines", type=int, default=1, help="Hard min aliphatic amines")
    p.add_argument("--max-heavy", type=int, default=35, help="Max heavy atoms (GNN cost)")
    p.add_argument("--score-batch-size", type=int, default=64)
    p.add_argument("--include-pfc", action="store_true", help="Include PFC in co2_heur (slow)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    smiles = load_smiles(args.smiles, args.max_mols)
    for extra in args.extra_smiles:
        more = load_smiles(extra, None)
        seen = set(smiles)
        for s in more:
            if s not in seen:
                smiles.append(s)
                seen.add(s)
                if args.max_mols is not None and len(smiles) >= args.max_mols:
                    break

    print(f"Loaded {len(smiles)} unique SMILES")

    gated: list[str] = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if passes_hard_gate(mol, min_amines=args.min_amines, max_heavy=args.max_heavy):
            gated.append(Chem.MolToSmiles(mol, canonical=True))
    print(f"Passed gate/MW/amine/HA: {len(gated)}")

    scorer = CO2HeurScorer(include_pfc=args.include_pfc)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sdf_path = args.output_dir / "co2_large.sdf"
    csv_path = args.output_dir / "co2_large.csv"

    writer = Chem.SDWriter(str(sdf_path))
    writer.SetKekulize(False)
    rows: list[dict] = []
    n_fail_embed = 0
    n_fail_score = 0
    idx = 0

    pending_smi: list[str] = []
    pending_mol: list[Chem.Mol] = []

    def flush() -> None:
        nonlocal idx, n_fail_score
        if not pending_smi:
            return
        scores = score_batch(scorer, pending_smi)
        for smi, mol3d, score in zip(pending_smi, pending_mol, scores):
            if score is None:
                n_fail_score += 1
                continue
            mol3d.SetProp("_Name", str(idx))
            mol3d.SetProp("co2_heur", f"{score:.6f}")
            mol3d.SetProp("smiles", smi)
            mw = float(Descriptors.MolWt(Chem.MolFromSmiles(smi)))
            mol3d.SetProp("MW", f"{mw:.4f}")
            writer.write(mol3d)
            rows.append({"smiles": smi, "co2_heur": score, "MW": mw})
            idx += 1
        pending_smi.clear()
        pending_mol.clear()

    for i, smi in enumerate(gated):
        if args.max_keep is not None and idx + len(pending_smi) >= args.max_keep:
            break
        mol = Chem.MolFromSmiles(smi)
        mol3d = embed_3d(mol, seed=args.seed + i)
        if mol3d is None:
            n_fail_embed += 1
            continue
        pending_smi.append(smi)
        pending_mol.append(mol3d)
        if len(pending_smi) >= args.score_batch_size:
            flush()
            if idx % 500 == 0 and idx > 0:
                print(f"  wrote {idx} molecules…")

    flush()
    writer.close()

    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["smiles", "co2_heur", "MW"])
        w.writeheader()
        w.writerows(rows)

    print(
        f"Done: {len(rows)} molecules → {sdf_path}, {csv_path}\n"
        f"  embed failures={n_fail_embed} score failures={n_fail_score}"
    )
    if len(rows) == 0:
        raise SystemExit("No molecules written; check --smiles / filters")


if __name__ == "__main__":
    main()
