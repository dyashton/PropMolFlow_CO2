#!/usr/bin/env python3
"""Re-rank a PropMolFlow SDF with the CO2 physchem heuristic (no diversity).

Ranks by ``co2_heur`` from ``propmolflow.objectives.co2`` — same family as
training labels (physchem after soft penalties).

When --prefer-native-3d is set, min N···N distance is taken from the SDF
conformer (PropMolFlow coords) for diagnostics. Optional PFC uses in-package
ETKDG when ``--include-pfc`` is set.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rdkit import Chem

from propmolflow.objectives.co2 import CO2HeurScorer
from propmolflow.objectives.co2.helpers import min_nonbonded_nn_distance_over_confs


def mol_to_smiles(mol: Chem.Mol) -> str | None:
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)
    except Exception:
        return None


def native_min_nn(mol: Chem.Mol) -> float:
    try:
        return float(min_nonbonded_nn_distance_over_confs(mol))
    except Exception:
        return float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-sdf", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("sampling_input/co2_large_rerank"))
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--include-pfc", action="store_true")
    p.add_argument(
        "--prefer-native-3d",
        action="store_true",
        help="Record min N···N from SDF coords (PropMolFlow geometry)",
    )
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    suppl = Chem.SDMolSupplier(str(args.input_sdf), removeHs=False, sanitize=True)
    mols: list[Chem.Mol] = []
    smiles: list[str] = []
    for mol in suppl:
        if mol is None:
            continue
        smi = mol_to_smiles(mol)
        if smi is None:
            continue
        mols.append(mol)
        smiles.append(smi)

    print(f"Loaded {len(mols)} molecules from {args.input_sdf}")
    if not mols:
        raise SystemExit("No valid molecules")

    scorer = CO2HeurScorer(include_pfc=args.include_pfc)

    scores: list[float] = []
    gate_ok: list[bool] = []
    for i in range(0, len(smiles), args.batch_size):
        batch = smiles[i : i + args.batch_size]
        for smi in batch:
            s = scorer.score_smiles(smi)
            ok = s == s
            gate_ok.append(ok)
            scores.append(float(s) if ok else float("nan"))

    if args.prefer_native_3d:
        native_nn = [native_min_nn(m) for m in mols]
    else:
        native_nn = [float("nan")] * len(mols)

    ranked = sorted(
        range(len(mols)),
        key=lambda i: scores[i] if scores[i] == scores[i] else float("-inf"),
        reverse=True,
    )
    top = [i for i in ranked if scores[i] == scores[i]][: args.top_k]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_sdf = args.output_dir / "top_k.sdf"
    out_csv = args.output_dir / "ranked.csv"

    writer = Chem.SDWriter(str(out_sdf))
    writer.SetKekulize(False)
    with out_csv.open("w", newline="") as f:
        fields = ["rank", "smiles", "co2_heur", "co2_reward", "gate_ok", "native_min_nn"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rank, i in enumerate(ranked, start=1):
            s = scores[i] if scores[i] == scores[i] else ""
            w.writerow(
                {
                    "rank": rank,
                    "smiles": smiles[i],
                    "co2_heur": s,
                    "co2_reward": s,  # alias for older notebook cells
                    "gate_ok": gate_ok[i],
                    "native_min_nn": native_nn[i]
                    if native_nn[i] == native_nn[i]
                    else "",
                }
            )
        for rank, i in enumerate(top, start=1):
            mol = Chem.Mol(mols[i])
            mol.SetProp("_Name", f"rank{rank}")
            mol.SetProp("co2_heur", f"{scores[i]:.6f}")
            mol.SetProp("co2_reward", f"{scores[i]:.6f}")
            mol.SetProp("smiles", smiles[i])
            if native_nn[i] == native_nn[i]:
                mol.SetProp("native_min_nn", f"{native_nn[i]:.4f}")
            writer.write(mol)
    writer.close()

    finite = [s for s in scores if s == s]
    print(
        f"Wrote top-{len(top)} → {out_sdf}\n"
        f"Full ranking → {out_csv}\n"
        f"ranked by physchem/co2_heur (no diversity); "
        f"gated={sum(gate_ok)}/{len(mols)} "
        f"mean={sum(finite)/len(finite) if finite else float('nan'):.3f}"
    )


if __name__ == "__main__":
    main()
