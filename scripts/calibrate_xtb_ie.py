#!/usr/bin/env python3
"""Join DFT vs xTB IE; write calibration.csv + calibration_report.md; exit 2 if Spearman < 0.4."""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
GATE = 0.4


def load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dft", type=Path, default=ROOT / "results" / "dft_benchmark_full.csv")
    ap.add_argument("--xtb", type=Path, default=ROOT / "results" / "xtb_ie" / "xtb_on_bench.csv")
    ap.add_argument("--out-csv", type=Path, default=ROOT / "results" / "xtb_ie" / "calibration.csv")
    ap.add_argument("--out-md", type=Path, default=ROOT / "results" / "xtb_ie" / "calibration_report.md")
    args = ap.parse_args()

    dft = {r["smiles"]: float(r["dft_eint_kcal_mol"]) for r in load_csv(args.dft)}
    xtb_rows = load_csv(args.xtb)
    joined = []
    for r in xtb_rows:
        smi = r["smiles"]
        if r.get("status") != "ok" or not r.get("xtb_eint_kcal_mol"):
            continue
        if smi not in dft:
            continue
        joined.append(
            {
                "smiles": smi,
                "dft_eint_kcal_mol": dft[smi],
                "xtb_eint_kcal_mol": float(r["xtb_eint_kcal_mol"]),
                "n_poses": r.get("n_poses", ""),
                "best_pose": r.get("best_pose", ""),
            }
        )
    if len(joined) < 10:
        raise SystemExit(f"Too few paired points: {len(joined)}")

    dft_v = np.array([j["dft_eint_kcal_mol"] for j in joined], dtype=float)
    xtb_v = np.array([j["xtb_eint_kcal_mol"] for j in joined], dtype=float)
    rho, rho_p = spearmanr(dft_v, xtb_v)
    r, r_p = pearsonr(dft_v, xtb_v)
    a, b = np.polyfit(xtb_v, dft_v, 1)
    pred = a * xtb_v + b
    mae = float(np.mean(np.abs(pred - dft_v)))

    # rank recovery of known strong DFT binders
    strong = [j for j in joined if j["dft_eint_kcal_mol"] <= -7.5]
    xtb_rank = sorted(joined, key=lambda j: j["xtb_eint_kcal_mol"])
    top20 = {j["smiles"] for j in xtb_rank[:20]}
    recovered = [j for j in strong if j["smiles"] in top20]

    for j in joined:
        j["xtb_mapped_to_dft"] = round(a * j["xtb_eint_kcal_mol"] + b, 4)
        j["rank_xtb"] = ""
    for i, j in enumerate(xtb_rank, 1):
        j["rank_xtb"] = i

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "rank_xtb",
        "smiles",
        "dft_eint_kcal_mol",
        "xtb_eint_kcal_mol",
        "xtb_mapped_to_dft",
        "n_poses",
        "best_pose",
    ]
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(xtb_rank)

    gate_pass = (not math.isnan(rho)) and rho >= GATE
    md = f"""# GFN2-xTB vs DFT calibration

These xTB values are **not** DFT interaction energies.

| Metric | Value |
|--------|------:|
| Paired molecules | {len(joined)} |
| Spearman ρ | {rho:.3f} (p={rho_p:.3g}) |
| Pearson r | {r:.3f} (p={r_p:.3g}) |
| Linear map `dft ≈ {a:.3f} * xtb + {b:.3f}` | MAE {mae:.3f} kcal/mol |
| DFT ≤ −7.5 in set | {len(strong)} |
| Those in xTB top-20 | {len(recovered)} / {len(strong)} |
| Gate (ρ ≥ {GATE}) | **{"PASS" if gate_pass else "FAIL"}** |

## Strong DFT binders (IE ≤ −7.5)

| DFT | xTB | xTB rank | SMILES |
|----:|----:|---------:|--------|
"""
    strong_sorted = sorted(strong, key=lambda j: j["dft_eint_kcal_mol"])
    rank_of = {j["smiles"]: j["rank_xtb"] for j in xtb_rank}
    for j in strong_sorted:
        md += (
            f"| {j['dft_eint_kcal_mol']:.3f} | {j['xtb_eint_kcal_mol']:.3f} | "
            f"{rank_of[j['smiles']]} | `{j['smiles']}` |\n"
        )
    md += """
## Go / no-go

"""
    if gate_pass:
        md += (
            f"Spearman ρ ≥ {GATE}: proceed to analog enumeration and xTB ranking.\n"
            "Do not report mapped values as DFT IE.\n"
        )
    else:
        md += (
            f"Spearman ρ < {GATE}: **stop** before ranking a large analog library. "
            "Revise poses (more approaches, looser opt, or ALPB solvent) first.\n"
        )
    args.out_md.write_text(md)
    print(md)
    print(f"Wrote {args.out_csv}")
    print(f"Wrote {args.out_md}")
    if not gate_pass:
        sys.exit(2)


if __name__ == "__main__":
    main()
