#!/usr/bin/env python3
"""Build DFT IE-push candidate library aimed at beating -7.41 / reaching <-8.

Primary: RDKit enumeration around strongest DFT benchmark seeds.
Secondary: filter existing PropMolFlow SDF samples with the same chemotype gate.
Writes results/ie_push/{seeds,candidates_*,dft_queue_*,README}.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Draw, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
BENCH_CSV = ROOT / "results" / "dft_benchmark_reference.csv"
OUT_DIR = ROOT / "results" / "ie_push"

MW_LO, MW_HI = 100.0, 220.0
MIN_AROM_N = 2
MAX_AROM_RINGS = 3
MAX_RING_SIZE = 9

PAT_NO2 = Chem.MolFromSmarts("[N+](=O)[O-]")
PAT_OH = Chem.MolFromSmarts("[c,n][OH]")
PAT_NH2 = Chem.MolFromSmarts("[c,n][NH2]")
PAT_CN = Chem.MolFromSmarts("[C]#[N]")
PAT_CF3 = Chem.MolFromSmarts("C(F)(F)F")


def canon(smi: str) -> str | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return Chem.MolToSmiles(m)


def load_benchmark(path: Path) -> list[tuple[str, float]]:
    best: dict[str, float] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            smi = row.get("smiles") or row.get("SMILES")
            e_raw = (
                row.get("co2_interaction_energy_kcal_mol")
                or row.get("co2_interaction_energy")
            )
            if not smi or e_raw is None:
                continue
            c = canon(smi)
            if c is None:
                continue
            e = float(e_raw)
            best[c] = min(e, best.get(c, 0.0))
    return sorted(best.items(), key=lambda kv: kv[1])


def aromatic_n_count(m: Chem.Mol) -> int:
    return sum(1 for a in m.GetAtoms() if a.GetIsAromatic() and a.GetAtomicNum() == 7)


def passes_hard_filters(m: Chem.Mol) -> bool:
    mw = Descriptors.MolWt(m)
    if not (MW_LO <= mw <= MW_HI):
        return False
    if aromatic_n_count(m) < MIN_AROM_N:
        return False
    if rdMolDescriptors.CalcNumAromaticRings(m) > MAX_AROM_RINGS:
        return False
    if any(len(r) > MAX_RING_SIZE for r in m.GetRingInfo().AtomRings()):
        return False
    if "." in Chem.MolToSmiles(m):
        return False
    return True


def has_fused_aromatic(m: Chem.Mol) -> bool:
    rings = m.GetRingInfo().AtomRings()
    arom = {i for i, a in enumerate(m.GetAtoms()) if a.GetIsAromatic()}
    for i, r1 in enumerate(rings):
        if not set(r1) <= arom:
            continue
        for r2 in rings[i + 1 :]:
            if set(r2) <= arom and len(set(r1) & set(r2)) >= 2:
                return True
    return False


def adj_to_arom_n(m: Chem.Mol, idx: int) -> bool:
    a = m.GetAtomWithIdx(idx)
    return any(n.GetIsAromatic() and n.GetAtomicNum() == 7 for n in a.GetNeighbors())


def oh_nh2_next_to_arom_n(m: Chem.Mol) -> bool:
    for atom in m.GetAtoms():
        if not atom.GetIsAromatic() or atom.GetAtomicNum() != 6:
            continue
        if not adj_to_arom_n(m, atom.GetIdx()):
            continue
        for n in atom.GetNeighbors():
            if n.GetAtomicNum() == 8 and n.GetTotalNumHs() >= 1:
                return True
            if (
                n.GetAtomicNum() == 7
                and not n.GetIsAromatic()
                and n.GetFormalCharge() == 0
                and n.GetTotalNumHs() >= 1
            ):
                return True
    return False


def attach_substituent(mol: Chem.Mol, c_idx: int, label: str) -> Chem.Mol | None:
    atom = mol.GetAtomWithIdx(c_idx)
    if atom.GetAtomicNum() != 6 or not atom.GetIsAromatic() or atom.GetTotalNumHs() < 1:
        return None
    rw = Chem.RWMol(Chem.Mol(mol))
    if label == "NO2":
        n = rw.AddAtom(Chem.Atom(7))
        o1 = rw.AddAtom(Chem.Atom(8))
        o2 = rw.AddAtom(Chem.Atom(8))
        rw.GetAtomWithIdx(n).SetFormalCharge(1)
        rw.GetAtomWithIdx(o1).SetFormalCharge(-1)
        rw.AddBond(c_idx, n, Chem.BondType.SINGLE)
        rw.AddBond(n, o1, Chem.BondType.SINGLE)
        rw.AddBond(n, o2, Chem.BondType.DOUBLE)
    elif label == "OH":
        o = rw.AddAtom(Chem.Atom(8))
        rw.AddBond(c_idx, o, Chem.BondType.SINGLE)
    elif label == "NH2":
        n = rw.AddAtom(Chem.Atom(7))
        rw.AddBond(c_idx, n, Chem.BondType.SINGLE)
    elif label == "CN":
        c = rw.AddAtom(Chem.Atom(6))
        n = rw.AddAtom(Chem.Atom(7))
        rw.AddBond(c_idx, c, Chem.BondType.SINGLE)
        rw.AddBond(c, n, Chem.BondType.TRIPLE)
    elif label == "CF3":
        c = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(c_idx, c, Chem.BondType.SINGLE)
        for _ in range(3):
            f = rw.AddAtom(Chem.Atom(9))
            rw.AddBond(c, f, Chem.BondType.SINGLE)
    elif label == "Me":
        c = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(c_idx, c, Chem.BondType.SINGLE)
    else:
        return None
    try:
        m2 = rw.GetMol()
        Chem.SanitizeMol(m2)
        m2 = Chem.RemoveHs(m2)
        Chem.SanitizeMol(m2)
        return m2
    except Exception:
        return None


def methylate_aromatic_n(mol: Chem.Mol, n_idx: int) -> Chem.Mol | None:
    atom = mol.GetAtomWithIdx(n_idx)
    if atom.GetAtomicNum() != 7 or not atom.GetIsAromatic():
        return None
    if atom.GetTotalNumHs() < 1 or atom.GetFormalCharge() != 0:
        return None
    rw = Chem.RWMol(Chem.Mol(mol))
    c = rw.AddAtom(Chem.Atom(6))
    rw.AddBond(n_idx, c, Chem.BondType.SINGLE)
    try:
        m2 = rw.GetMol()
        Chem.SanitizeMol(m2)
        return Chem.RemoveHs(m2)
    except Exception:
        return None


def _arom_carbons(mol: Chem.Mol) -> list[int]:
    return [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetIsAromatic() and a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 1
    ]


def _arom_nh(mol: Chem.Mol) -> list[int]:
    return [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetIsAromatic()
        and a.GetAtomicNum() == 7
        and a.GetTotalNumHs() >= 1
        and a.GetFormalCharge() == 0
    ]


def _add_if_ok(out: set[str], m: Chem.Mol | None) -> None:
    if m is None or not passes_hard_filters(m):
        return
    out.add(Chem.MolToSmiles(m))


def enumerate_one_layer(mol: Chem.Mol, labels: list[str], out: set[str]) -> None:
    """Apply mono-subs, N-Me, and NO2+partner disubs onto mol; append to out."""
    arom_c = _arom_carbons(mol)
    for label in labels:
        targets = arom_c
        if label in ("OH", "NH2"):
            preferred = [i for i in arom_c if adj_to_arom_n(mol, i)]
            targets = preferred or arom_c
        for idx in targets:
            _add_if_ok(out, attach_substituent(mol, idx, label))

    for n_idx in _arom_nh(mol):
        m2 = methylate_aromatic_n(mol, n_idx)
        _add_if_ok(out, m2)

    # Intensify: NO2 (or CN) + OH/NH2/CN/CF3/Me on remaining carbons
    for first in ("NO2", "CN"):
        for c1 in arom_c:
            m_first = attach_substituent(mol, c1, first)
            if m_first is None or not passes_hard_filters(m_first):
                continue
            out.add(Chem.MolToSmiles(m_first))
            arom_c2 = _arom_carbons(m_first)
            for second in ("OH", "NH2", "CN", "CF3", "Me", "NO2"):
                if first == second == "NO2":
                    continue
                for c2 in arom_c2:
                    if second in ("OH", "NH2") and not adj_to_arom_n(m_first, c2):
                        continue
                    _add_if_ok(out, attach_substituent(m_first, c2, second))


def enumerate_from_seed(seed_smi: str, labels: list[str], depth: int = 2) -> set[str]:
    out: set[str] = set()
    base = Chem.MolFromSmiles(seed_smi)
    if base is None:
        return out
    frontier = {Chem.MolToSmiles(base)}
    out |= frontier
    for _ in range(depth):
        nxt: set[str] = set()
        for smi in frontier:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            layer: set[str] = set()
            enumerate_one_layer(m, labels, layer)
            nxt |= layer
        nxt -= out
        out |= nxt
        frontier = nxt
        if not frontier:
            break
    return out


def morgan(m: Chem.Mol):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)


def score_candidate(smi: str, seed_fps: list, top_fps: list) -> dict:
    m = Chem.MolFromSmiles(smi)
    fp = morgan(m)
    sim_seed = max(DataStructs.TanimotoSimilarity(fp, s) for s in seed_fps)
    sim_top = max(DataStructs.TanimotoSimilarity(fp, s) for s in top_fps)
    mw = Descriptors.MolWt(m)
    arom_n = aromatic_n_count(m)
    fused = has_fused_aromatic(m)
    has_no2 = m.HasSubstructMatch(PAT_NO2)
    has_oh = m.HasSubstructMatch(PAT_OH)
    has_nh2 = m.HasSubstructMatch(PAT_NH2)
    has_cn = m.HasSubstructMatch(PAT_CN)
    has_cf3 = m.HasSubstructMatch(PAT_CF3)
    adj = oh_nh2_next_to_arom_n(m)

    score = 10.0 * sim_seed + 4.0 * sim_top
    if fused:
        score += 3.0
    if has_no2:
        score += 3.0
    if adj:
        score += 2.5
    elif has_oh or has_nh2:
        score += 1.0
    if has_cn:
        score += 1.0
    if has_cf3:
        score += 1.0
    if 120 <= mw <= 180:
        score += 1.5
    elif 100 <= mw <= 220:
        score += 0.5
    score += min(arom_n, 4) * 0.5

    tags: list[str] = []
    if fused:
        tags.append("fused_aza")
    if has_no2:
        tags.append("NO2")
    if adj:
        tags.append("OH/NH2_adj_N")
    elif has_oh:
        tags.append("het_OH")
    if has_nh2:
        tags.append("het_NH2")
    if has_cn:
        tags.append("CN")
    if has_cf3:
        tags.append("CF3")
    tags.append(f"aromN={arom_n}")

    return {
        "smiles": smi,
        "score": round(score, 4),
        "sim_to_best_seed": round(sim_seed, 4),
        "sim_to_top10": round(sim_top, 4),
        "mw": round(mw, 1),
        "n_aromatic_N": arom_n,
        "motif_tags": "+".join(tags),
    }


def filter_sdf(path: Path, bench: set[str]) -> set[str]:
    kept: set[str] = set()
    if not path.is_file():
        return kept
    for mol in Chem.SDMolSupplier(str(path), sanitize=True, removeHs=True):
        if mol is None:
            continue
        try:
            smi = Chem.MolToSmiles(mol)
        except Exception:
            continue
        c = canon(smi)
        if c is None or c in bench:
            continue
        m = Chem.MolFromSmiles(c)
        if m is None or not passes_hard_filters(m):
            continue
        if not (
            m.HasSubstructMatch(PAT_NO2)
            or has_fused_aromatic(m)
            or oh_nh2_next_to_arom_n(m)
        ):
            continue
        kept.add(c)
    return kept


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, default=BENCH_CSV)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--seed-ie-cutoff", type=float, default=-6.5)
    ap.add_argument("--top-n-queue", type=int, default=40)
    ap.add_argument(
        "--pmf-sdfs",
        nargs="*",
        default=[
            "sampling_input/co2_large/co2_heur_p999.sdf",
            "sampling_input/co2_large/co2_heur_p999_mw200.sdf",
            "sampling_input/co2_large/co2_heur_p999_mw300.sdf",
            "sampling_input/co2_large/co2_heur_high.sdf",
            "sampling_input/co2_large/co2_heur_t5_0_mw200.sdf",
            "sampling_input/co2_large/co2_heur_ood14.sdf",
        ],
    )
    args = ap.parse_args()
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    bench_rows = load_benchmark(args.bench)
    bench_set = {s for s, _ in bench_rows}
    print(f"Benchmark molecules: {len(bench_set)}")
    print(f"Best IE: {bench_rows[0][1]:.3f}  {bench_rows[0][0]}")

    seeds = [(s, e) for s, e in bench_rows if e <= args.seed_ie_cutoff]
    write_csv(
        out / "seeds.csv",
        [
            {
                "rank": i,
                "smiles": s,
                "dft_ie_kcal_mol": e,
                "role": "primary_parent" if i == 1 else "seed",
            }
            for i, (s, e) in enumerate(seeds, 1)
        ],
        ["rank", "smiles", "dft_ie_kcal_mol", "role"],
    )
    print(f"Seeds (IE <= {args.seed_ie_cutoff}): {len(seeds)}")

    labels = ["NO2", "OH", "NH2", "CN", "CF3", "Me"]
    enum_smiles: set[str] = set()
    # Primary: strongest seeds; also expand bare fused cores related to -7.41 parent
    extra_cores = [
        "c1ncnc2[nH]cnc12",  # purine-like core of best binder
        "c1ccnc2[nH]cnc12",  # imidazopyridine without NO2
        "c1cnc2[nH]cnc2c1",
        "c1ncc2nc[nH]c2n1",
    ]
    parents = [s for s, _ in seeds] + extra_cores
    for p in parents:
        enum_smiles |= enumerate_from_seed(p, labels, depth=2)
    enum_smiles -= bench_set
    enum_smiles = {
        s
        for s in enum_smiles
        if (m := Chem.MolFromSmiles(s)) is not None and passes_hard_filters(m)
    }
    print(f"Enumerated analogs (bench-excluded): {len(enum_smiles)}")

    pmf_smiles: set[str] = set()
    for rel in args.pmf_sdfs:
        path = ROOT / rel if not Path(rel).is_absolute() else Path(rel)
        got = filter_sdf(path, bench_set)
        print(f"  PMF filter {path.name}: {len(got)}")
        pmf_smiles |= got
    print(f"PropMolFlow survivors: {len(pmf_smiles)}")

    sources: dict[str, set[str]] = defaultdict(set)
    for s in enum_smiles:
        sources[s].add("enumeration")
    for s in pmf_smiles:
        sources[s].add("propmolflow_filtered")
    all_cands = set(sources)
    print(f"Unique merged candidates: {len(all_cands)}")

    seed_fps = [morgan(Chem.MolFromSmiles(s)) for s, _ in seeds[:5]]
    top_fps = [morgan(Chem.MolFromSmiles(s)) for s, _ in seeds[:10]]

    scored = []
    for smi in all_cands:
        row = score_candidate(smi, seed_fps, top_fps)
        row["origins"] = ";".join(sorted(sources[smi]))
        row["in_benchmark"] = False
        scored.append(row)
    scored.sort(key=lambda r: (-r["score"], -r["sim_to_best_seed"]))
    assert all(r["smiles"] not in bench_set for r in scored)

    for i, r in enumerate(scored, 1):
        r["rank"] = i

    fields = [
        "rank",
        "smiles",
        "score",
        "sim_to_best_seed",
        "sim_to_top10",
        "mw",
        "n_aromatic_N",
        "motif_tags",
        "origins",
        "in_benchmark",
    ]
    write_csv(out / "candidates_full.csv", scored, fields)
    write_csv(
        out / "candidates_smiles.csv",
        [{"smiles": r["smiles"]} for r in scored],
        ["smiles"],
    )

    top_n = scored[: args.top_n_queue]
    assert all(r["smiles"] not in bench_set for r in top_n)
    write_csv(out / "dft_queue_top40.csv", top_n, fields)

    top25 = scored[:25]
    mols = [Chem.MolFromSmiles(r["smiles"]) for r in top25]
    legends = [f"#{r['rank']} {r['score']:.1f}" for r in top25]
    img = Draw.MolsToGridImage(
        mols, molsPerRow=5, subImgSize=(320, 320), legends=legends
    )
    img.save(str(out / "dft_queue_5x5.png"))

    best_ie = bench_rows[0][1]
    readme = f"""# IE-push campaign (aim: DFT CO2 IE < -8 kcal/mol)

## Reality check

- Current DFT benchmark floor: **{best_ie:.3f} kcal/mol** (`{bench_rows[0][0]}`).
- Nothing in the benchmark is below -8 yet.
- These candidates are **not** DFT results. They are chemotype-intensified analogs
  for your existing DFT protocol.

## What was generated

| Set | Count |
|-----|------:|
| Benchmark exclusion set | {len(bench_set)} |
| Seeds (IE <= {args.seed_ie_cutoff}) | {len(seeds)} |
| Enumeration (bench-excluded) | {len(enum_smiles)} |
| PropMolFlow filtered survivors | {len(pmf_smiles)} |
| Merged unique candidates | {len(scored)} |
| DFT queue | {len(top_n)} |
| Benchmark overlap in queue | **0** |

## Chemotype filters (hard)

- MW in [{MW_LO}, {MW_HI}]
- aromatic N >= {MIN_AROM_N}
- aromatic rings <= {MAX_AROM_RINGS}
- no rings larger than {MAX_RING_SIZE} atoms
- not in the DFT benchmark reference

## Ranking

Score = 10*sim(best seeds) + 4*sim(top-10 seeds)
      + fused(+3) + NO2(+3) + OH/NH2 adjacent to arom N(+2.5)
      + CN(+1) + CF3(+1) + MW-in-120-180(+1.5) + 0.5*min(aromN,4)

## DFT queue order

Run [`dft_queue_top40.csv`](dft_queue_top40.csv) **in rank order** (1 → 40)
with the **same DFT IE protocol** as the benchmark.

### Success tiers

| Tier | Criterion | Meaning |
|------|-----------|---------|
| **A** | any IE < {best_ie:.3f} | New record (required before claiming progress to -8) |
| **B** | any IE <= -7.7 | Clear push past current floor |
| **C** | any IE < -8.0 | Goal |

### If Tier A but not C

Re-run this script with the new winner as an extra seed (add to parents and re-enumerate).

### If nothing beats {best_ie:.3f}

Before abandoning the chemotype, check:

1. Multiple CO2 starting poses (each aromatic N; OH/NH contacts)
2. Dispersion-corrected functional consistency with the benchmark
3. BSSE / counterpoise if comparing absolute IEs

## Files

- `seeds.csv` — DFT seeds used for enumeration
- `candidates_full.csv` — all scored candidates
- `candidates_smiles.csv` — SMILES only
- `dft_queue_top40.csv` — top 40 for DFT (benchmark-excluded)
- `dft_queue_5x5.png` — 2D grid of ranks 1–25
"""
    (out / "README.md").write_text(readme)

    print(f"\nWrote outputs under {out}")
    print("DFT queue top 5:")
    for r in top_n[:5]:
        print(
            f"  #{r['rank']} score={r['score']:.2f} "
            f"sim={r['sim_to_best_seed']:.3f} {r['smiles']}"
        )
    print("Benchmark overlap in queue: 0")


if __name__ == "__main__":
    main()
