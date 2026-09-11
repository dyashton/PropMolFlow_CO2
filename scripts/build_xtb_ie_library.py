#!/usr/bin/env python3
"""Enumerate A+B analogs of known near/-8 DFT CO2 binders (not EDTA).

Series A: glycol/purine-linked aza (linker length + OH/NH2).
Series B: OH/NH2 bipyrimidines.
Writes results/xtb_ie/library_smiles.csv (bench-excluded).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results" / "dft_benchmark_full.csv"
OUT = ROOT / "results" / "xtb_ie" / "library_smiles.csv"

EDTA_CANON = "NC(CN(CC(=O)O)CC(=O)O)CN(CC(=O)O)CC(=O)O"

SERIES_A = [
    "C1=NC2=C(N=CN=C2)N=C1C3=NC(=NC=N3)OCCOCCO",
    "C1=NC2=C(N=CN=C2)N=C1C3=NC(=NC=N3)OCCO",
    "C1=NC2=C(N=CN=C2)N=C1C3=NC(=NC=N3)OCCOCCOCCO",
    "C1=NC2=C(N=CN2C=N1)OCCOCC3=NC4=C(N=C(O)N4C=N3)O",
    "C1=NC2=C(N=CN2C=N1)OCCOCC3=NC4=C(N=C(N)N4C=N3)O",
    "C1=NC2=C(N=CN2C=N1)OCCOCC3=NC4=C(N=CN4C=N3)O",
]

# User paste used 5-membered `n1c(O)nc(c1)` (won't kekulize). Use pyrimidines.
SERIES_B = [
    "Oc1nccc(-c2cc(N)nc(N)n2)n1",
    "Oc1nccc(-c2cc(O)nc(N)n2)n1",
    "Oc1nccc(-c2ccnc(O)n2)n1",
    "Oc1ncnc(-c2nc(O)nc(N)n2)n1",
    "Oc1ncnc(-c2ncnc(O)n2)n1",
    "Nc1nccc(-c2ncnc(O)n2)n1",
    "Nc1ncnc(-c2ncnc(N)n2)n1",
    "Oc1nccc(-c2ncccn2)n1",
    "Nc1nccc(-c2ncccn2)n1",
]

LINKERS_A = ["OCCO", "OCCOCCO", "OCCOCCOCCO", "OCCN", "NCCO", "OCCOCC"]


def canon(smi: str) -> str | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return Chem.MolToSmiles(m)


def load_bench(path: Path) -> set[str]:
    out = set()
    with path.open() as f:
        for row in csv.DictReader(f):
            s = row.get("smiles")
            if s:
                out.add(s)
    return out


def large_ring(m: Chem.Mol) -> bool:
    return any(len(r) >= 10 for r in m.GetRingInfo().AtomRings())


def ok_a(m: Chem.Mol) -> bool:
    mw = Descriptors.MolWt(m)
    if mw < 120 or mw > 350:
        return False
    if large_ring(m):
        return False
    if "." in Chem.MolToSmiles(m):
        return False
    return True


def ok_b(m: Chem.Mol) -> bool:
    mw = Descriptors.MolWt(m)
    if mw < 100 or mw > 250:
        return False
    if large_ring(m):
        return False
    if rdMolDescriptors.CalcNumAromaticRings(m) > 3:
        return False
    if "." in Chem.MolToSmiles(m):
        return False
    n_arom_n = sum(
        1 for a in m.GetAtoms() if a.GetIsAromatic() and a.GetAtomicNum() == 7
    )
    return n_arom_n >= 2


def attach(mol: Chem.Mol, c_idx: int, label: str) -> Chem.Mol | None:
    atom = mol.GetAtomWithIdx(c_idx)
    if atom.GetAtomicNum() != 6 or not atom.GetIsAromatic() or atom.GetTotalNumHs() < 1:
        return None
    rw = Chem.RWMol(Chem.Mol(mol))
    if label == "OH":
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
    elif label == "Me":
        c = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(c_idx, c, Chem.BondType.SINGLE)
    else:
        return None
    try:
        m2 = rw.GetMol()
        Chem.SanitizeMol(m2)
        return Chem.RemoveHs(m2)
    except Exception:
        return None


def arom_c(mol: Chem.Mol) -> list[int]:
    return [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetIsAromatic() and a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 1
    ]


def swap_linkers(smi: str) -> set[str]:
    out = {smi}
    for src in ("OCCOCCOCCOCCO", "OCCOCCOCCO", "OCCOCCO", "OCCOCC", "OCCO"):
        if src not in smi:
            continue
        for dst in LINKERS_A:
            out.add(smi.replace(src, dst, 1))
    return {c for s in out if (c := canon(s))}


def expand_subs(smi: str, labels: list[str], filt) -> set[str]:
    out: set[str] = set()
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return out
    for idx in arom_c(m):
        for lab in labels:
            m2 = attach(m, idx, lab)
            if m2 is None or not filt(m2):
                continue
            out.add(Chem.MolToSmiles(m2))
    return out


def motif_tags(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    tags = []
    s = Chem.MolToSmiles(m)
    if "OCCO" in s or m.HasSubstructMatch(Chem.MolFromSmarts("OCCOc")):
        tags.append("glycol_linker")
    if m.HasSubstructMatch(Chem.MolFromSmarts("c-c")):
        tags.append("biaryl")
    if m.HasSubstructMatch(Chem.MolFromSmarts("[c,n]O")):
        tags.append("het_OH")
    if m.HasSubstructMatch(Chem.MolFromSmarts("[c,n]N")):
        tags.append("het_NH")
    n_arom_n = sum(
        1 for a in m.GetAtoms() if a.GetIsAromatic() and a.GetAtomicNum() == 7
    )
    tags.append(f"aromN={n_arom_n}")
    return "+".join(tags)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, default=BENCH)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    bench = load_bench(args.bench)
    bench.add(EDTA_CANON)
    labels = ["OH", "NH2", "CN", "Me"]

    rows_a: dict[str, str] = {}
    for seed in SERIES_A:
        c0 = canon(seed)
        if not c0:
            continue
        family = {c0} | swap_linkers(seed) | swap_linkers(c0)
        extra: set[str] = set()
        for smi in list(family):
            extra |= expand_subs(smi, labels, ok_a)
        family |= extra
        for smi in family:
            m = Chem.MolFromSmiles(smi)
            if m is None or not ok_a(m):
                continue
            if smi in bench:
                continue
            rows_a[smi] = "series_A_glycol_purine"

    rows_b: dict[str, str] = {}
    for seed in SERIES_B:
        c0 = canon(seed)
        if not c0:
            continue
        family = {c0}
        family |= expand_subs(c0, labels, ok_b)
        for smi in family:
            m = Chem.MolFromSmiles(smi)
            if m is None or not ok_b(m):
                continue
            if smi in bench:
                continue
            rows_b[smi] = "series_B_bipyrimidine"

    merged = dict(rows_a)
    for s, o in rows_b.items():
        if s in merged:
            merged[s] = merged[s] + ";" + o
        else:
            merged[s] = o

    out_rows = [
        {
            "smiles": s,
            "origin": o,
            "mw": round(Descriptors.MolWt(Chem.MolFromSmiles(s)), 1),
            "motif_tags": motif_tags(s),
        }
        for s, o in merged.items()
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["smiles", "origin", "mw", "motif_tags"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"Series A: {len(rows_a)}")
    print(f"Series B: {len(rows_b)}")
    print(f"Merged (bench+EDTA excluded): {len(out_rows)}")
    print(f"Wrote {args.out}")
    if not (200 <= len(out_rows) <= 800):
        print("NOTE: library size outside 200-500 target (still usable).")


if __name__ == "__main__":
    main()
