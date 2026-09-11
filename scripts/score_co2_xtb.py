#!/usr/bin/env python3
"""GFN2-xTB CO2 interaction energies (xtb_eint_kcal_mol), not DFT.

EInt = (E_complex - E_host - E_CO2) * 627.5095 kcal/mol.
Multiple starting poses; keep the most negative per molecule.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
XTB_BIN = ROOT / "tools" / "xtb" / "bin" / "xtb"
XTBPATH = ROOT / "tools" / "xtb" / "share" / "xtb"
HARTREE_TO_KCAL = 627.509474

ENERGY_RE = [
    re.compile(r"TOTAL ENERGY\s+([-+]?\d+\.\d+)\s*Eh", re.I),
    re.compile(r"\|\s*TOTAL ENERGY\s+([-+]?\d+\.\d+)\s+Eh", re.I),
    re.compile(r"total energy\s*[:=]\s*([-+]?\d+\.\d+)", re.I),
]


def embed_3d(mol: Chem.Mol, seed: int = 7) -> Chem.Mol | None:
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


def coords(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer()
    return np.array(
        [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())],
        dtype=float,
    )


def mol_to_xyz(mol: Chem.Mol, path: Path, extra: list[tuple[str, np.ndarray]] | None = None) -> None:
    conf = mol.GetConformer()
    lines = []
    for i, atom in enumerate(mol.GetAtoms()):
        p = conf.GetAtomPosition(i)
        lines.append(f"{atom.GetSymbol():2s} {p.x:14.8f} {p.y:14.8f} {p.z:14.8f}")
    if extra:
        for sym, xyz in extra:
            lines.append(f"{sym:2s} {xyz[0]:14.8f} {xyz[1]:14.8f} {xyz[2]:14.8f}")
    path.write_text(f"{len(lines)}\n\n" + "\n".join(lines) + "\n")


def co2_coords(c: np.ndarray, axis: np.ndarray) -> list[tuple[str, np.ndarray]]:
    a = axis / (np.linalg.norm(axis) + 1e-12)
    # perpendicular for O-C-O
    tmp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    perp = np.cross(a, tmp)
    perp /= np.linalg.norm(perp) + 1e-12
    r = 1.16
    return [
        ("C", c),
        ("O", c + r * perp),
        ("O", c - r * perp),
    ]


def _outward(mol: Chem.Mol, idx: int, xyz: np.ndarray) -> np.ndarray:
    atom = mol.GetAtomWithIdx(idx)
    nxyz = [xyz[n.GetIdx()] for n in atom.GetNeighbors()]
    if not nxyz:
        return np.array([0.0, 0.0, 1.0])
    mean = np.mean(nxyz, axis=0)
    v = xyz[idx] - mean
    nrm = np.linalg.norm(v)
    if nrm < 1e-6:
        v = np.array([0.0, 0.0, 1.0])
        nrm = 1.0
    return v / nrm


def pose_sites(mol: Chem.Mol, max_poses: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return (tag, carbon_xyz, approach_axis) for CO2 placement."""
    xyz = coords(mol)
    sites: list[tuple[str, np.ndarray, np.ndarray]] = []
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        z = atom.GetAtomicNum()
        has_h = any(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())
        if atom.GetIsAromatic() and z == 7:
            axis = _outward(mol, i, xyz)
            sites.append((f"aromN{i}", xyz[i] + 3.0 * axis, axis))
        elif z == 8 and has_h:
            axis = _outward(mol, i, xyz)
            sites.append((f"OH{i}", xyz[i] + 2.9 * axis, axis))
        elif z == 8 and not has_h:
            axis = _outward(mol, i, xyz)
            sites.append((f"Oc{i}", xyz[i] + 2.9 * axis, axis))
        elif z == 7 and not atom.GetIsAromatic() and has_h:
            axis = _outward(mol, i, xyz)
            sites.append((f"NH{i}", xyz[i] + 3.0 * axis, axis))
    if not sites:
        # fallback: above centroid
        c = xyz.mean(axis=0)
        axis = np.array([0.0, 0.0, 1.0])
        sites.append(("centroid", c + 3.2 * axis, axis))
    # unique-ish by rounding coords
    uniq = []
    seen = set()
    for tag, c, ax in sites:
        key = tuple(np.round(c, 2))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((tag, c, ax))
        if len(uniq) >= max_poses:
            break
    return uniq


def parse_energy(text: str) -> float | None:
    for pat in ENERGY_RE:
        m = pat.search(text)
        if m:
            return float(m.group(1))
    return None


def run_xtb(
    xtb_bin: Path,
    xyz: Path,
    work: Path,
    charge: int,
    timeout: int,
) -> float | None:
    work.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["XTBPATH"] = str(XTBPATH)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    cmd = [
        str(xtb_bin),
        str(xyz.resolve()),
        "--gfn",
        "2",
        "--opt",
        "--chrg",
        str(charge),
        "--cycles",
        "80",
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    e = parse_energy(out)
    if e is not None:
        return e
    energy_file = work / "energy"
    if energy_file.is_file():
        try:
            return float(energy_file.read_text().split()[1])
        except Exception:
            return None
    return None


def _job_id(smi: str) -> str:
    return hashlib.sha1(smi.encode()).hexdigest()[:12]


def score_one(
    smiles: str,
    work_root: Path,
    xtb_bin: Path,
    max_poses: int,
    timeout: int,
    e_co2: float,
) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "smiles": smiles,
            "xtb_eint_kcal_mol": "",
            "n_poses": 0,
            "best_pose": "",
            "status": "parse_fail",
        }
    host = embed_3d(mol)
    if host is None:
        return {
            "smiles": smiles,
            "xtb_eint_kcal_mol": "",
            "n_poses": 0,
            "best_pose": "",
            "status": "embed_fail",
        }
    charge = Chem.GetFormalCharge(mol)
    jid = _job_id(smiles)
    host_dir = work_root / jid / "host"
    host_xyz = host_dir / "host.xyz"
    host_dir.mkdir(parents=True, exist_ok=True)
    mol_to_xyz(host, host_xyz)
    e_host = run_xtb(xtb_bin, host_xyz, host_dir, charge, timeout)
    if e_host is None:
        return {
            "smiles": smiles,
            "xtb_eint_kcal_mol": "",
            "n_poses": 0,
            "best_pose": "",
            "status": "host_xtb_fail",
        }

    sites = pose_sites(host, max_poses)
    best_eint = None
    best_tag = ""
    n_ok = 0
    for k, (tag, cxyz, axis) in enumerate(sites):
        extra = co2_coords(cxyz, axis)
        pdir = work_root / jid / f"pose_{k}"
        pdir.mkdir(parents=True, exist_ok=True)
        pxyz = pdir / "complex.xyz"
        mol_to_xyz(host, pxyz, extra=extra)
        e_c = run_xtb(xtb_bin, pxyz, pdir, charge, timeout)
        if e_c is None:
            continue
        n_ok += 1
        eint = (e_c - e_host - e_co2) * HARTREE_TO_KCAL
        # Clash / dissociated junk (not a bound pose)
        if eint > 20.0 or eint < -40.0:
            continue
        if best_eint is None or eint < best_eint:
            best_eint = eint
            best_tag = tag
    if best_eint is None:
        return {
            "smiles": smiles,
            "xtb_eint_kcal_mol": "",
            "n_poses": 0,
            "best_pose": "",
            "status": "pose_xtb_fail",
        }
    return {
        "smiles": smiles,
        "xtb_eint_kcal_mol": round(float(best_eint), 4),
        "n_poses": n_ok,
        "best_pose": best_tag,
        "status": "ok",
    }


def _score_one_packed(args: tuple) -> dict:
    return score_one(*args)


def co2_energy(xtb_bin: Path, work_root: Path, timeout: int) -> float:
    work = work_root / "_co2"
    work.mkdir(parents=True, exist_ok=True)
    xyz = work / "co2.xyz"
    xyz.write_text(
        "3\n\n"
        "C    0.00000000    0.00000000    0.00000000\n"
        "O    1.16000000    0.00000000    0.00000000\n"
        "O   -1.16000000    0.00000000    0.00000000\n"
    )
    e = run_xtb(xtb_bin, xyz, work, 0, timeout)
    if e is None:
        raise RuntimeError("CO2 xtb energy failed")
    return e


def load_smiles(path: Path) -> list[str]:
    smi_col = None
    out = []
    with path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return out
        for key in ("smiles", "SMILES"):
            if key in reader.fieldnames:
                smi_col = key
                break
        if smi_col is None:
            smi_col = reader.fieldnames[0]
        for row in reader:
            s = (row.get(smi_col) or "").strip()
            if s:
                out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smiles-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--xtb-bin", type=Path, default=XTB_BIN)
    ap.add_argument("--work", type=Path, default=ROOT / "results" / "xtb_ie" / "work")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--max-poses", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--max-mols", type=int, default=0)
    args = ap.parse_args()

    xtb_bin = args.xtb_bin
    if not xtb_bin.is_file():
        raise SystemExit(f"xtb binary not found: {xtb_bin}")
    smiles = load_smiles(args.smiles_csv)
    if args.max_mols:
        smiles = smiles[: args.max_mols]
    args.work.mkdir(parents=True, exist_ok=True)
    print(f"Molecules: {len(smiles)}")
    print(f"xtb: {xtb_bin}")
    e_co2 = co2_energy(xtb_bin, args.work, args.timeout)
    print(f"E(CO2) = {e_co2:.8f} Eh")

    packed = [
        (s, args.work, xtb_bin, args.max_poses, args.timeout, e_co2) for s in smiles
    ]
    rows: list[dict] = []
    n_ok = 0
    with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
        futs = {ex.submit(_score_one_packed, p): p[0] for p in packed}
        done = 0
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            done += 1
            if row["status"] == "ok":
                n_ok += 1
            if done % 10 == 0 or done == len(packed):
                print(f"  {done}/{len(packed)}  ok={n_ok}", flush=True)

    order = {s: i for i, s in enumerate(smiles)}
    rows.sort(key=lambda r: order.get(r["smiles"], 10**9))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["smiles", "xtb_eint_kcal_mol", "n_poses", "best_pose", "status"]
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.out}  ok={n_ok}/{len(rows)}")


if __name__ == "__main__":
    main()
