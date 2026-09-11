#!/usr/bin/env python3
"""Sample PropMolFlow conditioned on high co2_heur + target MW.

Thin wrapper around sample_condition.py with co2_large dual-property defaults.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model_checkpoint",
        type=Path,
        required=True,
        help="Trained co2_large checkpoint (.ckpt)",
    )
    p.add_argument("--n_mols", type=int, default=1000)
    p.add_argument("--max_batch_size", type=int, default=32)
    p.add_argument("--n_timesteps", type=int, default=100)
    p.add_argument(
        "--properties_handle_method",
        type=str,
        default="sum",
        help="Must match training config (configs/co2_large.yaml uses sum)",
    )
    p.add_argument(
        "--target",
        type=float,
        default=None,
        help="Raw co2_heur target. Default: from chosen_target_values.json",
    )
    p.add_argument(
        "--target-mw",
        type=float,
        default=None,
        help="Raw MW target. Default: from chosen_target_values.json",
    )
    p.add_argument(
        "--number_of_atoms",
        type=Path,
        default=Path("sampling_input/co2_large/ood_n_atoms_co2_heur.npy"),
    )
    p.add_argument(
        "--normalization_file_path",
        type=Path,
        default=Path("data/co2_large/train_data_property_normalization.pt"),
    )
    p.add_argument(
        "--output_file",
        type=Path,
        default=Path("sampling_input/co2_large/co2_heur_high.sdf"),
    )
    p.add_argument("--analyze", action="store_true")
    p.add_argument(
        "--targets_json",
        type=Path,
        default=Path("sampling_input/co2_large/chosen_target_values.json"),
    )
    args = p.parse_args()

    targets = {}
    if args.targets_json.is_file():
        targets = json.loads(args.targets_json.read_text())

    target = args.target
    if target is None:
        if "co2_heur" in targets:
            target = float(targets["co2_heur"])
        else:
            raise SystemExit(
                "Pass --target or run: python str2prop_sampler.py --dataset_name co2_large "
                f"--output_dir_outdis sampling_input/co2_large --output_dir_indis sampling_input/co2_large_in"
            )

    target_mw = args.target_mw
    if target_mw is None:
        if "MW" in targets:
            target_mw = float(targets["MW"])
        else:
            raise SystemExit("Pass --target-mw or ensure chosen_target_values.json has MW")

    cmd = [
        sys.executable,
        str(root / "sample_condition.py"),
        "--model_checkpoint",
        str(args.model_checkpoint),
        "--n_mols",
        str(args.n_mols),
        "--max_batch_size",
        str(args.max_batch_size),
        "--n_timesteps",
        str(args.n_timesteps),
        "--properties_handle_method",
        args.properties_handle_method,
        "--properties_for_sampling",
        str(target),
        str(target_mw),
        "--number_of_atoms",
        str(args.number_of_atoms),
        "--property_name",
        "co2_heur",
        "MW",
        "--normalization_file_path",
        str(args.normalization_file_path),
        "--output_file",
        str(args.output_file),
    ]
    if args.analyze:
        cmd.append("--analyze")

    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd, cwd=str(root)))


if __name__ == "__main__":
    main()
