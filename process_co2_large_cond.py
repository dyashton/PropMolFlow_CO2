#!/usr/bin/env python3
"""Process co2_large SDF+CSV into PropMolFlow training tensors (CustomDataset style)."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from rdkit import Chem

from propmolflow.data_processing.geom import MoleculeFeaturizer
from propmolflow.utils.dataset_stats import compute_p_c_given_a

PROPERTY_NAMES = ["co2_heur", "MW"]


def parse_args():
    p = argparse.ArgumentParser(description="Process co2_large geometry + co2_heur labels")
    p.add_argument("--config", type=Path, required=True, help="config YAML path")
    p.add_argument("--chunk_size", type=int, default=1000)
    p.add_argument("--n_cpus", type=int, default=1)
    return p.parse_args()


def process_all_molecules(dataset_config, args):
    raw_dir = Path(dataset_config["raw_data_dir"])
    sdf_file = raw_dir / "co2_large.sdf"

    mol_features = {
        "positions": [],
        "atom_types": [],
        "atom_charges": [],
        "bond_types": [],
        "bond_idxs": [],
        "smiles": [],
    }
    valid_mol_idxs = []
    all_bond_order_counts = torch.zeros(5, dtype=torch.int64)

    mol_reader = Chem.SDMolSupplier(str(sdf_file), removeHs=False, sanitize=True)
    mol_featurizer = MoleculeFeaturizer(dataset_config["atom_map"], n_cpus=args.n_cpus)

    all_mols = []
    chunk_indices = []
    chunk_size = args.chunk_size

    for global_idx, mol in enumerate(mol_reader):
        if mol is None:
            continue
        all_mols.append(mol)
        chunk_indices.append(global_idx)

        if len(all_mols) == chunk_size:
            (
                positions,
                atom_types,
                atom_charges,
                bond_types,
                bond_idxs,
                _num_failed,
                bond_counts,
                failed_chunk_idxs,
            ) = mol_featurizer.featurize_molecules(all_mols)

            for i in range(len(chunk_indices)):
                if i not in failed_chunk_idxs:
                    valid_mol_idxs.append(chunk_indices[i])
                    success_idx = i - sum(j < i for j in failed_chunk_idxs)
                    mol_features["positions"].append(positions[success_idx])
                    mol_features["atom_types"].append(atom_types[success_idx])
                    mol_features["atom_charges"].append(atom_charges[success_idx])
                    mol_features["bond_types"].append(bond_types[success_idx])
                    mol_features["bond_idxs"].append(bond_idxs[success_idx])
                    mol_features["smiles"].append(
                        Chem.MolToSmiles(all_mols[i], isomericSmiles=True)
                    )

            all_bond_order_counts += bond_counts
            all_mols = []
            chunk_indices = []

    if all_mols:
        (
            positions,
            atom_types,
            atom_charges,
            bond_types,
            bond_idxs,
            _num_failed,
            bond_counts,
            failed_chunk_idxs,
        ) = mol_featurizer.featurize_molecules(all_mols)

        for i in range(len(all_mols)):
            if i not in failed_chunk_idxs:
                valid_mol_idxs.append(chunk_indices[i])
                success_idx = i - sum(j < i for j in failed_chunk_idxs)
                mol_features["positions"].append(positions[success_idx])
                mol_features["atom_types"].append(atom_types[success_idx])
                mol_features["atom_charges"].append(atom_charges[success_idx])
                mol_features["bond_types"].append(bond_types[success_idx])
                mol_features["bond_idxs"].append(bond_idxs[success_idx])
                mol_features["smiles"].append(
                    Chem.MolToSmiles(all_mols[i], isomericSmiles=True)
                )

        all_bond_order_counts += bond_counts

    return mol_features, valid_mol_idxs, all_bond_order_counts


def process_split(split_features, split_df, split_name, split_bond_counts, dataset_config):
    output_dir = Path(dataset_config["processed_data_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    all_positions = split_features["positions"]
    all_atom_types = split_features["atom_types"]
    all_atom_charges = split_features["atom_charges"]
    all_bond_types = split_features["bond_types"]
    all_bond_idxs = split_features["bond_idxs"]
    all_smiles = split_features["smiles"]
    all_bond_order_counts = split_bond_counts

    n_atoms_list = torch.tensor([x.shape[0] for x in all_positions])
    n_bonds_list = torch.tensor([x.shape[0] for x in all_bond_idxs])

    all_positions = torch.concatenate(all_positions, dim=0)
    all_atom_types = torch.concatenate(all_atom_types, dim=0)
    all_atom_charges = torch.concatenate(all_atom_charges, dim=0)
    all_bond_types = torch.concatenate(all_bond_types, dim=0)
    all_bond_idxs = torch.concatenate(all_bond_idxs, dim=0)

    node_idx_array = torch.zeros((len(n_atoms_list), 2), dtype=torch.int32)
    node_idx_array[:, 1] = torch.cumsum(n_atoms_list, dim=0)
    node_idx_array[1:, 0] = node_idx_array[:-1, 1]

    edge_idx_array = torch.zeros((len(n_bonds_list), 2), dtype=torch.int32)
    edge_idx_array[:, 1] = torch.cumsum(n_bonds_list, dim=0)
    edge_idx_array[1:, 0] = edge_idx_array[:-1, 1]

    all_positions = all_positions.type(torch.float32)
    all_atom_charges = all_atom_charges.type(torch.int32)
    all_bond_idxs = all_bond_idxs.type(torch.int32)

    for name in PROPERTY_NAMES:
        if name not in split_df.columns:
            raise ValueError(f"CSV must contain column {name}")

    # (N, 2): PROPERTY_MAP co2_heur=0, MW=1
    properties_tensor = torch.tensor(
        split_df[PROPERTY_NAMES].values, dtype=torch.float32
    )
    properties_mean = properties_tensor.mean(dim=0)
    properties_std = properties_tensor.std(dim=0).clamp_min(1e-8)

    normalization_params = {
        "mean": properties_mean,
        "std": properties_std,
        "property_names": list(PROPERTY_NAMES),
    }

    data_dict = {
        "smiles": all_smiles,
        "positions": all_positions,
        "atom_types": all_atom_types,
        "atom_charges": all_atom_charges,
        "bond_types": all_bond_types,
        "bond_idxs": all_bond_idxs,
        "node_idx_array": node_idx_array,
        "edge_idx_array": edge_idx_array,
        "properties": properties_tensor,
        "property_names": list(PROPERTY_NAMES),
    }

    torch.save(data_dict, output_dir / f"{split_name}_processed.pt")
    torch.save(normalization_params, output_dir / f"{split_name}_property_normalization.pt")

    n_atoms, counts = torch.unique(n_atoms_list, return_counts=True)
    torch.save((n_atoms, counts), output_dir / f"{split_name}_n_atoms_histogram.pt")

    p_a = all_atom_types.sum(dim=0)
    p_a = p_a / p_a.sum()
    p_e = all_bond_order_counts / all_bond_order_counts.sum()
    charge_vals, charge_counts = torch.unique(all_atom_charges, return_counts=True)
    p_c = torch.zeros(6, dtype=torch.float32)
    for c_val, c_count in zip(charge_vals, charge_counts):
        p_c[c_val + 2] = c_count
    p_c = p_c / p_c.sum()
    p_c_given_a = compute_p_c_given_a(
        all_atom_charges, all_atom_types, dataset_config["atom_map"]
    )
    torch.save((p_a, p_c, p_e, p_c_given_a), output_dir / f"{split_name}_marginal_dists.pt")

    with open(output_dir / f"{split_name}_smiles.pkl", "wb") as f:
        pickle.dump(all_smiles, f)


def get_split_features(indices, mol_features):
    return {
        "positions": [mol_features["positions"][i] for i in indices],
        "atom_types": [mol_features["atom_types"][i] for i in indices],
        "atom_charges": [mol_features["atom_charges"][i] for i in indices],
        "bond_types": [mol_features["bond_types"][i] for i in indices],
        "bond_idxs": [mol_features["bond_idxs"][i] for i in indices],
        "smiles": [mol_features["smiles"][i] for i in indices],
    }


def get_bond_counts_with_unbonded(bond_types, atom_types):
    bond_counts = torch.zeros(5, dtype=torch.int64)
    unique_types, counts = torch.unique(bond_types, return_counts=True)
    for type_idx, count in zip(unique_types, counts):
        bond_counts[type_idx] += count
    n_atoms = atom_types.shape[0]
    n_pairs = n_atoms * (n_atoms - 1) // 2
    n_unbonded = n_pairs - bond_types.shape[0]
    bond_counts[0] = n_unbonded
    return bond_counts


def get_split_bond_counts(bond_types_list, atom_types_list):
    total = torch.zeros(5, dtype=torch.int64)
    for bond_types, atom_types in zip(bond_types_list, atom_types_list):
        total += get_bond_counts_with_unbonded(bond_types, atom_types)
    return total


if __name__ == "__main__":
    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    dataset_config = config["dataset"]
    if dataset_config["dataset_name"] != "co2_large":
        raise ValueError("This script only works with dataset_name: co2_large")

    csv_file = Path(dataset_config["raw_data_dir"]) / "co2_large.csv"
    df = pd.read_csv(csv_file)
    for name in PROPERTY_NAMES:
        if name not in df.columns:
            raise ValueError(f"CSV must contain column {name}")

    mol_features, valid_mol_idxs, _ = process_all_molecules(dataset_config, args)

    n_samples = len(valid_mol_idxs)
    n_train = int(0.8 * n_samples)
    n_train_half = n_train // 2
    n_test = int(0.1 * n_samples)
    n_val = n_samples - (n_train + n_test)

    print(f"train={n_train} train_a/b={n_train_half} val={n_val} test={n_test}")

    np.random.seed(42)
    shuffled = np.random.permutation(n_samples)
    train_idx = shuffled[:n_train]
    train_a_idx = shuffled[:n_train_half]
    train_b_idx = shuffled[n_train_half:n_train]
    val_idx = shuffled[n_train : n_train + n_val]
    test_idx = shuffled[n_train + n_val :]

    train_mol_idx = [valid_mol_idxs[i] for i in train_idx]
    np.save(Path(dataset_config["raw_data_dir"]) / "train_mol_idxs.npy", train_mol_idx)

    splits = [
        ("train_data", train_idx, [valid_mol_idxs[i] for i in train_idx]),
        ("train_a_data", train_a_idx, [valid_mol_idxs[i] for i in train_a_idx]),
        ("train_b_data", train_b_idx, [valid_mol_idxs[i] for i in train_b_idx]),
        ("val_data", val_idx, [valid_mol_idxs[i] for i in val_idx]),
        ("test_data", test_idx, [valid_mol_idxs[i] for i in test_idx]),
    ]

    for split_name, feat_idx, mol_idx in splits:
        feats = get_split_features(feat_idx, mol_features)
        split_df = df.iloc[mol_idx]
        bond_counts = get_split_bond_counts(feats["bond_types"], feats["atom_types"])
        process_split(feats, split_df, split_name, bond_counts, dataset_config)
