# CO2-affine large molecules (GuacaMol → PropMolFlow)

Train PropMolFlow from scratch on GuacaMol-derived 3D molecules labeled with the
in-package CO2 heuristic (`co2_heur`) **and** molecular weight (`MW`) as a second
conditioning channel. Do **not** use QM9 checkpoints.

## Objective notes

- `co2_heur` uses **absolute** apol / TopoPSA / basicity (not `/n_HA`), plus LogP /
  HallKierAlpha z-terms, minus soft penalties.
- **No MW soft penalty** in the heuristic — size is steered via the `MW` channel.
- Hard corpus filter still keeps MW ∈ [100, 350] Da at build time.

## Prerequisites

- PropMolFlow env (`uv sync` / `uv pip install -e .`)
- GuacaMol SMILES file (e.g. `data/guacamol/guacamol_v1_train.smiles`)

## 0. (Optional) Recompute absolute REF_STATS

If chemspace filters change:

```bash
uv run python scripts/recompute_co2_ref_stats.py \
  --smiles data/guacamol/guacamol_v1_train.smiles \
  --min-amines 1 --max-heavy 35
```

Paste printed values into `propmolflow/objectives/co2/scoring.py`.

## 1. Build corpus

```bash
uv run python scripts/build_co2_large_corpus.py \
  --smiles data/guacamol/guacamol_v1_train.smiles \
  --output-dir data/co2_large_raw \
  --min-amines 1 \
  --max-heavy 35
```

Writes `co2_large.sdf` / `co2_large.csv` with columns `smiles,co2_heur,MW`.

## 2. Featurize

```bash
uv run python process_co2_large_cond.py --config configs/co2_large.yaml
```

Stores property tensor `(N, 2)` = `[co2_heur, MW]`.

## 3. Train from scratch

```bash
uv run python train.py --config=configs/co2_large.yaml
```

Old single-property checkpoints are incompatible (`property_input_dim=2`).

## 4. Joint sampling targets

```bash
uv run python str2prop_sampler.py \
  --dataset_name co2_large \
  --output_dir_outdis sampling_input/co2_large \
  --output_dir_indis sampling_input/co2_large_in \
  --n_samples_outdis 1000
```

Sets `co2_heur` ≈ train p99 and `MW` = median MW among high-heur train mols.

## 5. Sample

```bash
uv run python scripts/sample_co2_large.py \
  --model_checkpoint runs_co2_large/<run>/checkpoints/<best>.ckpt \
  --n_mols 1000 \
  --analyze
```

## 6. Re-rank by `co2_heur`

```bash
uv run python scripts/rerank_co2_sdf.py \
  --input-sdf sampling_input/co2_large/co2_heur_high.sdf \
  --output-dir sampling_input/co2_large_rerank \
  --top-k 100 \
  --prefer-native-3d
```

## Config notes

| Knob | Value |
|------|--------|
| Properties | `co2_heur`, `MW` |
| Handle method | `sum` |
| Atom map | C,H,N,O,F,Cl,Br,I,S |
| Full train set | `use_full_training_set: true` |
| Batch size | 4 + accumulate 8 (8GB GPUs) |

Smoke test:

```bash
uv run python scripts/check_co2_heur.py
```
