# PropMolFlow CO₂ Adaptation

Owner adaptations for **CO₂-conditioned** molecule generation and interaction-energy evaluation on top of upstream [PropMolFlow](https://github.com/Liu-Group-UF/PropMolFlow) (geometry-complete flow matching).

This repository is **not** a fork of the full PropMolFlow package. Install / clone upstream PropMolFlow separately, then use the scripts, configs, and `propmolflow/objectives/co2` helpers here for:

- GuacaMol-based **CO₂-heuristic + MW** corpus construction (`scripts/build_co2_large_corpus.py`, `CustomDataset/`)
- Conditioning / sampling helpers (`process_co2_large_cond.py`, `configs/co2_large.yaml`, `scripts/sample_co2_large.py`)
- Post-generation **xTB / DFT IE** scoring and shortlists (`scripts/score_co2_xtb.py`, `results/`)

Large raw SDF corpora, training run directories, and xTB IE dumps are omitted from git; regenerate with the scripts.

## Upstream

PropMolFlow: Liu Group / Nature Computational Science — see the upstream README for install and QM9 training.
