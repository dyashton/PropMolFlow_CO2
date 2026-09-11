#!/usr/bin/env python3
"""Minimal sanity check for propmolflow.objectives.co2 (absolute physchem)."""
from __future__ import annotations

import math
import sys

from propmolflow.objectives.co2 import CO2HeurScorer, score_co2_heur


def main() -> int:
    scorer = CO2HeurScorer(include_pfc=False)

    good = "NCCNCCN"
    s = scorer.score_smiles(good)
    assert math.isfinite(s), f"expected finite score for {good}, got {s}"
    assert math.isfinite(score_co2_heur(good)), "score_co2_heur should match finite"

    charged = "[NH3+]CCN"
    s_bad = scorer.score_smiles(charged)
    assert math.isnan(s_bad), f"charged should gate to NaN, got {s_bad}"

    invalid = "not_a_smiles"
    assert math.isnan(scorer.score_smiles(invalid)), "invalid SMILES → NaN"

    batch = ["NCCN", "NCCNCCN", "CCO"]
    scores = scorer.score_smiles_batch(batch)
    singles = [scorer.score_smiles(x) for x in batch]
    for a, b in zip(scores, singles):
        if math.isnan(a) and math.isnan(b):
            continue
        assert a == b, f"batch/single mismatch: {a} vs {b}"

    # Larger polyamine should not be dominated solely by /n_HA peanut bias:
    # absolute basicity/TPSA favors more functional groups at larger size.
    small = scorer.score_smiles("NCCN")
    large = scorer.score_smiles("NCCNCCNCCN")
    assert math.isfinite(small) and math.isfinite(large)
    assert large > small, f"expected larger amine {large} > small {small}"

    print(f"ok: {good} → {s:.4f}; charged gated; batch==singles; large>small")
    return 0


if __name__ == "__main__":
    sys.exit(main())
