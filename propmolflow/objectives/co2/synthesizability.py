"""SCScore synthesizability scorer with package-local weights."""
from __future__ import annotations

from pathlib import Path

from propmolflow.objectives.co2.scscore import SCScorer


def _default_weight_path() -> Path:
    return (
        Path(__file__).resolve().parent
        / "assets"
        / "sa_model"
        / "full_reaxys_model_1024bool"
        / "model.ckpt-10654.as_numpy.json.gz"
    )


class SynthesizabilityScorer:
    """Thin wrapper around SCScorer with PropMolFlow-bundled weights."""

    def __init__(self, model_path: str | Path | None = None):
        self.scorer = SCScorer()
        p = Path(model_path) if model_path is not None else _default_weight_path()
        self.model_path = p
        if not p.exists():
            raise FileNotFoundError(
                f"SCScore weights not found at {p}. "
                "Expected model.ckpt-10654.as_numpy.json.gz under "
                "propmolflow/objectives/co2/assets/sa_model/full_reaxys_model_1024bool/"
            )
        self.scorer.restore(str(p))

    def score(self, smiles: str) -> float:
        _smi, score = self.scorer.get_score_from_smi(smiles)
        try:
            return float(score)
        except (TypeError, ValueError):
            import numpy as np

            return float(np.asarray(score).reshape(-1)[0])
