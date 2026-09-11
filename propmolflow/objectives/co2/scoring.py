"""CO2 physchem heuristic: Mordred/RDKit z-terms minus soft penalties.

``apol`` / ``TopoPSA`` / ``basicity`` use absolute (not per-HA) totals.
MW is not soft-penalized (size is a separate PropMolFlow conditioning channel).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from mordred import Calculator
from mordred.Polarizability import APol
from mordred.EState import AtomTypeEState
from mordred.TopoPSA import TopoPSA
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

from propmolflow.objectives.co2.helpers import (
    amine_floor_excess,
    amine_justified_oh_excess,
    count_amine_n,
    count_oh,
    count_rotatable_bonds,
    high_end_excess,
    max_consecutive_rotatable_bonds,
    min_nonbonded_nn_distance_over_confs,
    mw_scale,
    nn_distance_excess,
    nonbasic_n_excess,
    rot_window_excess,
    substructure_alert_excesses,
)
from propmolflow.objectives.co2.pfc import PolarFocalConcavity
from propmolflow.objectives.co2.synthesizability import SynthesizabilityScorer

# ---------------------------------------------------------------------------
# Constants (identical to MGW co2_reward.py)
# ---------------------------------------------------------------------------

RANGE_PAD = 0.05


def pad_range(
    lo: float, hi: float, *, pad: float = RANGE_PAD
) -> tuple[float, float]:
    span = float(hi) - float(lo)
    return (float(lo) - float(pad) * span, float(hi) + float(pad) * span)


# apol / TopoPSA / basicity are absolute (not /n_HA); stats from
# scripts/recompute_co2_ref_stats.py on gated co2_large chemspace (n=30k).
_BASE_RANGES: dict[str, tuple[float, float]] = {
    "apol": (35.0427, 55.4086),
    "TopoPSA": (21.26, 85.103),
    "basicity": (0.0, 18.5617),
    "LogP": (-0.63, 5.29),
    "HallKierAlpha": (-3.61, -0.08),
    "PFC_composite": (0.35, 0.74),
    "diversity": (0.0, 1.0),
    "HAE": (-0.421, 0.0913),
}

RANGES: dict[str, tuple[float, float]] = {
    key: (lo, hi) if key == "diversity" else pad_range(lo, hi)
    for key, (lo, hi) in _BASE_RANGES.items()
}

OBJECTIVE_CEILINGS: dict[str, tuple[float, float]] = dict(RANGES)

SIGMOID_K = 16.0
Z_SOFT = 3.0

REF_STATS: dict[str, tuple[float, float]] = {
    # Absolute-scale mean/std from recompute_co2_ref_stats.py (gated n=30k).
    "apol": (46.4759, 8.08961),
    "TopoPSA": (51.8569, 27.2543),
    "basicity": (8.76183, 7.67578),
    "LogP": (3.28635, 1.59979),
    "HallKierAlpha": (-2.47535, 0.901032),
    "PFC_composite": (0.597969, 0.132485),
    "diversity": (0.883852, 0.0185346),
    "HAE": (0.0504954, 0.113775),
}

W_TERM = 1.0
W_APOL = W_TERM
W_TPSA = W_TERM
W_BASICITY = W_TERM
W_LOGP = W_TERM
W_HALL_KIER_ALPHA = W_TERM
W_PFC_COMPOSITE = 1.25 * W_TERM

MW_SCALE_LO = 50.0
MW_SCALE_HI = 400.0
MW_FLAT_LO = 100.0
MW_FLAT_HI = 350.0

SA_SCALE_FULL_HI = 3.5
SA_SCALE_ZERO_HI = 5.0
CONSEC_ROT_FULL_HI = 4.0
CONSEC_ROT_ZERO_HI = 7.0
ROT_WINDOW_LO = 3.0
ROT_WINDOW_HI = 6.0
OH_AMINE_FREE = 0.0
AMINE_FLOOR = 3.0

# MW soft penalty removed: size is conditioned separately (property channel MW).
W_SA_PENALTY = 1.0
W_CONSEC_ROT_PENALTY = 1.0
W_ROT_WINDOW_PENALTY = 1.0
W_OH_PENALTY = 2.0
W_NN_PENALTY = 1.0
W_AMINE_FLOOR_PENALTY = 1.0
W_EPOXIDE_PENALTY = 1.0
W_SULFUR_PENALTY = 1.0
W_ESTER_PENALTY = 1.0
W_ACETAL_PENALTY = 1.0
W_AMINAL_PENALTY = 1.0
W_HYDRATE_PENALTY = 1.0
W_HEMIAMINAL_PENALTY = 1.0
W_NONBASIC_N_PENALTY = 1.0
W_PEROXIDE_PENALTY = 1.0
W_PERACID_PENALTY = 1.0
W_CARBOXYLIC_ACID_PENALTY = 1.0
W_AMIDE_PENALTY = 1.0
W_HINDERED_AMINE_PENALTY = 1.0
W_RING_O_PENALTY = 1.0
W_ALKYNE_PENALTY = 2.0
W_FURAN_PENALTY = 1.0
ACETAL_FREE = 1.0
SULFUR_FREE = 0.0
RING_O_FREE = 1.0

NN_DIST_THRESH = 2.8

_ALLOWED_ATOMS = frozenset({"C", "H", "N", "O", "F", "Cl", "Br", "I", "S"})


def sigmoid_to_unit(raw: float, lo: float, hi: float, k: float = SIGMOID_K) -> float:
    span = max(hi - lo, 1e-9)
    t = (raw - lo) / span
    return float(1.0 / (1.0 + math.exp(-k * (t - 0.5))))


def zscore(raw: float, mu: float, sigma: float) -> float:
    z = (float(raw) - float(mu)) / max(float(sigma), 1e-8)
    return float(Z_SOFT * math.tanh(z / Z_SOFT))


def zscore_key(raw: float, key: str, *, use_ceilings: bool = False) -> float:
    x = float(raw)
    if use_ceilings and key in OBJECTIVE_CEILINGS:
        lo, hi = OBJECTIVE_CEILINGS[key]
        x = min(float(hi), max(float(lo), x))
    mu, sigma = REF_STATS[key]
    return zscore(x, mu, sigma)


def sigmoid_key(raw: float, key: str) -> float:
    lo, hi = RANGES[key]
    return sigmoid_to_unit(float(raw), float(lo), float(hi))


def term_score(
    raw: float,
    key: str,
    *,
    use_sigmoid: bool = False,
    use_ceilings: bool = False,
) -> float:
    if use_sigmoid:
        return sigmoid_key(raw, key)
    return zscore_key(raw, key, use_ceilings=use_ceilings)


def _physchem_weight_sum(*, include_pfc: bool) -> float:
    w = W_APOL + W_TPSA + W_BASICITY + W_LOGP + W_HALL_KIER_ALPHA
    if include_pfc:
        w += W_PFC_COMPOSITE
    return float(w)


def _safe(x) -> float:
    return (
        float(x)
        if x is not None and not (isinstance(x, float) and math.isnan(x))
        else 0.0
    )


def _make_mordred_calculator() -> Calculator:
    return Calculator(
        [
            APol(),
            TopoPSA(),
            AtomTypeEState("sum", "aaN"),
            AtomTypeEState("sum", "dNH"),
            AtomTypeEState("sum", "sNH2"),
            AtomTypeEState("sum", "ssNH"),
            AtomTypeEState("sum", "sOH"),
        ],
        ignore_3D=True,
    )


def _embed_min_nn_distance(smi: str, *, random_seed: int = 42) -> float:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return float("nan")
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    params.numThreads = 1
    if AllChem.EmbedMolecule(mol_h, params) != 0:
        return float("nan")
    return float(min_nonbonded_nn_distance_over_confs(mol_h))


@dataclass(frozen=True)
class CO2LocalScore:
    gate_ok: bool
    physchem_z: float
    mw_scale: float
    can: str | None
    n_ha: int = 0
    n_amine: int = 0
    min_nn_distance: float = float("nan")


def score_co2_local(
    smi: str,
    calc: Calculator,
    pfc: PolarFocalConcavity | None,
    *,
    include_pfc: bool = False,
    use_objective_ceilings: bool = False,
    use_sigmoid_reward: bool = False,
) -> CO2LocalScore:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return CO2LocalScore(
            gate_ok=False,
            physchem_z=float("nan"),
            mw_scale=float("nan"),
            can=None,
        )

    n_ha = int(mol.GetNumHeavyAtoms())
    n_amine = int(count_amine_n(mol))
    ok = Chem.GetFormalCharge(mol) == 0 and all(
        a.GetSymbol() in _ALLOWED_ATOMS for a in mol.GetAtoms()
    )
    if not ok:
        return CO2LocalScore(
            gate_ok=False,
            physchem_z=float("nan"),
            mw_scale=float("nan"),
            can=None,
            n_ha=n_ha,
            n_amine=n_amine,
        )

    mw = float(Descriptors.MolWt(mol))
    scale = mw_scale(
        mw,
        lo=MW_SCALE_LO,
        hi=MW_SCALE_HI,
        inner_lo=MW_FLAT_LO,
        inner_hi=MW_FLAT_HI,
    )

    result = calc(mol)
    logp = float(Descriptors.MolLogP(mol))
    alpha = float(Descriptors.HallKierAlpha(mol))
    apol = float(result["apol"])
    tpsa = float(result["TopoPSA(NO)"])
    basicity = (
        _safe(result["SaaN"])
        + _safe(result["SdNH"])
        + _safe(result["SsNH2"])
        + _safe(result["SssNH"])
        + _safe(result["SsOH"])
    )

    ceil = bool(use_objective_ceilings) and not bool(use_sigmoid_reward)
    sig = bool(use_sigmoid_reward)
    pfc_unit = 0.0
    min_nn = float("nan")
    if include_pfc:
        if pfc is None:
            raise ValueError("include_pfc=True requires a PolarFocalConcavity instance")
        try:
            pfc_out = pfc.compute(smi)
            pfc_raw = float(pfc_out["composite"])
            min_nn = float(pfc_out.get("min_nn_distance", float("nan")))
        except Exception:
            pfc_raw = float(REF_STATS["PFC_composite"][0])
            min_nn = float("nan")
        pfc_unit = term_score(
            pfc_raw, "PFC_composite", use_sigmoid=sig, use_ceilings=ceil
        )
    else:
        min_nn = _embed_min_nn_distance(smi)

    bas_u = term_score(basicity, "basicity", use_sigmoid=sig, use_ceilings=ceil)
    tpsa_u = term_score(tpsa, "TopoPSA", use_sigmoid=sig, use_ceilings=ceil)

    if sig:
        numer = (
            W_APOL * term_score(apol, "apol", use_sigmoid=True)
            + W_TPSA * tpsa_u
            + W_BASICITY * bas_u
            + W_LOGP * (1.0 - term_score(logp, "LogP", use_sigmoid=True))
            + W_HALL_KIER_ALPHA
            * term_score(alpha, "HallKierAlpha", use_sigmoid=True)
        )
        if include_pfc:
            numer += W_PFC_COMPOSITE * pfc_unit
        physchem_z = float(numer / _physchem_weight_sum(include_pfc=include_pfc))
    else:
        physchem_z = (
            W_APOL * term_score(apol, "apol", use_ceilings=ceil)
            + W_TPSA * tpsa_u
            + W_BASICITY * bas_u
            + W_LOGP * term_score(logp, "LogP", use_ceilings=ceil) * -1.0
            + W_HALL_KIER_ALPHA
            * term_score(alpha, "HallKierAlpha", use_ceilings=ceil)
            + (W_PFC_COMPOSITE * pfc_unit if include_pfc else 0.0)
        )
    return CO2LocalScore(
        gate_ok=True,
        physchem_z=float(physchem_z),
        mw_scale=float(scale),
        can=Chem.MolToSmiles(mol),
        n_ha=n_ha,
        n_amine=n_amine,
        min_nn_distance=float(min_nn),
    )


def apply_soft_penalties(
    mol,
    can: str,
    physchem_z: float,
    min_nn: float,
    sa_scorer: SynthesizabilityScorer,
) -> float:
    """Return physchem_z − Σ(W × excess)."""
    sa_ex = 0.0
    crot_ex = 0.0
    rot_win_ex = 0.0
    oh_ex = 0.0
    amine_floor_ex = 0.0
    epox_ex = sulfur_ex = ester_ex = acetal_ex = 0.0
    aminal_ex = hydrate_ex = hemiaminal_ex = 0.0
    peroxide_ex = peracid_ex = carboxylic_ex = amide_ex = 0.0
    hindered_ex = ring_o_ex = alkyne_ex = furan_ex = 0.0
    nonbasic_n_ex = 0.0
    nn_ex = nn_distance_excess(float(min_nn), thresh=NN_DIST_THRESH)

    if mol is not None and can is not None:
        try:
            sa = float(sa_scorer.score(can))
        except Exception:
            sa = SA_SCALE_ZERO_HI
        sa_ex = high_end_excess(
            sa, full_hi=SA_SCALE_FULL_HI, zero_hi=SA_SCALE_ZERO_HI
        )
        crot = max_consecutive_rotatable_bonds(mol)
        crot_ex = high_end_excess(
            float(crot),
            full_hi=CONSEC_ROT_FULL_HI,
            zero_hi=CONSEC_ROT_ZERO_HI,
        )
        n_rot = float(count_rotatable_bonds(mol))
        rot_win_ex = rot_window_excess(n_rot, lo=ROT_WINDOW_LO, hi=ROT_WINDOW_HI)
        n_am = float(count_amine_n(mol))
        oh_ex = amine_justified_oh_excess(
            float(count_oh(mol)), n_am, free=OH_AMINE_FREE
        )
        amine_floor_ex = amine_floor_excess(n_am, floor=AMINE_FLOOR)
        alerts = substructure_alert_excesses(
            mol,
            acetal_free=ACETAL_FREE,
            sulfur_free=SULFUR_FREE,
            ring_o_free=RING_O_FREE,
        )
        epox_ex = float(alerts["epoxide_aziridine"])
        sulfur_ex = float(alerts["sulfur"])
        ester_ex = float(alerts["ester"])
        acetal_ex = float(alerts["cyclic_acetal"])
        aminal_ex = float(alerts["aminal"])
        hydrate_ex = float(alerts["hydrate"])
        hemiaminal_ex = float(alerts["hemiaminal"])
        peroxide_ex = float(alerts["peroxide"])
        peracid_ex = float(alerts["peracid"])
        carboxylic_ex = float(alerts["carboxylic_acid"])
        amide_ex = float(alerts["amide"])
        hindered_ex = float(alerts["hindered_amine_alpha"])
        ring_o_ex = float(alerts["ring_oxygen"])
        alkyne_ex = float(alerts["alkyne"])
        furan_ex = float(alerts["furan"])
        nonbasic_n_ex = float(nonbasic_n_excess(mol))

    penalty = (
        W_SA_PENALTY * sa_ex
        + W_CONSEC_ROT_PENALTY * crot_ex
        + W_ROT_WINDOW_PENALTY * rot_win_ex
        + W_OH_PENALTY * oh_ex
        + W_NN_PENALTY * nn_ex
        + W_AMINE_FLOOR_PENALTY * amine_floor_ex
        + W_EPOXIDE_PENALTY * epox_ex
        + W_SULFUR_PENALTY * sulfur_ex
        + W_ESTER_PENALTY * ester_ex
        + W_ACETAL_PENALTY * acetal_ex
        + W_AMINAL_PENALTY * aminal_ex
        + W_HYDRATE_PENALTY * hydrate_ex
        + W_HEMIAMINAL_PENALTY * hemiaminal_ex
        + W_PEROXIDE_PENALTY * peroxide_ex
        + W_PERACID_PENALTY * peracid_ex
        + W_CARBOXYLIC_ACID_PENALTY * carboxylic_ex
        + W_AMIDE_PENALTY * amide_ex
        + W_HINDERED_AMINE_PENALTY * hindered_ex
        + W_RING_O_PENALTY * ring_o_ex
        + W_ALKYNE_PENALTY * alkyne_ex
        + W_FURAN_PENALTY * furan_ex
        + W_NONBASIC_N_PENALTY * nonbasic_n_ex
    )
    return float(physchem_z) - float(penalty)


class CO2HeurScorer:
    """Per-molecule CO2 heuristic for FlowMol labeling / reranking."""

    def __init__(
        self,
        *,
        include_pfc: bool = False,
        use_objective_ceilings: bool = False,
        use_sigmoid_reward: bool = False,
        pfc_n_conformers: int = 2,
        pfc_seed: int = 42,
    ):
        self.include_pfc = bool(include_pfc)
        self.use_objective_ceilings = bool(use_objective_ceilings)
        self.use_sigmoid_reward = bool(use_sigmoid_reward)
        self._calc = _make_mordred_calculator()
        self._sa = SynthesizabilityScorer()
        self._pfc: PolarFocalConcavity | None = None
        if self.include_pfc:
            self._pfc = PolarFocalConcavity(
                conformer_seed=int(pfc_seed),
                n_conformers=int(pfc_n_conformers),
                embed_num_threads=1,
            )

    def score_smiles(self, smi: str) -> float:
        local = score_co2_local(
            smi,
            self._calc,
            self._pfc,
            include_pfc=self.include_pfc,
            use_objective_ceilings=self.use_objective_ceilings,
            use_sigmoid_reward=self.use_sigmoid_reward,
        )
        if not local.gate_ok or local.can is None:
            return float("nan")
        mol = Chem.MolFromSmiles(local.can)
        return apply_soft_penalties(
            mol, local.can, local.physchem_z, local.min_nn_distance, self._sa
        )

    def score_smiles_batch(self, smiles_list: list[str]) -> list[float]:
        return [self.score_smiles(s) for s in smiles_list]


def score_co2_heur(smi: str, *, include_pfc: bool = False) -> float:
    """Convenience: one-shot score (builds a scorer; prefer ``CO2HeurScorer`` for batches)."""
    return CO2HeurScorer(include_pfc=include_pfc).score_smiles(smi)
