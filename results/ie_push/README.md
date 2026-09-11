# IE-push campaign (aim: DFT CO2 IE < -8 kcal/mol)

## Reality check

- Current DFT benchmark floor: **-7.409 kcal/mol** (`O=[N+]([O-])c1ccnc2[nH]cnc12`).
- Nothing in the benchmark is below -8 yet.
- These candidates are **not** DFT results. They are chemotype-intensified analogs
  for your existing DFT protocol.

## What was generated

| Set | Count |
|-----|------:|
| Benchmark exclusion set | 195 |
| Seeds (IE <= -6.5) | 7 |
| Enumeration (bench-excluded) | 1377 |
| PropMolFlow filtered survivors | 1 |
| Merged unique candidates | 1378 |
| DFT queue | 40 |
| Benchmark overlap in queue | **0** |

## Chemotype filters (hard)

- MW in [100.0, 220.0]
- aromatic N >= 2
- aromatic rings <= 3
- no rings larger than 9 atoms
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
| **A** | any IE < -7.409 | New record (required before claiming progress to -8) |
| **B** | any IE <= -7.7 | Clear push past current floor |
| **C** | any IE < -8.0 | Goal |

### If Tier A but not C

Re-run this script with the new winner as an extra seed (add to parents and re-enumerate).

### If nothing beats -7.409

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
