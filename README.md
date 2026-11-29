# Heterogeneous Returns and the Distribution of Wealth

**Brief description**: A buffer-stock model with heterogeneous rates of return,
estimated by simulated method of moments to match the 2004 SCF wealth
distribution, with an analysis of wealth taxes and capital income taxes.

**Author**: Decory Edwards, Johns Hopkins University

**Keywords**: heterogeneous returns, wealth inequality, marginal propensity to
consume, wealth tax, capital income tax, HARK

Paper and code for the first chapter of my dissertation (job market paper).

**Code changes for reproducibility**: three small changes to `Code/` let
`reproduce.sh` run every specification without hand edits. Defaults are unchanged. Exact
locations and reasons: [`REMARK_CODE_CHANGES.md`](REMARK_CODE_CHANGES.md).

---

## Quick start

### Docker

```bash
docker build -t chp1-hetreturns .
docker run --rm -v "$(pwd)/Results:/app/Results" chp1-hetreturns              # full reproduction
docker run --rm -v "$(pwd)/Results:/app/Results" chp1-hetreturns ./reproduce_min.sh   # quick check
```

### Native (Python 3.10)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r binder/requirements.txt
bash reproduce.sh          # full reproduction
bash reproduce_min.sh      # quick check
```

### Conda

```bash
conda env create -f binder/environment.yml
conda activate chp1-hetreturns
bash reproduce.sh
```

---

## Contents

1. [Abstract](#abstract)
2. [Overview](#overview)
3. [Installation](#installation)
4. [Reproduction](#reproduction)
5. [Code organization](#code-organization)
6. [Changing specifications and parameters](#changing-specifications-and-parameters)
7. [Output guide](#output-guide)
8. [System requirements and runtime](#system-requirements-and-runtime)
9. [Citation](#citation)

---

## Abstract

Empirical evidence shows that individuals face widely varying returns on their
assets. This heterogeneity has important implications for modeling wealth
inequality. I incorporate heterogeneity in returns into a standard
heterogeneous-agent model, and find the distribution required to match the
empirical wealth distribution. Introducing return heterogeneity yields a much
better match to the wealth moments measured using Survey of Consumer Finances
(SCF) data than assuming homogeneous returns. In particular, the bottom 60% of
the wealth distribution is matched well enough that the aggregate marginal
propensity to consume will be aligned with modest estimates. I also compare a
wealth tax and a capital income tax set to raise equal revenue. A capital income
tax reduces wealth inequality more by targeting high-return households, but each
policy entails different welfare trade-offs across the return distribution.
Final exercises estimate a lognormal distribution of returns and interpret the
required return heterogeneity as arising from banking-sector frictions.

---

## Overview

### Research question

What distribution of returns across households does a standard buffer-stock
model need in order to match the U.S. wealth distribution, and what does that
distribution imply for MPCs and for the comparison of wealth and capital income
taxes?

### Methods

- **Model**: HARK's `IndShockConsumerType` (through the subclass
  `AltIndShockConsumerType` in `Code/utilities.py`), with log utility, permanent
  and transitory income shocks, unemployment, and mortality. Perpetual-youth
  and life-cycle (three education groups) versions.
- **Return heterogeneity**: seven return types, from a uniform (main results) or
  lognormal (robustness) distribution with a center and a spread.
- **Estimation**: for each spread, the center is set so that the simulated
  capital-to-output ratio equals 3; the spread minimizes the distance between
  simulated and SCF 2004 Lorenz shares at the 20th, 40th, 60th, and 80th
  percentiles of net worth. "Point" specifications impose a single common return.
- **Taxes**: a wealth tax and a capital income tax, each raising revenue equal to
  1% of GDP, compared on wealth inequality and on newborn welfare by return type.

### Key results

- Heterogeneous returns fit the SCF Lorenz shares far better than a common
  return, especially in the bottom 60% of the distribution.
- Untargeted MPCs by wealth decile are in line with modest empirical estimates.
- A capital income tax reduces wealth inequality more than a revenue-equivalent
  wealth tax, with different welfare effects across return types.

---

## Installation

### Option 1: Docker

1. Install Docker from https://www.docker.com/ and check `docker --version`.
2. Build the image from the repository root: `docker build -t chp1-hetreturns .`

### Option 2: pip and a virtual environment

1. Install Python 3.10.
2. `python3.10 -m venv .venv && source .venv/bin/activate`
3. `pip install -r binder/requirements.txt`
4. Check: `python -c "import HARK; print(HARK.__version__)"` prints `0.16.0`.

### Option 3: Conda

1. `conda env create -f binder/environment.yml`
2. `conda activate chp1-hetreturns`

### Dependencies

- Python 3.10.
- `binder/requirements.txt` is the lockfile: every package pinned with `==`,
  including `econ-ark==0.16.0` (HARK), `numpy==2.2.6`, `scipy==1.15.3`,
  `pandas==2.3.3`, and `matplotlib==3.10.9`.
- `binder/requirements.in` lists the direct dependencies; the lockfile is
  regenerated with
  `uv pip compile binder/requirements.in --python-version 3.10 -o binder/requirements.txt`.

---

## Reproduction

### Full reproduction

```bash
bash reproduce.sh
```

`reproduce.sh` runs, in order:

1. `Code/estimation.py` for seven specifications: uniform returns
   (`PYrrPointNetWorth`, `PYrrDistNetWorth`, `LCrrPointNetWorth`,
   `LCrrDistNetWorth`) and lognormal returns (`PYrrPointNetWorth`,
   `PYrrDistNetWorth`, `LCrrDistNetWorth`).
2. `Code/taxes_compute.py` for the four distribution specifications, using the
   estimates from step 1.
3. `Code/elasticity_compute_new.py` for the deposit-rate elasticities.
4. `Code/more_figures.py` for the MPC-by-wealth-decile comparison figures.

The script stops at the first error.

### Quick check

```bash
bash reproduce_min.sh
```

Estimates the perpetual-youth model with one common return and writes
`Results/Unif_PYrrPointNetWorth_2004Results.txt`. Expected first line:
`Estimate is center=1.0602402176127366, spread=0.0`.

### One step at a time

```bash
CHP1_SPEC=PYrrDistNetWorth.yaml CHP1_DSTN=Uniform python Code/estimation.py
CHP1_SPEC=PYrrDistNetWorth.yaml CHP1_DSTN=Uniform python Code/taxes_compute.py
```

---

## Code organization

| File | Role |
|---|---|
| `Code/parameters.py` | Loads the specification, the SCF data, and the targets; builds the agent population |
| `Code/estimation.py` | Estimates the center and spread of returns; writes results, figures, and MPC statistics |
| `Code/utilities.py` | `AltIndShockConsumerType`, Lorenz shares, empirical moments |
| `Code/taxes_compute.py` | Wealth tax versus capital income tax |
| `Code/utilities_taxes.py`, `Code/value_functions.py` | Helpers for the tax and welfare calculations |
| `Code/elasticity_compute_new.py` | Deposit-rate elasticities implied by the estimated returns |
| `Code/more_figures.py` | MPC-by-wealth-decile comparison figures |
| `Specifications/*.yaml` | One file per specification; `PerpetualYouthDict.yaml` and `LifecycleDict.yaml` hold the base calibration |
| `Data/scf_processed_dc.csv` | Processed SCF data (net worth, income, weights, age) |
| `Data/EducMortAdj.txt` | Education adjustment to mortality for the life-cycle model |
| `Chp1.tex`, `Subfiles/` | The paper |

---

## Changing specifications and parameters

- **Specification**: set `CHP1_SPEC` to a file name in `Specifications/`
  (default `PYrrPointNetWorth.yaml`).
- **Return distribution**: set `CHP1_DSTN` to `Uniform` or `Lognormal`
  (default: the value in the specification file).
- **Calibration**: edit `Specifications/PerpetualYouthDict.yaml` or
  `Specifications/LifecycleDict.yaml` (discount factor, CRRA, income shocks,
  borrowing limit, and so on).
- **Search ranges and targets**: `center_range`, `spread_range`, and
  `TargetPercentiles` in each specification file.
- **Parallel workers**: `CHP1_JOBS` sets how many agent types are solved and
  simulated at once (default 8). Each worker uses about 0.7 GB of memory, so on
  a machine with 8 GB of RAM or less use `CHP1_JOBS=2`.
- **Number of agents**: `AgentsPerType` in each specification file (10,000 by
  default). Fewer agents run faster but give noisier estimates.

---

## Output guide

| Output | Paper |
|---|---|
| `Results/{Unif,Lognorm}_*_2004Results.txt` | Estimates, wealth shares, and MPCs (wealth-distribution tables) |
| `Figures/*_2004Plot.png` | Simulated versus SCF Lorenz curves |
| `Tables/Sim_Lorenz_by_age_*.png`, `Tables/Emp_Lorenz_by_age_2004.png` | Lorenz shares by age |
| `Results/Results_taxes/*_2004.txt` | Tax rates and Lorenz shares under each tax (tax-results tables) |
| `Results/Results_taxes/*_2004_welfare.txt` | Welfare by return type (per-type welfare tables) |
| `Figures/Figures_taxes/*_lorenz_comparison.png` | Lorenz curves under each tax |
| `Results/elasticities_2004.txt` | Deposit-rate elasticities (elasticity tables) |
| `Tables/*MPC_by_WealthDecile_compare.{png,pdf}` | MPC by wealth decile figures |

The LaTeX tables in `Tables/*.tex` are filled from these result files.

---

## System requirements and runtime

- Tested on Linux (x86_64), 2 CPU cores, 7 GB RAM, Python 3.10.20.
- Memory: each parallel worker uses about 0.7 GB. With the default of 8 workers,
  allow about 8 GB; set `CHP1_JOBS=2` on smaller machines.
- `reproduce_min.sh`: about 2 minutes.
- `reproduce.sh`: depends mainly on the number of cores, because each
  heterogeneous-return estimation solves and simulates seven agent types at
  every evaluation. On the 2-core test machine with `CHP1_JOBS=1`, one
  evaluation takes about 25 seconds and one estimation needs a few hundred
  evaluations.

---

## Citation

See `CITATION.cff`, or cite as:

Edwards, Decory. "Heterogeneous Returns and the Distribution of Wealth."
Working paper, Johns Hopkins University. https://github.com/dedwar65/Chp1-HetReturns

## License

Code: MIT (see `LICENSE`).
