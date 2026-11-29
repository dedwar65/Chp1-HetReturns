#!/usr/bin/env bash
# Reproduce all computational results in "Heterogeneous Returns and the
# Distribution of Wealth" (Decory Edwards).
#
# Usage:  bash reproduce.sh
# Requires Python 3.10 with the packages pinned in binder/requirements.txt
# (see README.md), or run inside the Docker image built from Dockerfile.
set -euo pipefail

SCPT_DIR=$(cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
cd "$SCPT_DIR"

export MPLBACKEND=Agg        # no display needed
PY=${PYTHON:-python}

step() { echo; echo "=== $* ==="; }

# 1. Estimate the distribution of returns (Results/, Figures/, Tables/*.png)
for spec in PYrrPointNetWorth PYrrDistNetWorth LCrrPointNetWorth LCrrDistNetWorth; do
    step "Estimation: Uniform ${spec}"
    CHP1_SPEC=${spec}.yaml CHP1_DSTN=Uniform "$PY" Code/estimation.py
done
for spec in PYrrPointNetWorth PYrrDistNetWorth LCrrDistNetWorth; do
    step "Estimation: Lognormal ${spec}"
    CHP1_SPEC=${spec}.yaml CHP1_DSTN=Lognormal "$PY" Code/estimation.py
done

# 2. Wealth tax vs capital income tax (Results/Results_taxes/, Figures/Figures_taxes/)
#    Uses the estimates written by step 1.
for dstn in Uniform Lognormal; do
    for spec in PYrrDistNetWorth LCrrDistNetWorth; do
        step "Taxes: ${dstn} ${spec}"
        CHP1_SPEC=${spec}.yaml CHP1_DSTN=${dstn} "$PY" Code/taxes_compute.py
    done
done

# 3. Deposit elasticities (Results/elasticities_2004.txt)
step "Elasticities"
"$PY" Code/elasticity_compute_new.py

# 4. MPC-by-wealth-decile comparison figures (Tables/*MPC_by_WealthDecile_compare.*)
step "MPC figures"
"$PY" Code/more_figures.py

step "Done. See Results/, Figures/ and Tables/."
