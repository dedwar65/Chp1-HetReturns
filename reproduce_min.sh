#!/usr/bin/env bash
# Quick check (about 2 minutes): perpetual-youth model with a single common
# return (no heterogeneity). Writes Results/Unif_PYrrPointNetWorth_2004Results.txt.
set -euo pipefail

SCPT_DIR=$(cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
cd "$SCPT_DIR"

export MPLBACKEND=Agg
CHP1_SPEC=PYrrPointNetWorth.yaml CHP1_DSTN=Uniform "${PYTHON:-python}" Code/estimation.py
