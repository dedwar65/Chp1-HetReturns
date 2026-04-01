# Welfare Analysis Debug Notes

## Overview
Analysis of welfare effects of different tax schemes (wealth tax vs. capital income tax) on "newborn" agents in HARK-based macroeconomic model. The analysis compares expected lifetime utility (EV) and consumption-equivalent (CE) welfare changes under three scenarios: original (no tax change), wealth tax, and capital income tax.

## Key Files and Structure
- **`Code/parameters.py`**: Model parameters, empirical targets, agent population structure
- **`Code/estimation.py`**: Structural estimation, HARK agent solving and simulation logic
- **`Code/utilities.py`**: `AltIndShockConsumerType` subclass and utility functions
- **`Code/utilities_taxes.py`**: Tax application, Lorenz curve plotting, newborn welfare calculations
- **`Code/taxes_compute.py`**: Main script for applying taxes, re-simulating, and computing welfare comparisons

## Current Status
- **Perpetual Youth (PY) Model**: Implemented with 7 return types
- **Life-Cycle (LC) Model**: Extended to 21 types (3 education × 7 return types)
- **CRRA=1 Issues**: Resolved with small nudge (1.01) in `vNvrsP` calculation when `vFuncBool=True`

## Sign Convention

The current welfare comparison uses the convention

```
CE = exp((W_B - W_A)/S) - 1
```

where policy `A` is the left-hand policy in the label and policy `B` is the right-hand policy. Therefore:

- `WT vs CIT > 0` means the capital income tax is preferred to the wealth tax
- `WT vs CIT < 0` means the wealth tax is preferred to the capital income tax
- `WT vs Original > 0` means the original no-tax benchmark is preferred to the wealth tax
- `CIT vs Original > 0` means the original no-tax benchmark is preferred to the capital income tax

Under the current saved results, the qualitative pattern is economically consistent:

- in both the PY and LC specifications, the lower six return types prefer the capital income tax
- only the highest return type prefers the wealth tax
- within the LC model, this same pattern holds within each education group

## Mathematical Foundation

### Value Function Structure
From Carroll's Buffer Stock Theory:
```
V(m) = max_c {u(c) + β E[V(m')]}
```

In HARK:
```python
vFunc(m) = CRRAutility(vFuncNvrs(m), CRRA)
```

For CRRA=1 (log utility):
```python
vFunc(m) = log(vFuncNvrs(m))
```

### Expected Value for Newborns
```
EV = E[V(m_0)]
```

Where `m_0 = (a_0 + y_0)/p_0` is the initial normalized cash-on-hand.

### Consumption-Equivalent Calculation
For a comparison labeled `A vs B`,
```
CE = exp((W_B - W_A)/S) - 1
```

Where:
- `W_A` = expected value under the left-hand policy
- `W_B` = expected value under the right-hand policy
- `S` = sum of discounted survival probabilities

## Tax Implementation

### Current Tax Rates (1% GDP target)
- **Wealth Tax Rate**: 0.003407 (0.3407%)
- **Capital Income Tax Rate**: 0.051097 (5.1097%)

### Tax Application
**Wealth Tax:**
```
R_WT = R - τ_w
```

**Capital Income Tax:**
```
R_CIT = 1 + (R-1) × (1-τ_c)  if R > 1
R_CIT = R                    if R ≤ 1
```

## Debugging Questions

1. **How is `m_0` computed** for each return type?
2. **How does the tax affect the value function** computation?
3. **Are we correctly computing** the expectation over initial conditions?
4. **Is the `S` calculation correct** for the discounting?
5. **Are the tax rates being applied correctly** to the value function vs. just the returns?

## Revenue Target Analysis

### 5% GDP Target Calculations
- **New Wealth Tax Rate**: 0.01672 (1.672%) - 5x increase
- **New Capital Income Tax Rate**: 0.24875 (24.875%) - 5x increase

### Key Insight
The relative preferences don't change because both tax rates scale by the same factor, but the magnitude of welfare differences will be much larger.

## Next Steps

1. **Keep the sign convention explicit** in tables and text whenever CE comparisons are reported
2. **Verify tax application** to value functions after any future model changes
3. **Check numerical precision** in CE calculations when recalibrating
4. **Regenerate results files and tables** after changes to avoid stale interpretations
5. **Test with 5% revenue target** if a larger-policy experiment is needed

## Files to Examine
- `Code/utilities_taxes.py`: Newborn welfare calculation functions
- `Code/taxes_compute.py`: Main welfare computation logic
- HARK's value function computation methods
- The `S` (discount sum) calculation for log utility

## Economic Constraint
For CRRA=1 (log utility) in infinite horizon: `β * Rfree < 1` is required for a finite value function.

## Results Files
- `Results/Results_taxes/Lognorm_PYrrDistNetWorth_2004_welfare.txt`
- `Results/Results_taxes/Unif_PYrrDistNetWorth_2004_welfare.txt`
- `Results/Results_taxes/Lognorm_LCrrDistNetWorth_2004_welfare.txt`
- `Results/Results_taxes/Unif_LCrrDistNetWorth_2004_welfare.txt`
