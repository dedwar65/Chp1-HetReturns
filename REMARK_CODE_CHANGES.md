# Code changes made for the REMARK

Branch: `remark-tier2`. Compared with `main` at commit `ce1cfac`.

**Why.** Before these changes, running each specification meant editing files by hand: line 28 of `Code/parameters.py` (which specification), the `DstnType` line in the specification YAML (uniform or lognormal), and the commented-out center and spread in `Code/taxes_compute.py`. A REMARK needs `reproduce.sh` to produce every result without manual edits, so these values can now be set from the command line. A second reason: `num_jobs=8` needs about 8 GB of memory, so the number of parallel workers can now be lowered on smaller machines.

**What does not change.** Every default is the original value. Run without the new settings, each script behaves exactly as before. The model, calibration, data, targets, and estimation method are unchanged.

To see every change on GitHub: `git diff ce1cfac remark-tier2 -- Code/`.

## 1. `Code/parameters.py`

**Line 30** (was line 28), choice of specification.

Before:
```python
SpecificationFilename = 'PYrrPointNetWorth.yaml'
```
After:
```python
SpecificationFilename = os.environ.get('CHP1_SPEC', 'PYrrPointNetWorth.yaml')
```

**Lines 37–39** (new), optional choice of return distribution, right after the YAML file is loaded.
```python
if os.environ.get('CHP1_DSTN'):
    yaml_params['DstnType'] = os.environ['CHP1_DSTN']
```
If `CHP1_DSTN` is not set, `DstnType` comes from the YAML file as before.

## 2. `Code/estimation.py`

**Lines 168 and 713**, number of parallel workers.

Before:
```python
multi_thread_commands(MyPopulation, ['solve()', 'initialize_sim()', 'simulate()'], num_jobs=8)
```
After:
```python
multi_thread_commands(MyPopulation, ['solve()', 'initialize_sim()', 'simulate()'], num_jobs=int(os.environ.get('CHP1_JOBS', 8)))
```

## 3. `Code/taxes_compute.py`

**Lines 44–50** (new), just before `print(f"Using center: ...")`.
```python
_est_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../Results', f"{tag}Results.txt")
if os.path.exists(_est_path):
    with open(_est_path, 'r', encoding='utf-8') as _ef:
        _m = re.search(r"center=([0-9.eE+-]+), spread=([0-9.eE+-]+)", _ef.readline())
    if _m:
        center, spread = float(_m.group(1)), float(_m.group(2))
```
The hard-coded `center` and `spread` above these lines are kept as the fallback. The values in the committed `Results/*Results.txt` files are identical to the hard-coded ones (for example, uniform perpetual youth: center 1.0203885136819602, spread 0.0683256880242527).

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `CHP1_SPEC` | `PYrrPointNetWorth.yaml` | Specification file in `Specifications/` |
| `CHP1_DSTN` | value in the YAML | `Uniform` or `Lognormal` |
| `CHP1_JOBS` | `8` | Parallel workers in `estimation.py` |

## Other repository changes (not code)

- `Binder/` renamed to `binder/` (required path `binder/environment.yml`).
- `binder/requirements.txt` replaced by a fully pinned lockfile; `binder/requirements.in` lists the direct dependencies.
- `reproduce.sh` rewritten to run all results; `reproduce_min.sh` added.
- Added `Dockerfile`, `.dockerignore`, `LICENSE`, `REMARK.md`, and this file; rewrote `README.md`; updated `CITATION.cff`.
