# synthetic-control-check

[![CI](https://github.com/The-Science-of-Insight/synthetic-control-check/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/synthetic-control-check/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-synthetic-control-check.svg)](https://pypi.org/project/soi-synthetic-control-check/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/synthetic-control-check/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, regressing placebo runs points to a synthetic control's missed exposure.**

sc_exposure_check is a prototype Python tool for synthetic control studies with one treated unit and a donor pool: give it outcomes and candidate covariates, and it returns flagged exposures, donor weights, warnings and the estimate before and after correction. Tested only in simulation, it assumes a linear shock; a flag is a reason to examine the mechanism, not proof.

In its case study, and in the docstring below, this tool is called `sc_exposure_check`. Import it as `synthetic_control_check`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Data science methods case study (2026-12-09): [overview](https://insight.agenticstandardmodel.ai/datascience/2026-12-09/case/) · [paper](https://insight.agenticstandardmodel.ai/datascience/2026-12-09/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/datascience/2026-12-09/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/datascience/2026-12-09/case/graph/).

## Install

```bash
pip install soi-synthetic-control-check
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import synthetic_control_check
```

```bash
synthetic-control-check --help          # or: python -m synthetic_control_check --help
```

| Function |
|---|
| `sc_weights(a, B, iters=400)` |
| `t_quantile(p, df)` |
| `exposure_check(Y, X, treated=0, t0=None, alpha=0.05, names=None, threshold=None, iters=400)` |
| `from_long(df, unit, time, outcome, covariates, treated, t0, **kw)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
sc_exposure_check: find the exposure a synthetic control missed, using the placebo runs you already do.

A tool from The Science of Insight case study "Placebo runs can point to the exposure a synthetic control
missed" (Data Science Methods, 2026-12-09). Prototype. Tested on our simulations only; not peer reviewed.

What it does
  1. Builds the usual synthetic control for the treated unit (weights on the simplex, fit on the
     pre-period) and the in-space placebos (each donor in turn treated as if treated, built from the others).
  2. Regresses the placebo post-period gaps on each placebo's covariate imbalance (one slope per covariate,
     through the origin). A covariate whose imbalance explains the placebo gaps is an exposure that moved
     outcomes after the treatment date.
  3. Flags covariates whose slope passes a t-test with a Bonferroni cut-off over the K covariates, and
     subtracts slope x treated imbalance from the estimate for each flagged covariate. The cut-off is a guide,
     not a calibrated error rate: the placebos share donors, and in our no-shock simulations with one covariate
     the exposure was flagged 8% of the time at a nominal 5%. With a shock, unrelated covariates were flagged
     0.09 to 0.15 times per study, each adding its own small correction. A flag near the cut-off is reported as a warning.

When it helps (from the case study's simulations)
  With 10 candidate covariates and a linear shock it found the hidden exposure every time and cut misleading
  estimates from about 74% to 4%. It helps less when the shock is nonlinear in the exposure (to 49%) or the
  exposure is measured with noise (to 42%). With no shock it rarely turned a sound estimate into a misleading
  one (under 1%), though the typical error grew a little.

When not to trust it
  - Donor pools much smaller than 20: our simulations all used 20 donors; smaller pools are untested.
  - The shock depends on the exposure in a strongly nonlinear way, or the exposure is a noisy proxy.
  - Covariates that move together: each gets its own slope, so two that carry the same exposure can both be
    flagged and both subtracted, overcorrecting the estimate (it can flip its sign). The report warns when
    flagged covariates are strongly correlated across donors. Untested in the case study.
  - The treated unit lies far outside the donors on a flagged covariate: the correction extrapolates.
  - A flagged covariate is evidence to look at, not proof. Read the table, then think about the mechanism.

Use it from Python (numpy only; pandas optional)
  from sc_exposure_check import exposure_check
  rep = exposure_check(Y, X, treated=0, t0=30, names=["oil_rents", "pop", ...])
  print(rep.summary())
  rep.to_dict()  # for a notebook, dashboard or CI job

  Y: (units x periods) outcomes; X: (units x K) pre-period covariates. treated: an int is a row position,
  a str is a row label. Both may be pandas DataFrames: X is then aligned to Y's index by label, and their
  index and column names are used in the report.

Use it from the command line, on a long panel CSV (one row per unit and period)
  python sc_exposure_check.py panel.csv --unit state --time year --outcome log_gdp \\
      --treated California --t0 1989 --covariates oil_rents,pop_growth,manufacturing [--json]
  Covariates are averaged over the pre-period for each unit.
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/synthetic-control-check/](https://the-science-of-insight.github.io/synthetic-control-check/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
