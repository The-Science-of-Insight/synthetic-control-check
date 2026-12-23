"""sc_exposure_check: find the exposure a synthetic control missed, using the placebo runs you already do.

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
"""
import argparse
import json
import math
import sys
from dataclasses import dataclass, field

import numpy as np

__version__ = "0.1.0"


# ---------- synthetic control ----------
def _proj_simplex(v):
    """Project v onto the probability simplex (Duchi et al. 2008)."""
    n = v.shape[-1]
    u = -np.sort(-v, axis=-1)
    css = np.cumsum(u, axis=-1) - 1
    k = np.arange(1, n + 1)
    rho = n - 1 - np.argmax((u - css / k > 0)[..., ::-1], axis=-1)
    theta = np.take_along_axis(css, rho[..., None], -1) / (rho[..., None] + 1)
    return np.maximum(v - theta, 0)


def sc_weights(a, B, iters=400):
    """Weights w on the simplex minimizing ||a - B w||^2. a: (..., m) target, B: (..., m, J) donors.
    Accelerated projected gradient; batched over leading axes."""
    J = B.shape[-1]
    BtB = np.einsum('...mi,...mj->...ij', B, B)
    Bta = np.einsum('...mi,...m->...i', B, a)
    L = np.linalg.norm(BtB, ord=2, axis=(-2, -1))[..., None] + 1e-12
    w = np.full(B.shape[:-2] + (J,), 1.0 / J)
    z, t = w.copy(), 1.0
    for _ in range(iters):
        g = np.einsum('...ij,...j->...i', BtB, z) - Bta
        w_new = _proj_simplex(z - g / L)
        t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
        z = w_new + (t - 1) / t_new * (w_new - w)
        w, t = w_new, t_new
    return w


# ---------- Student t quantile without scipy ----------
def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1 + aa / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return h


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_quantile(p, df):
    """Quantile of Student's t with df degrees of freedom, for 0.5 < p < 1 (bisection on the CDF)."""
    tail = lambda t: 0.5 * _betainc(df / 2, 0.5, df / (df + t * t))   # P(T > t), t >= 0
    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tail(mid) > 1 - p else (lo, mid)
    return (lo + hi) / 2


# ---------- the check ----------
@dataclass
class ExposureReport:
    estimate: float                 # synthetic control estimate: mean post-period gap of the treated unit
    corrected_estimate: float       # after subtracting the flagged exposures' contribution
    threshold: float                # |t| a covariate must exceed to be flagged
    alpha: float
    weights: dict                   # donor -> synthetic control weight (nonzero only)
    pre_rmse: float                 # pre-period fit of the treated unit
    covariates: list                # one dict per covariate (see summary())
    warnings: list = field(default_factory=list)

    @property
    def flagged(self):
        return [c["name"] for c in self.covariates if c["flagged"]]

    def to_dict(self):
        return {"estimate": self.estimate, "corrected_estimate": self.corrected_estimate, "flagged": self.flagged,
                "threshold": self.threshold, "alpha": self.alpha, "pre_rmse": self.pre_rmse,
                "weights": self.weights, "covariates": self.covariates, "warnings": self.warnings,
                "tool": f"sc_exposure_check {__version__}"}

    def summary(self):
        lines = [f"Synthetic control estimate      {self.estimate:+.4f}",
                 f"Corrected for flagged exposures {self.corrected_estimate:+.4f}",
                 f"Pre-period fit (RMSE)           {self.pre_rmse:.4f}",
                 f"Flag rule: |t| > {self.threshold:.2f} (alpha {self.alpha} over {len(self.covariates)} covariates)",
                 "", f"{'covariate':<20}{'slope':>10}{'t':>8}{'treated gap':>13}{'adjustment':>12}  flagged"]
        for c in self.covariates:
            lines.append(f"{c['name'][:19]:<20}{c['slope']:>10.4f}{c['t']:>8.2f}{c['treated_imbalance']:>13.4f}"
                         f"{c['adjustment']:>12.4f}  {'YES' if c['flagged'] else ''}")
        lines += ["", "Donor weights: " + ", ".join(f"{k} {v:.2f}" for k, v in
                                                     sorted(self.weights.items(), key=lambda kv: -kv[1]))]
        lines += [f"Warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def _as_array(obj, axis_names):
    """Return (array, row names, column names) from a numpy array or pandas DataFrame."""
    if hasattr(obj, "to_numpy") and not hasattr(obj, "columns"):        # a Series: one covariate
        obj = obj.to_frame()
    if hasattr(obj, "to_numpy"):
        return obj.to_numpy(dtype=float), [str(i) for i in obj.index], [str(c) for c in getattr(obj, "columns", [])]
    a = np.asarray(obj, dtype=float)
    return a, [f"{axis_names}{i}" for i in range(a.shape[0])], []


def exposure_check(Y, X, treated=0, t0=None, alpha=0.05, names=None, threshold=None, iters=400):
    """Synthetic control for one treated unit with a placebo-based check for missed exposures.

    Y: units x periods outcomes. X: units x K covariates measured before t0 (a DataFrame X is aligned to a
    DataFrame Y by index label). treated: an int is a row position; a str is a row label.
    t0: an int is the number of pre-periods; a str is the label of the first post-period column.
    alpha: level split over the K covariates (Bonferroni); a guide, not a calibrated rate.
    threshold: override the |t| cut-off. Returns an ExposureReport."""
    if hasattr(Y, "index") and hasattr(X, "index") and hasattr(X, "reindex"):
        missing = set(map(str, Y.index)) - set(map(str, X.index))
        if missing:
            raise ValueError(f"X has no row for units {sorted(missing)[:5]}")
        X = X.set_axis(list(map(str, X.index)), axis=0).reindex(list(map(str, Y.index)))
    Ya, units, cols = _as_array(Y, "unit")
    Xa, _, xcols = _as_array(X, "unit")
    if Xa.ndim == 1:
        Xa = Xa[:, None]
    n, T = Ya.shape
    if isinstance(treated, str):
        if treated not in units:
            raise ValueError(f"treated unit {treated!r} is not a row label of Y")
        treated = units.index(treated)
    elif isinstance(treated, (int, np.integer)) and not isinstance(treated, bool):
        if not 0 <= treated < n:
            raise ValueError(f"treated={treated} is not a row position in 0..{n - 1}; pass a str for a row label")
        treated = int(treated)
    else:
        raise ValueError("treated must be an int (row position) or a str (row label)")
    if t0 is None:
        raise ValueError("t0 is required: an int number of pre-periods, or a str label of the first post-period")
    if isinstance(t0, str):
        if t0 not in cols:
            raise ValueError(f"t0={t0!r} is not a column label of Y")
        t0 = cols.index(t0)
    elif isinstance(t0, (int, np.integer)) and not isinstance(t0, bool):
        t0 = int(t0)
    else:
        raise ValueError("t0 must be an int (number of pre-periods) or a str (first post-period column label)")
    if Xa.shape[0] != n:
        raise ValueError(f"Y has {n} units but X has {Xa.shape[0]}")
    if not 2 <= t0 < T:
        raise ValueError(f"t0={t0} leaves no pre- or post-period in {T} periods")
    if not (np.isfinite(Ya).all() and np.isfinite(Xa).all()):
        raise ValueError("Y and X must have no missing values")
    K = Xa.shape[1]
    names = list(names) if names is not None else (xcols or [f"x{k}" for k in range(K)])
    if len(names) != K:
        raise ValueError(f"{len(names)} names for {K} covariates")
    order = [treated] + [i for i in range(n) if i != treated]
    y, Xo = Ya[order][None], Xa[order][None]          # batch of one, treated unit first
    J = n - 1
    if J < 3:
        raise ValueError(f"{J} donors; the placebo check needs at least 3")
    warnings = []
    if J < 20:
        warnings.append(f"{J} donors; the case study tested only 20, so smaller pools are untested")
    if K > J - 2:
        warnings.append(f"{K} covariates for {J} donors; flags will be unreliable")

    w1 = sc_weights(y[:, 0, :t0], np.swapaxes(y[:, 1:, :t0], 1, 2), iters)
    gap_t = y[:, 0] - np.einsum('rj,rjt->rt', w1, y[:, 1:])
    est = float(gap_t[0, t0:].mean())
    pre_rmse = float(np.sqrt((gap_t[0, :t0] ** 2).mean()))
    gap1 = Xo[:, 0] - np.einsum('rj,rjk->rk', w1, Xo[:, 1:])
    idx = np.array([[i for i in range(1, n) if i != j] for j in range(1, n)])
    Yp = y[:, idx]
    wp = sc_weights(y[:, 1:, :t0], np.swapaxes(Yp[..., :t0], -1, -2), iters)
    pg = y[:, 1:, t0:].mean(-1) - np.einsum('rjm,rjmt->rjt', wp, Yp[..., t0:]).mean(-1)
    cg = Xo[:, 1:] - np.einsum('rjm,rjmk->rjk', wp, Xo[:, idx])
    ss = (cg ** 2).sum(1)
    b = (cg * pg[..., None]).sum(1) / np.where(ss > 0, ss, np.nan)
    resid = pg[..., None] - b[:, None, :] * cg
    se = np.sqrt((resid ** 2).sum(1) / (J - 1) / np.where(ss > 0, ss, np.nan))
    tstat = np.nan_to_num(b / se)
    crit = float(threshold) if threshold is not None else t_quantile(1 - alpha / (2 * K), J - 1)
    sel = np.abs(tstat) > crit
    adj = np.nan_to_num(b * gap1) * sel
    covs = []
    for k in range(K):
        lo, hi = Xo[0, 1:, k].min(), Xo[0, 1:, k].max()
        outside = not (lo <= Xo[0, 0, k] <= hi)
        covs.append({"name": names[k], "slope": float(np.nan_to_num(b[0, k])), "se": float(np.nan_to_num(se[0, k])),
                     "t": float(tstat[0, k]), "flagged": bool(sel[0, k]), "treated_imbalance": float(gap1[0, k]),
                     "adjustment": float(adj[0, k]), "treated_outside_donor_range": bool(outside)})
        if outside and sel[0, k]:
            warnings.append(f"the treated unit lies outside the donors' range on {names[k]}, so its correction "
                            "extrapolates the placebo slope beyond the donors")
        elif outside:
            warnings.append(f"the treated unit lies outside the donors' range on {names[k]}; no donor mix can "
                            "balance it, so watch it even though it was not flagged")
        if abs(abs(tstat[0, k]) - crit) < 0.2 * crit:
            warnings.append(f"{names[k]} is near the flag cut-off (|t| {abs(tstat[0, k]):.2f} against {crit:.2f}); "
                            "compare the estimate with and without it")
    fl = [k for k in range(K) if sel[0, k]]
    for i, a in enumerate(fl):
        for c in fl[i + 1:]:
            r = np.corrcoef(Xo[0, 1:, a], Xo[0, 1:, c])[0, 1]
            if abs(r) > 0.7:
                warnings.append(f"{names[a]} and {names[c]} are both flagged and correlated across donors (r {r:.2f}); "
                                "their corrections may count one exposure twice, so compare keeping only the stronger one")
    weights = {units[order[j + 1]] if units else str(order[j + 1]): float(v)
               for j, v in enumerate(w1[0]) if v > 1e-4}
    return ExposureReport(estimate=est, corrected_estimate=float(est - adj.sum()), threshold=crit, alpha=alpha,
                          weights=weights, pre_rmse=pre_rmse, covariates=covs, warnings=warnings)


def from_long(df, unit, time, outcome, covariates, treated, t0, **kw):
    """Run exposure_check on a long pandas DataFrame (one row per unit and period). Covariates are averaged
    over the periods before t0 (t0 = first post-treatment period, in the time column's units)."""
    Y = df.pivot(index=unit, columns=time, values=outcome).sort_index(axis=1)
    if Y.isna().any().any():
        raise ValueError("the panel must be balanced: every unit needs every period")
    pre = df[df[time] < t0]
    if pre.empty:
        raise ValueError(f"no periods before t0={t0}")
    X = pre.groupby(unit)[list(covariates)].mean().loc[Y.index]
    Y.index, X.index = Y.index.astype(str), X.index.astype(str)
    Y.columns = [str(c) for c in Y.columns]
    return exposure_check(Y, X, treated=str(treated), t0=int((Y.columns.astype(float) < float(t0)).sum()), **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Synthetic control with a placebo check for missed exposures.")
    ap.add_argument("csv", help="long panel: one row per unit and period")
    ap.add_argument("--unit", required=True)
    ap.add_argument("--time", required=True)
    ap.add_argument("--outcome", required=True)
    ap.add_argument("--treated", required=True, help="the treated unit's value in the unit column")
    ap.add_argument("--t0", required=True, type=float, help="first post-treatment period")
    ap.add_argument("--covariates", required=True, help="comma-separated column names")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    a = ap.parse_args(argv)
    import pandas as pd
    rep = from_long(pd.read_csv(a.csv), a.unit, a.time, a.outcome, [c.strip() for c in a.covariates.split(",")], a.treated, a.t0,
                    alpha=a.alpha)
    print(json.dumps(rep.to_dict(), indent=1) if a.json else rep.summary())


if __name__ == "__main__":
    main(sys.argv[1:])
