"""Tests for sc_exposure_check: it must reproduce the case study's round-4 check exactly, unit by unit.

Run: python test_sc_exposure_check.py   (or pytest)"""
from conftest import load_study
import numpy as np

inv = load_study()
import synthetic_control_check as scx


def test_t_quantile_matches_tables():
    # two-sided 5% with Bonferroni over K, 19 degrees of freedom (20 donors), as in round 4
    for K, want in ((1, 2.093), (3, 2.625), (10, 3.174)):
        assert abs(scx.t_quantile(1 - 0.05 / (2 * K), 19) - want) < 1e-3
    assert abs(scx.t_quantile(0.975, 1000) - 1.962) < 1e-3


def test_reproduces_round4_unit_by_unit(R=40):
    rng = np.random.default_rng(7)
    for G, K, shape, proxy in ((-1.2, 10, "linear", 0.0), (0.0, 10, "linear", 0.0), (-1.2, 3, "quadratic", .03)):
        y, mu, T0 = inv.exposure_world(rng, R, rng.uniform(.02, .35, R), G=G, shape=shape)
        X = inv.covariates(rng, mu, K, proxy)
        sc, sel, corr = inv.placebo_exposure_check(y, X, K)
        for r in range(R):
            rep = scx.exposure_check(y[r], X[r], treated=0, t0=T0, threshold=inv.TCRIT4[K])
            assert abs(rep.estimate - sc[r]) < 1e-9
            assert [c["flagged"] for c in rep.covariates] == list(sel[r])
            assert abs(rep.corrected_estimate - corr[r]) < 1e-9


def test_dataframe_and_long_panel_agree():
    import pandas as pd
    rng = np.random.default_rng(11)
    y, mu, T0 = inv.exposure_world(rng, 1, np.array([.3]))
    X = inv.covariates(rng, mu, 3)
    units = [f"u{i}" for i in range(y.shape[1])]
    rows = [{"unit": u, "year": 2000 + t, "y": y[0, i, t], "oil": X[0, i, 0], "a": X[0, i, 1], "b": X[0, i, 2]}
            for i, u in enumerate(units) for t in range(y.shape[2])]
    df = pd.DataFrame(rows).sample(frac=1, random_state=0)         # order must not matter
    long = scx.from_long(df, "unit", "year", "y", ["oil", "a", "b"], treated="u0", t0=2000 + T0)
    arr = scx.exposure_check(y[0], X[0], treated=0, t0=T0, names=["oil", "a", "b"])
    assert abs(long.estimate - arr.estimate) < 1e-9 and long.flagged == arr.flagged
    assert long.flagged == ["oil"]                                  # the hidden exposure, found
    assert "u0" not in long.weights and abs(sum(long.weights.values()) - 1) < 1e-3
    assert "oil" in long.summary() and long.to_dict()["tool"].startswith("sc_exposure_check")


def test_rejects_bad_input():
    y = np.zeros((5, 10))
    try:
        scx.exposure_check(np.zeros((3, 10)), np.zeros((3, 1)), t0=5)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted 2 donors")
    for kw in ({"t0": 0}, {"t0": 10}, {"t0": 5.0}, {"t0": 5, "treated": -1}, {"t0": 5, "treated": 5},
               {"t0": 5, "names": ["a", "b"]}):
        try:
            scx.exposure_check(y, np.zeros((5, 1)), **kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw}")


def test_dataframe_x_is_aligned_by_label():
    import pandas as pd
    rng = np.random.default_rng(5)
    y, mu, T0 = inv.exposure_world(rng, 1, np.array([.3]))
    X = inv.covariates(rng, mu, 3)
    units = [f"u{i}" for i in range(y.shape[1])]
    Y = pd.DataFrame(y[0], index=units)
    Xd = pd.DataFrame(X[0], index=units, columns=["oil", "a", "b"])
    same = scx.exposure_check(Y, Xd, treated="u0", t0=T0)
    flipped = scx.exposure_check(Y, Xd.iloc[::-1], treated="u0", t0=T0)
    assert same.flagged == flipped.flagged == ["oil"] and abs(same.corrected_estimate - flipped.corrected_estimate) < 1e-12
    try:
        scx.exposure_check(Y, Xd.drop("u3"), treated="u0", t0=T0)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted X with a unit missing")


def test_warns_when_flagged_covariates_move_together():
    rng = np.random.default_rng(9)
    y, mu, T0 = inv.exposure_world(rng, 1, np.array([.3]))
    X = inv.covariates(rng, mu, 2)
    X[0, :, 1] = X[0, :, 0] + rng.normal(0, .005, X.shape[1])      # a near copy of the exposure
    rep = scx.exposure_check(y[0], X[0], t0=T0, names=["oil", "oil_copy"])
    assert rep.flagged == ["oil", "oil_copy"]                       # both flagged: the overcorrection case
    assert any("count one exposure twice" in w for w in rep.warnings)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
