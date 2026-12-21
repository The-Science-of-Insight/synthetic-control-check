"""Active synthesis: our own investigation of one theme, bounded at four rounds.

Data Science Methods, issue 11 (2026-12-09), lead theme "Good pre-treatment fit no longer certifies
a synthetic control". Our own simulations, not peer reviewed, not evidence for the theme's grade.

Opening question: if a close pre-policy match does not certify a synthetic control, what can an analyst
actually look at to know whether to trust it? We set no expected answer. Each round's question was chosen
after reading the previous round's result, and every round is reported, including the dead end.

Run everything:   python investigate.py
Run one round:    python investigate.py R3
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

placebo_exposure_check() is the prototype that came out of round 4; it is written to be reused.
"""
import json, sys, time
import numpy as np

SEED, SCALE, T0 = 20261210, 1.0, 30


def reps(n):
    return max(100, int(n * SCALE))


def proj_simplex(v):
    """Project rows of v onto the probability simplex (Duchi et al. 2008)."""
    n = v.shape[-1]
    u = -np.sort(-v, axis=-1)
    css = np.cumsum(u, axis=-1) - 1
    k = np.arange(1, n + 1)
    cond = u - css / k > 0
    rho = n - 1 - np.argmax(cond[..., ::-1], axis=-1)
    theta = np.take_along_axis(css, rho[..., None], -1) / (rho[..., None] + 1)
    return np.maximum(v - theta, 0)


def sc_weights(a, B, iters=400):
    """min ||a - B w||^2 over the simplex, batched: a (..., m), B (..., m, J). Accelerated projected gradient."""
    J = B.shape[-1]
    BtB = np.einsum('...mi,...mj->...ij', B, B)
    Bta = np.einsum('...mi,...m->...i', B, a)
    L = np.linalg.norm(BtB, ord=2, axis=(-2, -1))[..., None] + 1e-12
    w = np.full(B.shape[:-2] + (J,), 1.0 / J)
    z, t = w.copy(), 1.0
    for _ in range(iters):
        g = np.einsum('...ij,...j->...i', BtB, z) - Bta
        w_new = proj_simplex(z - g / L)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = w_new + (t - 1) / t_new * (w_new - w)
        w, t = w_new, t_new
    return w


def exposure_world(rng, R, mu1, G=-1.2, shape="linear", effect=-0.05, J=20, T0=30, T1=20):
    """Log output = loading x common trend + shock(exposure) after T0 + noise. Treated unit is unit 0."""
    T = T0 + T1
    lam = rng.uniform(.5, 1.5, (R, J + 1))
    lam[:, 0] = rng.uniform(.8, 1.2, R)                      # treated loading inside the donors' range
    mu = rng.uniform(.02, .17, (R, J + 1))                    # oil rents share of output
    mu[:, 0] = mu1
    f = np.cumsum(rng.normal(.02, .02, (R, 1, T)), 2)
    g = np.concatenate([rng.normal(0, .02, (R, 1, T0)), np.ones((R, 1, T1))], 2)   # shock arrives at T0
    h = mu if shape == "linear" else (mu ** 2) / .17          # quadratic: equal to linear at the donors' top
    y = lam[..., None] * f + G * h[..., None] * g + rng.normal(0, .01, (R, J + 1, T))
    y[:, 0, T0:] += effect
    return y, mu, T0


def auroc(score, label):
    """Mann-Whitney AUROC with midranks, so tied scores (many zeros) count as half."""
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(score))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = label.sum(); n0 = len(label) - n1
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit(y):
    """Synthetic control for unit 0: weights, pre-period fit, and the post-period error against the true -0.05."""
    y1, Y0 = y[:, 0], y[:, 1:]
    w = sc_weights(y1[:, :T0], np.swapaxes(Y0[:, :, :T0], 1, 2))
    gap = y1 - np.einsum('rj,rjt->rt', w, Y0)
    return w, np.sqrt((gap[:, :T0] ** 2).mean(1)), gap[:, T0:].mean(1) + .05


def covariates(rng, mu, K, proxy_sd=0.0):
    """K observed covariates per unit, all drawn from the same range for every unit. Covariate 0 is the oil
    exposure, on which the treated unit may lie beyond the donors; only it carries the later shock, and the
    analyst does not know which covariate that is. With proxy_sd > 0 the oil exposure is observed with noise."""
    R, n = mu.shape
    X = rng.uniform(.02, .17, (R, n, K))
    X[:, :, 0] = mu + (rng.normal(0, proxy_sd, mu.shape) if proxy_sd else 0)
    return X


# ---------- Round 1: which pre-policy diagnostic flags a misleading synthetic control? ----------
def round1(rng):
    R = reps(3000)
    mu1 = rng.uniform(.02, .35, R)
    shock = rng.random(R) < .5                      # half the studies meet a later oil shock
    pre, err, gap, outside, wmax = (np.empty(R) for _ in range(5))
    for s in (True, False):
        i = np.where(shock == s)[0]
        y, mu, _ = exposure_world(rng, len(i), mu1[i], G=-1.2 if s else 0.0)
        w, pre[i], err[i] = fit(y)
        gap[i] = np.abs(mu[:, 0] - (w * mu[:, 1:]).sum(1))
        outside[i] = np.maximum(mu[:, 0] - mu[:, 1:].max(1), 0) + np.maximum(mu[:, 1:].min(1) - mu[:, 0], 0)
        wmax[i] = w.max(1)
    bad = np.abs(err) > .05                         # off by more than the size of the effect
    d = {"pre_fit": pre, "exposure_gap": gap, "outside_donor_range": outside, "largest_weight": wmax}
    return {"share_misled": float(bad.mean()), "share_misled_when_shock": float(bad[shock].mean()),
            "auroc": {k: S_auroc(v, bad) for k, v in d.items()},
            "auroc_when_shock": {k: S_auroc(v[shock], bad[shock]) for k, v in d.items()}}


# ---------- Round 2: does a balance screen still work when the analyst checks many covariates? ----------
def round2(rng):
    R = reps(3000)
    y, mu, _ = exposure_world(rng, R, rng.uniform(.02, .35, R), G=-1.2)
    w, _, err = fit(y)
    bad = np.abs(err) > .05
    out = {"share_misled": float(bad.mean())}
    for K in (1, 3, 10):
        X = covariates(rng, mu, K)
        g = np.abs(X[:, 0] - np.einsum('rj,rjk->rk', w, X[:, 1:])) / X[:, 1:].std(1)
        flag = g.max(1) > 1.0                       # any covariate off by more than one donor sd
        out[K] = {"auroc": S_auroc(g.max(1), bad), "flagged_misled": float(flag[bad].mean()),
                  "flagged_fine": float(flag[~bad].mean())}
    return out


# ---------- Round 3: can the donors' own post-period movements say which covariate matters? ----------
TCRIT = {1: 2.10, 3: 2.64, 10: 3.20}               # two-sided 5%, about 18 df, Bonferroni over K


def donor_response_check(y, w, X, K):
    Y0 = y[:, 1:]
    chg = Y0[:, :, T0:].mean(2) - Y0[:, :, :T0].mean(2)
    xc = X[:, 1:] - X[:, 1:].mean(1, keepdims=True); cc = chg - chg.mean(1, keepdims=True)
    b = (xc * cc[..., None]).sum(1) / (xc ** 2).sum(1)
    se = np.sqrt(((cc[..., None] - b[:, None] * xc) ** 2).sum(1) / (X.shape[1] - 3) / (xc ** 2).sum(1))
    sel = np.abs(b / se) > TCRIT[K]
    return sel, (b * (X[:, 0] - np.einsum('rj,rjk->rk', w, X[:, 1:])) * sel).sum(1)


def summarize(sel, err_sc, err_new, K):
    n = len(err_sc)
    after = float((np.abs(err_new) > .05).mean())
    return {"n": n, "misled_after_se": float(np.sqrt(after * (1 - after) / n)),
            "true_exposure_found": float(sel[:, 0].mean()),
            "wrong_covariates_picked": float(sel[:, 1:].sum(1).mean()) if K > 1 else 0.0,
            "misled_before": float((np.abs(err_sc) > .05).mean()), "misled_after": float((np.abs(err_new) > .05).mean()),
            "error_before": float(np.sqrt((err_sc ** 2).mean())), "error_after": float(np.sqrt((err_new ** 2).mean()))}


def round3(rng):
    out = {}
    for world, G in (("shock", -1.2), ("no_shock", 0.0)):
        for K in (1, 10):
            R = reps(2000)
            y, mu, _ = exposure_world(rng, R, rng.uniform(.02, .35, R), G=G)
            w, _, err = fit(y)
            sel, adj = donor_response_check(y, w, covariates(rng, mu, K), K)
            out[f"{world}_K{K}"] = summarize(sel, err, err - adj, K)
    return out


# ---------- Round 4 (last): use the placebo runs analysts already do ----------
TCRIT4 = {1: 2.09, 3: 2.63, 10: 3.17}


def placebo_exposure_check(y, X, K):
    """Run the usual in-space placebos (each donor treated as if treated, built from the other donors), then ask
    which covariate imbalances explain the placebo gaps. A covariate that does is an exposure that moved outcomes
    after T0. Returns the treated estimate, the selections and the corrected estimate."""
    R, n, T = y.shape
    J = n - 1
    w1 = sc_weights(y[:, 0, :T0], np.swapaxes(y[:, 1:, :T0], 1, 2))
    sc = (y[:, 0] - np.einsum('rj,rjt->rt', w1, y[:, 1:]))[:, T0:].mean(1)
    gap1 = X[:, 0] - np.einsum('rj,rjk->rk', w1, X[:, 1:])
    # placebo for donor j uses the other donors
    idx = np.array([[i for i in range(1, n) if i != j] for j in range(1, n)])        # (J, J-1)
    Yp = y[:, idx]                                                                     # (R, J, J-1, T)
    wp = sc_weights(y[:, 1:, :T0], np.swapaxes(Yp[..., :T0], -1, -2))               # (R, J, J-1)
    pg = y[:, 1:, T0:].mean(-1) - np.einsum('rjm,rjmt->rjt', wp, Yp[..., T0:]).mean(-1)
    cg = X[:, 1:] - np.einsum('rjm,rjmk->rjk', wp, X[:, idx])                          # (R, J, K) donor imbalances
    b = (cg * pg[..., None]).sum(1) / (cg ** 2).sum(1)                                 # slope through origin
    resid = pg[..., None] - b[:, None, :] * cg
    se = np.sqrt((resid ** 2).sum(1) / (J - 1) / (cg ** 2).sum(1))
    sel = np.abs(b / se) > TCRIT4[K]
    return sc, sel, sc - (b * gap1 * sel).sum(1)


def round4(rng):
    out = {}
    for world, G in (("shock", -1.2), ("no_shock", 0.0)):
        for K in (1, 3, 10):
            R = reps(600)
            y, mu, _ = exposure_world(rng, R, rng.uniform(.02, .35, R), G=G)
            sc, sel, corr = placebo_exposure_check(y, covariates(rng, mu, K), K)
            out[f"{world}_K{K}"] = summarize(sel, sc + .05, corr + .05, K)
    # Sensitivity analyses of the same question: a shock that grows with the square of exposure, and an oil
    # exposure observed only through a noisy proxy (sd 0.03, a fifth of the donors' range).
    for name, shape, proxy in (("quadratic_K10", "quadratic", 0.0), ("noisy_proxy_K10", "linear", .03)):
        R = reps(600)
        y, mu, _ = exposure_world(rng, R, rng.uniform(.02, .35, R), G=-1.2, shape=shape)
        sc, sel, corr = placebo_exposure_check(y, covariates(rng, mu, 10, proxy), 10)
        out[name] = summarize(sel, sc + .05, corr + .05, 10)
    return out


S_auroc = auroc
ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def _own_sha():
    """sha256 of this file, so the article can show which code produced its numbers (None in a browser)."""
    try:
        import hashlib
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = r
    json.dump(out, sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1:])
