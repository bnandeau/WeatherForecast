"""
wf_bayes.py - Bayesian probability layer.

Event probabilities (rain/snow, freeze, wind, nor'easter) go through up to three steps:

  1. Beta-binomial posterior. k of the n GEFS runs show the event. The prior is the
     station's own climatology for that month and window length (from years of ASOS
     observations), worth PRIOR_STRENGTH ensemble runs. Posterior:
         p ~ Beta(prior_p*m + k, (1-prior_p)*m + n - k)
     so 0 of 31 never becomes a false "0%", and a 31-run count is smoothed toward what
     normally happens here. Without a climatology the prior is Jeffreys' Beta(1/2, 1/2).
  2. Reliability calibration. Every probability issued is logged and later checked against
     what the station measured. Using past forecasts near p (Gaussian kernel weights w),
         p_cal = (sum w*hit + CAL_STRENGTH * p) / (sum w + CAL_STRENGTH)
     i.e. a Beta prior centred on the forecast itself, updated by the local track record.
     With no history it changes nothing; with a long history it fixes systematic over- or
     under-forecasting at your location.
  3. (24-hour mode) HRRR likelihood ratio. Whether HRRR shows precipitation is treated as
     evidence: posterior odds = prior odds x P(HRRR wet | wet) / P(HRRR wet | dry), with
     both rates learned from verification under Beta(1, 1) priors. Starts at ratio 1
     (no effect) and becomes informative as the log grows.

Temperatures use Bayesian model averaging (Raftery et al. 2005; Fraley et al. 2010 for
exchangeable members): a mixture of Gaussians centred on each GEFS run's anomaly added to the
bias-corrected GFS value, with kernel width from the neural network's learned error. In
24-hour mode HRRR is one more component whose weight is fitted by MAP-EM (Dirichlet prior).
"""

import math

import numpy as np

CREDIBLE = 0.80          # width of the credible intervals shown
PRIOR_STRENGTH = 4.0     # climatology is worth this many ensemble runs
CAL_STRENGTH = 20.0      # forecasts' own value is worth this many verified cases per bin
JEFFREYS = (0.5, 1.0)    # (prior_p, prior_n) when no climatology is available


def beta_posterior(k, n, prior_p=None, prior_n=None):
    """Posterior mean and central credible interval for an event seen in k of n runs."""
    if prior_p is None:
        prior_p, prior_n = JEFFREYS
    prior_p = min(max(prior_p, 1e-3), 1 - 1e-3)
    a = prior_p * prior_n + k
    b = (1 - prior_p) * prior_n + (n - k)
    rng = np.random.default_rng(7)                   # fixed seed: same numbers every run
    draws = rng.beta(a, b, 40000)
    lo, hi = np.quantile(draws, [(1 - CREDIBLE) / 2, 1 - (1 - CREDIBLE) / 2])
    return {"p": a / (a + b), "lo": float(lo), "hi": float(hi), "k": k, "n": n,
            "prior_p": prior_p, "prior_n": prior_n}


class Calibrator:
    """Local reliability correction (step 2 above), kernel-smoothed so neighbouring
    probabilities are treated alike: cases within ~10 points of p count most."""

    BANDWIDTH = 0.08

    def __init__(self, history):
        self.p = np.array([h[0] for h in history], float)
        self.o = np.array([h[1] for h in history], float)
        self.cases = len(history)
        self.bins = np.zeros((10, 2))                # for the --status reliability table
        for p, outcome in history:
            self.bins[min(int(p * 10), 9)] += (outcome, 1)

    def __call__(self, p):
        if not self.cases:
            return p
        w = np.exp(-0.5 * ((self.p - p) / self.BANDWIDTH) ** 2)
        return float((np.sum(w * self.o) + CAL_STRENGTH * p) / (np.sum(w) + CAL_STRENGTH))


class HrrrEvidence:
    """Likelihood ratio for 'HRRR shows precipitation in this window' (step 3 above)."""

    def __init__(self, history):
        wet = [h for h, o in history if o]
        dry = [h for h, o in history if not o]
        self.tpr = (1 + sum(wet)) / (2 + len(wet))   # P(HRRR wet | it rained)
        self.fpr = (1 + sum(dry)) / (2 + len(dry))   # P(HRRR wet | it stayed dry)
        self.cases = len(history)

    def ratio(self, hrrr_wet):
        return self.tpr / self.fpr if hrrr_wet else (1 - self.tpr) / (1 - self.fpr)


def update_odds(p, ratio):
    p = min(max(p, 1e-4), 1 - 1e-4)
    o = p / (1 - p) * ratio
    return o / (1 + o)


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _expit(x):
    return 1 / (1 + math.exp(-x))


def event_probability(k, n, prior=None, calibrator=None, hrrr=None, hrrr_wet=None):
    """Full chain for one event. Returns dict with p (final), lo/hi (80% interval), raw.
    Calibration and HRRR evidence move the estimate in log-odds; the credible interval is
    moved by the same amount so it always surrounds the final value."""
    post = beta_posterior(k, n, *(prior or (None, None)))
    x = post["p"]
    if calibrator is not None and calibrator.cases:
        x = calibrator(x)
    cal = x
    lr = 1.0
    if hrrr is not None and hrrr_wet is not None:
        lr = hrrr.ratio(hrrr_wet)
        x = update_odds(x, lr)
    shift = _logit(x) - _logit(post["p"])
    return {"raw_pct": round(100 * k / n), "post": post["p"], "k": k, "n": n, "p": float(x),
            "cal": float(cal), "lr": float(lr),
            "lo": _expit(_logit(post["lo"]) + shift), "hi": _expit(_logit(post["hi"]) + shift)}


# ---------------------------------------------------------------- temperatures (BMA)
def _phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


class Mixture:
    """Gaussian mixture predictive distribution."""

    def __init__(self, centers, sigmas, weights):
        self.c = np.asarray(centers, float)
        self.s = np.maximum(np.asarray(sigmas, float), 0.3)
        w = np.asarray(weights, float)
        self.w = w / w.sum()

    def cdf(self, x):
        return float(sum(w * _phi((x - c) / s) for c, s, w in zip(self.c, self.s, self.w)))

    def quantile(self, q):
        lo, hi = float((self.c - 6 * self.s).min()), float((self.c + 6 * self.s).max())
        for _ in range(60):
            mid = (lo + hi) / 2
            if self.cdf(mid) < q:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def mean(self):
        return float(np.sum(self.w * self.c))


def ensemble_mixture(center, member_values, sigma_learned=None, hrrr=None, hrrr_weight=0.0):
    """BMA predictive distribution for one temperature.

    center         bias-corrected deterministic value (GFS through the neural network)
    member_values  the same quantity from each GEFS run (only their spread is used)
    sigma_learned  the network's predicted error (std) for `center`, or None
    hrrr           (value, sigma) for an HRRR component, or None

    Kernel width: total variance never drops below the learned error, and grows when the
    ensemble disagrees more than usual (variance = max(sigma^2, spread^2 + sigma^2 / 4))."""
    m = np.asarray([x for x in member_values if np.isfinite(x)], float)
    if m.size == 0:
        m = np.array([center])
    anomalies = m - m.mean()
    spread2 = float(anomalies.var())
    if sigma_learned:
        k2 = max(sigma_learned ** 2 - spread2, sigma_learned ** 2 / 4)
    else:   # untrained: Silverman's KDE bandwidth, plus a 1 F floor so a tight ensemble
            # doesn't claim to know the temperature to a fraction of a degree
        k2 = (1.06 * math.sqrt(spread2) * m.size ** -0.2) ** 2 + 1.0
    centers = list(center + anomalies)
    sigmas = [math.sqrt(k2)] * len(centers)
    weights = [(1 - hrrr_weight) / len(centers)] * len(centers)
    if hrrr is not None and hrrr_weight > 0:
        centers.append(hrrr[0])
        sigmas.append(hrrr[1])
        weights.append(hrrr_weight)
    return Mixture(centers, sigmas, weights)


def fit_hrrr_weight(pairs, alpha=2.0, iters=100):
    """MAP-EM weight of an HRRR component against the GFS-based component.
    pairs: [(observed, gfs_center, gfs_sigma, hrrr_value)]. Dirichlet(alpha, alpha) prior,
    so with no data the weight is 0.5. Returns (weight, hrrr_sigma, n)."""
    if not pairs:
        return 0.5, None, 0
    obs, g, gs, h = (np.asarray(x, float) for x in zip(*pairs))
    # HRRR error std, shrunk toward the GFS error with 5 pseudo-cases
    hs = math.sqrt((np.sum((obs - h) ** 2) + 5 * np.mean(gs) ** 2) / (len(obs) + 5))

    def norm(x, mu, s):
        return np.exp(-0.5 * ((x - mu) / s) ** 2) / s

    w = 0.5
    for _ in range(iters):
        ph, pg = w * norm(obs, h, hs), (1 - w) * norm(obs, g, gs)
        r = ph / np.maximum(ph + pg, 1e-300)
        w_new = (r.sum() + alpha - 1) / (len(obs) + 2 * alpha - 2)
        if abs(w_new - w) < 1e-6:
            break
        w = w_new
    return float(w), hs, len(obs)
