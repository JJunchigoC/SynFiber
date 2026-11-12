"""GeoCount: geometry-aware probabilistic evidence fusion for counting fibers.

The count N of a photograph is inferred jointly with the length of one fiber in that
photograph, mu (a latent variable: sessions differ in magnification), from evidence the
network output provides (cottoncross/counting/evidence.py):

    L    counted centerline length                      J    crossings (skeleton junctions)
    X    extra length of entangled strands              r_k  ruler fibers (isolated chains)

Fibers dropped on a plate cross and overlap in proportion to the number of fiber PAIRS,
N(N-1)/2 (the geometry of Buffon's needle), so length grows sub-linearly in N while the
number of crossings grows quadratically:

    log mu  ~ Student-t_3(m0, max(s0, 0.2))                         robust scale prior
    L + wX  ~ Normal(mu (N - h N(N-1)/2), mu^2 (gamma^2 N + delta^2))  overlap-corrected length
    J       ~ Normal(a + b N(N-1)/2, s^2 + mean)                    crossings per fiber pair
    r_k     ~ 0.7 Normal(mu, (eta mu)^2) + 0.3 Uniform(0, mu)       whole or shorter fiber

w in [0, 1] is how much the entanglement (multiplicity) head is trusted.  p(N | evidence)
integrates mu on a log grid; the count is its mode, reported with its probability and with
the posterior scale, which the fiber tracer uses.

The parameters are fitted on calibration photographs with human counts only, by
maximising the conditional likelihood of the true counts (the evidence model need not be
exact, only discriminative); a weak ridge keeps unused parameters at their start values.
`flags` switch evidence terms off (or on) for the ablations.  Two further terms were tested
on the development photographs and left out of GeoCount: detected fiber ends, E ~ Normal(
2 rho N + phi, kappa^2 2N + omega^2), because the end head is unreliable on real photographs
(variant "with_ends"); and border crossings, dominated by the device edge at the crop
boundary.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

N_MAX = 15
MU_GRID = np.exp(np.linspace(math.log(200.0), math.log(6000.0), 160))
NAMES = ("m0", "log_s0", "log_gamma", "log_delta", "log_h", "rho", "phi", "log_kappa",
         "log_omega", "a_j", "log_b_j", "log_s_j", "log_eta", "w_mult")
FULL = dict(length=True, overlap=True, free_scale=True, ends=False, crossings=True,
            rulers=True, multiplicity=True)
OFF = {k: False for k in FULL if k != "length"}
VARIANTS = {
    # name: flags; every variant is fitted on the same calibration photographs
    "geocount": FULL,
    "no_mult": dict(multiplicity=False),
    "no_rulers": dict(rulers=False),
    "no_crossings": dict(crossings=False),
    "with_ends": dict(ends=True),               # + detected fiber ends (not in GeoCount)
    "no_scale": dict(free_scale=False),
    "no_overlap": dict(overlap=False),
    "length": OFF,                              # calibrated equal-length rule
}
# Session robustness: photographs of a new session may be taken at another distance, so
# the scale prior is a Student-t (3 d.o.f.) in log mu whose width is never below 0.2.
SCALE_FLOOR, SCALE_DOF = 0.2, 3.0
FIXED_S0 = 0.02     # "no_scale": the prior is a spike at the calibrated scale
RULER_FULL = 0.7    # prior share of isolated chains that are whole fibers (rest: shorter)


def _norm(x, mean, var):
    return -0.5 * (np.log(2 * np.pi * var) + (x - mean) ** 2 / var)


class CountModel:
    """Integer fiber count with a latent per-image scale; see the module docstring."""

    def __init__(self, flags=None, theta=None):
        self.flags = dict(FULL)
        self.flags.update(flags or {})
        self.theta = None if theta is None else np.asarray(theta, float)

    # ------------------------------------------------------------------ parameters
    def params(self, theta=None):
        p = dict(zip(NAMES, self.theta if theta is None else theta))
        e, f = math.exp, self.flags
        return dict(
            m0=p["m0"],
            s0=max(e(p["log_s0"]) + .02, SCALE_FLOOR) if f["free_scale"] else FIXED_S0,
            gamma=e(p["log_gamma"]) + .02, delta=e(p["log_delta"]) + .05,
            h=e(p["log_h"]) if f["overlap"] else 0.0,
            rho=e(p["rho"]), phi=p["phi"], kappa=e(p["log_kappa"]) + .1,
            omega=e(p["log_omega"]) + .3,
            a_j=p["a_j"], b_j=e(p["log_b_j"]), s_j=e(p["log_s_j"]) + .5,
            eta=e(p["log_eta"]) + .03,
            w=1 / (1 + e(-p["w_mult"])) if f["multiplicity"] else 0.0)

    def _prior(self, q):
        z = (np.log(MU_GRID) - q["m0"]) / q["s0"]
        if not self.flags["free_scale"]:
            return -0.5 * z ** 2 - math.log(q["s0"])
        return -(SCALE_DOF + 1) / 2 * np.log1p(z ** 2 / SCALE_DOF) - math.log(q["s0"])

    @staticmethod
    def _arrays(evidence):
        col = lambda f: np.array([f(e) for e in evidence], float)[:, None, None]
        owner = np.array([i for i, e in enumerate(evidence) for _ in (e.get("rulers") or [])], int)
        rulers = np.array([r for e in evidence for r in (e.get("rulers") or [])], float)[:, None]
        return dict(L=col(lambda e: e["length"]), X=col(lambda e: e["mlength"] - e["length"]),
                    E=col(lambda e: e["ends"]), J=col(lambda e: e["junctions"]),
                    owner=owner, rulers=rulers)

    def _joint(self, a, q):
        """log p(evidence, N, mu) for every image on the (N, mu) grid -> (I, N_MAX, M)."""
        f = self.flags
        n = np.arange(1, N_MAX + 1, dtype=float)[None, :, None]
        pairs = n * (n - 1) / 2
        mu = MU_GRID[None, None, :]
        out = np.broadcast_to(self._prior(q)[None, None, :], (len(a["L"]), N_MAX, len(MU_GRID))).copy()
        if f["length"]:
            length = a["L"] + q["w"] * a["X"]
            out += _norm(length, mu * np.maximum(n - q["h"] * pairs, 0.3),
                         mu ** 2 * (q["gamma"] ** 2 * n + q["delta"] ** 2))
        if f["ends"]:
            out += _norm(a["E"], q["rho"] * 2 * n + q["phi"], q["kappa"] ** 2 * 2 * n + q["omega"] ** 2)
        if f["crossings"]:
            mean = q["a_j"] + q["b_j"] * pairs
            out += _norm(a["J"], mean, q["s_j"] ** 2 + np.maximum(mean, 0.5))
        if f["rulers"] and len(a["rulers"]):
            m = MU_GRID[None, :]
            whole = math.log(RULER_FULL) + _norm(a["rulers"], m, (q["eta"] * m) ** 2)
            short = math.log(1 - RULER_FULL) + np.where(a["rulers"] < m, -np.log(m), -np.inf)
            per = np.zeros((out.shape[0], len(MU_GRID)))
            np.add.at(per, a["owner"], np.logaddexp(whole, short))
            out += per[:, None, :]
        return out

    # ------------------------------------------------------------------ inference
    def posterior(self, e):
        """p(N | evidence), N = 1..N_MAX, and geometric-mean scale given the mode."""
        lj = self._joint(self._arrays([e]), self.params())[0]
        by_n = logsumexp(lj, axis=1)
        post = np.exp(by_n - logsumexp(by_n))
        k = int(np.argmax(post))
        w = np.exp(lj[k] - logsumexp(lj[k]))
        return post, float(np.exp((w * np.log(MU_GRID)).sum()))

    def predict(self, e):
        """Count, its posterior probability and the photo's estimated fiber length (px)."""
        if e["length"] <= 0:
            # The model was fitted for positive counts. A missing centerline cannot
            # distinguish an empty specimen from a failed segmentation.
            return dict(count=0, confidence=0.0, scale_px=float("nan"), posterior=[],
                        set90=[], status="no_evidence", review=True)
        post, scale = self.posterior(e)
        k = int(np.argmax(post))
        return dict(count=k + 1, confidence=float(post[k]), scale_px=scale,
                    posterior=post.tolist(), set90=prediction_set(post, 0.9),
                    status="estimated")

    # ------------------------------------------------------------------ fitting
    def fit(self, evidence, counts):
        if len(evidence) != len(counts):
            raise ValueError('Evidence and counts must have equal lengths')
        if any(not np.isfinite(n) or int(n) != n or not 1 <= n <= N_MAX for n in counts):
            raise ValueError('Reference counts must be integers in 1..15')
        data = [(e, int(n)) for e, n in zip(evidence, counts)
                if 1 <= int(n) <= N_MAX and e["length"] > 0]
        if len(data) < 3:
            raise ValueError("need at least three calibration photographs with fibers")
        ev = [e for e, _ in data]
        n = np.array([c for _, c in data], float)
        ratio = np.array([e["length"] for e in ev]) / n
        junctions = np.array([e["junctions"] for e in ev], float)
        pairs = n * (n - 1) / 2
        slope = float(np.polyfit(pairs, junctions, 1)[0]) if len(set(pairs)) > 1 else 1.0
        start = np.array([
            np.log(np.median(ratio)), np.log(max(np.std(np.log(ratio)), .05)), np.log(.12),
            np.log(.2), np.log(.03), np.log(max(np.median([e["ends"] / (2 * c) for e, c in data]), .2)),
            0.0, np.log(.6), np.log(1.0), float(np.median(junctions)), np.log(max(slope, .1)),
            np.log(2.0), np.log(.1), 0.0])
        arrays = self._arrays(ev)
        truth = (n - 1).astype(int)
        rows = np.arange(len(data))

        def loss(theta):
            by_n = logsumexp(self._joint(arrays, self.params(theta)), axis=2)
            ll = by_n[rows, truth] - logsumexp(by_n, axis=1)
            return -float(ll.sum()) + 0.05 * float(np.square(theta - start).sum())

        result = minimize(loss, start, method="Powell",
                          options=dict(maxiter=3000, xtol=1e-3, ftol=1e-5))
        self.fit_diagnostics = dict(success=bool(result.success), message=str(result.message),
                                    iterations=int(result.nit), objective=float(result.fun))
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError('Count calibration did not converge: '+str(result.message))
        self.theta = result.x
        return self

    def to_json(self):
        return dict(flags=self.flags, theta=[float(v) for v in self.theta],
                    params={k: float(v) for k, v in self.params().items()})

    @classmethod
    def from_json(cls, d):
        return cls(dict(d["flags"]), d["theta"])


def prediction_set(post, level=0.9):
    """Smallest set of counts (1-based) whose posterior probability reaches `level`: the
    count's analogue of a coverage interval."""
    post = np.asarray(post, float)
    order = np.argsort(-post)
    return sorted((order[:int(np.searchsorted(np.cumsum(post[order]), level - 1e-9)) + 1] + 1).tolist())


def fixed_scale_count(e, scale):
    """The equal-length rule of the previous pipeline: round(length / fixed scale)."""
    return max(1, int(math.floor(e["length"] / scale + 0.5))) if e["length"] > 0 else 0
