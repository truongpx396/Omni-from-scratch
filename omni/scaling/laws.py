# GENERATED from chapters/ch09_scaling/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch09_scaling (see its README for the explanation)."""

import numpy as np


def predict(fit, compute):
    """Loss that a fit {E, A, alpha} predicts at the given training compute."""
    return fit["E"] + fit["A"] * np.asarray(compute, dtype=float) ** -fit["alpha"]


def fit_with_floor(compute, loss, floor):
    """Best {E, A, alpha} for a fixed floor E: a straight-line fit of log(loss - E) on log(C)."""
    slope, intercept = np.polyfit(np.log(compute), np.log(loss - floor), 1)
    return {"E": float(floor), "A": float(np.exp(intercept)), "alpha": float(-slope)}


def fit_power_law(compute, loss, grid=200, rounds=4):
    """Fit loss = E + A * compute^(-alpha); return the dict {E, A, alpha}."""
    compute, loss = np.asarray(compute, dtype=float), np.asarray(loss, dtype=float)
    lo, hi, best = 0.0, loss.min() * (1 - 1e-6), None
    for _ in range(rounds):  # a coarse search over E, then finer searches around the best one
        floors = np.linspace(lo, hi, grid)
        fits = [fit_with_floor(compute, loss, e) for e in floors]
        errors = [((predict(f, compute) - loss) ** 2).sum() for f in fits]
        best = fits[int(np.argmin(errors))]
        step = (hi - lo) / (grid - 1)
        lo, hi = max(0.0, best["E"] - step), min(loss.min() * (1 - 1e-9), best["E"] + step)
    return best


def compute_for_loss(fit, target):
    """Training compute at which the fit reaches `target` loss (which must be above E)."""
    return ((target - fit["E"]) / fit["A"]) ** (-1 / fit["alpha"])


def chinchilla_optimal(compute, tokens_per_param=20.0):
    """(parameters, tokens) that spend `compute` = 6 N D best, with D = tokens_per_param × N."""
    params = (compute / (6 * tokens_per_param)) ** 0.5
    return params, tokens_per_param * params
