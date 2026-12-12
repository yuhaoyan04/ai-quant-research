"""Fixed, outcome-blind signal and portfolio contrasts against the sealed V82 winner."""
import numpy as np
from scipy.stats import rankdata


def symmetric(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Signal must be a finite vector")
    if len(x) < 2:
        return np.zeros_like(x)
    return 2 * (rankdata(x, method="average") - 1) / (len(x) - 1) - 1


def robust_z(values):
    """Same-day median/MAD, with IQR and zero fallbacks; no time-series/Y input."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Signal must be a finite vector")
    if not len(x):
        return x.copy()
    center = np.median(x)
    scale = 1.4826 * np.median(abs(x - center))
    if scale <= 1e-15:
        lo, hi = np.quantile(x, [.25, .75])
        scale = (hi - lo) / 1.349
    if scale <= 1e-15:
        return np.zeros_like(x)
    return np.clip((x - center) / scale, -3, 3) / 3


def variants():
    common = dict(model_mix={"cat": 1.0}, model_weight=.2, output_transform="rank")
    return [
        dict(common, name="control"),
        dict(common, name="model_weight40", model_weight=.4),
        dict(common, name="model_only", model_weight=1.),
        dict(common, name="model_robust_z", output_transform="robust_z"),
        dict(common, name="ensemble_cat_forest", model_mix={"cat": .7, "rf": .15, "et": .15}),
        dict(common, name="ensemble_cat_ridge", model_mix={"cat": .7, "ridge": .3}),
        dict(common, name="ensemble_diverse", model_mix={"cat": .5, "rf": .125, "et": .125, "ridge": .25}),
        dict(common, name="actual_sleeve", cost_reference="actual_sleeve"),
        dict(common, name="turnover_double", turnover_cost=.003),
        dict(common, name="buffer20", resize_band=.2),
        dict(common, name="candidate100", names_total=100),
        dict(common, name="beta080", beta_cap=.8),
    ]


def blend(forecasts, quality, risk, beta, spec):
    mix = spec["model_mix"]
    if not mix or any(v < 0 or not np.isfinite(v) for v in mix.values()) or abs(sum(mix.values()) - 1) > 1e-12:
        raise ValueError("Ensemble weights must form a convex combination")
    if spec["output_transform"] not in {"rank", "robust_z"}:
        raise ValueError("Unknown output transformation")
    transform = symmetric if spec["output_transform"] == "rank" else robust_z
    model = sum(weight * transform(forecasts[name]) for name, weight in mix.items())
    q, v, b = [np.asarray(x, float) for x in (quality, risk, beta)]
    if not (model.shape == q.shape == v.shape == b.shape) or not np.isfinite([q, v, b]).all():
        raise ValueError("Signal/feature alignment differs")
    amount = spec["model_weight"]
    if not np.isfinite(amount) or not 0 <= amount <= 1:
        raise ValueError("Model contribution must be between zero and one")
    # Exact original .2/.25/-.25/-.30 at amount=.2; preserve relative style mix.
    style = (1 - amount) / .8
    return amount * model + (.25 * style) * q - (.25 * style) * v - (.30 * style) * b


def admission(candidate, control):
    """Explicitly fixed joint economic gate; no promotion from IC or one label."""
    a = candidate.sort_values("cut").set_index("cut")
    b = control.sort_values("cut").set_index("cut")
    if len(a) != 5 or not a.index.equals(b.index) or a.index.nunique() != 5:
        raise ValueError("Need all five matched cuts")
    delta = a.sharpe - b.sharpe
    checks = dict(
        sharpe_median_gain=float(a.sharpe.median() - b.sharpe.median()) >= .02,
        paired_median_gain=float(delta.median()) > 0,
        four_paired_wins=int((delta > 0).sum()) >= 4,
        worst_drawdown_not_worse=float(a.max_drawdown.max()) <= float(b.max_drawdown.max()) + 1e-12,
        cagr_median_not_worse=float(a.cagr.median()) >= float(b.cagr.median()) - 1e-12,
        all_invested=bool((a.mean_gross >= .9).all()),
        invested_median_not_reduced=float(a.mean_gross.median()) >= float(b.mean_gross.median()) - .01,
    )
    return dict(passed=all(checks.values()), checks=checks,
                median_sharpe_gain=float(a.sharpe.median() - b.sharpe.median()),
                paired_median_sharpe_gain=float(delta.median()), wins=int((delta > 0).sum()))
