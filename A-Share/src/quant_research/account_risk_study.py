"""Predeclared account-risk experiment and causal background exposures."""
import numpy as np
from .actual_inventory_cost import inventory_specs, inventory_gate


def planned_specs(cfg):
    specs = inventory_specs(cfg)
    for spec in specs:
        spec['id'] = spec['id'].replace('actual69__', 'account74__')
    return specs


def paired_gate(frame, cfg):
    compatible = frame.copy()
    compatible['id'] = compatible.id.str.replace('account74__','actual69__',regex=False)
    return inventory_gate(compatible, cfg)


def known_background(selected, rows, features, decision, sleeve_budget):
    """Other actual shares, including locked claims, marked before matching.

    Features are from signal-day close. Holdings absent from that day's signal
    pool receive the predeclared beta-one fallback, never a future exposure.
    """
    if sleeve_budget <= 0 or decision['signal_date'] >= decision['trade_date']:
        raise ValueError('Invalid pre-order risk clock/budget')
    denominator = sleeve_budget / .2
    values = {}; beta_sum = 0.; missing = 0.; missing_names = 0
    beta_col = features['names'].index('market_beta_60d')
    for sid, total in decision['actual'].items():
        quantity = total - decision['sleeve_actual'].get(sid, 0)
        if quantity < 0:
            raise ValueError('Other sleeve ownership cannot be negative in a long account')
        if not quantity: continue
        row = rows.get(sid)
        # The engine can replace a suspended stale cum-action quote with an
        # independently verified ex-action mark. Preserve that precedence.
        quote = decision['known_marks'].get(sid)
        if quote is None:
            quote = row.decision_quote if row is not None else None
        if quote is None or not np.isfinite(quote) or quote < 0:
            raise ValueError('Existing exposure lacks a known valuation')
        value = quantity * quote / denominator
        idx = features['index'].get(sid)
        if idx is None:
            beta = 1.; missing += value; missing_names += 1
        else:
            beta = float(features['raw'][idx, beta_col])
            if not np.isfinite(beta):
                raise ValueError('Known feature interface contains invalid beta')
            beta = float(np.clip(beta, -1, 3))
        values[sid] = value; beta_sum += value * beta
    return np.array([values.get(s, 0.) for s in selected]), beta_sum, dict(
        fixed_other_weight=float(sum(values.values())),
        fallback_beta_weight=float(missing), fallback_beta_names=missing_names)
