"""Pre-order stock ownership and exact net-target L1 turnover references.

All quantities are known before matching. No realized fill, bar capacity or
future return is passed to the optimizer. Economic shares include stock claims;
claim cash and subscription deposits are not fictitious shares.
"""
from copy import deepcopy
import math
import numpy as np


def inventory_specs(config):
    from .long_only_iteration import planned_specs
    specs = planned_specs(config)
    for spec in specs:
        spec['id'] = spec['id'].replace('long68__', 'actual69__')
        if spec['cost_reference'] not in {'old_target','actual_sleeve','actual_net'}:
            raise ValueError('Unknown declared cost reference')
        if spec['resize_basis'] not in {'old_target','actual_net'}:
            raise ValueError('Unknown declared resize reference')
    if set(config['paired_reference']) != set(config['variants'])-{'control'}:
        raise ValueError('Every candidate needs a declared paired reference')
    return specs


def inventory_gate(frame, config):
    expected=inventory_specs(config)
    if set(frame.id)!={s['id'] for s in expected} or frame.id.duplicated().any():
        raise ValueError('Incomplete actual-inventory matrix')
    if not frame.audited.all() or not np.isfinite(frame[['sharpe','cagr','max_drawdown','mean_long']]).all().all():
        raise ValueError('All accounts must be finite and independently audited')
    g=config['promotion_gate']; rows=[]
    for variant, reference in config['paired_reference'].items():
        for label in config['labels']:
            a=frame.loc[frame.variant.eq(variant)&frame.label.eq(label)].set_index('cut').sort_index()
            b=frame.loc[frame.variant.eq(reference)&frame.label.eq(label)].set_index('cut').sort_index()
            control=frame.loc[frame.variant.eq('control')&frame.label.eq(label)].set_index('cut').sort_index()
            if len(a)!=len(config['folds']) or not a.index.equals(b.index) or not a.index.equals(control.index):
                raise ValueError('Fold pairing mismatch')
            delta=a.sharpe-b.sharpe; total=a.sharpe-control.sharpe
            checks=dict(enough_wins=int((delta>0).sum())>=g['min_paired_sharpe_wins_per_label'],
                median_gain=float(delta.median())>=g['min_median_sharpe_gain'],
                drawdown=float(a.max_drawdown.median()-b.max_drawdown.median())<=g['max_median_drawdown_increase'],
                worst_cagr=float(a.cagr.min()-b.cagr.min())>=-g['max_worst_cagr_decrease'],
                invested=float(a.mean_long.min())>=g['min_mean_long_exposure'],
                beats_original=int((total>0).sum())>=g['min_paired_sharpe_wins_per_label'] and
                               float(total.median())>=g['min_median_sharpe_gain'])
            rows.append(dict(variant=variant,reference=reference,label=label,
                sharpe_wins=int((delta>0).sum()),paired_sharpe_gain_median=float(delta.median()),
                original_sharpe_wins=int((total>0).sum()),original_sharpe_gain_median=float(total.median()),
                passed=all(checks.values()),checks=checks))
    return rows


def net_quantities(mapping):
    return {s: int(q) for s, q in mapping.items() if q}


def decision_state(*, trade_date, signal_date, refresh, positions, inventory,
                   stock_claims, events, targets, marks, capital):
    if not signal_date < trade_date or len(inventory) != 5 or len(targets) != 5:
        raise ValueError('Invalid five-sleeve pre-order clock')
    if not 0 <= refresh < 5 or not math.isfinite(capital) or capital <= 0:
        raise ValueError('Invalid refresh or known NAV')
    economic = [dict(s) for s in inventory]
    for event_id, shares in stock_claims.items():
        if len(shares) != 5:
            raise ValueError('Claim ownership must cover all sleeves')
        sid = events[event_id].security_id
        for i, q in enumerate(shares):
            economic[i][sid] = economic[i].get(sid, 0) + int(q)
    total = {}
    for sleeve in economic:
        for sid, q in sleeve.items(): total[sid] = total.get(sid, 0) + int(q)
    if net_quantities(total) != net_quantities(positions):
        raise ValueError('Economic sleeve ownership does not sum to actual inventory')
    other = {}
    for i, sleeve in enumerate(targets):
        if i != refresh:
            for sid, q in sleeve.items(): other[sid] = other.get(sid, 0) + int(q)
    return dict(trade_date=trade_date, signal_date=signal_date, refresh=refresh,
                actual=net_quantities(positions), sleeve_actual=net_quantities(economic[refresh]),
                other_targets=net_quantities(other), targets=deepcopy(targets),
                known_marks=dict(marks), capital=float(capital))


def reference_quantity(sid, old_target, decision, basis):
    if basis == 'old_target': return int(old_target.get(sid, 0))
    if decision is None:
        raise ValueError('Actual-inventory costs require a pre-order decision snapshot')
    if basis == 'actual_sleeve': return int(decision['sleeve_actual'].get(sid, 0))
    if basis == 'actual_net':
        return int(decision['actual'].get(sid, 0) - decision['other_targets'].get(sid, 0))
    raise ValueError('Unknown inventory cost reference')


def resize_reference(sid, old_target, decision, basis):
    # A negative residual target means other sleeves already request more than
    # actual inventory. A long-only quantity buffer cannot preserve a short.
    return max(0, reference_quantity(sid, old_target, decision, basis))


def target_trade_l1(new_target, decision, prices):
    """Estimated whole-account trade notional before fills and cash scaling."""
    names = set(new_target) | set(decision['actual']) | set(decision['other_targets'])
    total = 0.
    for sid in names:
        delta = new_target.get(sid, 0) + decision['other_targets'].get(sid, 0) - decision['actual'].get(sid, 0)
        if delta:
            price = prices.get(sid)
            if price is None or not math.isfinite(price) or price < 0:
                raise ValueError('Every nonzero known trade needs a valid mark')
            total += abs(delta) * price
    return total
