"""Keep numerical development acceptance separate from access to reserved outcomes."""

from math import isfinite


CHECKS = ('pooled_ir','positive_years','positive_pooled_ci','cost_stress',
          'latest_top5','incremental_old','incremental_previous')


def access_decision(summary, records):
    """A passing flag alone never authorizes reading test returns.

    Receipts must cover the complete retained family, including failed candidates.
    Independent evaluation is intentionally absent from the pre-test gate.
    """
    if (summary.get('holdout_accessed') is not False
            or summary.get('test_data_remain_sealed') is not True
            or summary.get('acceptance_covers_entire_retained_family') is not True):
        raise ValueError('Sealed outcomes and complete development evidence required')
    names=[r['strategy'] for r in records]
    if len(names)!=len(set(names)) or len(names)!=summary['current_unique_candidates']:
        raise ValueError('Acceptance must cover every distinct retained candidate')
    passed=[]
    for row in records:
        if any(type(row.get(k)) is not bool for k in CHECKS):
            raise ValueError('Missing or non-boolean development checks')
        numerical=(isfinite(row['active_sharpe']) and row['active_sharpe']>=2
                   and isfinite(row['geometric_net_excess']) and row['geometric_net_excess']>0
                   and all(isfinite(row[k]) and row[k]<=.05 for k in ['old_holm_p','previous_holm_p']))
        eligible=all(row[k] for k in CHECKS) and numerical
        if eligible!=row['historical_checks_passed']:
            raise ValueError('Acceptance flag contradicts the fixed numerical conditions')
        if eligible:passed.append(row['strategy'])
    if bool(passed)!=summary['development_gate_passed']:
        raise ValueError('Summary contradicts candidate acceptance')
    return dict(state='DEVELOPMENT_PASSED_PENDING_FROZEN_PROTOCOL' if passed else 'DEVELOPMENT_ONLY',
                passing_candidates=passed,development_gate_passed=bool(passed),
                may_prepare_reserved_protocol=bool(passed),test_data_remain_sealed=True,
                test_access_authorized=False,independent_evaluation_required_after_freeze=True)
