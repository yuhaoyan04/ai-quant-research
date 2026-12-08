"""Source-only parameter sets for retrospective quotation checks, not accounts."""
from decimal import Decimal
from itertools import product
from .history_distributions import closed_per_ten_plan

KEYS=('cash','stock','reserve')


def calendar_reference_parameter_sets(observations):
    """Keep numeric/plan differences; compose independently identified legs.

    The caller must first admit the event's complete dated field reconciliation.
    Distinct CNINFO leg IDs define components. Other calendars may show one
    component or the full sum; a repeated annual row never doubles the payout.
    No native quotation enters parameter selection.
    """
    rows=[];legs={};tolerance=Decimal('.000005')
    for row in observations:
        if any(v in str(row.get('leg_type','')) for v in ['重整','股改']):raise ValueError('Nonordinary holder scope')
        explicit={}
        for key in KEYS:
            value=row.get(key)
            if value is None or str(value).strip() in ['', 'nan','None']:continue
            number=Decimal(str(value))
            if not number.is_finite() or number<0:raise ValueError('Invalid distribution number')
            explicit[key]=number
        plan=closed_per_ten_plan(row.get('plan',''))
        variants=set()
        if plan:
            variants.add(tuple(plan[k] for k in KEYS))
            variants.add(tuple(explicit.get(k,plan[k]) for k in KEYS))
        elif len(explicit)==3:variants.add(tuple(explicit[k] for k in KEYS))
        rows.append((row,variants))
        if row['source_kind']=='cninfo' and row.get('leg_id'):
            if not variants:raise ValueError('Incomplete typed distribution leg')
            legs.setdefault(row['leg_id'],set()).update(variants)
    if len(legs)<=1:result=set().union(*(v for r,v in rows))
    else:
        count=1
        for v in legs.values():count*=len(v)
        if len(legs)>6 or count>128:raise ValueError('Too many unresolved source parameter combinations')
        result={tuple(sum((v[i] for v in combination),Decimal(0)) for i in range(3)) for combination in product(*legs.values())}
        totals=set(result)
        for row,variants in rows:
            if row['source_kind']=='cninfo':continue
            for v in variants:
                # Quantity comparison establishes total-vs-component scope;
                # this never compares to a native market reference price.
                if any(all(abs(a-b)<=tolerance for a,b in zip(v,total)) for total in totals):result.add(v)
    if not result:raise ValueError('No complete source parameter sets')
    return sorted(result)


def parameter_set_reference_ticks(previous_close,parameters,tick='.01'):
    p=Decimal(str(previous_close));quantum=Decimal(tick)
    if not p.is_finite() or p<=0 or quantum<=0:raise ValueError('Positive reference and tick required')
    from decimal import ROUND_HALF_UP
    return sorted({str((((p-cash)/(1+stock+reserve))/quantum).quantize(Decimal(1),rounding=ROUND_HALF_UP)*quantum)
        for cash,stock,reserve in parameters})
