"""Conservative reference-price evidence; no opening-gap or return-based fitting."""

import numpy as np
import pandas as pd


def parse_bounded_sohu(payload, start, end):
    if not '2006-01-01' <= start <= end < '2025-01-01':
        raise ValueError('Historical data-quality requests only')
    if not isinstance(payload,list) or len(payload)!=1 or payload[0].get('status')!=0:
        raise ValueError('Missing successful historical quote response')
    values=payload[0].get('hq',[])
    if not values:raise ValueError('Empty historical quotes')
    columns=['trade_date','open','close','change','pct_chg','low','high','lots','amount_10k','turnover']
    f=pd.DataFrame([r[:10] for r in values],columns=columns)
    if not f.trade_date.between(start,end).all() or f.trade_date.duplicated().any():
        raise ValueError('Quote response outside requested boundary or duplicate dates')
    for name in columns[1:]:f[name]=pd.to_numeric(f[name].astype(str).str.rstrip('%'),errors='coerce')
    # Historical BSE rows swap the change and percentage fields (including a
    # misleading percent suffix). Test both schemas against the same price
    # identity; ambiguity must remain a gap, never a preferred fit.
    a=f.close-f.change;b=f.close-f.pct_chg
    good_a=a.gt(0)&np.isfinite(f.pct_chg)&((100*(f.close/a-1)-f.pct_chg).abs()<=.05)
    good_b=b.gt(0)&np.isfinite(f.change)&((100*(f.close/b-1)-f.change).abs()<=.05)
    ambiguous=good_a&good_b&a.sub(b).abs().gt(1e-8)
    swapped=good_b&~good_a
    f['raw_change_field']=f.change;f['raw_percentage_field']=f.pct_chg
    f['source_schema']=np.where(ambiguous,'ambiguous',np.where(swapped,'legacy_swapped',np.where(good_a,'standard','invalid')))
    f['pre_close']=a.where(~swapped,b)
    f['change']=f.raw_change_field.where(~swapped,f.raw_percentage_field)
    f['pct_chg']=f.raw_percentage_field.where(~swapped,f.raw_change_field)
    f['reference_consistent']=(good_a|good_b)&~ambiguous
    f.loc[~f.reference_consistent,'pre_close']=np.nan
    return f.sort_values('trade_date').reset_index(drop=True)


def resolve_uniform_sohu_schema(payload, start, end):
    """Identify fixed response columns from two or more unambiguous dated rows.

    Mixed or invalid responses retain their ties. Neither prior close nor an
    expected corporate action is used to select the response's column order.
    """
    f=parse_bounded_sohu(payload,start,end)
    informative=f.raw_change_field.sub(f.raw_percentage_field).abs().gt(1e-8)
    anchors=f.loc[f.source_schema.isin(['standard','legacy_swapped'])&informative]
    kinds=anchors.source_schema.unique()
    proof=dict(anchors=len(anchors),anchor_dates=anchors.trade_date.tolist(),
        original_ambiguous_rows=int(f.source_schema.eq('ambiguous').sum()),resolved=0,
        schema=None,method='uniform_response_schema_identified_by_unambiguous_price_identities')
    if len(anchors)<2 or len(kinds)!=1 or f.source_schema.eq('invalid').any():return f,proof
    schema=kinds[0];mask=f.source_schema.eq('ambiguous')
    if schema=='legacy_swapped':
        f.loc[mask,'change']=f.loc[mask,'raw_percentage_field']
        f.loc[mask,'pct_chg']=f.loc[mask,'raw_change_field']
    else:
        f.loc[mask,'change']=f.loc[mask,'raw_change_field']
        f.loc[mask,'pct_chg']=f.loc[mask,'raw_percentage_field']
    reference=f.close-f.change
    valid=reference.gt(0)&((100*(f.close/reference-1)-f.pct_chg).abs()<=.05)
    if not valid.all():raise ValueError('Uniform source schema contradicts a response row')
    f.loc[mask,'pre_close']=reference[mask]
    f.loc[mask,'reference_consistent']=True
    f.loc[mask,'source_schema']=schema+'_response_proved'
    proof.update(schema=str(schema),resolved=int(mask.sum()))
    return f,proof


def actual_rights_terms(frame):
    """Actual issue changes the ex-right reference; individual entitlement is separate."""
    f=frame.copy()
    before=pd.to_numeric(f.TOTAL_SHARES_BEFORE,errors='coerce')
    issued=pd.to_numeric(f.ISSUE_NUM,errors='coerce')
    after=pd.to_numeric(f.TOTAL_SHARES_AFTER,errors='coerce')
    price=pd.to_numeric(f.ISSUE_PRICE,errors='coerce')
    valid=(before.gt(0)&issued.gt(0)&price.ge(0)&np.isfinite(after)&((before+issued-after).abs()<=1))
    f['actual_ratio']=(issued/before).where(valid)
    f['nominal_entitlement']=pd.to_numeric(f.PLACING_RATIO,errors='coerce')/10
    f['valid_share_equation']=valid
    return f


def reference_from_terms(previous, cash=0., bonus=0., reserve=0., rights=0., rights_price=0.):
    values=np.array([previous,cash,bonus,reserve,rights,rights_price],dtype=float)
    if not np.isfinite(values).all() or previous<=0 or (values[1:]<0).any():
        raise ValueError('Finite nonnegative action terms and positive prior close required')
    return (previous-cash+rights*rights_price)/(1+bonus+reserve+rights)
