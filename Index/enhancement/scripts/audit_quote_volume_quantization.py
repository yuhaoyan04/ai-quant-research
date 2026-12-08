"""Diagnose volume units with trade-value bounds and a separate rounding audit."""
import argparse
from decimal import Decimal,ROUND_HALF_UP
import json
from pathlib import Path
import numpy as np
import pandas as pd
from collect_full_history_evidence import write
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.history_market import quote_frame,unit_certificate
from index_build.sources import digest


def run(audit,source,candidate,authorization,output):
    if output.exists():raise ValueError('Use a fresh volume-format audit')
    a=json.loads(authorization.read_text());authorized_quality_historical_rows('{"rows":[]}',['rows'],'2025-01-01','2026-11-25',a)
    f=pd.read_csv(audit/'coverage.csv');f=f.loc[f.status.eq('UNPROVED_VOLUME_OR_AMOUNT_UNIT')]
    output.mkdir(parents=True);decisions=[];examples=[]
    for r in f.itertuples(index=False):
        code=r.instrument_id;year=int(r.year)
        p=source/'receipts'/f'{code}_{year}.json';receipt=json.loads(p.read_text());raw=source/'responses'/f'{code}_{year}.bin';selected=source/'selected'/f'{code}_{year}.json'
        if digest(raw)!=receipt['raw_sha256'] or digest(selected)!=receipt['selected_sha256']:raise ValueError('Changed independent response')
        native=pd.read_parquet(candidate/f'year={year}/data.parquet',columns=['instrument_id','trade_date','observed_trade','open','high','low','close','volume','amount'])
        native=native.loc[native.instrument_id.eq(code)&native.observed_trade].copy();native.trade_date=native.trade_date.dt.strftime('%Y-%m-%d')
        independent=quote_frame(json.loads(selected.read_text()));certificate=unit_certificate(native,independent)
        amount_multiplier=certificate['amount_multiplier'];paired=native.merge(independent,on='trade_date',suffixes=('_native',''))
        same=np.ones(len(paired),bool)
        for k in ['open','high','low','close']:same&=paired[k].eq(paired[k+'_native'])
        paired=paired.loc[same&paired.volume.gt(0)&paired.provider_volume.gt(0)&paired.provider_amount.gt(0)]
        bounds={}
        for multiplier in [1,100]:
            # A rounding model is a declared candidate schema, checked below
            # against every native date, not an enlarged price-error tolerance.
            vmin=(paired.provider_volume-.5)*multiplier;vmax=(paired.provider_volume+.5)*multiplier
            quantum=np.array([float(Decimal(1).scaleb(Decimal(s).as_tuple().exponent)) for s in paired.provider_amount_text])
            if amount_multiplier:
                amin=(paired.provider_amount-.5*quantum)*amount_multiplier;amax=(paired.provider_amount+.5*quantum)*amount_multiplier
                feasible=(amax.ge(paired.low*vmin)&amin.le(paired.high*vmax))
                bounds[multiplier]=int(feasible.sum())
            else:bounds[multiplier]=0
        candidates=[m for m,c in bounds.items() if c>=2 and all(v==0 for k,v in bounds.items() if k!=m)]
        multiplier=candidates[0] if len(candidates)==1 else None
        matches=[]
        for n in paired.itertuples(index=False):
            expected=(Decimal(str(n.volume))/Decimal(multiplier)).quantize(Decimal('1'),rounding=ROUND_HALF_UP) if multiplier else None
            matched=expected is not None and expected==Decimal(n.provider_volume_text);matches.append(matched)
            examples.append(dict(instrument_id=code,trade_date=n.trade_date,native_volume_shares=n.volume,provider_volume_text=n.provider_volume_text,
                whole_lot_rounding_matches=matched,converted_provider_minus_native=float(Decimal(n.provider_volume_text)*Decimal(multiplier)-Decimal(str(n.volume))) if multiplier else None,
                control_role='format_identification' if len(matches)<=2 else 'remaining_date_validation',source_selected_sha256=receipt['selected_sha256']))
        status='UNIQUE_UNIT_AND_WHOLE_LOT_QUANTIZATION_VERIFIED' if multiplier and len(matches)>2 and all(matches) else 'SOURCE_VOLUME_FORMAT_STILL_UNPROVED'
        decisions.append(dict(instrument_id=code,year=year,status=status,control_dates=len(paired),volume_multiplier=multiplier,
            trade_value_feasible_counts=json.dumps(bounds),whole_lot_rounding_matches=sum(matches),all_other_dates_validated=bool(len(matches)>2 and all(matches[2:])),
            original_printed_precision_certificate_retained=True,source_volume_is_rounded_not_exact_shares=True,automatic_bar_override=False))
    d=pd.DataFrame(decisions);d.to_csv(output/'format_decisions.csv',index=False);pd.DataFrame(examples).to_csv(output/'dated_quantization_checks.csv',index=False)
    write(output/'summary.json',dict(stock_years=len(d),statuses=d.status.value_counts().to_dict(),candidate_changed=False,
        no_price_tolerance_relaxed=True,rounded_source_volumes_not_substituted_for_native_exact_volumes=True,
        new_fits=0,new_backtests=0,factor_or_label_columns_decoded=0,strategy_returns_computed=0,strategy_test_state='SEALED',
        source_code_sha256=digest(Path(__file__)),source_manifest_sha256=digest(source/'manifest.json'),
        prior_audit_manifest_sha256=digest(audit/'manifest.json'),authorization_sha256=digest(authorization)))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Source volume format audit',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['audit','source','candidate','authorization','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.audit,a.source,a.candidate,a.authorization,a.output)
