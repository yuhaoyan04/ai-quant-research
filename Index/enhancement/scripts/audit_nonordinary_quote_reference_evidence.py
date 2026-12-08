"""Check published scalar reference prices without certifying holder allocations."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.history_primary_levels import explicit_reference_levels,source_levels_at_tick
from index_build.sources import digest

PARSER=Path(__import__('index_build.history_primary_levels',fromlist=['x']).__file__)
PARSER_SHA=digest(PARSER)


def run(inventory,fieldbook,originals,authorization,output):
    if output.exists():raise ValueError('Use fresh nonordinary quote-only evidence')
    for root in [inventory,fieldbook,*originals]:validate_files(root)
    cases=pd.read_csv(inventory/'connection_decisions.csv')
    observations=pd.read_csv(inventory/'original_holder_clause_inventory.csv')
    authorized_quality_historical_rows('{"rows":[]}',['rows'],cases.trade_date.min(),cases.trade_date.max(),json.loads(authorization.read_text()))
    market=pd.read_csv(fieldbook/'connection_decisions.csv',usecols=['instrument_id','trade_date','quoted_pre_close','previous_actual_close'],float_precision='round_trip').set_index(['instrument_id','trade_date'])
    candidates={};receipts={}
    for root in originals:
        receipts[str(root)]=pd.read_csv(root/'document_receipts.csv').set_index('article_code')
        for article in receipts[str(root)].index:
            candidates.setdefault(article,[]).append(root)
    output.mkdir(parents=True);statements=[];decisions=[]
    (output/'source_code').mkdir()
    for path in [Path(__file__),PARSER]:(output/'source_code'/path.name).write_bytes(path.read_bytes())
    for target in cases.itertuples(index=False):
        source=observations.loc[observations.instrument_id.eq(target.instrument_id)&observations.trade_date.eq(target.trade_date)&
            observations.target_date_declared&observations.original_issuer_code_verified&observations.notice_date.le(target.trade_date)]
        primary=[]
        for n in source.drop_duplicates('article_code').itertuples(index=False):
            for root in candidates.get(n.article_code,[]):
                meta=receipts[str(root)].loc[n.article_code]
                if meta.status!='CAPTURED':continue
                pdf=root/'pdf'/f'{n.article_code}.pdf';text=root/'text'/f'{n.article_code}.txt'
                if digest(pdf)!=n.pdf_sha256 or digest(text)!=n.text_sha256:raise ValueError('Inventory issuer original changed')
                for p in explicit_reference_levels(text.read_text()):
                    if p['source_explicit_effective_date'] and p['source_explicit_effective_date']!=target.trade_date:
                        p['unconditional_scalar_statement']=False
                    record=dict(instrument_id=target.instrument_id,trade_date=target.trade_date,article_code=n.article_code,
                        notice_date=n.notice_date,pdf_sha256=n.pdf_sha256,text_sha256=n.text_sha256,original_url=n.original_url,
                        source_effective_dates=n.source_effective_dates,**p)
                    statements.append(record);primary.append(record)
                break
        prices=source_levels_at_tick(primary);native=Decimal(str(market.loc[(target.instrument_id,target.trade_date),'quoted_pre_close']))
        expected=Decimal(prices[0]) if len(prices)==1 else None
        status='PRIMARY_SCALAR_REFERENCE_MATCHES_NATIVE_QUOTE' if expected is not None and expected==native else (
            'PRIMARY_SCALAR_REFERENCE_DIFFERS_FROM_NATIVE_QUOTE' if expected is not None else
            'CONFLICTING_PUBLISHED_SCALAR_REFERENCES' if prices else 'NO_UNIQUE_CURRENT_DATED_SCALAR_REFERENCE')
        decisions.append(dict(instrument_id=target.instrument_id,trade_date=target.trade_date,event_type=target.event_type,status=status,
            native_quoted_pre_close=float(native),unique_primary_cent_levels=';'.join(prices),
            source_articles=';'.join(sorted({r['article_code'] for r in primary if r['unconditional_scalar_statement']})),
            native_equality_not_used_to_select_source_statements=True,actual_holder_cash_or_shares_inferred=False,
            raw_quote_overridden=False,full_physical_account_admission=False))
    d=pd.DataFrame(decisions);d.to_csv(output/'connection_decisions.csv',index=False)
    pd.DataFrame(statements).to_csv(output/'all_primary_scalar_statements.csv',index=False)
    write(output/'summary.json',dict(scope='authorized_isolated_nonordinary_quote_reference_only_not_holder_entitlements',connections=len(d),
        statuses=d.status.value_counts().to_dict(),source_scalar_statements=len(statements),
        native_price_not_used_to_select_source_parameters=True,physical_entitlements_certified=False,
        full_physical_account_admission=False,stock_or_portfolio_returns_computed=0,factor_or_label_columns_decoded=0,
        new_fits=0,new_backtests=0,strategy_test_state='SEALED',authorization_sha256=digest(authorization),
        source_manifests={str(root):digest(root/'manifest.json') for root in [inventory,fieldbook,*originals]},
        source_code_sha256=digest(Path(__file__)),parser_sha256=PARSER_SHA))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Nonordinary published reference quotes',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['inventory','fieldbook','authorization','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--originals',type=Path,action='append',required=True)
    a=p.parse_args();run(a.inventory,a.fieldbook,a.originals,a.authorization,a.output)
