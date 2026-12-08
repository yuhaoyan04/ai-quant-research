"""Certify unchanged native quote proxies from all dated issuer formulas."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_quote_controls import unchanged_bounded_quote_proof
from index_build.sources import digest


def run(candidate,inventory,formulas,quotes,output,quote_provider='sohu',pending_audit=None):
    if output.exists():raise ValueError('Use a fresh formula certificate packet')
    for root in [inventory.parent,formulas,quotes]:validate_files(root)
    sha=digest(candidate/'history.parquet')
    if json.loads((inventory.parent/'summary.json').read_text())['candidate_history_sha256']!=sha:
        raise ValueError('Inventory belongs to another candidate history')
    meta=json.loads((formulas/'summary.json').read_text())
    roots=[]
    for root,source_sha in meta['source_manifests'].items():
        root=Path(root)
        if digest(root/'manifest.json')!=source_sha:raise ValueError('Formula source binding changed')
        validate_files(root)
        if (root/'pdf').is_dir():roots.append(root)
    keys=pd.read_csv(inventory,float_precision='round_trip').set_index(['instrument_id','trade_date'])
    d=pd.read_csv(formulas/'connection_decisions.csv')
    targets=d.loc[d.status.eq('ALL_SOURCE_FORMULAS_EXPLAIN_NATIVE_REFERENCE_TICK')]
    current=pd.MultiIndex.from_frame(targets[['instrument_id','trade_date']]).isin(keys.index)
    excluded=targets.loc[~current].copy()
    targets=targets.loc[current].copy()
    if pending_audit:
        validate_files(pending_audit)
        pending=pd.read_csv(pending_audit/'unresolved_reference_rows.csv')
        targets=targets.loc[pd.MultiIndex.from_frame(targets[['instrument_id','trade_date']]).isin(pd.MultiIndex.from_frame(pending[['instrument_id','trade_date']]))].copy()
    clauses=pd.read_csv(formulas/'all_source_pricing_formulas.csv',dtype={'cash_exact_decimal':str,'bonus_exact_decimal':str})
    if targets.empty or not targets.trade_date.lt('2025-01-01').all():raise ValueError('Pre-2025 formula cohort required')
    dates=sorted(set(targets.trade_date)|{keys.loc[(r.instrument_id,r.trade_date)].previous_actual_date for r in targets.itertuples(index=False)})
    h=pd.read_parquet(candidate/'history.parquet',columns=['security_id','instrument_id','trade_date','open','high','low','close',
        'pre_close','pct_chg','reported_pre_close','reported_pct_chg','observed_trade','qfq_status'],
        filters=[('instrument_id','in',targets.instrument_id.tolist()),('trade_date','in',[pd.Timestamp(s) for s in dates])])
    h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index(['instrument_id','trade_date'])
    output.mkdir(parents=True);repairs=[];reviews=[];evidence=[]
    excluded.assign(reason='outside_current_unknown_inventory_no_readmission').to_csv(output/'source_matches_outside_current_inventory.csv',index=False)
    for row in targets.itertuples(index=False):
        try:
            key=(row.instrument_id,row.trade_date);target=keys.loc[key];native=h.loc[key]
            previous=h.loc[(row.instrument_id,target.previous_actual_date)]
            if native.qfq_status!='unconfirmed_action_break' or not native.observed_trade or not previous.observed_trade:
                raise ValueError('Wrong target or predecessor state')
            if native.pre_close!=native.reported_pre_close or native.pct_chg!=native.reported_pct_chg or previous.close!=target.previous_actual_close:
                raise ValueError('Original native quote differs from inventory')
            group=clauses.loc[clauses.instrument_id.eq(row.instrument_id)&clauses.trade_date.eq(row.trade_date)]
            ticks=set()
            for rec in group.itertuples(index=False):
                if rec.notice_date>row.trade_date:raise ValueError('Later disclosure is not contemporaneous formula evidence')
                if digest(Path(rec.text_path))!=rec.source_text_sha256:raise ValueError('Issuer formula text changed')
                if not any((p/'pdf'/f'{rec.article_code}.pdf').is_file() and digest(p/'pdf'/f'{rec.article_code}.pdf')==rec.source_pdf_sha256 for p in roots):
                    raise ValueError('Missing unchanged primary issuer original')
                ticks.add(((Decimal(str(previous.close))-Decimal(rec.cash_exact_decimal))/(1+Decimal(rec.bonus_exact_decimal))).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))
            if len(ticks)!=1 or ticks!={Decimal(str(native.pre_close))}:raise ValueError('All source formulas must imply the same native cent tick')
            proof=unchanged_bounded_quote_proof(quotes,row.instrument_id,target.previous_actual_date,row.trade_date,previous,native,quote_provider)
            anchor=group.sort_values(['notice_date','article_code']).iloc[0]
            repairs.append(dict(security_id=native.security_id,instrument_id=row.instrument_id,trade_date=row.trade_date,
                previous_close=previous.close,old_pre_close=native.pre_close,new_pre_close=native.pre_close,
                old_pct_chg=native.pct_chg,new_pct_chg=native.pct_chg,quote_sha256=proof['quote_sha256'],kind='primary_document',
                proof_mode='unconditional_dated_issuer_formula_and_independent_raw_quote',notice_date=anchor.notice_date,
                article_code=anchor.article_code,pdf_url=anchor.source_url,pdf_sha256=anchor.source_pdf_sha256,text_sha256=anchor.source_text_sha256,
                reference_basis='verified_reference_return_proxy',physical_entitlement_certified=False,
                contemporaneous_download_receipt_proved=False,holder_share_ratio_must_not_be_inferred_from_reference=True))
            evidence.append(dict(instrument_id=row.instrument_id,trade_date=row.trade_date,source_articles=sorted(group.article_code.unique()),
                all_formula_parameters=group[['cash_exact_decimal','bonus_exact_decimal']].drop_duplicates().to_dict('records'),
                source_formula_manifest_sha256=digest(formulas/'manifest.json'),actual_holder_parameters_inferred=False,**proof))
            status,reason='DATED_SOURCE_FORMULA_PROXY_CERTIFIED_NATIVE_PRICES_UNCHANGED',None
        except (ValueError,KeyError,TypeError,OSError) as exc:status,reason='SOURCE_FORMULA_REQUIRES_REVIEW',str(exc)
        reviews.append(dict(instrument_id=row.instrument_id,trade_date=row.trade_date,status=status,review_reason=reason))
    pd.DataFrame(repairs).to_parquet(output/'additional_reference_repairs.parquet',index=False)
    pd.DataFrame(reviews).to_csv(output/'connection_decisions.csv',index=False);write(output/'reference_proxy_evidence.json',evidence)
    write(output/'summary.json',dict(scope='pre2025_dated_primary_reference_proxy_only_not_holder_returns',certified=len(repairs),
        statuses=pd.DataFrame(reviews).status.value_counts().to_dict(),original_prices_changed=False,physical_entitlements_certified=False,
        formal_trading_admission=False,candidate_history_sha256=sha,source_code_sha256=digest(Path(__file__)),
        source_formula_manifest_sha256=digest(formulas/'manifest.json'),quote_source_manifest_sha256=digest(quotes/'manifest.json'),
        native_price_not_used_to_select_source_formulas=True,source_matches_outside_current_inventory=len(excluded),
        inventory_sha256=digest(inventory),quote_provider=quote_provider,
        pending_audit_manifest_sha256=digest(pending_audit/'manifest.json') if pending_audit else None,
        new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
    (output/'source_code').mkdir()
    for path in [Path(__file__),Path(__import__('index_build.history_quote_controls',fromlist=['x']).__file__)]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Historical formula quote certificates',len(repairs),'/',len(targets),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['candidate','inventory','formulas','quotes','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--quote-provider',choices=['sohu','eastmoney','sina'],default='sohu')
    p.add_argument('--pending-audit',type=Path)
    a=p.parse_args();run(a.candidate,a.inventory,a.formulas,a.quotes,a.output,a.quote_provider,a.pending_audit)
