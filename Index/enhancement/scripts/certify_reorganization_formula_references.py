"""Bind issuer formulas and exactly identified supplements to raw quote controls."""
import argparse
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import re

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_primary_levels import explicit_reference_levels,source_levels_at_tick
from index_build.history_quote_controls import unchanged_bounded_quote_proof
from index_build.history_reorganization_formula import bind_supplementary_pricing_source,evaluate_reorganization_reference,normalize
from index_build.sources import digest


def run(candidate,inventory,originals,texts,plan,quotes,output):
    if output.exists():raise ValueError('Use a fresh reorganization formula certificate packet')
    for root in [inventory.parent,originals,texts,quotes]:validate_files(root)
    config=json.loads(plan.read_text())
    if config['scope']!='pre2025_reorganization_quote_formula_source_pairing_only':raise ValueError('Formula plan scope changed')
    sha=digest(candidate/'history.parquet')
    if json.loads((inventory.parent/'summary.json').read_text())['candidate_history_sha256']!=sha:raise ValueError('Candidate changed after source inventory')
    keys=pd.read_csv(inventory,float_precision='round_trip').set_index(['instrument_id','trade_date'])
    notices=pd.read_csv(originals/'notices.csv');receipts=pd.read_csv(originals/'document_receipts.csv').set_index('article_code')
    dates=set();codes=set()
    for c in config['cases']:
        k=(c['instrument_id'],c['trade_date']);target=keys.loc[k]
        if not target.previous_actual_date<c['trade_date']<'2025-01-01':raise ValueError('Pre-2025 source windows only')
        dates.update([c['trade_date'],target.previous_actual_date]);codes.add(c['instrument_id'])
    h=pd.read_parquet(candidate/'history.parquet',columns=['security_id','instrument_id','trade_date','open','high','low','close',
        'pre_close','pct_chg','reported_pre_close','reported_pct_chg','observed_trade','qfq_status'],
        filters=[('instrument_id','in',sorted(codes)),('trade_date','in',[pd.Timestamp(v) for v in dates])])
    h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d');h=h.set_index(['instrument_id','trade_date'])
    output.mkdir(parents=True);repairs=[];evidence=[];reviews=[]
    for c in config['cases']:
        try:
            key=(c['instrument_id'],c['trade_date']);target=keys.loc[key];native=h.loc[key];previous=h.loc[(c['instrument_id'],target.previous_actual_date)]
            if native.qfq_status!='unconfirmed_action_break' or not native.observed_trade or not previous.observed_trade:raise ValueError('Wrong original target/prior state')
            if native.pre_close!=native.reported_pre_close or native.pct_chg!=native.reported_pct_chg or previous.close!=target.previous_actual_close:
                raise ValueError('Native quotations differ from unchanged inventory')
            documents=[]
            for field in ['issuer_article','supplement_article']:
                article=c[field];rows=notices.loc[notices.article_code.eq(article)&notices.instrument_id.eq(c['instrument_id'])&notices.trade_date.eq(c['trade_date'])]
                if len(rows)!=1 or rows.iloc[0].notice_date>c['trade_date']:raise ValueError('Wrong dated source notice identity')
                row=rows.iloc[0];receipt=receipts.loc[article]
                pdf=originals/'pdf'/f'{article}.pdf';text=texts/f'{article}.txt'
                if receipt.status!='CAPTURED' or digest(pdf)!=receipt.pdf_sha256:raise ValueError('Missing unchanged source PDF')
                documents.append(dict(article=article,body=text.read_text(),text_sha256=digest(text),pdf_sha256=receipt.pdf_sha256,
                    notice_date=row.notice_date,title=row.title,url=receipt.pdf_url))
            issuer,support=documents
            if '实施' not in issuer['title'] or any(v in issuer['title'] for v in ['草案','预案','取消']):raise ValueError('Not a current issuer implementation notice')
            if '计算结果' not in support['title'] or '专项意见' not in support['title']:raise ValueError('Supplement does not state an actual calculation result')
            if not issuer['notice_date']<=support['notice_date']<=c['trade_date'] or support['notice_date']<target.previous_actual_date:
                raise ValueError('Supplement calculation is outside the actual quote timeline')
            bridge=bind_supplementary_pricing_source(issuer['body'],support['body'],c['instrument_id'])
            # This is a proposed resumption schedule, subsequently confirmed
            # by raw trading quotes. It is not evidence of prior order approval.
            scheduled=set()
            for groups in re.findall(r'公司股票停牌[1一]个交易日并于(20\d{2})年(\d{1,2})月(\d{1,2})日复牌',normalize(issuer['body'])):
                scheduled.add(date(*map(int,groups)).isoformat())
            if scheduled!={c['trade_date']}:raise ValueError('No unique source-announced resumption matching the actual first quote')
            prior={Decimal(v) for v in re.findall(r'股票收盘价为(\d+(?:\.\d+)?)元/股',normalize(support['body']))}
            if prior!={Decimal(str(previous.close))}:raise ValueError('Supplement source preceding close differs from raw predecessor')
            expected=evaluate_reorganization_reference(previous.close,bridge['terms'])
            stated=source_levels_at_tick(explicit_reference_levels(support['body']))
            if not stated or {Decimal(v) for v in stated}!={expected}:raise ValueError('Source published result disagrees with its typed formula')
            if expected!=Decimal(str(native.pre_close)):raise ValueError('Source-only computed price differs from native quote')
            proof=unchanged_bounded_quote_proof(quotes,c['instrument_id'],target.previous_actual_date,c['trade_date'],previous,native)
            repairs.append(dict(security_id=native.security_id,instrument_id=c['instrument_id'],trade_date=c['trade_date'],
                previous_close=previous.close,old_pre_close=native.pre_close,new_pre_close=native.pre_close,
                old_pct_chg=native.pct_chg,new_pct_chg=native.pct_chg,kind='primary_document',
                proof_mode='dated_issuer_affine_reorganization_formula_and_independent_raw_quote',notice_date=issuer['notice_date'],
                article_code=issuer['article'],pdf_url=issuer['url'],pdf_sha256=issuer['pdf_sha256'],text_sha256=issuer['text_sha256'],
                quote_sha256=proof['quote_sha256'],supplement_article=support['article'],supplement_pdf_sha256=support['pdf_sha256'],
                exact_legal_identity_and_plan_bridge_verified=True,all_pricing_terms_source_bound=True,
                reference_basis='verified_reference_return_proxy',physical_entitlement_certified=False,
                contemporaneous_download_receipt_proved=False,holder_share_ratio_must_not_be_inferred_from_reference=True))
            evidence.append(dict(instrument_id=c['instrument_id'],trade_date=c['trade_date'],identity_and_formula=bridge,
                source_expected_reference=str(expected),source_quote_result_ticks=stated,
                source_announced_resumption_confirmed_by_independent_actual_quote=True,
                original_order_approval_or_receipt_not_proved=True,actual_holder_share_ratio_not_inferred=True,**proof))
            status,reason='SOURCE_BOUND_AFFINE_REFERENCE_CERTIFIED_NATIVE_PRICES_UNCHANGED',None
        except (ValueError,KeyError,TypeError,OSError) as exc:status,reason='AFFINE_FORMULA_REQUIRES_SOURCE_REVIEW',str(exc)
        reviews.append(dict(instrument_id=c['instrument_id'],trade_date=c['trade_date'],status=status,review_reason=reason))
    pd.DataFrame(repairs).to_parquet(output/'additional_reference_repairs.parquet',index=False)
    pd.DataFrame(reviews).to_csv(output/'connection_decisions.csv',index=False);write(output/'reference_proxy_evidence.json',evidence)
    write(output/'summary.json',dict(scope='pre2025_dated_primary_reference_proxy_only_not_holder_returns',certified=len(repairs),
        statuses=pd.DataFrame(reviews).status.value_counts().to_dict(),original_prices_changed=False,physical_entitlements_certified=False,
        formal_trading_admission=False,exact_legal_identity_and_plan_bridge_verified=True,all_pricing_terms_source_bound=True,
        candidate_history_sha256=sha,new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_pairing_plan_sha256=digest(plan),inventory_sha256=digest(inventory),source_code_sha256=digest(Path(__file__)),
        source_manifests={str(p):digest(p/'manifest.json') for p in [originals,texts,quotes]}))
    (output/'source_code').mkdir()
    for path in [Path(__file__),Path(__import__('index_build.history_reorganization_formula',fromlist=['x']).__file__),
        Path(__import__('index_build.history_quote_controls',fromlist=['x']).__file__),Path(__import__('index_build.history_primary_levels',fromlist=['x']).__file__)]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Source-bound reorganization pricing formula certificates',len(repairs),'/',len(config['cases']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['candidate','inventory','originals','texts','plan','quotes','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.inventory,a.originals,a.texts,a.plan,a.quotes,a.output)
