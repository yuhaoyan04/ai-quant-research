"""Certify reference-price proxy links using schemas and dated issuer equations.

Certificates never turn total-capital changes into an investor's received shares.
Physical account entitlements remain a separate, unapproved dataset contract.
"""

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from index_build.history_action_terms import capital_table_terms,reform_share_terms,implementation_dates,explicit_additive_reference_terms
from index_build.history_quality import resolve_uniform_sohu_schema
from index_build.sources import digest
from index_paths import WORKSPACE
from collect_full_history_evidence import write,decode_json,SOURCE
from audit_full_history import validate_files

sys.path.insert(0,str(WORKSPACE/'A-Share/src'))
from quant_research.differential_actions import nominal_terms,reference_terms,rights_terms,ex_dates,compact


BSE_ALIASES={'920014':'834014','920077':'836077','920092':'837092','920185':'835185',
    '920237':'835237','920239':'836239','920368':'835368','920414':'836414','920445':'831445',
    '920505':'873305','920680':'839680','920799':'830799','920826':'836826','920924':'838924',
    '920925':'872925','920970':'871970'}


def certify(audit,quotes,external,reextracted,cninfo,output):
    if output.exists():raise ValueError('Use a fresh proof certificate directory')
    for root in [audit,quotes,external,reextracted,cninfo]:validate_files(root)
    output.mkdir(parents=True)
    u=pd.read_csv(audit/'unresolved_reference_rows.csv',float_precision='round_trip')
    # CSV audit copies have undergone earlier parser round trips. The immutable
    # original Parquet is authoritative for exact pre-repair field bits.
    original=pd.read_parquet(SOURCE/'history.parquet',columns=['security_id','trade_date','pre_close','pct_chg'])
    original.trade_date=original.trade_date.dt.strftime('%Y-%m-%d')
    original=original.set_index(['security_id','trade_date'])
    values=original.loc[pd.MultiIndex.from_frame(u[['security_id','trade_date']])]
    for name in ['pre_close','pct_chg']:
        source=values[name].to_numpy();copy=u[name].to_numpy();finite=np.isfinite(source)&np.isfinite(copy)
        if not np.array_equal(np.isnan(source),np.isnan(copy)):raise ValueError('Original audit missingness changed')
        if np.any(abs(source[finite]-copy[finite])>2*np.spacing(np.maximum(abs(source[finite]),1.))):raise ValueError('Audit field changed beyond float64 serialization')
        u[name]=source
    del original
    repairs=[];diagnostics=[];schema_proofs=[]
    bse=[]
    for code in u.loc[u.exchange.eq('bj'),'instrument_id'].unique():
        path=quotes/'quotes'/f'{code}.json';payload=decode_json(path.read_bytes());dates=[r[0] for r in payload[0]['hq']]
        frame,proof=resolve_uniform_sohu_schema(payload,min(dates),max(dates))
        frame['instrument_id']=code;frame['quote_sha256']=digest(path);bse.append(frame)
        schema_proofs.append(dict(instrument_id=code,quote_sha256=digest(path),**proof))
    bse=pd.concat(bse,ignore_index=True)
    write(output/'schema_certificates.json',schema_proofs)
    notices=[];documents={}
    for root in [cninfo,external]:
        n=pd.read_csv(root/'notices.csv');d=pd.read_csv(root/'document_receipts.csv')
        good=d.loc[d.status.eq('CAPTURED')].set_index('article_code')
        for row in n.itertuples(index=False):
            if row.article_code not in good.index:continue
            m=good.loc[row.article_code];pdf=root/'pdf'/f'{row.article_code}.pdf'
            if digest(pdf)!=m.pdf_sha256:raise ValueError('Changed original issuer PDF')
            textpath=root/'text'/f'{row.article_code}.txt'
            if root==external:textpath=reextracted/f'{row.article_code}.txt'
            documents[row.article_code]=(textpath.read_text(),digest(textpath),m.pdf_sha256,
                getattr(row,'pdf_url',None) or getattr(m,'pdf_url'))
            notices.append(row._asdict())
    notices=pd.DataFrame(notices)
    priority={'explicit_additive_reference_formula':0,'explicit_reference_formula':0,'explicit_split_reference_formula':0,
        'published_actual_rights_ratio':0,'explicit_cash_reference_formula':1,'published_reference_components':1,
        'published_distribution_share_base':1,'published_numeric_participation_formula':1,'published_diluted_per10':1,
        'published_virtual_cash':1,'published_total_capital_identity':2,'published_total_capital_pair':2,
        'explicit_floating_share_entitlement':3,'published_actual_distribution':4}
    for row in u.itertuples(index=False):
        quote=bse.loc[bse.instrument_id.eq(row.instrument_id)&bse.trade_date.eq(row.trade_date)]
        if len(quote)==1:
            q=quote.iloc[0]
            same=all(abs(float(q[k])-getattr(row,k))<1e-8 for k in ['open','high','low','close'])
            if same and q.reference_consistent and q.source_schema.endswith('_response_proved') and abs(q.pre_close-row.previous_close)<1e-8:
                repairs.append(dict(security_id=row.security_id,instrument_id=row.instrument_id,trade_date=row.trade_date,
                    previous_close=row.previous_close,old_pre_close=row.pre_close,new_pre_close=float(q.pre_close),
                    old_pct_chg=row.pct_chg,new_pct_chg=float(q.pct_chg),kind='source_schema_reference_correction',
                    proof_mode='whole_response_column_identity',quote_sha256=q.quote_sha256,
                    reference_basis='dated_quote_identity_reference',physical_entitlement_certified=False))
                continue
        candidates=[];checked=0
        for notice in notices.loc[notices.instrument_id.eq(row.instrument_id)&notices.trade_date.eq(row.trade_date)].itertuples(index=False):
            if notice.notice_date>row.trade_date:continue
            # Proposals and opinions are source leads, not implementation evidence.
            if not any(v in notice.title for v in ['实施','除权','结果','上市提示','恢复上市']):continue
            if any(v in notice.title for v in ['预案','说明书','法律意见','专项意见','核查意见']):continue
            text,text_sha,pdf_sha,url=documents[notice.article_code];s=compact(text)
            code=BSE_ALIASES.get(row.instrument_id[3:],row.instrument_id[3:]) if row.exchange=='bj' else row.instrument_id[3:]
            if not re.search(r'(?<!\d)'+code+r'(?!\d)',s[:1800]):continue
            effective=sorted(d for d in ex_dates(text)|implementation_dates(text) if row.previous_date<d<=row.trade_date)
            if not effective:continue
            checked+=1;declared=nominal_terms(text)
            terms=([declared]+reference_terms(text,declared['cash'],declared['bonus']) if declared else [])
            terms+=rights_terms(text,row.trade_date)+explicit_additive_reference_terms(text)
            # A total-capital ratio can explain a vendor's synthetic reference
            # while contradicting floating holders' rights or the issuer's own
            # published ex-price. It is diagnostic only, never an admission proof.
            if any(v in notice.title for v in ['股权分置','转增股本实施']):terms+=reform_share_terms(text)
            target=row.pre_close
            if pd.isna(target):
                if len(quote)!=1 or not quote.reference_consistent.item():continue
                q=quote.iloc[0]
                if not all(abs(float(q[k])-getattr(row,k))<1e-8 for k in ['open','high','low','close']):continue
                target=float(q.pre_close)
            for item in terms:
                cash=float(item['cash']);bonus=float(item['bonus']);rights=float(item.get('rights',0));price=float(item.get('rights_price',0))
                if not np.isfinite([cash,bonus,rights,price]).all() or min(cash,bonus,rights,price)<0 or cash+bonus+rights<=0:continue
                expected=(row.previous_close-cash+rights*price)/(1+bonus+rights)
                if abs(expected-target)>.010001+2e-6*abs(row.previous_close):continue
                candidates.append(dict(security_id=row.security_id,instrument_id=row.instrument_id,trade_date=row.trade_date,
                    previous_close=row.previous_close,old_pre_close=row.pre_close,new_pre_close=target,
                    old_pct_chg=row.pct_chg,new_pct_chg=float(quote.pct_chg.item()) if pd.isna(row.pre_close) else row.pct_chg,
                    kind='primary_document',proof_mode=item['method'],reference_cash=cash,reference_bonus=bonus,
                    reference_rights=rights,reference_subscription_price=price,expected_reference=expected,
                    effective_dates=','.join(effective),notice_date=notice.notice_date,article_code=notice.article_code,
                    pdf_url=url,pdf_sha256=pdf_sha,text_sha256=text_sha,terms_found=item['snippet'],
                    reference_basis='verified_reference_return_proxy',physical_entitlement_certified=False,
                    holder_share_ratio_must_not_be_inferred_from_reference=True,
                    original_holder_terms_json=json.dumps(reform_share_terms(text),ensure_ascii=False)))
        if candidates:
            candidates.sort(key=lambda d:(priority.get(d['proof_mode'],9),not d['article_code'].startswith('CNI'),d['notice_date'],d['article_code']))
            repairs.append(candidates[0])
        else:diagnostics.append(dict(instrument_id=row.instrument_id,trade_date=row.trade_date,eligible_implementation_documents_checked=checked,status='UNRESOLVED'))
    repair=pd.DataFrame(repairs)
    if repair.duplicated(['security_id','trade_date']).any():raise ValueError('Duplicate proof certificates')
    repair.to_parquet(output/'additional_reference_repairs.parquet',index=False);repair.to_csv(output/'additional_reference_repairs.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(output/'remaining.csv',index=False)
    write(output/'summary.json',dict(planned=len(u),certified=len(repair),remaining=len(diagnostics),
        certified_by_kind=repair.kind.value_counts().to_dict(),new_fits=0,new_backtests=0,
        physical_entitlements_certified=False,bse_alias_source='https://www.bse.cn/code_mapping/200025792.html'))
    write(output/'manifest.json',dict(source_code_sha256=digest(Path(__file__)),
        term_parser_sha256=digest(Path(__import__('index_build.history_action_terms',fromlist=['x']).__file__)),
        source_manifests={str(p):digest(p/'manifest.json') for p in [audit,quotes,external,reextracted,cninfo]},
        files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Certified additional reference links',len(repair),'remaining',len(diagnostics),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['audit','quotes','external','reextracted','cninfo','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();certify(a.audit,a.quotes,a.external,a.reextracted,a.cninfo,a.output)
