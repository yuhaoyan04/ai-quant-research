"""Verify dated raw quote controls without altering any market field."""
import json
import pandas as pd
import numpy as np
import re
from .history_quality import resolve_uniform_sohu_schema
from .sources import digest


def unchanged_sina_ohlc_proof(root,code,previous_date,target_date,previous,native):
    """Independent named OHLC only; the CALLER must bind a primary reference.

    KLC has no per-day ex-reference/percentage column. Never manufacture one.
    This source can complement an explicit issuer or exchange price, but cannot
    by itself certify an unexplained corporate action.
    """
    records=json.loads((root/'quote_receipts.json').read_text())
    selected=[r for r in records if r['instrument_id']==code]
    if len(selected)!=1:raise ValueError('No unique independent Sina source identity')
    r=selected[0];quote=root/'quotes'/(code+'.csv');raw=root/'original'/(code+'.js')
    symbol=code.replace('.','')
    url=f'https://finance.sina.com.cn/realstock/company/{symbol}/hisdata_klc2/klc_kl.js'
    if r['status']!='CAPTURED_RAW_CONTROLS_NOT_YET_ADMITTED' or r['http_status']!=200 or r['url']!=url or r['final_url']!=url:
        raise ValueError('Missing direct named raw Sina source')
    if digest(raw)!=r['original_sha256'] or digest(quote)!=r['quote_sha256']:
        raise ValueError('Independent named quotes changed')
    if not re.match(rb'\s*var KLC_(?:K2|KL)_'+symbol.encode()+rb'="',raw.read_bytes()):
        raise ValueError('Compressed source belongs to another security')
    decoder=root/'source_code/sina_decoder.js';projector=root/'source_code/historical_projector.js'
    if not decoder.is_file() or not projector.is_file():raise ValueError('Missing pinned named-field decoder/projection')
    f=pd.read_csv(quote)
    if (not '2006-01-01'<=r['request_start']<=previous_date<target_date<=r['request_end']<'2025-01-01'
        or not f.trade_date.between(r['request_start'],r['request_end']).all() or f.trade_date.duplicated().any()):
        raise ValueError('Historical named-quote boundary or date identity violated')
    for day,actual in [(previous_date,previous),(target_date,native)]:
        rows=f.loc[f.trade_date.eq(day)]
        if len(rows)!=1:raise ValueError('Missing actual predecessor or target OHLC')
        for name in ['open','high','low','close']:
            if not np.isfinite(rows[name].item()) or abs(float(rows[name].item())-float(actual[name]))>1e-8:
                raise ValueError('Independent named OHLC differs')
    if abs(100*(native.close/native.pre_close-1)-native.pct_chg)>.05:
        raise ValueError('Native percentage fails arithmetic with the caller-bound primary reference')
    return dict(quote_sha256=r['quote_sha256'],quote_provider='sina_named_OHLC_only',
        quote_schema=dict(method='pinned_decoder_named_OHLC_fields_actual_predecessor_and_target',
            anchor_dates=[previous_date,target_date],anchors=2,decoder_sha256=digest(decoder),projector_sha256=digest(projector),
            original_compressed_sha256=r['original_sha256'],independent_ex_reference_available=False,
            independent_reported_percentage_available=False,primary_reference_must_be_verified_separately=True))


def bounded_eastmoney_quotes(payload,code,start,end):
    if not '2006-01-01'<=start<=end<'2025-01-01':raise ValueError('Historical quote date boundary violated')
    data=payload.get('data') or {}
    if payload.get('rc')!=0 or data.get('code')!=code[3:]:raise ValueError('Missing independent quote identity')
    values=[v.split(',') for v in data.get('klines',[])]
    columns=['trade_date','open','close','high','low','lots','amount','amplitude','pct_chg','change','turnover']
    if not values or any(len(v)!=len(columns) for v in values):raise ValueError('Missing or incomplete documented quote schema')
    f=pd.DataFrame(values,columns=columns)
    if not f.trade_date.between(start,end).all() or f.trade_date.duplicated().any():raise ValueError('Out-of-bound or duplicate quote dates')
    for name in columns[1:]:f[name]=pd.to_numeric(f[name],errors='coerce')
    if not np.isfinite(f[['open','high','low','close','pct_chg','change']]).all().all():raise ValueError('Nonfinite independent raw prices')
    if not (f.low.gt(0)&f.low.le(f.open)&f.low.le(f.close)&f.high.ge(f.open)&f.high.ge(f.close)).all():raise ValueError('Invalid independent OHLC')
    f['pre_close']=f.close-f.change
    f['reference_consistent']=f.pre_close.gt(0)&((100*(f.close/f.pre_close-1)-f.pct_chg).abs()<=.05)
    if not f.reference_consistent.all():raise ValueError('Documented quote columns fail price/percentage identity')
    return f,dict(method='explicit_requested_f51_to_f61_schema_and_all_rows_price_identity',anchors=len(f),anchor_dates=f.trade_date.tolist())


def unchanged_bounded_quote_proof(root,code,previous_date,target_date,previous,native,provider='sohu'):
    if provider=='sina':return unchanged_sina_ohlc_proof(root,code,previous_date,target_date,previous,native)
    raw=root/'quotes'/f'{code}.json'
    receipt=json.loads(raw.with_suffix('.receipt.json').read_text())
    sha=digest(raw)
    identity=(receipt['params'].get('code')=='cn_'+code[3:]) if provider=='sohu' else (
        provider=='eastmoney' and receipt['params'].get('secid')==('1.' if code.startswith('sh.') else '0.')+code[3:] and
        str(receipt['params'].get('fqt'))=='0' and receipt['params'].get('fields2')=='f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61')
    if receipt['sha256']!=sha or not identity:
        raise ValueError('Changed raw quote bytes or security identity')
    payload=None
    for encoding in ['utf-8-sig','gb18030']:
        try:payload=json.loads(raw.read_bytes().decode(encoding));break
        except (UnicodeDecodeError,json.JSONDecodeError):pass
    if provider=='sohu' and (not isinstance(payload,list) or len(payload)!=1 or payload[0].get('status')!=0):
        raise ValueError('Missing successful bounded historical quote response')
    days=[row[0] for row in payload[0]['hq']] if provider=='sohu' else [row[:10] for row in (payload.get('data') or {}).get('klines',[])]
    start,end=[str(receipt['params'][key]) for key in (['start','end'] if provider=='sohu' else ['beg','end'])]
    start=f'{start[:4]}-{start[4:6]}-{start[6:]}'
    end=f'{end[:4]}-{end[4:6]}-{end[6:]}'
    if not days or not '2006-01-01'<=start<=min(days)<=max(days)<=end<'2025-01-01':
        raise ValueError('Historical quote date boundary violated')
    frame,schema=resolve_uniform_sohu_schema(payload,start,end) if provider=='sohu' else bounded_eastmoney_quotes(payload,code,start,end)
    if schema['anchors']<2:
        raise ValueError('Insufficient independent quote schema controls')
    for day,actual in [(previous_date,previous),(target_date,native)]:
        q=frame.loc[frame.trade_date.eq(day)]
        if len(q)!=1 or not q.reference_consistent.item():
            raise ValueError('Missing independently consistent predecessor or target quote')
        if any(abs(float(q[k].item())-float(actual[k]))>1e-8 for k in ['open','high','low','close']):
            raise ValueError('Independent raw OHLC differs')
    q=frame.loc[frame.trade_date.eq(target_date)].iloc[0]
    if abs(q.pre_close-native.pre_close)>1e-8 or abs(q.pct_chg-native.pct_chg)>.05:
        raise ValueError('Independent reference or percentage differs')
    return dict(quote_sha256=sha,quote_schema=schema,quote_provider=provider)
