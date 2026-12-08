import json
import pandas as pd
import pytest

from index_build.history_quote_controls import unchanged_bounded_quote_proof
from index_build.history_quote_controls import bounded_eastmoney_quotes
from index_build.sources import digest


def packet(tmp_path,mutation=None):
    (tmp_path/'quotes').mkdir()
    raw=tmp_path/'quotes/sh.600000.json'
    rows=[['2006-01-04','10','10.2','.2','2%','10','10.3','100','10','1'],
          ['2006-01-05','10.2','10.3','.1','.98%','10.1','10.4','100','10','1'],
          ['2006-01-06','10','9.9','-.1','-1%','9.8','10.1','100','10','1']]
    raw.write_text(json.dumps([dict(status=0,hq=rows)]))
    receipt=dict(sha256=digest(raw),params=dict(code='cn_600000',start='20060104',end='20060106'))
    if mutation:mutation(receipt,raw)
    raw.with_suffix('.receipt.json').write_text(json.dumps(receipt))
    previous=pd.Series(dict(open=10.2,close=10.3,high=10.4,low=10.1))
    native=pd.Series(dict(open=10.,close=9.9,high=10.1,low=9.8,pre_close=10.,pct_chg=-1.))
    return previous,native


def test_independent_whole_response_controls_confirm_unchanged_reference(tmp_path):
    previous,native=packet(tmp_path)
    result=unchanged_bounded_quote_proof(tmp_path,'sh.600000','2006-01-05','2006-01-06',previous,native)
    assert result['quote_schema']['anchors']==3


@pytest.mark.parametrize('field,value',[('open',9.),('pre_close',10.3),('pct_chg',0.)])
def test_native_price_and_reference_disagreements_are_not_fitted(tmp_path,field,value):
    previous,native=packet(tmp_path);native[field]=value
    with pytest.raises(ValueError):
        unchanged_bounded_quote_proof(tmp_path,'sh.600000','2006-01-05','2006-01-06',previous,native)


@pytest.mark.parametrize('mutation',[
    lambda receipt,raw:receipt['params'].update(code='cn_600001'),
    lambda receipt,raw:receipt['params'].update(end='20250101'),
    lambda receipt,raw:raw.write_text('{}'),
])
def test_identity_date_bounds_and_immutable_bytes_are_required(tmp_path,mutation):
    previous,native=packet(tmp_path,mutation)
    with pytest.raises(ValueError):
        unchanged_bounded_quote_proof(tmp_path,'sh.600000','2006-01-05','2006-01-06',previous,native)


@pytest.mark.parametrize('mutation',[
    lambda p:p['data'].update(code='600001'),
    lambda p:p['data']['klines'].append(p['data']['klines'][0]),
    lambda p:p['data']['klines'].append('2025-01-02,10,10.2,10.3,10,100,10,3,2,.2,1'),
    lambda p:p['data']['klines'].__setitem__(0,'2006-01-04,10,10.2,10.3,10,100,10,3,90,.2,1'),
])
def test_documented_alternative_quote_schema_rejects_identity_dates_duplicates_and_wrong_reference(mutation):
    p=dict(rc=0,data=dict(code='600000',klines=['2006-01-04,10,10.2,10.3,10,100,10,3,2,.2,1']))
    mutation(p)
    with pytest.raises(ValueError):bounded_eastmoney_quotes(p,'sh.600000','2006-01-01','2006-01-31')


def sina_packet(tmp_path):
    for name in ['quotes','original','source_code']:(tmp_path/name).mkdir()
    raw=tmp_path/'original/sh.600000.js';raw.write_text('var KLC_K2_sh600000="synthetic";')
    quote=tmp_path/'quotes/sh.600000.csv'
    pd.DataFrame([dict(trade_date='2006-01-05',open=10.2,high=10.4,low=10.1,close=10.3),
                  dict(trade_date='2006-01-06',open=10.,high=10.1,low=9.8,close=9.9)]).to_csv(quote,index=False)
    for name in ['sina_decoder.js','historical_projector.js']:(tmp_path/'source_code'/name).write_text('// synthetic fixture')
    url='https://finance.sina.com.cn/realstock/company/sh600000/hisdata_klc2/klc_kl.js'
    receipt=dict(instrument_id='sh.600000',status='CAPTURED_RAW_CONTROLS_NOT_YET_ADMITTED',http_status=200,url=url,final_url=url,
        original_sha256=digest(raw),quote_sha256=digest(quote),request_start='2006-01-05',request_end='2006-01-06')
    (tmp_path/'quote_receipts.json').write_text(json.dumps([receipt]))
    previous=pd.Series(dict(open=10.2,high=10.4,low=10.1,close=10.3))
    native=pd.Series(dict(open=10.,high=10.1,low=9.8,close=9.9,pre_close=10.,pct_chg=-1.))
    return previous,native


def test_named_ohlc_does_not_claim_an_independent_ex_reference_or_reported_percentage(tmp_path):
    previous,native=sina_packet(tmp_path)
    proof=unchanged_bounded_quote_proof(tmp_path,'sh.600000','2006-01-05','2006-01-06',previous,native,'sina')
    assert proof['quote_schema']['primary_reference_must_be_verified_separately']
    assert not proof['quote_schema']['independent_ex_reference_available']
    assert not proof['quote_schema']['independent_reported_percentage_available']


@pytest.mark.parametrize('change', ['close','identity','sha','date','duplicate','decoder','pct'])
def test_named_ohlc_identity_raw_bytes_bounds_and_primary_reference_arithmetic_fail_closed(tmp_path,change):
    previous,native=sina_packet(tmp_path)
    if change=='close':native['close']=9.8
    if change=='pct':native['pct_chg']=99.
    if change=='sha':(tmp_path/'original/sh.600000.js').write_text('changed')
    if change=='decoder':(tmp_path/'source_code/sina_decoder.js').unlink()
    if change in ['identity','date','duplicate']:
        file=tmp_path/'quote_receipts.json';r=json.loads(file.read_text())
        if change=='identity':r[0]['final_url']='https://example.com/mirror'
        if change=='date':r[0]['request_end']='2025-01-01'
        if change=='duplicate':r.append(dict(r[0]))
        file.write_text(json.dumps(r))
    with pytest.raises(ValueError):unchanged_bounded_quote_proof(tmp_path,'sh.600000','2006-01-05','2006-01-06',previous,native,'sina')
