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
