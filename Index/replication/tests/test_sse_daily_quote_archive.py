import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
from certify_sse_daily_quote_archive import read_daily, url_for


CODE = '600900'
DAY = '2016-07-19'
OHLC = dict(open=12.94, high=13, low=12.75, close=12.89)
ROW = dict(id=CODE,openTxDate=DAY,closeTxDate=DAY,openPrice=12.94,maxHighPrice=13,
           minLowPrice=12.75,closePrice=12.89,last_close_price=12.77,changeData=.12,
           change=.94,totalChange=1.96)
RESPONSE = dict(FUNDID=CODE,searchDate=DAY,inMonth='201607',inYear='2016',actionErrors=[],
                fieldErrors={},result=[ROW,{},{}])


def test_explicit_fields_differ_from_open_and_amplitude():
    assert read_daily(RESPONSE,CODE,DAY,OHLC)['last_close_price']==12.77
    assert url_for(CODE,DAY).endswith('FUNDID=600900&inMonth=201607&inYear=2016&searchDate=2016-07-19')


@pytest.mark.parametrize('field,value',[('id','603278'),('openTxDate','2016-07-18'),
    ('closeTxDate','2016-07-18'),('last_close_price',12.94),('change',1.96),
    ('changeData',-.12),('closePrice',12.94),('maxHighPrice',13.02)])
def test_mismatched_daily_row_rejected(field,value):
    source = copy.deepcopy(RESPONSE)
    source['result'][0][field] = value
    with pytest.raises(ValueError):
        read_daily(source,CODE,DAY,OHLC)


def test_month_row_cannot_rescue_bad_day_row():
    source = copy.deepcopy(RESPONSE)
    source['result'] = [dict(ROW,closeTxDate='2016-07-29'),ROW,ROW]
    with pytest.raises(ValueError):
        read_daily(source,CODE,DAY,OHLC)


@pytest.mark.parametrize('field,value',[('FUNDID','603278'),('searchDate','2016-07-18'),('inMonth','201608'),
                                        ('inYear','2015'),('actionErrors',['failed']),('result',[])])
def test_wrong_query_or_empty_day(field,value):
    with pytest.raises(ValueError):
        read_daily(dict(RESPONSE,**{field:value}),CODE,DAY,OHLC)


def test_negative_half_cent_percent_is_rounded_away_from_zero():
    day,code='2006-07-28','600095'
    row=dict(ROW,id=code,openTxDate=day,closeTxDate=day,closePrice=3.19,last_close_price=3.52,changeData=-.33,change=-9.38)
    response=dict(RESPONSE,FUNDID=code,inMonth='200607',inYear='2006',searchDate=day,result=[row])
    assert read_daily(response,code,day,dict(OHLC,close=3.19))['change']==-9.38
