from io import StringIO
from urllib.parse import urlencode

import pandas as pd
import pytest
from index_build.sse_daily_reference import validate


def certificate():
    day = '2006-07-28'
    code = '600095'
    query = urlencode(dict(FUNDID=code,inMonth='200607',inYear='2006',searchDate=day))
    row = dict(instrument_id='sh.'+code, official_security_id=code, official_trade_date=day, trade_date=day,
        previous_actual_date='2006-06-08', notice_date=None,
        official_archive_url='https://query.sse.com.cn/security/fund/queryNewAllQuatAbel.do?'+query,
        official_source_page_url='https://www.sse.com.cn/assortment/stock/list/info/turnover/index.shtml?COMPANY_CODE='+code,
        validation_availability='retrospective_source_verifies_existing_quote_not_order_time_information',
        target_raw_quote_unchanged=True,original_quoted_value_unchanged=True,holder_share_ratio_must_not_be_inferred_from_reference=True,
        physical_entitlement_certified=False,formal_trading_admission=False,contemporaneous_download_receipt_proved=False,
        issuer_reference_conflict_retained=True, issuer_conflicting_pre_close=2.93, official_pre_close=3.52, official_close=3.19,
        official_change=-.33,official_pct_chg=-9.38,old_pct_chg=-9.374998,new_pct_chg=-9.374998,old_pre_close=3.52,new_pre_close=3.52)
    for key in ['official_archive_sha256','official_source_page_sha256','official_predecessor_archive_sha256','official_schema_script_sha256','quote_sha256']:
        row[key]='a'*64
    return row


def test_direct_and_reloaded_sparse_public_csv():
    row=certificate()
    validate(row,native=True)
    frame = pd.DataFrame([row,dict(instrument_id='sz.000001')])
    reopened = pd.read_csv(StringIO(frame.to_csv(index=False)),dtype={'official_security_id':str})
    validate(reopened.to_dict('records')[0])


@pytest.mark.parametrize('field,value',[
    ('official_archive_url','https://www.sse.com.cn/'), ('official_trade_date','2006-07-27'),
    ('official_security_id','600211'),('issuer_reference_conflict_retained',False),('issuer_conflicting_pre_close',3.52),
    ('old_pct_chg',-9.371),('new_pre_close',2.93),('official_change',-.34),('official_pct_chg',-9.37),
    ('physical_entitlement_certified',True),('quote_sha256',None),('notice_date','2006-07-28')])
def test_invalid_certificates_do_not_survive_merge(field,value):
    with pytest.raises(ValueError):
        validate(dict(certificate(),**{field:value}),native=True)
