"""Validate a retrospective Shanghai exchange daily reference certificate."""
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import re
from urllib.parse import urlencode

import pandas as pd

MODE = 'retrospective_sse_daily_archive_reference_and_independent_raw_quote'
PUBLIC_FIELDS = ['official_security_id','official_trade_date','official_pre_close','official_close','official_change',
                 'official_pct_chg','official_schema_script_sha256','official_predecessor_archive_sha256','official_source_page_url',
                 'issuer_reference_conflict_retained','issuer_conflicting_pre_close']


def validate(row, native=False):
    code = row['instrument_id'][3:]
    day = row['trade_date']
    query = urlencode(dict(FUNDID=code,inMonth=day[:7].replace('-',''),inYear=day[:4],searchDate=day))
    if (not re.fullmatch(r'sh\.\d{6}',row['instrument_id']) or str(row['official_security_id'])!=code
            or not date.fromisoformat(row['previous_actual_date']) < date.fromisoformat(day) < date(2025,1,1)
            or row['official_trade_date']!=day or not pd.isna(row['notice_date'])
            or row['official_archive_url']!='https://query.sse.com.cn/security/fund/queryNewAllQuatAbel.do?'+query
            or row['official_source_page_url']!='https://www.sse.com.cn/assortment/stock/list/info/turnover/index.shtml?COMPANY_CODE='+code
            or row['validation_availability']!='retrospective_source_verifies_existing_quote_not_order_time_information'):
        raise ValueError('Invalid daily Shanghai archive identity, dates or source')
    for key in ['official_archive_sha256','official_source_page_sha256','official_predecessor_archive_sha256','official_schema_script_sha256','quote_sha256']:
        if not re.fullmatch('[0-9a-f]{64}',str(row[key])):
            raise ValueError('Missing Shanghai archive source binding')
    for key in ['target_raw_quote_unchanged','original_quoted_value_unchanged','holder_share_ratio_must_not_be_inferred_from_reference']:
        if row[key] is not True:
            raise ValueError('Unverified Shanghai quote or invalid allocation inference')
    for key in ['physical_entitlement_certified','formal_trading_admission','contemporaneous_download_receipt_proved']:
        if row[key] is not False:
            raise ValueError('Shanghai quote certificate exceeds its scope')
    conflicting = (code,day)==('600095','2006-07-28')
    if (row['issuer_reference_conflict_retained'] is not conflicting or
        (row['issuer_conflicting_pre_close']!=2.93 if conflicting else not pd.isna(row['issuer_conflicting_pre_close']))):
        raise ValueError('Issuer reference conflict was dropped or assigned to another case')
    ref,close,delta,pct = [Decimal(str(row[k])) for k in ['official_pre_close','official_close','official_change','official_pct_chg']]
    if (not all(v.is_finite() for v in [ref,close,delta,pct]) or min(ref,close)<=0 or close-ref!=delta
            or (100*delta/ref).quantize(Decimal('.01'),ROUND_HALF_UP)!=pct):
        raise ValueError('Daily official Shanghai quote fields fail arithmetic')
    if native and (row['old_pre_close']!=row['new_pre_close'] or Decimal(str(row['old_pre_close']))!=ref
            or row['old_pct_chg']!=row['new_pct_chg'] or abs(Decimal(str(row['old_pct_chg']))-pct)>Decimal('.0051')):
        raise ValueError('Official Shanghai quote differs from native reference')
