from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
from audit_official_reform_share_ratios import registration_match

DAY='2006-02-20'
RECORD='2006-02-17'
CODE='sz.000667'
RAW='a'*64
TXT='b'*64


def setup(previous=RECORD):
    table=pd.DataFrame({'registration_date':['2006-02-16',RECORD,'2006-02-18'],'bonus_per_share':[0.387,0.387,0.387]})
    event=dict(instrument_id=CODE,trade_date=DAY,holder_record_date=RECORD,holder_new_shares_list_date=DAY,
        status='UNAMBIGUOUS_FLOATING_SHARE_RATIO',unambiguous_actual_bonus='0.387',holder_source_article_codes='CNI1;CNI2',
        holder_source_original_sha256='c'*64+';'+RAW,holder_source_text_sha256='d'*64+';'+TXT)
    issuer=pd.DataFrame([dict(instrument_id=CODE,trade_date=DAY,previous_date=previous,actual_floating_bonus=0.387,
        article_code='CNI2',pdf_sha256=RAW,text_sha256=TXT,effective_dates=RECORD+','+DAY)])
    return table,issuer,event


def test_registration_equal_to_previous_trade_nonmatching_days_with_same_ratio_excluded():
    table,issuer,event=setup();rows,method=registration_match(table,issuer,event,DAY)
    assert rows.registration_date.tolist()==[RECORD] and method=='exact_issuer_registration_bound_to_plan'


def test_typed_registration_with_missing_previous_date():
    table,issuer,event=setup(None);issuer.loc[0,'effective_dates']='{"record_date":"2006-02-17","share_listing_date":"2006-02-20"}'
    rows,method=registration_match(table,issuer,event,DAY)
    assert rows.registration_date.tolist()==[RECORD] and method=='exact_issuer_registration_bound_to_plan'


@pytest.mark.parametrize('field,value',[('article_code','CNI1'),('text_sha256','d'*64),('pdf_sha256','e'*64),
    ('actual_floating_bonus',0.5218),('effective_dates','2006-02-16,2006-02-20'),
    ('effective_dates','{"cash_payment_date":"2006-02-17","share_listing_date":"2006-02-20"}'),
    ('effective_dates','{"record_date":"2006-02-17","share_listing_date":"2006-03-20"}')])
def test_spliced_sources_parameters_and_wrong_date_roles_fail_without_window(field,value):
    table,issuer,event=setup(None);issuer.loc[0,field]=value
    assert registration_match(table,issuer,event,DAY)[0].empty


@pytest.mark.parametrize('field,value',[('instrument_id','sz.000680'),('trade_date','2006-02-21'),
    ('holder_record_date','2006-02-22'),('holder_new_shares_list_date','2006-02-21'),
    ('status','EXPLICIT_NO_ORIGINAL_HOLDER_STOCK_ALLOCATION'),('unambiguous_actual_bonus','0')])
def test_wrong_identity_or_different_stock_plan_cannot_open_boundary(field,value):
    table,issuer,event=setup();event[field]=value
    assert registration_match(table,issuer,event,DAY)[0].empty


def test_no_registration_proof_preserves_exclusive_previous_trade_boundary():
    table,issuer,_=setup()
    rows,method=registration_match(table,issuer,{},DAY)
    assert rows.registration_date.tolist()==['2006-02-18'] and method=='strict_observation_window'


def test_never_selects_on_agreement_with_csdc_ratio():
    table,issuer,event=setup();table.loc[1,'bonus_per_share']=9.1
    selected,_=registration_match(table,issuer,event,DAY)
    assert selected.bonus_per_share.tolist()==[9.1]
