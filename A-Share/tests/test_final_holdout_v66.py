"""Final evaluation must preserve long exposure and the predeclared loan limits."""
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
import numpy as np
import pytest
import replay_final_holdout_engine_v66 as engine
from run_final_holdout_v66 import planned_specs
from quant_research.ingest import ROOT
from quant_research.intraday_backtest import load_settings
from quant_research.execution_timeline import scheduled_returns
import pandas as pd
import json


def test_long_sleeves_do_not_get_balanced_against_nonexistent_short_leg(monkeypatch):
    def forbidden(*args):raise AssertionError('a long-only account cannot be loan-balanced')
    monkeypatch.setattr(engine,'cap_and_balance_targets',forbidden)
    targets=[{'a':1000,'b':200},{'a':500},{},{},{}]
    result=engine.aggregate_targets(targets,{}, {},date(2025,1,3),short_enabled=False)
    assert result=={'a':1500,'b':200} and targets[0]['a']==1000


def test_long_short_still_applies_existing_capacity_and_balance(monkeypatch):
    seen=[]
    def cap(*args):seen.append(args);return {'long':200,'short':-100}
    monkeypatch.setattr(engine,'cap_and_balance_targets',cap)
    targets=[{'long':1000,'short':-900}]
    assert engine.aggregate_targets(targets,{}, {},date(2025,1,3),short_enabled=True)=={'long':200,'short':-100}
    assert seen[0][0] is targets


def test_only_four_frozen_recipes_with_clock_pairing():
    specs=planned_specs()
    assert {s['id'] for s in specs}=={'long_close5d','long_open5d','long_short_close5d','long_short_open5d'}
    for s in specs:
        assert s['cut']==s['start']=='2025-01-01' and s['participation']==.05
        assert s['opening_basis']=='official' and s['borrow_rate']==.08 and s['borrow_lag']==1
        assert s['weights']==('minvar_turnover' if s['direction']=='long' else 'hybrid_minvar')


def test_reserved_fee_scope_does_not_modify_historical_defaults():
    settings=load_settings(ROOT/'config/final_holdout_fees_v66.yaml')
    f=settings.fees.quote(date(2026,11,25),'sh.600519','sell',Decimal('100000'))
    assert f.stamp==Decimal('50') and f.transfer==Decimal('1')
    with pytest.raises(ValueError):settings.fees.quote(date(2026,11,26),'sh.600519','sell',Decimal('100000'))
    with pytest.raises(ValueError):load_settings().fees.quote(date(2025,1,2),'sh.600519','sell',Decimal('100000'))


def test_reference_uncertainty_does_not_erase_independently_proved_real_dividend(monkeypatch):
    d=date(2025,6,26);row=SimpleNamespace(qfq_status='unconfirmed_action_break',instrument_id='sh.example')
    ctx={'physical_zero':set(),'physical_proved_dates':{(d,'sid')},'physical_expected_dates':{}}
    monkeypatch.setattr(engine,'CTX',ctx)
    assert engine.physical_action_proved(d,'sid',row)
    assert not engine.physical_action_proved(d,'other',row)
    assert not engine.physical_action_proved(date(2025,6,27),'sid',row)
    assert row.qfq_status=='unconfirmed_action_break' # No price smoothing/label repair.


def test_authorized_merger_loader_preserves_historical_guard(tmp_path):
    from authorized_share_exchanges_v66 import load_exchanges
    from quant_research.share_exchanges import load_exchanges as historical
    row=dict(event_id='merger',source_id='a',target_id='b',record_date='2025-03-03',ex_date='2025-03-04',
        ratio='.62',credit_date='2025-03-13',listing_date='2025-03-17',terms_notice_date='2025-02-28',
        listing_notice_date='2025-03-14',evidence='synthetic primary notice')
    file=tmp_path/'events.json';file.write_text(json.dumps(dict(holdout_accessed=True,events=[row])))
    assert load_exchanges(file)[0].ratio==Decimal('.62')
    with pytest.raises(ValueError):historical(file)
    row['record_date']='2024-03-03';row['ex_date']='2024-03-04'
    file.write_text(json.dumps(dict(holdout_accessed=True,events=[row])))
    with pytest.raises(ValueError):load_exchanges(file)


def test_calendar_inventory_compares_stable_security_identity_after_ticker_change():
    from audit_holdout_calendar_inventory_v66 import actual_key
    intervals={'sz.new':[('sz.original','2006-01-04','2026-11-25')]}
    assert actual_key(intervals,'sz.new','2025-06-17')==('sz.original','2025-06-17')
