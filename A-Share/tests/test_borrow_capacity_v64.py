"""Ceilings are prior-session share counts, never future realized fills."""
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import borrow_capacity_v64 as b


def test_waterfill_respects_capacity_without_hoarding_available_budget():
    w=b.waterfill([.8,.1,.1],[.2,.3,.9])
    assert w.sum()==pytest.approx(1) and np.all(w<=[.2,.3,.9])
    np.testing.assert_allclose(b.waterfill([.8,.2],[.1,.2]),[.1,.2])


def test_prior_stats_lag_and_stock_units_are_causal(monkeypatch):
    days=[date(2019,12,31),date(2020,1,2),date(2020,1,3)]
    monkeypatch.setattr(b,'CAL',days);monkeypatch.setitem(b.CTX,'ordinals',{d:i for i,d in enumerate(days)})
    monkeypatch.setattr(b,'MARKET',{days[0]:{'sh.600000':1001},days[1]:{'sh.600000':2000},days[2]:{'sh.600000':10**9}})
    monkeypatch.setattr(b,'BONUS',{'S':[(days[2],Decimal('.3'))]})
    monkeypatch.setattr(b,'SPEC',{'borrow_lag':2,'borrow_fraction':.05,'capacity_enabled':True})
    monkeypatch.setattr(b,'CACHE',{})
    assert b.cap('S','sh.600000',days[2])==(65,days[0],1001,'1.3')


def test_replacing_net_targets_preserves_opposite_sleeve_inventory():
    t=[{'A':100},{'A':-200},{'A':-400}]
    b.replace_net_target(t,'A',-200)
    assert t[0]['A']==100 and sum(x.get('A',0) for x in t)==-200
    b.replace_net_target(t,'A',-100)
    assert t[0]['A']==100 and sum(x.get('A',0) for x in t)==-100


def test_global_clamp_and_exante_balance_conserve_each_sleeve_sum(monkeypatch):
    monkeypatch.setattr(b,'cap',lambda *a:(100,None,1000,'1'))
    day=date(2024,1,2);rows={'A':SimpleNamespace(instrument_id='a'),'B':SimpleNamespace(instrument_id='b')}
    targets=[{'A':200,'B':-200},{'A':100,'B':-100}]
    desired=b.cap_and_balance_targets(targets,rows,{'A':10,'B':10},day)
    assert desired=={'A':100,'B':-100}
    assert all(desired[s]==sum(t.get(s,0) for t in targets) for s in desired)


def test_selection_extends_using_only_known_capacity(monkeypatch):
    monkeypatch.setattr(b,'remaining_cap',lambda *a:25)
    rows={s:SimpleNamespace(decision_quote=1) for s in 'ABCD'}
    result=b.expand_selection(['A'],list('ABCD'),set(),rows,date(2024,1,2),100,2)
    assert result==list('ABCD')


def test_independent_auditor_normalizes_parquet_timestamps_to_session_dates(monkeypatch):
    import audit_strategy_account_v64 as a
    import pandas as pd
    f=pd.DataFrame({'trade_date':pd.to_datetime(['2019-12-31','2020-01-02']),
                    'instrument_id':['sh.600000','sh.600000'],'borrow_shares':[1000,2000]})
    monkeypatch.setattr(a,'SOURCE',None);monkeypatch.setattr(a.pd,'read_parquet',lambda *x,**y:f)
    values,days=a.load_market()
    assert days==[date(2019,12,31),date(2020,1,2)]
    assert values[date(2020,1,2),'sh.600000']==2000
