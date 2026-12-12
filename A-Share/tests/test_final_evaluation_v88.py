"""The reserved-period route cannot alter fitting, timing, or matching recipes."""
import ast,inspect,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
import pytest
from quant_research.holdout_authorization import evaluation_scope
from quant_research.model_audit_v76 import training_rows
from quant_research.ingest import ROOT


def test_evaluation_protocol_locks_primary_and_model_selection():
    import yaml
    c=yaml.safe_load((ROOT/'config/final_evaluation_v88.yaml').read_text())
    evaluation_scope(ROOT/'config/final_evaluation_v88.yaml','2025-01-02','2026-11-25')
    assert c['primary_label']=='close5d' and c['secondary_label']=='open5d'
    assert c['authorization']['model_selection_enabled'] is False
    assert c['authorization']['holdout_label_fitting_enabled'] is False
    assert c['model_parameters']['depth']==6 and c['model_parameters']['iterations']==240
    assert c['economic_acceptance']['secondary_cannot_rescue_failed_primary']


def test_maturity_mask_excludes_cross_boundary_targets_and_reserved_rows():
    dates=np.array(['2024-12-10','2024-12-24','2025-01-02'],dtype='datetime64[ns]')
    known=np.array(['2024-12-19','2025-01-03','2025-01-13'],dtype='datetime64[ns]')
    np.testing.assert_array_equal(training_rows(dates,known,np.ones(3),'2010-01-01','2025-01-01'),[0])


def test_matching_and_inventory_simulation_is_original_apart_from_declared_adaptations():
    import replay_strategy_engine_v69 as original
    import replay_final_evaluation_engine_v88 as adapted
    old=inspect.getsource(original.simulate);new=inspect.getsource(adapted.simulate)
    import yaml
    guard=yaml.safe_load((ROOT/'config/final_execution_adaptation_v88.yaml').read_text())['original_held_action_guard']
    new=new.replace('load_settings(path=ROOT / "config/final_evaluation_fees_v88.yaml", slippage="vwap_with_impact")','load_settings(slippage="vwap_with_impact")')
    new=new.replace('                covered = physical_action_proved(day, sid, r)\n',guard)
    new=new.replace('holdout_accessed=True','holdout_accessed=False')
    assert ast.dump(ast.parse(new))==ast.dump(ast.parse(old))


def test_runtime_account_class_matches_current_research_contract():
    from contract_short_account_v63 import ContractShortAccount
    import replay_final_evaluation_engine_v88 as engine
    assert engine.PhysicalAccount is ContractShortAccount


def test_reference_break_does_not_invent_actual_holder_allocation(monkeypatch):
    import replay_final_evaluation_engine_v88 as e
    d=pd.Timestamp('2025-06-05').date();sid='sample'
    monkeypatch.setitem(e.CTX,'physical_zero',set());monkeypatch.setitem(e.CTX,'physical_proved_dates',set())
    row=SimpleNamespace(qfq_status='unconfirmed_action_break')
    assert not e.physical_action_proved(d,sid,row)
    monkeypatch.setitem(e.CTX,'physical_proved_dates',{(d,sid)})
    assert e.physical_action_proved(d,sid,row)


def test_extended_fee_scope_preserves_every_rate_assumption():
    import yaml
    a=yaml.safe_load((ROOT/'config/intraday_backtest.yaml').read_text())
    b=yaml.safe_load((ROOT/'config/final_evaluation_fees_v88.yaml').read_text())
    a.pop('research_end_exclusive');b.pop('research_end_exclusive');assert a==b
    from datetime import date
    from decimal import Decimal
    from quant_research.intraday_backtest import load_settings
    fees=load_settings(ROOT/'config/final_evaluation_fees_v88.yaml').fees
    q=fees.quote(date(2026,11,25),'sh.600519','sell',Decimal('100000'))
    assert q.stamp==Decimal('50.00') and q.transfer==Decimal('1.00')


def test_date_equal_weighting_does_not_weight_large_cross_sections_more():
    from quant_research.model_audit_v76 import equal_date_weights
    d=np.array(['2024-01-02']*2+['2024-01-03']*5,dtype='datetime64[ns]');w=equal_date_weights(d)
    assert abs(w[:2].sum()-w[2:].sum())<1e-12


def test_authorized_reconciliation_preserves_every_arithmetic_invariant():
    import quant_research.account_audit_v77 as old
    import quant_research.account_audit_v88 as new
    original=inspect.getsource(old.reconcile);adapted=inspect.getsource(new.reconcile)
    patch="    from quant_research.holdout_authorization import evaluation_scope\n    from quant_research.ingest import ROOT\n    evaluation_scope(ROOT/'config/final_evaluation_v88.yaml',str(nav.trade_date.min()),str(nav.trade_date.max()))"
    adapted=adapted.replace(patch,"    require(str(nav.trade_date.max())<'2025-01-01','Reserved outcomes forbidden')")
    assert ast.dump(ast.parse(original))==ast.dump(ast.parse(adapted))


def test_authorized_reconciliation_cannot_broaden_requested_dates():
    import pytest
    from quant_research.account_audit_v88 import reconcile
    for day in ['2024-12-31','2026-11-26']:
        nav=pd.DataFrame({'trade_date':pd.to_datetime([day])})
        with pytest.raises(PermissionError):reconcile(nav,None,None,None,None,None)


def test_original_research_reconciliation_is_still_closed():
    import pytest
    from quant_research.account_audit_v77 import reconcile
    nav=pd.DataFrame({'trade_date':pd.to_datetime(['2025-01-02'])})
    with pytest.raises(ValueError,match='Reserved outcomes forbidden'):reconcile(nav,None,None,None,None,None)


@pytest.mark.parametrize('phase',['fit','execution'])
def test_final_project_entry_cannot_restart_training_or_backtests(monkeypatch,tmp_path,phase):
    import sys,yaml
    import run_current_research as entry
    (tmp_path/'config').mkdir();(tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/verify_final_evaluation_v88.py')))
    monkeypatch.setattr(entry,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase',phase])
    monkeypatch.setattr(entry.subprocess,'run',lambda *a,**k:pytest.fail('Final project dispatched an evaluation'))
    with pytest.raises(SystemExit):entry.main()


def test_final_project_default_routes_to_read_only_verification(monkeypatch,tmp_path):
    import sys,yaml
    import run_current_research as entry
    (tmp_path/'config').mkdir();(tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/verify_final_evaluation_v88.py')))
    calls=[];monkeypatch.setattr(entry,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase','all'])
    monkeypatch.setattr(entry.subprocess,'run',lambda args,**kwargs:calls.append(args));entry.main()
    assert len(calls)==1 and calls[0][1].endswith('/scripts/verify_final_evaluation_v88.py')
