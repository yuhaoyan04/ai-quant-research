import sys
import numpy as np,pandas as pd,pytest,yaml
from quant_research.evaluation_audit_v78 import reconcile
from quant_research.holdout_authorization import evaluation_scope


def test_final_evaluation_adapter_rejects_research_or_extended_scope():
    for first,last in [('2024-01-02','2024-12-31'),('2025-01-02','2026-12-01')]:
        n=pd.DataFrame(dict(trade_date=pd.to_datetime([first,last])))
        with pytest.raises(ValueError,match='evaluation dates'):reconcile(n,*[pd.DataFrame() for _ in range(5)])


def test_new_scope_requires_explicit_no_selection_authorization(tmp_path):
    cfg=dict(authorization=dict(state='AUTHORIZED_EVALUATION',user_instruction='fixed replay',model_selection_enabled=True,holdout_label_fitting_enabled=False),training_cutoff_exclusive='2025-01-01',evaluation_start_inclusive='2025-01-01',evaluation_end_exclusive='2027-01-01')
    p=tmp_path/'config.yaml';p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(PermissionError):evaluation_scope(p,'2025-01-02','2026-11-25')
    cfg['authorization']['model_selection_enabled']=False;p.write_text(yaml.safe_dump(cfg));assert evaluation_scope(p,'2025-01-02','2026-11-25')['cutoff']==pd.Timestamp('2025-01-01')
    with pytest.raises(PermissionError):evaluation_scope(p,'2024-12-31','2026-11-25')


@pytest.mark.parametrize('phase',['fit','stress','factorial'])
def test_final_generic_entry_rejects_training_and_search(tmp_path,monkeypatch,phase):
    import run_current_research as e
    (tmp_path/'config').mkdir();(tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/run_final_replay_v78.py')))
    monkeypatch.setattr(e,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase',phase]);monkeypatch.setattr(e.subprocess,'run',lambda *a,**k:pytest.fail('Search dispatched'))
    with pytest.raises(SystemExit):e.main()


def test_sealed_final_entry_never_retests(tmp_path,monkeypatch):
    import run_final_replay_v78 as e
    b=tmp_path/'evidence';b.mkdir();(b/'delivery_release.json').write_text('{}')
    monkeypatch.setattr(e,'ROOT',tmp_path);monkeypatch.setattr(e,'B',b);monkeypatch.setattr(e,'evaluation_scope',lambda *a,**k:None)
    calls=[];monkeypatch.setattr(e,'verify_release',lambda *a,**k:calls.append('verify') or {});monkeypatch.setattr(e.subprocess,'run',lambda *a,**k:pytest.fail('Sealed protocol reran evaluation'))
    monkeypatch.setattr(sys,'argv',['run_final_replay_v78.py','--phase','all']);e.main();assert calls==['verify']


@pytest.mark.parametrize('code,old_limits,new_limits',[('sh.600000',(9.5,10.5),(9.,11.)),('sz.000001',(9.5,10.5),(9.,11.)),('sh.688001',(8.,12.),(8.,12.)),('sz.300001',(8.,12.),(8.,12.))])
def test_risk_warning_band_changes_only_on_actual_effective_day(code,old_limits,new_limits):
    from datetime import date
    from types import SimpleNamespace
    from quant_research.dated_price_band_v78 import band
    row=SimpleNamespace(instrument_id=code,trade_date=date(2026,7,3),first_trade_date=date(2020,1,2),pre_close=10,is_st=1)
    old=band(row,None,{row.trade_date:1});assert tuple(map(float,old))==old_limits
    row.trade_date=date(2026,7,6);new=band(row,None,{row.trade_date:2});assert tuple(map(float,new))==new_limits
    row.is_st=0;assert tuple(map(float,band(row,None,{row.trade_date:2})))==((8.,12.) if code.startswith(('sh.688','sz.300')) else (9.,11.))
