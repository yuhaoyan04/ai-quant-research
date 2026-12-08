from pathlib import Path
import sys
import pytest,yaml


def test_generic_entry_respects_active_data_audit_instead_of_legacy_data_protocol(tmp_path,monkeypatch):
    import run_current_research as entry
    (tmp_path/'config').mkdir()
    (tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(
        active_research_entry='scripts/run_data_integrity_v75.py',active_research_protocol='config/end_to_end_v60.yaml')))
    monkeypatch.setattr(entry,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase','audit'])
    calls=[];monkeypatch.setattr(entry.subprocess,'run',lambda args,**kwargs:calls.append(args))
    entry.main();assert len(calls)==1 and calls[0][1].endswith('run_data_integrity_v75.py')


@pytest.mark.parametrize('phase',['fit','execution','factorial','stress'])
def test_data_review_entry_refuses_new_model_or_strategy_work(tmp_path,monkeypatch,phase):
    import run_current_research as entry
    (tmp_path/'config').mkdir();(tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/run_data_integrity_v75.py')))
    monkeypatch.setattr(entry,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase',phase])
    monkeypatch.setattr(entry.subprocess,'run',lambda *a,**k:pytest.fail('Forbidden work dispatched'))
    with pytest.raises(SystemExit):entry.main()


def test_sealed_data_audit_only_verifies(tmp_path,monkeypatch):
    import run_data_integrity_v75 as entry
    (tmp_path/'config').mkdir();(tmp_path/'config/data_integrity_v75.yaml').write_text(yaml.safe_dump(dict(model_fitting_enabled=False,performance_evaluation_enabled=False,strategy_changes_enabled=False)))
    b=tmp_path/'release';b.mkdir();(b/'delivery_release.json').write_text('{}')
    monkeypatch.setattr(entry,'ROOT',tmp_path);monkeypatch.setattr(entry,'BASE',b)
    monkeypatch.setattr(entry,'require_sealed_research_policy',lambda _:None)
    calls=[];monkeypatch.setattr(entry,'verify',lambda:calls.append('verify') or {})
    monkeypatch.setattr(sys,'argv',['run_data_integrity_v75.py','--phase','all'])
    monkeypatch.setattr(entry.subprocess,'run',lambda *a,**k:pytest.fail('Sealed data audit reran work'))
    entry.main();assert calls==['verify']


def test_public_synthetic_chain_detects_injected_bad_label(tmp_path):
    from demo_data_contract_v75 import run
    receipt=run(tmp_path/'good');assert receipt['factors']==61 and receipt['labels']==6 and receipt['new_model_fits']==0
    with pytest.raises(ValueError,match='synthetic close5d'):run(tmp_path/'bad',corrupt_label=True)
