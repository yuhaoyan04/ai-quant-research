def test_sealed_entry_verifies_and_cannot_overwrite_current_report(tmp_path,monkeypatch):
    import run_account_risk_v74 as entry
    (tmp_path/'config').mkdir();(tmp_path/'config/account_risk_v74.yaml').write_text('{}')
    release=tmp_path/'data/processed/a_share_account_risk_v74/delivery_release.json'
    release.parent.mkdir(parents=True);release.write_text('{}')
    calls=[];monkeypatch.setattr(entry,'ROOT',tmp_path)
    monkeypatch.setattr(entry,'require_sealed_research_policy',lambda _:None)
    monkeypatch.setattr(entry.sys,'argv',['run_account_risk_v74.py','--phase','publication'])
    monkeypatch.setattr(entry.subprocess,'run',lambda args,**kwargs:calls.append(args))
    entry.main()
    assert len(calls)==1 and calls[0][-1]=='--verify'
    assert calls[0][-2].endswith('seal_account_risk_v74.py')
