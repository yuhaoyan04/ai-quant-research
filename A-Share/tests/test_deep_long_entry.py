def test_sealed_fit_request_only_verifies_without_refitting(tmp_path,monkeypatch):
    import run_deep_long_v71 as entry
    (tmp_path/'config').mkdir()
    (tmp_path/'config/finance_dependence_v71.yaml').write_text('{}')
    release=tmp_path/'data/processed/a_share_finance_dependence_v71/delivery_release.json'
    release.parent.mkdir(parents=True);release.write_text('{}')
    calls=[]
    monkeypatch.setattr(entry,'ROOT',tmp_path)
    monkeypatch.setattr(entry,'require_sealed_research_policy',lambda _: None)
    monkeypatch.setattr(entry.sys,'argv',['run_deep_long_v71.py','--phase','fit'])
    monkeypatch.setattr(entry.subprocess,'run',lambda args,**kwargs:calls.append(args))
    entry.main()
    assert len(calls)==1 and calls[0][-1]=='--verify' and calls[0][-2].endswith('seal_deep_long_v71.py')
