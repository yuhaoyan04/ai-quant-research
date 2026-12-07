def test_completed_objective_entry_never_refits_models(tmp_path,monkeypatch):
    import run_forest_objective_v73 as entry
    (tmp_path/'config').mkdir();(tmp_path/'config/forest_objective_v73.yaml').write_text('{}')
    release=tmp_path/'data/processed/a_share_forest_objective_v73/delivery_release.json'
    release.parent.mkdir(parents=True);release.write_text('{}')
    calls=[]
    monkeypatch.setattr(entry,'ROOT',tmp_path)
    monkeypatch.setattr(entry,'require_sealed_research_policy',lambda _: None)
    monkeypatch.setattr(entry.sys,'argv',['run_forest_objective_v73.py','--phase','fit'])
    monkeypatch.setattr(entry.subprocess,'run',lambda args,**kwargs:calls.append(args))
    entry.main()
    assert len(calls)==1 and calls[0][-1]=='--verify' and calls[0][-2].endswith('seal_forest_objective_v73.py')
