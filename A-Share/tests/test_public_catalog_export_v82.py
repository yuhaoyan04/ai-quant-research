import json
import export_public_project as base
import export_public_v82 as adapter

def test_public_catalog_adapter_keeps_formulas_and_excludes_observations(tmp_path,monkeypatch):
    source=tmp_path/"source";source.mkdir()
    for name in base.TOP_FILES:(source/name).write_text("# example\n")
    for name in base.SUFFIXES:(source/name).mkdir()
    (source/"docs/guide.md").write_text("Public documentation\n")
    (source/"PROJECT.md").write_text("# Report\n\n[formula](config/factor_catalog_v82.json)\n")
    (source/"config/factor_catalog_v82.json").write_text(json.dumps(dict(computed=[dict(name=f"x{i}",formula="C/lag(C)-1") for i in range(279)])))
    (source/"config/private.json").write_text('{"observations":[123]}')
    (source/"data").mkdir();(source/"data/prices.parquet").write_bytes(b"private")
    (source/"src/model.joblib").write_bytes(b"private")
    monkeypatch.setattr(base,"SOURCE",source);monkeypatch.setattr(adapter,"SOURCE",source)
    destination=tmp_path/"public";receipt=adapter.main(destination)
    assert receipt["public_factor_catalog_sha256"]
    assert len(json.loads((destination/"config/factor_catalog_v82.json").read_text())["computed"])==279
    assert not (destination/"config/private.json").exists()
    assert not (destination/"data").exists() and not (destination/"src/model.joblib").exists()
    assert "[formula](config/factor_catalog_v82.json)" in (destination/"PROJECT.md").read_text()
