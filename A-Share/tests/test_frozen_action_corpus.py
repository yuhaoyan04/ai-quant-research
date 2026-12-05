import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_frozen_evidence_is_verified_before_any_collector_mutation(tmp_path,monkeypatch):
    import collect_differential_actions_v52 as collect
    from quant_research.research_review import digest
    payload=tmp_path/'original.pdf';payload.write_bytes(b'original frozen bytes')
    release=tmp_path/'release.json'
    release.write_text(json.dumps({'files':{'original.pdf':digest(payload)}}))
    monkeypatch.setattr(collect,'P',tmp_path)
    monkeypatch.setattr(collect,'ROOT',tmp_path)
    before=release.read_bytes()
    collect.run()
    assert release.read_bytes()==before
    assert payload.read_bytes()==b'original frozen bytes'
    assert not (tmp_path/'queries').exists()
    payload.write_bytes(b'changed')
    with pytest.raises(AssertionError):
        collect.run()
