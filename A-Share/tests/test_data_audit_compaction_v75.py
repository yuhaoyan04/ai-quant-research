import pytest
from seal_data_audit_v75 import compact_checkpoints,evidence_files


def test_interrupted_checkpoint_compaction_resumes_without_touching_market_data(tmp_path):
    cache=tmp_path/'minute_parts';cache.mkdir();(cache/'1.json').write_text('{}');(cache/'3.json').write_text('{}')
    market=tmp_path/'market.parquet';market.write_bytes(b'immutable market data')
    compact_checkpoints(cache,['1','2','3']);compact_checkpoints(cache,['1','2','3'])
    assert not cache.exists() and market.read_bytes()==b'immutable market data'


def test_unexpected_file_prevents_checkpoint_cleanup(tmp_path):
    cache=tmp_path/'minute_parts';cache.mkdir();(cache/'market.parquet').write_bytes(b'data')
    with pytest.raises(ValueError,match='Unexpected file'):compact_checkpoints(cache,['1'])
    assert (cache/'market.parquet').exists()


def test_mutable_checkpoints_are_excluded_from_authoritative_evidence(tmp_path):
    cache=tmp_path/'minute_parts';cache.mkdir();(cache/'1.json').write_text('not authoritative')
    evidence=tmp_path/'minute_source_inventory.parquet';evidence.write_bytes(b'complete typed inventory')
    assert list(evidence_files(tmp_path))==[evidence]
