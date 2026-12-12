import hashlib
import pytest
from quant_research.local_cache_v82 import local_copy,VERIFIED

def test_cache_requires_exact_canonical_content(tmp_path,monkeypatch):
    monkeypatch.setenv("A_SHARE_V82_CACHE",str(tmp_path/"cache"));VERIFIED.clear()
    source=tmp_path/"input.npy";source.write_bytes(b"original")
    expected=hashlib.sha256(source.read_bytes()).hexdigest()
    cached=local_copy(source,expected)
    assert cached.read_bytes()==b"original"
    assert cached!=source
    VERIFIED.clear();cached.chmod(0o644);cached.write_bytes(b"bad")
    with pytest.raises(ValueError,match="cache checksum"):
        local_copy(source,expected)

def test_changed_source_cannot_populate_expected_cache(tmp_path,monkeypatch):
    monkeypatch.setenv("A_SHARE_V82_CACHE",str(tmp_path/"cache"));VERIFIED.clear()
    source=tmp_path/"input.npy";source.write_bytes(b"changed")
    with pytest.raises(ValueError,match="Source changed"):
        local_copy(source,"a"*64)
