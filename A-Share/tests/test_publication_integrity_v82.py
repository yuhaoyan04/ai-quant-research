import hashlib,json
import pytest
from quant_research.strict_integrity import verify_release

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def fixture(tmp_path,live="PROJECT.md"):
    p=tmp_path/live;p.parent.mkdir(parents=True,exist_ok=True);p.write_text("old")
    q=tmp_path/"data/archive/PROJECT.md";q.parent.mkdir(parents=True,exist_ok=True);q.write_text("old")
    record=dict(files={live:digest(p),"data/archive/PROJECT.md":digest(q)},
                publication={live:"data/archive/PROJECT.md"})
    m=tmp_path/"release.json";m.write_text(json.dumps(record));return p,q,m

def test_historical_report_archive_does_not_require_old_report_to_be_active(tmp_path):
    p,q,m=fixture(tmp_path);p.write_text("new")
    assert verify_release(tmp_path,m)["historical_publications_verified_in_archive"]==1
    with pytest.raises(ValueError,match="Active publication"):
        verify_release(tmp_path,m,check_live=True)
    q.write_text("changed")
    with pytest.raises(ValueError,match="checksum mismatch"):
        verify_release(tmp_path,m)

def test_cannot_use_publication_alias_to_redirect_market_data(tmp_path):
    _,_,m=fixture(tmp_path,"data/prices.parquet")
    with pytest.raises(ValueError,match="Unsupported publication alias"):
        verify_release(tmp_path,m)

def test_archive_digest_must_equal_original_publication_digest(tmp_path):
    p,q,m=fixture(tmp_path);record=json.loads(m.read_text())
    q.write_text("forged");record["files"]["data/archive/PROJECT.md"]=digest(q);m.write_text(json.dumps(record))
    with pytest.raises(ValueError,match="archive digest differs"):
        verify_release(tmp_path,m)
