import hashlib
import json

import pytest

from check_reader_report import verify_parent
import check_research_v2 as check


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fixture_release(tmp_path):
    old = tmp_path/'enhancement/analysis/csi1000-reader-report-20261212-v1/previous/PROJECT.md'
    old.parent.mkdir(parents=True)
    old.write_text('original report')
    parent = tmp_path/'parent.json'
    parent.write_text(json.dumps({'public_files_sha256': {'PROJECT.md': digest(old), 'financial.py': 'stable-financial-source'}}))
    return dict(parent_release='parent.json', parent_release_sha256=digest(parent),
                public_files_sha256={'PROJECT.md': 'new-report', 'financial.py': 'stable-financial-source'},
                superseded_files={'PROJECT.md': str(old.relative_to(tmp_path))})


def test_reader_update_preserves_original_and_financial_pins(tmp_path):
    assert verify_parent(tmp_path, fixture_release(tmp_path)) == 1


def test_reader_update_cannot_repin_a_financial_source(tmp_path):
    release = fixture_release(tmp_path)
    release['public_files_sha256']['financial.py'] = 'different-source'
    with pytest.raises(ValueError, match='financial/scientific'):
        verify_parent(tmp_path, release)


def test_pointer_cannot_escape_public_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(check, 'INDEX', tmp_path)
    p = tmp_path/'enhancement/config/publication.json'
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({'release': '../private.json', 'sha256': 'not-used'}))
    with pytest.raises(ValueError):
        check.current_release()
