from pathlib import Path

import pytest
import check_research_v2 as check


@pytest.mark.parametrize('name', ['../outside.json', '/tmp/file.json',
                                 'enhancement/data/secret.json', 'analysis/model.PARQUET'])
def test_reject_private_or_escaping_paths(name):
    with pytest.raises(ValueError):
        check.public_path(name)


def test_resolved_symlink_cannot_reenter_private_data(tmp_path, monkeypatch):
    root = tmp_path / 'Index'
    private = root / 'enhancement/data'
    private.mkdir(parents=True)
    target = private / 'secret.json'
    target.write_text('private')
    (root / 'published.json').symlink_to(target)
    monkeypatch.setattr(check, 'INDEX', root)
    with pytest.raises(ValueError, match='Resolved target is private'):
        check.public_path('published.json')


def test_public_relative_path(tmp_path, monkeypatch):
    monkeypatch.setattr(check, 'INDEX', tmp_path)
    assert check.public_path('analysis/manifest.json') == tmp_path / 'analysis/manifest.json'
