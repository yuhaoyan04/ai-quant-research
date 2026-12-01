"""A public export must never include raw tables, model payloads or environments."""

import importlib
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def source(tmp_path, monkeypatch):
    module = importlib.import_module("export_public_project")
    root = tmp_path / "local"
    root.mkdir()
    for name in module.TOP_FILES:
        (root / name).write_text("placeholder\n")
    for name in module.SUFFIXES:
        (root / name).mkdir()
    (root / "PROJECT.md").write_text(
        "# Report\n\n[audit](data/raw/audit.json)\n![plot](data/raw/chart.png)\n[config](config/research.yaml)\n"
    )
    for name, body in {
        "data/raw/private.parquet": b"private market rows",
        "data/raw/audit.json": b'{"rows":100}',
        "data/raw/chart.png": b"PNG-documentation-figure",
        "src/code.py": b"x = 1\n",
        "src/model.joblib": b"private model",
        "src/__pycache__/cache.py": b"cached",
        "src/package.egg-info/PKG-INFO": b"installed metadata",
        "config/research.yaml": b"seed: 42\n",
        "config/factor_catalog_v32.json": b'{"computed":[]}',
        "config/unlisted_payload.json": b'{"private":"excluded"}',
        ".env": b"LOCAL_CREDENTIAL=example-only\n",
    }.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
    monkeypatch.setattr(module, "SOURCE", root)
    return module, root


def test_export_excludes_local_payloads_and_keeps_only_report_figures(source, tmp_path):
    module, root = source
    out = tmp_path / "public"
    receipt = module.export(out)
    assert (out / "src/code.py").exists() and (out / "config/research.yaml").exists()
    assert (out / "config/factor_catalog_v32.json").exists()
    assert not (out / "config/unlisted_payload.json").exists()
    assert not (out / "data").exists() and not (out / ".env").exists()
    assert (
        not (out / "src/model.joblib").exists()
        and not (out / "src/__pycache__").exists()
    )
    assert not (out / "src/package.egg-info").exists()
    assert (
        out / "docs/figures/research/raw/chart.png"
    ).read_bytes() == b"PNG-documentation-figure"
    report = (out / "PROJECT.md").read_text()
    assert "![plot](docs/figures/research/raw/chart.png)" in report
    assert "[config](config/research.yaml)" in report and "[audit](data/" not in report
    refs = json.loads((out / "docs/local-artifacts.json").read_text())["artifacts"]
    assert any(r["path"] == "data/raw/audit.json" for r in refs)
    assert receipt["report_images"] == 1


def test_export_refuses_live_tree_and_ancestors(source):
    module, root = source
    for destination in [root, root / "inside", root.parent]:
        with pytest.raises(ValueError):
            module.export(destination)


def test_export_refuses_existing_destination(source, tmp_path):
    module, root = source
    out = tmp_path / "public"
    out.mkdir()
    (out / "important.md").write_text("keep me")
    with pytest.raises(FileExistsError):
        module.export(out)
    assert (out / "important.md").read_text() == "keep me"
