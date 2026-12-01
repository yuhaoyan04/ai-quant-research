"""Legacy releases freeze JSON receipts; payload integrity must still be enforced."""

import importlib
import json
from pathlib import Path
import sys
import numpy as np
import pytest
from quant_research.experiment_registry import sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.parametrize("tamper", [None, "payload", "receipt"])
def test_frozen_legacy_receipt_validates_unregistered_npz(
    tmp_path, monkeypatch, tamper
):
    fit = importlib.import_module("fit_model_attribution")
    study = tmp_path / "new"
    study.mkdir()
    (study / "protocol.json").write_text(json.dumps({"jobs": []}))
    old = tmp_path / "data/processed/a_share_platform_study_v28"
    cache = old / "fit_cache"
    cache.mkdir(parents=True)
    payload = cache / "base_ridge.npz"
    np.savez(payload, base_ridge=np.array([0.1, 0.2]))
    receipt = payload.with_suffix(".json")
    receipt.write_text(json.dumps({"sha256": sha256_file(payload)}))
    # Intentionally no NPZ entry, matching the published v28 release contract.
    (old / "release.json").write_text(
        json.dumps(
            {"artifacts": {str(receipt.relative_to(tmp_path)): sha256_file(receipt)}}
        )
    )
    monkeypatch.setattr(fit, "P", study)
    monkeypatch.setattr(fit, "ROOT", tmp_path)
    if tamper:
        np.savez(payload, base_ridge=np.array([9.0, 9.0]))
        if tamper == "receipt":
            receipt.write_text(json.dumps({"sha256": sha256_file(payload)}))
        with pytest.raises(AssertionError):
            fit.load_prediction("base_ridge")
    else:
        np.testing.assert_array_equal(fit.load_prediction("base_ridge"), [0.1, 0.2])
