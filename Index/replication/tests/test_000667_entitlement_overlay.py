import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "enhancement/scripts/overlay_000667_entitlement_v9.py"
SPEC = importlib.util.spec_from_file_location("overlay_000667_entitlement_v9", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)
from holder_entitlement_fixture import synthetic_decisions, synthetic_source


def inputs(tmp_path):
    source = synthetic_source(tmp_path)
    proof = MOD.verify_source(source)
    return synthetic_decisions(), proof, source


def test_overlay_flips_exactly_one_of_189_and_is_idempotent(tmp_path):
    base, proof, source = inputs(tmp_path)
    first = MOD.build_overlay(base, proof, source)
    assert len(first) == 189
    changed = first.set_index(["instrument_id", "trade_date"]).status.ne(
        base.set_index(["instrument_id", "trade_date"]).status
    )
    assert int(changed.sum()) == 1
    assert changed.loc[("sz.000667", "2006-02-20")]
    target = first.loc[first.instrument_id.eq("sz.000667") & first.trade_date.eq("2006-02-20")].iloc[0]
    assert target.holder_total_shares_per_10 == "3.87"
    assert target.holder_source_original_sha256.split(";") == [d["original_sha256"] for d in proof["documents"]]
    second = MOD.build_overlay(first, proof, source)
    pd.testing.assert_frame_equal(first, second)


def test_ambiguous_or_conflicting_holder_ratios_are_rejected(tmp_path):
    base, proof, source = inputs(tmp_path)
    conflict = json.loads(json.dumps(proof))
    conflict["holder_entitlement_per_10_existing_floating_shares"]["surplus_reserve_transfer_shares"] = "2.49"
    with pytest.raises(ValueError, match="ambiguous or inconsistent"):
        MOD.build_overlay(base, conflict, source)


def test_ambiguous_target_event_and_unbound_source_are_rejected(tmp_path):
    base, proof, source = inputs(tmp_path)
    duplicate = pd.concat([base, base.loc[base.instrument_id.eq("sz.000667") & base.trade_date.eq("2006-02-20")]], ignore_index=True)
    with pytest.raises(ValueError, match="189 unique event keys"):
        MOD.build_overlay(duplicate, proof, source)
    import shutil
    copied = tmp_path / "tampered-source"
    shutil.copytree(source, copied)
    with (copied / "original/CNI16448113.bin").open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError, match="raw identity hash mismatch"):
        MOD.build_overlay(base, proof, copied)


def test_claim_cannot_be_fabricated_from_known_sha_alone(tmp_path):
    base, proof, source = inputs(tmp_path)
    fake = json.loads(json.dumps(proof))
    fake["issuer_name"] = "fabricated issuer metadata"
    with pytest.raises(ValueError, match="does not reproduce"):
        MOD.build_overlay(base, fake, source)
