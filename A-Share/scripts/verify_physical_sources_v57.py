"""Pin execution inputs beyond the account's numerical entitlement snapshot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan


def verify(root):
    root = Path(root)
    snapshot = json.loads((root / "snapshot.json").read_text())
    expected = dict(snapshot["implementation_sha256"])
    parent = ROOT / "data/processed/a_share_audited_research_v49/release.json"
    fixed = json.loads(parent.read_text())["files"]
    # These contracts and historical status records were sealed before this
    # study; changing them must not silently reuse an existing account receipt.
    for name in (
        "config/intraday_backtest.yaml",
        "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
    ):
        expected[name] = fixed[name]
    data = ROOT / "data/processed/a_share_audited_research_v54/release.json"
    for name, sha in json.loads(data.read_text())["files"].items():
        if name.endswith(("/market.parquet", "/dated_action_proofs.parquet")):
            expected[name] = sha
    forecasts = ROOT / "data/processed/a_share_end_to_end_v55"
    release = forecasts / "data_release.json"
    for name, sha in json.loads(release.read_text())["files"].items():
        expected[str((forecasts / name).relative_to(ROOT))] = sha

    def check(item):
        name, sha = item
        assert digest(ROOT / name) == sha, f"Pinned execution input changed: {name}"

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(check, expected.items()))
    for name, sha in snapshot["files"].items():
        assert digest(root / "inputs" / name) == sha
    manifest = dict(
        status="PINNED_EXECUTION_INPUTS_VERIFIED",
        files=expected,
        snapshot_sha256=digest(root / "snapshot.json"),
        data_release_sha256=digest(data),
        forecast_data_release_sha256=digest(release),
        historical_contract_release_sha256=digest(parent),
        holdout_accessed=False,
    )
    freeze_plan(root / "execution_input_dependencies.json", manifest)
    print("Pinned execution inputs verified", len(expected), flush=True)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    verify(ap.parse_args().snapshot)
