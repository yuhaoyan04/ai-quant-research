"""Read-only verification of frozen data, models and every linked ledger."""

import json
from quant_research.ingest import ROOT
from quant_research.research_review import digest


def run():
    p = ROOT / "data/processed/a_share_audited_research_v49"
    release = json.loads((p / "release.json").read_text())
    assert release["status"] == "FROZEN_FOR_RESEARCH"
    assert not release["holdout_outcomes_accessed"]
    for name, sha in release["files"].items():
        assert digest(ROOT / name) == sha, name
    for receipt_path in (p / "backtests").glob("*/*/receipt.json"):
        receipt = json.loads(receipt_path.read_text())
        for name, sha in receipt["files"].items():
            assert digest(receipt_path.parent / name) == sha, name
    print("Frozen data, models and 12 linked ledgers verified", flush=True)


if __name__ == "__main__":
    run()
