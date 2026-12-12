"""Read-only verification of the V104 publication correction release."""

from __future__ import annotations

import json

from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, verify_release


PARENT = ROOT / "data/processed/a_share_strategy_development_v101/delivery_release.json"
RELEASE = ROOT / "data/processed/a_share_publication_v104/delivery_release.json"
ACCEPTANCE = ROOT / "data/processed/a_share_publication_v104/publication_acceptance.json"


def main() -> None:
    require(PARENT.is_file(), "V101 parent release is missing")
    require(RELEASE.is_file(), "V104 publication has not been sealed")
    require(ACCEPTANCE.is_file(), "V104 publication acceptance is missing")
    parent_hash = sha256(PARENT)
    release = json.loads(RELEASE.read_text())
    acceptance = json.loads(ACCEPTANCE.read_text())
    require(release.get("parent_sha256") == parent_hash, "V104 parent hash mismatch")
    require(acceptance.get("status") == "PASS", "V104 correction acceptance is not PASS")
    require(acceptance.get("parent_delivery_sha256") == parent_hash, "V104 acceptance parent hash mismatch")
    require(acceptance.get("metrics_unchanged") is True, "V104 acceptance does not preserve metrics")
    result = verify_release(ROOT, RELEASE, check_live=True)
    print(json.dumps({"status": "PASS", "parent_sha256": parent_hash, **result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
