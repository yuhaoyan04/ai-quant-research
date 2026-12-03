"""Anchor all score/market batches to the already-frozen pre-short v41 records."""

from pathlib import Path
import json
from quant_research.research_review import digest, checked_file, verify_cached_bundle
from research_portfolio_decisions_v45 import P, ROOT, CFG, P37, STAGED
from fit_rich_factor_study import write_json


def run():
    rows = []
    for label in ["continuous", *[f"fold_{y}" for y in CFG["folds"]]]:
        prior = (
            ROOT
            / f"data/processed/a_share_persistent_targets_v41/{label}/backtest/runs/manifest.json"
        )
        old = json.loads(prior.read_text())
        market = STAGED / label / "market/manifest.json"
        m = json.loads(market.read_text())
        checked_file(market, old["market_sha256"])
        current = json.loads((P / label / "receipt.json").read_text())
        verify_cached_bundle(P / label, current)
        if current["market_manifest_sha256"] != old["market_sha256"]:
            raise ValueError("Long/short changed staged market")
        scores = P37 / label / "scores/manifest.json"
        s = json.loads(scores.read_text())
        expected = {Path(k).name: v for k, v in m["score_hashes"].items()}
        checked_file(scores, expected["manifest.json"])
        checked_file(scores.parent / s["scores"]["path"], expected[s["scores"]["path"]])
        if current["scores_manifest_sha256"] != expected["manifest.json"]:
            raise ValueError("Changed frozen forecasts")
        if (
            old["holdout_accessed"]
            or s["holdout_accessed"]
            or current["holdout_accessed"]
        ):
            raise ValueError("Reserved-period inputs")
        rows.append(
            dict(
                batch=label,
                market_manifest_sha256=old["market_sha256"],
                score_manifest_sha256=expected["manifest.json"],
                score_file_sha256=expected[s["scores"]["path"]],
                same_as_frozen_pre_short=True,
            )
        )
    write_json(
        P / "lineage_audit.json",
        dict(
            holdout_accessed=False,
            all_six_batches_match_pre_short_frozen_inputs=True,
            batches=rows,
            source_sha256=digest(Path(__file__)),
        ),
    )
    print(
        "All six batches use the exact pre-short frozen score and market inputs",
        flush=True,
    )


if __name__ == "__main__":
    run()
