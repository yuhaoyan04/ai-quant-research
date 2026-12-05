"""Freeze audited reference-return data; this does not approve live deployment."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan
from fit_rich_factor_study import write_json
from build_audited_data_v48 import P, CONFIG


def run():
    assert P.name == "a_share_audited_research_v54"
    from audit_intraday_decomposition_v54 import run as audit_decomposition
    audit_decomposition()
    acceptance = json.loads((P / "acceptance.json").read_text())
    primary = json.loads((P / "primary_action_acceptance.json").read_text())
    assert acceptance["research_dataset_passed"] and primary["passed"]
    assert not acceptance["holdout_accessed"] and not primary["holdout_accessed"]
    old = ROOT / "data/processed/a_share_audited_research_v52/release.json"
    parent = json.loads(old.read_text())

    def check(item):
        name, sha = item
        assert digest(ROOT / name) == sha, name

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(check, parent["files"].items()))
    corpus = ROOT / "data/processed/a_share_actions_v54"
    docs = [f for f in corpus.glob("*") if f.is_file() and f.name != "release.json"]
    docs += [
        ROOT / "data/processed/a_share_actions_v52/release.json",
        ROOT / "scripts/complete_candidate_actions_v54.py",
    ]
    with ThreadPoolExecutor(max_workers=12) as pool:
        hashes = dict(
            zip([str(f.relative_to(ROOT)) for f in docs], pool.map(digest, docs))
        )
    freeze_plan(
        corpus / "release.json",
        dict(
            status="FROZEN_PRIMARY_DOCUMENT_CORPUS",
            files=hashes,
            holdout_accessed=False,
            primary_corrections=primary["corrected_connections"],
            parent_primary_corpus="data/processed/a_share_actions_v52/release.json",
            availability="Dated notices; explicit public-feed prior-night timestamps are availability proxies, not exchange first-publication certificates.",
        ),
    )
    paths = [x for x in P.rglob("*") if x.is_file() and x.name != "release.json"]
    paths += [
        CONFIG,
        corpus / "release.json",
        ROOT / "config/action_document_links_v52.yaml",
        old,
        ROOT / "scripts/prepare_action_rebuild_v54.py",
        ROOT / "scripts/audit_action_rebuild_v54.py",
        ROOT / "scripts/build_audited_data_v48.py",
        ROOT / "scripts/build_action_data_v54.py",
        ROOT / "scripts/audit_intraday_decomposition_v54.py",
        ROOT / "src/quant_research/differential_actions.py",
        ROOT / "src/quant_research/corporate_action_evidence.py",
        ROOT / "src/quant_research/factor_formula_audit.py",
    ]
    with ThreadPoolExecutor(max_workers=12) as pool:
        files = dict(
            zip([str(f.relative_to(ROOT)) for f in paths], pool.map(digest, paths))
        )
    freeze_plan(
        P / "release.json",
        dict(
            status="FROZEN_FOR_RESEARCH",
            dataset=str(P.relative_to(ROOT)),
            production_approved=False,
            holdout_outcomes_accessed=False,
            historical_holdout_pristine=False,
            acceptance=acceptance,
            primary_action_acceptance=primary,
            files=files,
            parent_release_sha256=digest(old),
            corporate_action_basis="Dated reference-return reinvestment proxy; not physical cash dividend, stock credit or rights subscription accounting.",
            minute_storage="Immutable raw parents plus the new security-day scale; original shares and amounts retained.",
        ),
    )
    print(
        "Primary-corrected research data frozen",
        len(files),
        "parent bytes verified",
        len(parent["files"]),
        flush=True,
    )


if __name__ == "__main__":
    run()
