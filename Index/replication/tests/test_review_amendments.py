from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import pytest


def test_amendment_requires_original_bytes_and_official_effective_session(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "enhancement/scripts"))
    import repair_csi1000_readiness as repair

    appendix = tmp_path / "updated.xlsx"
    appendix.write_bytes(b"synthetic workbook parsed separately")
    notice = tmp_path / "updated.json"
    notice.write_text(json.dumps({"data": {"id": 14234, "publishDate": "2022-05-31",
        "content": "<p>2022 年 6 月 10 日收市后生效</p>",
        "enclosureList": [{"fileUrl": "https://example.test/official-appendix.xlsx"}]}}))
    entry = {"index_code": "000852", "effective_date": "2022-06-13", "effective_close_date": "2022-06-10",
             "notice_id": "14234", "prior_notice_id": "14223", "announcement_date": "2022-05-31",
             "notice_file": notice.name, "notice_sha256": sha256(notice.read_bytes()).hexdigest(),
             "appendix_file": appendix.name, "appendix_sha256": sha256(appendix.read_bytes()).hexdigest(),
             "appendix_url": "https://example.test/official-appendix.xlsx"}
    manifest = tmp_path / "amendments.json"
    manifest.write_text(json.dumps({"amendments": [entry]}))
    monkeypatch.setattr(repair, "read_changes", lambda _: {"add": {"a"}, "remove": {"b"}})
    calendar = pd.Index(["2022-06-09", "2022-06-10", "2022-06-13", "2022-06-14"])
    assert repair.review_amendments(tmp_path, calendar)["2022-06-13"]["notice_id"] == "14234"
    entry["effective_date"] = "2022-06-14"
    manifest.write_text(json.dumps({"amendments": [entry]}))
    with pytest.raises(ValueError, match="Conflicting official"):
        repair.review_amendments(tmp_path, calendar)


def test_final_announced_review_does_not_fit_changes_to_confirmation_snapshot(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "enhancement/scripts"))
    import repair_csi1000_readiness as repair

    source = tmp_path / "source/regular-rebalances"
    source.mkdir(parents=True)
    (tmp_path / "replication").mkdir()
    notice = source / "original.json"
    notice.write_text(json.dumps({"data": {"publishDate": "2022-05-27"}}))
    appendix = source / "original.xlsx"
    appendix.write_bytes(b"first announcement")
    (source / "manifest.json").write_text(json.dumps({"source_files": {
        p.name: {"sha256": sha256(p.read_bytes()).hexdigest()} for p in [notice, appendix]}}))
    pd.DataFrame({"index_code": ["000852", "000852"], "effective_date": "2022-06-13",
                  "action": ["add", "remove"], "instrument_id": ["new", "retained"]}).to_csv(
        tmp_path / "replication/official_regular_review_changes.csv", index=False)
    coverage = pd.DataFrame({"effective_date": ["2022-06-13"], "notice_id": ["original"],
                              "announcement_date": ["2022-05-27"], "appendix_filename": ["original.xlsx"],
                              "prior_snapshot_date": ["2022-05-31"], "post_effective_snapshot_date": ["2022-06-30"]}).set_index("effective_date")
    monkeypatch.setattr(repair, "load_event_inputs", lambda *a: ({}, coverage, pd.DataFrame()))
    monkeypatch.setattr(repair, "read_changes", lambda _: {"add": frozenset({"new"}), "remove": frozenset({"retained"})})
    replacement = {"2022-06-13": {"prior_notice_id": "original", "notice_id": "updated", "announcement_date": "2022-05-31",
                                    "add": frozenset({"new"}), "remove": frozenset({"st"})}}
    monkeypatch.setattr(repair, "review_amendments", lambda *a: replacement)
    snapshots = {"2022-05-31": {"st", "retained"}, "2022-06-30": {"new", "retained"}}
    events, report = repair.event_inventory(tmp_path, pd.Index(["2022-06-13"]), snapshots, tmp_path)
    assert events[0].notice_id == "updated"
    assert events[0].remove == frozenset({"st"})
    assert events[0].announced == "2022-05-31"
    assert report.membership_status.tolist() == ["replay_matches_next_close_snapshot"]
    # A conflicting validation snapshot must fail the match, rather than alter the published changes.
    snapshots["2022-06-30"] = {"new", "st"}
    events, report = repair.event_inventory(tmp_path, pd.Index(["2022-06-13"]), snapshots, tmp_path)
    assert events == []
    assert report.membership_status.tolist() == ["replayed_basket_conflicts_with_next_close_snapshot"]
