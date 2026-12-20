import pandas as pd
import pytest
from index_research.coverage import match_snapshot, A_SHARE, audit_lifetimes
import re


def test_coverage_distinguishes_alias_missing_and_holiday():
    q = pd.DataFrame(
        dict(
            instrument_id=["sz.001914"],
            security_id=["sz.000043"],
            trade_date=["2020-01-02"],
        )
    )
    s = pd.DataFrame(
        dict(
            instrument_id=["sz.001914", "sz.000043", "sh.600000", "sz.001914"],
            asof_date=["2020-01-02"] * 3 + ["2020-01-01"],
        )
    )
    assert match_snapshot(s, q).match.tolist() == [
        "instrument",
        "stable_alias",
        "missing",
        "non_session",
    ]
    with pytest.raises(ValueError):
        match_snapshot(s, pd.concat([q, q]))
    old = q.assign(instrument_id="sz.000043")
    aliases = {"sz.001914": "sz.000043"}
    assert match_snapshot(s.iloc[:1], old, aliases).match.tolist() == ["stable_alias"]


def test_shenzhen_index_is_not_a_stock():
    assert not re.fullmatch(A_SHARE, "sz.399006")
    assert re.fullmatch(A_SHARE, "sz.301661") and re.fullmatch(A_SHARE, "sz.001914")


def test_no_trade_episode_is_retained_without_inventing_quotes(tmp_path):
    q = tmp_path / "quotes/year=2024"
    q.mkdir(parents=True)
    pd.DataFrame(
        {
            "security_id": ["a"] * 3,
            "trade_date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
        }
    ).to_parquet(q / "data.parquet", index=False)
    master = tmp_path / "master.csv"
    pd.DataFrame(
        {
            "security_id": ["a", "b"],
            "listing_date": ["2024-01-02"] * 2,
            "delisting_date": ["2024-01-05"] * 2,
            "currently_listed": [False, False],
        }
    ).to_csv(master, index=False)
    halt = tmp_path / "halts.csv"
    pd.DataFrame(
        {"security_id": ["b"], "start": ["2024-01-02"], "end_exclusive": ["2024-01-05"]}
    ).to_csv(halt, index=False)
    r = audit_lifetimes(master, tmp_path / "quotes", halt, tmp_path / "audit")
    assert (
        r["no_quote_episodes"] == ["b"]
        and r["explained_no_trade_days"] == 3
        and r["unexplained_days"] == 0
    )


def test_frozen_dataset_rejects_changed_raw_evidence(tmp_path):
    import json
    from index_research.coverage import verify_dataset
    from index_research.ingestion import digest

    root = tmp_path / "qfq"
    q = root / "year=2024"
    q.mkdir(parents=True)
    pd.DataFrame({"x": [1]}).to_parquet(q / "data.parquet", index=False)
    for name in ["securities_verified.csv", "no_trade_episodes.csv"]:
        (tmp_path / name).write_text("id\na\n")
    evidence = tmp_path / "provider"
    evidence.mkdir()
    raw = evidence / "raw.csv"
    raw.write_text("close\n10\n")
    d = dict(
        rows=1,
        partitions=[dict(year=2024, rows=1, sha256=digest(q / "data.parquet"))],
        security_episodes_sha256=digest(tmp_path / "securities_verified.csv"),
        no_trade_intervals_sha256=digest(tmp_path / "no_trade_episodes.csv"),
        source_packet_sha256={"raw.csv": digest(raw)},
    )
    (root / "manifest.json").write_text(json.dumps(d))
    assert verify_dataset(root)["rows"] == 1
    raw.write_text("close\n20\n")
    with pytest.raises(ValueError, match="Changed raw evidence"):
        verify_dataset(root)
