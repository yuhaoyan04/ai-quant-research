"""Self-contained overlay regression with synthetic issuer documents and 189 rows."""
import csv
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "enhancement/scripts/overlay_scoped_holder_entitlements_v12.py"
SPEC = importlib.util.spec_from_file_location("holder_overlay_v12", SCRIPT)
overlay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(overlay)


def synthetic_text(case):
    phrases = list(case["required"])
    custom = {
        "sz.000425": "每10股送10股派1.20元人民币（含税",
        "sh.601318": "年度末期股息，每股派发现金红利人民币 1.00 元（含税）每股派发现金人民币 0.20 元（含税）",
        "sh.600317": "每股转增股数 2 每股现金红利（扣税前） 0.529",
        "sh.600305": "无限售条件流通股股东实际每股可派发现金红利 0.15596 元(含税)",
        "sh.601600": "向全体股东每股派发中期现金红利及特别股息总计 0.15 元人民币",
        "sh.601088": "现金每股人民币 0.460 元，现金每股人民币 2.510 元",
        "sh.600741": "扣税前每 10 股现金红利 0.491 元，扣税前每 10 股现金红利 2.75 元",
        "sh.600893": "每10股派送现金0.23；每 10 股派送 2008 年度现金红利 0.78",
        "sz.000610": "资本公积转增股本后每 10 股派送现金红利 0.085184 元",
        "sh.600313": "流通股股东每持有 10 股流通股将获得 6.5 股的转增股份",
        "sh.600379": "流通股股东每持有 10 股流通股将获得 4.1361 股的转增股份",
    }
    return "\n".join(phrases + [custom[case["id"]]])


def test_rebuild_overlay_on_synthetic_189_case_base_and_temp_source_archive(tmp_path):
    archive = tmp_path / "source"
    for folder in ("text", "pdf"):
        (archive / folder).mkdir(parents=True)
    for case in overlay.CASES:
        for article in [case["article"], *case.get("supplemental_articles", [])]:
            (archive / "text" / f"{article}.txt").write_text(
                synthetic_text(case) if article == case["article"] else synthetic_text(case),
                encoding="utf-8",
            )
            (archive / "pdf" / f"{article}.pdf").write_bytes(b"synthetic issuer announcement; not a real source")

    events = []
    for case in overlay.CASES:
        events.append({"instrument_id": case["id"], "trade_date": case["date"], "status": "CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS", "unambiguous_actual_bonus": "", "documents": "0", "cash_and_delivery_terms_still_required": "True"})
    while len(events) < 189:
        events.append({"instrument_id": f"synthetic.{len(events):03d}", "trade_date": "2000-01-01", "status": "CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS", "unambiguous_actual_bonus": "", "documents": "0", "cash_and_delivery_terms_still_required": "True"})
    terms = [{"instrument_id": f"synthetic.{i:03d}", "trade_date": "2000-01-01"} for i in range(222)]
    base = tmp_path / "base"
    base.mkdir()
    for name, rows in (("event_decisions.csv", events), ("literal_actual_holder_terms.csv", terms)):
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (base / name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    (base / "summary.json").write_text(json.dumps({"schema": "synthetic-v11-base", "private": False}), encoding="utf-8")

    old_root, old_sources = overlay.ROOT, overlay.SOURCE_ROOTS
    try:
        overlay.ROOT = tmp_path
        overlay.SOURCE_ROOTS = [archive]
        out = tmp_path / "out"
        summary = overlay.build(out, base)
    finally:
        overlay.ROOT, overlay.SOURCE_ROOTS = old_root, old_sources

    assert summary["events"] == 189
    assert len(summary["changed_keys"]) == 10
    assert len(summary["dated_source_terms_not_mapped_to_case"]) == 1
    assert summary["dated_source_terms_not_mapped_to_case"][0]["instrument_id"] == "sh.601088"
    outrows = list(csv.DictReader((out / "event_decisions.csv").open(encoding="utf-8-sig")))
    sept = next(r for r in outrows if r["instrument_id"] == "sh.601088")
    assert sept["status"] == "CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS"
    assert len(list(csv.DictReader((out / "literal_actual_holder_terms.csv").open(encoding="utf-8-sig")))) == 232
    source_rows = list(csv.DictReader((out / "source_plan_terms.csv").open(encoding="utf-8-sig")))
    assert any(r["instrument_id"] == "sh.600313" and r["stock_per_old_share"] == "0.65" for r in source_rows)
    assert any(r["instrument_id"] == "sh.600379" and r["stock_per_old_share"] == "0.41361" for r in source_rows)
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["files"]) == {"summary_v11.json", "event_decisions.csv", "literal_actual_holder_terms.csv", "summary.json", "source_plan_terms.csv"}


def test_000610_synthetic_cash_uses_post_increase_phase_and_prior_ex_date():
    c = next(c for c in overlay.CASES if c["id"] == "sz.000610")
    text = synthetic_text(c)
    stock, cash = overlay.parse_plan_terms(text, c)
    assert stock == "0" and cash == "0.0085184"
    assert overlay.require_source_text(text, c) is None
    try:
        overlay.require_source_text(text.replace("资本公积转增股本除权日：2007 年 7 月 5 日", "资本公积转增股本除权日：2007 年 7 月 6 日"), c)
    except ValueError:
        pass
    else:
        raise AssertionError("must reject an unresolved earlier-increase effective date")
