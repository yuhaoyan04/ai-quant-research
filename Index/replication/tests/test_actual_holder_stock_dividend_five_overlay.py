import csv
import json
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "enhancement" / "scripts"))
from overlay_actual_holder_stock_dividend_five import apply, apply_bundle
CONFIG = ROOT / "enhancement" / "config" / "actual_holder_stock_dividend_five_overlay.json"


class OverlayTests(unittest.TestCase):
    def test_five_terms_and_600401_separate_dates(self):
        spec = json.loads((CONFIG).read_text())
        cases = {(r["instrument_id"], r["trade_date"]): r for r in spec["records"] + spec["dated_entitlement_events"]}
        expected = {
            ("sh.600401", "2014-06-12"): ("0.16", "0", "2014-06-11"),
            ("sh.600481", "2015-09-09"): ("1.0", "0.05", "2015-09-08"),
            ("sh.600681", "2019-04-25"): ("0.4", "0.5", "2019-04-24"),
            ("sh.603278", "2019-04-16"): ("0.4", "0.11", "2019-04-15"),
            ("sz.002599", "2019-08-02"): ("0.7", "0", "2019-08-01"),
        }
        self.assertEqual(set(cases), set(expected))
        for key, vals in expected.items():
            r = cases[key]
            self.assertEqual((r["holder_ratio_per_existing_share"], r["holder_explicit_gross_cash_receivable_per_share"], r["holder_record_date"]), vals)
            self.assertFalse(json.loads(r["full_historical_wealth_certified"].lower()) if r["full_historical_wealth_certified"].lower() in ("true", "false") else True)
        link = spec["resumption_links"][0]
        self.assertEqual((link["trade_date"], link["resumption_linked_action_ex_date"]), ("2014-06-16", "2014-06-12"))

    def test_apply_preserves_unrelated_and_adds_june12(self):
        with tempfile.TemporaryDirectory() as d:
            base, out = Path(d) / "base.csv", Path(d) / "out.csv"
            fields = ["instrument_id", "trade_date", "status", "memo"]
            rows = [
                {"instrument_id":"sh.600401","trade_date":"2014-06-16","status":"CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS","memo":"keep"},
                {"instrument_id":"sh.600481","trade_date":"2015-09-09","status":"CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS","memo":"keep2"},
                {"instrument_id":"sh.600681","trade_date":"2019-04-25","status":"CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS","memo":"keep3"},
                {"instrument_id":"sh.603278","trade_date":"2019-04-16","status":"CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS","memo":"keep4"},
                {"instrument_id":"sz.002599","trade_date":"2019-08-02","status":"CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS","memo":"keep5"},
                {"instrument_id":"sh.600000","trade_date":"2000-01-01","status":"OTHER","memo":"untouched"},
            ]
            with base.open("w", newline="", encoding="utf-8") as f:
                w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
            self.assertEqual(apply(base, CONFIG, out), 6)
            with out.open(newline="", encoding="utf-8") as f:
                got={(r["instrument_id"],r["trade_date"]):r for r in csv.DictReader(f)}
            self.assertNotIn(("sh.600401","2014-06-12"), got)
            self.assertEqual(got[("sh.600401","2014-06-16")]["status"],"CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS")
            self.assertEqual(got[("sh.600401","2014-06-16")]["resumption_linked_action_ex_date"],"2014-06-12")
            self.assertEqual(got[("sh.600401","2014-06-16")]["memo"],"keep")
            self.assertEqual(got[("sh.600000","2000-01-01")]["status"],"OTHER")

    def test_rejects_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as d:
            base, out = Path(d)/"b.csv", Path(d)/"o.csv"
            base.write_text("instrument_id,trade_date\nsh.600401,2014-06-16\nsh.600401,2014-06-16\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate base key"):
                apply(base, CONFIG, out)

    def test_bundle_writes_standard_three_tables(self):
        with tempfile.TemporaryDirectory() as d:
            base, out = Path(d)/"base", Path(d)/"out"
            base.mkdir()
            (base/"event_decisions.csv").write_text(
                "instrument_id,trade_date,status\nsh.600401,2014-06-16,OLD\n", encoding="utf-8")
            (base/"source_plan_terms.csv").write_text("instrument_id,trade_date,article\n", encoding="utf-8")
            (base/"literal_actual_holder_terms.csv").write_text("instrument_id,trade_date,article_code\n", encoding="utf-8")
            self.assertEqual(apply_bundle(base, out, CONFIG), 5)
            for name in ("event_decisions.csv", "source_plan_terms.csv", "literal_actual_holder_terms.csv", "dated_entitlement_events.csv", "sources.json"):
                self.assertTrue((out/name).exists())
            with (out/"source_plan_terms.csv").open(newline="", encoding="utf-8") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows), 5)
            with (out/"dated_entitlement_events.csv").open(newline="", encoding="utf-8") as f:
                dated=list(csv.DictReader(f))
            self.assertEqual(len(dated), 1)
            self.assertEqual(dated[0]["trade_date"], "2014-06-12")


if __name__ == "__main__":
    unittest.main()
