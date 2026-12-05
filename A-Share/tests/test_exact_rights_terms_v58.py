from decimal import Decimal, ROUND_DOWN
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_exact_rights_terms_v58 import exact_terms


def test_per_ten_decimal_source_does_not_lose_one_whole_entitled_share():
    original_json = '{"F004N": 2.8, "F005N": 8.46}'
    source = json.loads(original_json, parse_float=Decimal)
    quota, price = exact_terms(source["F004N"], source["F005N"])
    assert quota == Decimal("0.28") and price == Decimal("8.46")
    # Regression: converting 2.8 / 10 through float produced 0.27999999999999997.
    bad = Decimal(str(2.8 / 10))
    assert int((1000 * bad).to_integral_value(rounding=ROUND_DOWN)) == 279
    assert int((1000 * quota).to_integral_value(rounding=ROUND_DOWN)) == 280


def test_canonical_conversion_preserves_actual_disclosed_precision():
    quota, _ = exact_terms("2.934456", "8.75")
    assert quota == Decimal("0.2934456")


@pytest.mark.parametrize("quota", [None, "NaN", "Infinity", "0", "-1"])
def test_invalid_original_terms_are_not_guessed_or_filled(quota):
    with pytest.raises(ValueError):
        exact_terms(quota, "8.46")
