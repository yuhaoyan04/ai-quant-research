import pandas as pd
import pytest

from inventory_review_v79 import check_inventory


def test_held_stock_requires_row_on_idle_session():
    positions = pd.DataFrame({"security_id": "A", "trade_date": [1, 2, 3], "shares": [100, 100, 100]})
    purchase = positions.iloc[:1]
    check_inventory([1, 2, 3], positions, purchase)
    with pytest.raises(ValueError, match="Daily shares"):
        check_inventory([1, 2, 3], positions.drop(index=1), purchase)
    with pytest.raises(ValueError, match="Unmapped"):
        check_inventory([1, 2, 3], positions, purchase.assign(trade_date=4))
