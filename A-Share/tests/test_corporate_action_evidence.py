import numpy as np
import pandas as pd
from quant_research.corporate_action_evidence import corroborate_connections


def primary():
    return pd.DataFrame(
        columns=[
            "instrument_id",
            "trade_date",
            "dividPlanDate",
            "dividCashPsBeforeTax",
            "dividStocksPs",
            "dividReserveToStockPs",
        ]
    )


def pair(reference=44.97, opening=99):
    return pd.DataFrame(
        [
            dict(
                instrument_id="sh.600519",
                trade_date="2006-05-25",
                previous_date="2006-05-18",
                previous_close=91.41,
                pre_close=reference,
                reference_ratio=reference / 91.41,
                open=opening,
            )
        ]
    )


def terms():
    return pd.DataFrame(
        [
            dict(
                instrument_id="sh.600519",
                effective_date="2006-05-19",
                notice_date="2006-05-15",
                source="sina",
                cash=0.3,
                bonus=0,
                reserve=0,
                rights=0,
                rights_price=0,
            ),
            dict(
                instrument_id="sh.600519",
                effective_date="2006-05-19",
                notice_date="2006-05-17",
                source="sina",
                cash=0,
                bonus=0,
                reserve=1,
                rights=0,
                rights_price=0,
            ),
            dict(
                instrument_id="sh.600519",
                effective_date="2006-05-24",
                notice_date="2006-05-22",
                source="sina",
                cash=0.591,
                bonus=0,
                reserve=0,
                rights=0,
                rights_price=0,
            ),
        ]
    )


def test_suspended_interval_composes_complementary_terms_once():
    match, proof = corroborate_connections(
        pair(), primary(), terms(), np.array([0.011]), return_proof=True
    )
    assert match.tolist() == [True]
    assert np.isclose(proof.expected_reference.iloc[0], (91.41 - 0.3) / 2 - 0.591)
    assert corroborate_connections(
        pair(opening=20), primary(), terms(), [0.011]
    ).tolist() == [True]


def test_ordinary_drop_or_conflicting_terms_never_authorize_adjustment():
    assert not corroborate_connections(pair(reference=30), primary(), terms(), [0.011])[
        0
    ]
    t = terms()
    t = pd.concat([t, t.iloc[[0]].assign(cash=0.8)])
    assert not corroborate_connections(pair(), primary(), t, [0.011])[0]


def test_future_notice_or_future_event_cannot_justify_reference():
    t = terms()
    t.loc[2, "notice_date"] = "2006-05-26"
    assert not corroborate_connections(pair(), primary(), t, [0.011])[0]
    t = terms()
    t.loc[2, "effective_date"] = "2006-05-26"
    assert not corroborate_connections(pair(), primary(), t, [0.011])[0]


def test_identical_provider_reports_do_not_double_apply():
    t = pd.concat([terms(), terms()])
    assert corroborate_connections(pair(), primary(), t, [0.011])[0]
