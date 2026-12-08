"""Actual 2026-07-06 main-board ST rule; legacy research dates unchanged."""
from datetime import date
from run_close1d_research_replay import band as legacy_band


def band(row,previous,session_ordinals=None):
    code=row.instrument_id
    main=code.startswith(('sh.','sz.')) and not code.startswith(('sh.688','sh.689','sz.300','sz.301'))
    if row.trade_date>=date(2026,7,6) and main and row.is_st==1:
        # Only the price-band risk flag is normalized; original ST eligibility
        # and exit discounts still use the actual unmodified market row.
        if hasattr(row,'_replace'):ordinary=row._replace(is_st=0)
        else:
            from types import SimpleNamespace
            ordinary=SimpleNamespace(**{**vars(row),'is_st':0})
        return legacy_band(ordinary,previous,session_ordinals)
    return legacy_band(row,previous,session_ordinals)
