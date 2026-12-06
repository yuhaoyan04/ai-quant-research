from pathlib import Path
import json

import pandas as pd


def test_complete_date_preflight_does_not_certify_full_data_seal(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
    import check_data_seal as seal

    calendar = tmp_path / 'calendar.csv'
    pd.DataFrame({'trade_date': ['2024-12-23', '2024-12-24', '2024-12-30', '2024-12-31']}).to_csv(calendar, index=False)
    auction = tmp_path / 'auctions.json'
    contents = {'holdout_accessed': False, 'auction_days': [{'trade_date': '2024-12-23'}]}
    auction.write_text(json.dumps(contents))
    monkeypatch.setattr(seal, 'audit_archive', lambda _: {'indices': [{'code': '000852', 'scheduled': 145, 'eligible': 145}]})
    monkeypatch.setattr(seal, 'require_archive_coverage', lambda *a, **kw: None)
    monkeypatch.setattr(seal, 'weekly_input_proof', lambda *a: (None, None, {'test_receipts': 'verified'}))
    result = seal.check(None, calendar, auction, None, None)
    assert result['status'] == 'blocked'
    assert result['checks'][-1]['missing_dates'] == ['2024-12-30']
    contents['auction_days'].append({'trade_date': '2024-12-30'})
    auction.write_text(json.dumps(contents))
    result = seal.check(None, calendar, auction, None, None)
    assert result['status'] == 'inputs_ready_for_full_validation'
    assert result['data_sealed'] is False
    assert result['remaining_full_validation']
