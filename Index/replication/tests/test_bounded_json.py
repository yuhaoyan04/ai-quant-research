import json
import pytest

from index_build.bounded_json import selected_json_value,bounded_historical_rows


def test_unrequested_quote_values_are_not_decoded_or_used():
    history=[['2007-04-20','7.73','8.23','8.29','7.73','1000']]
    payload='callback='+json.dumps(dict(data=dict(sh600727=dict(qt=dict(current='sentinel'),day=history))))
    assert selected_json_value(payload,['data','sh600727','day'])==history
    changed='callback='+json.dumps(dict(data=dict(sh600727=dict(qt=dict(current='different " quote'),day=history))))
    assert selected_json_value(changed,['data','sh600727','day'])==history


def test_quote_branch_never_substitutes_for_missing_history():
    with pytest.raises(KeyError):selected_json_value('{"data":{"sh600727":{"qt":{"day":[]}}}}',['data','sh600727','day'])
    with pytest.raises(ValueError):selected_json_value('{"data":{},"data":{"sh600727":{"day":[]}}}',['data','sh600727','day'])


def test_date_bounds_are_checked_before_quote_values_are_decoded(monkeypatch):
    original=json.loads;seen=[]
    def read(text):
        seen.append(text)
        assert '2026-01-02' not in text and '2004-07-20' not in text
        return original(text)
    monkeypatch.setattr(json,'loads',read)
    path=['data','sh600727','day']
    raw='{"data":{"sh600727":{"day":[["2004-07-20","ignored"],["2007-04-20","8.23"]],"qt":{"current":"ignored"}}}}'
    rows,receipt=bounded_historical_rows(raw,path,'2007-04-12','2007-04-27')
    assert rows==[['2007-04-20','8.23']] and receipt['lower_boundary_rows_skipped_without_price_decoding']==1
    with pytest.raises(ValueError,match='before price decoding'):
        bounded_historical_rows(raw.replace('2004-07-20','2026-01-02'),path,'2007-04-12','2007-04-27')


def test_isolated_quality_permission_does_not_open_default_reader_or_strategy_outcomes():
    from index_build.bounded_json import authorized_quality_historical_rows
    a=dict(scope='isolated_data_quality_only',user_authorization='允许隔离数据质检，保持策略测试封存',
        strategy_test_state='SEALED',model_fitting_enabled=False,model_selection_enabled=False,
        strategy_returns_enabled=False,training_labels_enabled=False,start_inclusive='2025-01-01',end_exclusive='2027-01-01')
    raw='{"data":{"x":{"day":[["2025-01-02","price"]],"qt":{"live":"ignored"}}}}'
    with pytest.raises(ValueError):bounded_historical_rows(raw,['data','x','day'],'2025-01-01','2025-12-31')
    rows,receipt=authorized_quality_historical_rows(raw,['data','x','day'],'2025-01-01','2025-12-31',a)
    assert rows==[['2025-01-02','price']] and receipt['decoded_reserved_market_rows']==1
    with pytest.raises(ValueError):authorized_quality_historical_rows(raw,['data','x','day'],'2025-01-01','2025-12-31',{**a,'strategy_returns_enabled':True})
    with pytest.raises(ValueError,match='before price decoding'):
        authorized_quality_historical_rows(raw.replace('2025-01-02','2026-01-02'),['data','x','day'],'2025-01-01','2025-12-31',a)
