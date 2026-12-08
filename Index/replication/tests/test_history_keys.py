import pandas as pd
import pytest

from index_build.history_keys import key_differences,normalized_keys


def test_string_date_and_timestamp_do_not_create_false_source_gaps():
    raw=pd.DataFrame(dict(instrument_id=['sh.600000'],security_id=['sh.600000'],trade_date=['2024-01-02']))
    processed=raw.copy();processed.trade_date=pd.to_datetime(processed.trade_date)
    assert key_differences(raw,processed).empty
    duplicate=pd.concat([raw,raw],ignore_index=True)
    difference=key_differences(duplicate,processed)
    assert difference.raw_rows.item()==2 and difference.processed_rows.item()==1


def test_missing_identity_cannot_silently_become_a_string():
    frame=pd.DataFrame(dict(instrument_id=['sh.600000'],security_id=[None],trade_date=['2024-01-02']))
    with pytest.raises(ValueError,match='Missing'):normalized_keys(frame)
