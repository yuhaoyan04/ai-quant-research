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


def test_pre_effective_alias_is_archived_without_double_counting_or_name_matching():
    from index_build.history_keys import canonicalize_code_history
    import pandas as pd
    f=pd.DataFrame(dict(security_id=['old','new','old'],instrument_id=['old','new','new'],
        trade_date=pd.to_datetime(['2009-01-01','2009-01-01','2010-01-01']),session_id=[0,0,1],
        open=[10.,10.,11.],high=[10.,10.,11.],low=[10.,10.,11.],close=[10.,10.,11.]))
    links=pd.DataFrame([dict(prior_instrument_id='old',new_instrument_id='new',effective_date='2010-01-01',
        primary_code_change_verified=True,pdf_sha256='issuer-proof')])
    clean,shadow=canonicalize_code_history(f,links)
    assert len(clean)==2 and len(shadow)==1 and clean.security_id.eq('old').all()
    assert shadow.identity_disposition.item()=='pre_effective_provider_alias_duplicate'
    f.loc[1,'close']=9.
    import pytest
    with pytest.raises(ValueError,match='OHLC conflicts'):canonicalize_code_history(f,links)
