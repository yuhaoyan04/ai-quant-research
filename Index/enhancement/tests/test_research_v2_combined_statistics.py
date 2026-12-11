import numpy as np
import pandas as pd
from research_v2_statistics_core import contrasts
from summarize_research_v2 import compare_all, NEW, FIRST_EIGHT, PASSIVE, OLD


def test_generalized_core_preserves_the_frozen_twenty_and_original_sixteen():
    rng=np.random.default_rng(852);base=rng.normal(0,.01,100)
    table=pd.DataFrame({PASSIVE:base,OLD:base+rng.normal(.0001,.0003,100),
                        **{a:base+rng.normal(.0001,.0005,100) for a in NEW}})
    original=compare_all(table,20,150,852)
    new=contrasts(table,NEW,PASSIVE,[OLD,PASSIVE],{'first':NEW,'original':FIRST_EIGHT},20,150,852)
    for a,b in zip(original,new):
        for k,v in a.items():
            name=k.replace('original_holm16','holm16')
            assert v==b[name],k


def test_extended_family_counts_without_discarding_original_comparisons():
    rng=np.random.default_rng(853);base=rng.normal(0,.01,100)
    arms=NEW+['N9','N10','N11']
    table=pd.DataFrame({PASSIVE:base,OLD:base+rng.normal(.0001,.0003,100),
                        **{a:base+rng.normal(.0001,.0005,100) for a in arms}})
    result=contrasts(table,arms,PASSIVE,[OLD,PASSIVE],{'all':arms,'first':NEW,'original':FIRST_EIGHT},20,100,852)
    assert len(result)==26
    assert all('holm26_net' in r for r in result)
    assert sum('holm20_net' in r for r in result)==20
    assert sum('holm16_net' in r for r in result)==16
