from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
from build_industry_subsets import efficiency, sector_rank_and_mask


def test_exact_quota_stable_ties_and_empty_sector():
    ids=pd.Index(list('fcedabghij'))
    x=pd.Series([1,1,1,1,1,1,np.nan,2,np.nan,np.nan],index=ids)
    sectors=pd.Series(['A']*7+['B','B','C'],index=ids)
    ranks,selected=sector_rank_and_mask(x,sectors)
    assert set(x.index[selected])=={'a','b','h'}
    assert ranks.dropna().eq(0).all() and ranks[x.isna()].isna().all()
    _,reordered=sector_rank_and_mask(x[::-1],sectors[::-1])
    pd.testing.assert_series_equal(selected.sort_index(),reordered.sort_index())


def test_trend_needs_sixty_available_moves_one_segment_and_nonzero_path():
    days=pd.bdate_range('2022-01-01',periods=64)
    r=pd.DataFrame(0.01,index=days,columns=['ok','late','break','flat','missing'])
    r['flat']=0
    r.loc[days[20],'missing']=np.nan
    s=pd.DataFrame(1,index=days,columns=r.columns)
    s.loc[days[30]:,'break']=2
    a=pd.DataFrame({c:days+pd.offsets.BDay() for c in r},index=days)
    a.loc[days[15],'late']=days[17]
    x=efficiency(r,s,a)
    assert x.loc[days[60],'ok']==1.
    assert x.loc[days[60],['late','break','flat','missing']].isna().all()
    assert x.iloc[:60].isna().all().all()
    changed=r.copy();changed.loc[days[61]:,'ok']=-.4
    pd.testing.assert_frame_equal(x.iloc[:61],efficiency(changed,s,a).iloc[:61])
