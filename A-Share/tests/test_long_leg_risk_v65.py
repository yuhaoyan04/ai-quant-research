from datetime import date
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import long_leg_risk_v65 as l


def test_hybrid_keeps_the_short_optimizer_unchanged(monkeypatch):
    calls=[]
    def weights(s,score,rows,kind,direction,old,budget):calls.append((kind,direction));return np.ones(len(s))/len(s)
    monkeypatch.setattr(l,'original_weights',weights)
    args=(['S'],{'S':.2},{})
    l.portfolio_weights(*args,'hybrid_minvar',1,{},1e7)
    l.portfolio_weights(*args,'hybrid_minvar',-1,{},1e7)
    assert calls==[('minvar_turnover',1),('proximal',-1)]


def test_only_known_long_features_change_long_selection(monkeypatch):
    names=['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy',
        'volatility_60d','downside_volatility_60d','market_residual_vol_60d','market_beta_60d']
    rank=np.array([[1]*5+[-1]*4,[-1]*5+[1]*4],float);day=date(2024,1,2);calls=[]
    def features(d):calls.append(d);return dict(names=names,rank=rank,index={'A':0,'B':1})
    monkeypatch.setattr(l,'features',features)
    ranked,values=l.long_ranking(['B','A'],{'A':-.5,'B':.5},{},day,{'long_signal':'defensive_lowbeta'})
    assert ranked==['A','B'] and values['A']>values['B'] and calls==[day]
