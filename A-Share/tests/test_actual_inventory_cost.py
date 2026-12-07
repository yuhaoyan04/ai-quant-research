from datetime import date
from types import SimpleNamespace
import numpy as np
import pytest
from quant_research.actual_inventory_cost import decision_state, reference_quantity, resize_reference, target_trade_l1


def state(inventory, positions, targets=None, claims=None, events=None):
    return decision_state(trade_date=date(2024,1,3),signal_date=date(2024,1,2),refresh=0,
        inventory=inventory,positions=positions,targets=targets or [{} for _ in range(5)],
        stock_claims=claims or {},events=events or {},marks={'a':10.,'b':20.},capital=100000.)


def test_failed_order_is_not_filled_inventory():
    d=state([{'a':500},{},{},{},{}],{'a':500},[{'a':1000},{},{},{},{}])
    assert reference_quantity('a',d['targets'][0],d,'old_target')==1000
    assert reference_quantity('a',d['targets'][0],d,'actual_sleeve')==500
    assert reference_quantity('a',d['targets'][0],d,'actual_net')==500


def test_cross_sleeve_pending_buy_can_cancel_a_sell_without_market_turnover():
    d=state([{'a':500},{'a':500},{},{},{}],{'a':1000},[{'a':500},{'a':1000},{},{},{}])
    assert reference_quantity('a',d['targets'][0],d,'actual_net')==0
    assert target_trade_l1({},d,{'a':10})==0
    assert target_trade_l1({'a':500},d,{'a':10})==5000


def test_negative_net_reference_does_not_make_a_short_resize_target():
    d=state([{'a':500},{},{},{},{}],{'a':500},[{}, {'a':1000},{},{},{}])
    assert reference_quantity('a',{},d,'actual_net')==-500
    assert resize_reference('a',{},d,'actual_net')==0
    w=np.linspace(0,1,11)
    # Clipping a negative L1 center to zero only removes a constant on w>=0.
    np.testing.assert_allclose(abs(w+.5)-abs(w),.5)


def test_unlisted_stock_claim_is_economic_inventory_once_and_snapshot_is_immutable():
    inv=[{'a':100},{},{},{},{}]; targets=[{'a':120},{},{},{},{}]
    d=state(inv,{'a':120},targets,{'bonus':np.array([20,0,0,0,0])},{'bonus':SimpleNamespace(security_id='a')})
    assert d['sleeve_actual']['a']==120
    inv[0]['a']=900; targets[0]['a']=500
    assert d['sleeve_actual']['a']==120 and d['targets'][0]['a']==120


def test_rejects_unreconciled_inventory_future_signal_and_unknown_trade_mark():
    with pytest.raises(ValueError): state([{'a':100},{},{},{},{}],{'a':101})
    d=state([{'a':100},{},{},{},{}],{'a':100})
    with pytest.raises(ValueError): target_trade_l1({},d,{})
    with pytest.raises(ValueError): reference_quantity('a',{},None,'actual_net')
    with pytest.raises(ValueError):
        decision_state(trade_date=date(2024,1,3),signal_date=date(2024,1,3),refresh=0,
            positions={},inventory=[{}]*5,stock_claims={},events={},targets=[{}]*5,marks={},capital=100)


def test_net_l1_identity_includes_constant_exits_outside_candidates():
    d=state([{'a':500,'b':100},{'a':300},{},{},{}],{'a':800,'b':100},[{}, {'a':400},{},{},{}])
    for new in [0,200,400,900]:
        reference=reference_quantity('a',{},d,'actual_net')
        assert target_trade_l1({'a':new},d,{'a':10,'b':20})==abs(new-reference)*10+2000


def test_nested_ablation_requires_paired_and_original_baseline_improvement():
    import yaml,pandas as pd
    from pathlib import Path
    from quant_research.actual_inventory_cost import inventory_specs,inventory_gate
    cfg=yaml.safe_load((Path(__file__).parents[1]/'config/actual_inventory_v69.yaml').read_text())
    specs=inventory_specs(cfg)
    assert len(specs)==70 and len({s['id'] for s in specs})==70
    f=pd.DataFrame([dict(s,sharpe=1.,cagr=.1,max_drawdown=.1,mean_long=.95,audited=True) for s in specs])
    f.loc[f.variant.eq('actual_net'),'sharpe']=.8
    # Beating a degraded parent is insufficient if the original remains better.
    f.loc[f.variant.eq('net_resize'),'sharpe']=.9
    g=inventory_gate(f,cfg)
    assert not any(r['passed'] for r in g)
    f.loc[f.variant.eq('net_resize'),'sharpe']=1.1
    assert all(r['passed'] for r in inventory_gate(f,cfg) if r['variant']=='net_resize')
