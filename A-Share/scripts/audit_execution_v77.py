"""Independent historical fee and integrated-impact reconstruction on fixed accounts."""
from decimal import Decimal,ROUND_HALF_UP,ROUND_CEILING,ROUND_FLOOR
import json,math
import numpy as np,pandas as pd,yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.intraday_backtest import split_parent_quantity,lot_rules
from audit_remaining_v77 import B,save

D=lambda x:Decimal(str(x));cent=Decimal('.01')
def money(x):return x.quantize(cent,rounding=ROUND_HALF_UP)


def quote(cfg,day,code,side,notional):
    venue=code[:2]
    def rate(rows):
        values=[D(r['bps']) for r in rows if str(r['start'])<=str(day)]
        require(bool(values),'Missing historical cost rule');return values[-1]
    handling=money(notional*rate(cfg['handling'][venue])/10000);regulatory=money(notional*D(cfg['regulatory_bps'])/10000)
    broker=money(notional*D(cfg['broker_net_commission_bps'])/10000)
    return np.array([float(max(D(cfg['commission_min_cny']),broker+handling+regulatory)),float(money(notional*rate(cfg['stamp_duty_sell'])/10000)) if side=='sell' else 0.,float(money(notional*rate(cfg['transfer'][venue])/10000)),0.,float(handling),float(regulatory)])


def main():
    require(not (B/'delivery_release.json').exists(),'Execution audit sealed')
    cfg=yaml.safe_load((ROOT/'config/intraday_backtest.yaml').read_text())['fee_scenarios'];plan=json.loads((B/'detail_plan.json').read_text());checked=children=0;maxfee=maxprice=0.;byyear={}
    for name in plan['accounts']:
        folder=(ROOT/name).parent;r=json.loads((ROOT/name).read_text());fills=pd.read_parquet(folder/'fills.parquet')
        for row in fills.itertuples():
            notional=D(row.notional);sizes=split_parent_quantity(row.instrument_id,int(row.shares),closing=row.side=='sell' and row.shares==abs(row.old_shares)) if row.shares>lot_rules(row.instrument_id)[2] else (int(row.shares),)
            pennies=int(notional*100);parts=[divmod(pennies*q,int(row.shares)) for q in sizes];cents=[p[0] for p in parts]
            for j in sorted(range(len(sizes)),key=lambda i:(-parts[i][1],i))[:pennies-sum(cents)]:cents[j]+=1
            expected=sum((quote(cfg,row.trade_date,row.instrument_id,row.side,D(n)/100) for n in cents),np.zeros(6))
            actual=np.array([row.commission,row.stamp,row.transfer,row.fixed_fee,row.handling,row.regulatory]);err=float(np.max(abs(expected-actual)));require(err<1e-7,'Historical fee mismatch '+str(row.trade_date));maxfee=max(maxfee,err)
            require(len(sizes)==row.fee_children,'Child-fee count mismatch');children+=len(sizes)
            q=float(row.shares);used=float(row.cumulative_volume)-q;V=float(row.window_volume);base=float(row.base_price);require(V>0 and row.sigma>0 and row.adv>0,'No observed liquidity for fill')
            integrated=((used+q)**1.5-used**1.5)/q*2/3
            cap=max(1,int(.05*V));before=max(0,used-cap);after=max(0,used+q-cap)
            overflow=8*(after*math.sqrt(after/cap)-before*math.sqrt(before/cap))/q*2/3
            coefficient=float(r['spec'].get('impact_coefficient',.5));impact=overflow+10000*coefficient*float(row.sigma)*integrated*math.sqrt(base/float(row.adv))
            spread=max(2.,.005/base*10000);require(abs(spread-row.spread_bps)<1e-8 and abs(impact-row.impact_bps)<1e-7,'Impact/spread mismatch')
            sign=1 if row.side=='buy' else -1;raw=D(base)*(1+D(sign)*(D(spread)+D(impact)+D(row.st_exit_discount_bps))/10000)*D(row.shares)
            cash=raw.quantize(cent,rounding=ROUND_CEILING if sign==1 else ROUND_FLOOR);err=abs(float(cash)-row.notional);require(err<=.011,'Adverse execution rounding mismatch');maxprice=max(maxprice,err)
            checked+=1;byyear[str(row.trade_date.year)]=byyear.get(str(row.trade_date.year),0)+1
    save(B/'execution_acceptance.json',dict(status='PASS',accounts=len(plan['accounts']),fills_checked=checked,fee_children_checked=children,year_counts=byyear,max_fee_error=maxfee,max_notional_error=maxprice,
        costs='Fees on raw actual fills; handling/regulatory included in commission, not charged twice',impact='Independent quantity integral; no second NAV deduction',auction_volume_observed=False,source_sha256=sha256(__file__)))
    print('Historical fees and impact PASS',checked,'fills',flush=True)


if __name__=='__main__':main()
