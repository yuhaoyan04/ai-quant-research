"""Read-only exposure and missing-label inventory for fixed alpha-shape books."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
NAME='csi1000-shape-risk-scale-gap-inventory-20261211-v1'
OUT=ROOT/'analysis'/NAME
SOURCE=ROOT/'data/csi1000-alpha-shape-portfolios-20261211-v1'
PUBLIC=ROOT/'analysis/csi1000-alpha-shape-portfolios-20261211-v1'
PANEL=ROOT/'data/causal-adjusted-quotes-20261210-v1'
ARMS=['ridge_cardinal','hgb_cardinal','old_cubic','hgb_blend_cubic']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 if OUT.exists():raise FileExistsError('No overwrite')
 OUT.mkdir(parents=True)
 manifest=json.loads((PUBLIC/'manifest.json').read_text());bookparts=[];pins={}
 for arm in ARMS:
  for year in range(2020,2025):
   key=f'plans/{arm}/{year}/data.parquet';path=SOURCE/key;pins[key]=sha(path)
   assert pins[key]==manifest['private_interfaces']['plans']['parts_sha256'][key]
   q=pd.read_parquet(path,columns=['trade_date','security_id','target_weight','benchmark_weight']);q['source_arm']=arm;bookparts.append(q)
 books=pd.concat(bookparts,ignore_index=True);ids=sorted(books.security_id.unique())
 quote_manifest=json.loads((PANEL/'manifest.json').read_text());yearpins={x['year']:x['sha256'] for x in quote_manifest['years']}
 tabs=[];calendar=[]
 for year in range(2019,2025):
  p=PANEL/f'year={year}/data.parquet';assert sha(p)==yearpins[year]
  dates=pd.read_parquet(p,columns=['trade_date']).trade_date.drop_duplicates().sort_values();calendar.extend(dates.dt.strftime('%Y-%m-%d'))
  if year>=2020:
   q=pd.read_parquet(p,columns=['trade_date','security_id','reference_proxy_return','adjusted_mark_close','adjustment_segment','adjustment_linked','observed_trade','price_treatment','available_date'],filters=[('security_id','in',ids)])
   q.trade_date=q.trade_date.dt.strftime('%Y-%m-%d');q.available_date=q.available_date.dt.strftime('%Y-%m-%d');tabs.append(q)
 cal=pd.Index(calendar);tab=pd.concat(tabs,ignore_index=True);successor=dict(zip(cal[:-1],cal[1:]));returns=tab.pivot(index='trade_date',columns='security_id',values='reference_proxy_return').reindex(index=cal,columns=ids)
 mark=tab.pivot(index='trade_date',columns='security_id',values='adjusted_mark_close').reindex(index=cal,columns=ids)
 segment=tab.pivot(index='trade_date',columns='security_id',values='adjustment_segment').reindex(index=cal,columns=ids)
 present=tab.assign(present=True).pivot(index='trade_date',columns='security_id',values='present').reindex(index=cal,columns=ids).fillna(False).astype(bool)
 observed=tab.pivot(index='trade_date',columns='security_id',values='observed_trade').reindex(index=cal,columns=ids).fillna(False).astype(bool)
 verified_carry=present & present.shift(fill_value=False) & ~observed & segment.eq(segment.shift()) & mark.gt(0) & mark.eq(mark.shift())
 rows=[]
 for (day,arm),g in books.groupby(['trade_date','source_arm'],sort=True):
  a=(g.target_weight-g.benchmark_weight).to_numpy();needed=a!=0;gid=g.security_id.to_numpy()[needed];w=a[needed];pos=cal.get_loc(day);future=cal[pos+1:pos+21];end=future[-1] if len(future) else '';known=successor.get(end,'')
  complete=len(future)==20 and bool(known);r=returns.loc[future,gid].to_numpy();missing=~np.isfinite(r)
  vc=verified_carry.loc[future,gid].to_numpy() & missing
  absent=~present.loc[future,gid].to_numpy() & missing
  absw=np.abs(w);unknownw=missing@absw;unknowngross=float(unknownw.sum());vweight=float((vc@absw).sum());aweight=float((absent@absw).sum())
  rows.append(dict(trade_date=day,source_arm=arm,label_start=future[0] if len(future) else '',label_end=end,label_known=known,complete_calendar=complete,available_sessions=len(future),nonzero_legs=int(needed.sum()),active_abs_weight=float(absw.sum()),missing_leg_days=int(missing.sum()),verified_carry_candidate_leg_days=int(vc.sum()),absent_leg_days=int(absent.sum()),unknown_weight_day_sum=unknowngross,verified_carry_candidate_weight_day_sum=vweight,absent_weight_day_sum=aweight,maximum_unknown_abs_weight=float(unknownw.max()) if len(future) else 0.,fully_observed_days=int((~missing.any(axis=1)).sum()),full_reference_window=bool(complete and not missing.any()),full_after_verified_carry=bool(complete and not (missing&~vc).any())))
 out=pd.DataFrame(rows);out.to_csv(OUT/'window_inventory.csv',index=False)
 summary=[]
 for arm,g in out.groupby('source_arm'):
  complete=g.loc[g.complete_calendar]
  summary.append(dict(source_arm=arm,decisions=len(g),right_censored=int((~g.complete_calendar).sum()),complete_calendar=len(complete),missing_windows=int(complete.missing_leg_days.gt(0).sum()),strict_complete_windows=int(complete.full_reference_window.sum()),complete_after_verified_carry=int(complete.full_after_verified_carry.sum()),missing_leg_days=int(complete.missing_leg_days.sum()),verified_carry_candidate_leg_days=int(complete.verified_carry_candidate_leg_days.sum()),absent_leg_days=int(complete.absent_leg_days.sum()),maximum_unknown_abs_weight=float(complete.maximum_unknown_abs_weight.max()),unknown_weight_day_sum=float(complete.unknown_weight_day_sum.sum())))
 pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
 (OUT/'manifest.json').write_text(json.dumps(dict(holdout_accessed=False,labels_or_strategy_returns_generated=False,source_manifest_sha256=sha(PUBLIC/'manifest.json'),panel_manifest_sha256=sha(PANEL/'manifest.json'),private_book_sha256=pins,code_sha256=sha(Path(__file__)),files_sha256={p.name:sha(p) for p in OUT.iterdir()}),indent=2)+'\n')
 print(pd.DataFrame(summary).to_string(index=False),flush=True)
if __name__=='__main__':main()
