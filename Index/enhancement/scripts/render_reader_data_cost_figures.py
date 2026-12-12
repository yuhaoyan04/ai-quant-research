"""Reproduce two 2019 corporate-action examples and the locked execution-cost curves."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import dates as mdates, font_manager
import numpy as np
import pandas as pd

from index_build import execution_costs as fees

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis/csi1000-reader-data-cost-figures-20261212-v1'
DATA=ROOT/'data'
PANEL='causal-adjusted-quotes-20261210-v1'
SOURCE='pre2025-reconciled-distribution-fields-20261208-v3'
TRANSFER=DATA/'actual-holder-stock-dividend-five-overlay-20261209-v1/source_hashes/002599-2019-implementation.pdf'
URL1='https://www.sse.com.cn/assortment/stock/list/info/profit/index.shtml?COMPANY_CODE=600039'
URL2='https://disc.static.szse.cn/download/disc/disk02/finalpage/2019-07-27/2669ffa7-5c4f-4eff-b8a4-ced7e53cdde5.PDF'
BLUE='#145c85'; ORANGE='#a54919'; GRAY='#586875'; GREEN='#167057'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def plot_style():
    fonts=font_manager.findSystemFonts()
    cn=next((p for p in fonts if Path(p).name in ('NotoSansCJKsc-Regular.otf','NotoSansCJK-Regular.ttc')),None)
    if not cn:raise ValueError('Noto Sans CJK is required to render Chinese labels')
    font_manager.fontManager.addfont(cn)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=cn).get_name(),
        'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
        'axes.labelcolor':GRAY,'axes.edgecolor':'#acb9bf','legend.frameon':False,'figure.dpi':160})


def quotes():
    public=ROOT/'analysis'/PANEL/'manifest.json'
    pm=DATA/PANEL/'manifest.json';qpath=pm.parent/'year=2019/data.parquet'
    assert sha(pm)==read(public)['files']['adjusted_panel_manifest.json']
    assert sha(qpath)==next(x['sha256'] for x in read(pm)['years'] if x['year']==2019)
    em=DATA/SOURCE/'manifest.json';ep=em.parent/'event_fields.csv'
    assert sha(ep)==read(em)['files']['event_fields.csv']
    evidence=pd.read_csv(ep).set_index(['instrument_id','ex_date'])
    assert sha(TRANSFER)=='2b21d6fbec6d6d1d403baa43673342047d61e83547470458ba3e164f1a9e7123'
    window=[];cases=[]
    for code,name,date,cash,shares,ref_ratio,url in [
        ('sh.600039','四川路桥','2019-07-18',.05,0.,0.,URL1),('sz.002599','盛通股份','2019-08-02',0.,.7,.689907,URL2)]:
        e=evidence.loc[(code,date)]
        assert e.status=='CROSS_CHECKED_COMPLETE_DATED_FIELDS' and e.cash_per_share==cash and e.bonus_per_share==shares
        cols=['instrument_id','trade_date','open','close','pre_close','adjusted_mark_close','adjusted_open',
              'reference_proxy_return','adjustment_segment','observed_trade']
        q=pd.read_parquet(qpath,columns=cols,filters=[('instrument_id','=',code)])
        q=q.sort_values('trade_date');day=pd.Timestamp(date);i=q.trade_date.tolist().index(day)
        g=q.iloc[i-4:i+5].copy().reset_index(drop=True)
        assert len(g)==9 and g.observed_trade.all() and g.adjustment_segment.nunique()==1
        prev=g.iloc[3];cur=g.iloc[4];factor=prev.close/prev.adjusted_mark_close
        assert prev.trade_date==pd.Timestamp(e.registration_date)
        reference=round((prev.close-cash)/(1+ref_ratio),2)
        assert np.isclose(cur.pre_close,reference)
        np.testing.assert_allclose(g.close/g.pre_close-1,g.reference_proxy_return)
        np.testing.assert_allclose(g.adjusted_mark_close.pct_change().iloc[1:],g.reference_proxy_return.iloc[1:],atol=1e-12)
        np.testing.assert_allclose(g.adjusted_open.iloc[1:]/g.adjusted_mark_close.shift().iloc[1:],g.open.iloc[1:]/g.pre_close.iloc[1:],atol=1e-12)
        g['name']=name;g['rebased_adjusted_close']=factor*g.adjusted_mark_close;g['ex_date']=date
        g['trade_date']=g.trade_date.dt.strftime('%Y-%m-%d');window.append(g)
        cases.append(dict(name=name,instrument_id=code,ex_date=date,registration_date=e.registration_date,
            cash_per_eligible_share=cash,transfer_per_eligible_share=shares,reference_transfer_ratio=ref_ratio,
            prior_close=prev.close,official_reference=cur.pre_close,observed_open=cur.open,observed_close=cur.close,
            raw_open_gap=cur.open/prev.close-1,reference_open_gap=cur.open/cur.pre_close-1,
            reference_daily_return=cur.close/cur.pre_close-1,source_url=url,archived_event_status=e.status))
    return pd.concat(window),pd.DataFrame(cases),{p.name if p!=pm else 'private_panel_manifest.json':sha(p) for p in [public,pm,qpath,ep,TRANSFER]}


def action_plot(q,cases):
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,c in zip(axes,cases.itertuples(index=False)):
        g=q[q.instrument_id.eq(c.instrument_id)]
        ax.plot(range(9),g.close,'o-',ms=4,label='原始收盘价',color=ORANGE)
        ax.plot(range(9),g.rebased_adjusted_close,'s--',ms=4,label='参考价连续复权收盘',color=BLUE)
        ax.axvline(4,color=GRAY,ls=':',lw=1.3)
        ax.scatter([4],[c.official_reference],marker='D',s=42,color=GREEN,label='除权息参考价',zorder=5)
        ax.set_xticks(range(0,9,2),g.trade_date.str[5:].iloc[::2]);ax.grid(axis='y',alpha=.19)
        ax.set(title=f'{c.name}  {c.instrument_id[3:]}  |  {c.ex_date}',
               xlabel='2019 年交易日（月–日）',ylabel='元 · 复权曲线对齐登记日收盘')
        note=(f'每股派 {c.cash_per_eligible_share:.2f} 元' if c.cash_per_eligible_share else '每 10 股转增 7 股')
        ax.text(.02,-.23,f'{note}   昨收 {c.prior_close:.2f} → 参考价 {c.official_reference:.2f}\n'
                f'开盘 {c.observed_open:.2f}   收盘 {c.observed_close:.2f}   相对参考价跳空 {c.reference_open_gap:+.2%}',
                transform=ax.transAxes,fontsize=10,va='top')
        ax.legend(loc='best',fontsize=9)
    fig.savefig(OUT/'corporate_actions.png',bbox_inches='tight');plt.close(fig)


def rates_and_impact():
    model=fees.CostModel(add_exchange_fees=True)
    rows=[]
    for start,end in [('2020-01-01','2022-04-28'),('2022-04-29','2023-08-27'),('2023-08-28','2026-12-31')]:
        stamp,tr=map(float,fees.public_rates(start));effective=model.effective_commission_bp(start)
        buy=effective+model.half_spread_bp+tr
        rows.append(dict(start=start,end=end,commission_bp=model.commission_bp,regulatory_bp=.2,handling_bp=round(effective-model.commission_bp-.2,3),
                         transfer_bp=tr,half_spread_bp=model.half_spread_bp,sell_stamp_bp=stamp,buy_bp=buy,sell_bp=buy+stamp))
    rates=pd.DataFrame(rows)
    x=pd.to_datetime(rates.start.tolist()+[rates.end.iat[-1]])
    fig,(ax,tab)=plt.subplots(2,1,figsize=(11,5.8),gridspec_kw={'height_ratios':[3.2,1.3]},layout='constrained')
    for key,label,color in [('buy_bp','买入',BLUE),('sell_bp','卖出',ORANGE)]:
        yy=rates[key].tolist()+[rates[key].iat[-1]]
        ax.step(x,yy,where='post',color=color,lw=2.7,label=label)
        for i in range(3):
            ax.text(x[i]+(x[i+1]-x[i])/2,yy[i]+.35,f'{yy[i]:.3f}',ha='center',color=color,fontsize=11)
    for day in x[1:-1]:ax.axvline(day,ls=':',lw=1.2,color=GRAY)
    ax.set(ylabel='基点（1 bp = 0.01%）',ylim=(5,19.2),title='单边交易成本：按模型生效日期分段，不含冲击')
    ax.grid(axis='y',alpha=.2);ax.legend(ncol=2,loc='upper right')
    ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    tab.axis('off')
    table=tab.table(cellText=[[r.start,f'{r.commission_bp:g}',f'{r.regulatory_bp:g}',f'{r.handling_bp:.3f}',f'{r.transfer_bp:g}',f'{r.sell_stamp_bp:g}',f'{r.half_spread_bp:g}'] for r in rates.itertuples()],
                    colLabels=['生效日期','佣金假设','证管费','经手费','过户费','印花税（仅卖）','单边价差假设'],cellLoc='center',loc='center')
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,1.45)
    for (r,_),cell in table.get_celld().items():
        cell.set_edgecolor('#d7e1e5')
        if r==0:cell.set_facecolor('#e9f2f6')
    fig.savefig(OUT/'historical_costs.png',bbox_inches='tight');plt.close(fig)
    adv=1e8;sigma=.02;participation=np.linspace(0,.05,251)
    _,coeff=fees.impact_terms(np.array([adv]),np.array([sigma]),model)
    amounts=adv*participation;cost=coeff[0]*amounts**1.5
    rate=np.divide(cost,amounts,out=np.zeros_like(cost),where=amounts>0)*1e4
    impact=pd.DataFrame(dict(trade_to_adv=participation,notional_cny=amounts,impact_cny=cost,impact_bp=rate))
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    ax.plot(participation*100,rate,color=BLUE,lw=2.5)
    for z in [.01,.03,.05]:
        i=round(z/.05*250);ax.plot(z*100,rate[i],'o',color=ORANGE)
        ax.annotate(f'{rate[i]:.2f} bp',(z*100,rate[i]),xytext=(-4,11),textcoords='offset points',ha='right')
    ax.set(xlabel='单笔成交额 / 过去 20 日平均成交额（%）',ylabel='仅冲击成本（基点）',ylim=(0,26),
           title='平方根冲击模型示例：日波动率 2%，系数 0.5')
    ax.grid(alpha=.2);fig.savefig(OUT/'square_root_impact.png',bbox_inches='tight');plt.close(fig)
    return rates,impact


def main(check):
    if check:
        m=read(OUT/'manifest.json');assert m['renderer_sha256']==sha(Path(__file__))
        for name,h in m['files_sha256'].items():assert sha(OUT/name)==h
        return
    OUT.mkdir(exist_ok=False);plot_style()
    q,cases,sources=quotes();action_plot(q,cases);rates,impact=rates_and_impact()
    for frame,name in [(q,'quote_windows'),(cases,'action_cases'),(rates,'fee_schedule'),(impact,'impact_example')]:
        frame.to_csv(OUT/(name+'.csv'),index=False)
    captions={'corporate_actions.png':'原始收盘和连续复权曲线在登记日对齐。事件日开盘对除权息参考价的变化保留市场跳空。盛通股份每股实际转增 0.7 股，因回购股份不参与，公告用于参考价的折算比例为 0.689907。复权曲线按参考价衔接，不代表逐户权益结算。',
              'historical_costs.png':'模型单边成本占成交额的基点数。买卖均计佣金假设、证管费、经手费、过户费及 3 bp 单边价差假设；印花税仅在卖出时计收。价差为执行假设。图示为封板模型在 2020–2026 年采用的费率。',
              'square_root_impact.png':'假设 20 日均成交额 1 亿元、日波动率 2%。单边冲击费率等于 0.5 × 日波动率 × √(成交额 / 日均成交额)。参数取自封板执行模型，示例未使用真实订单拟合。'}
    (OUT/'captions.json').write_text(json.dumps(captions,ensure_ascii=False,indent=2)+'\n')
    (OUT/'manifest.json').write_text(json.dumps(dict(renderer_sha256=sha(Path(__file__)),quote_and_action_sources=sources,
        cost_model_sha256=sha(Path(fees.__file__)),stock_rows=len(q),stock_examples=len(cases),strategy_runs=0,files_sha256={
              p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()}),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');main(p.parse_args().check)
