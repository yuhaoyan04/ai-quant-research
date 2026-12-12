"""Clarify two Chinese reader figures; copy original CSV bytes and never replay.

Only labels/captions change. Existing index and strategy figure bundles remain
immutable. Independently validate the existing NAV/gap/TE and funded boundary.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from index_paths import ENHANCEMENT
from render_reader_index_cn import font_file

OUT=ENHANCEMENT/'analysis/csi1000-reader-clarified-figures-20261212-v1'
OLD_INDEX=ENHANCEMENT/'analysis/csi1000-reader-index-figures-20261212-v1'
OLD_STRATEGY=ENHANCEMENT/'analysis/csi1000-reader-strategy-figures-20261212-v1'
GROSS=ENHANCEMENT/'analysis/csi1000-final-gross-reference-diagnostic-20261211-v1'
INDEX_PIN='d3e1a57ea91754824344268abb1bd0fb5d4d6bfebdaa0bed3ef9cb6e0d5edec6'
ARMS=['hgb_mean_fast20','passive_weekly']
INDEX_CAPTION='''图2｜三条线分别是官方中证1000“不含分红再投资”的价格口径、官方“含分红再投资”的全收益口径，以及本地按除权息参考价形成的连续估值收益代理。上图以前收2024-12-31共同100为锚，保留2025-01-02首日收益。中图黑线为相对不含分红官方指数的累计涨幅差，包含股息再投资口径差异和复现误差，不能当成独立估计的现金股息；蓝虚线为与含股息官方基准的复现误差，单位均为百分点。下图将两种官方基准分别比较：63交易日日收益差样本标准差×√252，单位%，459日有397个完整窗，前62日留空。参考价连续代理不等于真实分红到账、股份交付或现金再投资账本；它仍使用公开篮子锚定和既定股本/事件代理，不是从全市场完全依规则自主选样。本次只改表述，不改原CSV、区间或收益。'''
STRATEGY_CAPTION='''图5｜黑线“按中证1000权重买入（扣交易成本）”，即按既有研究篮子权重、在相同受限成交模型中交易的账户；青线“按模型评分微调中证1000权重（扣交易成本）”，即既有封板主策略账户。它们不是两条官方指数。上图为扣费账户总净值，下图为“模型微调组合／按指数权重组合−1”，单位%。两账户均从2020年10亿元开始；2025年沿用原持仓与现金，不重置资金，2019-12-31仅为共同100展示锚。阴影仍是原2025—2026-11-25一次历史检验区间，与2020—2024开发段分开；此前曝光和原检验结论不因改名而变化。仅重绘同一旧账本，不新计算候选、不开新测试，交易成本仍为原佣金、税费、价差和冲击代理。'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):return json.loads(path.read_text())


def put(path,value):
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def reference_paths():
    paths=[OLD_INDEX/'manifest.json',OLD_INDEX/'plotted_data.csv',OLD_STRATEGY/'manifest.json',OLD_STRATEGY/'main_strategy_nav.csv',GROSS/'daily.csv']
    for rel in load(OLD_STRATEGY/'manifest.json')['source_files']:
        paths.append(ENHANCEMENT.parent/rel)
    return paths


def original_sources():
    assert sha(OLD_INDEX/'manifest.json')==INDEX_PIN
    for root in [OLD_INDEX,OLD_STRATEGY]:
        mf=load(root/'manifest.json')
        for name,pin in mf['files_sha256'].items():assert sha(root/name)==pin,name
    for rel,pin in load(OLD_STRATEGY/'manifest.json')['source_files'].items():
        assert sha(ENHANCEMENT.parent/rel)==pin,rel


def prepare():
    original_sources();font=font_file()
    OUT.mkdir(exist_ok=False,parents=True)
    put(OUT/'protocol.json',dict(presentation_only=True,source_sha256=sha(Path(__file__)),
        source_files_sha256={str(p.relative_to(ENHANCEMENT.parent)):sha(p) for p in reference_paths()},
        helper_source_sha256=sha(Path(__file__).with_name('render_reader_index_cn.py')),
        font_path=str(font),font_sha256=sha(font),strategy_replayed=False,financial_values_changed=False,
        label_changes_only=True,original_periods_and_funding_preserved=True))
    print('PREPARED clarified reader figures; no financial rule changed')


def data_and_proof():
    index=pd.read_csv(OLD_INDEX/'plotted_data.csv',float_precision='round_trip')
    nav=pd.read_csv(OLD_STRATEGY/'main_strategy_nav.csv',float_precision='round_trip')
    assert len(index)==460 and len(nav)==1672 and nav.trade_date.is_unique
    assert (nav.trade_date.iat[0],nav.trade_date.iat[-1])==('2019-12-31','2026-11-25')
    assert (index.trade_date.iat[0],index.trade_date.iat[-1])==('2024-12-31','2026-11-25')
    gross=pd.read_csv(GROSS/'daily.csv',float_precision='round_trip')
    for out,source in [('proxy_nav','price_nav'),('official_price_nav','official_price_nav'),('official_total_nav','official_total_nav')]:
        np.testing.assert_array_equal(index[out].to_numpy()[1:],gross[source].to_numpy())
    np.testing.assert_allclose(index.price_gap_pp,index.proxy_nav-index.official_price_nav,rtol=0,atol=1e-12)
    np.testing.assert_allclose(index.total_gap_pp,index.proxy_nav-index.official_total_nav,rtol=0,atol=1e-12)
    for basis,col in [('price','official_price_return'),('total','official_total_return')]:
        expected=(gross.proxy_return-gross[col]).rolling(63,min_periods=63).std(ddof=1)*np.sqrt(252)*100
        np.testing.assert_allclose(index[basis+'_rolling63_te_percent'].to_numpy()[1:],expected,rtol=1e-12,atol=1e-12,equal_nan=True)
    frames=[];sources=list(load(OLD_STRATEGY/'manifest.json')['source_files'])
    for rel in sources:
        q=pd.read_csv(ENHANCEMENT.parent/rel,float_precision='round_trip',
            usecols=['trade_date','strategy','nav','net_return','prior_stock_cny','prior_cash_cny'])
        frames.append(q.loc[q.strategy.isin(ARMS)])
    all_rows=pd.concat(frames,ignore_index=True)
    assert len(all_rows)==3342 and not all_rows.duplicated(['trade_date','strategy']).any()
    continuity={};normalization={}
    for arm in ARMS:
        g=all_rows.loc[all_rows.strategy.eq(arm)].sort_values('trade_date')
        np.testing.assert_allclose(g.nav,1e9*np.cumprod(1+g.net_return),rtol=2e-13,atol=0)
        np.testing.assert_array_equal(nav.trade_date.to_numpy()[1:],g.trade_date.to_numpy())
        np.testing.assert_allclose(nav[arm].to_numpy()[1:],g.nav.to_numpy()/1e7,rtol=2e-13,atol=0)
        before=g.loc[g.trade_date.eq('2024-12-31')].iloc[0]
        after=g.loc[g.trade_date.eq('2025-01-02')].iloc[0]
        gap=float(before.nav-after.prior_stock_cny-after.prior_cash_cny)
        np.testing.assert_allclose(before.nav,after.prior_stock_cny+after.prior_cash_cny,rtol=1e-14,atol=0)
        continuity[arm]=gap
        normalization[arm]=float(np.max(np.abs(nav[arm].to_numpy()[1:]-g.nav.to_numpy()/1e7)))
    relative=(nav[ARMS[0]]/nav[ARMS[1]]-1)*100
    np.testing.assert_allclose(nav.relative_percent,relative,rtol=0,atol=1e-12)
    return index,nav,dict(index_rows=460,index_sessions=459,index_rolling63_windows=397,strategy_rows=1672,
        strategy_account_days=3342,source_nav_normalization_max_error=normalization,
        december31_to_january2_prior_funding_gap_cny=continuity,
        january2_not_rebased=True,no_new_returns_or_strategies=True,original_phase_boundary='2025-01-01')


def axes_style(axes):
    for ax in axes:
        ax.set_facecolor('#fbfcfa');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18);ax.set_axisbelow(True)


def draw_index(data):
    dates=pd.to_datetime(data.trade_date)
    fig=Figure(figsize=(13.5,11.2),layout='constrained',facecolor='#fbfcfa');FigureCanvasAgg(fig)
    axes=fig.subplots(3,1,sharex=True,gridspec_kw={'height_ratios':[2.15,1,1]});axes_style(axes)
    black,blue,orange='#141414','#2b6da6','#d7782c'
    axes[0].plot(dates,data.official_price_nav,color=black,lw=2.8,label='官方中证1000：不含分红',zorder=3)
    axes[0].plot(dates,data.proxy_nav,color=orange,lw=1.8,label='本地复现：除权息参考价连续收益',zorder=4)
    axes[0].plot(dates,data.official_total_nav,color=blue,lw=2.3,ls=(0,(7,3.8)),label='官方中证1000：含分红再投资',zorder=5)
    handles,labels=axes[0].get_legend_handles_labels()
    axes[0].legend([handles[i] for i in [0,2,1]],[labels[i] for i in [0,2,1]],loc='upper left',frameon=False,fontsize=11.6)
    axes[0].set_ylabel('归一化净值\n（共同前收＝100）');axes[0].set_title('三条收益口径：先看清是否包含分红再投资',loc='left',fontsize=15,weight='bold')
    axes[1].plot(dates,data.price_gap_pp,color=black,lw=1.8,label='股息再投资口径差异＋复现误差')
    axes[1].plot(dates,data.total_gap_pp,color=blue,lw=2.,ls=(0,(7,3.8)),label='与含股息官方基准的复现误差')
    axes[1].axhline(0,color='#83918c',lw=.8);axes[1].set_ylabel('累计涨幅差\n（百分点）')
    axes[1].legend(loc='upper left',frameon=False,ncol=2,fontsize=10.5)
    axes[2].plot(dates,data.price_rolling63_te_percent,color=black,lw=1.7,label='与不含分红的官方指数比较')
    axes[2].plot(dates,data.total_rolling63_te_percent,color=blue,lw=2.,ls=(0,(7,3.8)),label='与含分红再投资的官方指数比较')
    axes[2].set_ylabel('63交易日年化TE\n（%）');axes[2].legend(loc='upper left',frameon=False,ncol=2,fontsize=10.5)
    axes[2].set_ylim(bottom=0);axes[2].set_xlim(pd.Timestamp('2024-12-31'),pd.Timestamp('2026-11-25'))
    axes[2].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]));axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y年%m月'))
    axes[2].set_xlabel('2025-01-02—2026-11-25；459交易日，63日TE仅397个完整窗')
    fig.suptitle('中证1000：股息口径与复现误差分开观察',fontsize=20,weight='bold')
    for suffix in ['png','svg']:fig.savefig(OUT/('index_comparison_cn.'+suffix),dpi=180)


def draw_strategy(nav):
    dates=pd.to_datetime(nav.trade_date)
    fig=Figure(figsize=(12.8,8.4),layout='constrained',facecolor='#fbfcfa');FigureCanvasAgg(fig)
    axes=fig.subplots(2,1,sharex=True,gridspec_kw={'height_ratios':[1.6,1]});axes_style(axes)
    axes[0].plot(dates,nav[ARMS[1]],color='#202b33',lw=2.8,label='按中证1000权重买入\n（扣交易成本）')
    axes[0].plot(dates,nav[ARMS[0]],color='#137d86',lw=1.8,label='按模型评分微调中证1000权重\n（扣交易成本）')
    axes[0].set_ylabel('扣费账户净值\n（初始＝100）');axes[0].legend(loc='upper left',ncols=2,frameon=False,fontsize=11)
    axes[1].plot(dates,nav.relative_percent,color='#137d86',lw=2.1);axes[1].axhline(0,color='#929da3',lw=.8)
    axes[1].set_ylabel('模型微调组合／按指数权重组合 − 1\n（%）',fontsize=11)
    for ax in axes:
        ax.axvspan(pd.Timestamp('2025-01-01'),dates.iat[-1],color='#e6edf6',alpha=.75,zorder=0)
        ax.axvline(pd.Timestamp('2025-01-01'),color='#586b88',ls='--',lw=1)
    axes[0].text(.04,.12,'开发区间：2020—2024',transform=axes[0].transAxes,color='#62717d')
    axes[0].text(.77,.12,'原历史检验区间',transform=axes[0].transAxes,color='#405775')
    axes[1].xaxis.set_major_locator(mdates.YearLocator());axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[1].set_xlim(dates.iat[0],dates.iat[-1]);axes[1].set_xlabel('交易日期；2026年数据截至11月25日，2025年不重置资金')
    fig.suptitle('按指数权重买入，与按模型评分微调权重',fontsize=19,weight='bold')
    for suffix in ['png','svg']:fig.savefig(OUT/('main_strategy_nav.'+suffix),dpi=180)


def build():
    p=load(OUT/'protocol.json');assert sha(Path(__file__))==p['source_sha256']
    original_sources()
    for rel,pin in p['source_files_sha256'].items():assert sha(ENHANCEMENT.parent/rel)==pin
    font=font_file(Path(p['font_path']));assert sha(font)==p['font_sha256']
    font_manager.fontManager.addfont(str(font));family=font_manager.FontProperties(fname=font).get_name()
    mpl.rcParams.update({'font.family':family,'font.size':12,'axes.unicode_minus':False,'svg.fonttype':'path'})
    index,nav,proof=data_and_proof();draw_index(index);draw_strategy(nav)
    shutil.copyfile(OLD_INDEX/'plotted_data.csv',OUT/'index_plotted_data.csv')
    shutil.copyfile(OLD_STRATEGY/'main_strategy_nav.csv',OUT/'main_strategy_nav.csv')
    proof.update(index_csv_bitwise_identical=sha(OUT/'index_plotted_data.csv')==sha(OLD_INDEX/'plotted_data.csv'),
        strategy_csv_bitwise_identical=sha(OUT/'main_strategy_nav.csv')==sha(OLD_STRATEGY/'main_strategy_nav.csv'))
    put(OUT/'proof.json',proof)
    (OUT/'CAPTIONS.md').write_text(INDEX_CAPTION+'\n\n'+STRATEGY_CAPTION+'\n')
    put(OUT/'manifest.json',dict(presentation_only=True,strategy_replayed=False,financial_values_changed=False,
        source_sha256=sha(Path(__file__)),source_files_sha256=p['source_files_sha256'],font_family=family,
        files_sha256={path.name:sha(path) for path in OUT.iterdir() if path.is_file()}))
    check();print('BUILT clarified figures '+sha(OUT/'manifest.json'))


def check():
    mf=load(OUT/'manifest.json');assert mf['source_sha256']==sha(Path(__file__))
    for name,pin in mf['files_sha256'].items():assert sha(OUT/name)==pin,name
    for rel,pin in mf['source_files_sha256'].items():assert sha(ENHANCEMENT.parent/rel)==pin
    assert sha(OUT/'index_plotted_data.csv')==sha(OLD_INDEX/'plotted_data.csv')
    assert sha(OUT/'main_strategy_nav.csv')==sha(OLD_STRATEGY/'main_strategy_nav.csv')
    _,_,proof=data_and_proof();saved=load(OUT/'proof.json')
    assert all(saved[key]==value for key,value in proof.items())
    print('PASS labels-only figures; original CSV bytes, arithmetic and 2025 funding continuity unchanged')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    for name in ['prepare','build','check']:group.add_argument('--'+name,action='store_true')
    args=parser.parse_args();(prepare if args.prepare else build if args.build else check)()
