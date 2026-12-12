"""Chinese reader figures from the already-public fixed gross index diagnostic.

No stock, factor, model, portfolio or strategy-return source is opened. The old
diagnostic, plots, source and manifests remain unchanged. New output is exclusive.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from index_paths import ENHANCEMENT

SOURCE=ENHANCEMENT/'analysis/csi1000-final-gross-reference-diagnostic-20261211-v1'
OUT=ENHANCEMENT/'analysis/csi1000-reader-index-figures-20261212-v1'
FIRST,LAST,ANCHOR='2025-01-02','2026-11-25','2024-12-31'
DOCS={
 'methodology_000852':dict(title='中证1000指数编制方案',version='2023-12 V1.1',pages='1–2',
  url='https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/20231208175402-000852_Index_Methodology_cn.pdf'),
 'universe_000985':dict(title='中证全指指数编制方案',version='2023-12 V1.2',pages='1',
  url='https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/20231208175438-000985_Index_Methodology_cn.pdf'),
 'free_float':dict(title='中证指数有限公司股票指数自由流通量规则',version='2024-11 V1.1',pages='PDF6 / 文内3',
  url='https://oss-ch.csindex.com.cn/contract/cms_add/20241122145338-《中证指数有限公司股票指数自由流通量规则》.pdf'),
}
CAPTION='''图｜中证1000官方价格指数、官方全收益指数与同一条锚定复现参考代理。黑色粗实线为000852价格指数，蓝色长虚线为H00852全收益指数，橙线为既有参考价代理。上图以前收2024-12-31共同净值100为锚，保留2025-01-02首日收益；不是官方原始点位，也不重置任何策略账户。中图为“复现累计涨幅−官方累计涨幅”，单位百分点；同一100锚下等于两条归一化净值之差。下图为日收益差样本标准差×√252的63交易日年化TE，单位%；459日只有397个完整窗，前62日留空，不填0。价格指数与全收益指数的现金分红再投资口径不同；参考价代理较接近全收益不表示已经复制真实股东权益、现金到账和再投资。锚定复现使用已归档篮子/权重和既定事件、股本代理，不是完全依规则自主选样。gross不含费用、税费、价差或冲击；本图仅重绘已公开固定区间，未重开策略测试，不以较有利的官方参考替换同执行被动。'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def put(path,value):
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def font_file(spec=None):
    if spec is not None:
        path=spec
    else:
        candidate=Path('/root/.local/share/fonts/index-review/NotoSansCJKsc-Regular.otf')
        path=candidate if candidate.exists() else Path(font_manager.findfont('Noto Sans CJK SC',fallback_to_default=False))
    font=FT2Font(str(path))
    assert all(font.get_char_index(ord(c)) for c in '中证官方价格全收益锚定复现净值累计涨幅差百分点交易日年化参考代理'), 'Chinese glyph coverage'
    return path.resolve()


def inputs():
    mf=load(SOURCE/'manifest.json')
    for name in ['daily.csv','metrics.csv','summary.json']:
        assert sha(SOURCE/name)==mf['files_sha256'][name]
    frame=pd.read_csv(SOURCE/'daily.csv',float_precision='round_trip')
    assert len(frame)==459 and frame.trade_date.is_unique and frame.trade_date.is_monotonic_increasing
    assert (frame.trade_date.iat[0],frame.trade_date.iat[-1])==(FIRST,LAST)
    np.testing.assert_array_equal(frame.price_nav,frame.total_nav)
    for rcol,ncol in [('proxy_return','price_nav'),('official_price_return','official_price_nav'),('official_total_return','official_total_nav')]:
        expected=100*np.cumprod(1+frame[rcol].to_numpy(float))
        np.testing.assert_allclose(frame[ncol],expected,rtol=1e-12,atol=1e-11)
    for basis,rcol in [('price','official_price_return'),('total','official_total_return')]:
        expected=(frame.proxy_return-frame[rcol]).rolling(63,min_periods=63).std(ddof=1)*np.sqrt(252)
        np.testing.assert_allclose(frame[basis+'_rolling63_te'],expected,rtol=1e-12,atol=1e-14,equal_nan=True)
        assert frame[basis+'_rolling63_te'].notna().sum()==397
    out=pd.DataFrame(dict(trade_date=frame.trade_date,proxy_nav=frame.price_nav,
        official_price_nav=frame.official_price_nav,official_total_nav=frame.official_total_nav,
        price_gap_pp=frame.price_nav-frame.official_price_nav,total_gap_pp=frame.total_nav-frame.official_total_nav,
        price_rolling63_te_percent=frame.price_rolling63_te*100,total_rolling63_te_percent=frame.total_rolling63_te*100))
    anchor=dict(trade_date=ANCHOR,proxy_nav=100.,official_price_nav=100.,official_total_nav=100.,
        price_gap_pp=0.,total_gap_pp=0.,price_rolling63_te_percent=np.nan,total_rolling63_te_percent=np.nan)
    return pd.concat([pd.DataFrame([anchor]),out],ignore_index=True)


def notes():
    a,b,c=(DOCS[key] for key in ['methodology_000852','universe_000985','free_float'])
    return f'''# 中证1000：官方规则与本项目复现边界

核对日：2026-12-12。以下给出本次可取得的官方PDF版本，不把网页可下载或抓取日期当作生效日证明；未取得2014年以来完整逐次修订/生效链，故不把2023/2024条款倒用于全部历史期。

## 选样与换样（官方具体方案：{a['version']}，第1–2页）

样本空间取中证全指中的沪深证券。先排除中证800成分（即300和500）及一年日均总市值前300名，再以一年日均成交额排除尾部20%，然后按一年日均总市值取剩余前1000名。选样排序依据是总市值，不是自由流通市值。

半年在6月、12月第二个周五的下一交易日调整，一般换样不超过10%。缓冲：成交额前90%的旧成分可继续进入市值排名；新成分前800优先纳入，旧成分前1200优先保留。退市、收购、合并、分拆等另有临时处理，不能仅凭半年日历复原全部事件。[中证1000官方方案]({a['url']})

## 上游资格与加权（不同文件、不同版本）

合读全指{b['version']}第1页和1000的沪深限制：非ST/*ST，科创板上市超过一年；其他沪深证券超过一个季度，大市值前30的例外按上游方案处理。上游纳入北交所不表示1000同时纳入北交所。[中证全指官方方案]({b['url']})

指数以价格×调整股本汇总市值并由除数衔接；自由流通量不等于交易所普通流通股本。{c['version']}第5节规定分级靠档：自由流通比例≤15%向上取整至整数百分点；(15,20]为20%；其后按30%、40%、50%、60%、70%、80%上档；超过80%取100%。例如43.8%对应50%权重股本比例。[自由流通量官方规则]({c['url']})

## 本项目实际证明到哪一层

当前曲线沿用已经封板的历史篮子/权重锚、调样及股本代理和参考收益漂移。它证明既定输入下的事后锚定重放接近程度，不证明从全市场独立完成每期官方资格判断、选样、自由流通股本认定与除数维护。尤其不能把后来披露的收盘权重当成历史开盘前已知。原v7明确保留早期两条规则推断、临时事件与权益不足，本次图不改这些状态。

1000文件的版本日为2023-12；自由流通独立规则版本日为2024-11（其版本表记载2023-12建立V1.0）。这些日期不等于2014开始所有规则均已逐期证实；也不凭检索未发现更新就保证不存在更晚修订。报告建议用“据已核官方版本介绍规则”，避免“完全按现行规则自主复现全历史”。

## 图的固定口径

{CAPTION}

仅使用已经公开的gross日频CSV和指标，不读原始股票、因子、模型或策略账户，不新增候选、不调权重、不重新运行最终测试；旧图和旧manifest不变。
'''


def prepare(metadata,font):
    entries=load(metadata)
    assert {row['id'] for row in entries}==set(DOCS)
    for row in entries:
        assert row['url']==DOCS[row['id']]['url'] and row['version']==DOCS[row['id']]['version']
    chosen=font_file(font)
    OUT.mkdir(parents=True,exist_ok=False)
    put(OUT/'official_sources.json',dict(verified_on='2026-12-12',publisher='中证指数有限公司',
        retrieved_versions=entries,version_date_is_not_full_historical_effectiveness_proof=True))
    (OUT/'METHODOLOGY.md').write_text(notes())
    put(OUT/'protocol.json',dict(source_sha256=sha(Path(__file__)),source_manifest_sha256=sha(SOURCE/'manifest.json'),
        source_files_sha256={name:sha(SOURCE/name) for name in ['daily.csv','metrics.csv','summary.json']},
        font_path=str(chosen),font_sha256=sha(chosen),anchor=ANCHOR,first=FIRST,last=LAST,
        public_index_reference_only=True,post2024_stock_or_strategy_sources_read=False,strategy_replays=0,
        fixed_styles=dict(official_price='black solid thick',official_total='blue long dashed',proxy='orange'),
        lines_are_same_proxy_against_two_official_bases=True))
    print('PREPARED new Chinese index-display package')


def build():
    p=load(OUT/'protocol.json');assert p['source_sha256']==sha(Path(__file__))
    assert p['source_manifest_sha256']==sha(SOURCE/'manifest.json')
    for name,pin in p['source_files_sha256'].items():assert sha(SOURCE/name)==pin
    chosen=font_file(Path(p['font_path']));assert sha(chosen)==p['font_sha256']
    font_manager.fontManager.addfont(str(chosen));family=font_manager.FontProperties(fname=chosen).get_name()
    mpl.rcParams.update({'font.family':family,'font.size':12,'axes.unicode_minus':False,'svg.fonttype':'path'})
    data=inputs();dates=pd.to_datetime(data.trade_date)
    fig=Figure(figsize=(13.5,11.2),layout='constrained',facecolor='#fbfcfa');FigureCanvasAgg(fig)
    axes=fig.subplots(3,1,sharex=True,gridspec_kw={'height_ratios':[2.15,1,1]})
    for ax in axes:
        ax.set_facecolor('#fbfcfa');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18);ax.set_axisbelow(True)
    black,blue,orange='#141414','#2b6da6','#d7782c'
    axes[0].plot(dates,data.official_price_nav,color=black,lw=2.8,label='官方价格指数 000852',zorder=3)
    axes[0].plot(dates,data.proxy_nav,color=orange,lw=1.8,label='锚定复现（参考价代理）',zorder=4)
    axes[0].plot(dates,data.official_total_nav,color=blue,lw=2.3,ls=(0,(7,3.8)),label='官方全收益指数 H00852',zorder=5)
    handles,labels=axes[0].get_legend_handles_labels()
    axes[0].legend([handles[i] for i in [0,2,1]],[labels[i] for i in [0,2,1]],loc='upper left',frameon=False,ncol=1,fontsize=12)
    axes[0].set_ylabel('归一化净值\n（共同前收＝100）')
    axes[0].set_title('净值路径：价格口径与全收益口径分开',loc='left',fontsize=15,weight='bold')
    axes[1].plot(dates,data.price_gap_pp,color=black,lw=1.8,label='复现 − 官方价格')
    axes[1].plot(dates,data.total_gap_pp,color=blue,lw=2.,ls=(0,(7,3.8)),label='复现 − 官方全收益')
    axes[1].axhline(0,color='#83918c',lw=.8)
    axes[1].set_ylabel('累计涨幅差\n（百分点）');axes[1].legend(loc='upper left',frameon=False,ncol=2,fontsize=11)
    axes[2].plot(dates,data.price_rolling63_te_percent,color=black,lw=1.7,label='相对官方价格')
    axes[2].plot(dates,data.total_rolling63_te_percent,color=blue,lw=2.,ls=(0,(7,3.8)),label='相对官方全收益')
    axes[2].set_ylabel('63交易日年化TE\n（%）');axes[2].legend(loc='upper left',frameon=False,ncol=2,fontsize=11)
    axes[2].set_ylim(bottom=0)
    axes[2].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]));axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y年%m月'))
    axes[2].set_xlim(pd.Timestamp(ANCHOR),pd.Timestamp(LAST));axes[2].set_xlabel('2025-01-02—2026-11-25；459个交易日，63日TE仅397个完整窗')
    for ax in axes[1:]:ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.2f}'))
    fig.suptitle('中证1000：官方指数与锚定复现',fontsize=21,weight='bold')
    fig.savefig(OUT/'index_comparison_cn.png',dpi=180)
    fig.savefig(OUT/'index_comparison_cn.svg')
    data.to_csv(OUT/'plotted_data.csv',index=False,mode='x')
    (OUT/'CAPTION.md').write_text(CAPTION+'\n')
    metrics=pd.read_csv(SOURCE/'metrics.csv',float_precision='round_trip')
    metrics=metrics.loc[metrics.window.eq('full_test')].copy()
    metrics.to_csv(OUT/'published_full_period_metrics.csv',index=False,mode='x')
    put(OUT/'manifest.json',dict(display_only=True,source_sha256=sha(Path(__file__)),
        source_manifest_sha256=sha(SOURCE/'manifest.json'),source_daily_csv_sha256=sha(SOURCE/'daily.csv'),
        source_metrics_csv_sha256=sha(SOURCE/'metrics.csv'),font_family=family,font_sha256=p['font_sha256'],
        rows=460,sessions=459,rolling63_complete=397,official_price_style='black solid linewidth2.8',
        strategy_replays=0,private_stock_or_factor_reads=False,old_sources_or_figures_modified=False,
        files_sha256={path.name:sha(path) for path in OUT.iterdir() if path.is_file()}))
    check();print('BUILT Chinese index figure '+sha(OUT/'manifest.json'))


def check():
    mf=load(OUT/'manifest.json');assert mf['source_sha256']==sha(Path(__file__))
    for name,pin in mf['files_sha256'].items():assert sha(OUT/name)==pin,name
    assert mf['source_manifest_sha256']==sha(SOURCE/'manifest.json')
    assert mf['source_daily_csv_sha256']==sha(SOURCE/'daily.csv')
    saved=pd.read_csv(OUT/'plotted_data.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(saved,inputs(),check_exact=False,rtol=1e-12,atol=1e-12)
    assert saved.trade_date.iat[0]==ANCHOR and saved.proxy_nav.iat[1]!=100
    print('PASS Chinese display hashes / source NAV / first-day / 63-session arithmetic')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ['prepare','build','check']:g.add_argument('--'+mode,action='store_true')
    p.add_argument('--official-metadata',type=Path);p.add_argument('--font',type=Path);a=p.parse_args()
    if a.prepare:
        if a.official_metadata is None:p.error('--prepare requires metadata of fetched official PDFs')
        prepare(a.official_metadata,a.font)
    elif a.build:build()
    else:check()
