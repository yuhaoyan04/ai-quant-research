"""Editable report diagrams, exact schema examples and descriptive plot redesign.

No price processing, model fitting, strategy selection or account replay occurs.
"""
from __future__ import annotations
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from build_reader_figures_v105 import style,BLUE,GRAY,INK

B=ROOT/'data/processed/a_share_reader_report_v106'
D=ROOT/'docs/diagrams/reader_v106'
FIG=ROOT/'docs/figures/reader_v106'
THEME='classDef step fill:#F4F7FA,stroke:#9BAFC1,color:#263745,stroke-width:1px;\nclassDef main fill:#E7EFF7,stroke:#245C89,color:#183E5E,stroke-width:1.2px;\n'
WORKFLOW='''flowchart TB
  subgraph DATA["01　数据准备"]
    direction LR
    RAW["日线 · 分钟<br/>公司公告"] --> CLEAN["统一证券标识<br/>单位与交易日历"] --> ACTION["核验公司行动<br/>构造因果复权价"]
  end
  subgraph SIGNAL["02　横截面评分"]
    direction LR
    FACTOR["日线计算<br/>279列候选因子"] --> FOUR["四个价格风险因子<br/>波动率与市场β"] --> RANK["当日RankX<br/>低风险、低β优先"]
  end
  subgraph ACCOUNT["03　组合与实际账户"]
    direction LR
    WEIGHT["五袖滚动<br/>风险与成本优化"] --> EXEC["下一交易日执行<br/>容量、税费与冲击"] --> NAV["原价权益账本<br/>收盘净值与回撤"]
  end
  DATA --> SIGNAL --> ACCOUNT
  class RAW,CLEAN,FACTOR,FOUR,EXEC step;
  class ACTION,RANK,WEIGHT,NAV main;
'''+THEME
TIMING='''flowchart TB
  X["t日收盘后<br/>产生信号与目标"]
  subgraph CLOSE["close5d：尾盘执行"]
    direction LR
    C1["t+1日 14:50–14:55建仓"] --> C2["持有五个<br/>交易区间"] --> C6["t+6日同一尾盘窗口退出或续持"]
  end
  subgraph OPEN["open5d：开盘执行"]
    direction LR
    O1["t+1日按官方开盘价基准建仓"] --> O2["持有五个<br/>交易区间"] --> O6["t+6日开盘退出或续持"]
  end
  X --> CLOSE
  X --> OPEN
  CLOSE --> Y["t+7日：标签保守成熟"]
  OPEN --> Y
  Y --> TRAIN["成熟日早于切分日<br/>才可加入训练"]
  class X,Y,TRAIN main;
  class C1,C2,C6,O1,O2,O6 step;
'''+THEME


def drawio(name,nodes,edges):
    """Uncompressed diagrams.net XML: every operation is an editable vertex."""
    mx=ET.Element('mxfile',host='app.diagrams.net',version='24.7.17')
    diagram=ET.SubElement(mx,'diagram',id=name,name=name)
    model=ET.SubElement(diagram,'mxGraphModel',dx='1200',dy='900',grid='1',gridSize='10',page='1',pageWidth='1200',pageHeight='900')
    root=ET.SubElement(model,'root');ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
    for key,label,x,y,w,h in nodes:
        cell=ET.SubElement(root,'mxCell',id=key,value=label,
            style='rounded=1;whiteSpace=wrap;html=1;fillColor=#F4F7FA;strokeColor=#9BAFC1;fontColor=#263745;fontSize=15;fontFamily=Microsoft YaHei;spacing=12;',vertex='1',parent='1')
        ET.SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
    for k,(a,b) in enumerate(edges):
        cell=ET.SubElement(root,'mxCell',id=f'e{k}',style='edgeStyle=orthogonalEdgeStyle;rounded=1;endArrow=block;strokeColor=#71889C;',edge='1',parent='1',source=a,target=b)
        ET.SubElement(cell,'mxGeometry',relative='1',attrib={'as':'geometry'})
    ET.indent(mx)
    ET.ElementTree(mx).write(D/f'{name}.drawio',encoding='utf-8',xml_declaration=True)


def diagrams():
    D.mkdir(parents=True,exist_ok=True)
    for name,text in [('workflow',WORKFLOW),('timing',TIMING)]:
        (D/f'{name}.mmd').write_text(text)
    labels=[('RAW','日线 · 分钟 · 公司公告'),('CLEAN','统一证券标识、单位与交易日历'),('ACTION','核验公司行动，构造因果复权价'),
        ('FACTOR','日线计算279列候选因子'),('FOUR','本方案取四个价格风险因子'),('RANK','当日RankX：偏好低风险、低β'),
        ('WEIGHT','五袖滚动 · 风险与成本优化'),('EXEC','下一交易日执行：容量、税费与冲击'),('NAV','原价权益账本 → 收盘净值与回撤')]
    nodes=[(key,label,40+(k%3)*375,40+(k//3)*160,335,90) for k,(key,label) in enumerate(labels)]
    drawio('workflow',nodes,[(labels[k][0],labels[k+1][0]) for k in range(8)])
    nodes=[('X','t日收盘后：因子 → 评分与目标权重',350,20,430,70),
        ('C1','close：t+1日14:50–14:55建仓',35,145,330,80),('C2','持有五个交易区间',405,145,330,80),('C6','t+6日同一尾盘窗口退出或续持',775,145,330,80),
        ('O1','open：t+1日按官方开盘价基准建仓',35,305,330,80),('O2','持有五个交易区间',405,305,330,80),('O6','t+6日开盘退出或续持',775,305,330,80),
        ('Y','t+7日：标签保守成熟',350,465,430,70),('TRAIN','成熟日期早于切分日，才能进入训练',350,585,430,70)]
    drawio('timing',nodes,[('X','C1'),('X','O1'),('C1','C2'),('C2','C6'),('O1','O2'),('O2','O6'),('C6','Y'),('O6','Y'),('Y','TRAIN')])


def samples():
    daily=ROOT/'data/a_share_full/daily/year=2024/data.parquet'
    row=pd.read_parquet(daily,filters=[('instrument_id','=','sh.600519'),('trade_date','=','2024-06-19')])
    require(len(row)==1,'Ambiguous daily sample')
    base=ROOT/'data/processed/a_share_research_20060104_20261125_v1/five_minute'
    index=pd.read_parquet(base/'security_days.parquet',filters=[('instrument_id','=','sh.600519'),('trade_date','=',pd.Timestamp('2024-06-19'))])
    manifest=json.loads((base/'manifest.json').read_text())
    part=base/manifest['bar_partitions'][str(int(index.bar_partition.iloc[0]))]['path']
    frame=pd.read_parquet(part)
    fields=['security_id','instrument_id','trade_date','timestamp','open','high','low','close','shares','amount','quote_valid','trades_valid','input_bars']
    bar=frame.loc[pd.to_datetime(frame.timestamp).eq(pd.Timestamp('2024-06-19 14:55:00')),fields]
    require(len(bar)==1 and bar.shares.iloc[0]>0 and bar.trades_valid.iloc[0],'Invalid minute sample')
    require(bar.low.iloc[0]<=bar.amount.iloc[0]/bar.shares.iloc[0]<=bar.high.iloc[0],'Sample VWAP outside OHLC')
    result=dict(daily=json.loads(row.to_json(orient='records'))[0],minute=json.loads(bar.to_json(orient='records',date_format='iso'))[0],
        daily_schema={f.name:str(f.type) for f in pq.read_schema(daily)},
        minute_raw_schema={f.name:str(f.type) for f in pq.read_schema(part) if f.name in fields},
        files={str(p.relative_to(ROOT)):sha256(p) for p in [daily,part]},minute_vwap=float(bar.amount.iloc[0]/bar.shares.iloc[0]),
        cached_upstream_qfq_columns_excluded=True)
    (B/'schema_samples.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def plots():
    FIG.mkdir(parents=True,exist_ok=True);style()
    curves=pd.read_csv(ROOT/'data/processed/a_share_reader_report_v105/factor_group_curves.csv')
    colors=plt.get_cmap('viridis')(np.linspace(.12,.85,10))
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.0),sharey=True,layout='constrained')
    for ax,label in zip(axes,['close5d','open5d']):
        for k in range(1,11):
            g=curves.loc[curves.label.eq(label)&curves.bin.eq(k)]
            ax.plot(pd.to_datetime(g.date),g.nav,color=colors[k-1],lw=1.4 if k in [1,10] else 1,label=f'G{k}')
        ax.set_title(label+' · 2020–2024',loc='left',fontsize=11)
        ax.axhline(1,color='#B8C3CD',lw=.7,ls='--');ax.grid(axis='y',color='#E7ECF0',lw=.6)
        ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.set_xlabel('非重叠五日区间的退出日期')
        subset=curves.loc[curves.label.eq(label)]
        ax.set_xlim(pd.to_datetime(subset.date).min(),pd.to_datetime(subset.date).max())
    axes[0].legend(ncol=5,fontsize=8,loc='upper left',frameon=False)
    axes[0].set_ylabel('累计多空收益差指数（起点 = 1）')
    for ext in ['png','svg']:fig.savefig(FIG/f'factor_groups.{ext}',dpi=260,bbox_inches='tight')
    plt.close(fig)
    # Compact monochrome schedule: the row is a sleeve and the column a day.
    fig=plt.figure(figsize=(11.5,3.6),layout='constrained')
    gs=fig.add_gridspec(1,2,width_ratios=[1.15,1],wspace=.12)
    ax=fig.add_subplot(gs[0,0]);ax.set(xlim=(-.65,5),ylim=(5.1,-.65))
    for k in range(5):
        for j in range(5):
            active=k==j
            ax.add_patch(FancyBboxPatch((j+.04,k+.06),.90,.78,boxstyle='round,pad=.01,rounding_size=.045',
                facecolor=BLUE if active else '#F1F4F7',edgecolor='none'))
            ax.text(j+.49,k+.45,'更新' if active else '持有',ha='center',va='center',fontsize=9.5,color='white' if active else GRAY)
        ax.text(-.17,k+.45,f'袖{k+1}',ha='right',va='center',fontsize=10)
        ax.text(k+.49,-.18,f'第{k+1}日',ha='center',fontsize=10)
    ax.axis('off');ax.set_title('A  五袖轮换：每天更新一袖',loc='left',fontsize=11,pad=13)
    ax=fig.add_subplot(gs[0,1]);ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    ax.set_title('B  更新日的处理顺序',loc='left',fontsize=11,pad=13)
    entries=[('01','选股与保留','新持仓前200名；旧持仓前400名内保留'),
             ('02','计算目标权重','评分、风险、实际库存与买卖成本共同优化'),
             ('03','生成与执行订单','合并五袖目标；10%调整带；受容量约束'),
             ('04','更新实际账户','逐股、逐袖记持股、现金及应收权益')]
    for j,(num,title,subtitle) in enumerate(entries):
        y=.90-j*.235
        ax.text(.02,y,num,color=BLUE,fontsize=11,va='top')
        ax.text(.105,y,title,fontsize=10.5,va='top',color=INK)
        ax.text(.105,y-.075,subtitle,fontsize=9,va='top',color=GRAY)
        if j<3:ax.plot([.105,.98],[y-.15,y-.15],color='#E1E7ED',lw=.7)
    for ext in ['png','svg']:fig.savefig(FIG/f'portfolio.{ext}',dpi=260,bbox_inches='tight')
    plt.close(fig)


def main():
    B.mkdir(parents=True,exist_ok=True);diagrams();sample=samples();plots()
    # SVG/PNG diagram previews belong to the separate Mermaid-render receipt;
    # only pin the editable sources generated by this function here.
    files=[p for p in D.glob('*') if p.suffix in {'.mmd','.drawio'}]+list(FIG.glob('*'))
    receipt=dict(status='PASS',source_sha256=sha256(__file__),strategy_rerun=False,financial_metrics_unchanged=True,
        sample_receipt_sha256=sha256(B/'schema_samples.json'),
        files={str(p.relative_to(ROOT)):sha256(p) for p in files})
    (B/'asset_acceptance.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print('Editable nodes, schema examples, and two plot redesigns ready')


if __name__=='__main__':main()
