"""Reader-facing figures from audited observations; never retrain or select a strategy.

The factor diagnostic is a non-overlapping, conditional five-day gross index.
It is deliberately separate from the actual-inventory strategy NAV.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256

B = ROOT / "data/processed/a_share_reader_report_v105"
FIG = ROOT / "docs/figures/reader_v105"
DEV = ROOT / "data/processed/a_share_strategy_development_v101"
F = ROOT / "data/processed/a_share_research_v82"
P = ROOT / "data/processed/a_share_research_v81"
INK, BLUE, TEAL, GOLD, GRAY = "#263745", "#245C89", "#24867A", "#C58435", "#7C8792"


def style():
    fonts = [Path("/tmp/quant-report-font.otf"),
             Path.home()/".local/share/fonts/index-review/NotoSansCJKsc-Regular.otf",
             Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
    font = next((p for p in fonts if p.exists()), None)
    if font:
        font_manager.fontManager.addfont(str(font))
        family = font_manager.FontProperties(fname=str(font)).get_name()
    else:
        family = "Noto Sans CJK SC"
    plt.rcParams.update({"font.family": [family, "DejaVu Sans"], "font.size": 10,
        "axes.labelsize": 10, "axes.titlesize": 12, "axes.titleweight": "normal",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#C5CED6", "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": GRAY, "ytick.color": GRAY, "axes.unicode_minus": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "path", "mathtext.fontset": "stix"})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG/f"{name}.png", dpi=260, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG/f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, title, subtitle, number=None, color=BLUE):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor="#F7F9FB",edgecolor="#D7E1E9",linewidth=1))
    ax.plot([x+.025,x+.025],[y+.12,y+h-.12],color=color,lw=3,solid_capstyle="round")
    prefix = f"{number:02d}  " if number is not None else ""
    ax.text(x+.06,y+h*.65,prefix+title,fontsize=11,color=color,va="center",weight="normal")
    ax.text(x+.06,y+h*.30,subtitle,fontsize=9,color=INK,va="center",linespacing=1.6)


def arrow(ax, x1, y1, x2, y2, color=GRAY, **kw):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=12,
        linewidth=1.2,color=color,**kw))


def workflow():
    fig,ax=plt.subplots(figsize=(12,5.3));ax.set(xlim=(0,12),ylim=(0,5.3));ax.axis("off")
    ax.text(.12,5.05,"从历史点时数据到实际账户",fontsize=16,weight="normal",color=INK)
    stages=[("原始行情","日线 + 五分钟线\n稳定证券标识 / 交易日历"),
            ("公司行动与因子","公告核验 / 同日统一复权\n279列因子库 → 本方案用4列"),
            ("横截面风险评分","RankX：三类波动率 + β\n低风险、低β股票优先"),
            ("组合优化","预期效用 − 风险 − 调仓成本\n只多 / 五袖 / 缓冲带"),
            ("交易与权益记账","容量 / 涨跌停 / 历史税费\n原价 + 股数 + 现金权益"),
            ("收盘净值与检验","逐日持仓估值与守恒检查\nSharpe / CAGR / 回撤")]
    for k,(title,subtitle) in enumerate(stages):
        row,col=divmod(k,3);x=.12+col*4;y=3.25 if row==0 else .5
        box(ax,x,y,3.5,1.23,title,subtitle,k+1,color=BLUE if row==0 else TEAL)
        if col<2:arrow(ax,x+3.56,y+.62,x+3.95,y+.62)
    # Explicit row-wrap connector: arrow enters step04 from its left.
    ax.plot([11.72,11.72,-.01,-.01],[3.88,2.45,2.45,1.12],color=GRAY,lw=1.1,clip_on=False)
    arrow(ax,-.01,1.12,.09,1.12)
    ax.text(5.9,2.63,"收盘后形成信号  →  下一交易日执行",ha="center",fontsize=10,color=GRAY)
    ax.text(.15,.12,"预测模型研究：279列因子 → 成熟标签 → 训练与对照；当前展示方案不依赖预测模型。",fontsize=9,color=GRAY)
    save(fig,"workflow")


def prices():
    m=pd.read_parquet(P/"adjusted_prices_20241231.parquet",filters=[("security_id","=","sh.600519")])
    m=m.sort_values("trade_date").reset_index(drop=True)
    require(m.trade_date.min().year==2006 and m.trade_date.max().year==2024,"Moutai date boundary")
    require(m.qfq_segment_start_session.nunique()==1,"Do not connect unexplained segments")
    ev=pd.read_parquet(ROOT/"data/a_share_full/adjustment_events.parquet",
        columns=["instrument_id","effective_date","backward_adjustment_factor"],
        filters=[("instrument_id","=","sh.600519"),("effective_date","<","2025-01-01")])
    ev.effective_date=pd.to_datetime(ev.effective_date).astype("datetime64[ns]")
    v=pd.merge_asof(m[["trade_date","close"]],ev.sort_values("effective_date"),
        left_on="trade_date",right_on="effective_date",direction="backward")
    vendor=v.close*v.backward_adjustment_factor/v.backward_adjustment_factor.iloc[-1]
    require(np.isclose(m.adjusted_close.iloc[-1],m.close.iloc[-1]),"End anchor mismatch")
    require(np.allclose(m.causal_close/m.causal_close.iloc[0],m.adjusted_close/m.adjusted_close.iloc[0]),"Anchor changes returns")
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
    a=axes[0]
    a.plot(m.trade_date,m.close,color=GRAY,lw=1.0,label="未复权收盘价",alpha=.85)
    a.plot(m.trade_date,vendor,color=GOLD,lw=1.8,label="供应商前复权",alpha=.8)
    a.plot(m.trade_date,m.adjusted_close,color=BLUE,lw=1.1,ls=(0,(4,2)),label="行动核验后前复权")
    a.set(title="A  固定期末价格：历史价格向下调整",ylabel="价格（元 / 股，对数轴）",yscale="log")
    a.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:,.0f}"))
    a.legend(frameon=False,fontsize=8.5,loc="upper left")
    a.annotate(f"共同终点：{m.close.iloc[-1]:,.0f}元",xy=(m.trade_date.iloc[-1],m.close.iloc[-1]),
        xytext=(-100,-28),textcoords="offset points",color=BLUE,fontsize=9,
        arrowprops=dict(arrowstyle="-",color=BLUE,lw=.8))
    a=axes[1]
    raw=m.close/m.close.iloc[0];adj=m.adjusted_close/m.adjusted_close.iloc[0]
    a.plot(m.trade_date,raw,color=GRAY,lw=1.2,label="原价归一：未补偿公司行动")
    a.plot(m.trade_date,adj,color=TEAL,lw=1.4,label="复权归一：消除公司行动断点")
    a.set(title="B  固定起点为1：复权累计涨幅更大",ylabel="累计价格指数（起点 = 1，对数轴）",yscale="log")
    a.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}"))
    a.legend(frameon=False,fontsize=8.5,loc="upper left")
    a.text(.98,.08,f"期末  {adj.iloc[-1]:.1f}倍 / {raw.iloc[-1]:.1f}倍",transform=a.transAxes,ha="right",color=TEAL,fontsize=10)
    for a in axes:
        a.grid(axis="y",color="#E6EBF0",lw=.6)
        a.xaxis.set_major_locator(mdates.YearLocator(4));a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig,"prices")
    return dict(first=str(m.trade_date.iloc[0].date()),last=str(m.trade_date.iloc[-1].date()),
        first_raw=float(m.close.iloc[0]),first_adjusted=float(m.adjusted_close.iloc[0]),last_price=float(m.close.iloc[-1]),
        raw_multiple=float(raw.iloc[-1]),adjusted_multiple=float(adj.iloc[-1]),
        price_source_sha256=sha256(P/"adjusted_prices_20241231.parquet"),
        vendor_factor_source_sha256=sha256(ROOT/"data/a_share_full/adjustment_events.parquet"))


def factor_curves():
    """Non-overlapping endpoint index, not compounding overlapping 5d labels.

    Membership/sign and ADV selection are identical to the sealed V82 diagnostic.
    Constituent selection precedes the outcome mask. Group conditional means
    retain the diagnostic's explicit missing-endpoint conditioning. The figure
    is not the actual-inventory account, nor a daily marked five-sleeve NAV.
    """
    from train_modular_v82 import context
    c=context()
    membership=pd.read_csv(F/"factor_decile_membership.csv")
    days=pd.DatetimeIndex(c["day_dates"])
    # A single fixed, unselected phase of the trading calendar; no overlap.
    signal_positions=np.flatnonzero((days>=pd.Timestamp("2020-01-01"))&(days<pd.Timestamp("2025-01-01")))[::5]
    records=[];covers=[]
    adv=c["names"].index("amount_mean_20d")
    with threadpool_limits(limits=2):
        for label in ["close5d","open5d"]:
            w=np.zeros((len(c["names"]),10))
            for k,g in membership.loc[membership.label.eq(label)].groupby("bin"):
                w[[c["names"].index(n) for n in g.factor],int(k)-1]=np.sign(g.training_ic)/len(g)
            wealth=np.ones(10)
            records.extend(dict(label=label,bin=k+1,date=str(days[signal_positions[0]+1].date()),nav=1.) for k in range(10))
            for pos in signal_positions:
                # Full five-day endpoint must lie in the research period.
                if pos+6>=len(days):continue
                s=c["slices"][pos]
                liquid=np.asarray(c["x"]["raw"][s,adv])>=5e7
                ids=c["keys"].security_id.iloc[s].to_numpy()[liquid]
                score=c["x"]["rank"][s][liquid].astype(float)@w
                y=c["y"][label][s,0][liquid]
                for k in range(10):
                    order=np.lexsort((ids,-score[:,k]));n=max(1,int(len(y)*.1))
                    top,bottom=order[:n],order[-n:]
                    good_top=np.isfinite(y[top]);good_bottom=np.isfinite(y[bottom])
                    require(good_top.any() and good_bottom.any(),"Empty conditional diagnostic leg")
                    spread=float(y[top][good_top].mean()-y[bottom][good_bottom].mean())
                    require(spread>-1,"Invalid index return")
                    wealth[k]*=1+spread
                    records.append(dict(label=label,bin=k+1,date=str(days[pos+6].date()),nav=float(wealth[k])))
                    covers.append(dict(label=label,bin=k+1,signal=str(days[pos].date()),
                        entry=str(days[pos+1].date()),exit=str(days[pos+6].date()),
                        top_coverage=float(good_top.mean()),bottom_coverage=float(good_bottom.mean()),
                        conditional_spread=spread))
    out=pd.DataFrame(records);out.to_csv(B/"factor_group_curves.csv",index=False)
    cover=pd.DataFrame(covers);cover.to_csv(B/"factor_group_intervals.csv",index=False)
    colors=plt.get_cmap("viridis")(np.linspace(.12,.92,10))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True,layout="constrained")
    from scipy.stats import spearmanr
    summaries=[]
    for ax,label in zip(axes,["close5d","open5d"]):
        ending=[]
        for k in range(1,11):
            g=out.loc[out.label.eq(label)&out.bin.eq(k)]
            ax.plot(pd.to_datetime(g.date),g.nav,color=colors[k-1],lw=1.7 if k in [1,10] else 1.0,
                alpha=1 if k in [1,10] else .82,label=f"G{k}")
            ending.append(float(g.nav.iloc[-1]))
        rho=float(spearmanr(range(1,11),ending).statistic)
        summaries.append(dict(label=label,terminal_nav=ending,group_terminal_rank_correlation=rho))
        ax.set_title(f"{label}  |  组号与期末收益秩相关 = {rho:.2f}",loc="left",fontsize=10.5)
        ax.axhline(1,color="#ADB8C1",ls="--",lw=.7);ax.grid(axis="y",color="#E6EBF0",lw=.6)
        ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlabel("五日持仓的退出日期")
    axes[0].set_ylabel("条件多空毛收益指数（起点 = 1）")
    axes[0].legend(frameon=False,ncol=5,fontsize=8,loc="upper left")
    save(fig,"factor_groups")
    return dict(training_end_exclusive="2020-01-01",evaluation_end_exclusive="2025-01-01",
        factor_groups_sha256=sha256(F/"factor_decile_membership.csv"),
        non_overlapping=True,phase=0,conditional_observed_label_means=True,fees_included=False,
        actual_inventory_ledger=False,top_coverage_mean=float(cover.top_coverage.mean()),
        bottom_coverage_mean=float(cover.bottom_coverage.mean()),summary=summaries)


def timing():
    fig,ax=plt.subplots(figsize=(12,5.7));ax.set(xlim=(-1.2,7.7),ylim=(-.4,4.3));ax.axis("off")
    xs=[0,1,3.5,6,7];labels=["t","t+1","t+2 … t+5","t+6","t+7"]
    for x,label in zip(xs,labels):
        ax.text(x,4,label,ha="center",fontsize=12,color=INK)
        ax.plot([x,x],[-.02,3.72],color="#DFE6EC",lw=.7,zorder=0)
    for y,color,name,entry,exit in [(2.95,BLUE,"close5d","14:50–14:55\nVWAP成交","同一尾盘窗口\n退出 / 续持"),
                                  (1.35,TEAL,"open5d","官方开盘价\n+ 执行成本","第五个区间终点\n开盘退出 / 续持")]:
        ax.text(-1.1,y,name,fontsize=11,color=color,weight="normal",va="center")
        ax.scatter([0,1,6,7],[y]*4,s=[30,45,45,30],color=color,zorder=4)
        ax.text(0,y+.25,"收盘后\nX → 信号",ha="center",fontsize=9,color=color)
        ax.text(1,y-.28,entry,ha="center",va="top",fontsize=9)
        ax.text(6,y-.28,exit,ha="center",va="top",fontsize=9)
        ax.text(7,y+.25,"标签成熟\n可加入训练",ha="center",fontsize=9,color=color)
        arrow(ax,.05,y,.92,y,color);arrow(ax,1.08,y,5.92,y,color)
        ax.text(3.5,y+.16,"持有五个交易区间",ha="center",fontsize=10,color=color)
    ax.text(.1,.02,"收盘估值：旧库存承担昨收 → 成交；调整后库存承担成交 → 今收。",fontsize=10,color=INK)
    ax.text(.1,-.27,"close标签用14:55柱收盘；成交用窗口VWAP。open标签与执行均以官方开盘价为基准。",fontsize=9,color=GRAY)
    save(fig,"timing")


def portfolio():
    fig,ax=plt.subplots(figsize=(12,4.8));ax.set(xlim=(0,12),ylim=(0,4.8));ax.axis("off")
    ax.text(.12,4.5,"五袖轮换：每天处理一袖，按实际库存控制调仓成本",fontsize=15,weight="normal")
    for k in range(5):
        x=.25+k*2.35
        ax.add_patch(FancyBboxPatch((x,3.15),2.05,.86,boxstyle="round,pad=.015,rounding_size=.04",
            facecolor=BLUE if k==0 else "#F1F5F8",edgecolor=BLUE if k==0 else "#D6E1E9",linewidth=.9))
        ax.text(x+1.025,3.7,f"袖 {k+1}  ·  约20%资金",ha="center",color="white" if k==0 else INK,fontsize=10)
        ax.text(x+1.025,3.37,"今日更新" if k==0 else f"持有 / 独立记账",ha="center",color="white" if k==0 else GRAY,fontsize=9)
    box(ax,.25,1.45,3.35,1.05,"01  候选与缓冲","新持仓：前200名；旧持仓：前400名保留\nST / 停牌 / 退市 / 低流动性先筛除",color=BLUE)
    box(ax,4.2,1.45,3.35,1.05,"02  权重优化","评分收益 − 风险 − 买卖分向成本\n袖内个股≤3% · β目标≤0.65",color=TEAL)
    box(ax,8.15,1.45,3.35,1.05,"03  实际订单","五袖目标合并，再与真实库存比较\n10%调整带；执行后更新持股和现金",color=GOLD)
    arrow(ax,1.275,3.12,1.275,2.55,BLUE);arrow(ax,3.65,1.98,4.12,1.98);arrow(ax,7.6,1.98,8.07,1.98)
    ax.text(.3,.65,"目标组合",color=BLUE,fontsize=11)
    arrow(ax,1.35,.72,2.2,.72)
    ax.text(2.35,.65,"分钟成交约束",fontsize=10)
    arrow(ax,4.05,.72,4.8,.72)
    ax.text(4.95,.65,"实际持股 + 现金 + 应收权益",fontsize=10,color=TEAL)
    ax.text(.3,.15,"五袖不等于每天强制卖出全部到期股票；信号、缓冲带与未成交订单共同决定实际持有期。",fontsize=9,color=GRAY)
    save(fig,"portfolio")


def strategy():
    recipe=json.loads((DEV/"candidate_recipe.json").read_text())
    allmetrics=pd.read_csv(DEV/"all_trial_metrics.csv")
    selected=allmetrics.loc[allmetrics.group.eq(recipe["group"])&allmetrics.stage.eq("development")].copy()
    require(len(selected)==2,"Two execution clocks required")
    fig,axes=plt.subplots(3,1,figsize=(12,7.2),sharex=True,
        gridspec_kw={"height_ratios":[2.7,1,1],"hspace":.14},layout="constrained")
    sources={};curves=[]
    for label,color in [("close5d",BLUE),("open5d",TEAL)]:
        row=selected.loc[selected.label.eq(label)].iloc[0]
        path=ROOT/row.folder/"nav.parquet";n=pd.read_parquet(path)
        dates=pd.to_datetime(n.trade_date);nav=n.nav.to_numpy()/1e8
        drawdown=nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1
        axes[0].plot(dates,nav,color=color,lw=1.6,label=f"{label}  |  Sharpe {row.sharpe:.3f}")
        axes[1].plot(dates,drawdown,color=color,lw=1.1)
        axes[1].fill_between(dates,drawdown,0,color=color,alpha=.08)
        # The equity exposure includes actual holdings; infer from cash only if
        # the explicit gross column is unavailable, never substitute targets.
        if "gross_exposure" in n:
            gross=n.gross_exposure
        elif "gross" in n:
            gross=n.gross
        elif "stock_value" in n:
            gross=n.stock_value/n.nav
        elif "positions_value" in n:
            gross=n.positions_value/n.nav
        else:
            require("market_value" in n,"Actual equity exposure column missing")
            gross=n.market_value/n.nav
        axes[2].plot(dates,gross,color=color,lw=1.1)
        curves.extend(dict(label=label,date=str(d.date()),nav=float(v),drawdown=float(dd),gross=float(g))
                      for d,v,dd,g in zip(dates,nav,drawdown,gross))
        sources[label]={"path":str(path.relative_to(ROOT)),"sha256":sha256(path),"sharpe":float(row.sharpe)}
    axes[0].set(title="同一策略，两种执行时钟",ylabel="扣费净值（初始 = 1）")
    axes[0].legend(frameon=False,loc="upper left",ncol=2,fontsize=10)
    axes[0].axhline(1,color="#AEB9C3",ls="--",lw=.7)
    axes[1].set_ylabel("回撤");axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].set_ylabel("实际股票仓位");axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].set_ylim(0,1.08);axes[2].axhline(.99,color=GRAY,lw=.6,ls="--")
    axes[2].xaxis.set_major_locator(mdates.MonthLocator(interval=3));axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for a in axes:a.grid(axis="y",color="#E6EBF0",lw=.6)
    save(fig,"strategy")
    pd.DataFrame(curves).to_csv(B/"strategy_curves.csv",index=False)
    return sources


def main():
    B.mkdir(parents=True,exist_ok=True);style()
    workflow();p=prices();print("Price anchoring checked",flush=True)
    g=factor_curves();print("Factor group curves built",flush=True)
    timing();portfolio();s=strategy()
    receipt=dict(status="PASS",source_sha256=sha256(__file__),prices=p,factor_groups=g,strategy=s,
        strategy_rerun=False,model_refit=False,financial_metrics_unchanged=True,
        figures={str(x.relative_to(ROOT)):sha256(x) for x in sorted(FIG.glob("*"))})
    (B/"figure_acceptance.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
