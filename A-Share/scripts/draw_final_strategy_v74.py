"""Draw the accepted long-only workflow, without adding experimental branches."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from quant_research.ingest import ROOT


def main():
    font=Path('/tmp/quant-report-font.otf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,ax=plt.subplots(figsize=(13,6.2),layout='constrained');ax.set(xlim=(0,3),ylim=(0,2));ax.axis('off')
    boxes=[(.04,1.12,'① 免费档案与真实行动','日线＋五分钟＋点时状态\n公告核验股息、送转、配股'),
           (1.04,1.12,'② 收盘后生成预测','61因子 → 当日填补 → RankX\nRF/ET → 排名＋质量/低风险评分'),
           (2.04,1.12,'③ 下一交易日生成目标','1亿元，99%股票预算\n五袖滚动＋成员/股数缓冲'),
           (2.04,.12,'④ 实际成交','开盘 / 14:50–14:55\n历史费用、容量、滑点、部分成交'),
           (1.04,.12,'⑤ 原价权益账本','实际股数、现金、应收与锁定股\n股息/送转只记一次'),
           (.04,.12,'⑥ 每日正式收盘净值','逐袖、逐股损益汇总\nSharpe / CAGR / Calmar')]
    for x,y,title,body in boxes:
        ax.add_patch(FancyBboxPatch((x,y),.88,.7,boxstyle='round,pad=0.015',facecolor='#edf4f7',edgecolor='#5e8ba0'))
        ax.text(x+.44,y+.54,title,ha='center',va='center',fontsize=12,color='#174c6e')
        ax.text(x+.44,y+.27,body,ha='center',va='center',fontsize=10.5,linespacing=1.7)
    for start,end in [((.95,1.47),(1.01,1.47)),((1.95,1.47),(2.01,1.47)),
                      ((2.48,1.08),(2.48,.86)),((2.01,.47),(1.95,.47)),((1.01,.47),(.95,.47))]:
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',lw=2,color='#41758a'))
    ax.annotate('原价与实际权益独立入账',xy=(1.48,.86),xytext=(.48,1.01),ha='center',fontsize=9,color='#a06d27',
                arrowprops=dict(arrowstyle='->',linestyle='--',color='#a06d27'))
    fig.suptitle('因子 t 收盘后可得 → t+1 成交；标签到 t+6，保守 t+7 成熟',fontsize=13,color='#344c5c')
    folder=ROOT/'docs/figures/final_strategy_v74';folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/'workflow.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
