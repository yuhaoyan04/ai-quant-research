"""Display-only X-QA figures from sealed aggregate CSV; no rawX/Y or outcome access."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from index_paths import ENHANCEMENT

SOURCE=ENHANCEMENT/'analysis/csi1000-research-v2-feature-quality-20261211-v1'
OUT=ENHANCEMENT/'analysis/csi1000-research-v2-feature-quality-figures-20261211-v1'
PIN='e06b7df1231e73bb0fdbc6dc1cc91f5f8fad380547f927eee00aef39e784b19c'
ORDER=['Legacy18','DailyOHLC','TrendPosition','Activity','Distribution','Dependence']
LABELS=['Legacy18 (18)','Daily OHLC (7)','Trend / position (15)','Activity (21)','Distribution (6)','Dependence (6)']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def render():
    assert sha(SOURCE/'manifest.json')==PIN
    mf=json.loads((SOURCE/'manifest.json').read_text())
    for name in ['raw_coverage.csv','family_correlation.png']:assert sha(SOURCE/name)==mf['files_sha256'][name]
    if OUT.exists():raise FileExistsError('Immutable display destination exists')
    OUT.mkdir(parents=True)
    coverage=pd.read_csv(SOURCE/'raw_coverage.csv')
    summary=coverage.groupby('family')[['finite','eligible']].sum().reindex(ORDER)
    pooled=summary.finite/summary.eligible;pos=np.arange(6)
    fig=Figure(figsize=(10.7,6.7),layout='constrained');FigureCanvasAgg(fig);ax=fig.subplots()
    ax.barh(pos,pooled*100,color='#167d8d',height=.54,label='2016–2019 pooled raw-finite coverage')
    for year,color in zip([2016,2017,2018,2019],['#b16518','#735aa2','#3078a8','#506864']):
        x=coverage.loc[coverage.year.eq(year)].groupby('family')[['finite','eligible']].sum().reindex(ORDER)
        ax.scatter(x.finite/x.eligible*100,pos,s=31,color=color,label=str(year),zorder=3)
    # A fixed right-hand text lane avoids covering any year-specific evidence.
    for i,v in enumerate(pooled):ax.text(111.5,i,f'{v:.1%}',ha='right',va='center',fontweight='bold',color='#103d47')
    ax.set_xlim(0,113);ax.set_xticks([0,20,40,60,80,100]);ax.set_yticks(pos,LABELS);ax.invert_yaxis()
    ax.set_title('Input coverage before neutral-zero encoding\nPublic coverage receipts only / no Y screening',fontsize=14,pad=14)
    ax.set_xlabel('Raw finite observations / eligible feature slots (%)');ax.grid(axis='x',alpha=.17);ax.set_axisbelow(True)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=9,ncol=3)
    fig.savefig(OUT/'family_coverage.png',dpi=180)
    shutil.copyfile(SOURCE/'family_correlation.png',OUT/'family_correlation.png')
    (OUT/'CAPTIONS.md').write_text('# Pure-X quality figures\n\nFigure1:2016–2019 eligible encoded-rankX only. Six prespecified groups; within-group mean absolute Pearson correlation excludes self. Missing-neutral zeros remain in model inputs, so this is not raw factor correlation, returnIC or proof of independent alpha.\n\nFigure2: raw finite input slots divided by eligible slots, pooled with observation weights; points preserve each year. Missing rates come only from public coverage receipts, not encoded-zero counts. Separate right-hand labels fix a display overlap; source coefficients/CSV and original figures remain untouched.\n')
    (OUT/'manifest.json').write_text(json.dumps(dict(display_only=True,source_manifest_sha256=PIN,source_code_sha256=sha(Path(__file__)),
        source_raw_coverage_sha256=sha(SOURCE/'raw_coverage.csv'),financial_or_X_values_changed=False,labels_read=False,strategy_outcomes_computed=False,
        files_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}),indent=2)+'\n')
def check():
    m=json.loads((OUT/'manifest.json').read_text());assert sha(SOURCE/'manifest.json')==m['source_manifest_sha256']
    for name,h in m['files_sha256'].items():assert sha(OUT/name)==h
    assert sha(SOURCE/'raw_coverage.csv')==m['source_raw_coverage_sha256']
    print('Display-only check PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args();(check if a.check else render)()
