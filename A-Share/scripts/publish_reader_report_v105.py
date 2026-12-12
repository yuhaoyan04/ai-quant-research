"""Validate and seal a presentation-only successor to the audited V104 release.

Market data, fitted models, predictions and physical accounts are immutable.
Additional factor curves are descriptive aggregates of the existing V82 labels.
"""
from __future__ import annotations
import json
from pathlib import Path
import re
import shutil
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files,source_migrations

B=ROOT/'data/processed/a_share_reader_report_v105'
PARENT=ROOT/'data/processed/a_share_publication_v104/delivery_release.json'
ALIASES=('PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html')


def validate():
    parent=json.loads(PARENT.read_text())
    for live,archived in parent['publication'].items():
        require(sha256(ROOT/archived)==parent['files'][live],'Parent archive changed: '+live)
    figures=json.loads((B/'figure_acceptance.json').read_text())
    require(figures['financial_metrics_unchanged'] and not figures['strategy_rerun'] and not figures['model_refit'],'Not a presentation-only change')
    require(figures['source_sha256']==sha256(ROOT/'scripts/build_reader_figures_v105.py'),'Figure source changed')
    verify_files(ROOT,figures['figures'])
    for row in figures['strategy'].values():
        require(sha256(ROOT/row['path'])==row['sha256'],'Underlying account changed')
    old_config=yaml.safe_load((ROOT/parent['publication']['config/current_research.yaml']).read_text())
    config=yaml.safe_load((ROOT/'config/current_research.yaml').read_text())
    permitted={'version','active_research_entry','active_evaluation_entry','delivery_release',
        'report_evidence','report_publisher','report_renderer'}
    require(set(config)==set(old_config),'Config keys changed')
    require(all(config[k]==v for k,v in old_config.items() if k not in permitted),'Economic configuration changed')
    require(not config['strategy_promoted'] and not config['production_approved'],'Research classification changed')
    text=(ROOT/'PROJECT.md').read_text();html=(ROOT/'docs/PROJECT.html').read_text()
    for forbidden in ['公开代码版','本地归档','原冻结','0.859','0.743',r'\operatorname','The following macros are not allowed']:
        require(forbidden not in text and forbidden not in html,'Stale report text: '+forbidden)
    require('开发评估期' in text and '1.083/1.073' in text,'Reported evaluation scope changed')
    require(len(re.findall(r'^\*图 \d+　',text,re.M))==6,'Expected six captioned figures')
    render=json.loads((B/'render_validation.json').read_text())
    require(render['katex_errors']==0 and render['figures']==6 and render['tables']==5,'Render mismatch')
    require(render['source_sha256']==sha256(ROOT/'PROJECT.md') and render['html_sha256']==sha256(ROOT/'docs/PROJECT.html'),'Stale rendering')
    # Check independently against the old daily diagnostic at the same dates.
    intervals=pd.read_csv(B/'factor_group_intervals.csv')
    previous=pd.read_csv(ROOT/'data/processed/a_share_research_v82/factor_decile_daily.csv')
    merged=intervals.merge(previous,left_on=['label','bin','signal'],right_on=['label','bin','date'],validate='one_to_one')
    require(len(merged)==len(intervals),'Missing diagnostic comparison')
    error=float(np.max(abs(merged.conditional_spread-merged.conditional_gross_spread_5d)))
    require(error<1e-10,'Group curve differs from sealed group calculation')
    dates=pd.read_parquet(ROOT/'data/processed/a_share_research_v81/inputs/keys.parquet',columns=['trade_date']).trade_date.drop_duplicates().sort_values()
    sessions={str(pd.Timestamp(d).date()):i for i,d in enumerate(dates)}
    for _,g in intervals.groupby(['label','bin']):
        g=g.sort_values('signal')
        require(all(sessions[e]-sessions[s]==1 and sessions[x]-sessions[e]==5 for s,e,x in zip(g.signal,g.entry,g.exit)),'Endpoint lag mismatch')
        require(all(pd.to_datetime(g.entry.iloc[1:]).to_numpy()>=pd.to_datetime(g.exit.iloc[:-1]).to_numpy()),'Overlapping five-day compounding')
    curves=pd.read_csv(B/'factor_group_curves.csv')
    for (label,k),g in intervals.groupby(['label','bin']):
        expected=np.r_[1,np.cumprod(1+g.sort_values('signal').conditional_spread.to_numpy())]
        actual=curves.loc[curves.label.eq(label)&curves.bin.eq(k)].sort_values('date').nav.to_numpy()
        require(np.allclose(expected,actual,rtol=1e-12,atol=1e-12),'Curve accumulation mismatch')
    result=dict(status='PASS',parent_sha256=sha256(PARENT),strategy_rerun=False,model_refit=False,
        economic_configuration_unchanged=True,diagnostic_maximum_error=error,
        diagnostic_nonoverlapping_intervals=len(intervals),formulas=render['formulas'],inline_formulas=render['inline_formulas'],
        figures=render['figures'],tables=render['tables'],katex_errors=0,
        old_publication_archived=True,presentation_only=True)
    (B/'publication_acceptance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return parent,result


def main():
    require(not (B/'delivery_release.json').exists(),'Reader release already sealed')
    parent,result=validate()
    # Preserve the complete inherited graph, checking historical document aliases
    # through their immutable archive. Research artifacts are never redirected.
    moves=source_migrations(ROOT)
    files={moves.get((n,h),n):h for n,h in parent['files'].items() if n not in parent['publication']}
    files[str(PARENT.relative_to(ROOT))]=sha256(PARENT)
    publication={}
    def add(path):
        n=str(path.relative_to(ROOT));h=sha256(path)
        require(n not in files or files[n]==h,'Inherited artifact modified: '+n)
        files[n]=h
    for live in ALIASES:
        archive=B/'publication'/live;archive.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/live,archive);publication[live]=str(archive.relative_to(ROOT));add(ROOT/live)
    for path in (ROOT/'docs/figures/reader_v105').glob('*'):add(path)
    for name in ['build_reader_figures_v105.py','publish_reader_report_v105.py','verify_reader_report_v105.py',
                 'export_reader_report_v105.py','render_reader_report_v105.js']:
        add(ROOT/'scripts'/name)
    for name in ['scripts/run_current_research.py','src/quant_research/strict_integrity.py',
                 'config/source_migrations_v105.yaml','tests/test_reader_entry_v105.py']:
        add(ROOT/name)
    for path in (ROOT/'scripts/legacy/v104').glob('*.py'):add(path)
    for path in B.rglob('*'):
        if path.is_file() and path.name!='delivery_release.json':add(path)
    delta={n:h for n,h in files.items() if parent['files'].get(n)!=h}
    checked=verify_files(ROOT,delta)
    release=dict(status='AUDITED_READER_PRESENTATION',files=files,publication=publication,
        parent_sha256=sha256(PARENT),economic_status=parent['economic_status'],
        development_goal_reached=False,strategy_promoted=False,production_approved=False,
        pristine_independent_validation=False,data_models_forecasts_accounts_unchanged=True,
        changes=['Concise reader report','Portable LaTeX','Six redesigned figures',
                 'Nonoverlapping conditional factor-group curves from existing research labels'],
        delta_files=delta,verification=dict(changed_and_new=checked,parent_graph_inherited=True))
    (B/'delivery_release.json').write_text(json.dumps(release,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
