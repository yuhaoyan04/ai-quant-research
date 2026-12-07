"""Validate/render the concise current strategy; never append experiments.

Reads only accepted research results and already-published reserved-period
aggregates. It does not fit, replay, or newly evaluate reserved-period data.
"""
import json,os,re,subprocess
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

BASE=ROOT/'data/processed/a_share_account_risk_v74'


def main():
    if (BASE/'delivery_release.json').exists():
        raise RuntimeError('Publication is sealed. Use run_account_risk_v74.py --phase audit; new edits require a new version.')
    current=yaml.safe_load((ROOT/'config/current_research.yaml').read_text())
    frozen=yaml.safe_load((ROOT/'config/final_holdout_v66.yaml').read_text())
    chosen=current['selected_strategy'];policy=current['report_policy']
    assert chosen['status']=='unchanged_frozen_long_recipe' and not chosen['new_research_variants_adopted']
    assert chosen['long_recipe']==frozen['long_recipe'] and chosen['models']==current['models']==['rf','extratrees']
    assert chosen['x']=='rank' and chosen['y']=='median' and chosen['cost_reference']=='old_target'
    assert current['capital_cny']==frozen['capital_cny_per_account']==100000000
    assert not current['market_head_controls_gross_exposure'] and not current['holdout']['outcome_evaluation_enabled']
    snapshot=Path(json.loads((BASE/'active_snapshot.json').read_text())['path'])
    accepted=json.loads((snapshot/'analysis/acceptance.json').read_text())
    assert accepted['accounts']==50 and accepted['all_audited'] and not accepted['holdout_accessed']
    assert len(accepted['exact_control_checks'])==20 and accepted['max_control_nav_error']==0
    for name,sha in accepted['files'].items():assert digest(snapshot/'analysis'/name)==sha,name
    gate=json.loads((snapshot/'analysis/gate.json').read_text())
    assert not gate['research_candidates'] and not gate['production_promoted'] and not gate['holdout_retested']
    text=(ROOT/'PROJECT.md').read_text();lines=len(text.splitlines())
    assert lines<=policy['max_lines']==240 and len(text)<=policy['max_characters']==15000
    assert policy['scope']=='current_accepted_strategy_only' and not policy['append_experiment_sections']
    assert re.findall(r'^## (\d+)\.',text,re.M)==list(map(str,range(1,7)))
    assert not re.search(r'^## .*?(第.*轮|实验日志|迭代记录)',text,re.M)
    # Validate the current strategy's five-window table against reproduced controls.
    stats=pd.read_csv(snapshot/'analysis/summary.csv')
    for label in ('close5d','open5d'):
        row=stats.loc[stats.label.eq(label)&stats.variant.eq('control')].iloc[0]
        for metric,fmt in [('sharpe','.3f'),('cagr','.2%'),('max_drawdown','.2%')]:
            assert format(row[metric+'_median'],fmt) in text,(label,metric)
    # Only the four frozen aggregate rows are read; no new prices/returns.
    reserved=ROOT/'data/processed/a_share_final_holdout_v66'
    seal=json.loads((reserved/'delivery_release.json').read_text())
    files=[name for name in seal['files'] if name.endswith('/analysis/accounts.csv') and 'a_share_final_holdout_v66/' in name]
    assert len(files)==1;csv=ROOT/files[0];assert digest(csv)==seal['files'][files[0]]
    final=pd.read_csv(csv)
    assert len(final)==4
    for _,row in final.iterrows():
        assert f'{row.sharpe:.3f}' in text and f'{row.cagr:.2%}' in text
        assert f'{row.calmar:.3f}' in text and f'{row.max_drawdown:.2%}' in text
    from draw_final_strategy_v74 import main as draw
    draw()
    subprocess.run(['node',str(ROOT/'scripts/render_final_strategy_v74.js'),
        os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
    rendered=json.loads((BASE/'render_validation.json').read_text())
    assert rendered['katex_errors']==0 and rendered['source_sha256']==digest(ROOT/'PROJECT.md')
    assert rendered['tables']==6 and rendered['figures']==3
    previous=ROOT/'data/processed/a_share_forest_objective_v73/publication/PROJECT.md'
    write_json(BASE/'publication_evidence.json',dict(
        report_sha256=digest(ROOT/'PROJECT.md'),html_sha256=digest(ROOT/'docs/PROJECT.html'),
        source_sha256=digest(__file__),previous_report_archive=str(previous.relative_to(ROOT)),
        previous_report_sha256=digest(previous),previous_lines=len(previous.read_text().splitlines()),
        current_lines=lines,current_characters=len(text),current_tables=6,current_figures=3,
        research_accounts=50,new_fits=0,new_holdout_evaluations=0,
        original_reserved_aggregate_sha256=digest(csv),frozen_strategy_changed=False,
        research_acceptance_sha256=digest(snapshot/'analysis/acceptance.json'),
        current_config_sha256=digest(ROOT/'config/current_research.yaml'),
        only_accepted_strategy_in_main_report=True,experiments_appended=False))
    print(f'Current strategy only: {lines} lines, six sections; 50 new accounts archived, frozen results unchanged.')


if __name__=='__main__':main()
