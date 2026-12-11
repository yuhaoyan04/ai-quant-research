"""Complete-batch, public-only development figures; never reads partial outcomes.

This is separate from the sealed methods renderer. --build requires an explicit
root handoff with all three completed studies, their financial audits, the
independent statistical audit and authoritative aggregate CSV hashes. --contract
prints that interface without opening any outcome. Every new destination is
exclusive-create. No model/strategy/optimizer is run and no window is selected.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from index_paths import ENHANCEMENT

INDEX=ENHANCEMENT.parent
OUT=ENHANCEMENT/'analysis/csi1000-research-v2-result-figures-20261211-v1'
DASHBOARD=INDEX/'dashboard'
PASSIVE,OLD,C1,OWN='passive_weekly','hgb_mean_fast20','old_mean_horizon5','N1_ownrisk20'
ACTIVE=[OLD,C1,*[f'N{i}' for i in range(12)],OWN]
ALL=[PASSIVE,*ACTIVE]
GROUPS=[('Target / matched mask',['N1','N0','N2','N3']),('Features',['N2','N4']),
        ('Learner',['N4','N5']),('OOF / zero anchor',['N4','N6','N7','N8']),
        ('Prior / matched raw target',['N9','N11','N10']),('Risk only',['N1',OWN])]
LABELS={PASSIVE:'Same-execution passive',OLD:'v1 mean20',C1:'C1 | old alpha / H5',
    'N0':'N0 | matched raw HGB','N1':'N1 | native raw HGB','N2':'N2 | base residual HGB',
    'N3':'N3 | normalized residual','N4':'N4 | rich HGB','N5':'N5 | rich Ridge',
    'N6':'N6 | OOF simplex','N7':'N7 | OOF + zero','N8':'N8 | HGB shrink',
    'N9':'N9 | fixed analytic prior','N10':'N10 | OOF + prior','N11':'N11 | matched OOF',OWN:'N1 | own-risk20'}
COLORS={name:color for name,color in zip(ACTIVE,
    ['#445e67','#ac7133','#39869c','#087e83','#c37c37','#766a99','#278d67','#ae5369',
     '#4975a3','#8a6ca9','#ba8547','#528775','#967344','#4b6591','#b33d4a'],strict=True)}
QA=ENHANCEMENT/'analysis/csi1000-research-v2-feature-quality-figures-20261211-v1'
QA_PIN='4269dd71aa6f2f037e41f5f4c9965b5432eb5ce48b52ea88571e5d41e34bf2fa'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local(path):
    p=Path(path)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Use checkout-relative public Index paths')
    result=INDEX/p
    assert result.is_relative_to(INDEX)
    return result


def put(path,obj):
    with path.open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def contract():
    return dict(all_results_ready=True,development_only=True,first='2020-01-02',last='2024-12-31',
        accounts=ALL,studies=[dict(path='enhancement/analysis/'+name,manifest_sha256='EXACT_SHA') for name in [
            'csi1000-research-v2-portfolios-20261211-v1','csi1000-research-v2-prior-portfolios-20261211-v1',
            'csi1000-research-v2-ownrisk-portfolios-20261211-v1']],
        audits=[dict(path='enhancement/analysis/PACKAGE',manifest_sha256='EXACT_SHA',kind=kind)
                for kind in ['financial_primary','financial_prior','financial_ownrisk','statistics']],
        evaluation=dict(path='enhancement/analysis/csi1000-research-v2-complete-evaluation-20261211-v1',manifest_sha256='EXACT_SHA'),
        aggregates=dict(metrics=[dict(path='enhancement/analysis/EVALUATION/metrics.csv',sha256='EXACT_SHA')],
                        paired=[dict(path='enhancement/analysis/EVALUATION/'+name,sha256='EXACT_SHA') for name in ['paired.csv','matched_risk.csv']],
                        gates=dict(path='enhancement/analysis/EVALUATION/summary.json',sha256='EXACT_SHA',field='gates')),
        note='Root creates this handoff ONLY after all source studies, financial audits and independent statistical audit are complete. No partial or chosen-year rendering.')


def read_manifest(item):
    root=local(item['path']);assert sha(root/'manifest.json')==item['manifest_sha256']
    mf=json.loads((root/'manifest.json').read_text())
    assert mf.get('passed',True) is True
    for name,pin in mf['files_sha256'].items():
        assert Path(name).name==name and sha(root/name)==pin,name
    return root,mf


def read_csv(item):
    path=local(item['path']);assert path.suffix=='.csv' and sha(path)==item['sha256']
    return pd.read_csv(path,float_precision='round_trip')


def read_table(item):
    if Path(item['path']).suffix=='.csv':return read_csv(item)
    path=local(item['path']);assert path.suffix=='.json' and sha(path)==item['sha256']
    assert item['field']=='gates'
    return pd.DataFrame(json.loads(path.read_text())[item['field']])


def require_complete(handoff):
    assert handoff['all_results_ready'] is True and handoff['development_only'] is True
    assert (handoff['first'],handoff['last'])==('2020-01-02','2024-12-31')
    assert handoff['accounts']==ALL
    assert len(handoff['studies'])==3
    required=['financial_primary','financial_prior','financial_ownrisk','statistics']
    assert sorted(item['kind'] for item in handoff['audits'])==sorted(required)
    studies=[read_manifest(item) for item in handoff['studies']]
    evaluation,em=read_manifest(handoff['evaluation'])
    es=json.loads((evaluation/'summary.json').read_text())
    assert es['development_only'] and es['days']==1212 and es['accounts']==16 and es['new_accounts']==14
    assert es['independent_holdout_available'] is False
    assert es['source_manifest_sha256']=={p.name:item['manifest_sha256'] for (p,_),item in zip(studies,handoff['studies'],strict=True)}
    selected=handoff['aggregates']['metrics']+handoff['aggregates']['paired']+[handoff['aggregates']['gates']]
    for item in selected:
        file=local(item['path'])
        assert file.parent==evaluation and em['files_sha256'][file.name]==item['sha256']
    expected=[{'passive_weekly','hgb_mean_fast20','old_mean_horizon5',*[f'N{i}' for i in range(9)]},
              {'passive_weekly','hgb_mean_fast20','N9','N10','N11'},
              {'passive_weekly','hgb_mean_fast20','N1_ownrisk20'}]
    for (path,mf),arms in zip(studies,expected,strict=True):
        s=json.loads((path/'summary.json').read_text())
        assert s['passed'] and s['development_only'] and s['days']==1212 and s['decisions_per_account']==257
        assert set(s['arms'])==arms and len(s['private_parts_sha256'])==len(arms)*5
    audit_records=[]
    for item in handoff['audits']:
        path,mf=read_manifest(item)
        r=json.loads((path/'receipt.json').read_text());assert r['passed'] is True
        if item['kind'].startswith('financial'):
            i=required.index(item['kind'])
            assert r['study_manifest_sha256']==handoff['studies'][i]['manifest_sha256']
        else:
            assert r['evaluation_manifests_sha256'][evaluation.name]==handoff['evaluation']['manifest_sha256']
            for finance in handoff['audits']:
                if finance['kind'].startswith('financial'):
                    assert r['financial_audit_manifests_sha256'][Path(finance['path']).name]==finance['manifest_sha256']
        audit_records.append(dict(kind=item['kind'],manifest_sha256=item['manifest_sha256'],receipt=r))
    return studies,audit_records


def collect(studies,filename,key):
    frames=[];known={}
    for path,_ in studies:
        data=pd.read_csv(path/filename,float_precision='round_trip')
        for arm,g in data.groupby('strategy',sort=False):
            g=g.sort_values(key).reset_index(drop=True)
            if arm in known:pd.testing.assert_frame_equal(g,known[arm],check_exact=True)
            else:known[arm]=g;frames.append(g)
    return pd.concat(frames,ignore_index=True)


def clean_records(frame):
    # Preserve binary float round-trip; do not silently round public statistics
    # through pandas' shorter JSON floating-point formatter.
    return frame.astype(object).where(frame.notna(),None).to_dict('records')


def summarize_display(daily,decisions):
    """Fixed public accounting summaries; these are not new candidate backtests."""
    risks=[];bridges=[];quality=[]
    for arm in ACTIVE:
        d=daily.loc[daily.strategy.eq(arm)].sort_values('trade_date')
        q=decisions.loc[decisions.strategy.eq(arm)]
        assert len(d)==1212 and len(q)==257
        np.testing.assert_allclose(d.gross_active-d.incremental_cost,d.net_active,rtol=0,atol=1e-12)
        for span in [20,252]:
            path=d.net_active.rolling(span,min_periods=span).std(ddof=1)*np.sqrt(252)
            risks.append(dict(candidate=arm,window=span,nonmissing=int(path.notna().sum()),
                maximum=float(path.max()),above_008=int(path.gt(.008).sum())))
        fee_known=np.isfinite(q.expected_trade_cost_fraction)
        bridges.append(dict(candidate=arm,target_objective_score=float(q.target_alpha.mean()),
            postfill_objective_score=float(q.postfill_alpha.mean()),
            expected_cost_decisions=int(fee_known.sum()),
            expected_cost_per_decision=float(q.loc[fee_known,'expected_trade_cost_fraction'].mean()),
            actual_cost_per_decision=float(q.loc[fee_known,'filled_cost_fraction'].mean()),
            actual_cost_per_decision_all=float(q.filled_cost_fraction.mean()),
            annual_arithmetic_gross=float(252*d.gross_active.mean()),
            annual_arithmetic_incremental_cost=float(252*d.incremental_cost.mean()),
            annual_arithmetic_net=float(252*d.net_active.mean()),
            total_cost_cny=float(d.fees_cny.sum()),
            retain=int(q.status.str.endswith('_retain_actual').sum()),
            planned_used_te_mean=float(q.planned_forecast_te_used.mean()),
            planned_used_te_max=float(q.planned_forecast_te_used.max()),
            postfill_used_te_max=float(q.postfill_forecast_te_used.max()),
            **{field:float(q[field].sum()) for field in ['desired_cny','missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny','filled_cny']},
            **{field:int(q[field].sum()) for field in ['used_risk_breach','base_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']}))
        quality.append(dict(candidate=arm,missing_source_weight_max=float(d.missing_held_return_weight.max()),
            missing_source_positive_days=int(d.missing_held_return_weight.gt(0).sum()),outside_weight_max=float(d.outside_weight.max())))
    return pd.DataFrame(risks),pd.DataFrame(bridges),pd.DataFrame(quality)


def figure(rows=1,cols=1,size=(12,6)):
    fig=Figure(figsize=size,layout='constrained',facecolor='#fbfcf9');FigureCanvasAgg(fig)
    axes=fig.subplots(rows,cols,squeeze=False)
    for ax in axes.flat:
        ax.set_facecolor('#fbfcf9');ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.17);ax.set_axisbelow(True)
    return fig,axes


def time_axis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_xlim(pd.Timestamp('2019-12-31'),pd.Timestamp('2024-12-31'))


def render(daily,decisions,metrics,risks,bridges,out):
    by={name:g.sort_values('trade_date') for name,g in daily.groupby('strategy')}
    dates=pd.to_datetime(['2019-12-31',*by[PASSIVE].trade_date])
    passive=by[PASSIVE].nav.to_numpy()
    rel={arm:np.r_[0.,100*(by[arm].nav.to_numpy()/passive-1)] for arm in ACTIVE}
    fig,axes=figure(3,2,(14,12.5))
    for ax,(title,arms) in zip(axes.flat,GROUPS,strict=True):
        for arm in arms:ax.plot(dates,rel[arm],label=LABELS[arm],color=COLORS[arm],lw=1.7)
        ax.axhline(0,color='#607179',lw=.7);ax.set_title(title,loc='left',weight='bold')
        ax.set_ylabel('NAV / passive NAV - 1 (%)');time_axis(ax);ax.legend(fontsize=8,frameon=False)
    fig.suptitle('Development only | complete 2020–2024 mechanism paths',fontsize=18)
    fig.savefig(out/'v2_mechanisms.png',dpi=170)
    fig,axes=figure(3,2,(14,12.5))
    for ax,(title,arms) in zip(axes.flat,GROUPS,strict=True):
        ax.plot(dates,np.r_[100.,passive/1e9*100],label='Same-execution passive',color='#7b8789',lw=1.4)
        for arm in arms:
            ax.plot(dates,np.r_[100.,by[arm].nav.to_numpy()/1e9*100],label=LABELS[arm],color=COLORS[arm],lw=1.6)
        ax.set_title(title,loc='left',weight='bold');ax.set_ylabel('Total net NAV (base100)')
        time_axis(ax);ax.legend(fontsize=8,frameon=False)
    fig.suptitle('Total account NAV | same complete development period, after modeled fees',fontsize=17)
    fig.savefig(out/'v2_absolute_nav.png',dpi=170)
    fig,axes=figure(size=(12,4.7));ax=axes[0,0]
    for arm in [OLD,C1]:ax.plot(dates,rel[arm],label=LABELS[arm],color=COLORS[arm],lw=1.8)
    ax.set_title('Legacy alpha | soft holding-horizon control',loc='left',weight='bold')
    ax.set_ylabel('NAV / passive NAV - 1 (%)');time_axis(ax);ax.legend(frameon=False)
    fig.savefig(out/'v2_horizon.png',dpi=170)
    # Fixed account order, no best-candidate sort and no annual confidence intervals.
    full=metrics.loc[metrics.window.eq('full')].set_index('candidate').reindex(ACTIVE)
    fig,axes=figure(1,3,(15,8.3));y=np.arange(len(ACTIVE))
    for ax,(field,title,mult,reference) in zip(axes.flat,[('active_ir','Active IR',1,2),
            ('geometric_net_active','Geometric net active (%)',100,0),('realized_annual_te','Actual annual TE (%)',100,.8)],strict=True):
        ax.scatter(full[field]*mult,y,c=[COLORS[x] for x in ACTIVE],s=38,zorder=3)
        ax.axvline(reference,color='#a84945',ls='--',lw=1)
        ax.set_yticks(y,[LABELS[x] for x in ACTIVE] if ax is axes[0,0] else [])
        ax.invert_yaxis();ax.set_title(title,loc='left',weight='bold')
    fig.suptitle('All active accounts | full development points, not independent validation',fontsize=16)
    fig.savefig(out/'v2_all_accounts.png',dpi=170)
    b=bridges.set_index('candidate').reindex(ACTIVE)
    r=risks.loc[risks.window.eq(252)].set_index('candidate').reindex(ACTIVE)
    fig,axes=figure(2,2,(15,12))
    panels=[(b.planned_used_te_mean*100,'Mean planned forecast TE (%)',.64),
            (b.postfill_used_te_max*100,'Maximum postfill forecast TE (%)',.8),
            (full.realized_annual_te*100,'Full-period actual TE (%)',.8),
            (r.maximum*100,'Maximum complete 252-session actual TE (%)',.8)]
    for ax,(values,title,reference) in zip(axes.flat,panels,strict=True):
        ax.barh(y,values,color=[COLORS[x] for x in ACTIVE],height=.62)
        ax.set_yticks(y,[LABELS[x] for x in ACTIVE],fontsize=8);ax.invert_yaxis()
        ax.axvline(reference,color='#a84945',ls='--',lw=1);ax.set_title(title,loc='left',weight='bold')
    fig.suptitle('Risk definitions remain separate | all 2020–2024',fontsize=17)
    fig.savefig(out/'v2_risk.png',dpi=170)
    fig,axes=figure(2,2,(16,13))
    panels=[('target_objective_score','postfill_objective_score','Objective score x active | decision average (bp)',1e4),
            ('expected_cost_per_decision','actual_cost_per_decision','Expected / paid cost | decision average (bp)',1e4)]
    for ax,(first,second,title,mult) in zip(axes[0],panels,strict=True):
        ax.barh(y-.16,b[first]*mult,height=.3,color='#1c788a',label='Target / expected')
        ax.barh(y+.16,b[second]*mult,height=.3,color='#c58a42',label='Postfill / paid')
        ax.set_yticks(y,[LABELS[x] for x in ACTIVE],fontsize=8);ax.invert_yaxis()
        ax.set_title(title,loc='left',fontsize=11,weight='bold');ax.legend(fontsize=8,frameon=False)
    ax=axes[1,0]
    for shift,field,color,label in [(-.22,'annual_arithmetic_gross','#1c788a','Gross'),
                                  (0,'annual_arithmetic_incremental_cost','#b26d47','Incremental fees'),
                                  (.22,'annual_arithmetic_net','#567f59','Net')]:
        ax.barh(y+shift,b[field]*100,height=.2,color=color,label=label)
    ax.set_yticks(y,[LABELS[x] for x in ACTIVE],fontsize=8);ax.invert_yaxis()
    ax.set_title('Exact arithmetic bridge | 252 x daily mean (%)',loc='left',fontsize=11,weight='bold');ax.legend(fontsize=8,frameon=False)
    ax=axes[1,1];left=np.zeros(len(ACTIVE))
    parts=[('filled_cny','Filled','#1c788a'),('direction_blocked_cny','Direction','#c58a42'),
           ('capacity_blocked_cny','Capacity','#735b97'),('cash_blocked_cny','Cash','#ad5b58'),('missing_input_cny','Missing','#84928f')]
    for field,label,color in parts:
        value=np.divide(b[field].to_numpy(),b.desired_cny.to_numpy(),out=np.zeros(len(b)),where=b.desired_cny.to_numpy()>0)*100
        ax.barh(y,value,left=left,height=.62,color=color,label=label);left+=value
    ax.set_xlim(0,100.01);ax.set_yticks(y,[LABELS[x] for x in ACTIVE],fontsize=8);ax.invert_yaxis()
    ax.set_title('Intended-notional accounting (%) | not lost profit',loc='left',fontsize=11,weight='bold')
    ax.legend(fontsize=8,frameon=False,ncol=3)
    fig.suptitle('Forecast alignment, trading and net/gross accounting | no causal profit-loss claim',fontsize=16)
    fig.savefig(out/'v2_execution_bridge.png',dpi=170)
    return {arm:[float(v) for v in rel[arm]] for arm in ACTIVE}


CAPTIONS={
    'v2_absolute_nav.png':'开发期完整2020–2024的账户总净值，与主动净值比分开。各账户初始资金10亿元，以2019-12-31=100保留2020-01-02首日扣费；灰为固定同执行被动，其他按六组机制展示。总NAV和账户总Sharpe不能用主动IR替代；事后篮子/估值与日频成交代理限制仍在。',
    'v2_mechanisms.png':'完整2020–2024，不挑年份；所有曲线为扣费账户NAV/同执行被动NAV−1，以2019-12-31共同0点保留首日收益。六组预定机制对照，非新独立样本：alpha N0/N2、features N2/N4、learner N4/N5、ensemble N6/N7、prior N10/N11、risk N1/ownrisk；辅助父账户及负结果同时保留。ownrisk是在看到首轮开发风险问题后固定的一项风险假设。',
    'v2_horizon.png':'固定原启发式alpha，只改变软持有期协方差偏好；五日风险系数不把旧分数变成已校准预期收益。完整期曲线，非额外选窗。',
    'v2_all_accounts.png':'固定账户顺序保留全部主动账户，点为完整开发期描述；红线为IR2、净主动0和实际TE0.8%。主动IR不等于账户总收益Sharpe；不按最高开发值自动晋升。',
    'v2_risk.png':'计划预测TE、成交后预测TE、全期实际TE、完整252日实际TE峰值分别展示。0.64%计划预算与0.8%外层/实际参考不能混同；每账户252窗共961个，初期不足窗不填0。审计通过不代表无超线、缺源或实盘保证。',
    'v2_execution_bridge.png':'上左为目标/成交后alpha×active的逐决策平均数值（bp），旧mean/C1仍为启发式score单位，其余为裁剪/居中或残差五日标签预测，均非真实净收益保证；上右为同priorNAV口径、具有有限预测费用的相同决策样本上的预测/已扣成本，缺失预测不填0，样本数另存；实际全期扣费及retain另表保留。下左严格算术桥：252×mean(gross_active)−252×mean(incremental_cost)=252×mean(net_active)，不是几何年化超额且不是无成本策略回测。下右只是意向名义金额的成交/方向/容量/现金/缺输入分区，不估计“被约束吞掉”的因果利润。',
}


def build(ready,output,publish):
    handoff=json.loads(ready.read_text());studies,audits=require_complete(handoff)
    if output.exists():raise FileExistsError('Choose a fresh immutable result-figure destination')
    output.mkdir(parents=True)
    put(output/'attempt.json',dict(ready_sha256=sha(ready),source_sha256=sha(Path(__file__))))
    daily=collect(studies,'daily.csv',['trade_date']);decisions=collect(studies,'decisions.csv',['trade_date'])
    assert set(daily.strategy)==set(ALL) and len(daily)==len(ALL)*1212
    assert daily.trade_date.between('2020-01-02','2024-12-31').all()
    metrics=pd.concat([read_csv(item) for item in handoff['aggregates']['metrics']],ignore_index=True)
    metrics=metrics.drop_duplicates().reset_index(drop=True)
    assert not metrics.duplicated(['candidate','window']).any()
    assert set(metrics.candidate)==set(ACTIVE) and set(metrics.window)=={'full','2020','2021','2022','2023','2024'}
    assert len(metrics)==len(ACTIVE)*6
    paired=pd.concat([read_csv(item) for item in handoff['aggregates']['paired']],ignore_index=True)
    gates=read_table(handoff['aggregates']['gates'])
    published_daily=pd.read_csv(local(handoff['evaluation']['path'])/'daily.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(daily.sort_values(['trade_date','strategy']).reset_index(drop=True),
        published_daily.sort_values(['trade_date','strategy']).reset_index(drop=True),check_exact=True)
    risks,bridges,quality=summarize_display(daily,decisions)
    relative=render(daily,decisions,metrics,risks,bridges,output)
    for name,frame in [('risk_summary',risks),('execution_summary',bridges),('data_quality',quality)]:
        frame.to_csv(output/(name+'.csv'),index=False,mode='x')
    assert sha(QA/'manifest.json')==QA_PIN
    for old,new in [('family_correlation.png','v2_feature_correlation.png'),('family_coverage.png','v2_feature_coverage.png')]:
        shutil.copyfile(QA/old,output/new)
    (output/'CAPTIONS.md').write_text('\n\n'.join(f'**{name}**\n\n{caption}' for name,caption in CAPTIONS.items())+'\n')
    payload=dict(schema_version=2,status='COMPLETE_DEVELOPMENT_RESULTS',development_only=True,
        scope=dict(inputs='2016–2024',evaluation='2020–2024',reserved_period='2025–2026 exposed; no independent v2 holdout'),
        independent_holdout_available=False,candidate_promoted_as_independently_validated=False,
        accounts=[dict(id=name,label=LABELS[name],role='archived_control' if name in [OLD,PASSIVE] else 'new') for name in ALL],
        metrics=clean_records(metrics),paired=clean_records(paired),gates=clean_records(gates),
        rolling=clean_records(risks),execution=clean_records(bridges),quality=clean_records(quality),
        audits=audits,figures=CAPTIONS,feature_quality_manifest_sha256=QA_PIN,
        source_handoff_sha256=sha(ready),all_accounts_complete=True,annual_metrics_descriptive_only=True)
    put(output/'research_v2.json',payload)
    put(output/'chart_data.json',dict(dates=['2019-12-31',*sorted(daily.trade_date.unique())],relative_nav_percent=relative))
    with (output/'source_handoff.json').open('xb') as f:f.write(ready.read_bytes())
    put(output/'manifest.json',dict(display_only=True,source_sha256=sha(Path(__file__)),
        source_handoff_sha256=sha(ready),all_accounts_complete=True,development_only=True,
        files_sha256={p.name:sha(p) for p in output.iterdir() if p.is_file()}))
    if publish:publish_result(output)


def publish_result(output):
    check_result(output)
    for p in output.iterdir():
        if p.suffix=='.png' or p.name=='research_v2.json':shutil.copyfile(p,DASHBOARD/p.name)


def check_result(output):
    m=json.loads((output/'manifest.json').read_text())
    assert m['all_accounts_complete'] and m['development_only'] and m['source_sha256']==sha(Path(__file__))
    for name,pin in m['files_sha256'].items():assert sha(output/name)==pin,name
    assert sha(output/'source_handoff.json')==m['source_handoff_sha256']
    handoff=json.loads((output/'source_handoff.json').read_text());studies,_=require_complete(handoff)
    daily=collect(studies,'daily.csv',['trade_date']);dec=collect(studies,'decisions.csv',['trade_date'])
    r,b,q=summarize_display(daily,dec)
    for name,frame in [('risk_summary',r),('execution_summary',b),('data_quality',q)]:
        saved=pd.read_csv(output/(name+'.csv'),float_precision='round_trip')
        pd.testing.assert_frame_equal(frame,saved,check_exact=False,rtol=1e-12,atol=1e-14)
    payload=json.loads((output/'research_v2.json').read_text())
    assert payload['all_accounts_complete'] and not payload['independent_holdout_available']
    metrics=pd.concat([read_csv(item) for item in handoff['aggregates']['metrics']],ignore_index=True).drop_duplicates().reset_index(drop=True)
    paired=pd.concat([read_csv(item) for item in handoff['aggregates']['paired']],ignore_index=True)
    assert payload['metrics']==clean_records(metrics)
    assert payload['paired']==clean_records(paired)
    assert payload['gates']==clean_records(read_table(handoff['aggregates']['gates']))
    chart=json.loads((output/'chart_data.json').read_text())
    assert len(chart['dates'])==1213 and chart['dates'][0]=='2019-12-31' and chart['dates'][-1]=='2024-12-31'
    passive=daily.loc[daily.strategy.eq(PASSIVE)].sort_values('trade_date').nav.to_numpy()
    for arm in ACTIVE:
        nav=daily.loc[daily.strategy.eq(arm)].sort_values('trade_date').nav.to_numpy()
        np.testing.assert_array_equal(chart['relative_nav_percent'][arm],np.r_[0.,100*(nav/passive-1)])
    print('PASS complete public display arithmetic/source/figure hashes; no private raw data read')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--contract',action='store_true');g.add_argument('--build',action='store_true');g.add_argument('--publish-existing',action='store_true');g.add_argument('--check',action='store_true')
    p.add_argument('--ready',type=Path);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    if a.contract:print(json.dumps(contract(),ensure_ascii=False,indent=2))
    elif a.check:check_result(a.output)
    elif a.publish_existing:publish_result(a.output)
    else:
        if a.ready is None:p.error('--build requires root --ready handoff')
        build(a.ready,a.output,a.publish)
