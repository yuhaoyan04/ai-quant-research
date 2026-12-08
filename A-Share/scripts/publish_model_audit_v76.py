"""Replace the existing training explanation; preserve strategy/results exactly."""
import json,os,subprocess
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256

BASE=ROOT/'data/processed/a_share_model_integrity_v76'
PARENT=ROOT/'data/processed/a_share_data_integrity_v75/publication'


def main():
    require(not (BASE/'delivery_release.json').exists(),'Model audit publication already sealed')
    result=json.loads((BASE/'fit_acceptance.json').read_text());require(result['status']=='PASS' and result['fits_checked']==958,'Full model review incomplete')
    require(json.loads((BASE/'signal_acceptance.json').read_text())['status']=='PASS','Signal mapping review incomplete')
    for x in ['raw','rank','z']:
        for y in ['close5d','open5d']:require(json.loads((BASE/f'statistics/{x}_{y}.json').read_text())['status']=='PASS','Independent statistics incomplete')
    parent=yaml.safe_load((PARENT/'config/current_research.yaml').read_text());current=yaml.safe_load((ROOT/'config/current_research.yaml').read_text())
    require(parent['selected_strategy']==current['selected_strategy'],'Model review cannot change selected strategy')
    text=(PARENT/'PROJECT.md').read_text();old='日期等权MSE，当日训练样本等权；'
    require(text.count(old)==1,'Training explanation anchor changed')
    text=text.replace(old,'每个训练日总权重相同、日内样本等权；线性目标按日期归一，提升模型接收相同的日期样本权重。RF/ExtraTrees按该权重进行bootstrap抽样，再用抽中次数拟合树，因此日期等权在森林中是期望意义，单棵树不保证严格相等。')
    anchor_loss='分别训练close5d/open5d的RF与ExtraTrees：'
    formula='设训练日数$T$、当日有效训练股票数$n_t$，线性模型损失及森林单次抽样概率分别为：\n\n$$\nL(\\theta)=\\frac{1}{T}\\sum_t\\frac{1}{n_t}\\sum_i\\frac{(y_{i,t}-f_\\theta(x_{i,t}))^2}{2}+\\Omega(\\theta),\\qquad p_{i,t}=\\frac{1}{Tn_t}.\n$$\n\n'
    require(text.count(anchor_loss)==1,'Loss explanation anchor changed');text=text.replace(anchor_loss,formula+anchor_loss)
    anchor='两模型预测各自转每日截面秩，再等权平均为$m_i$。'
    note='\n\n独立训练审核覆盖958份已保存训练：六套日级统计全量复算、训练边界与标签成熟检查、40组训练期IC基线权重及全部线性解的目标检验通过。所有预测逐文件核对哈希、长度与有限性，每份另抽258行以内重放；24个森林的存储权重与3,072棵树结构通过，72棵树独立重放bootstrap并核对根节点均值。两标签五切分的模型秩混合、证券映射和最终评分全量对齐。OLS存在严重共线性，只保留为截断伪逆基线，不解释其系数稳定性。此次未重训练，不证明模型增量alpha。'
    require(text.count(anchor)==1,'Model explanation anchor changed');text=text.replace(anchor,anchor+note)
    original=(PARENT/'PROJECT.md').read_text()
    require(text[text.index('## 4. 评分与持仓'):]==original[original.index('## 4. 评分与持仓'):],'Portfolio/results changed')
    require(len(text.splitlines())<=240 and len(text)<=15000,'Concise report budget exceeded')
    (ROOT/'PROJECT.md').write_text(text)
    current.update(version='model_and_training_contract_audit_v76',status='data_and_saved_fit_arithmetic_passed_with_explicit_assumptions',
        active_research_entry='scripts/run_model_integrity_v76.py',active_execution_entry='scripts/run_model_integrity_v76.py',
        active_research_protocol='config/model_integrity_v76.yaml',active_research_evidence=str(BASE.relative_to(ROOT)),
        report_publisher='scripts/publish_model_audit_v76.py',report_renderer='scripts/render_model_audit_v76.js',report_evidence=str(BASE.relative_to(ROOT)),
        delivery_release=str((BASE/'delivery_release.json').relative_to(ROOT)))
    current['current_research_experiment']=dict(protocol='config/model_integrity_v76.yaml',kind='saved_fit_and_training_protocol_audit_only',new_fits=0,new_backtests=0,new_holdout_evaluations=0,strategy_settings_changed=False)
    current['model_training_audit']=dict(protocol='config/model_integrity_v76.yaml',saved_fits=958,independent_daily_statistics=6,forest_date_weight_semantics='equal_in_expectation',full_retraining_performed=False,incremental_alpha_proved=False)
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,allow_unicode=True,sort_keys=False))
    readme=(PARENT/'README.md').read_text().replace('当前先审核数据与代码闭环','当前审核数据与训练代码闭环').replace('data/processed/a_share_data_integrity_v75/','data/processed/a_share_model_integrity_v76/').replace('scripts/run_data_integrity_v75.py --phase publication','scripts/run_model_integrity_v76.py --phase analysis')
    readme=readme.replace('`scripts/legacy/v74/`','`scripts/legacy/v74/`和`scripts/legacy/v75/`').replace('`config/source_migrations_v75.yaml`','`config/source_migrations_v75.yaml`及`config/source_migrations_v76.yaml`')
    readme=readme.replace('无需本地行情即可执行合成数据闭环：','本轮核对958份保存训练与预测，六套日级统计独立复算；不重新训练、回测或查看新留出成绩。森林按日期权重抽样，单树日期权重只在期望上相等。\n\n无需本地行情即可执行合成数据闭环：')
    (ROOT/'README.md').write_text(readme)
    subprocess.run(['node',str(ROOT/'scripts/render_model_audit_v76.js'),os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
    evidence=dict(report_sha256=sha256(ROOT/'PROJECT.md'),html_sha256=sha256(ROOT/'docs/PROJECT.html'),lines=len(text.splitlines()),strategy_unchanged=True,portfolio_and_results_unchanged=True,new_fits=0,new_backtests=0,new_holdout_evaluations=0)
    (BASE/'publication_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n');print('Training section clarified; portfolio and historical results unchanged.',flush=True)


if __name__=='__main__':main()
