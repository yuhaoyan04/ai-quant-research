"""Update existing module paragraphs only; keep frozen results byte-identical."""
import json,os,subprocess
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from audit_remaining_v77 import B,save


def main():
    require(not (B/'delivery_release.json').exists(),'Publication sealed')
    register=json.loads((B/'resolution_register.json').read_text());require(register['pending_executable_audit_tasks']==0,'Executable audit tasks remain')
    parent=ROOT/'data/processed/a_share_model_integrity_v76/publication';original=(parent/'PROJECT.md').read_text();text=original
    a=text.index('独立训练审核覆盖958份已保存训练：');b=text.index('\n\n',a)
    text=text[:a]+'独立审核核对958份训练边界、训练期IC权重与线性目标；六套日级统计复算通过。958份预测向量的960,364,638行全部数值重放通过，两标签五切分评分、证券映射全量对齐；24个森林的存储权重、3,072棵树结构及72棵bootstrap重放通过。直接加权设计QR/SVD显示OLS共线性，旧成绩按截断正规方程基线解释，不声称系数稳定；当前森林不受影响。未独立重训练全部树模型。'+text[b:]
    anchor='| 训练仅ADV≥5000万元 | close/open配对ΔSharpe中位数+0.019/+0.040，未达升级门槛 | 保留原训练池 |'
    require(anchor in text,'Model table anchor changed')
    text=text.replace(anchor,anchor+'\n| 既有实际净仓参考对照：20%模型评分 vs 仅风格评分 | close/open配对ΔSharpe中位数+0.024/−0.006，4/5与2/5窗口改善；2020窗口区块区间均含0 | 未证明模型系统性增益 |')
    anchor='其他四袖固定，尚非五袖同时联合优化。';require(anchor in text,'Optimizer explanation changed')
    text=text.replace(anchor,anchor+' 优化器现显式拒绝NaN/inf控制参数；32组有限输入与旧版权重逐值一致，并通过独立QP对照。')
    text=text.replace('有成交父单每交易日最低5元','每个有成交实际报单最低5元，大单拆子单后分别计费')
    anchor='不能拿目标权重乘未来整日收益。';require(anchor in text,'Ledger anchor changed')
    text=text.replace(anchor,anchor+'\n\n独立复核1,110份研究期账户的现金、库存、权益、五袖归因及收益指标；25个固定重点账户逐项核对登记、派息、配股、换股和融券；1,846,777笔成交复算费用、滑点、原始窗口及交易状态通过。未知竞价队列、冲击实盘校准和券商券源仍是假设，不能由账本算式正确推出可实盘复制。')
    require(text[text.index('## 6. 最终结果与边界'):]==original[original.index('## 6. 最终结果与边界'):],'Frozen performance section changed')
    require(len(text.splitlines())<=240 and len(text)<=15000,'Concise report budget exceeded');(ROOT/'PROJECT.md').write_text(text)
    current=yaml.safe_load((parent/'config/current_research.yaml').read_text())
    current.update(version='remaining_research_loop_audit_v77',status='executable_audits_closed_external_assumptions_remain',active_research_entry='scripts/run_remaining_audit_v77.py',active_execution_entry='scripts/run_remaining_audit_v77.py',active_research_protocol='config/remaining_audit_v77.yaml',active_research_evidence=str(B.relative_to(ROOT)),report_publisher='scripts/publish_remaining_audit_v77.py',report_renderer='scripts/render_remaining_audit_v77.js',report_evidence=str(B.relative_to(ROOT)),delivery_release=str((B/'delivery_release.json').relative_to(ROOT)))
    current['current_research_experiment']=dict(protocol='config/remaining_audit_v77.yaml',kind='remaining_audits_no_strategy_search',new_selected_model_fits=0,diagnostic_linear_solves=10,new_backtests=0,new_holdout_evaluations=0,strategy_settings_changed=False)
    current['remaining_audit']=dict(prediction_vectors=958,full_prediction_rows=960364638,research_accounts=1110,detailed_accounts=25,execution_fills=1846777,optimizer_guard_fixed=True,external_assumptions_certified=False,pending_executable_audit_tasks=0)
    require(current['selected_strategy']==yaml.safe_load((ROOT/'config/current_research.yaml').read_text())['selected_strategy'],'Selected strategy changed')
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,allow_unicode=True,sort_keys=False))
    readme=(parent/'README.md').read_text().replace('data/processed/a_share_model_integrity_v76/','data/processed/a_share_remaining_audit_v77/').replace('scripts/run_model_integrity_v76.py --phase analysis','scripts/run_remaining_audit_v77.py --phase analysis')
    readme=readme.replace('本轮核对958份保存训练与预测，六套日级统计独立复算；不重新训练、回测或查看新留出成绩。森林按日期权重抽样，单树日期权重只在期望上相等。','审核已覆盖958份预测的全量数值重放、1,110份研究期账本、25份重点权益账户和1,846,777笔成交；另完成10次直接加权OLS数值诊断。修复优化器非有限控制参数绕过检查；未修改当前策略或新增留出期成绩。外部事实缺口记录在本地resolution_register.json，不能标成已证实。')
    readme=readme.replace('及`config/source_migrations_v76.yaml`','、`config/source_migrations_v76.yaml`及`config/source_migrations_v77.yaml`').replace('和`scripts/legacy/v75/`','、`scripts/legacy/v75/`和`scripts/legacy/v76/`')
    (ROOT/'README.md').write_text(readme)
    subprocess.run(['node',str(ROOT/'scripts/render_remaining_audit_v77.js'),os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
    save(B/'publication_evidence.json',dict(report_sha256=sha256(ROOT/'PROJECT.md'),html_sha256=sha256(ROOT/'docs/PROJECT.html'),lines=len(text.splitlines()),frozen_performance_section_unchanged=True,selected_strategy_unchanged=True,new_holdout_evaluations=0))


if __name__=='__main__':main()
