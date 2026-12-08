"""Update the existing data section only; never append experiments or strategy scores."""
import json,os,re,subprocess
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256

BASE=ROOT/'data/processed/a_share_data_integrity_v75'


def main():
    require(not (BASE/'delivery_release.json').exists(),'Publication is sealed; use the canonical verify entry')
    daily=json.loads((BASE/'daily_matrix_acceptance.json').read_text());minute=json.loads((BASE/'minute_acceptance.json').read_text())
    active=json.loads((BASE/'active_minute_unit_acceptance.json').read_text());contracts=json.loads((BASE/'contract_acceptance.json').read_text())
    require(daily['status']=='PASS' and active['status']=='PASS' and contracts['optimized_mode_missing_artifact_rejected'],'Audit gates incomplete')
    current=yaml.safe_load((ROOT/'config/current_research.yaml').read_text())
    parent=yaml.safe_load((ROOT/'data/processed/a_share_account_risk_v74/publication/config/current_research.yaml').read_text())
    require(current['selected_strategy']==parent['selected_strategy'],'Data audit cannot change strategy selection')
    original=(ROOT/'data/processed/a_share_account_risk_v74/publication/PROJECT.md').read_text()
    text=original.replace('更新：2026-12-07。','更新：2026-12-08。')
    start=text.index('活动分钟键、日期、五分钟粒度通过检查；');end=text.index('\n\n',start)
    paragraph=text[start:end]
    counts=active['counts']
    paragraph=paragraph.replace('活动分钟键、日期、五分钟粒度通过检查；','全源32,210分区、644,029,909根研究期分钟记录重新扫描，日期、键和五分钟粒度通过检查；')
    note=f"\n\n2026-12-08独立基础审核：12,448,093行日频、11,448,840行模型输入的61因子、六标签、日历lag、填补与截面变换复算通过。原档{counts['raw']:,}条VWAP单位/范围冲突已按实际选源追踪：活动源{counts['selected']:,}条，其中{counts['overridden']:,}条由修订源替换，{counts['effective_quarantined']:,}条由有效读取层隔离；不把原档异常计作策略已使用的坏价格。读取器闭合清单、选源索引和分区的哈希引用，普通与优化运行模式均检查篡改。此次未训练模型、未重跑回测，财务PIT仍为供应商假设，未知行动仍断段留缺。"
    text=text[:start]+paragraph+note+text[end:]
    require(len(text.splitlines())<=240 and len(text)<=15000,'Concise report budget exceeded')
    require(re.findall(r'^## (\d+)\.',text,re.M)==list(map(str,range(1,7))),'Report module structure changed')
    # Historical result tables must remain byte-for-byte unchanged.
    require(text[text.index('## 6. 最终结果与边界'):]==original[original.index('## 6. 最终结果与边界'):],'Frozen result text changed')
    (ROOT/'PROJECT.md').write_text(text)
    current['status']='research_data_arithmetic_passed_with_explicit_assumptions'
    current['data_foundation_audit']={'protocol':'config/data_integrity_v75.yaml','daily_rows':daily['daily_rows'],'model_rows':daily['model_rows'],
        'raw_minute_rows':minute['totals']['rows'],'no_new_fits_or_backtests':True,'financial_pit':'ASSUMPTION','unknown_actions':'EXPLICIT_SEGMENT_BREAKS'}
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,allow_unicode=True,sort_keys=False))
    subprocess.run(['node',str(ROOT/'scripts/render_data_audit_v75.js'),os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
    (BASE/'publication_evidence.json').write_text(json.dumps(dict(report_sha256=sha256(ROOT/'PROJECT.md'),html_sha256=sha256(ROOT/'docs/PROJECT.html'),
        report_lines=len(text.splitlines()),historical_result_section_unchanged=True,strategy_selection_unchanged=True,
        new_fits=0,new_backtests=0,new_holdout_evaluations=0,source_sha256=sha256(__file__)),indent=2)+'\n')
    print('Concise data section updated; historical strategy/results unchanged.',flush=True)


if __name__=='__main__':main()
