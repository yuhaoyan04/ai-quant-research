"""Seal the editable-diagram/schema presentation without changing strategy results."""
from __future__ import annotations
import json,re,shutil
from pathlib import Path
from xml.etree import ElementTree as ET
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files,source_migrations

B=ROOT/'data/processed/a_share_reader_report_v106'
PARENT=ROOT/'data/processed/a_share_reader_report_v105/delivery_release.json'
ALIASES=('PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html')


def validate():
    parent=json.loads(PARENT.read_text())
    for live,archive in parent['publication'].items():
        require(sha256(ROOT/archive)==parent['files'][live],'Parent publication archive changed')
    old=yaml.safe_load((ROOT/parent['publication']['config/current_research.yaml']).read_text())
    current=yaml.safe_load((ROOT/'config/current_research.yaml').read_text())
    fields={'version','active_research_entry','active_evaluation_entry','delivery_release','report_evidence','report_publisher','report_renderer'}
    require(set(old)==set(current) and all(current[k]==v for k,v in old.items() if k not in fields),'Economic configuration changed')
    text=(ROOT/'PROJECT.md').read_text();html=(ROOT/'docs/PROJECT.html').read_text()
    for forbidden in ['公开代码版','本地归档','原冻结',r'\operatorname','The following macros are not allowed']:
        require(forbidden not in text and forbidden not in html,'Unwanted report expression: '+forbidden)
    require('## 7. 结论' in text and '### 2.4 数据仍有哪些不足' in text,'Missing requested sections')
    require('1.083/1.073' in text and '开发评估期' in text,'Result or evaluation classification changed')
    diagrams=json.loads((B/'diagram_render_validation.json').read_text())
    require(diagrams['status']=='PASS' and len(diagrams['diagrams'])==2,'Diagram render failed')
    sources=re.findall(r'```mermaid\n(.*?)\n```',text,re.S)
    require(len(sources)==2,'Expected two native Mermaid blocks')
    for source,row in zip(sources,diagrams['diagrams']):
        base=ROOT/'docs/diagrams/reader_v106'/row['name']
        require(source.strip()==base.with_suffix('.mmd').read_text().strip(),'Editable diagram source differs from report')
        require(sha256(base.with_suffix('.mmd'))==row['source_sha256'] and sha256(base.with_suffix('.svg'))==row['svg_sha256'],'Stale diagram rendering')
        cells=ET.parse(base.with_suffix('.drawio')).findall('.//mxCell')
        require(sum(c.get('vertex')=='1' for c in cells)==row['nodes']==9,'Diagram vertices are not independently editable')
        require(all(c.get('source') and c.get('target') for c in cells if c.get('edge')=='1'),'Detached editable edge')
    assets=json.loads((B/'asset_acceptance.json').read_text())
    require(assets['source_sha256']==sha256(ROOT/'scripts/build_reader_assets_v106.py'),'Asset source changed')
    verify_files(ROOT,assets['files'])
    samples=json.loads((B/'schema_samples.json').read_text())
    require(sha256(B/'schema_samples.json')==assets['sample_receipt_sha256'],'Sample receipt changed')
    verify_files(ROOT,samples['files'])
    examples=[json.loads(s) for s in re.findall(r'```json\n(.*?)\n```',text,re.S)]
    minute=dict(samples['minute'])
    for field in ['open','high','low','close']:minute[field]=round(minute[field],2)
    require(examples==[samples['daily'],minute],'Report sample is not the actual projected record')
    require(len(samples['daily_schema'])==26 and len(samples['minute_raw_schema'])==13,'Schema field count mismatch')
    require(samples['cached_upstream_qfq_columns_excluded'],'Legacy globally anchored prices included in sample')
    render=json.loads((B/'render_validation.json').read_text())
    require(render['katex_errors']==0 and render['editable_diagrams']==2 and render['figures']==6 and render['tables']==9,'Report render mismatch')
    require(render['source_sha256']==sha256(ROOT/'PROJECT.md') and render['html_sha256']==sha256(ROOT/'docs/PROJECT.html'),'Rendered report stale')
    # Every plotted strategy observation is still the previously sealed account.
    former=json.loads((ROOT/'data/processed/a_share_reader_report_v105/figure_acceptance.json').read_text())
    for record in former['strategy'].values():
        require(sha256(ROOT/record['path'])==record['sha256']==parent['files'][record['path']],'Strategy ledger changed')
    result=dict(status='PASS',parent_sha256=sha256(PARENT),strategy_rerun=False,model_refit=False,
        economic_configuration_unchanged=True,editable_diagrams=2,editable_vertices=18,
        actual_sample_records=2,daily_schema_fields=26,minute_core_fields=13,
        formulas=render['formulas'],inline_formulas=render['inline_formulas'],katex_errors=0,
        figures=6,tables=9,presentation_only=True)
    (B/'publication_acceptance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return parent,result,samples


def main():
    require(not (B/'delivery_release.json').exists(),'Presentation already sealed')
    parent,result,samples=validate();moves=source_migrations(ROOT)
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
    for folder in ['docs/diagrams/reader_v106','docs/figures/reader_v106','scripts/legacy/v105']:
        for path in (ROOT/folder).glob('*'):add(path)
    for name in ['build_reader_assets_v106.py','render_reader_diagrams_v106.py','render_reader_report_v106.js',
                 'publish_reader_report_v106.py','verify_reader_report_v106.py','export_reader_report_v106.py','run_current_research.py']:
        add(ROOT/'scripts'/name)
    for name in ['src/quant_research/strict_integrity.py','config/source_migrations_v106.yaml','tests/test_reader_entry_v106.py']:
        add(ROOT/name)
    # Pin the existing raw files used for the two displayed records as well.
    for name in samples['files']:add(ROOT/name)
    for path in B.rglob('*'):
        if path.is_file() and path.name!='delivery_release.json':add(path)
    delta={n:h for n,h in files.items() if parent['files'].get(n)!=h}
    checked=verify_files(ROOT,delta)
    record=dict(status='AUDITED_READER_PRESENTATION',files=files,publication=publication,
        parent_sha256=sha256(PARENT),economic_status=parent['economic_status'],
        development_goal_reached=False,strategy_promoted=False,production_approved=False,
        pristine_independent_validation=False,data_models_forecasts_accounts_unchanged=True,
        changes=['Native editable Mermaid/draw.io diagrams','Raw schema and two authentic records',
                 'Explicit gross long-short diagnostic definition','Compact sleeve schedule','Final conclusion'],
        delta_files=delta,verification=dict(changed_and_new=checked,parent_graph_inherited=True))
    (B/'delivery_release.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
