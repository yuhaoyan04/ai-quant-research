"""Reproduce the dated merger evidence, refusing to replace frozen artifacts."""
import json,subprocess,time
from pathlib import Path
import requests,yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P=ROOT/'data/processed/a_share_strategy_v63'


def save_exact(path,obj):
    if path.exists():
        assert json.loads(path.read_text())==obj,path
    else:
        path.parent.mkdir(parents=True,exist_ok=True);write_json(path,obj)


def main():
    c=yaml.safe_load((ROOT/'config/share_exchanges_v63.yaml').read_text())
    sources=c['sources']
    for row in sources:
        pdf=ROOT/row['pdf_path'];txt=ROOT/row['text_path'];pdf.parent.mkdir(parents=True,exist_ok=True)
        if not pdf.exists():
            r=requests.get(row['url'],headers={'User-Agent':'Mozilla/5.0'},timeout=90);r.raise_for_status()
            assert r.content.startswith(b'%PDF');pdf.write_bytes(r.content);time.sleep(1)
        assert digest(pdf)==row['pdf_sha256'],pdf
        if not txt.exists():subprocess.run(['pdftotext','-layout',str(pdf),str(txt)],check=True)
        assert digest(txt)==row['text_sha256'],txt
    text='\n'.join((ROOT/r['text_path']).read_text() for r in sources)
    assert '4.4337' in text and '2021' in text and '1.96' in text
    save_exact(P/'merger_proofs/sources.json',sources)
    parent=ROOT/'data/processed/a_share_entitlements_v61/share_exchanges.json'
    registry=json.loads(parent.read_text());registry['events'].append(c['event']);registry['sources'].extend(sources)
    registry['parent_registry_sha256']=digest(parent)
    save_exact(P/'share_exchanges.json',registry)
    v=c['valuation'];assert v['sources_sha256']==digest(P/'merger_proofs/sources.json')
    assert abs(v['events'][c['event']['event_id']]['price']-9.93/4.4337)<1e-14
    save_exact(P/'exchange_valuation.json',v)
    print('Five primary merger proofs and both registry outputs verified')


if __name__=='__main__':main()
