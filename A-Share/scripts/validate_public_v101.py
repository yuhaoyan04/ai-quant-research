"""Export data-free source and run the complete tests from that isolated tree."""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
import export_public_v82 as exporter
import export_public_project as base
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_strategy_development_v101'


def main():
    publication=json.loads((B/'publication_acceptance.json').read_text())
    require(publication['report_sha256']==sha256(ROOT/'PROJECT.md'),'Changed report')
    destination=Path(tempfile.mkdtemp(prefix='a-share-public-v101-'))
    original=list(base.TOP_FILES)
    base.TOP_FILES=original+['requirements-development-v90.txt']
    try:result=exporter.main(destination)
    finally:base.TOP_FILES=original
    # Render the exported Markdown after private links were converted to local
    # artifact notes. Public mode writes HTML only, never creates a data tree.
    subprocess.run(['node',str(destination/'scripts/render_strategy_development_v101.js'),
        os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules'),'--public'],cwd=destination,check=True)
    forbidden={'.npy','.npz','.parquet','.joblib','.pkl','.pickle','.arrow','.feather'}
    require(not (destination/'data').exists() and not any(p.suffix in forbidden for p in destination.rglob('*') if p.is_file()),'Observation/model payload leaked')
    require(not (destination/'.env').exists(),'Private environment exported')
    env=dict(os.environ,PYTHONPATH='src:scripts',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,'-c','from pathlib import Path;from quant_research.ingest import ROOT;assert ROOT==Path.cwd()'],cwd=destination,env=env,check=True)
    with (B/'public_tests.log').open('w') as log:
        subprocess.run([sys.executable,'-m','pytest','-q'],cwd=destination,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    text=(B/'public_tests.log').read_text();match=re.search(r'(\d+) passed',text)
    require(match and int(match[1])>=1112 and 'FAILED' not in text,'Incomplete public tests')
    files={str(p.relative_to(destination)):sha256(p) for p in destination.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.suffix!='.pyc'}
    code={n:h for n,h in files.items() if Path(n).parts[0] in ['src','scripts','tests','config'] or n=='requirements-development-v90.txt'}
    for name,h in code.items():require(sha256(ROOT/name)==h,'Source changed during public tests '+name)
    save(B/'public_source_manifest.json',dict(destination=str(destination),files=files,observations_and_models_included=False))
    save(B/'public_code_source_checksums.json',dict(files=code))
    save(B/'public_export_acceptance.json',dict(status='PASS',tests_passed=int(match[1]),source_sha256=sha256(__file__),
        report_sha256=sha256(ROOT/'PROJECT.md'),destination=str(destination),data_absent=True,models_absent=True,private_env_absent=True,export=result))
    print('Public data-free tests passed',match[1],destination,flush=True)


if __name__=='__main__':main()
