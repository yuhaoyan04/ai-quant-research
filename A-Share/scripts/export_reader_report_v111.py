"""Export the reader-facing report without modifying historical export sources."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import export_public_project as base


def export(destination: Path) -> dict:
    original=base.permitted
    def allowed(relative):
        return (relative in {Path('docs/results/factor_group_metrics_v111.csv'),Path('docs/results/factor_group_nav_v111.csv')} or relative==Path('config/factor_catalog_v82.json') or
            (relative.parts[:3] in {('docs','figures','reader_v106'),('docs','figures','costed_groups_v109')} and relative.suffix=='.svg') or
            (relative.parts[:3]==('docs','diagrams','reader_v106') and relative.suffix in {'.mmd','.drawio','.svg','.png'}) or
            original(relative))
    base.permitted=allowed
    try:
        result=base.export(destination)
    finally:
        base.permitted=original
    target=Path(result['destination'])
    # The archived generic exporter injected a repository-distribution note.
    # The current report is identical for local and repository readers.
    report=base.SOURCE/'PROJECT.md'
    text=report.read_text()
    if re.search(r'\]\((?:data/|run_logs/)',text):
        raise ValueError('The reader report must link to published definitions, not local observations')
    (target/'PROJECT.md').write_bytes(report.read_bytes())
    for name in ['requirements-development-v90.txt']:
        if (base.SOURCE/name).is_file():shutil.copy2(base.SOURCE/name,target/name)
    result['report_sha256']=hashlib.sha256(text.encode()).hexdigest()
    files=[p for p in target.rglob('*') if p.is_file()]
    result.update(files=len(files),bytes=sum(p.stat().st_size for p in files))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('destination',type=Path)
    print(json.dumps(export(p.parse_args().destination),ensure_ascii=False))
