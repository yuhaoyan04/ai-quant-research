"""Public source export with the V82 formula catalog; no observations or model payloads."""
import argparse,json,shutil
from pathlib import Path
import export_public_project as base_export
from export_public_project import export,SOURCE
from quant_research.strict_integrity import require,sha256

def main(destination):
    source=SOURCE/"config/factor_catalog_v82.json"
    catalog=json.loads(source.read_text())
    require(len(catalog["computed"])==279,"Incomplete public formula catalog")
    # Copy the pure-definition catalog before the original exporter resolves
    # document links. Extend only this exact allowlisted metadata path.
    original_permitted=base_export.permitted
    base_export.permitted=lambda relative: relative==Path("config/factor_catalog_v82.json") or original_permitted(relative)
    try:result=export(destination)
    finally:base_export.permitted=original_permitted
    target=Path(result["destination"])
    (target/"config").mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target/"config/factor_catalog_v82.json")
    result["public_factor_catalog_sha256"]=sha256(source)
    files=[p for p in target.rglob("*") if p.is_file()]
    result.update(files=len(files),bytes=sum(p.stat().st_size for p in files))
    print(json.dumps(result,ensure_ascii=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("destination",type=Path)
    main(p.parse_args().destination)
