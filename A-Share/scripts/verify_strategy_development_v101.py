"""Read-only verification; never launches fits, selection or physical replay."""
import json
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, verify_release


def main():
    path=ROOT/'data/processed/a_share_strategy_development_v101/delivery_release.json'
    require(path.is_file(), 'Development results have not yet been sealed')
    print(json.dumps(verify_release(ROOT,path,check_live=True)))


if __name__ == '__main__': main()
