"""Read-only verification of the completed fixed-strategy project."""
import json
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,verify_release


def main():
    release=ROOT/'data/processed/a_share_final_evaluation_v88/delivery_release.json'
    require(release.exists(),'Final evaluation has not been sealed')
    print(json.dumps(verify_release(ROOT,release,check_live=True)))


if __name__=='__main__':main()
