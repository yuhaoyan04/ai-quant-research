"""Read-only checksum verification with explicit historical-source migrations.

This checks artifact bytes only, including reserved-period files if selected.
It never decodes market observations, refits a model or reevaluates returns.
"""
import argparse,json
from quant_research.ingest import ROOT
from quant_research.strict_integrity import inside,verify_release


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);args=p.parse_args()
    result=verify_release(ROOT,inside(ROOT,args.manifest))
    print(json.dumps(dict(status='HISTORICAL_ARTIFACT_CHECKSUMS_VERIFIED',new_evaluations=0,**result)))


if __name__=='__main__':main()
