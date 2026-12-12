"""The frozen numerical trainer plus a narrowly scoped native-parameter receipt adapter."""
import argparse
from pathlib import Path
from quant_research.model_metadata_v82 import normalize_native_marker
import train_modular_v82 as core

ORIGINAL_SAVE=core.save
def safe_save(path,record):
    if Path(path).name=="receipt.json":normalize_native_marker(record)
    ORIGINAL_SAVE(path,record)

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["statistics","linear","adaptive","tree"])
    p.add_argument("--workers",type=int,default=20);a=p.parse_args()
    core.save=safe_save
    core.main(a.stage,a.workers)
if __name__=="__main__":main()
