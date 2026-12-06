"""Pin every sufficient-statistics array used by the fresh model fits."""
import json
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan

P=ROOT/"data/processed/a_share_end_to_end_v60"

def main():
    release=json.loads((P/"data_release.json").read_text());assert not release["holdout_accessed"]
    files=sorted((P/"statistics").glob("*.npz"));assert len(files)==6
    sources=[ROOT/n for n in ("scripts/research_end_to_end_v51.py","src/quant_research/close1d_preprocessing.py","src/quant_research/close1d_baselines.py")]
    freeze_plan(P/"statistics_release.json",dict(status="FROZEN_SUFFICIENT_STATISTICS",holdout_accessed=False,
        dataset_release_sha256=digest(P/"data_release.json"),files={str(p.relative_to(P)):digest(p) for p in files},
        producer_sources={str(p.relative_to(ROOT)):digest(p) for p in sources},source_sha256=digest(__file__)))
    print("All6 sufficient-statistics arrays pinned",flush=True)

if __name__=="__main__":main()
