"""Use the already tested data-free exporter for the corrected publication."""
from quant_research.ingest import ROOT
import validate_public_v101 as validation


if __name__=='__main__':
    validation.B=ROOT/'data/processed/a_share_publication_v104'
    validation.main()
