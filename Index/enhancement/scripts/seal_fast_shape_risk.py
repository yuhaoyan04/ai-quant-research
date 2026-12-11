"""Seal existing fast-risk numerical payload using corrected independent CSV reader.

No producer rerun, financial parameter edits, or existing output changes are allowed.
"""
import json
from pathlib import Path
import shutil
from build_fast_shape_risk import PUB,OUT,ROOT,PROTOCOL,digest,write
from check_fast_shape_risk_v2 import issue_receipt,check


def seal():
    assert not (PUB/'manifest.json').exists() and not (PUB/'receipt.json').exists()
    assert json.loads((PUB/'protocol.json').read_text())==PROTOCOL
    frozen={p:digest(p) for p in PUB.iterdir() if p.is_file()}
    payload=OUT/'reference_books.parquet';payload_sha=digest(payload)
    shutil.copyfile('/tmp/csi1000-fast-shape-risk-scales-20261211-v1.log',PUB/'original_builtin_check_failure.log')
    issue_receipt(PUB)
    for p,h in frozen.items():assert digest(p)==h
    assert digest(payload)==payload_sha
    pins=json.loads((PUB/'input_pins.json').read_text())
    write(PUB/'manifest.json',dict(protocol=PROTOCOL['protocol'],passed=True,holdout_accessed=False,original_builtin_check_failed=True,numerical_payload_accepted_by_independent_check=True,source_pins=pins,scales_sha256=digest(PUB/'scales.csv'),code_sha256=digest(ROOT/'scripts/build_fast_shape_risk.py'),original_checker_sha256=digest(ROOT/'scripts/check_fast_shape_risk.py'),checker_sha256=digest(ROOT/'scripts/check_fast_shape_risk_v2.py'),sealer_sha256=digest(Path(__file__)),test_source_sha256=digest(ROOT/'tests/test_fast_shape_risk.py'),parser_test_source_sha256=digest(ROOT/'tests/test_fast_risk_parser.py'),private_files_sha256={'reference_books.parquet':payload_sha},private_interfaces={'reference_books':{'path':'data/csi1000-fast-shape-risk-scales-20261211-v1/reference_books.parquet','sha256':payload_sha}},files_sha256={p.name:digest(p) for p in sorted(PUB.iterdir()) if p.is_file()}))
    check(PUB);print('READY '+digest(PUB/'manifest.json'),flush=True)

if __name__=='__main__':seal()
