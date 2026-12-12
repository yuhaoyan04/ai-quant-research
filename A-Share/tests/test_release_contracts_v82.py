import hashlib,json,os,subprocess,sys
import pytest
from quant_research.release_contracts_v82 import merge_contract_files,add_uncontracted
from quant_research.strict_integrity import verify_files

def test_changed_canonical_data_cannot_be_resealed_with_a_fresh_hash_even_under_optimized_python(tmp_path):
    p=tmp_path/'input.npy';p.write_bytes(b'original generation')
    original=hashlib.sha256(p.read_bytes()).hexdigest();graph={}
    merge_contract_files(graph,'',{'input.npy':original})
    p.write_bytes(b'changed after training used its verified cache')
    add_uncontracted(graph,'input.npy',hashlib.sha256(p.read_bytes()).hexdigest())
    assert graph['input.npy']==original
    with pytest.raises(ValueError,match='checksum mismatch'):verify_files(tmp_path,graph)
    code="import sys,json; from quant_research.strict_integrity import verify_files; verify_files(sys.argv[1],json.loads(sys.argv[2]))"
    result=subprocess.run([sys.executable,'-O','-c',code,str(tmp_path),json.dumps(graph)],capture_output=True,text=True)
    assert result.returncode!=0 and 'checksum mismatch' in result.stderr

def test_contracts_must_agree_and_cannot_escape_scope():
    graph={};merge_contract_files(graph,'data',{'prices.npy':'a'*64})
    merge_contract_files(graph,'data',{'prices.npy':'a'*64})
    with pytest.raises(ValueError,match='Conflicting'):merge_contract_files(graph,'data',{'prices.npy':'b'*64})
    with pytest.raises(ValueError,match='Escaping'):merge_contract_files({},'data',{'../secret':'a'*64})
