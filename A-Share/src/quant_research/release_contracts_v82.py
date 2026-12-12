"""Keep original artifact identities when building a final release graph."""
import re
from pathlib import PurePosixPath
from quant_research.strict_integrity import require

def merge_contract_files(graph,prefix,files):
    base=PurePosixPath(prefix)
    require(not base.is_absolute() and ".." not in base.parts,"Escaping contract prefix")
    for name,digest in files.items():
        relative=PurePosixPath(name)
        require(not relative.is_absolute() and ".." not in relative.parts and bool(relative.parts),"Escaping artifact contract")
        require(isinstance(digest,str) and re.fullmatch('[0-9a-f]{64}',digest) is not None,"Invalid artifact contract checksum")
        key=str(base/relative)
        require(key not in graph or graph[key]==digest,"Conflicting original artifact contracts: "+key)
        graph[key]=digest

def add_uncontracted(graph,name,digest):
    # A newly observed hash must never replace a generation/audit receipt hash.
    if name not in graph:graph[name]=digest() if callable(digest) else digest
