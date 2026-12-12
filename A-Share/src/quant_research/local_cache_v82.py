"""Content-addressed disposable RAM cache; canonical artifacts remain in the workspace."""
import fcntl,os,shutil,tempfile
from pathlib import Path
from quant_research.strict_integrity import require,sha256

VERIFIED={}
def local_copy(source,expected):
    source=Path(source)
    require(isinstance(expected,str) and len(expected)==64,"Missing cache content identity")
    key=(str(source),expected)
    if key in VERIFIED:return VERIFIED[key]
    root=Path(os.environ.get("A_SHARE_V82_CACHE","/dev/shm/a_share_research_v82_cache"))
    root.mkdir(parents=True,exist_ok=True)
    target=root/(expected+source.suffix)
    with (root/(expected+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not target.exists():
            temporary=root/(expected+f".{os.getpid()}.part")
            try:
                shutil.copyfile(source,temporary)
                require(sha256(temporary)==expected,"Source changed while copying cache")
                os.chmod(temporary,0o444);os.replace(temporary,target)
            finally:
                if temporary.exists():temporary.unlink()
        require(sha256(target)==expected,"Disposable cache checksum mismatch")
    VERIFIED[key]=target
    return target
