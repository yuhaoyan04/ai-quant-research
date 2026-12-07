"""Restore official amendment originals from the published, hashed evidence list."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

from index_build.archive_download import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Restore original evidence into a new directory")
    document = json.loads(args.evidence.read_bytes())["amendment_evidence"]
    root = args.output.resolve()
    downloads = {}
    for row in document["amendments"]:
        for kind in ("notice", "appendix"):
            url = row[f"{kind}_url"]
            target = (root / row[f"{kind}_file"]).resolve()
            if (not target.is_relative_to(root) or urlparse(url).scheme != "https"
                    or urlparse(url).hostname not in {"www.csindex.com.cn", "oss-ch.csindex.com.cn"}):
                parser.error("Expected local relative filenames and official CSI HTTPS sources")
            with urlopen(url, timeout=45) as response:
                payload = response.read(50_000_001)
            if len(payload) > 50_000_000 or sha256(payload).hexdigest() != row[f"{kind}_sha256"]:
                raise ValueError(f"Official source bytes changed; review required: {row[f'{kind}_file']}")
            downloads[target] = payload
    root.mkdir(parents=True)
    for target, payload in downloads.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    write_json(root / "amendments.json", document)
    write_json(root / "retrieval.json", {"retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                                       "files": {str(p.relative_to(root)): sha256(b).hexdigest() for p, b in downloads.items()}})
    print(f"Restored {len(downloads)} original files with matching source digests")


if __name__ == "__main__":
    main()
