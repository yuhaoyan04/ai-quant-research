"""Record actual tree capacity and factor usage, not just requested parameters."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from quant_research.experiment_registry import sha256_file as sha
from fit_model_attribution import P, PARENT, ROOT, write_json


def run():
    protocol = json.loads((P / "protocol.json").read_text())
    jobs = [j["name"] for j in protocol["jobs"] if j["model"] == "xgboost"]
    paths = {n: P for n in jobs}
    paths.update(
        base_xgboost=ROOT / "data/processed/a_share_platform_study_v28",
        full_xgboost=PARENT,
    )
    fp = {
        "source_sha256": sha(Path(__file__)),
        "protocol_sha256": sha(P / "protocol.json"),
        "models": {
            n: sha(root / "models" / f"{n}.joblib") for n, root in paths.items()
        },
    }
    receipt = P / "tree_capacity_audit.json"
    if receipt.exists():
        old = json.loads(receipt.read_text())
        assert (
            old["fingerprint"] == fp and sha(P / "tree_capacity.csv") == old["sha256"]
        )
        return
    rows = []

    def structure(node):
        if "leaf" in node:
            return 0, 1
        children = [structure(c) for c in node["children"]]
        return 1 + max(d for d, l in children), sum(l for d, l in children)

    for name, root in paths.items():
        r = json.loads((root / "fit_cache" / f"{name}.json").read_text())
        assert fp["models"][name] == r["model_sha256"]
        model = joblib.load(root / "models" / f"{name}.joblib")
        dump = model.get_booster().get_dump(dump_format="json")
        stats = [structure(json.loads(t)) for t in dump]
        rows.append(
            dict(
                model=name,
                features=model.n_features_in_,
                used_features=int((model.feature_importances_ > 0).sum()),
                trees=len(stats),
                mean_leaves=float(np.mean([l for d, l in stats])),
                total_leaves=sum(l for d, l in stats),
                actual_max_depth=max(d for d, l in stats),
                mean_depth=float(np.mean([d for d, l in stats])),
            )
        )
    pd.DataFrame(rows).to_csv(P / "tree_capacity.csv", index=False)
    write_json(
        receipt,
        dict(
            fingerprint=fp,
            sha256=sha(P / "tree_capacity.csv"),
            holdout_accessed=False,
            training_model_structure_only=True,
        ),
    )
    print("Actual tree capacity recorded", len(rows), flush=True)


if __name__ == "__main__":
    run()
