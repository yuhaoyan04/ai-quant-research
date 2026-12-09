#!/usr/bin/env python3
"""Create an immutable schema-normalized copy of a manifested holder package."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from normalize_duplicate_csv_schema import inspect_csv, normalize


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_package(input_dir, output_dir):
    source, destination = Path(input_dir).resolve(), Path(output_dir).resolve()
    if not source.is_dir():
        raise ValueError(f"input package does not exist: {source}")
    if destination.exists():
        raise FileExistsError(f"output package already exists: {destination}")
    source_manifest_path = source / "manifest.json"
    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest.get("files", {}).items():
        path = source / relative
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"source package manifest mismatch: {relative}")
    input_manifest_sha = sha(source_manifest_path)
    csv_paths = sorted(source.rglob("*.csv"))
    audits = {}
    conflicts = {}
    for path in csv_paths:
        rel = path.relative_to(source).as_posix()
        result = inspect_csv(path)
        audits[rel] = {k: result[k] for k in (
            "source_sha256", "rows", "input_columns", "output_columns",
            "duplicate_groups", "merged_blank_to_nonblank_cells",
            "identical_nonblank_duplicate_cells", "conflicts")}
        if result["conflicts"]:
            conflicts[rel] = result["conflicts"]
    if conflicts:
        conflict_path = Path(str(destination) + ".conflicts.json")
        conflict_path.parent.mkdir(parents=True, exist_ok=True)
        conflict_path.write_text(json.dumps({"input_manifest_sha256": input_manifest_sha,
            "conflicts": conflicts}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise ValueError(f"conflicting duplicate values; input preserved; report={conflict_path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="holder-schema-") as temp:
        staged = Path(temp) / "normalized"
        staged.mkdir()
        for path in source.rglob("*"):
            if not path.is_file() or path == source_manifest_path:
                continue
            rel = path.relative_to(source)
            target = staged / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix.lower() == ".csv":
                normalize(path, target)
            else:
                shutil.copy2(path, target)
        audit_path = staged / "schema_normalization.json"
        audit_path.write_text(json.dumps({"input_package": source.name,
            "input_manifest_sha256": input_manifest_sha, "tables": audits,
            "conflicts": 0, "field_values_inferred_or_filled": False},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        output_files = {p.relative_to(staged).as_posix(): sha(p)
                        for p in sorted(staged.rglob("*")) if p.is_file()}
        output_manifest = {"schema": "normalized_holder_package_v1",
            "input_package": source.name, "input_manifest_sha256": input_manifest_sha,
            "files": output_files}
        (staged / "manifest.json").write_text(json.dumps(output_manifest, indent=2) + "\n", encoding="utf-8")
        shutil.copytree(staged, destination)
    return {"output": str(destination), "input_manifest_sha256": input_manifest_sha,
            "tables": audits, "files": len(output_files) + 1}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(normalize_package(a.input, a.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
