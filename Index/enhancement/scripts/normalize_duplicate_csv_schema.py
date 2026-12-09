#!/usr/bin/env python3
"""Strictly merge repeated CSV columns without changing the source file.

Repeated exact headers and pandas-mangled ``name.1`` headers are grouped.
Blank/nonblank and identical nonblank cells can be merged. Conflicting
nonblank values abort normalization and are written to a separate report.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_names(headers):
    names = set(headers)
    canonical = []
    for name in headers:
        match = re.fullmatch(r"(.+)\.(\d+)", name)
        canonical.append(match.group(1) if match and match.group(1) in names else name)
    return canonical


def inspect_csv(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
        except StopIteration:
            raise ValueError("empty CSV")
        canonical = _canonical_names(headers)
        groups = {}
        for i, name in enumerate(canonical):
            groups.setdefault(name, []).append(i)
        duplicate_groups = {name: ix for name, ix in groups.items() if len(ix) > 1}
        keep_indices = [ix[0] for ix in groups.values()]
        output_headers = [canonical[i] for i in keep_indices]
        conflicts = []
        row_count = 0
        merge_cells = 0
        equal_cells = 0
        normalized_rows = []
        key_names = {"instrument_id", "trade_date", "event_id", "symbol", "date"}
        for row_number, row in enumerate(reader, start=2):
            row_count += 1
            if len(row) != len(headers):
                raise ValueError(f"row {row_number} has {len(row)} cells; expected {len(headers)}")
            values_out = []
            row_key = {h: row[i] for i, h in enumerate(headers) if h in key_names}
            for name, ix in groups.items():
                nonblank = [(headers[i], row[i]) for i in ix if row[i].strip()]
                unique = {value for _, value in nonblank}
                if len(unique) > 1:
                    conflicts.append({
                        "row_number": row_number,
                        "key": row_key,
                        "canonical_field": name,
                        "columns": [{"header": headers[i], "value": row[i]} for i in ix],
                    })
                    values_out.append("")
                else:
                    if len(ix) > 1:
                        if len(nonblank) > 1:
                            equal_cells += 1
                        elif len(nonblank) == 1:
                            merge_cells += 1
                    values_out.append(nonblank[0][1] if nonblank else "")
            normalized_rows.append(values_out)
    return {
        "source": str(path), "source_sha256": sha256(path),
        "input_columns": len(headers), "output_columns": len(output_headers),
        "rows": row_count,
        "duplicate_groups": {name: [headers[i] for i in ix] for name, ix in duplicate_groups.items()},
        "merged_blank_to_nonblank_cells": merge_cells,
        "identical_nonblank_duplicate_cells": equal_cells,
        "conflicts": conflicts,
        "output_headers": output_headers,
        "normalized_rows": normalized_rows,
    }


def normalize(input_path, output_path=None, conflict_report=None, check_only=False):
    source_path = Path(input_path).resolve()
    if output_path is not None and Path(output_path).resolve() == source_path:
        raise ValueError("normalized output must not overwrite source")
    report = inspect_csv(input_path)
    report_path = Path(conflict_report) if conflict_report else Path(str(input_path) + ".schema-conflicts.json")
    if report_path.resolve() == source_path:
        raise ValueError("conflict report must not overwrite source")
    if report["conflicts"]:
        conflict_payload = {k: v for k, v in report.items() if k != "normalized_rows"}
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(conflict_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise ValueError(f"{len(report['conflicts'])} conflicting duplicate cells; raw input preserved; report={report_path}")
    if not check_only:
        if output_path is None:
            raise ValueError("output_path is required unless check_only=True")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(report["output_headers"])
            writer.writerows(report["normalized_rows"])
        report["output"] = str(output_path)
        report["output_sha256"] = sha256(output_path)
    report.pop("normalized_rows", None)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--conflict-report", type=Path)
    p.add_argument("--check", action="store_true", help="validate/merge in memory without writing normalized CSV")
    a = p.parse_args()
    try:
        result = normalize(a.input, a.output, a.conflict_report, check_only=a.check)
    except ValueError as exc:
        p.exit(2, f"error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
