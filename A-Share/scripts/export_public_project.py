"""Export code and readable research documentation, excluding all local datasets.

Use a separate destination. Never rewrites frozen research code or data artifacts.
"""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

SOURCE = Path(__file__).resolve().parents[1]
TOP_FILES = [
    "PROJECT.md",
    "README.md",
    "factors.md",
    "pyproject.toml",
    "requirements-dev.lock",
    ".python-version",
]
SUFFIXES = {
    "src": {".py"},
    "scripts": {".py", ".ps1", ".js"},
    "tests": {".py"},
    "config": {".yaml", ".csv"},
    "docs": {".md", ".png", ".html"},
}
IGNORED = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".venv"}
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)]+)\)")


def permitted(relative: Path) -> bool:
    if any(p in IGNORED or p.endswith(".egg-info") for p in relative.parts):
        return False
    if len(relative.parts) == 1:
        return relative.name in TOP_FILES
    if relative == Path("config/factor_catalog_v32.json"):
        return True
    return (
        relative.parts[0] in SUFFIXES and relative.suffix in SUFFIXES[relative.parts[0]]
    )


def export(destination: Path) -> dict:
    destination = destination.resolve()
    if (
        destination == SOURCE
        or SOURCE in destination.parents
        or destination in SOURCE.parents
    ):
        raise ValueError("Export must be outside the live A-Share project")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Choose an empty export destination")
    destination.mkdir(parents=True, exist_ok=True)
    for name in TOP_FILES:
        shutil.copy2(SOURCE / name, destination / name)
    # Traverse only explicit code/config/document roots; never walk the data lake.
    for root in SUFFIXES:
        for path in (SOURCE / root).rglob("*"):
            relative = path.relative_to(SOURCE)
            if path.is_file() and permitted(relative):
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    references = []
    image_count = 0
    for document in list(destination.rglob("*.md")):
        relative = document.relative_to(destination)
        original = SOURCE / relative

        def convert(match):
            nonlocal image_count
            image, label, target = match.groups()
            target = target.strip().strip("<>")
            if target.startswith(("http://", "https://", "mailto:", "#")):
                return match.group(0)
            path_part = target.split("#", 1)[0]
            if not path_part:
                return match.group(0)
            source = (original.parent / path_part).resolve()
            published = (document.parent / path_part).resolve()
            if (
                image
                and source.is_file()
                and source.suffix.lower() == ".png"
                and SOURCE / "data" in source.parents
            ):
                rel = source.relative_to(SOURCE / "data")
                out = Path("docs/figures/research") / rel
                copy = destination / out
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, copy)
                import os

                image_count += 1
                return f"![{label}]({os.path.relpath(copy,document.parent)})"
            if published.is_file() and (
                published == destination or destination in published.parents
            ):
                return match.group(0)
            try:
                path = str(source.relative_to(SOURCE))
            except ValueError:
                path = (
                    path_part
                    if not Path(path_part).is_absolute()
                    else Path(path_part).name
                )
            references.append(dict(document=str(relative), label=label, path=path))
            # Preserve the original artifact pointer in Markdown source without a dead GitHub link.
            safe = path.replace("--", "—")
            return f"{label}（本地归档）<!-- local-artifact: {safe} -->"

        text = LINK.sub(convert, document.read_text())
        if relative == Path("PROJECT.md"):
            first, rest = text.split("\n", 1)
            text = (
                first
                + "\n\n> 公开代码版：本仓库不分发本地行情、因子/标签表、预测、模型权重或逐笔账本。图表是报告展示用的汇总研究结果。“本地归档”对应路径保留在 Markdown 注释及 `docs/local-artifacts.json`，取得并重建相应数据后才能完整复核。\n"
                + rest
            )
        if relative.parts[:2] == ("docs", "archive"):
            text = (
                "> 历史资料，仅用于追溯旧研究；当前设置与结论以项目根目录的 PROJECT.md 为准。\n\n"
                + text
            )
        document.write_text(text)
    (destination / "docs/local-artifacts.json").write_text(
        json.dumps(
            {
                "scope": "Path index only; no dataset records or model payloads are included.",
                "artifacts": references,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    # Extra protection for common generated formats, independent of the parent repo.
    (destination / ".gitignore").write_text("""data/
run_logs/
reports/
.venv/
.env
.env.*
!.env.example
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
.ipynb_checkpoints/
*.log
*.pid
*.parquet
*.arrow
*.feather
*.npy
*.npz
*.pkl
*.pickle
*.joblib
*.h5
*.hdf5
*.zip
*.tar
*.tar.gz
""")
    files = [p for p in destination.rglob("*") if p.is_file()]
    assert not (destination / "data").exists()
    assert not any(
        p.suffix in {".parquet", ".npy", ".npz", ".pkl", ".joblib"} for p in files
    )
    return {
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "report_images": image_count,
        "local_artifact_references": len(references),
        "destination": str(destination),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.destination), ensure_ascii=False))
