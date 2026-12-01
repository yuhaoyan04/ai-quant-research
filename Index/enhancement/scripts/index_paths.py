"""Paths for index research modules and their shared workspace."""

from pathlib import Path

ENHANCEMENT = Path(__file__).resolve().parents[1]
INDEX = ENHANCEMENT.parent
REPLICATION = INDEX / "replication"
WORKSPACE = INDEX.parent
