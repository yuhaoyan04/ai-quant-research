"""Publish the single report for the terminal-date corrected account release."""

from quant_research.ingest import ROOT
from publish_physical_progress_v56 import main

if __name__ == "__main__":
    main(
        replay_root=ROOT / "data/processed/a_share_physical_replays_v58_working",
        terminal_correction=True,
    )
