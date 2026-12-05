"""Run the same planned comparisons with corrected known-closure valuations."""

import run_physical_matrix_v57 as runner
from replay_physical_v58 import setup
from audit_physical_replay_v58 import audit

if __name__ == "__main__":
    runner.physical.setup = setup
    runner.audit = audit
    runner.main()
