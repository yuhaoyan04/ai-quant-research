"""Reuse the data-free exporter validator, routing all receipts into V86 only."""
import validate_public_v82 as validator
from research_residual_amplitude_v86 import B, save
from quant_research.strict_integrity import sha256


def main():
    validator.B = B
    validator.main()
    save(B / "public_validation_dispatch.json", dict(source_sha256=sha256(__file__),
        reused_validator_sha256=sha256(validator.__file__), receipt_destination=str(B),
        parent_receipts_mutated=False))


if __name__ == "__main__": main()
