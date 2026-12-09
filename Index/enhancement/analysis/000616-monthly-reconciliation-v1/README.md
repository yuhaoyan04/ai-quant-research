# 000616 November 2007 monthly reconciliation

This directory contains derived scalar data and a dependency-free CLI checker. It intentionally contains no PDF or copied web page.

## Recompute

From the repository root:

```sh
python Index/enhancement/analysis/000616-monthly-reconciliation-v1/reconcile.py --self-test
```

The default run also verifies SHA-256 and parsed values against the original coordinator package at `Index/enhancement/data/szse-000616-monthly-volume-review-20261209-v1`. Use `--no-source-check` to recompute only from the derived JSON. `--data PATH` and `--source-root PATH` can override locations.

## Derivation

The SZSE month tables display 88,750,000 shares at 10,000-share precision and RMB 1,766,644,700 at RMB 100 precision. For the other 21 report days, the SZSE daily archive displays 88,750,200 shares and RMB 1,766,643,600. The deliberately conservative residual bounds allow one full printed quantum for the month and one full daily quantum for every non-target date:

- 2007-11-09 volume: `[0, 11,900]` shares
- 2007-11-09 turnover: `[0, RMB 3,300]`

The separate Sina projection reports 19,600 shares and RMB 399,607 for the target date, both above these ceilings. Under aligned report scope, those values cannot be additional finalized target-day activity included in the monthly total. The monthly aggregate does not identify exact executions, reversals, cancellation, prices, or OHLC. The exact target-day amounts and final execution status remain `unknown`; a displayed `0.00` is retained as rounded source output and is not treated as exact zero.

## Provenance

`reconciliation.json` contains only dates, volume/turnover scalar values, units, source URLs, SHA-256 identifiers, and check values. Source hashes identify original source files in the separately preserved coordinator package. The official daily archive footer says volume and amount aggregate all trading methods; the official rule states block volume is included in daily volume. The monthly value table covers per-deal turnover buckets.
