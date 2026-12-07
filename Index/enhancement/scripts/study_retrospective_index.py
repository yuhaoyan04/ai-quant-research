"""Reconstruct CSI 1000 using corrected official events, without a trading-admission claim."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.csi1000_history import (
    capital_values, chart, load_event_inputs, replay, report_outputs, required_prices, schedule,
)
from index_build.sources import digest
from index_build.weekly_enhancement import rebalance_dates
from index_build.early_membership import validated_reviews
from check_historical_inputs import INCEPTION, DAILY_SOURCE, audit_prices, input_data, maintenance_scope
import replicate_index_nav as accounting
from repair_csi1000_readiness import event_inventory, selected_snapshots
from index_paths import REPLICATION


def corrected_reviews(events, coverage, snapshots):
    """Apply verified announcement deltas; later snapshots only checked by event_inventory."""
    result = {}
    for event in events:
        if event.effective_date not in coverage.index:
            continue
        before = snapshots[coverage.at[event.effective_date, 'prior_snapshot_date']]
        members = (before - event.remove) | event.add
        if not event.remove <= before or event.add & before or len(members) != 1000:
            raise ValueError(f'Invalid announced constituent delta on {event.effective_date}')
        result[event.effective_date] = pd.Index(sorted(members))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=INCEPTION)
    parser.add_argument('--stocks', type=Path, default=DAILY_SOURCE)
    parser.add_argument('--capital', type=Path, default=REPLICATION / 'data/benchmark_v1')
    parser.add_argument('--amendments', type=Path,
                        default=REPLICATION / 'data/official-csi-announcements-20261207')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--early-membership',type=Path,
                        help='Optional independent provider interval evidence for the first two reviews')
    parser.add_argument('--launch-notice',type=Path,
                        default=REPLICATION/'data/official-csi-announcements-20261207/2998.json')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory; previous experiments are immutable')
    args.output.mkdir(parents=True)
    inputs = [args.archive / 'manifest.json', args.archive / 'complete_weight_snapshots.parquet',
              args.archive / 'index_daily.csv', args.archive / 'calendar.csv',
              args.archive / 'replication/official_regular_review_membership_checked.parquet',
              args.archive / 'replication/official_regular_review_coverage.csv',
              args.archive / 'replication/official_regular_review_changes.csv',
              args.stocks / 'manifest.json', args.capital / 'csi1000_temporary_events.csv']
    inputs += sorted(args.amendments.glob('*'))
    inputs += [Path(__file__), Path(accounting.__file__)]
    import index_build.csi1000_history as history_code
    import repair_csi1000_readiness as event_code
    inputs += [Path(history_code.__file__), Path(event_code.__file__)]
    if args.early_membership is not None:
        import index_build.early_membership as early_code
        inputs += [args.early_membership/'provider_records.json',args.launch_notice,Path(early_code.__file__)]
    (args.output / 'protocol.json').write_text(json.dumps({
        'scope': 'retrospective_index_reconstruction', 'index_code': '000852',
        'formal_trading_admission': False, 'future_weights_backfilled': False,
        'official_returns_used_to_fit_weights': False,
        'variants': ['previous_verified_events', 'corrected_official_events']+
                    (['exact_provider_early','rule_inferred_early'] if args.early_membership else []),
        'early_membership_uses_rule_inference':args.early_membership is not None,
        'annualization': 252, 'inputs_sha256': {str(p): digest(p) for p in inputs},
    }, indent=2) + '\n')
    index, months, weights, sessions = input_data(args.archive)
    index, _ = maintenance_scope(index, months)
    official = index.loc[index.index_code.eq('000852')]
    dates = official.trade_date.tolist()
    weights = weights.loc[weights.index_code.eq('000852') & weights.weight_as_of.isin(dates)]
    old_reviews, coverage, temporary = load_event_inputs(args.archive, args.capital / 'csi1000_temporary_events.csv')
    snapshots = selected_snapshots(weights)
    events, checks = event_inventory(args.archive, pd.Index(sessions), snapshots, args.amendments)
    new_reviews = corrected_reviews(events, coverage, snapshots)
    schedules = {name: schedule(dates, weights, reviews, temporary) for name, reviews in
                 [('previous_verified_events', old_reviews), ('corrected_official_events', new_reviews)]}
    early_checks=None
    if args.early_membership is not None:
        exact,exact_checks=validated_reviews(args.archive,weights,args.early_membership,args.launch_notice)
        inferred,inferred_checks=validated_reviews(args.archive,weights,args.early_membership,args.launch_notice,
                                                    allow_exclusion_inference=True)
        schedules['exact_provider_early']=schedule(dates,weights,{**new_reviews,**exact},temporary)
        schedules['rule_inferred_early']=schedule(dates,weights,{**new_reviews,**inferred},temporary)
        early_checks=pd.concat([exact_checks.assign(variant='exact_provider_early'),
                                inferred_checks.assign(variant='rule_inferred_early')],ignore_index=True)
        early_checks.to_csv(args.output/'early_membership_checks.csv',index=False)
    primary_variant=list(schedules)[-1]
    requests = required_prices(dates, schedules)
    cache = args.output / 'audited_prices'
    cache.mkdir()
    print(f'Auditing {len(requests):,} constituent-price requests', flush=True)
    audit_prices(args.archive, args.stocks, cache, requests, sessions)
    panel = accounting.read_price_panels(cache)
    windows = {(anchor, day): rows.set_index('instrument_id', verify_integrity=True)[accounting.RETURN_COLUMNS]
               for (anchor, day), rows in panel.groupby(['weight_as_of', 'trade_date'], sort=False)}
    del panel, requests
    capital, capital_source = capital_values(args.capital, args.stocks, schedules[primary_variant])
    actions = accounting.capital_events(args.capital)
    research_sessions = pd.Index([d for d in dates if '2020-01-01' <= d <= '2024-12-31'])
    weekly = rebalance_dates(pd.Index(sessions), research_sessions[0], research_sessions[-1])
    # Official review dates are exported as well, without introducing month-end strategy trades.
    capture = weekly | {e.effective_date for e in events if e.effective_date in research_sessions}
    books = []

    def observe(day, book, phase):
        if day in capture and phase == 'reference_close':
            books.append(book.rename('benchmark_weight').rename_axis('instrument_id').reset_index().assign(
                trade_date=day, weight_phase=phase, source_status='reconstructed',
                publication_before_execution_verified=False))

    results, targets = [], []
    for name, updates in schedules.items():
        daily, book = replay(name, dates, updates, windows, actions, capital, temporary, accounting,
                             book_observer=observe if name == primary_variant else None)
        results.append(daily)
        targets.append(book)
    daily, metrics = report_outputs(pd.concat(results, ignore_index=True), official)
    daily.to_csv(args.output / 'daily.csv', index=False)
    metrics.to_csv(args.output / 'metrics.csv', index=False)
    pd.concat(targets, ignore_index=True).to_parquet(args.output / 'event_targets.parquet', index=False)
    pd.concat(books, ignore_index=True).to_parquet(args.output / 'weekly_benchmark.parquet', index=False)
    checks.to_csv(args.output / 'official_event_checks.csv', index=False)
    rolling = daily.assign(rolling_te=lambda x: x.groupby('variant').total_active.transform(
        lambda r: r.rolling(63, min_periods=63).std() * np.sqrt(252)))
    rolling[['trade_date', 'variant', 'rolling_te']].to_csv(args.output / 'rolling_te.csv', index=False)
    attribution = daily.assign(squared_error=lambda x: x.total_active**2).groupby(
        ['variant', 'last_update', 'update_type']).agg(days=('trade_date', 'size'),
        squared_error=('squared_error', 'sum'), mean_error=('total_active', 'mean')).reset_index()
    attribution.to_csv(args.output / 'error_attribution.csv', index=False)
    chart(daily, args.output / 'comparison.png')
    summary = {'scope': 'retrospective_index_reconstruction', 'source_status': 'reconstructed',
               'first_close': dates[0], 'last_close': dates[-1], 'expected_returns': len(dates)-1,
               'old_review_events': len(old_reviews), 'corrected_review_events': len(new_reviews),
               'primary_variant':primary_variant,
               'provider_early_events':0 if early_checks is None else len(inferred),
               'rule_inferred_security_dates':0 if early_checks is None else int(inferred_checks.rule_inferred_date.sum()),
               'early_original_official_annex_recovered':False,
               'temporary_events': len(temporary), 'capital_source': capital_source,
               'all_sessions_reconstructed': bool(metrics.returns.eq(len(dates)-1).all()),
               'formal_trading_admission': False, 'weekly_target_dates': len(capture),
               'future_weights_backfilled': False, 'official_returns_used_to_fit_weights': False,
               'metrics': metrics.to_dict('records'),
               'outputs_sha256': {p.name: digest(p) for p in args.output.glob('*') if p.is_file()}}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(metrics.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
