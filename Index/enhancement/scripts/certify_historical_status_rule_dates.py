"""Add retrospective rule-based interpretations without changing native flags."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_status_rules import rule_based_implementation_date, compact
from index_build.sources import digest


def run(base, census, source_roots, plan, output):
    if output.exists():
        raise ValueError('Use a fresh historical-rule date evidence packet')
    for root in [base, census, *source_roots]:
        validate_files(root)
    config = json.loads(plan.read_text())
    if config['scope'] != 'retrospective_historical_rule_and_explicit_issuer_halt_resume_only':
        raise ValueError('Historical-rule source plan scope changed')
    sources = {}
    for root in source_roots:
        for r in json.loads((root / 'receipts.json').read_text()):
            if r['status'] != 'CAPTURED_NOT_ADMITTED':
                continue
            if r['id'] in sources:
                raise ValueError('Duplicate historical-rule source ID')
            if r.get('http_status') != 200 or r.get('final_url') != r['url']:
                raise ValueError('Missing direct original HTTP response')
            if urlparse(r['url']).hostname not in ['www.szse.cn', 'docs.static.szse.cn', 'www.sse.com.cn']:
                continue  # An unofficial reproduction is not an exchange original.
            raw, text = root / 'original' / (r['id'] + '.bin'), root / 'text' / (r['id'] + '.txt')
            if digest(raw) != r['document_sha256'] or digest(text) != r['text_sha256']:
                raise ValueError('Original historical-rule evidence changed')
            sources[r['id']] = dict(r, body=text.read_text())
    original = pd.read_csv(census / 'parsed_contemporaneous_events.csv')
    proofs = pd.read_csv(base / 'official_effective_date_adjudications.csv').to_dict('records')
    decisions = []
    for c in config['cases']:
        try:
            rows = original.loc[original.instrument_id.eq(c['instrument_id']) & original.article_code.eq(c['issuer_article'])
                                & original.effective_date.eq(c['original_declared_effective_date'])]
            if rows.empty:
                raise ValueError('No exact original issuer interpretation')
            row = rows.iloc[0]
            text = Path(row.source_root) / 'text' / (c['issuer_article'] + '.txt')
            if digest(text) != row.text_sha256 or row.is_st != 1:
                raise ValueError('Original issuer text/state changed')
            rule = config['rules'][c['rule_id']]
            source = sources[rule['source_id']]
            if source['document_format'] not in ['DOC', 'DOCX', 'PDF']:
                raise ValueError('Not the complete original rule document')
            ids = {rule['source_id']}
            for support in rule['support']:
                item = sources[support['source_id']]
                if any(phrase not in compact(item['body']) for phrase in support['phrases']):
                    raise ValueError('Historical publication/edition support missing')
                ids.add(support['source_id'])
            transition = None
            if rule.get('transition_source_id'):
                transition = sources[rule['transition_source_id']]['body']
                ids.add(rule['transition_source_id'])
            proof = rule_based_implementation_date(text.read_text(), source['body'], c['instrument_id'],
                row.notice_date, c['original_declared_effective_date'], rule, transition)
            # Retain excerpt privately; public proof carries its digest and rule location.
            excerpt = proof.pop('source_rule_excerpt')
            proof['source_rule_excerpt_sha256'] = __import__('hashlib').sha256(excerpt.encode()).hexdigest()
            proofs.append(dict(instrument_id=c['instrument_id'], original_declared_effective_date=c['original_declared_effective_date'],
                source_article_codes=c['issuer_article'], source_original_notice_date=row.notice_date,
                source_id=rule['source_id'], source_url=source['url'], source_document_sha256=source['document_sha256'],
                source_text_sha256=source['text_sha256'], source_original_document_format=source['document_format'],
                source_pdf_sha256=source['document_sha256'] if source['document_format'] == 'PDF' else None,
                source_table='historical_exchange_rule_and_explicit_issuer_schedule',
                source_support_ids=';'.join(sorted(ids)),
                source_support_document_hashes=';'.join(sources[i]['document_sha256'] for i in sorted(ids)),
                source_is_retrospective_not_contemporaneous_receipt=True,
                effective_date_from_explicit_implementation_column=False,
                historical_order_receipt_proved=False, may_use_as_contemporaneous_signal_proof=False, **proof))
            status, reason = 'HISTORICAL_RULE_AND_EXPLICIT_ISSUER_SCHEDULE_VERIFIED', None
        except (ValueError, KeyError, TypeError, OSError) as exc:
            status, reason = 'HISTORICAL_RULE_DATE_REQUIRES_REVIEW', str(exc)
        decisions.append(dict(**c, status=status, review_reason=reason))
    frame = pd.DataFrame(proofs)
    if frame.duplicated(['instrument_id', 'original_declared_effective_date']).any():
        raise ValueError('Competing or duplicate historical date adjudication')
    output.mkdir(parents=True)
    frame.to_csv(output / 'official_effective_date_adjudications.csv', index=False)
    pd.DataFrame(decisions).to_csv(output / 'historical_rule_date_reviews.csv', index=False)
    write(output / 'summary.json', dict(scope='retrospective_historical_rule_and_issuer_schedule_dates_only',
        adjudicated_cases=len(frame), new_rule_based_cases=len(frame) - len(pd.read_csv(base / 'official_effective_date_adjudications.csv')),
        statuses=pd.DataFrame(decisions).status.value_counts().to_dict(), new_fits=0, new_backtests=0,
        strategy_test_state='SEALED', native_flags_not_used_to_select_dates=True,
        source_manifests={str(p):digest(p / 'manifest.json') for p in [base, census, *source_roots]},
        source_plan_sha256=digest(plan), source_code_sha256=digest(Path(__file__))))
    (output / 'source_code').mkdir()
    for path in [plan, Path(__file__), Path(__import__('index_build.history_status_rules', fromlist=['x']).__file__)]:
        (output / 'source_code' / path.name).write_bytes(path.read_bytes())
    write(output / 'manifest.json', dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Historical rule date evidence', len(frame), ';', pd.DataFrame(decisions).status.value_counts().to_dict(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['base', 'census', 'plan', 'output']:
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--rule-sources', type=Path, action='append', required=True)
    a = p.parse_args()
    run(a.base, a.census, a.rule_sources, a.plan, a.output)
