"""Apply explicit exchange effective-date evidence while retaining issuer text."""
import re


def adjudicate_exchange_effective_dates(events,proofs):
    output=[dict(r) for r in events];ledger=[]
    groups={}
    for p in proofs:
        if p['source_table'] not in ['full_warning_withdrawal','delisting_risk_warning_implementation']:
            raise ValueError('A generic name-change date is not an implementation column')
        if p.get('effective_date_from_explicit_implementation_column') is not True:
            raise ValueError('Missing explicit official implementation column')
        if p.get('may_use_as_contemporaneous_signal_proof') is not False or p.get('historical_order_receipt_proved') is not False:
            raise ValueError('Retrospective exchange statistics are not order-time evidence')
        expected=0 if p['source_table']=='full_warning_withdrawal' else 1
        if p['is_st']!=expected:raise ValueError('Official table and risk state disagree')
        if not p['source_original_notice_date']<=p['effective_date']<'2025-01-01':raise ValueError('Invalid historical implementation timeline')
        key=(p['instrument_id'],p['original_declared_effective_date'])
        groups.setdefault(key,[]).append(p)
    for (code,old_date),group in groups.items():
        dates={p['effective_date'] for p in group};states={p['is_st'] for p in group}
        if len(dates)!=1 or len(states)!=1:raise ValueError('Conflicting official implementation dates or states')
        official=next(iter(dates));state=next(iter(states))
        articles={v.strip() for p in group for v in re.split('[,;]',p['source_article_codes']) if v.strip()}
        matched=0
        for row in output:
            if (row['instrument_id'],row['effective_date'])!=(code,old_date) or row['article_code'] not in articles:continue
            if row['is_st']!=state:raise ValueError('Date evidence cannot change an issuer risk-state decision')
            if row['notice_date']>official:raise ValueError('Original notice postdates the official effective day')
            ledger.append(dict(instrument_id=code,article_code=row['article_code'],original_effective_date=old_date,
                official_effective_date=official,is_st=state,
                official_source_ids=';'.join(sorted({p['source_id'] for p in group})),
                official_source_pdf_hashes=';'.join(sorted({p['source_pdf_sha256'] for p in group})),
                old_interpretation_retained=True,native_flag_consulted=False,
                may_use_as_contemporaneous_signal_proof=False))
            row.update(original_unadjudicated_effective_date=old_date,effective_date=official,
                effective_date_source_mode='retrospective_explicit_exchange_implementation_column',
                may_use_as_contemporaneous_signal_proof=False)
            matched+=1
        if not matched:raise ValueError('Official date proof has no matching original issuer interpretation')
    return output,ledger
