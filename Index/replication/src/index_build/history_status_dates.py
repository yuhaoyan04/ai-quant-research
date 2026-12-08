"""Apply explicit exchange effective-date evidence while retaining issuer text."""
import re
from datetime import date
import unicodedata
from urllib.parse import urlparse


def explicit_regulatory_implementation_dates(issuer_text,exchange_text,instrument_id,official_url):
    host=urlparse(official_url).hostname
    if host not in ['www.szse.cn','www.sse.com.cn'] or '/disclosure/' not in urlparse(official_url).path:
        raise ValueError('A mirror or third-party printout is not direct exchange authority')
    def compact(value):return re.sub(r'\s+','',unicodedata.normalize('NFKC',value))
    first=issuer_text.split('\f',1)[0];code=re.search(r'(?:证券|股票)代码[:：]?(\d{6})',compact(first))
    if code is None or code[1]!=instrument_id[3:]:raise ValueError('Original issuer code mismatch')
    names={compact(line) for line in first.splitlines() if re.fullmatch(r'[A-Za-z\u4e00-\u9fff()·]{4,60}股份有限公司',compact(line))}
    if len(names)!=1:raise ValueError('Missing unique original legal entity heading')
    name=next(iter(names));s=compact(exchange_text)
    if '关于'+name+'股票终止上市的公告' not in s or '本所决定公司股票终止上市' not in s:
        raise ValueError('Not the actual exchange regulatory decision for this issuer')
    if not any(v in s for v in ['深圳证券交易所','上海证券交易所']):raise ValueError('Missing exchange authority')
    pattern=(r'(20\d{2})年(\d{1,2})月(\d{1,2})日[,，]'+re.escape(name)+
        r'(?:\([^)]*\))?[^。]{0,180}(?:公司|你公司)股票交易被实施退市风险警示。')
    values=set()
    for m in re.finditer(pattern,s):values.add(date(*map(int,m.groups())).isoformat())
    if len(values)!=1:raise ValueError('No unique literal past implementation statement')
    return dict(issuer_legal_name=name,effective_date=next(iter(values)),is_st=1,
        exchange_authority_verified=True,exact_legal_identity_bridge_verified=True,
        explicit_regulatory_implementation_statement_verified=True,
        native_flag_used_to_choose_official_date=False)


def adjudicate_exchange_effective_dates(events,proofs):
    output=[dict(r) for r in events];ledger=[]
    groups={}
    for p in proofs:
        if p['source_table'] not in ['full_warning_withdrawal','delisting_risk_warning_implementation','exchange_regulatory_notice_explicit_implementation','historical_exchange_rule_and_explicit_issuer_schedule','later_issuer_explicit_implementation_and_original_schedule']:
            raise ValueError('A generic name-change date is not an implementation column')
        regulatory=p['source_table']=='exchange_regulatory_notice_explicit_implementation'
        rule_based=p['source_table']=='historical_exchange_rule_and_explicit_issuer_schedule'
        later_issuer=p['source_table']=='later_issuer_explicit_implementation_and_original_schedule'
        if not regulatory and not rule_based and not later_issuer and p.get('effective_date_from_explicit_implementation_column') is not True:
            raise ValueError('Missing explicit official implementation column')
        if p.get('may_use_as_contemporaneous_signal_proof') is not False or p.get('historical_order_receipt_proved') is not False:
            raise ValueError('Retrospective exchange statistics are not order-time evidence')
        expected=0 if p['source_table']=='full_warning_withdrawal' else 1
        if regulatory and (p.get('exchange_authority_verified') is not True or p.get('exact_legal_identity_bridge_verified') is not True or
            p.get('explicit_regulatory_implementation_statement_verified') is not True):
            raise ValueError('Regulatory notice requires direct exchange authority and exact legal-entity identity')
        if regulatory and (not isinstance(p.get('source_document_sha256'),str) or len(p['source_document_sha256'])!=64):
            raise ValueError('Missing actual regulatory document hash')
        if rule_based:
            for key in ['explicit_issuer_one_day_halt_verified','explicit_issuer_resumption_and_implementation_verified',
                        'historical_rule_period_and_category_verified']:
                if p.get(key) is not True:raise ValueError('Missing applicable historical rule and explicit issuer schedule')
            for key in ['source_document_sha256','source_rule_excerpt_sha256']:
                if not isinstance(p.get(key),str) or not re.fullmatch('[0-9a-f]{64}',p[key]):raise ValueError('Missing historical rule source binding')
            if not p.get('source_rule_clause') or not p.get('source_support_document_hashes'):
                raise ValueError('Missing historical edition, clause or publication proof')
        if later_issuer:
            for key in ['exact_legal_identity_bridge_verified','explicit_later_issuer_past_implementation_verified','explicit_original_issuer_schedule_corroborated']:
                if p.get(key) is not True:raise ValueError('Later issuer fact requires exact identity, actual implementation and original schedule')
            if p.get('exchange_authority_verified') is not False:raise ValueError('An issuer original is not an exchange regulatory decision')
            if not isinstance(p.get('source_document_sha256'),str) or not re.fullmatch('[0-9a-f]{64}',p['source_document_sha256']):raise ValueError('Missing later issuer original source binding')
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
                source_tables=';'.join(sorted({p['source_table'] for p in group})),
                official_source_document_hashes=';'.join(sorted({p.get('source_document_sha256') if isinstance(p.get('source_document_sha256'),str) else p['source_pdf_sha256'] for p in group})),
                official_source_pdf_hashes=';'.join(sorted({p['source_pdf_sha256'] for p in group if isinstance(p.get('source_pdf_sha256'),str)})),
                old_interpretation_retained=True,native_flag_consulted=False,
                may_use_as_contemporaneous_signal_proof=False))
            row.update(original_unadjudicated_effective_date=old_date,effective_date=official,
                effective_date_source_mode='retrospective_source_date_adjudication',
                may_use_as_contemporaneous_signal_proof=False)
            matched+=1
        if not matched:raise ValueError('Official date proof has no matching original issuer interpretation')
    return output,ledger
