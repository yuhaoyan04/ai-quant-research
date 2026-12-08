"""Conservative ordinary cash-only issuer plans, with explicit date roles."""
from datetime import date
from decimal import Decimal
import re
import unicodedata

from .history_distributions import cash_per_share_from_explicit_clause
from .announcement_text import remove_page_footer_inside_date


def distribution_calendar_evidence(text):
    """Keep all literal date candidates and adjudicate only source-local chronology."""
    derived=remove_page_footer_inside_date(text)
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',derived))
    # A correction can reproduce both old/new dates followed by the full
    # replacement announcement. Only that explicitly labelled replacement
    # controls; retain all preceding date candidates in the evidence ledger.
    replacement=list(re.finditer(r'调整后的《[^》]{0,80}(?:权益分派|分红派息)实施公告》如下[:：]',s))
    prior=None
    if len(replacement)==1:
        cut=replacement[0]
        prior=distribution_calendar_evidence(s[:cut.start()])
        s=s[cut.end():]
    roles={k:set() for k in
        ['registration_date','ex_date','cash_payment_date','share_listing_date','share_credit_date']}
    literal=r'(20\d{2})年(\d{1,2})月(\d{1,2})日'
    ex_label=r'(?:除权除息日|除权日\(除息日\)|除权\((?:除)?息\)日|除息日|除权日)'
    patterns=dict(registration_date=r'(?:股权|权益|存托凭证)登记日(?:均)?(?:为)?[:：]?'+literal,
        ex_date=ex_label+r'(?:及现金红利发放日)?(?:均)?(?:为)?[:：]?'+literal,
        cash_payment_date=r'(?:(?:现金红利|现金分红)将于|(?:现金)?红利发放日(?:均)?(?:为)?[:：]?)'+literal,
        share_listing_date=r'无限售条件流通股的起始交易日为'+literal,
        share_credit_date=r'本次所转(?:增)?股于'+literal+r'直接记入股东证券账户')
    for key,pattern in patterns.items():
        for m in re.finditer(pattern,s):
            try:roles[key].add(date(*map(int,m.groups())).isoformat())
            except ValueError:roles[key].add('INVALID_DATE')
    slash=r'(20\d{2})/(\d{1,2})/(\d{1,2})'
    headers=[(r'股份类别股权登记日最后交易日除权\(息\)日现金红利发放日',r'A股'+slash+r'[—－-]'+slash+slash),
             (r'(?:股权|存托凭证)登记日除权\(息\)日现金红利发放日',slash+slash+slash)]
    for header,row in headers:
        for table in re.finditer(header,s):
            m=re.match(row,s[table.end():table.end()+240])
            if not m:continue
            for i,key in enumerate(['registration_date','ex_date','cash_payment_date']):
                try:roles[key].add(date(*map(int,m.groups()[i*3:i*3+3])).isoformat())
                except ValueError:roles[key].add('INVALID_DATE')
    # An explicitly headed five-column equity table includes listing and cash
    # payment separately; the placeholder is the last-trading-day column.
    header=r'股份类别股权登记日最后交易日除权\(息\)日新增无限售条件流通股份上市日现金红利发放日'
    for table in re.finditer(header,s):
        m=re.match(r'A股'+slash+r'[—－-]'+slash+slash+slash,s[table.end():table.end()+240])
        if not m:continue
        for i,key in enumerate(['registration_date','ex_date','share_listing_date','cash_payment_date']):
            try:roles[key].add(date(*map(int,m.groups()[i*3:i*3+3])).isoformat())
            except ValueError:roles[key].add('INVALID_DATE')
    # An explicit clause can restate the ex date, e.g. "本次权益分派除权除息
    # 之日(即2026年4月29日)". It supplies a date, never registration+one-day.
    for m in re.finditer(r'本次权益分派除权除息之日\(即'+literal+r'\)',s):
        try:roles['ex_date'].add(date(*map(int,m.groups())).isoformat())
        except ValueError:roles['ex_date'].add('INVALID_DATE')
    selected={k:next(iter(v)) if len(v)==1 and 'INVALID_DATE' not in v else None for k,v in roles.items()}
    rejected=[];reg=selected['registration_date'];pay=selected['cash_payment_date']
    if reg and 'INVALID_DATE' not in roles['ex_date']:
        valid={v for v in roles['ex_date'] if reg<v and (not pay or v<=pay)}
        rejected=sorted(roles['ex_date']-valid)
        selected['ex_date']=next(iter(valid)) if len(valid)==1 else None
    candidates={k:sorted(v | set(prior['source_date_candidates'][k] if prior else [])) for k,v in roles.items()}
    return dict(fields=selected,source_date_candidates=candidates,
        explicit_replacement_implementation_scope_applied=prior is not None,
        superseded_preface_date_candidates=prior['source_date_candidates'] if prior else {},
        ex_dates_outside_current_registration_payment_interval=rejected,
        derived_date_footer_recovery_applied=derived!=text,calendar_selected_without_native_date_or_price=True)


def explicit_distribution_date_roles(text):
    """Read literal roles; credit dates never stand for listing dates."""
    return distribution_calendar_evidence(text)['fields']


def comparable_cash_fields(record):
    return tuple(Decimal(str(record[k])) for k in ['cash','stock','reserve'])+tuple(record[k] for k in ['ex_date','registration_date','cash_payment_date'])


def corrected_cash_payment_versions(records,correction_bodies):
    """Resolve only explicit issuer payment-date corrections, retaining old rows.

    A later article ID or a vendor-agreeing number supplies no priority.
    The correction memo must identify the old announcement and print both
    payment dates; the updated full plan must agree in every other field.
    """
    updated=[r for r in records if re.search(r'\(更正后\)\s*$',unicodedata.normalize('NFKC',r.get('source_notice_title','')))]
    old=[r for r in records if r not in updated]
    if len(updated)!=1 or not old:return records,[]
    current=updated[0];prior_days={r['cash_payment_date'] for r in old}
    if len(prior_days)!=1 or current['cash_payment_date'] in prior_days:return records,[]
    if any(comparable_cash_fields(r)[:-1]!=comparable_cash_fields(current)[:-1] or
           r['notice_date']>current['notice_date'] for r in old):return records,[]
    for memo in correction_bodies:
        s=re.sub(r'\s+','',unicodedata.normalize('NFKC',memo['body']))
        split=re.split(r'更正后[:：]',s,maxsplit=1)
        if len(split)!=2 or '更正前:' not in split[0]:continue
        literal=r'现金红利将于(20\d{2})年(\d{1,2})月(\d{1,2})日'
        def dates(t):return {date(*map(int,m.groups())).isoformat() for m in re.finditer(literal,t)}
        if dates(split[0])!=prior_days or dates(split[1])!={current['cash_payment_date']}:continue
        if not all(r.get('announcement_no') and r['announcement_no'] in split[0] for r in old):continue
        if not current['notice_date']<=memo['notice_date']<=current['registration_date']:continue
        return [current],[dict(article_code=r['article_code'],superseded_by=current['article_code'],
            correction_article=memo['article_code'],old_payment_date=r['cash_payment_date'],new_payment_date=current['cash_payment_date'],
            reason='explicit_issuer_correction_memo_and_updated_full_plan_all_other_fields_equal') for r in old]
    return records,[]


def ordinary_cash_implementation(text):
    """Reject differential/stock/reorganization plans instead of guessing zeros.

    The complete declared scheme supplies zero stock legs; a second source
    must still corroborate all allocation fields in the caller's audit.
    """
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',text))
    if any(k in s for k in ['差异化分红送转:是','重整计划','差异化权益分派','差异化分红实施']):return None
    sh=re.search(r'二[、.]分配方案(.*?)(?=三[、.]相关日期)',s)
    sz=re.search(r'([一二])[、.](?:本次实施的|本次)?(?:权益分派方案|利润分配方案)(.*?)(?=[二三][、.])',s)
    section=sh or sz
    if section is None:return None
    plan=sh[1] if sh else sz[2]
    if '全体股东' not in (plan if sh else s):return None
    if any(k in plan for k in ['部分股东','不参与','不参加','另行分配','美元','港元']):return None
    # Even negative stock descriptions remain unsupported here. They cannot
    # conceal an unparsed positive stock leg after an inline tax parenthesis.
    if any(k in plan for k in ['转增','送红股','送股','配股']):return None
    before_tax=re.split(r'\(含税|扣税后|扣税说明',plan,maxsplit=1)[0]
    cash=cash_per_share_from_explicit_clause(before_tax)
    if cash is None or cash<=0:return None
    def iso(parts):
        try:return date(*map(int,parts)).isoformat()
        except ValueError:return None
    roles={}
    if sh:
        if '差异化分红送转:否' not in s:return None
        date_slash=r'(20\d{2})/(\d{1,2})/(\d{1,2})'
        header=r'股份类别股权登记日最后交易日除权\(息\)日现金红利发放日'
        for table in re.finditer(header,s):
            tail=s[table.end():table.end()+240]
            m=re.match(r'A股'+date_slash+r'[—－-]'+date_slash+date_slash,tail)
            if m:
                values=tuple(iso(m.groups()[i:i+3]) for i in [0,3,6])
                if None in values:return None
                if roles and tuple(roles.values())!=values:return None
                roles=dict(zip(['registration_date','ex_date','cash_payment_date'],values))
        # Some single-share-class issuers omit the class and last-trade column.
        for table in re.finditer(r'股权登记日除权\(息\)日现金红利发放日',s):
            m=re.match(date_slash+date_slash+date_slash,s[table.end():table.end()+150])
            if m:
                values=tuple(iso(m.groups()[i:i+3]) for i in [0,3,6])
                if None in values or (roles and tuple(roles.values())!=values):return None
                roles=dict(zip(['registration_date','ex_date','cash_payment_date'],values))
    else:
        literal=r'(20\d{2})年(\d{1,2})月(\d{1,2})日'
        patterns=dict(registration_date=r'股权登记日(?:为)?[:：]?'+literal,
            ex_date=r'除权除息日(?:为)?[:：]?'+literal,
            cash_payment_date=r'(?:(?:现金红利|现金分红)将于|红利发放日[:：]?)'+literal)
        for key,pattern in patterns.items():
            values={iso(m.groups()) for m in re.finditer(pattern,s)}
            if len(values)!=1 or None in values:return None
            roles[key]=next(iter(values))
    if len(roles)!=3 or not roles['registration_date']<roles['ex_date']<=roles['cash_payment_date']:return None
    return dict(source_kind='issuer_implementation',plan=None,cash=str(cash),stock='0',reserve='0',
        **roles,share_listing_date=None,share_credit_date=None,issuer_full_plan_section=plan,
        stock_zeros_basis='complete_ordinary_cash_only_scheme_then_independent_corroboration_required',
        source_is_not_original_historical_receipt=True,full_physical_account_admission=False)
