"""Validate dated distribution fields without treating absent data as zero."""
from datetime import date
from decimal import Decimal,InvalidOperation
import re
import unicodedata


def cash_per_share_from_explicit_clause(clause):
    """Read one actual allocation statement; reject competing numeric clauses."""
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',clause));number=r'\d+(?:\.\d+)?'
    if any(k in s for k in ['虚拟','折算','摊薄','税后','扣税','美元','港元']):return None
    ten=list(re.finditer(rf'每10股(?:合并)?派(?:发|送)?(?:现金(?:红利|股利|分红))?(?:人民币)?({number})(?:元|(?=人民币现金))',s))
    one=list(re.finditer(rf'每股(?:(?:派发|派送|派)(?:现金(?:红利|股利))|现金(?:红利|股利))(?:人民币)?({number})元',s))
    values=[Decimal(m[1])/10 for m in ten]+[Decimal(m[1]) for m in one]
    return values[0] if len(values)==1 else None


def closed_per_ten_plan(text):
    """Parse an entire declared per-ten plan, excluding tax-only parentheses.

    A missing numerical field alone never implies zero. A complete scheme such
    as '10派4.1元' explicitly describes the allocation; partial prose, rights,
    foreign currency and repeated components are rejected.
    """
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',str(text)))
    if '(' in s:
        core,tail=s.split('(',1)
        if not tail.endswith(')') or not re.match(r'(?:含税|税前|扣税后|税后)',tail):return None
        if '(' in tail or re.search(r'送|转|派|配|股|权|另|其他',tail):return None
        s=core
    number=r'\d+(?:\.\d+)?';token=rf'(送|转增?|派)({number})(股|元)?'
    if not re.fullmatch(rf'10(?:{token})+',s):return None
    values={}
    for m in re.finditer(token,s[2:]):
        kind='转' if m[1].startswith('转') else m[1]
        if kind in values:return None
        if (kind=='派' and m[3]=='股') or (kind!='派' and m[3]=='元'):return None
        values[kind]=Decimal(m[2])/10
    return dict(cash=values.get('派',Decimal(0)),stock=values.get('送',Decimal(0)),reserve=values.get('转',Decimal(0)),
        full_plan=s,missing_components_are_defined_by_complete_plan=True)


def issuer_distribution_fields(text):
    """Extract the full shareholder plan section, excluding withholding tables.

    This deliberately supports the regular BSE implementation template only.
    Differential allocation and restructuring require a separate adjudication.
    """
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',text))
    section=re.search(r'一[、.]权益分派方案(.*?)(?=二[、.])',s)
    if section is None:return None
    plan=re.split(r'(?:2[、.]|\(?二\)?)扣税说明',section[1],maxsplit=1)[0]
    plan=plan.split('特殊情况说明',1)[0]
    # The parenthesis splits one reserve allocation into taxable/non-taxable
    # sources of capital. Verify its sum before removing repeated numbers.
    n=r'\d+(?:\.\d+)?'
    tax=rf'\(其中以股票发行溢价形成的资本公积金每10股转增({n})股[,，]不需要纳税[;；]以其他资本公积每10股转增({n})股(?:[,，]需要纳税)?\)'
    for m in list(re.finditer(tax,plan)):
        before=list(re.finditer(rf'每10股转增({n})股',plan[:m.start()]))
        if not before or Decimal(before[-1][1])!=Decimal(m[1])+Decimal(m[2]):return None
    plan=re.sub(tax,'',plan)
    if any(k in plan for k in ['差异化','部分股东','重整','其中']):return None
    # A full issuer plan must state the allocation to all entitled shareholders.
    if '全体股东' not in plan and '参与分配的股东' not in plan:return None
    if ('不参与' in plan or '不参加' in plan) and not ('回购' in plan and '参与分配的股东' in plan):return None
    components={};matches=list(re.finditer(r'每10股(?:派(?:发|送)?|送(?:红股)?|转增)(\d+(?:\.\d+)?)',plan))
    if not matches:return None
    for m in matches:
        prefix=m[0][:-len(m[1])];kind='cash' if '派' in prefix else 'reserve' if '转增' in prefix else 'stock'
        if kind in components:return None
        following=plan[m.end():m.end()+15]
        if kind=='cash' and not re.match(r'元(?:人民币)?(?:现金|\(含税|[。;；])',following):return None
        if kind!='cash' and not following.startswith('股'):return None
        components[kind]=str(Decimal(m[1])/10)
    # Unparsed share components must never be silently converted to zero.
    if ('转增' in plan and 'reserve' not in components) or ('送红股' in plan and 'stock' not in components):return None
    # A repeated page header can split "每10 / 股派...". Such partial
    # extraction must not turn an explicitly positive cash leg into zero.
    if 'cash' not in components and re.search(r'(?:派|派发|派送)(?:现金(?:红利|股利))?(?:人民币)?'+n+r'元',plan):return None
    if 'stock' not in components and re.search(r'(?:送|送红股|送股)'+n+r'股',plan):return None
    number=r'(20\d{2})年(\d{1,2})月(\d{1,2})日'
    def day(pattern):
        dates=set()
        for m in re.finditer(pattern+number,s):
            try:dates.add(date(*map(int,m.groups()[-3:])).isoformat())
            except ValueError:pass
        return next(iter(dates)) if len(dates)==1 else None
    result=dict(source_kind='issuer_implementation',plan=None,**{k:components.get(k,'0') for k in ['cash','stock','reserve']},
        ex_date=day(r'除权除息日(?:为)?[:：]?'),registration_date=day(r'(?:权益|股权)登记日(?:为)?[:：]?'),
        cash_payment_date=day(r'现金红利将于'),share_listing_date=day(r'(?:(?:新增股份|新增无限售条件流通股份|红股)(?:将)?于|无限售条件流通股的起始交易日为)'),
        share_credit_date=day(r'送\(转\)股于'),
        issuer_full_plan_section=plan,holder_scope='ordinary_eligible_shareholder_excluding_issuer_treasury',source_is_not_original_historical_receipt=True)
    return result


def reconcile_distribution_observations(observations):
    """Cross-check complete plans and explicit numbers before filling any field.

    Calendar fields are not inferred from price gaps. Missing components can
    only be established by an entire declared scheme, corroborated through a
    second source family. Credit dates never substitute for listing dates.
    Distinct same-day legs can be added only when another complete source
    independently covers their total; duplicate equal amounts are not counted.
    """
    tol=Decimal('0.000005');parsed=[];errors=[]
    for r in observations:
        if '重整' in str(r.get('leg_type','')) or '股改' in str(r.get('leg_type','')):
            return dict(status='NONORDINARY_HOLDER_ALLOCATION_REQUIRES_REVIEW',complete_dated_fields=False)
        plan=closed_per_ten_plan(r.get('plan',''));values={};explicit={}
        for k in ['cash','stock','reserve']:
            v=r.get(k)
            if v is None or str(v).strip() in {'','nan','None'}:continue
            try:n=Decimal(str(v))
            except InvalidOperation:errors.append('invalid_'+k);continue
            if not n.is_finite() or n<0:errors.append('invalid_'+k);continue
            explicit[k]=n
            if plan is not None and abs(n-plan[k])>tol:errors.append('plan_numeric_conflict_'+k)
        if plan is not None:values={k:plan[k] for k in ['cash','stock','reserve']}
        elif len(explicit)==3:values=explicit
        parsed.append(dict(record=r,values=values,explicit=explicit))
    if errors:return dict(status='PLAN_NUMERIC_SOURCE_CONFLICT',review_reasons=sorted(set(errors)),complete_dated_fields=False)
    legs={}
    for p in parsed:
        if p['record']['source_kind']!='cninfo' or not p['record'].get('leg_id'):continue
        if not p['values']:return dict(status='INCOMPLETE_CNINFO_LEG_FIELDS',complete_dated_fields=False)
        key=p['record']['leg_id'];v=tuple(p['values'][k] for k in ['cash','stock','reserve'])
        if key in legs and any(abs(a-b)>tol for a,b in zip(legs[key],v)):
            return dict(status='SAME_LEG_CONFLICTING_SOURCE_REVISIONS',complete_dated_fields=False)
        legs[key]=v
    full=[p for p in parsed if len(p['values'])==3]
    families=sorted({p['record']['source_kind'] for p in full})
    if len(families)<2:return dict(status='COMPLETE_TERMS_NEED_SECOND_SOURCE',complete_dated_fields=False,complete_source_families=families)
    if len(legs)>1:
        if len(legs)>6:return dict(status='MULTIPLE_SAME_DAY_LEGS_REQUIRE_REVIEW',complete_dated_fields=False)
        components=list(legs.values());total_mask=(1<<len(components))-1;keys=['cash','stock','reserve']
        sums={mask:{k:sum((c[j] for i,c in enumerate(components) if mask&(1<<i)),Decimal(0)) for j,k in enumerate(keys)} for mask in range(1,total_mask+1)}
        coverage={kind:{0} for kind in families if kind!='cninfo'};seen=set()
        for p in parsed:
            if p['record']['source_kind']=='cninfo':continue
            value=p['values'] or p['explicit']
            matching=[mask for mask,v in sums.items() if all(abs(v[k]-x)<=tol for k,x in value.items())]
            if not matching:return dict(status='ACTUAL_TERMS_SOURCE_CONFLICT',complete_dated_fields=False)
            if not p['values']:continue  # Partial records constrain, but cannot establish a total.
            kind=p['record']['source_kind'];identity=(kind,tuple(p['values'][k] for k in keys))
            if identity in seen:continue  # Two equal amounts do not prove two separate legs.
            seen.add(identity);coverage[kind]={previous|mask for previous in coverage[kind] for mask in matching}
        if not any(total_mask in v for v in coverage.values()):return dict(status='MULTIPLE_SAME_DAY_LEGS_REQUIRE_REVIEW',complete_dated_fields=False)
        reference=sums[total_mask]
    else:
        reference=full[0]['values']
        for p in parsed:
            # Every reported number constrains the solution, including explicit 0.
            if any(abs(v-reference[k])>tol for k,v in (p['values'] or p['explicit']).items()):
                return dict(status='ACTUAL_TERMS_SOURCE_CONFLICT',complete_dated_fields=False)
    merged={};provenance={}
    for k in ['ex_date','registration_date','cash_payment_date','share_listing_date','share_credit_date']:
        values={str(p['record'][k])[:10] for p in parsed if p['record'].get(k)}
        if len(values)>1:return dict(status='DISTRIBUTION_DATE_SOURCE_CONFLICT',conflicting_field=k,complete_dated_fields=False)
        merged[k]=next(iter(values),None)
        provenance[k]=sorted({p['record']['source_kind'] for p in parsed if p['record'].get(k)})
    effective=dict(dividOperateDate=merged['ex_date'],dividRegistDate=merged['registration_date'],
        dividPayDate=merged['cash_payment_date'],dividStockMarketDate=merged['share_listing_date'],
        dividCashPsBeforeTax=reference['cash'],dividStocksPs=reference['stock'],dividReserveToStockPs=reference['reserve'])
    result=distribution_terms(effective)
    credit=merged['share_credit_date']
    if credit:
        try:
            date.fromisoformat(credit)
            if credit<result['ex_date']:raise ValueError('credit_before_ex')
        except (ValueError,TypeError):
            result['missing_or_invalid_fields'].append('invalid_share_credit_date');result['complete_dated_fields']=False
    # A later credit can postpone availability even if listing occurs earlier.
    tradable=max(filter(None,[merged['share_listing_date'],credit]),default=None) if result['bonus_per_share'] else None
    return dict(**result,status='CROSS_CHECKED_COMPLETE_DATED_FIELDS' if result['complete_dated_fields'] else 'PAYMENT_OR_LISTING_FIELDS_INCOMPLETE',
        share_credit_date=credit,share_tradable_not_before=tradable,complete_source_families=families,
        date_field_source_families=provenance,source_observation_count=len(observations),
        distinct_same_day_distribution_legs=len(legs),
        original_blank_fields_preserved=True,full_physical_account_admission=False)


def distribution_terms(record):
    missing=[]
    def number(name):
        text=record.get(name)
        if text is None or not str(text).strip():missing.append(name);return None
        try:value=Decimal(str(text))
        except InvalidOperation:missing.append(name);return None
        if not value.is_finite() or value<0:missing.append(name);return None
        return value
    def day(name,required=True):
        text=record.get(name)
        if text is None or not str(text).strip():
            if required:missing.append(name)
            return None
        try:return date.fromisoformat(str(text)).isoformat()
        except ValueError:missing.append(name);return None
    cash=number('dividCashPsBeforeTax');stock=number('dividStocksPs');reserve=number('dividReserveToStockPs')
    bonus=stock+reserve if stock is not None and reserve is not None else None
    ex=day('dividOperateDate');registration=day('dividRegistDate')
    payment=day('dividPayDate',required=cash is not None and cash>0)
    listing=day('dividStockMarketDate',required=bonus is not None and bonus>0)
    if ex and registration and registration>=ex:missing.append('registration_must_precede_ex_date')
    if ex and payment and payment<ex:missing.append('cash_payment_precedes_ex_date')
    if ex and listing and listing<ex:missing.append('share_listing_precedes_ex_date')
    return dict(ex_date=ex,registration_date=registration,cash_payment_date=payment,share_listing_date=listing,
        cash_per_share=float(cash) if cash is not None else None,bonus_per_share=float(bonus) if bonus is not None else None,
        complete_dated_fields=not missing,missing_or_invalid_fields=sorted(set(missing)),
        cash_is_receivable_before_payment=True,bonus_shares_not_tradable_before_listing=True,
        source_is_not_original_historical_receipt=True)


def compose_distribution_fields(previous_close,events):
    """Compose complete ordinary distributions, keeping economic and price bases.

    This is not an account return: closing prices, holdings and execution are
    deliberately absent. It does not cover rights issues or reorganization.
    """
    price=Decimal(str(previous_close));owned=Decimal(1);cash=Decimal(0)
    if not price.is_finite() or price<=0:raise ValueError('Invalid preceding price')
    days=[e['ex_date'] for e in events]
    if len(days)!=len(set(days)):raise ValueError('Duplicate same-day distribution requires source reconciliation')
    for e in sorted(events,key=lambda r:r['ex_date']):
        if not e['complete_dated_fields']:raise ValueError('Incomplete distribution fields')
        d=Decimal(str(e['cash_per_share']));b=Decimal(str(e['bonus_per_share']))
        if e['registration_date']<max((p['share_listing_date'] or p['ex_date'] for p in events if p['ex_date']<e['ex_date']),default='0001-01-01'):
            raise ValueError('Overlapping registration before prior share delivery needs account-specific entitlement review')
        price=(price-d)/(1+b);cash+=owned*d;owned*=1+b
        if price<=0:raise ValueError('Distribution creates nonpositive theoretical reference')
    return dict(theoretical_reference=float(price),shares_per_initial_share=float(owned),cash_receivable_per_initial_share=float(cash),
        cash_or_shares_not_automatically_available=True,portfolio_return_computed=False)
