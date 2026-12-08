"""Read literal rights-issue roles; offered rights are not issuer take-up."""
from datetime import date
from decimal import Decimal
import re
import unicodedata

N=r'\d+(?:\.\d+)?'
DAY=r'(20\d{2})年(\d{1,2})月(\d{1,2})日'


def rights_issue_source_evidence(text):
    s=re.sub(r'[\s,，]','',unicodedata.normalize('NFKC',text))
    def numbers(pattern,divisor=1):
        return sorted({str(Decimal(m[1])/divisor) for m in re.finditer(pattern,s)})
    def days(pattern):
        values=set()
        for m in re.finditer(pattern,s):
            try:values.add(date(*map(int,m.groups())).isoformat())
            except ValueError:values.add('INVALID_DATE')
        return sorted(values)
    return dict(
        subscription_prices=numbers(r'(?:本次配股价格为|发行价格为)(?:人民币)?('+N+r')元/股'),
        offered_holder_ratios=numbers(r'按(?:照)?每10股配(?:售)?('+N+r')股的比例',10),
        actual_reference_ratios=numbers(r'除权价格依据实际配股比例计算实际配股比例相当于每10股配售('+N+r')股',10),
        actual_subscribed_shares=numbers(r'有效认购(?:数量|股数)(?:\(股\))?('+N+r')股?'),
        registration_dates=days(r'股权登记日'+DAY),
        ex_dates=days(r'本公告披露当日\('+DAY+r'R\+7日\)即为发行成功的除权基准日'),
        expected_listing_dates=days(r'本次配股新增股份预计于'+DAY),
        listing_is_expected_not_confirmed='本次配股新增股份预计于' in s,
        listing_date_not_inferred_from_resumption=True,
        holder_subscription_not_inferred_from_issuer_take_up=True,
        cash_dividend_not_inferred_from_missing_calendar=True,
        actual_share_credit_date_certified=False,
        full_physical_account_admission=False)


def rights_only_quoted_reference(previous_close,subscription_price,actual_reference_ratio):
    """Exchange reference formula, never a shareholder wealth return.

    The caller must prove an actual rights-only reference event. The ratio is
    the issuer's published realized reference ratio, not this holder's take-up.
    This computation supplies no cash dividend or account entitlement field.
    """
    p,q,r=map(lambda x:Decimal(str(x)),[previous_close,subscription_price,actual_reference_ratio])
    if not all(x.is_finite() for x in [p,q,r]) or p<=0 or q<=0 or r<=0:
        raise ValueError('Positive finite rights-reference parameters required')
    return (p+q*r)/(1+r)


def historical_actual_rights_result(text, publication_date):
    """Use actual issued A shares and explicitly identified prior A shareholders.

    A/H total capital, the nominal offered ratio, and a single large holder's
    subscription are deliberately not fallback denominators or numerators.
    """
    s=re.sub(r'[\s,，]','',unicodedata.normalize('NFKC',text))
    if '配股发行结果公告' not in s[:500] or '除权价格依据实际配股比例计算' not in s:
        raise ValueError('Not an actual rights result with an explicit realized-ratio pricing rule')
    section=re.search(r'二、发行结果(.*?)(?=三、)',s)
    if section is None:raise ValueError('Missing complete actual issuance section')
    result=section[1]
    def unique(pattern,body=s):
        values={Decimal(v) for v in re.findall(pattern,body)}
        if len(values)!=1:raise ValueError('No unique explicitly typed actual issuance quantity')
        return next(iter(values))
    whole=re.findall(r'截至股权登记日\([^)]*\)收市[^。]{1,40}?股东持股总量为('+N+r')股截至认购缴款结束日\([^)]*\)有效认购数量为('+N+r')股',result)
    if whole:
        if len(whole)!=1 or '中国证券登记结算有限责任公司深圳分公司登记在册' not in s:
            raise ValueError('No unique domestic registered-holder aggregate')
        aggregate_before,issued=map(Decimal,whole[0])
    else:
        issued=unique(r'本次配股(?:网上)?认购(?:配股)?数量合计为('+N+r')股',result)
    if '发行人全体股东均为无限售条件股股东' in result:
        before=unique(r'发行人全体股东均为无限售条件股股东持股总量为('+N+r')股',result)
        scope='all_original_holders_explicitly_unrestricted'
    else:
        if '全体A股股东' not in s and not whole:raise ValueError('A-only shareholder basis not proved')
        unrestricted=unique(r'公司无限售条件(?:流通)?股股东持股总量为('+N+r')股',result)
        restricted=unique(r'公司有限售条件(?:流通)?股股东持股总量为('+N+r')股',result)
        before=unrestricted+restricted
        scope='two_disjoint_original_A_share_holder_classes'
        if whole:
            if before!=aggregate_before:raise ValueError('Domestic holder-class totals differ from the whole-holder denominator')
            a=unique(r'公司无限售条件流通股股东有效认购数量为('+N+r')股',result)
            b=unique(r'公司有限售条件流通股股东有效认购数量为('+N+r')股',result)
            if a+b!=issued:raise ValueError('Actual class subscriptions differ from whole-holder issued shares')
    price=unique(r'(?:发行价格为|配股价格为)('+N+r')元/股')
    offered=unique(r'按照每10股配(?:售)?('+N+r')股的比例')/10
    if min(issued,before,price,offered)<=0 or issued>before*offered:
        raise ValueError('Actual issued shares violate the stated offering limit')
    dates={date(*map(int,m.groups())).isoformat() for m in re.finditer(
        r'本公告刊登当日\('+DAY+r'(?:R\+7日)?\)即为发行成功的除权基准日',s)}
    if not dates and '本公告见报当日即为发行成功的除权基准日' in s:
        y,m,d=map(int,publication_date.split('-'))
        if re.search(rf'{y}年0?{m}月0?{d}日\d{{0,3}}$',s):dates={publication_date}
    if dates!={publication_date} or publication_date>='2025-01-01':
        raise ValueError('Actual ex-date not explicitly established by the published original')
    printed={str(Decimal(v)/10) for v in re.findall(r'除权价格依据实际配股比例计算相当于每10股配('+N+r')股',s)}
    return dict(before_A_shares=str(before),actual_issued_A_shares=str(issued),
        actual_reference_ratio=str(issued/before),subscription_price=str(price),
        printed_reference_ratios=sorted(printed),
        offered_holder_ratio=str(offered),share_basis=scope,ex_date=publication_date,
        actual_rights_reference_scope_verified=True,holder_subscription_not_inferred=True,
        cash_dividend_not_inferred=True,full_physical_account_admission=False)
