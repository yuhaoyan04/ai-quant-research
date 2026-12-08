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
