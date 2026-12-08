"""Literal event roles for reorganizations and rights issues, without returns."""
from datetime import date
from decimal import Decimal
import re
import unicodedata
from .history_entitlements import original_holder_stock_exclusions

DAY=r'(20\d{2})年(\d{1,2})月(\d{1,2})日'


def nonordinary_action_evidence(text):
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',text));events=[];cash=[]
    patterns=[
        ('explicit_reference_adjustment_date',r'股权登记日(?:的)?(?:次一|下一)交易日\('+DAY+r'\)(?:的)?(?:公司)?股票开盘参考'),
        ('explicit_stock_resumption_date',r'公司股票(?:\([^)]*\))?(?:将)?于'+DAY+r'(?:\([^)]*\))?(?:开市起|开盘起|起)?复牌'),
        ('explicit_ex_date',r'除权(?:除息)?日(?:为)?[:：]?'+DAY),
    ]
    for role,pattern in patterns:
        for m in re.finditer(pattern,s):
            before=re.split('[。；]',s[:m.start()])[-1]
            conditional=any(v in before for v in ['如果','假如','假设','若'])
            try:day=date(*map(int,m.groups())).isoformat()
            except ValueError:continue
            events.append(dict(date=day,role=role,conditional=conditional,source_snippet=m[0]))
    for m in re.finditer(r'不涉及现金红利',s):
        before=re.split('[。；]',s[:m.start()])[-1]
        if not any(v in before for v in ['如果','假如','假设','若']):cash.append(m[0])
    rights=[]
    for m in re.finditer(r'每10股配(\d+(?:\.\d+)?)股',s):rights.append(str(Decimal(m[1])/10))
    return dict(event_type='RIGHTS_ISSUE' if rights else 'REORGANIZATION' if '重整' in s else 'UNCLASSIFIED_NONORDINARY',
        declared_event_dates=events,unconditional_reference_or_resumption_dates=sorted({r['date'] for r in events if not r['conditional']}),
        explicit_no_cash_dividend_clauses=cash,original_holder_new_stock_exclusions=original_holder_stock_exclusions(text),
        offered_rights_ratios_per_original_share=sorted(set(rights)),
        subscription_not_inferred_from_company_take_up=True,company_capital_not_used_as_original_holder_shares=True,
        actual_original_share_disposals_and_other_claims_still_require_review=True,full_physical_account_admission=False)
