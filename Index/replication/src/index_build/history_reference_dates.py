"""Typed issuer dates for a quote reference across a genuine trading halt."""
from datetime import date
import re
import unicodedata

from .announcement_text import remove_page_footer_inside_date


DAY=r'(20\d{2})年(\d{1,2})月(\d{1,2})日'


def explicit_quote_reference_dates(text):
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',remove_page_footer_inside_date(text)))
    patterns=[
        ('ex_date',r'(?:公司)?股票于'+DAY+r'作除权处理'),
        ('capital_reduction_implementation',r'公司减资弥补亏损方案已于本日\('+DAY+r'\)正式实施'),
        ('ex_date',r'(?:除权(?:除息|\(息\))?(?:日|日期)(?:及上市日)?|除息日)(?:为|是)?[:：]?'+DAY),
        ('first_session_after_registration',r'股权登记日次一交易日\('+DAY+r'\)'),
        ('stock_resumption',r'(?:公司)?股票(?:\([^)]{0,80}\))?(?:将|获准)?(?:于|自)'+DAY+r'(?:\([^)]*\))?(?:开市|开盘)?(?:起)?(?:在(?:上海|深圳|北京)证券交易所)?(?:复牌|恢复交易|恢复上市)'),
        ('stock_resumption',r'(?:公司)?(?:股票)?恢复上市(?:后)?的(?:首个|第一个)交易日(?:为|是)?[:：]?'+DAY),
        ('stock_resumption',r'(?:恢复上市(?:日期|日)|恢复上市交易日|股票复牌(?:日期|日|时间))(?:为|是)?[:：]?'+DAY),
        ('stock_resumption',r'股票复牌(?:及|暨)新增可流通股票上市日(?:为|是)?[:：]?'+DAY),
        ('stock_resumption',r'股票恢复上市的第一个交易日\('+DAY+r'\)'),
        ('stock_resumption',DAY+r'(?:\([^)]*\))?(?:起)?(?:公司)?股票(?:将)?(?:恢复上市|恢复交易|复牌)'),
    ]
    out=[]
    for role,pattern in patterns:
        for m in re.finditer(pattern,s):
            try:value=date(*map(int,m.groups())).isoformat()
            except ValueError:continue
            prefix=re.split(r'[。；;]',s[max(0,m.start()-100):m.start()])[-1]
            conditional=any(v in prefix for v in ['若','如果','可能','预计','假设','待核准','待批准'])
            out.append(dict(date_role=role,date=value,source_snippet=prefix+m[0],
                unconditional_explicit_date=not conditional,share_listing_not_used_as_stock_resumption=True))
    # Repeated schedules remain source observations rather than new events.
    return [dict(t) for t in {tuple(r.items()):None for r in out}]


def reference_dates_in_window(rows,previous_actual_date,target_date,scalar_effective_date=None):
    if not '2006-01-01'<=previous_actual_date<target_date<'2025-01-01':raise ValueError('Invalid historical action window')
    roles={'ex_date','first_session_after_registration','stock_resumption','capital_reduction_implementation'}
    supported={r['date'] for r in rows if r['date_role'] in roles and r.get('unconditional_explicit_date') is True and
        previous_actual_date<r['date']<=target_date}
    if scalar_effective_date is not None:
        # A price explicitly dated before resumption must not borrow the later
        # resumption date and thereby conceal an intervening distribution.
        return {scalar_effective_date} if scalar_effective_date in supported else set()
    return supported
