"""Catalog explicit issuer reference levels, including disagreements with vendors."""
from decimal import Decimal, ROUND_HALF_UP
from datetime import date
import re
import unicodedata

PATTERN=re.compile(r'(?:除权(?:除息|\(息\))?|除息|开盘)参考(?:价格|价)(?:将)?(?:确定为|调整为|为|是|=)?[:：]?(?:人民币)?(?:每股)?(\d+(?:\.\d+)?)元')
DATED_PATTERN=re.compile(r'股权登记日次一交易日\((20\d{2})年(\d{1,2})月(\d{1,2})日\)的股票开盘(?:参考价|股价)'
    r'(?:将)?(?:应当依据|按照|将按照)?[^。；;\d]{0,65}?(?:进行除权调整|进行调整)[,，]?(?:调整)?为(\d+(?:\.\d+)?)元')


def source_levels_at_tick(rows, tick='0.01'):
    """Round every independent source level; never select by a vendor value.

    A printed intermediate 2.984 and its published cent quote 2.98 agree.
    A material disagreement between documents remains a disagreement.
    """
    quantum=Decimal(tick)
    if quantum<=0:raise ValueError('Positive price tick required')
    return sorted({str((Decimal(r['printed_reference'])/quantum).quantize(Decimal('1'),rounding=ROUND_HALF_UP)*quantum)
        for r in rows if r['unconditional_scalar_statement']})


def explicit_reference_levels(text):
    s=re.sub(r'\s+','',unicodedata.normalize('NFKC',text));rows=[]
    matches=[(m,m[1],None) for m in PATTERN.finditer(s)]
    current=re.compile(r'本次除权后[,，](?:公司)?股票参考(?:价格|价)(?:为|是|=)[:：]?(\d+(?:\.\d+)?)元')
    matches.extend((m,m[1],None) for m in current.finditer(s))
    resumption_patterns=[
        r'股票恢复上市首日即时行情显示的前收盘价为{1,2}(?:[^。；;\d]{0,100}即)?(\d+(?:\.\d+)?)元/股',
        r'开盘参考价\(即时行情显示的前收盘价\)(?:为|是)(\d+(?:\.\d+)?)元/股',
    ]
    for pattern in resumption_patterns:
        matches.extend((m,m[1],None) for m in re.finditer(pattern,s))
    limit_pattern=r'复牌当日计算涨跌幅限制的基准为(\d+(?:\.\d+)?)元'
    matches.extend((m,m[1],None) for m in re.finditer(limit_pattern,s))
    dated_reduction=r'(?:公司)?股票于(20\d{2})年(\d{1,2})月(\d{1,2})日作除权处理[,，]除权后参考价为[:：]?(\d+(?:\.\d+)?)元/股'
    for m in re.finditer(dated_reduction,s):
        try:effective=date(*map(int,m.groups()[:3])).isoformat()
        except ValueError:continue
        matches.append((m,m[4],effective))
    for m in DATED_PATTERN.finditer(s):
        try:effective=date(*map(int,m.groups()[:3])).isoformat()
        except ValueError:continue
        matches.append((m,m[4],effective))
    for m,printed,effective in matches:
        value=Decimal(printed);prefix=re.split('[。；;]',s[max(0,m.start()-90):m.start()])[-1]
        suffix=s[m.end():m.end()+25]
        conditional=any(k in prefix for k in ['假设','例如','举例','拟定','预计','如果','假如','若'])
        historical=any(k in prefix for k in ['上次','原先','历史'])
        interval=bool(re.match(r'(?:至|[-~～])\d',suffix))
        if value<=0:continue
        rows.append(dict(explicit_reference=float(value),printed_reference=printed,source_explicit_effective_date=effective,
            printed_quantum=float(Decimal(1).scaleb(value.as_tuple().exponent)),
            unconditional_scalar_statement=not conditional and not interval and not historical,
            historical_reference_scope=historical,
            source_snippet=prefix+m[0]+suffix,automatic_reference_admission=False))
    return rows
