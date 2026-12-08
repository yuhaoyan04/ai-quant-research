"""Catalog explicit issuer reference levels, including disagreements with vendors."""
from decimal import Decimal, ROUND_HALF_UP
import re
import unicodedata

PATTERN=re.compile(r'(?:除权(?:除息|\(息\))?|除息|开盘)参考(?:价格|价)(?:确定为|调整为|为|是|=)?[:：]?(?:人民币)?(\d+(?:\.\d+)?)元')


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
    for m in PATTERN.finditer(s):
        value=Decimal(m[1]);prefix=re.split('[。；;]',s[max(0,m.start()-90):m.start()])[-1]
        suffix=s[m.end():m.end()+25]
        conditional=any(k in prefix for k in ['假设','例如','举例','拟定','预计'])
        interval=bool(re.match(r'(?:至|[-~～])\d',suffix))
        if value<=0:continue
        rows.append(dict(explicit_reference=float(value),printed_reference=m[1],
            printed_quantum=float(Decimal(1).scaleb(value.as_tuple().exponent)),
            unconditional_scalar_statement=not conditional and not interval,
            source_snippet=prefix+m[0]+suffix,automatic_reference_admission=False))
    return rows
