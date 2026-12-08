"""Typed cash-and-capital pricing equations; never shareholder entitlements."""
from decimal import Decimal, ROUND_HALF_UP
import re
import unicodedata


NUMBER=r'\d+(?:\.\d+)?'
FIELDS={
    'original_pricing_shares':r'原流通股份数为本次转增前公司原股东持有的A股流通股('+NUMBER+r')股',
    'debt_cash':r'转增股份抵偿的债务为('+NUMBER+r')元',
    'debt_pricing_shares':r'转增股份抵偿债务导致流通股份变动数为('+NUMBER+r')股',
    'investor_cash':r'重整投资人整体受让转增股份导入的金额为('+NUMBER+r')元',
    'occupancy_repayment_cash':r'代偿原控股股东占款的金额为('+NUMBER+r')元',
    'investor_pricing_shares':r'重整投资人受让转增股份导致流通股份变动数为('+NUMBER+r')股',
    'eligible_original_holder_pricing_shares':r'转增的股票向原股东分配导致(?:对)?流通股份变动数为('+NUMBER+r')股',
}
FORMULA=('除权(息)参考价格=[(前收盘价格-现金红利)×原流通股份数+转增股份抵偿债务的金额+'
    '重整投资人受让转增股份导入的金额-代偿原控股股东占款的金额]÷(原流通股份数+'
    '抵偿债务转增股份数+由重整投资人受让的转增股份数+向原股东分配导致流通股份增加数)')


def normalize(text):
    return re.sub(r'[\s,，]','',unicodedata.normalize('NFKC',text)).replace('＝','=')


def typed_reorganization_pricing_terms(text):
    s=normalize(text);terms={}
    for key,pattern in FIELDS.items():
        values={Decimal(v) for v in re.findall(pattern,s)}
        if len(values)>1:raise ValueError('Conflicting explicitly typed '+key)
        if values:terms[key]=str(next(iter(values)))
    formula=FORMULA in s
    zero='由于不涉及现金红利、股票红利及配股' in s
    # Both branches must be printed. The caller may not invent a min() cap
    # merely because it happens to agree with the observed market reference.
    capped=bool(re.search(r'如上述公式计算结果大于[^。]{0,70}股票收盘价[^。]{0,100}参考价格与[^。]{0,70}股票收盘价格一致',s) and
        re.search(r'如上述公式计算结果小于[^。]{0,70}股票收盘价[^。]{0,65}根据上述公式进行除权调整',s))
    return dict(terms=terms,explicit_symbolic_formula_verified=formula,
        quoted_cash_dividend_zero_declared=zero,explicit_no_upward_adjustment_branches=capped,
        share_figures_are_pricing_inputs_not_owned_share_ratios=True)


def reconcile_pricing_terms(packets):
    if not packets or not any(p['explicit_symbolic_formula_verified'] for p in packets):raise ValueError('Missing full published symbolic formula')
    if not any(p['explicit_no_upward_adjustment_branches'] for p in packets):raise ValueError('Missing explicit conditional pricing branches')
    if not all(p['quoted_cash_dividend_zero_declared'] for p in packets):raise ValueError('Do not infer a zero cash term from absence')
    out={}
    for field in FIELDS:
        values={Decimal(p['terms'][field]) for p in packets if field in p['terms']}
        if len(values)!=1:raise ValueError('Missing or conflicting typed pricing field '+field)
        out[field]=str(next(iter(values)))
    if Decimal(out['original_pricing_shares'])<=0 or any(Decimal(v)<0 for v in out.values()):raise ValueError('Invalid pricing capital or money')
    return out


def bind_supplementary_pricing_source(issuer_text,supplement_text,instrument_id):
    first=normalize(issuer_text.split('\f',1)[0]);other_first=normalize(supplement_text.split('\f',1)[0])
    code=re.search(r'(?:证券|股票)代码[:：]?(\d{6})',first)
    if code is None or code[1]!=instrument_id[3:]:raise ValueError('Primary issuer security code mismatch')
    names={normalize(line) for line in issuer_text.split('\f',1)[0].splitlines()
        if re.fullmatch(r'[A-Za-z\u4e00-\u9fff()·]{4,60}股份有限公司',normalize(line))}
    if len(names)!=1:raise ValueError('No unique full issuer legal name in original heading')
    name=next(iter(names));number=re.search(r'(?:公告编号|编号)[:：]?(临?\d{4}-\d+)',first)
    tail=first.split(name,1)[1];title=re.search(r'关于[^。]{2,100}?的公告',tail)
    if number is None or title is None:raise ValueError('Missing original issuer announcement number or title')
    other=normalize(supplement_text)
    if name not in other_first or '《'+name+title[0]+'》' not in other or number[1] not in other:
        raise ValueError('Supplement has no exact legal-name/title/announcement-number identity bridge')
    primary=typed_reorganization_pricing_terms(issuer_text);support=typed_reorganization_pricing_terms(supplement_text)
    required=set(FIELDS)-{'original_pricing_shares'}
    if not required<=set(primary['terms']) or not required<=set(support['terms']):raise ValueError('Incomplete shared plan figures')
    if any(Decimal(primary['terms'][k])!=Decimal(support['terms'][k]) for k in required):raise ValueError('Supplement describes different plan figures')
    terms=reconcile_pricing_terms([primary,support])
    return dict(issuer_legal_name=name,issuer_announcement_number=number[1],issuer_announcement_title=title[0],
        shared_typed_plan_fields=sorted(required),terms=terms,partial_or_fuzzy_name_matching_used=False)


def evaluate_reorganization_reference(previous_close,terms):
    p=Decimal(str(previous_close));t={k:Decimal(terms[k]) for k in FIELDS}
    if p<=0 or any(not v.is_finite() or v<0 for v in t.values()) or t['original_pricing_shares']<=0:
        raise ValueError('Invalid literal pricing inputs')
    denominator=t['original_pricing_shares']+t['debt_pricing_shares']+t['investor_pricing_shares']+t['eligible_original_holder_pricing_shares']
    value=(p*t['original_pricing_shares']+t['debt_cash']+t['investor_cash']-t['occupancy_repayment_cash'])/denominator
    if value<=0:raise ValueError('Nonpositive source-implied reference')
    return min(p,value).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
