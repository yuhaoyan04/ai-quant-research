"""Separate cash during a halt from an explicitly non-adjusting reform day."""
from datetime import date
from decimal import Decimal
import re
import unicodedata
from .history_cash_notices import distribution_calendar_evidence


def compact(text):return re.sub(r'[\s,，]','',unicodedata.normalize('NFKC',text))


def cash_then_nonadjusting_reform(cash_text,reform_text,instrument_id):
    a,b=map(compact,[cash_text,reform_text]);code=instrument_id[3:]
    if not all(re.search(r'股票代码[:：]?'+code+r'(?!\d)',s) for s in [a,b]):raise ValueError('Exact issuer stock code missing')
    # Both actual headings must contain the same full legal entity, not a
    # current short name. Restrict each match to its document's title line.
    pattern=r'([A-Za-z\u4e00-\u9fff()·]{4,60}股份有限公司)(?:20\d{2}年中期分红派息公告|股权分置改革方案实施公告)'
    one=re.findall(pattern,a);two=re.findall(pattern,b)
    if len(one)!=1 or len(two)!=1 or one!=two:raise ValueError('Cash and reform originals have different full issuer identities')
    section=re.search(r'一、分红派息方案(.*?)二、股权登记日与除息日',a)
    if not section or '公司本次不进行公积金转增股本' not in section[1]:raise ValueError('Missing whole standalone cash distribution scheme')
    if any(v in section[1] for v in ['送股','送红股','配股','不参与']):raise ValueError('Unsupported additional holder leg')
    cashes={Decimal(v)/10 for v in re.findall(r'向全体股东每10股派发现金股利人民币(\d+(?:\.\d+)?)元\(含税',section[1])}
    if len(cashes)!=1:raise ValueError('No unique gross cash allocation to all holders')
    cash=next(iter(cashes));calendar=distribution_calendar_evidence(cash_text)['fields']
    if not calendar['registration_date'] or not calendar['ex_date'] or not calendar['registration_date']<calendar['ex_date']:
        raise ValueError('Cash date roles incomplete')
    day=r'(20\d{2})年(\d{1,2})月(\d{1,2})日'
    dates=re.findall(r'公司股票将于'+day+r'复牌当日公司股票不计算除权参考价',b)
    if len(dates)!=1:raise ValueError('Reform does not explicitly declare a dated non-adjusting resumption')
    resume=date(*map(int,dates[0])).isoformat()
    if not calendar['ex_date']<resume<'2025-01-01':raise ValueError('Cash and later non-adjusting reform chronology differs')
    # Keep literal holder allocations separately: no price adjustment does NOT
    # imply that the existing shareholder received no extra shares.
    allocations=re.findall(r'以资本公积金向方案实施股份变更登记日登记在册的全体流通股股东每10股转增(\d+(?:\.\d+)?)股以盈余公积金向方案实施股份变更登记日登记在册的全体流通股股东每10股转增(\d+(?:\.\d+)?)股合计向全体流通股股东每10股转增(\d+(?:\.\d+)?)股',b)
    if len(allocations)!=1:raise ValueError('Missing complete same-holder capital and surplus reserve allocations')
    capital,surplus,total=map(Decimal,allocations[0])
    if capital+surplus!=total:raise ValueError('Distinct holder share legs do not sum to the explicit total')
    return dict(issuer_legal_name=one[0],cash_per_original_share=str(cash),cash_registration_date=calendar['registration_date'],
        cash_ex_date=calendar['ex_date'],nonadjusting_reform_resumption_date=resume,
        actual_public_holder_bonus_per_share=str(total/10),
        explicit_nonadjusting_reform_verified=True,cash_and_reform_are_distinct_dated_events=True,
        no_adjustment_does_not_mean_zero_holder_shares=True,physical_holder_settlement_proved=False)
