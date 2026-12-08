"""Bind declared virtual pricing inputs to the exact issuer distribution plan.

Virtual pricing terms are separate from actual holder cash and stock credits.
No native quote or strategy return is accepted by this parser.
"""
from decimal import Decimal
import re
import unicodedata

N=r'\d+(?:\.\d+)?'


def normalize(text):
    return re.sub(r'[\s,，]', '', unicodedata.normalize('NFKC',text)).replace('＝','=')


def virtual_distribution_source_pair(issuer, supplement, instrument_id, grammar):
    first=normalize(issuer.split('\f',1)[0]);a=normalize(issuer);b=normalize(supplement)
    code=re.search(r'证券代码[:：]?(\d{6})(?!\d)',first)
    if not code or code[1]!=instrument_id[3:]:raise ValueError('Issuer code differs')
    names=set(re.findall(r'致[:：]([A-Za-z\u4e00-\u9fff()·]{4,60}股份有限公司)',b))
    if len(names)!=1 or next(iter(names)) not in first:raise ValueError('No exact full-entity addressee and original heading bridge')
    name=next(iter(names))
    if name not in normalize(supplement.split('\f',1)[0]) or '差异化分红' not in b:
        raise ValueError('Not a professional distribution supplement for this issuer')
    def unique(pattern, body):
        values={Decimal(v) for v in re.findall(pattern,body)}
        if len(values)!=1:raise ValueError('Missing unique typed shared plan value')
        return next(iter(values))
    if grammar=='cash_only_with_total_cash_reference':
        if '2019年第三季度' not in a or '2019年第三季度' not in b:
            raise ValueError('Fiscal distribution periods differ')
        section=re.search(r'二、分配方案(.*?)三、相关日期',a)
        if not section or '本次利润分配不送股、不进行资本公积金转增股本' not in section[1]:
            raise ValueError('Missing whole cash-only issuer scheme')
        total=unique(r'股权登记日的总股本('+N+r')股',section[1])
        excluded=unique(r'扣除股份回购专户中的股份数量('+N+r')股',section[1])
        eligible=unique(r'实际应分配股数为('+N+r')股',section[1])
        gross=unique(r'利润分配总额人民币('+N+r')元不变',section[1])
        actual_cash=unique(r'预计每10股派发现金红利('+N+r')元\(含税\)',section[1])/10
        shared=[(r'公司目前总股本('+N+r')股',total),(r'本次参与分配的股数为('+N+r')股',eligible),
            (r'公司回购专户中的股份('+N+r')股不参与',excluded),
            (r'实际利润分配总额人民币('+N+r')元',gross),
            (r'预计每10股派发现金红利('+N+r')元\(含税\)',actual_cash*10)]
        if any(unique(pattern,b)!=value for pattern,value in shared):raise ValueError('Supplement plan figures differ from issuer scheme')
        if total-excluded!=eligible or total<=0:raise ValueError('Share bases do not reconcile')
        literal=re.findall(r'虚拟分派的现金红利=('+N+r')÷('+N+r')=('+N+r')',b)
        if len(literal)!=1 or list(map(Decimal,literal[0][:2]))!=[gross,total]:raise ValueError('Virtual cash formula is not bound to issuer totals')
        if '本次利润分配方案不涉及送转股因此流通股股份变动比例为“0”' not in b:
            raise ValueError('Zero pricing stock term is not explicit')
        cash=Decimal(literal[0][2]);exact=gross/total
        quantum=Decimal(1).scaleb(cash.as_tuple().exponent)
        if not cash<=exact<cash+quantum:raise ValueError('Published virtual cash precision differs from its quotient')
        alternatives=[dict(cash=str(cash),bonus='0'),dict(cash=str(exact),bonus='0')]
        values=dict(total_shares=str(total),excluded_shares=str(excluded),eligible_shares=str(eligible),
            gross_cash=str(gross),actual_holder_cash=str(actual_cash),published_virtual_cash=str(cash))
    elif grammar=='declared_terminal_virtual_cash_and_stock':
        if '2018年年度' not in a or '2018年度' not in b:raise ValueError('Fiscal distribution periods differ')
        eligible=unique(r'应分配股数('+N+r')股',a)
        excluded=unique(r'比2018年报告期末总股本减少('+N+r')股',a)
        total=eligible+excluded
        cash=unique(r'每股派发现金红利('+N+r')元人民币\(含税\)',a)
        stock=unique(r'每股转增('+N+r')股',a)
        gross=unique(r'共计派发现金红利('+N+r')元',a)
        issued=unique(r'共计转增股份('+N+r')股',a)
        after=unique(r'本次分配后总股本为('+N+r')股',a)
        if total+issued!=after or eligible*cash!=gross or abs(eligible*stock-issued)>=1:
            raise ValueError('Issuer total cash/capital arithmetic differs')
        shared=[(r'应分配股数('+N+r')股',eligible),(r'总股本('+N+r')股为基数',total),
            (r'减少('+N+r')股即公司已经回购',excluded),
            (r'每10股派发现金红利人民币('+N+r')元\(含税\)',cash*10),
            (r'每股转增('+N+r')股',stock),(r'共计派发现金红利('+N+r')元',gross),
            (r'共计转增股份('+N+r')股',issued),(r'公司总股本为('+N+r')股',after)]
        if any(unique(pattern,b)!=value for pattern,value in shared):raise ValueError('Supplement and issuer do not describe the same complete plan')
        terminal={}
        for label,actual in [('现金红利',cash),('流通股份变动比例',stock)]:
            pattern=r'虚拟分派的'+label+r'=[^=。]{1,90}=('+N+r')[*×]('+N+r')/('+N+r')≈('+N+r')≈('+N+r')'
            terms=re.findall(pattern,b)
            if len(terms)!=1:raise ValueError('Missing unique explicit terminal virtual-pricing assignment')
            base,per_share,capital,intermediate,final=map(Decimal,terms[0])
            if (base,per_share,capital)!=(eligible,actual,total):raise ValueError('Declared pricing variable belongs to another scheme')
            # Validate each literal reduction at its own displayed precision.
            # The terminal assignment is the source's pricing convention;
            # preserve it separately from exact amounts owed to holders.
            exact=base*per_share/capital
            q=Decimal(1).scaleb(intermediate.as_tuple().exponent)
            if abs(exact-intermediate)>q/2:raise ValueError('Intermediate approximation is incompatible')
            q2=Decimal(1).scaleb(final.as_tuple().exponent)
            if not final<=intermediate<final+q2:raise ValueError('Terminal approximation is incompatible')
            terminal[label]=final
        c=terminal['现金红利'];s=terminal['流通股份变动比例']
        if not re.search(r'根据虚拟分派计算的除权\(息\)参考价格=.*?\[\(('+N+r')-'+re.escape(str(c))+r'\)\+0×'+re.escape(str(s))+r'\]÷\(1\+'+re.escape(str(s))+r'\)',b):
            raise ValueError('Terminal virtual variables are not used by the stated pricing equation')
        alternatives=[dict(cash=str(c),bonus=str(s))]
        values=dict(total_shares=str(total),excluded_shares=str(excluded),eligible_shares=str(eligible),
            actual_holder_cash=str(cash),actual_holder_stock=str(stock),published_virtual_cash=str(c),published_virtual_stock=str(s))
    else:raise ValueError('Unknown virtual pricing grammar')
    return dict(issuer_legal_name=name,typed_shared_plan_values=values,pricing_alternatives=alternatives,
        exact_legal_identity_and_plan_bridge_verified=True,all_pricing_terms_source_bound=True,
        declared_virtual_pricing_distinct_from_holder_terms=True,professional_application_is_not_exchange_approval=True)
